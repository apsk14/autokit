"""ctypes wrapper around ViennaRNA 1.8.5, the energy model Eterna100 V1 is defined with.

Private: use Evaluator. Calls libRNA.so directly (built by scripts/install_vienna185.sh),
mirroring what `RNAfold -p` does at default settings: 37 C, dangles -d1 for MFE. The partition
function in 1.8.5 always treats dangles as -d2, so energies used alongside it are -d2 too.

Vienna 1.8.5 keeps global state, so don't call it from multiple threads. Use processes.
"""
import contextlib
import ctypes
import math
import os
import re
import tempfile
import threading
import time
from functools import wraps
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIB_PATH = Path(__file__).parents[1] / "third_party/ViennaRNA-1.8.5/build/lib/libRNA.so"
if os.environ.get("RIBOVOLVE_LIBRNA"):  # another build of the same 1.8.5 sources (build comparisons only)
    LIB_PATH = Path(os.environ["RIBOVOLVE_LIBRNA"])
if not LIB_PATH.exists():
    raise ImportError(f"{LIB_PATH} not found. Run scripts/install_vienna185.sh first.")

_lib = ctypes.CDLL(str(LIB_PATH))
_lib.fold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.fold.restype = ctypes.c_float
_lib.energy_of_struct.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.energy_of_struct.restype = ctypes.c_float
_lib.pf_fold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.pf_fold.restype = ctypes.c_float
_lib.init_pf_fold.argtypes = [ctypes.c_int]
_lib.centroid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
_lib.centroid.restype = ctypes.c_void_p  # malloc'd char*, we free it
_lib.mean_bp_dist.argtypes = [ctypes.c_int]
_lib.mean_bp_dist.restype = ctypes.c_double

_libc = ctypes.CDLL(None)
_dangles = ctypes.c_int.in_dll(_lib, "dangles")
_temperature = ctypes.c_double.in_dll(_lib, "temperature")
_pf_scale = ctypes.c_double.in_dll(_lib, "pf_scale")
_pr = ctypes.POINTER(ctypes.c_double).in_dll(_lib, "pr")      # pair probs, pr[iindx[i] - j]
_iindx = ctypes.POINTER(ctypes.c_int).in_dll(_lib, "iindx")

# The judge's global settings: every public function below runs with exactly these and restores
# them afterwards, so nothing a tool does (constraints, temperature, dangles, ...) can leak into
# the judge's next fold. LOCK serializes all calls: the library is not thread-safe.
LOCK = threading.RLock()
_INT_SETTINGS = ("dangles", "fold_constrained", "noLonelyPairs", "noGU", "no_closingGU", "tetra_loop",
                 "energy_set", "eos_debug", "give_up", "do_backtrack", "james_rule",
                 "cut_point", "subopt_sorted", "edit_backtrack", "st_back", "inv_verbose")  # last three: set by cofold/zuker, subopt, distances
_ints = {k: ctypes.c_int.in_dll(_lib, k) for k in _INT_SETTINGS}
_backtrack_type = ctypes.c_char.in_dll(_lib, "backtrack_type")
JUDGE_SETTINGS = dict(dangles=1, fold_constrained=0, noLonelyPairs=0, noGU=0, no_closingGU=0, tetra_loop=1,
                      energy_set=0, eos_debug=0, give_up=0, do_backtrack=1, james_rule=1,
                      cut_point=-1, subopt_sorted=0, edit_backtrack=0, st_back=0, inv_verbose=0, temperature=37.0, backtrack_type=b"F")


def settings():
    """The library's current global settings (compare with JUDGE_SETTINGS)."""
    out = {k: v.value for k, v in _ints.items()}
    out.update(temperature=_temperature.value, backtrack_type=_backtrack_type.value)
    return out


def restore_judge_settings():
    for k, v in _ints.items():
        v.value = JUDGE_SETTINGS[k]
    _temperature.value = JUDGE_SETTINGS["temperature"]
    _backtrack_type.value = JUDGE_SETTINGS["backtrack_type"]


def judged(fn):
    """Run `fn` under LOCK, starting from and returning to the judge's settings."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with LOCK:
            restore_judge_settings()
            try:
                return fn(*args, **kwargs)
            finally:
                restore_judge_settings()
    return wrapper


@dataclass
class Ensemble:
    """Everything `RNAfold -p` reports, plus the full pair probability matrix."""
    energy: float            # ensemble free energy (kcal/mol)
    bpp: np.ndarray          # (n, n) symmetric, bpp[i, j] = P(i pairs with j), 0-indexed
    centroid: str            # structure minimizing expected bp distance to the ensemble
    centroid_distance: float # expected bp distance of the centroid to the ensemble
    diversity: float         # expected bp distance between two structures from the ensemble
    mfe_frequency: float     # probability of the MFE structure in the ensemble


def _prep(seq):
    return seq.upper().replace("T", "U").encode()


@contextlib.contextmanager
def _quiet_stderr():
    """Hide C-level stderr, e.g. Vienna's "bases i and j can't pair!" for every such pair."""
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _energy(seq, structure):
    # Vienna calls exit() on a length mismatch, which would kill Python, so check here.
    if len(seq) != len(structure):
        raise ValueError(f"sequence length {len(seq)} != structure length {len(structure)}")
    with _quiet_stderr():
        return _lib.energy_of_struct(_prep(seq), structure.encode())


def _energy_d2(seq, structure):
    _dangles.value = 2
    try:
        return _energy(seq, structure)
    finally:
        _dangles.value = 1


def _kT():
    return (_temperature.value + 273.15) * 1.98717 / 1000


@judged
def fold(seq):
    """MFE structure and energy: (dot-bracket, kcal/mol)."""
    s = _prep(seq)
    buf = ctypes.create_string_buffer(len(s) + 1)
    mfe = _lib.fold(s, buf)
    return buf.value.decode(), round(mfe, 2)


@judged
def energy(seq, structure):
    """Free energy of `seq` folded into `structure` (kcal/mol, -d1 like `fold`)."""
    return round(_energy(seq, structure), 2)


_eos_debug = ctypes.c_int.in_dll(_lib, "eos_debug")
_LOOP_LINE = re.compile(r"(External loop|Interior loop|Hairpin  loop|Multi    loop)\s*"
                        r"(?:\(\s*(\d+),\s*(\d+)\)\s*\w\w)?(?:;\s*\(\s*(\d+),\s*(\d+)\)\s*\w\w)?\s*:\s*(-?\d+)")


@judged
def loop_energies(seq, structure):
    """Energy of `seq` folded into `structure`, split into Vienna's loop terms (-d1, as `energy`):
    a list of (kind, closing pair, inner pair, kcal/mol) with 0-based pairs. kind is "external"
    (pairs None), "stack" (two stacked pairs), "interior" (interior loop or bulge, closing and
    inner pair), "hairpin" or "multi" (inner None). The terms sum to energy(seq, structure)."""
    if len(seq) != len(structure):
        raise ValueError(f"sequence length {len(seq)} != structure length {len(structure)}")
    _libc.fflush(None)
    saved = os.dup(1)
    with tempfile.TemporaryFile() as out:
        os.dup2(out.fileno(), 1)
        _eos_debug.value = 1
        try:
            with _quiet_stderr():
                _lib.energy_of_struct(_prep(seq), structure.encode())
            _libc.fflush(None)
        finally:
            _eos_debug.value = 0
            os.dup2(saved, 1)
            os.close(saved)
        out.seek(0)
        text = out.read().decode()
    terms = []
    for m in _LOOP_LINE.finditer(text):
        kind, i, j, p, q, e = m.groups()
        pair = (int(i) - 1, int(j) - 1) if i else None
        inner = (int(p) - 1, int(q) - 1) if p else None
        kind = {"External loop": "external", "Hairpin  loop": "hairpin", "Multi    loop": "multi"}.get(kind)
        if kind is None:
            kind = "stack" if inner == (pair[0] + 1, pair[1] - 1) else "interior"
        terms.append((kind, pair, inner, int(e) / 100))
    return terms

_lib.inverse_fold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.inverse_fold.restype = ctypes.c_float
_give_up = ctypes.c_int.in_dll(_lib, "give_up")


_symbolset = ctypes.c_void_p.in_dll(_lib, "symbolset")


@judged
def inverse_fold(start, structure, locked=(), alphabet="AUGC", give_up=False, seed=None):
    """RNAinverse's adaptive walk (MFE mode) from `start` toward `structure`: (sequence, distance),
    distance 0 if the sequence's MFE structure is `structure`. Positions in `locked` are never
    mutated; mutations draw from `alphabet`; give_up stops at the first substructure that fails.
    seed sets the library's random stream (xsubi). Can take minutes on long targets."""
    if len(start) != len(structure):
        raise ValueError(f"start length {len(start)} != structure length {len(structure)}")
    chars = list(_prep(start).decode())
    for k in locked:
        chars[k] = chars[k].lower()  # RNAinverse keeps lowercase positions fixed
    if seed is not None:
        for t in range(3):
            _xsubi[t] = (int(seed) >> (16 * t)) & 0xFFFF
    _give_up.value = 1 if give_up else 0
    saved = _symbolset.value
    alpha = ctypes.create_string_buffer(alphabet.upper().encode(), 21)
    _symbolset.value = ctypes.addressof(alpha)
    buf = ctypes.create_string_buffer("".join(chars).encode(), len(start) + 1)
    _ints["inv_verbose"].value = 1  # prints the piece it failed on (sequence, substructure)
    try:
        dist, text = _capture_stdout(lambda: _lib.inverse_fold(buf, structure.encode()))
    finally:
        _symbolset.value = saved
    seq = buf.value.decode().upper()
    piece = None
    lines = text.split()
    if dist > 0 and len(lines) >= 2:
        wseq, wst = lines[-2].upper(), lines[-1]
        at = next((i for i in range(len(structure) - len(wst) + 1)
                   if structure[i:i + len(wst)] == wst and seq[i:i + len(wseq)] == wseq), None)
        piece = (at, wseq, wst)
    return seq, int(round(dist)), piece


@judged
def partition(seq):
    """Partition function: ensemble energy, pair probabilities, centroid, diversity."""
    s = _prep(seq)
    n = len(s)
    mfe_d2 = _energy_d2(seq, fold(seq)[0])

    # Same scaling RNAfold uses to avoid overflow (sfact = 1.07).
    _pf_scale.value = math.exp(-(1.07 * mfe_d2) / _kT() / n)
    _lib.init_pf_fold(n)
    try:
        buf = ctypes.create_string_buffer(n + 1)
        energy = _lib.pf_fold(s, buf)

        iindx = np.ctypeslib.as_array(_iindx, shape=(n + 1,))
        pr = np.ctypeslib.as_array(_pr, shape=((n + 1) * (n + 2) // 2,))
        i, j = np.triu_indices(n, k=1)
        bpp = np.zeros((n, n))
        bpp[i, j] = pr[iindx[i + 1] - (j + 1)]
        bpp += bpp.T

        dist = ctypes.c_double()
        ptr = _lib.centroid(n, ctypes.byref(dist))
        centroid = ctypes.string_at(ptr).decode()
        _libc.free(ctypes.c_void_p(ptr))

        return Ensemble(
            energy=energy,
            bpp=bpp,
            centroid=centroid,
            centroid_distance=dist.value,
            diversity=_lib.mean_bp_dist(n),
            mfe_frequency=math.exp((energy - mfe_d2) / _kT()),
        )
    finally:
        _lib.free_pf_arrays()


@judged
def probability(seq, structure, ensemble_energy):
    """Boltzmann probability of `structure`, given the ensemble energy from `partition(seq)`."""
    return math.exp((ensemble_energy - _energy_d2(seq, structure)) / _kT())


# ---- Analysis tools (used by core.api). Each runs under LOCK from the judge's settings, with
# optional variant settings for that call only (see variant()). -------------------------------

import select as _select
import signal as _signal

SETTING_NAMES = {"temperature": "temperature", "dangles": "dangles", "no_lonely_pairs": "noLonelyPairs",
                 "no_gu": "noGU", "no_closing_gu": "no_closingGU", "tetraloops": "tetra_loop"}
_lib.update_fold_params.argtypes = []


def variant(settings):
    """Apply variant model settings (keys of SETTING_NAMES) for the current judged call. The
    judged wrapper restores the judge's settings and parameters afterwards."""
    if not settings:
        return
    bad = set(settings) - set(SETTING_NAMES)
    if bad:
        raise ValueError(f"unknown settings {sorted(bad)}; allowed: {sorted(SETTING_NAMES)}")
    for k, v in settings.items():
        name = SETTING_NAMES[k]
        if name == "temperature":
            _temperature.value = float(v)
        else:
            if name == "dangles" and v not in (0, 1, 2, 3):
                raise ValueError("dangles must be 0, 1, 2 or 3")
            _ints[name].value = int(v)
    _lib.update_fold_params()


def _restore_params():
    """Rebuild the energy parameters for the judge's settings (after a variant call)."""
    _lib.update_fold_params()


def judged_variant(fn):
    """Like judged, for functions taking settings=...: applies them, then restores the judge's
    settings and parameters."""
    @wraps(fn)
    def wrapper(*args, settings=None, **kwargs):
        with LOCK:
            restore_judge_settings()
            try:
                variant(settings)
                return fn(*args, **kwargs)
            finally:
                restore_judge_settings()
                if settings:
                    _restore_params()
    return wrapper


@judged_variant
def fold_variant(seq):
    s = _prep(seq)
    buf = ctypes.create_string_buffer(len(s) + 1)
    mfe = _lib.fold(s, buf)
    return buf.value.decode(), round(mfe, 2)


@judged_variant
def energy_variant(seq, structure):
    return round(_energy(seq, structure), 2)


def _loop_terms_raw(seq, structure):
    return loop_energies.__wrapped__(seq, structure)


@judged_variant
def loop_energies_variant(seq, structure):
    return _loop_terms_raw(seq, structure)



# fold.c (the judge's fold) allocates the global `base_pair` once and keeps using it. cofold.c
# (cofold, zukersubopt) and alifold.c free it and install their own (sized for their input); Lfold.c
# writes into it and frees it. So each of those runs with its own buffer and the judge's pointer is
# put back afterwards: the judge's buffer is never freed, resized or written by an analysis tool.
_base_pair = ctypes.c_void_p.in_dll(_lib, "base_pair")
_libc.calloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_libc.calloc.restype = ctypes.c_void_p
_lib.free_co_arrays.argtypes = []


@contextlib.contextmanager
def _own_base_pair(n=0):
    """n > 0: hand the call a fresh buffer for n nt that it frees itself (Lfold); n == 0: NULL, so
    the call allocates its own and its free_*_arrays releases it (cofold, zuker, alifold)."""
    saved = _base_pair.value
    _base_pair.value = _libc.calloc(n + 2, 8) if n else None  # struct bond is two ints
    try:
        yield
    finally:
        _base_pair.value = saved

class LibraryError(RuntimeError):
    """ViennaRNA 1.8.5 reported an internal error (its nrerror() exits the process)."""


def in_child(fn, *args, **kwargs):
    """Run fn(*args, **kwargs) in a forked child and return its result (pickled over a pipe), so a
    library error that exits (nrerror) only ends the child. Raises LibraryError with the library's
    message if the child exits without a result."""
    import pickle
    r, w = os.pipe()
    er, ew = os.pipe()
    with LOCK:  # fork while holding the lock (the child must never inherit it held elsewhere)
        pid = os.fork()
    if pid == 0:
        os.close(r)
        os.close(er)
        try:
            import faulthandler
            faulthandler.disable()
            os.dup2(ew, 2)
            data = pickle.dumps(fn(*args, **kwargs))
            os.write(w, len(data).to_bytes(8, "little"))
            mv = memoryview(data)
            while mv:
                mv = mv[os.write(w, mv):]
        finally:
            os._exit(0)
    os.close(w)
    os.close(ew)
    chunks = []
    while chunk := os.read(r, 1 << 20):
        chunks.append(chunk)
    err = b""
    while chunk := os.read(er, 1 << 16):
        err += chunk
    os.close(r)
    os.close(er)
    os.waitpid(pid, 0)
    data = b"".join(chunks)
    if len(data) < 8:
        msg = " ".join(err.decode(errors="replace").split()) or "no message"
        raise LibraryError(f"ViennaRNA 1.8.5 failed: {msg}")
    return pickle.loads(data[8:])


# -- partition function, MEA, sampling, profiles ------------------------------------------------

class _PList(ctypes.Structure):
    _fields_ = [("i", ctypes.c_int), ("j", ctypes.c_int), ("p", ctypes.c_float)]


_lib.MEA.argtypes = [ctypes.POINTER(_PList), ctypes.c_char_p, ctypes.c_double]
_lib.MEA.restype = ctypes.c_float
_lib.pbacktrack.argtypes = [ctypes.c_char_p]
_lib.pbacktrack.restype = ctypes.c_void_p
_lib.Make_bp_profile.argtypes = [ctypes.c_int]
_lib.Make_bp_profile.restype = ctypes.POINTER(ctypes.c_float)
_lib.free_profile.argtypes = [ctypes.POINTER(ctypes.c_float)]
_xsubi = (ctypes.c_ushort * 3).in_dll(_lib, "xsubi")


def _pf_forward(seq):
    """Run the partition function (arrays left allocated; caller must free_pf_arrays)."""
    s = _prep(seq)
    n = len(s)
    mfe_d2 = _energy_d2(seq, fold.__wrapped__(seq)[0])
    _pf_scale.value = math.exp(-(1.07 * mfe_d2) / _kT() / n)
    _lib.init_pf_fold(n)
    buf = ctypes.create_string_buffer(n + 1)
    energy = _lib.pf_fold(s, buf)
    return energy, mfe_d2


@judged_variant
def partition_full(seq, mea_gamma=None, profile=False):
    """Partition function with the pair matrix, centroid, diversity, MFE frequency, optionally an
    MEA structure and the bp profile, all from one forward/backward pass."""
    s = _prep(seq)
    n = len(s)
    energy, mfe_d2 = _pf_forward(seq)
    try:
        iindx = np.ctypeslib.as_array(_iindx, shape=(n + 1,))
        pr = np.ctypeslib.as_array(_pr, shape=((n + 1) * (n + 2) // 2,))
        i, j = np.triu_indices(n, k=1)
        bpp = np.zeros((n, n))
        bpp[i, j] = pr[iindx[i + 1] - (j + 1)]
        bpp += bpp.T
        dist = ctypes.c_double()
        ptr = _lib.centroid(n, ctypes.byref(dist))
        cen = ctypes.string_at(ptr).decode()
        _libc.free(ctypes.c_void_p(ptr))
        out = dict(energy=energy, bpp=bpp, centroid=cen, centroid_distance=dist.value,
                   diversity=_lib.mean_bp_dist(n), mfe_frequency=math.exp((energy - mfe_d2) / _kT()))
        if profile:
            P = _lib.Make_bp_profile(n)
            out["profile"] = [(P[k * 3 + 1], P[k * 3 + 2], P[k * 3 + 0]) for k in range(1, n + 1)]
            _lib.free_profile(P)
        if mea_gamma is not None:
            ii, jj = np.nonzero(np.triu(bpp, 1) >= 1e-4 / (1 + mea_gamma))  # RNAfold -MEA's pair list
            pl = (_PList * (len(ii) + 1))()
            for k, (a, b) in enumerate(zip(ii, jj)):
                pl[k].i, pl[k].j, pl[k].p = int(a) + 1, int(b) + 1, float(bpp[a, b])
            pl[len(ii)].i = pl[len(ii)].j = 0
            buf = ctypes.create_string_buffer(b"." * n, n + 1)
            ea = _lib.MEA(pl, buf, float(mea_gamma))
            out["mea"] = (buf.value.decode(), float(ea))
        return out
    finally:
        _lib.free_pf_arrays()


@judged_variant
def sample_structures(seq, k, seed=None):
    """k structures from the Boltzmann ensemble (stochastic backtracking)."""
    if seed is not None:
        for t in range(3):
            _xsubi[t] = (int(seed) >> (16 * t)) & 0xFFFF
    _ints["st_back"].value = 1  # pf_fold keeps the arrays pbacktrack needs
    _pf_forward(seq)
    try:
        out = []
        for _ in range(int(k)):
            ptr = _lib.pbacktrack(_prep(seq))
            out.append(ctypes.string_at(ptr).decode())
            _libc.free(ctypes.c_void_p(ptr))
        return out
    finally:
        _lib.free_pf_arrays()


# -- suboptimals (streamed from a child process), Zuker suboptimals -----------------------------

class _Solution(ctypes.Structure):
    _fields_ = [("energy", ctypes.c_float), ("structure", ctypes.c_void_p)]


_lib.subopt.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
_lib.subopt.restype = ctypes.POINTER(_Solution)
_libc.fdopen.argtypes = [ctypes.c_int, ctypes.c_char_p]
_libc.fdopen.restype = ctypes.c_void_p
_libc.fclose.argtypes = [ctypes.c_void_p]
_libc.setvbuf.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t]
_subopt_sorted = ctypes.c_int.in_dll(_lib, "subopt_sorted")
_print_energy = ctypes.c_double.in_dll(_lib, "print_energy")
_lib.zukersubopt.argtypes = [ctypes.c_char_p]
_lib.zukersubopt.restype = ctypes.POINTER(_Solution)


def suboptimal(seq, delta, max_structures, max_seconds, settings=None):
    """Structures within `delta` kcal/mol of the MFE, streamed from a forked child running
    Vienna's subopt (unsorted enumeration order); the parent stops reading at max_structures or
    max_seconds and kills the child. Returns (list of (structure, energy), truncated)."""
    r, w = os.pipe()
    with LOCK:  # fork while holding the lock (the child must never inherit it held elsewhere)
        pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            import faulthandler
            faulthandler.disable()  # subopt may abort in its final cleanup; nothing to report
            restore_judge_settings()
            variant(settings)
            _subopt_sorted.value = 0
            _print_energy.value = delta + 0.001  # as RNAsubopt: drop structures re-evaluated (d1/d3) above the band
            fp = _libc.fdopen(w, b"w")
            # line-buffered: 1.8.5's subopt can abort in its final cleanup (invalid free), which
            # would otherwise lose the last buffered block of structures
            _libc.setvbuf(fp, None, 1, 0)  # _IOLBF
            s = _prep(seq)
            buf = ctypes.create_string_buffer(len(s) + 1)
            with _quiet_stderr():
                _lib.subopt(s, buf, int(round(delta * 100)), fp)
            _libc.fflush(None)
            _libc.fclose(fp)
        finally:
            os._exit(0)
    os.close(w)
    out, data, truncated, done = [], b"", False, False
    deadline = time.monotonic() + max_seconds
    header = True
    while not done:
        left = deadline - time.monotonic()
        ready, _, _ = _select.select([r], [], [], max(0.0, left))
        if not ready:
            truncated = True
            break
        chunk = os.read(r, 1 << 16)
        if not chunk:
            done = True
        data += chunk
        lines = data.split(b"\n")
        data = lines.pop() if not done else b""
        for line in lines + ([data] if done and data else []):
            parts = line.decode().split()
            if header:  # first line: sequence, MFE, delta
                header = False
                continue
            if len(parts) >= 2 and set(parts[0]) <= set("()."):
                out.append((parts[0], float(parts[1])))
                if len(out) >= max_structures:
                    truncated, done = True, True
                    break
    if not done or truncated:
        try:
            os.kill(pid, _signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.close(r)
    os.waitpid(pid, 0)
    return out, truncated


@judged_variant
def zuker(seq):
    """For every possible pair, the best structure containing it (deduplicated): (structure, energy)."""
    with _own_base_pair():
        try:
            sols = _lib.zukersubopt(_prep(seq))
        finally:
            _lib.free_co_arrays()
    out, k = [], 0
    while sols[k].structure:
        out.append((ctypes.string_at(sols[k].structure).decode(), round(sols[k].energy / 100, 2)))  # dcal/mol
        _libc.free(ctypes.c_void_p(sols[k].structure))
        k += 1
    _libc.free(ctypes.cast(sols, ctypes.c_void_p))
    return out


# -- constrained folding --------------------------------------------------------------------------

_fold_constrained = _ints["fold_constrained"]


@judged_variant
def fold_constrained(seq, constraint):
    """MFE under a Vienna 1.8.5 constraint string ('|' paired, 'x' unpaired, '<' pairs with a
    position downstream... as in RNAfold -C, '()' forced pairs)."""
    s = _prep(seq)
    _fold_constrained.value = 1
    buf = ctypes.create_string_buffer(constraint.encode(), len(s) + 1)
    with _quiet_stderr():
        mfe = _lib.fold(s, buf)
    return buf.value.decode(), round(mfe, 2)


# -- duplex, cofold ---------------------------------------------------------------------------

class _Duplex(ctypes.Structure):
    _fields_ = [("i", ctypes.c_int), ("j", ctypes.c_int), ("structure", ctypes.c_void_p), ("energy", ctypes.c_float)]


_lib.duplexfold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.duplexfold.restype = _Duplex
_lib.cofold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.cofold.restype = ctypes.c_float
_cut_point = ctypes.c_int.in_dll(_lib, "cut_point")


@judged_variant
def duplex(a, b):
    """Best intermolecular-only pairing of a with b: (structure 'a-part&b-part', energy, i, j),
    i = last paired position in a (1-based), j = first paired position in b (1-based)."""
    d = _lib.duplexfold(_prep(a), _prep(b))
    st = ctypes.string_at(d.structure).decode()
    _libc.free(ctypes.c_void_p(d.structure))
    return st, round(d.energy, 2), d.i, d.j


@judged_variant
def cofold(a, b):
    """Joint MFE structure of strands a and b (cut between them): (structure with '&', energy)."""
    s = _prep(a + b)
    _cut_point.value = len(a) + 1
    buf = ctypes.create_string_buffer(len(s) + 1)
    with _own_base_pair():
        try:
            mfe = _lib.cofold(s, buf)
        finally:
            _lib.free_co_arrays()
            _cut_point.value = -1
    st = buf.value.decode()
    return st[:len(a)] + "&" + st[len(a):], round(mfe, 2)


# -- unpaired probabilities and interaction (RNAup) -------------------------------------------

class _PuContrib(ctypes.Structure):
    _fields_ = [("H", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ("I", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ("M", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ("E", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ("length", ctypes.c_int), ("w", ctypes.c_int)]


class _Interact(ctypes.Structure):
    _fields_ = [("Pi", ctypes.POINTER(ctypes.c_double)), ("Gi", ctypes.POINTER(ctypes.c_double)),
                ("Gikjl", ctypes.c_double), ("Gikjl_wo", ctypes.c_double), ("i", ctypes.c_int),
                ("k", ctypes.c_int), ("j", ctypes.c_int), ("l", ctypes.c_int), ("length", ctypes.c_int)]


_lib.pf_unstru.argtypes = [ctypes.c_char_p, ctypes.c_int]
_lib.pf_unstru.restype = ctypes.POINTER(_PuContrib)
_lib.free_pu_contrib.argtypes = [ctypes.POINTER(_PuContrib)]
_lib.pf_interact.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_PuContrib), ctypes.POINTER(_PuContrib),
                             ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
_lib.pf_interact.restype = ctypes.POINTER(_Interact)
_lib.free_interact.argtypes = [ctypes.POINTER(_Interact)]


def _unpaired_contrib(seq, max_w):
    _pf_forward(seq)
    try:
        return _lib.pf_unstru(_prep(seq), int(max_w))
    finally:
        _lib.free_pf_arrays()


@judged_variant
def unpaired_probabilities(seq, max_w):
    """P(positions i..i+u-1 all unpaired) for u = 1..max_w: dict {(i, u): p}, 0-based i."""
    pc = _unpaired_contrib(seq, max_w)
    try:
        c, n, out = pc.contents, len(seq), {}
        for i in range(1, n + 1):
            for u in range(0, max_w):
                if i + u > n:
                    break
                out[(i - 1, u + 1)] = c.H[i][u] + c.I[i][u] + c.M[i][u] + c.E[i][u]
        return out
    finally:
        _lib.free_pu_contrib(pc)


@judged_variant
def interaction(longer, shorter, max_w):
    """RNAup interaction of `longer` with `shorter` (opening cost of the region in `longer`
    included): dict(energy, energy_without_opening, region_long=(k, i), region_short=(j, l)),
    1-based inclusive regions as Vienna reports them."""
    pc = _unpaired_contrib(longer, max_w)
    try:
        it = _lib.pf_interact(_prep(longer), _prep(shorter), pc, None, int(max_w), None, 0, 0)
        try:
            x = it.contents
            return dict(energy=x.Gikjl, energy_without_opening=x.Gikjl_wo, region_long=(x.k, x.i),
                        region_short=(x.j, x.l))
        finally:
            _lib.free_interact(it)
    finally:
        _lib.free_pu_contrib(pc)


# -- local folding ----------------------------------------------------------------------------

_lib.Lfold.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
_lib.Lfold.restype = ctypes.c_float
_lib.pfl_fold.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.pfl_fold.restype = ctypes.POINTER(_PList)
_LFOLD_LINE = re.compile(r"^\s*(\.?[().]+)\s+\(\s*(-?\d+\.\d+)\)\s+(\d+)\s*$")


def _capture_stdout(fn):
    _libc.fflush(None)
    saved = os.dup(1)
    with tempfile.TemporaryFile() as out:
        os.dup2(out.fileno(), 1)
        try:
            with _quiet_stderr():
                res = fn()
            _libc.fflush(None)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        out.seek(0)
        return res, out.read().decode()


@judged_variant
def local_fold(seq, max_span):
    """Lfold: locally stable structures with pairs spanning at most max_span: list of
    (start (0-based), structure, energy)."""
    s = _prep(seq)
    buf = ctypes.create_string_buffer(len(s) + 1)
    with _own_base_pair(len(s)):
        _, text = _capture_stdout(lambda: _lib.Lfold(s, buf, int(max_span)))
    out = []
    for line in text.splitlines():
        m = _LFOLD_LINE.match(line)
        if m:
            st, e, start = m.groups()
            if st.startswith(".") and st.count("(") and st[0] == ".":
                pass
            out.append((int(start) - 1, st, float(e)))
    return out


@judged_variant
def local_pair_probabilities(seq, window, max_span, cutoff):
    """RNAplfold: pair probabilities averaged over windows of size `window` with pair span <=
    max_span, those >= cutoff: list of (i, j, p), 0-based."""
    n = len(seq)
    if n < 5:
        return []
    window = min(int(window), n)          # as RNAplfold clamps them
    max_span = min(int(max_span), window)
    dpp = ctypes.c_void_p(None)           # pfl_fold reads *dpp2 (NULL: no dependency output)
    _pf_scale.value = -1
    pl = _lib.pfl_fold(_prep(seq), window, max_span, float(cutoff), None, ctypes.byref(dpp), None, None)
    if not pl:
        return []
    out, k = [], 0
    while pl[k].i:
        out.append((pl[k].i - 1, pl[k].j - 1, float(pl[k].p)))
        k += 1
    _libc.free(ctypes.cast(pl, ctypes.c_void_p))
    return out


# -- refolding paths ----------------------------------------------------------------------------

class _Path(ctypes.Structure):
    _fields_ = [("en", ctypes.c_double), ("s", ctypes.c_void_p)]


_lib.find_saddle.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
_lib.find_saddle.restype = ctypes.c_int
_lib.get_path.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
_lib.get_path.restype = ctypes.POINTER(_Path)


@judged_variant
def refolding_path(seq, s1, s2, width):
    """findpath: (saddle energy, [(structure, energy), ...]) for a direct path s1 -> s2."""
    route = _lib.get_path(_prep(seq), s1.encode(), s2.encode(), int(width))
    path, k = [], 0
    while route[k].s:
        path.append((ctypes.string_at(route[k].s).decode(), round(route[k].en, 2)))
        _libc.free(ctypes.c_void_p(route[k].s))
        k += 1
    _libc.free(ctypes.cast(route, ctypes.c_void_p))
    saddle = max(e for _, e in path) if path else None
    return saddle, path


# -- structure distances and representations ----------------------------------------------------

for _f in ("b2HIT", "b2C", "b2Shapiro", "expand_Full", "expand_Shapiro", "add_root"):
    getattr(_lib, _f).argtypes = [ctypes.c_char_p]
    getattr(_lib, _f).restype = ctypes.c_void_p
_lib.make_tree.argtypes = [ctypes.c_char_p]
_lib.make_tree.restype = ctypes.c_void_p
_lib.tree_edit_distance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.tree_edit_distance.restype = ctypes.c_float
_lib.free_tree.argtypes = [ctypes.c_void_p]
_lib.Make_swString.argtypes = [ctypes.c_char_p]
_lib.Make_swString.restype = ctypes.c_void_p
_lib.string_edit_distance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.string_edit_distance.restype = ctypes.c_float
_lib.bp_distance.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.bp_distance.restype = ctypes.c_int
_edit_backtrack = ctypes.c_int.in_dll(_lib, "edit_backtrack")
_aligned_line = (ctypes.c_void_p * 4).in_dll(_lib, "aligned_line")


def _cstr(fn, arg):
    ptr = getattr(_lib, fn)(arg.encode())
    s = ctypes.string_at(ptr).decode()
    _libc.free(ctypes.c_void_p(ptr))
    return s


def represent(structure, kind):
    """RNAdistance representations: 'full' (expanded full tree), 'hit', 'coarse', 'weighted_coarse'
    (Shapiro), 'coarse_expanded'."""
    if kind == "full":
        return _cstr("expand_Full", structure)
    if kind == "hit":
        return _cstr("b2HIT", structure)
    if kind == "coarse":
        return _cstr("b2C", structure)
    if kind == "weighted_coarse":
        return _cstr("b2Shapiro", structure)
    if kind == "coarse_expanded":
        return _cstr("expand_Shapiro", _cstr("b2C", structure))
    raise ValueError(f"unknown representation {kind!r}")


# RNAdistance option letters -> representation used, as in Progs/RNAdistance.c
_DIST_REPR = {"f": "full", "h": "hit", "w": "weighted_coarse", "c": "coarse"}


@judged
def distance(s1, s2, kind, alignment):
    """RNAdistance: 'P' bp distance; 'f','h','w','c' tree edit distance of the full / HIT /
    weighted-coarse / coarse trees; 'F','H','W','C' string alignment distance of the same
    representations. Returns (distance, aligned lines or None)."""
    if kind == "P":
        return float(_lib.bp_distance(s1.encode(), s2.encode())), None
    rep = _DIST_REPR.get(kind.lower())
    if rep is None:
        raise ValueError("kind must be one of P f h w c F H W C")
    if rep == "full":
        a, b = represent(s1, "full"), represent(s2, "full")
    elif rep == "coarse":
        a, b = _cstr("expand_Shapiro", _cstr("b2C", s1)), _cstr("expand_Shapiro", _cstr("b2C", s2))
    else:
        a, b = represent(s1, rep), represent(s2, rep)
    _edit_backtrack.value = 1 if alignment else 0
    try:
        if kind.islower():
            t1, t2 = _lib.make_tree(a.encode()), _lib.make_tree(b.encode())
            d = _lib.tree_edit_distance(t1, t2)
            _lib.free_tree(t1)
            _lib.free_tree(t2)
        else:
            w1, w2 = _lib.Make_swString(a.encode()), _lib.Make_swString(b.encode())
            d = _lib.string_edit_distance(w1, w2)
            _libc.free(ctypes.c_void_p(w1))
            _libc.free(ctypes.c_void_p(w2))
        lines = None
        if alignment and _aligned_line[0]:
            lines = (ctypes.string_at(_aligned_line[0]).decode(), ctypes.string_at(_aligned_line[1]).decode())
        return float(d), lines
    finally:
        _edit_backtrack.value = 0


# -- ensemble profiles --------------------------------------------------------------------------

_lib.profile_edit_distance.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
_lib.profile_edit_distance.restype = ctypes.c_float
_lib.profile_aln.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_char_p]
_lib.profile_aln.restype = ctypes.c_float
_lib.set_paln_params.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]


def _profile_ptr(seq):
    _pf_forward(seq)
    try:
        return _lib.Make_bp_profile(len(seq))
    finally:
        _lib.free_pf_arrays()


@judged_variant
def profile_distance(a, b, alignment):
    """RNApdist: distance between the base-pairing profiles of two sequences' ensembles."""
    pa, pb = _profile_ptr(a), _profile_ptr(b)
    _edit_backtrack.value = 1 if alignment else 0
    try:
        d = _lib.profile_edit_distance(pa, pb)
        lines = None
        if alignment and _aligned_line[0]:
            lines = (ctypes.string_at(_aligned_line[0]).decode(), ctypes.string_at(_aligned_line[1]).decode())
        return float(d), lines
    finally:
        _edit_backtrack.value = 0
        _lib.free_profile(pa)
        _lib.free_profile(pb)


@judged_variant
def profile_align(a, b, gap_open, gap_ext, seq_weight, free_ends):
    """RNApaln: alignment score of two sequences using bases and pairing profiles; aligned lines."""
    pa, pb = _profile_ptr(a), _profile_ptr(b)
    _lib.set_paln_params(float(gap_open), float(gap_ext), float(seq_weight), int(free_ends))
    _edit_backtrack.value = 1
    try:
        score = _lib.profile_aln(pa, _prep(a), pb, _prep(b))
        lines = None
        if _aligned_line[0]:
            # as RNApaln prints them: sequence a, profile symbols a, sequence b, profile symbols b
            lines = tuple(ctypes.string_at(_aligned_line[k]).decode() for k in (2, 0, 3, 1))
        return float(score), lines
    finally:
        _edit_backtrack.value = 0
        _lib.free_profile(pa)
        _lib.free_profile(pb)


# -- alignment folding -----------------------------------------------------------------------

_lib.alifold.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_char_p]
_lib.alifold.restype = ctypes.c_float
_lib.free_alifold_arrays.argtypes = []
_lib.energy_of_alistruct.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_char_p, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_float)]
_lib.energy_of_alistruct.restype = ctypes.c_float


@judged_variant
def consensus_fold(seqs):
    """RNAalifold on equal-length sequences: (structure, total, free-energy part, covariation part)."""
    arr = (ctypes.c_char_p * (len(seqs) + 1))(*[_prep(s) for s in seqs], None)
    buf = ctypes.create_string_buffer(len(seqs[0]) + 1)
    parts = (ctypes.c_float * 2)()
    with _own_base_pair():
        try:
            with _quiet_stderr():
                total = _lib.alifold(arr, buf)
                st = buf.value.decode()
                free_part = _lib.energy_of_alistruct(arr, st.encode(), len(seqs), parts)
        finally:
            _lib.free_alifold_arrays()
    return st, round(total, 2), round(free_part, 2), round(total - free_part, 2)  # as RNAalifold prints them


# -- inverse folding, partition-function mode --------------------------------------------------

_lib.inverse_pf_fold.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.inverse_pf_fold.restype = ctypes.c_float
_final_cost = ctypes.c_float.in_dll(_lib, "final_cost")


@judged_variant
def inverse_pf_fold(start, structure, final_cost=0.0, locked=(), alphabet="AUGC", seed=None):
    """RNAinverse -Fp: adaptive walk lowering E(target) - ensemble energy. (sequence, cost)."""
    chars = list(_prep(start).decode())
    for k in locked:
        chars[k] = chars[k].lower()
    if seed is not None:
        for t in range(3):
            _xsubi[t] = (int(seed) >> (16 * t)) & 0xFFFF
    _final_cost.value = float(final_cost)
    saved = _symbolset.value
    alpha = ctypes.create_string_buffer(alphabet.upper().encode(), 21)
    _symbolset.value = ctypes.addressof(alpha)
    buf = ctypes.create_string_buffer("".join(chars).encode(), len(start) + 1)
    try:
        with _quiet_stderr():
            cost = _lib.inverse_pf_fold(buf, structure.encode())
        return buf.value.decode().upper(), float(cost)
    finally:
        _symbolset.value = saved
        _final_cost.value = 0.0


# -- energy parameters as the energy code uses them (scale_parameters at the current temperature) --

_NB, _ML = 7, 30


class _ParamT(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int),
                ("stack", ctypes.c_int * (_NB + 1) * (_NB + 1)),
                ("hairpin", ctypes.c_int * 31),
                ("bulge", ctypes.c_int * (_ML + 1)),
                ("internal_loop", ctypes.c_int * (_ML + 1)),
                ("mismatchI", ctypes.c_int * 5 * 5 * (_NB + 1)),
                ("mismatchH", ctypes.c_int * 5 * 5 * (_NB + 1)),
                ("mismatchM", ctypes.c_int * 5 * 5 * (_NB + 1)),
                ("dangle5", ctypes.c_int * 5 * (_NB + 1)),
                ("dangle3", ctypes.c_int * 5 * (_NB + 1)),
                ("int11", ctypes.c_int * 5 * 5 * (_NB + 1) * (_NB + 1)),
                ("int21", ctypes.c_int * 5 * 5 * 5 * (_NB + 1) * (_NB + 1)),
                ("int22", ctypes.c_int * 5 * 5 * 5 * 5 * (_NB + 1) * (_NB + 1)),
                ("F_ninio", ctypes.c_int * 5),
                ("lxc", ctypes.c_double),
                ("MLbase", ctypes.c_int),
                ("MLintern", ctypes.c_int * (_NB + 1)),
                ("MLclosing", ctypes.c_int),
                ("TerminalAU", ctypes.c_int),
                ("DuplexInit", ctypes.c_int),
                ("TETRA_ENERGY", ctypes.c_int * 200),
                ("Tetraloops", ctypes.c_char * 1401),
                ("Triloop_E", ctypes.c_int * 40),
                ("Triloops", ctypes.c_char * 241),
                ("temperature", ctypes.c_double)]


_lib.scale_parameters.argtypes = []
_lib.scale_parameters.restype = ctypes.POINTER(_ParamT)
_MAX_NINIO = ctypes.c_int.in_dll(_lib, "MAX_NINIO")


@judged_variant
def raw_params():
    """The parameter set (dcal/mol ints, Vienna's index order: pair types 1 CG, 2 GC, 3 GU, 4 UG,
    5 AU, 6 UA; bases 1 A, 2 C, 3 G, 4 U) at the current settings, as the energy code uses it."""
    p = _lib.scale_parameters().contents
    arr = lambda name: np.ctypeslib.as_array(getattr(p, name)).copy()
    out = {k: arr(k) for k in ("stack", "hairpin", "bulge", "internal_loop", "mismatchI", "mismatchH", "mismatchM",
                               "dangle5", "dangle3", "int11", "int21", "int22", "F_ninio", "MLintern", "TETRA_ENERGY",
                               "Triloop_E")}
    out.update(lxc=p.lxc, MLbase=p.MLbase, MLclosing=p.MLclosing, TerminalAU=p.TerminalAU, DuplexInit=p.DuplexInit,
               Tetraloops=p.Tetraloops.decode(), Triloops=p.Triloops.decode(), temperature=p.temperature,
               MAX_NINIO=_MAX_NINIO.value, tetra_loop=_ints["tetra_loop"].value, dangles=_ints["dangles"].value)
    return out


# -- melting curve (RNAheat) ------------------------------------------------------------------

_lib.update_pf_params.argtypes = [ctypes.c_int]
_K0, _GASCONST = 273.15, 1.98717


def _ddiff(f, h, m):
    """RNAheat's ddiff: second derivative of F by a least-squares parabola over 2m+1 points, in
    the same single-precision arithmetic as the C code."""
    f32 = np.float32
    A = f32(m * (m + 1) * (2 * m + 1) // 3)
    B = f32(m * (m + 1) * (2 * m + 1)) * f32(3 * m * m + 3 * m - 1) / 15.0  # float*float/double -> double
    B = f32(B)
    fp = f32(0.0)
    for i in range(2 * m + 1):
        fp = f32(fp + f32(f[i] * f32(A - f32((2 * m + 1) * (i - m) * (i - m)))))
    den = float(f32(f32(f32(A * A - f32(B * f32(2 * m + 1))) * f32(h)) * f32(h))) / 2.0
    return f32(float(fp) / den)


@judged_variant
def melting_curve(seq, t_min, t_max, step, m):
    """RNAheat: heat capacity C(T) = -T d2F/dT2 (kcal/(mol K)) from ensemble free energies F(T),
    the second derivative fit over 2m+1 points spaced `step` apart. Returns [(T, C), ...]."""
    s = _prep(seq)
    n = len(s)
    f32 = np.float32
    h = f32(step)
    _ints["do_backtrack"].value = 0
    _temperature.value = float(f32(t_min) - f32(m * h))
    buf = ctypes.create_string_buffer(n + 1)
    min_en = f32(_lib.fold(s, buf))
    kT = f32((_temperature.value + _K0) * _GASCONST / 1000)
    _pf_scale.value = math.exp(-(1.07 * float(min_en)) / float(kT) / n)
    _lib.init_pf_fold(n)
    try:
        F = [f32(0.0)] * (2 * m + 1)
        for i in range(2 * m + 1):
            F[i] = f32(_lib.pf_fold(s, None))
            _temperature.value += float(h)
            kT = f32((_temperature.value + _K0) * _GASCONST / 1000)
            _pf_scale.value = math.exp(-(float(f32(F[i] / f32(n))) + float(h) * 0.00727) / float(kT))
            _lib.update_pf_params(n)
        out = []
        while _temperature.value <= float(t_max) + m * float(h) + float(h):
            T = _temperature.value - m * float(h) - float(h)
            hc = f32(-float(_ddiff(F, h, m)) * (_temperature.value + _K0 - m * float(h) - float(h)))
            out.append((round(T, 4), float(hc)))
            F = F[1:] + [f32(_lib.pf_fold(s, None))]
            _temperature.value += float(h)
            kT = f32((_temperature.value + _K0) * _GASCONST / 1000)
            _pf_scale.value = math.exp(-(float(f32(F[-1] / f32(n))) + float(h) * 0.00727) / float(kT))
            _lib.update_pf_params(n)
        return out
    finally:
        _lib.free_pf_arrays()
