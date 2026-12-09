"""Tools for design programs: one plain function per tool (see tool_review.md).

Conventions shared by every function: positions are 0-based; pairs are (i, j) with i < j;
structures are dot-bracket strings; energies are kcal/mol. A quantity shared between tools is
returned as a plain object and passed into the functions that use it. Docstrings describe what a
function computes, its inputs and outputs, its cost and its caveats, neutrally.

Each tool is registered with `@tool(flag=..., default_on=...)`. A run's flags decide which tools a
program receives (as attributes of `model`); disabled tools are absent and rejected by the
program checker. Functions that use the ViennaRNA 1.8.5 library go through core._vienna, which
serializes calls and restores the judge's settings after each one, so no tool can change what
the judge computes.
"""
import json
import math
import re
import os
import select
import signal

from core import _vienna
from core.structure import CANONICAL

# Flags (all checked per run): existing inverse-folding tools, energy models other than the
# judge's ViennaRNA 1.8.5, LLM calls from inside the program.
FLAGS = {"allow_existing": True, "allow_other_engines": True, "allow_llm": False}
TOOLS = {}  # name -> dict(fn, flag, default_on)


def tool(flag=None, default_on=True):
    """Register a function as a tool. flag: the run flag (or tuple of flags, all required) that must
    be on for it to be offered (None: always available). default_on: offered unless a run's config
    turns it off."""
    flags = () if flag is None else ((flag,) if isinstance(flag, str) else tuple(flag))

    def register(fn):
        TOOLS[fn.__name__] = dict(fn=fn, flags=flags, flag=" + ".join(flags) or None, default_on=default_on)
        return fn
    return register


def enabled_tools(flags=None, overrides=None):
    """Names of the tools a run with these flags (and per-tool on/off overrides) receives."""
    flags = {**FLAGS, **(flags or {})}
    overrides = overrides or {}
    return sorted(name for name, t in TOOLS.items()
                  if overrides.get(name, t["default_on"]) and all(flags.get(f, False) for f in t["flags"]))


# ---- shared checks --------------------------------------------------------------------------

def structure_pairs(structure):
    """The pairs of a dot-bracket structure; ValueError if it is malformed (characters other than
    '(', ')', '.', or unbalanced brackets). Never passes a malformed structure to Vienna, which
    would exit the process."""
    if set(structure) - set("()."):
        raise ValueError("structure must contain only '(', ')' and '.'")
    pairs, stack = [], []
    for i, c in enumerate(structure):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                raise ValueError(f"unbalanced structure: unmatched ')' at {i}")
            pairs.append((stack.pop(), i))
    if stack:
        raise ValueError(f"unbalanced structure: unmatched '(' at {stack[-1]}")
    return sorted(pairs)


def _check_seq(seq, structure):
    if set(seq) - set("ACGU"):
        raise ValueError("sequence must contain only A, C, G and U")
    if len(seq) != len(structure):
        raise ValueError(f"sequence length {len(seq)} != structure length {len(structure)}")


def impossible_pairs(seq, structure):
    """Pairs of `structure` that `seq` can't form (only A-U, U-A, G-C, C-G, G-U and U-G pair)."""
    _check_seq(seq, structure)
    return [(i, j) for i, j in structure_pairs(structure) if seq[i] + seq[j] not in CANONICAL]


# Variant model settings accepted by the ViennaRNA 1.8.5 analysis tools (settings=...). The judge
# always uses the defaults; a call's settings apply to that call only.
SETTINGS_DOC = (
    "Most ViennaRNA 1.8.5 tools take `settings=None` or a dict that changes the energy model for "
    "that call only: `temperature` (C, default 37), `dangles` (0, 1, 2 or 3; default 1), "
    "`no_lonely_pairs` (0/1, default 0: forbid helices of one pair), `no_gu` (0/1, default 0: "
    "forbid G-U pairs), `no_closing_gu` (0/1, default 0: forbid G-U pairs closing a loop), "
    "`tetraloops` (0/1, default 1: special tetraloop bonuses). The defaults are the judge's model; "
    "the judge (model.evaluate) always uses them, whatever settings other calls used. dangles "
    "controls how unpaired bases next to helices are scored: 0 none; 1 (the judge) each unpaired "
    "base used at most once, by the more favourable neighbour; 2 every helix end always gets both "
    "neighbours; 3 like 1 plus coaxial stacking. The partition-function tools (partition, sample, "
    "unpaired/interaction, local pair probabilities, profiles, melting curve, inverse_pf_fold) "
    "support only dangles 0 and 2 in 1.8.5: with dangles 1 or 3 they compute with dangles 2, so "
    "their energies and probabilities are for a slightly different model than the judge's MFE.")


def _check_bases(seq, extra=""):
    if not seq or set(seq) - set("ACGU" + extra):
        raise ValueError("sequence must be non-empty and contain only A, C, G and U")


def _pf_dangles(settings):
    """The dangles setting the 1.8.5 partition function actually computes with."""
    d = (settings or {}).get("dangles", 1)
    return 0 if d == 0 else 2


def _kT(settings):
    return ((settings or {}).get("temperature", 37.0) + 273.15) * 1.98717 / 1000.0


def _in_child(fn, max_seconds):
    """Run fn() in a forked child, returning (result, finished). Stopped (SIGKILL) after
    max_seconds of wall-clock time; result must be JSON-serializable."""
    r, w = os.pipe()
    with _vienna.LOCK:  # fork while holding the lock, so the child never inherits it held by another thread
        pid = os.fork()
    if pid == 0:  # child: run, send the result, exit without cleanup
        os.close(r)
        try:
            os.write(w, json.dumps(fn()).encode())
        finally:
            os._exit(0)
    os.close(w)
    ready, _, _ = select.select([r], [], [], max(0.0, max_seconds))
    data = b""
    if ready:
        while chunk := os.read(r, 65536):
            data += chunk
    else:
        os.kill(pid, signal.SIGKILL)
    os.close(r)
    os.waitpid(pid, 0)
    return (json.loads(data), True) if data else (None, False)


# ---- ViennaRNA 1.8.5 (the judge's own library) -----------------------------------------------

@tool()
def vienna185_energy(seq, structure, settings=None):
    """Free energy (kcal/mol) of `seq` folded into the given `structure` (any structure: the
    target, a rival, a made-up one), with the judge's ViennaRNA 1.8.5 model (Turner 1999, 37 C,
    dangles 1) or the given settings. No folding: one energy evaluation, linear in length (about
    0.01 ms at 100-400 nt, several hundred times cheaper than a fold). Returns inf if the structure
    contains a pair the sequence can't form. Raises ValueError for a malformed structure or a
    length mismatch."""
    if impossible_pairs(seq, structure):
        return float("inf")
    if settings:
        return _vienna.energy_variant(seq, structure, settings=settings)
    return _vienna.energy(seq, structure)


@tool()
def vienna185_loop_energies(seq, structure, settings=None):
    """vienna185_energy split into ViennaRNA 1.8.5's loop terms: a list of LoopTerm(kind, closing,
    inner, energy, positions). kind: "external", "stack" (two stacked pairs), "interior" (interior
    loops and bulges), "hairpin" or "multi". closing / inner: the term's pairs (None where not
    applicable). positions: every position whose base this term's energy depends on (from the
    1.8.5 code: stacks and bulges depend on their pairs; interior loops also on the mismatch bases
    next to the pairs; hairpins of 3 on the closing pair, of 4 on all six bases, larger on the
    pair and the first and last loop bases; multiloops and the external loop on every pair touching
    the loop and the unpaired bases next to them). The terms sum to vienna185_energy (with the same
    settings). Cost: about one energy evaluation (0.1-0.2 ms). Raises ValueError if the structure contains a pair the sequence can't
    form, or is malformed."""
    from core.oracle import LoopTerm, term_positions
    from core.structure import pair_table
    bad = impossible_pairs(seq, structure)
    if bad:
        raise ValueError(f"the sequence can't form pairs {bad[:5]} of this structure "
                         f"(only A-U, G-C and G-U pair), so it has no loop energies")
    pt = pair_table(structure)
    terms = (_vienna.loop_energies_variant(seq, structure, settings=settings) if settings
             else _vienna.loop_energies(seq, structure))
    return [LoopTerm(k, c, i, e, term_positions(k, c, i, pt)) for k, c, i, e in terms]


@tool(flag="allow_existing")
def vienna185_inverse_fold(start, target, max_seconds, region=None, locked=(), alphabet="AUGC", give_up=False,
                           seed=0):
    """ViennaRNA 1.8.5's RNAinverse (MFE mode): an adaptive walk from `start` toward `target`,
    designing the target's closed substructures innermost first and mutating positions in wrong
    pairs and their neighbours until no single mutation lowers the bp distance. Stopped after
    `max_seconds` of wall-clock time (the walk runs in a forked child process).
    region=(lo, hi) with lo paired to hi in `target` redesigns only start[lo:hi+1] against
    target[lo:hi+1]. locked: positions never mutated. alphabet: the bases mutations draw from
    (pairs are always made canonical). give_up=True stops at the first substructure the walk
    can't solve instead of continuing. seed: the walk's random stream (same inputs and seed give
    the same result).
    Returns dict(sequence, finished, distance, failing_piece): sequence is the walk's sequence (or
    `start` unchanged if it was stopped before finishing); distance is the bp distance the walk
    reports for its final sequence (0: its MFE structure is the target; None if not finished);
    failing_piece is None, or dict(start, end, sequence, structure) for the last substructure the
    walk failed on (0-based inclusive positions in the full target, None if it can't be located).
    The returned sequence is not evaluated: pass it to model.evaluate. Cost: from milliseconds on
    short targets to minutes on 300+ nt."""
    _check_seq(start, target)
    pt_pairs = dict(structure_pairs(target))
    lo, hi = region if region else (0, len(target) - 1)
    if region and pt_pairs.get(lo) != hi:
        raise ValueError("region must be (lo, hi) with lo paired to hi in the target")
    if not alphabet or set(alphabet.upper()) - set("ACGU"):
        raise ValueError("alphabet must be a non-empty subset of ACGU")
    sub_locked = [k - lo for k in locked if lo <= k <= hi]
    res, finished = _in_child(lambda: _vienna.inverse_fold(start[lo:hi + 1], target[lo:hi + 1], sub_locked,
                                                           alphabet, give_up, seed), max_seconds)
    if not finished:
        return dict(sequence=start, finished=False, distance=None, failing_piece=None)
    seq, dist, piece = res
    fp = None
    if piece:
        at, wseq, wst = piece
        fp = dict(start=None if at is None else at + lo, end=None if at is None else at + lo + len(wst) - 1,
                  sequence=wseq, structure=wst)
    return dict(sequence=start[:lo] + seq + start[hi + 1:], finished=True, distance=dist, failing_piece=fp)


@tool()
def vienna185_fold(seq, settings=None):
    """ViennaRNA 1.8.5 minimum free energy fold: (structure, energy). With settings=None this is
    the same computation the judge runs, but it is not an evaluation: it is not recorded, can't
    make a solution, and doesn't update the best design (use model.evaluate for that). With
    settings it folds under a variant model. Cost: cubic in length (about 4 ms at 100 nt, 20 ms
    at 200, 80 ms at 400); runs in this process, one call at a time (model.evaluate_many folds in
    parallel)."""
    _check_bases(seq)
    return _vienna.fold_variant(seq, settings=settings) if settings else _vienna.fold(seq)


@tool()
def vienna185_partition(seq, target=None, pair_probabilities="sparse", cutoff=1e-3, mea_gamma=None,
                        settings=None):
    """ViennaRNA 1.8.5 partition function (McCaskill) over all secondary structures of `seq`.
    Returns a dict:
      ensemble_energy: -RT ln Z (kcal/mol);
      mfe_frequency: Boltzmann probability of the MFE structure;
      diversity: mean bp distance between two structures drawn from the ensemble;
      centroid, centroid_distance: the structure with every pair of probability > 0.5, and its
        mean bp distance to the ensemble;
      p_unpaired: list, probability that each position is unpaired;
      pairs: pair_probabilities="sparse" (default): list of (i, j, p) with p >= cutoff;
        "full": an n x n numpy array (symmetric, P[i, j] = P[j, i]; memory 8*n^2 bytes, 1.3 MB at
        400 nt); None: omitted;
    with target (a structure of the same length) also:
      target_probability: Boltzmann probability of the target (0 if seq can't form its pairs);
      ensemble_defect: expected number of positions not in their target state (paired to their
        target partner, or unpaired where the target is unpaired), from 0 to n;
      position_defect: list, per-position probability of not being in the target state;
    with mea_gamma (a float > 0) also:
      mea_structure, mea: maximum expected accuracy structure (RNAfold -MEA gamma: pairs weighted
        2*gamma*p against unpaired probabilities; larger gamma gives more pairs) and its expected
        accuracy.
    Model note: 1.8.5's partition function implements dangles 0 and 2 only; with the judge's
    dangles 1 it computes with dangles 2, and target_probability uses the target's dangles-2
    energy, so these numbers describe a slightly different energy model than the judge's
    dangles-1 MFE (a sequence whose MFE is the target under the judge can have a different
    most-probable structure here, and vice versa). Cost: one forward and one backward pass, about
    3x a fold (12 ms at 100 nt, 50 ms at 200, 220 ms at 400; cubic in length); MEA and the target
    quantities add little."""
    _check_bases(seq)
    if target is not None:
        _check_seq(seq, target)
        tpairs = structure_pairs(target)
    out = _vienna.partition_full(seq, mea_gamma=mea_gamma, settings=settings)
    bpp, n = out.pop("bpp"), len(seq)
    res = dict(ensemble_energy=out["energy"], mfe_frequency=out["mfe_frequency"], diversity=out["diversity"],
               centroid=out["centroid"], centroid_distance=out["centroid_distance"],
               p_unpaired=[float(x) for x in 1.0 - bpp.sum(axis=1)])
    if pair_probabilities == "full":
        res["pairs"] = bpp
    elif pair_probabilities == "sparse":
        import numpy as np
        ii, jj = np.nonzero(np.triu(bpp, 1) >= cutoff)
        res["pairs"] = [(int(i), int(j), float(bpp[i, j])) for i, j in zip(ii, jj)]
    elif pair_probabilities is not None:
        raise ValueError('pair_probabilities must be "sparse", "full" or None')
    if target is not None:
        partner = {i: j for i, j in tpairs} | {j: i for i, j in tpairs}
        pos = [1.0 - (bpp[i, partner[i]] if i in partner else res["p_unpaired"][i]) for i in range(n)]
        res.update(position_defect=pos, ensemble_defect=float(sum(pos)))
        if impossible_pairs(seq, target):
            res["target_probability"] = 0.0
        else:
            st = {**(settings or {}), "dangles": _pf_dangles(settings)}
            e_t = _vienna.energy_variant(seq, target, settings=st)
            res["target_probability"] = math.exp((out["energy"] - e_t) / _kT(settings))
    if mea_gamma is not None:
        res["mea_structure"], res["mea"] = out["mea"]
    return res


@tool()
def vienna185_sample(seq, k, seed, settings=None):
    """k structures drawn independently from the Boltzmann ensemble of `seq` (ViennaRNA 1.8.5
    stochastic backtracking, RNAsubopt -p): each structure appears with its Boltzmann probability,
    so frequent structures repeat. seed: an integer for the sampler's random stream (same seed,
    same samples); e.g. rng.getrandbits(48). Same dangles note as vienna185_partition (computed
    with dangles 2 when settings say 1). Cost: one partition function (12 ms at 100 nt, 50 ms at
    200, 220 ms at 400) plus a small amount per sample (1000 samples add roughly as much again at
    100 nt and much less, relatively, at 400 nt)."""
    _check_bases(seq)
    if int(k) < 0:
        raise ValueError("k must be >= 0")
    return _vienna.sample_structures(seq, int(k), seed=int(seed), settings=settings)


@tool()
def vienna185_suboptimal(seq, delta, max_structures=10000, max_seconds=10.0, settings=None):
    """All secondary structures of `seq` within `delta` kcal/mol of the minimum free energy
    (ViennaRNA 1.8.5 RNAsubopt -e delta, Wuchty et al.), each as (structure, energy), sorted by
    energy. Returns (structures, truncated). The count grows roughly exponentially with delta and
    with length (from a handful at delta 1 on a short designed sequence to millions at delta 5 on
    200 nt), and the cost is proportional to the count; the enumeration runs in a forked child
    and stops at max_structures or max_seconds, returning truncated=True. When truncated, the
    structures returned are the first ones in enumeration order (which is not energy order), not
    necessarily the lowest-energy ones. Dangles note (as in RNAsubopt): with dangles 1 or 3 the
    enumeration runs on the dangles-2 energy band of width delta and each structure is then
    re-scored with the requested dangles, keeping those within delta of the re-scored MFE; a
    structure inside the dangles-1 band but outside the dangles-2 band is not listed. Cost:
    about one fold plus ~10 us per structure (0.5 s for 400 nt at delta 1 in one test)."""
    _check_bases(seq)
    out, truncated = _vienna.suboptimal(seq, float(delta), int(max_structures), float(max_seconds), settings=settings)
    return sorted(out, key=lambda x: x[1]), truncated


@tool()
def vienna185_zuker(seq, settings=None):
    """Zuker suboptimals (ViennaRNA 1.8.5 RNAsubopt -z): for every base pair (i, j) that can form,
    the lowest-energy structure containing it; duplicates merged. Returns a list of (structure,
    energy) in Vienna's order (the MFE structure first, then by energy). Gives a compact cover of
    alternative helices: every pair appears in at least one listed structure. Runs in a forked
    child process; raises RuntimeError if 1.8.5 reports an internal error (it does for some
    sequences with no_lonely_pairs=1). Cost: about 6x a fold (27 ms at 100 nt, 130 ms at 200, 0.8 s
    at 400) plus a few ms for the child process."""
    _check_bases(seq)
    # in a child process: 1.8.5's zukersubopt can hit an internal error that exits (e.g. "backtracking
    # failed in repeat" with no_lonely_pairs); that becomes a LibraryError (RuntimeError) here
    return _vienna.in_child(_vienna.zuker, seq, settings=settings)


@tool()
def vienna185_fold_constrained(seq, constraint, settings=None):
    """Minimum free energy fold under a constraint string (RNAfold -C, ViennaRNA 1.8.5), the
    same length as seq, one character per position: '.' no constraint; 'x' must be unpaired;
    '|' must be paired (partner anywhere); '<' paired with a partner downstream; '>' paired with a
    partner upstream; matching '(' and ')' force exactly that pair. Returns (structure, energy):
    the lowest-energy structure satisfying the constraints, with its energy; (None, inf) if a
    forced pair can't form (non-canonical bases) or no structure satisfies them. Analysis only:
    the judge never uses constraints. Cost: about one fold (often slightly less)."""
    _check_bases(seq)
    if len(constraint) != len(seq) or set(constraint) - set(".x|<>()"):
        raise ValueError("constraint must have seq's length and use only . x | < > ( )")
    forced = structure_pairs("".join(c if c in "()" else "." for c in constraint))
    if any(seq[i] + seq[j] not in CANONICAL for i, j in forced):
        return None, float("inf")
    st, e = _vienna.fold_constrained(seq, constraint, settings=settings)
    return (st, e) if _satisfies(st, constraint) else (None, float("inf"))


def _satisfies(st, constraint):
    """Whether structure st meets every character of a constraint string."""
    if not st or len(st) != len(constraint) or set(st) - set("()."):
        return False
    forced = structure_pairs("".join(c if c in "()" else "." for c in constraint))
    pairs = structure_pairs(st)
    partner = {i: j for i, j in pairs} | {j: i for i, j in pairs}
    return all(partner.get(i) == j for i, j in forced) and all(
        (c != "x" or k not in partner) and (c != "|" or k in partner)
        and (c != "<" or partner.get(k, -1) > k) and (c != ">" or -1 < partner.get(k, len(st)) < k)
        for k, c in enumerate(constraint))


@tool()
def vienna185_duplex(a, b, settings=None):
    """Best hybridization of strand a with strand b using only intermolecular pairs (ViennaRNA
    1.8.5 RNAduplex): no intramolecular structure in either strand is considered, so it measures
    raw attraction between two segments, not whether they would actually pair against competing
    structure. Returns dict(structure, energy, region_a, region_b): structure is "a-part&b-part"
    in dot-bracket for the paired regions; region_a / region_b are 0-based inclusive (start, end)
    positions in a and b; energy includes the duplex initiation penalty. Cost: proportional to
    len(a)*len(b) (about 1 ms for 100 x 20 nt, 4 ms for 400 x 20)."""
    _check_bases(a)
    _check_bases(b)
    st, e, i, j = _vienna.duplex(a, b, settings=settings)
    pa, pb = st.split("&")
    return dict(structure=st, energy=e, region_a=(i - len(pa), i - 1), region_b=(j - 1, j - 1 + len(pb) - 1))


@tool()
def vienna185_cofold(a, b, settings=None):
    """Joint minimum free energy structure of two strands a and b (ViennaRNA 1.8.5 RNAcofold):
    intramolecular and intermolecular pairs together, with the duplex initiation penalty when
    they interact. Returns (structure, energy); structure is "a-part&b-part" (brackets may pair
    across the '&'). Cost: about one fold of the concatenated length (22 ms for 100+100 nt, 0.4 s
    for 400+400)."""
    _check_bases(a)
    _check_bases(b)
    return _vienna.cofold(a, b, settings=settings)


@tool()
def vienna185_unpaired_probabilities(seq, max_length, settings=None):
    """Accessibility profile (ViennaRNA 1.8.5 RNAup -u): P[i][u-1] = probability that positions
    i..i+u-1 are all unpaired, for u = 1..max_length (None past the end of the sequence). From
    the global partition function, so the same dangles note as vienna185_partition applies.
    Opening energy of a stretch = -RT ln P. Cost: one partition function plus O(n*max_length*...)
    bookkeeping (14 ms at 100 nt, 70 ms at 200, 0.3 s at 400 with max_length 20); memory n*max_length."""
    _check_bases(seq)
    w = int(max_length)
    if w < 1:
        raise ValueError("max_length must be >= 1")
    up = _vienna.unpaired_probabilities(seq, w, settings=settings)
    n = len(seq)
    return [[up.get((i, u)) for u in range(1, w + 1)] for i in range(n)]


@tool()
def vienna185_interaction(long, short, max_length=25, settings=None):
    """RNA-RNA interaction with accessibility (ViennaRNA 1.8.5 RNAup): the best interaction of
    `short` with a region of `long` of at most max_length nt, scored as hybridization energy plus
    the free energy needed to open that region of `long` (its unpaired probability from the
    partition function); `short` is treated as fully accessible. Returns dict(energy,
    hybridization_energy, opening_energy, region_long, region_short) with 0-based inclusive
    (start, end) regions. Same dangles note as vienna185_partition. Cost: one partition function
    of `long` plus O(len(long)*len(short)*max_length^2) for the interaction (18 ms at 100 x 20 nt,
    0.36 s at 400 x 20, max_length 20)."""
    _check_bases(long)
    _check_bases(short)
    x = _vienna.interaction(long, short, int(max_length), settings=settings)
    (k, i), (j, l) = x["region_long"], x["region_short"]
    return dict(energy=x["energy"], hybridization_energy=x["energy_without_opening"],
                opening_energy=x["energy"] - x["energy_without_opening"],
                region_long=(k - 1, i - 1), region_short=(j - 1, l - 1))


@tool()
def vienna185_local_fold(seq, max_span, settings=None):
    """Locally stable structures (ViennaRNA 1.8.5 RNALfold -L max_span): the MFE fold restricted
    to pairs (i, j) with j - i < max_span, reporting each locally optimal component. Returns a
    list of (start, structure, energy): structure covers seq[start:start+len(structure)]; the
    components can overlap and are listed as RNALfold prints them. Differs from the global fold:
    no pair spans more than max_span, so long-range helices (like a target's outer stems) are
    invisible and local hairpins that the global fold would outcompete are reported. Cost:
    linear in length for fixed max_span (2 ms at 100 nt, 14 ms at 400 with max_span 50); grows
    with max_span^2."""
    _check_bases(seq)
    return _vienna.local_fold(seq, int(max_span), settings=settings)


@tool()
def vienna185_local_pair_probabilities(seq, window, max_span, cutoff=1e-3, settings=None):
    """Local pair probabilities (ViennaRNA 1.8.5 RNAplfold -W window -L max_span): for each
    window of `window` nt sliding along seq, the partition function over structures with pairs of
    span at most max_span, averaged over all windows containing the pair. Returns a list of
    (i, j, p) with p >= cutoff. Differs from vienna185_partition: long-range pairs (span >
    max_span) are excluded, and each pair's probability is an average over windows, not the
    global ensemble. Same dangles note as vienna185_partition. Cost: linear in length for fixed
    window (4 ms at 100 nt, 20 ms at 400 with window 80, max_span 50); grows with window^2*max_span."""
    _check_bases(seq)
    return _vienna.local_pair_probabilities(seq, int(window), int(max_span), float(cutoff), settings=settings)


@tool()
def vienna185_refolding_path(seq, start_structure, end_structure, width=10, settings=None):
    """Direct refolding path between two structures of seq (ViennaRNA 1.8.5 findpath, Flamm et
    al.): a sequence of structures from start to end, each differing from the previous by
    removing a pair of start_structure or adding a pair of end_structure, chosen by a breadth-
    limited search keeping `width` partial paths per step (larger width: better paths, more
    time). Returns dict(saddle_energy, barrier_from_start, barrier_from_end, path): the highest
    energy along the path, its height above start's and end's energies, and the path as a list of
    (structure, energy). The saddle is an upper bound on the true minimal barrier between the two
    structures (paths that use pairs in neither structure are not considered). Cost: about
    bp_distance * width energy evaluations (2.5 ms at 100 nt, 16 ms at 200, 150 ms at 400 for
    MFE-to-open-chain with width 10)."""
    _check_bases(seq)
    for st in (start_structure, end_structure):
        if impossible_pairs(seq, st):
            raise ValueError("both structures must contain only pairs the sequence can form")
    saddle, path = _vienna.refolding_path(seq, start_structure, end_structure, int(width), settings=settings)
    return dict(saddle_energy=saddle, barrier_from_start=round(saddle - path[0][1], 2),
                barrier_from_end=round(saddle - path[-1][1], 2), path=path)


@tool()
def vienna185_distance(structure_a, structure_b, kind="P", alignment=False):
    """Distance between two structures (ViennaRNA 1.8.5 RNAdistance -D kind). kind:
    "P" base-pair distance (pairs in exactly one of the two; the same measure as Result.bp_distance);
    "f" / "h" / "w" / "c": tree edit distance between the two structures' trees in the full,
    HIT, weighted coarse (Shapiro) or coarse representation (see vienna185_represent);
    "F" / "H" / "W" / "C": string alignment distance of the same representations. The tree and
    string distances can compare structures of different lengths; "P" needs equal lengths.
    Returns (distance, aligned): aligned is None, or with alignment=True for tree/string kinds the
    two representations aligned with '_' gaps. Cost: microseconds (P) to ~10 ms ("f" at 400 nt)."""
    for st in (structure_a, structure_b):
        structure_pairs(st)
    if kind == "P" and len(structure_a) != len(structure_b):
        raise ValueError('kind "P" needs structures of equal length')
    return _vienna.distance(structure_a, structure_b, kind, bool(alignment))


@tool()
def vienna185_represent(structure, kind):
    """A structure in one of RNAdistance's tree representations (ViennaRNA 1.8.5, Shapiro and
    Fontana notation; R root, P base pair, U unpaired base, H hairpin, B bulge, I interior loop,
    M multiloop, S stem, E exterior unpaired, numbers = sizes). For the toy structure
    "((..((...))..)).." the kinds give:
      "full":            ((((U)(U)(((U)(U)(U)P)P)(U)(U)P)P)(U)(U)R)
      "hit":             (((U2)((U3)P2)(U2)P2)(U2)R)
      "coarse":          (((H)I)R)
      "weighted_coarse": ((((((H3)S2)I4)S2)E2)R)
      "coarse_expanded": (((((H)S)I)S)R)
    Cost: microseconds."""
    structure_pairs(structure)
    return _vienna.represent(structure, kind)


@tool()
def vienna185_pairing_profile(seq, settings=None):
    """Base-pairing profile of seq's ensemble (ViennaRNA 1.8.5 Make_bp_profile, as used by
    RNApdist): for each position a tuple (p_paired_downstream, p_paired_upstream, p_unpaired):
    probability of pairing with a partner to the right (i < j), to the left, or not at all. The
    direction is kept, the partner is not. Same dangles note as vienna185_partition. Cost: one
    partition function."""
    _check_bases(seq)
    return _vienna.partition_full(seq, profile=True, settings=settings)["profile"]


@tool()
def vienna185_profile_distance(seq_a, seq_b, alignment=False, settings=None):
    """Distance between the pairing profiles (vienna185_pairing_profile) of two sequences'
    ensembles (ViennaRNA 1.8.5 RNApdist): an alignment of the two profiles with per-position cost
    from the difference of their (downstream, upstream, unpaired) probabilities. Sequences may
    differ in length. Returns (distance, aligned): with alignment=True, the two profiles as
    aligned symbol strings with '_' gaps, one symbol per position as RNApdist prints them: '.'
    p_unpaired > 0.667, '(' p_paired_downstream > 0.667, ')' p_paired_upstream > 0.667; otherwise,
    if paired is more likely than unpaired, '{' / '}' when one direction has > 2/3 of the paired
    probability, else '|'; if unpaired is more likely, ','; else ':'. Without alignment, None. Cost: two
    partition functions plus O(len_a*len_b) (20 ms at 100 nt, 90 ms at 200, 0.44 s at 400)."""
    _check_bases(seq_a)
    _check_bases(seq_b)
    return _vienna.profile_distance(seq_a, seq_b, bool(alignment), settings=settings)


@tool()
def vienna185_profile_align(seq_a, seq_b, gap_open=1.5, gap_extend=0.666, sequence_weight=0.5,
                            free_end_gaps=True, settings=None):
    """Alignment of two sequences by bases and pairing profiles together (ViennaRNA 1.8.5
    RNApaln, defaults as RNApaln): score = similarity of pairing profiles, plus sequence_weight
    (0..1) times base identity, minus affine gap costs; free_end_gaps=True leaves end gaps
    unpenalized. Returns (score, (aligned_seq_a, profile_a, aligned_seq_b, profile_b)) with '_'
    gaps (profile symbols as in vienna185_profile_distance). Higher score: more similar. Cost:
    two partition functions plus O(len_a*len_b) (18 ms at 100 nt, 0.41 s at 400)."""
    _check_bases(seq_a)
    _check_bases(seq_b)
    return _vienna.profile_align(seq_a, seq_b, float(gap_open), float(gap_extend), float(sequence_weight),
                                 1 if free_end_gaps else 0, settings=settings)


_BASES = "ACGU"
_PAIRS = ["CG", "GC", "GU", "UG", "AU", "UA"]  # Vienna pair types 1..6


@tool()
def vienna185_params(settings=None):
    """The ViennaRNA 1.8.5 energy parameters (Turner 1999) exactly as the energy code uses them
    at the given settings (default: the judge's 37 C), in kcal/mol. Entries that can't occur
    (non-canonical pairs, impossible loop sizes) are omitted. Keys are written 5'->3' with base
    letters; for a pair (i, j), i < j, and a loop it closes:
      stack[(seq[i]+seq[j], seq[q]+seq[p])] for stacked pairs (i, j), (p, q) = (i+1, j-1)
        (the inner pair is written from inside the loop: q first);
      hairpin[n], bulge[n], interior[n]: loop-size terms for n = total unpaired bases (n <= 30);
        for n > 30 the code uses value[30] + loop_extrapolation * ln(n / 30), truncated to 0.01;
      mismatch_hairpin[(seq[i]+seq[j], seq[i+1], seq[j-1])]: hairpins of 4+ nt add this;
      mismatch_interior[(pair, x, y)]: generic interior loops add it for the outer pair
        (seq[i]+seq[j], seq[i+1], seq[j-1]) and for the inner pair (p, q) as (seq[q]+seq[p],
        seq[q+1], seq[p-1]);
      int11[(seq[i]+seq[j], seq[q]+seq[p], seq[i+1], seq[j-1])]: 1x1 interior loops (whole term);
      int21[(seq[i]+seq[j], seq[q]+seq[p], seq[i+1], seq[q+1], seq[j-1])]: 1 nt on the 5' side
        (p = i+2), 2 nt on the 3' side; for 2 nt on the 5' side and 1 on the 3' side the code uses
        int21[(seq[q]+seq[p], seq[i]+seq[j], seq[q+1], seq[i+1], seq[p-1])];
      int22[(seq[i]+seq[j], seq[q]+seq[p], seq[i+1], seq[p-1], seq[q+1], seq[j-1])]: 2x2 loops;
      ninio: dict(per_nt, max): generic interior loops add min(max, per_nt * |n1 - n2|);
      dangle5[(pair, b)] / dangle3[(pair, b)]: an unpaired base b on the 5' / 3' side of a helix
        end; for a branch (i, j) of a multiloop or the exterior loop, pair = seq[i]+seq[j] with
        b = seq[i-1] (dangle5) or seq[j+1] (dangle3); for the pair closing a multiloop, seen
        from inside, pair = seq[j]+seq[i] with b = seq[j-1] (dangle5) or seq[i+1] (dangle3);
      multiloop: dict(closing, per_branch, per_unpaired): closing penalty, per-branch penalty
        (the code adds terminal_au on top for AU/UA/GU/UG branches), per unpaired base;
      terminal_au: penalty for an AU/UA/GU/UG pair ending a helix in exterior and multiloops,
        bulges of 2+ nt, and hairpins of 3 nt;
      tetraloops: {six-letter seq[i:j+1] of a 4-nt hairpin: bonus added} (empty if the
        tetraloops setting is 0);
      duplex_init: penalty for joining two strands (cofold, duplex);
      pairs: the six allowed pairs; temperature; dangles.
    Combination rules (from 1.8.5's code): stack = stack term; bulge of 1 = bulge[1] + stack of
    the two pairs; larger bulges = bulge[n] + terminal_au per AU/GU pair; 1x1, 2x1, 2x2 interior
    loops = their table term alone; other interior loops = interior[n1+n2] + ninio + both
    mismatch_interior terms; hairpin of 3 = hairpin[3] + terminal_au if AU/GU; hairpins of 4+ =
    hairpin[n] + mismatch_hairpin (+ tetraloop bonus for n = 4). Toy example: for the made-up
    sequence GGGAAACCC folded as (((...))), pairs (0,8), (1,7), (2,6) are all G-C; the energy is
    stack[("GC", "CG")] (outer pair G0-C8, inner pair written from inside as C7-G1) twice +
    hairpin[3] (3-nt hairpin closed by G-C, no terminal_au) = 2 * -3.3 + 5.7 = -0.9, the same
    terms vienna185_loop_energies lists. Cost: about 0.1 ms."""
    p = _vienna.raw_params(settings=settings)
    INF = 100000  # entries at or above this (1.8.5 uses 1000000 for impossible) are omitted
    v = lambda x: round(int(x) / 100.0, 2)
    ok = lambda x: abs(int(x)) < INF
    out = dict(pairs=list(_PAIRS), temperature=p["temperature"], dangles=p["dangles"])
    T = {pr: t for t, pr in enumerate(_PAIRS, 1)}
    B = {b: k for k, b in enumerate(_BASES, 1)}
    out["stack"] = {(a, b): v(p["stack"][T[a]][T[b]]) for a in _PAIRS for b in _PAIRS if ok(p["stack"][T[a]][T[b]])}
    out["hairpin"] = {n: v(p["hairpin"][n]) for n in range(31) if ok(p["hairpin"][n])}
    out["bulge"] = {n: v(p["bulge"][n]) for n in range(31) if ok(p["bulge"][n])}
    out["interior"] = {n: v(p["internal_loop"][n]) for n in range(31) if ok(p["internal_loop"][n])}
    out["loop_extrapolation"] = round(p["lxc"] / 100.0, 5)
    for key, tab in (("mismatch_hairpin", "mismatchH"), ("mismatch_interior", "mismatchI")):
        out[key] = {(a, x, y): v(p[tab][T[a]][B[x]][B[y]]) for a in _PAIRS for x in _BASES for y in _BASES
                    if ok(p[tab][T[a]][B[x]][B[y]])}
    for key, tab in (("dangle5", "dangle5"), ("dangle3", "dangle3")):
        out[key] = {(a, x): v(p[tab][T[a]][B[x]]) for a in _PAIRS for x in _BASES if ok(p[tab][T[a]][B[x]])}
    out["int11"] = {(a, b, x, y): v(p["int11"][T[a]][T[b]][B[x]][B[y]])
                    for a in _PAIRS for b in _PAIRS for x in _BASES for y in _BASES if ok(p["int11"][T[a]][T[b]][B[x]][B[y]])}
    out["int21"] = {(a, b, x, y, z): v(p["int21"][T[a]][T[b]][B[x]][B[y]][B[z]])
                    for a in _PAIRS for b in _PAIRS for x in _BASES for y in _BASES for z in _BASES
                    if ok(p["int21"][T[a]][T[b]][B[x]][B[y]][B[z]])}
    out["int22"] = {(a, b, w, x, y, z): v(p["int22"][T[a]][T[b]][B[w]][B[x]][B[y]][B[z]])
                    for a in _PAIRS for b in _PAIRS for w in _BASES for x in _BASES for y in _BASES for z in _BASES
                    if ok(p["int22"][T[a]][T[b]][B[w]][B[x]][B[y]][B[z]])}
    out["ninio"] = dict(per_nt=v(p["F_ninio"][2]), max=v(p["MAX_NINIO"]))
    out["multiloop"] = dict(closing=v(p["MLclosing"]), per_branch=v(p["MLintern"][1]), per_unpaired=v(p["MLbase"]))
    out["terminal_au"] = v(p["TerminalAU"])
    out["duplex_init"] = v(p["DuplexInit"])
    tl = p["Tetraloops"].split()
    out["tetraloops"] = {t: v(p["TETRA_ENERGY"][k]) for k, t in enumerate(tl)} if p["tetra_loop"] else {}
    return out


@tool()
def vienna185_melting_curve(seq, t_min=0.0, t_max=100.0, step=1.0, smoothing=2, settings=None):
    """Heat capacity curve of seq's ensemble (ViennaRNA 1.8.5 RNAheat): the ensemble free energy
    F(T) from the partition function at temperatures spaced `step` apart, and C(T) = -T d2F/dT2
    (kcal/(mol K)) from a least-squares parabola over 2*smoothing+1 neighbouring points. Returns
    [(T, C), ...] for T from t_min to t_max; peaks mark melting transitions. settings' temperature
    is ignored (the curve sets it). Same dangles note as vienna185_partition. Cost: one partition
    function per temperature point plus 2*smoothing+1 extra (0.3 s at 100 nt, 1.6 s at 200, 7.8 s
    at 400 for 0-100 C in steps of 1)."""
    _check_bases(seq)
    if not 1 <= int(smoothing) <= 100 or step <= 0 or t_max < t_min:
        raise ValueError("need 1 <= smoothing <= 100, step > 0, t_max >= t_min")
    st = {k: x for k, x in (settings or {}).items() if k != "temperature"}
    return _vienna.melting_curve(seq, float(t_min), float(t_max), float(step), int(smoothing), settings=st or None)


@tool()
def vienna185_consensus_fold(sequences, settings=None):
    """Consensus structure of aligned sequences (ViennaRNA 1.8.5 RNAalifold): one structure for
    all sequences (equal length; '-' for alignment gaps), minimizing the average free energy over
    the sequences plus a covariation term that rewards pairs supported by compensating mutations
    (e.g. G-C in one sequence, A-U in another) and penalizes pairs some sequences can't form.
    Returns dict(structure, energy, free_energy, covariation): energy = free_energy (average over
    sequences) + covariation. Cost: about the number of sequences times a fold (15 ms for 4 x 100
    nt, 0.45 s for 4 x 400)."""
    if not sequences or len({len(x) for x in sequences}) != 1:
        raise ValueError("sequences must be a non-empty list of equal-length strings")
    for x in sequences:
        _check_bases(x, "-")
    st, total, free, cov = _vienna.consensus_fold(list(sequences), settings=settings)
    return dict(structure=st, energy=total, free_energy=free, covariation=cov)


@tool(flag="allow_existing")
def vienna185_inverse_pf_fold(start, target, max_seconds, locked=(), alphabet="AUGC", final_cost=0.0,
                              seed=0, settings=None):
    """ViennaRNA 1.8.5's RNAinverse -Fp (partition-function mode): an adaptive walk from `start`
    lowering cost = E(target) - ensemble free energy (kcal/mol; 0 would mean the target is the
    only structure in the ensemble), i.e. raising the target's Boltzmann probability, until no
    single mutation improves it or cost <= final_cost. Stopped after max_seconds of wall-clock
    time (runs in a forked child). locked: positions never mutated; alphabet: bases mutations
    draw from; seed: random stream. Same dangles note as vienna185_partition. Returns
    dict(sequence, finished, cost) (sequence = start and cost None if stopped before finishing).
    The returned sequence is not evaluated: pass it to model.evaluate. Cost: one partition
    function per tried mutation; seconds on short targets, can be many minutes at 100+ nt."""
    _check_seq(start, target)
    structure_pairs(target)
    if not alphabet or set(alphabet.upper()) - set("ACGU"):
        raise ValueError("alphabet must be a non-empty subset of ACGU")
    res, finished = _in_child(lambda: _vienna.inverse_pf_fold(start, target, float(final_cost), list(locked), alphabet,
                                                              seed, settings=settings), max_seconds)
    if not finished:
        return dict(sequence=start, finished=False, cost=None)
    return dict(sequence=res[0], finished=True, cost=res[1])


# ---- our own builds ------------------------------------------------------------------------------

@tool()
def vienna185_min_energy_sequence(target, fixed=None, k=1):
    """The k sequences with the lowest free energy *in the target structure* (the energy
    vienna185_energy(seq, target) reports, under the judge's model: ViennaRNA 1.8.5, 37 C,
    dangles 1), found exactly by dynamic programming over the target's loops (in the spirit of
    INFO-RNA's start sequences). This optimizes only the target's own energy: it says nothing
    about other structures, which may fold even lower for these sequences, so the result is often
    not a solution. Unpaired positions that no energy term reads (e.g. the middle of a large
    hairpin, or multiloop bases not next to a helix) are "free": they are set to fixed's letter
    or to A. fixed: None or a string of the target's length with A/C/G/U at positions to keep and
    N elsewhere. Returns [(sequence, energy), ...] sorted by energy (ties in arbitrary order; k
    distinct sequences when that many exist). Raises ValueError if a target pair can't be formed
    with the fixed bases or a hairpin has fewer than 3 unpaired bases. Cost: about linear in
    length (0.04 s at 100 nt, 0.08 s at 200, 0.11 s at 400 for k = 1; k = 10 adds about 50%)."""
    from core import _mindp
    pairs = structure_pairs(target)
    n = len(target)
    if fixed is None:
        fixed = "N" * n
    if len(fixed) != n or set(fixed) - set("ACGUN"):
        raise ValueError("fixed must have the target's length and use only A, C, G, U, N")
    for i, j in pairs:
        if j - i - 1 < 3 and all(target[q] == "." for q in range(i + 1, j)):
            raise ValueError(f"hairpin closed by ({i}, {j}) has fewer than 3 unpaired bases")
        a = "ACGU" if fixed[i] == "N" else fixed[i]
        b = "ACGU" if fixed[j] == "N" else fixed[j]
        if not any(x + y in CANONICAL for x in a for y in b):
            raise ValueError(f"pair ({i}, {j}) can't be formed with fixed bases {fixed[i]}{fixed[j]}")
    if int(k) < 1:
        raise ValueError("k must be >= 1")
    return _mindp.min_energy_sequences(target, fixed=fixed, k=int(k))


@tool()
def target_features(target, short=3, large_loop=6, min_repeat_pairs=4):
    """Facts about a target structure alone (no sequence, no energies): its helices and loops,
    plus features that RNA design studies discuss as sources of difficulty (short helices,
    isolated pairs, multiloops without unpaired bases, zig-zags, symmetry and repetition; e.g. the
    Eterna100 paper, Anderson-Lee et al. 2016, and Eterna player strategy write-ups). The
    operational definitions below are ours; thresholds are arguments. Positions 0-based; a pair is
    (i, j); a helix is a run of stacked pairs, named by its outermost pair. Returns a dict:
      length, n_pairs;
      helices: [dict(pairs, length, outer, inner, outer_loop, inner_loop)] where outer_loop is the
        kind of loop the helix's outer pair is a branch of and inner_loop the kind its inner pair
        closes ("hairpin", "bulge", "interior", "multiloop", "external");
      loops: [dict(kind, closing, branches, unpaired, bordering_helix_lengths, sides for
        bulge/interior = unpaired counts on the 5' and 3' strands, gaps for multiloop/external =
        unpaired counts between consecutive helices going 5'->3' around the loop)]; the external
        loop is always listed (closing None);
      isolated_pairs: helices of 1 pair (each closes one loop and is a branch of another);
      short_helices: helices of 2..short pairs;
      short_helices_at_multiloops / short_helices_at_bulges: helices of <= short pairs that close
        or are a branch of a multiloop / bulge;
      bulges: dict(closing, inner, size, side) (side: the strand with the unpaired bases);
      large_interior_loops_short_helices: interior loops with >= large_loop unpaired bases where
        at least one bordering helix has <= short pairs;
      multiloops: dict(closing, branches, gaps); multiloops_no_unpaired: closing pairs of
        multiloops whose gaps are all 0 (e.g. "0-0-0" three-way junctions);
      zigzags: chains of 2+ bulges along one stem on alternating strands, joined by helices of
        <= short pairs: each a list of dict(closing, side, size);
      repeated_substructures: groups of identical closed substructures (same dot-bracket from a
        pair to its partner) with >= min_repeat_pairs pairs occurring 2+ times without overlap
        (groups nested inside a larger reported group are left out): dict(substructure_length,
        pairs, occurrences=[(i, j), ...]);
      mirror_symmetric: the structure reads the same reversed (brackets swapped);
      counts: totals of the above.
    Cost: linear in length (well under 10 ms at 400 nt)."""
    structure_pairs(target)
    from core import _features
    return _features.target_features(target, short=int(short), large_loop=int(large_loop),
                                     min_repeat_pairs=int(min_repeat_pairs))


def _runs(match, min_len, antiparallel):
    """Maximal runs of True in an n x n boolean matrix along anti-diagonals (i+t, j-t) or diagonals
    (i+t, j+t), restricted to i < j: [(i, j, length)] with (i, j) the run's first cell."""
    import numpy as np
    n = match.shape[0]
    out = []
    for i0 in range(n):
        for j0 in range(i0 + 1, n):
            if not match[i0, j0]:
                continue
            pi, pj = (i0 - 1, j0 + 1) if antiparallel else (i0 - 1, j0 - 1)
            if 0 <= pi < n and 0 <= pj < n and pi < pj and match[pi, pj]:
                continue  # not the start of a run
            L, i, j = 0, i0, j0
            while 0 <= i < n and 0 <= j < n and i < j and match[i, j]:
                L += 1
                i, j = (i + 1, j - 1) if antiparallel else (i + 1, j + 1)
            if L >= min_len:
                out.append((i0, j0, L))
    return out


@tool()
def complementarity_scan(seq, k=4, allow_gu=True, target=None):
    """Stretches of seq that could form a helix with each other: maximal runs of consecutive
    pairs (i, j), (i+1, j-1), ..., (i+L-1, j-L+1) where every pair is A-U, G-C (and G-U if
    allow_gu), L >= k, and the run leaves at least 3 bases between its inner pair (hairpin
    minimum). Sequence only: no energies or folding (a long complementary run is a potential
    rival helix; whether it forms depends on energies). Returns a list of dict(i, j, length,
    gu_pairs, in_target) sorted by length (longest first); with a target, in_target counts how
    many of the run's pairs are pairs of the target (length: fully intended; 0: entirely
    unintended). Cost: O(n^2) (about 10-40 ms at 400 nt)."""
    import numpy as np
    _check_bases(seq)
    if target is not None:
        _check_seq(seq, target)
        tp = set(structure_pairs(target))
    n = len(seq)
    a = np.frombuffer(seq.encode(), dtype=np.uint8)
    ok = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")} | ({("G", "U"), ("U", "G")} if allow_gu else set())
    match = np.zeros((n, n), dtype=bool)
    for x, y in ok:
        match |= np.outer(a == ord(x), a == ord(y))
    match &= np.triu(np.ones((n, n), dtype=bool), 4)  # j - i >= 4: at least 3 bases inside
    out = []
    for i, j, L in _runs(match, int(k), antiparallel=True):
        # trim so the run's inner pair keeps >= 3 bases between (already ensured per cell)
        prs = [(i + t, j - t) for t in range(L)]
        out.append(dict(i=i, j=j, length=L, gu_pairs=sum(seq[p] + seq[q] in ("GU", "UG") for p, q in prs),
                        in_target=None if target is None else sum(pr in tp for pr in prs)))
    out.sort(key=lambda d: (-d["length"], d["i"], d["j"]))
    return out


@tool()
def repeat_scan(seq, k=4):
    """Repeated stretches of seq: maximal runs where seq[i:i+L] == seq[j:j+L] with i < j and
    L >= k (overlapping occurrences included). Sequence only. Repeats matter for design because a
    stretch that pairs with one partner can pair just as well with that partner's copy elsewhere
    (RNA-SSD, Andronescu et al. 2004, limits repeated subsequences for this reason). Returns a list
    of dict(i, j, length) sorted by length (longest first). Cost: O(n^2) (about 10-40 ms at 400 nt)."""
    import numpy as np
    _check_bases(seq)
    a = np.frombuffer(seq.encode(), dtype=np.uint8)
    match = (a[:, None] == a[None, :]) & np.triu(np.ones((len(seq), len(seq)), dtype=bool), 1)
    out = [dict(i=i, j=j, length=L) for i, j, L in _runs(match, int(k), antiparallel=False)]
    out.sort(key=lambda d: (-d["length"], d["i"], d["j"]))
    return out


@tool()
def wl_similarity(structure_a, structure_b, seq_a=None, seq_b=None, iterations=5):
    """Weisfeiler-Lehman subtree-kernel similarity of two structures (Shervashidze et al. 2011; used
    to compare RNA structures e.g. in RnaBench, Runge et al. 2023), in [0, 1], 1 for identical
    graphs. Each structure is a graph: one node per position, labelled by its dot-bracket character
    ('(' ')' '.') and, if the sequences are given, its base; edges join backbone neighbours and
    paired positions (the two edge kinds are distinguished). Each of `iterations` rounds relabels
    every node by its label plus the sorted labels (and edge kinds) of its neighbours; the kernel
    is the dot product of the two graphs' label-count vectors over all rounds, normalized by
    sqrt(k(a,a) k(b,b)). Unlike bp distance it compares local neighbourhoods rather than exact
    positions, so a helix shifted by one position still scores as similar, and structures of
    different lengths can be compared. Cost: O(iterations * n) (a few ms at 400 nt)."""
    import collections
    import math as _m
    for st in (structure_a, structure_b):
        structure_pairs(st)
    for st, sq in ((structure_a, seq_a), (structure_b, seq_b)):
        if sq is not None:
            _check_seq(sq, st)
    table = {}

    def graph(st, sq):
        n = len(st)
        nb = [[] for _ in range(n)]
        for i in range(n - 1):
            nb[i].append((i + 1, "b"))
            nb[i + 1].append((i, "b"))
        for i, j in structure_pairs(st):
            nb[i].append((j, "p"))
            nb[j].append((i, "p"))
        return nb, [st[i] + (sq[i] if sq else "") for i in range(n)]

    def features(nb, labels):
        counts = collections.Counter(("0", l) for l in labels)
        cur = [table.setdefault(("0", l), len(table)) for l in labels]
        for it in range(1, int(iterations) + 1):
            new = []
            for v in range(len(cur)):
                key = (cur[v], tuple(sorted((cur[u], kind) for u, kind in nb[v])))
                new.append(table.setdefault((it, key), len(table)))
            cur = new
            counts.update(("c", c) for c in cur)
        return counts

    fa = features(*graph(structure_a, seq_a))
    fb = features(*graph(structure_b, seq_b))
    dot = lambda x, y: sum(c * y.get(key, 0) for key, c in x.items())
    den = _m.sqrt(dot(fa, fa) * dot(fb, fb))
    return dot(fa, fb) / den if den else 0.0


# ---- ViennaRNA 2.x: a different engine (flag allow_other_engines) ------------------------------

V2_NOTE = ("ViennaRNA 2.x is NOT the judge's engine and its results never count as evaluations. "
           "With the default params (Turner 2004) its energies and structures differ substantially from "
           "the judge's. With params=\"turner1999\" and settings={\"dangles\": 1} it matched the judge "
           "closely in our tests (4800 designed sequences: same energy for the target structure every "
           "time; a different MFE structure in 0.15%, all equal-energy ties broken differently), so "
           "solved-or-not can still differ when the MFE is tied.")


def _v2():
    from core import _vienna2
    return _vienna2


def _v2_doc(fn):
    fn.__doc__ = fn.__doc__.rstrip() + (
        "\n    Engine: ViennaRNA 2.7 (Python package). params: \"turner2004\" (default), \"turner1999\", "
        "\"andronescu2007\" or \"langdon2018\". settings as for the vienna185 tools, but the Vienna 2 "
        "defaults apply when omitted (dangles 2, 37 C). " + V2_NOTE)
    return fn


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_fold(seq, params="turner2004", settings=None):
    """Minimum free energy fold: (structure, energy). Cost: cubic in length (6 ms at 100 nt, 26 ms at 200, 146 ms at 400; about 1.5-2x the 1.8.5 fold)."""
    _check_bases(seq)
    v = _v2()
    with v.LOCK:
        st, e = v.fc(seq, params, settings).mfe()
    return st, round(e, 2)


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_energy(seq, structure, params="turner2004", settings=None):
    """Free energy of seq in the given structure (inf if a pair can't form). Cost: 0.1-0.6 ms (100-400 nt)."""
    if impossible_pairs(seq, structure):
        return float("inf")
    v = _v2()
    with v.LOCK:
        return round(v.fc(seq, params, settings).eval_structure(structure), 2)


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_loop_energies(seq, structure, params="turner2004", settings=None):
    """vienna2_energy split into loops: list of dict(kind, closing, energy), kind "external",
    "stack", "bulge", "interior", "hairpin" or "multi", closing the loop's closing pair (None for
    the external loop). The energies sum to vienna2_energy. Cost: 0.2 ms at 100 nt, 6 ms at 400."""
    import RNA
    bad = impossible_pairs(seq, structure)
    if bad:
        raise ValueError(f"the sequence can't form pairs {bad[:5]} of this structure")
    pairs = dict(structure_pairs(structure))
    v = _v2()
    out = []
    with v.LOCK:
        f = v.fc(seq, params, settings)
        pt = RNA.ptable(structure)
        out.append(dict(kind="external", closing=None, energy=round(f.eval_loop_pt(0, pt) / 100, 2)))
        for i, j in sorted(pairs.items()):
            inner = [k for k in range(i + 1, j) if k in pairs and all(not (a < k < b) for a, b in pairs.items() if i < a < k)]
            branches = []
            k = i + 1
            while k < j:
                if k in pairs:
                    branches.append(k)
                    k = pairs[k] + 1
                else:
                    k += 1
            if not branches:
                kind = "hairpin"
            elif len(branches) > 1:
                kind = "multi"
            else:
                p, q = branches[0], pairs[branches[0]]
                kind = "stack" if (p, q) == (i + 1, j - 1) else ("bulge" if p == i + 1 or q == j - 1 else "interior")
            out.append(dict(kind=kind, closing=(i, j), energy=round(f.eval_loop_pt(i + 1, pt) / 100, 2)))
    return out


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_partition(seq, target=None, pair_probabilities="sparse", cutoff=1e-3, mea_gamma=None,
                      params="turner2004", settings=None):
    """Partition function, with the same outputs as vienna185_partition (ensemble_energy,
    mfe_frequency, diversity, centroid, centroid_distance, p_unpaired, pairs; with target:
    target_probability, ensemble_defect, position_defect; with mea_gamma: mea_structure, mea).
    Vienna 2 supports every dangles setting in the partition function. Cost: 16 ms at 100 nt, 87 ms at 200, 0.48 s at 400."""
    import numpy as np
    _check_bases(seq)
    if target is not None:
        _check_seq(seq, target)
        tpairs = structure_pairs(target)
    v = _v2()
    n = len(seq)
    with v.LOCK:
        f = v.fc(seq, params, settings)
        st, mfe = f.mfe()
        f.exp_params_rescale(mfe)
        _, g = f.pf()
        P = np.array(f.bpp())[1:, 1:]
        bpp = P + P.T
        cen, cdist = f.centroid()
        res = dict(ensemble_energy=g, mfe_frequency=f.pr_structure(st), diversity=f.mean_bp_distance(),
                   centroid=cen, centroid_distance=cdist, p_unpaired=[float(x) for x in 1 - bpp.sum(1)])
        if target is not None:
            res["target_probability"] = 0.0 if impossible_pairs(seq, target) else f.pr_structure(target)
        if mea_gamma is not None:
            res["mea_structure"], res["mea"] = f.MEA(float(mea_gamma))
    if pair_probabilities == "full":
        res["pairs"] = bpp
    elif pair_probabilities == "sparse":
        ii, jj = np.nonzero(np.triu(bpp, 1) >= cutoff)
        res["pairs"] = [(int(i), int(j), float(bpp[i, j])) for i, j in zip(ii, jj)]
    elif pair_probabilities is not None:
        raise ValueError('pair_probabilities must be "sparse", "full" or None')
    if target is not None:
        partner = {i: j for i, j in tpairs} | {j: i for i, j in tpairs}
        pos = [1.0 - (bpp[i, partner[i]] if i in partner else res["p_unpaired"][i]) for i in range(n)]
        res.update(position_defect=pos, ensemble_defect=float(sum(pos)))
    return res


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_sample(seq, k, seed, params="turner2004", settings=None):
    """k structures drawn from the Boltzmann ensemble (stochastic backtracking); seed: integer for
    the random stream. Cost: one partition function plus a little per sample (100 samples: 15 ms at 100 nt, 0.42 s at 400)."""
    import RNA
    _check_bases(seq)
    v = _v2()
    with v.LOCK:
        RNA.init_rand(int(seed) & 0xFFFFFFFF)
        v.use_params(params)
        m = v.md(settings)
        m.uniq_ML = 1  # required for stochastic backtracking
        f = RNA.fold_compound(seq, m)
        f.exp_params_rescale(f.mfe()[1])
        f.pf()
        return list(f.pbacktrack(int(k))) if int(k) > 0 else []


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_suboptimal(seq, delta, max_structures=10000, max_seconds=10.0, params="turner2004", settings=None):
    """All structures within delta kcal/mol of the MFE (Wuchty), as (structures sorted by energy,
    truncated). Enumerated in a forked child, stopped at max_structures or max_seconds
    (truncated=True; then the structures are the first ones in enumeration order, not necessarily
    the lowest). The count grows roughly exponentially with delta and length. Cost: about one fold plus per-structure time (delta 1: 14 ms at 100 nt, 0.24 s at 400 in one test)."""
    _check_bases(seq)
    got, trunc = _v2().subopt_stream(seq, float(delta), int(max_structures), float(max_seconds), params, settings)
    return sorted(got, key=lambda x: x[1]), trunc


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_zuker(seq, params="turner2004", settings=None):
    """Zuker suboptimals: for every possible pair the best structure containing it (deduplicated),
    as [(structure, energy)] sorted by energy. Cost: 33 ms at 100 nt, 0.23 s at 200, 1.6 s at 400."""
    _check_bases(seq)
    v = _v2()
    with v.LOCK, _vienna._quiet_stderr():  # 2.7.2 prints a spurious "[ERROR] Added N bps" line per pair
        sols = v.fc(seq, params, settings).subopt_zuker()
        return sorted(((s.structure, round(s.energy, 2)) for s in sols), key=lambda x: x[1])


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_fold_constrained(seq, constraint, params="turner2004", settings=None):
    """MFE under a constraint string (same characters as vienna185_fold_constrained: '.' free, 'x'
    unpaired, '|' paired, '<' '>' paired downstream/upstream, '()' forced pair). (structure,
    energy), or (None, inf) if nothing satisfies the constraints. Cost: about one fold."""
    import RNA
    _check_bases(seq)
    if len(constraint) != len(seq) or set(constraint) - set(".x|<>()"):
        raise ValueError("constraint must have seq's length and use only . x | < > ( )")
    forced = structure_pairs("".join(c if c in "()" else "." for c in constraint))
    if any(seq[i] + seq[j] not in CANONICAL for i, j in forced):
        return None, float("inf")
    v = _v2()
    with v.LOCK:
        f = v.fc(seq, params, settings)
        f.hc_add_from_db(constraint, RNA.CONSTRAINT_DB_DEFAULT | RNA.CONSTRAINT_DB_ENFORCE_BP)
        st, e = f.mfe()
    return (st, round(e, 2)) if abs(e) < 1e6 and _satisfies(st, constraint) else (None, float("inf"))


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_cofold(a, b, params="turner2004", settings=None):
    """Joint MFE structure of two strands: (structure "a-part&b-part", energy). Cost: 40 ms for 100+100 nt, 0.75 s for 400+400."""
    _check_bases(a)
    _check_bases(b)
    v = _v2()
    with v.LOCK:
        st, e = v.fc(a + "&" + b, params, settings).mfe_dimer()
    return st[:len(a)] + "&" + st[len(a):], round(e, 2)


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_duplex(a, b, params="turner2004", settings=None):
    """Best intermolecular-only hybridization of a with b (RNAduplex): dict(structure, energy,
    region_a, region_b) as in vienna185_duplex. Cost: proportional to len(a)*len(b) (2 ms for 100 x 20 nt, 8 ms for 400 x 20)."""
    import RNA
    _check_bases(a)
    _check_bases(b)
    v = _v2()
    with v.LOCK:
        v.use_params(params)
        if settings:
            raise ValueError("vienna2_duplex uses the default model (settings not supported)")
        d = RNA.duplexfold(a, b)
    pa, pb = d.structure.split("&")
    return dict(structure=d.structure, energy=round(d.energy, 2), region_a=(d.i - len(pa), d.i - 1),
                region_b=(d.j - 1, d.j - 1 + len(pb) - 1))


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_unpaired_probabilities(seq, max_length, window=None, max_span=None, params="turner2004", settings=None):
    """P[i][u-1] = probability that positions i..i+u-1 are all unpaired, u = 1..max_length (None
    past the end). Global ensemble by default; with window/max_span, the RNAplfold local ensemble
    (averaged over windows). Cost: global, max_length 20: 15 ms at 100 nt, 70 ms at 200, 0.64 s at 400."""
    import RNA
    _check_bases(seq)
    n, w = len(seq), int(max_length)
    v = _v2()
    with v.LOCK:
        v.use_params(params)
        m = v.md(settings)
        m.window_size = int(window or n)
        m.max_bp_span = int(max_span or m.window_size)
        f = RNA.fold_compound(seq, m, RNA.OPTION_WINDOW)
        out = [[None] * w for _ in range(n)]

        def cb(vals, size, end, maxsize, what, data=None):  # vals[u]: P(end-u+1 .. end unpaired), 1-based end
            if what & RNA.PROBS_WINDOW_UP:
                for u in range(1, min(size, w) + 1):
                    if vals[u] is not None:
                        out[end - u][u - 1] = float(vals[u])
        f.probs_window(w, RNA.PROBS_WINDOW_UP, cb)
    return out


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_local_pair_probabilities(seq, window, max_span, cutoff=1e-3, params="turner2004", settings=None):
    """RNAplfold local pair probabilities: [(i, j, p)] with p >= cutoff, pairs of span <= max_span
    averaged over windows of `window` nt. Cost: linear in length for a fixed window (7 ms at 100 nt, 65 ms at 400 with window 80, max_span 50)."""
    import RNA
    _check_bases(seq)
    v = _v2()
    with v.LOCK:
        v.use_params(params)
        m = v.md(settings)
        m.window_size, m.max_bp_span = min(int(window), len(seq)), min(int(max_span), int(window), len(seq))
        f = RNA.fold_compound(seq, m, RNA.OPTION_WINDOW)
        out = {}

        def cb(vals, size, i, maxsize, what, data=None):  # vals[j]: P(i, j), 1-based
            if what & RNA.PROBS_WINDOW_BPP:
                for j in range(i + 1, min(size, len(vals) - 1) + 1):
                    if vals[j] is not None and vals[j] >= cutoff:
                        out[(i - 1, j - 1)] = float(vals[j])
        f.probs_window(0, RNA.PROBS_WINDOW_BPP, cb)
    return [(i, j, p) for (i, j), p in sorted(out.items())]


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_local_fold(seq, max_span, params="turner2004", settings=None):
    """RNALfold: locally stable structures with pair span <= max_span: [(start, structure, energy)]
    sorted by start; structure covers seq[start:start+len(structure)] from the component's first to
    its last paired position (RNALfold's printed output adds the neighbouring unpaired bases).
    Cost: linear in length for a fixed max_span (3 ms at 100 nt, 35 ms at 400 with max_span 50)."""
    import RNA
    _check_bases(seq)
    v = _v2()
    out = []
    with v.LOCK:
        v.use_params(params)
        m = v.md(settings)
        m.window_size = min(int(max_span), len(seq))
        f = RNA.fold_compound(seq, m, RNA.OPTION_WINDOW)
        f.mfe_window_cb(lambda i, j, st, e, data=None: st and out.append(
            (i - 1 + len(st) - len(st.lstrip(".")), st.strip("."), round(e, 2))))  # first..last paired position
    return sorted(out)


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_refolding_path(seq, start_structure, end_structure, width=10, params="turner2004", settings=None):
    """findpath direct refolding path: dict(saddle_energy, barrier_from_start, barrier_from_end,
    path=[(structure, energy)]) as in vienna185_refolding_path (an upper bound on the true barrier).
    Cost: about bp_distance * width energy evaluations (3 ms at 100 nt, 88 ms at 400, MFE to open chain, width 10)."""
    _check_bases(seq)
    v = _v2()
    with v.LOCK:
        steps = v.fc(seq, params, settings).path_findpath(start_structure, end_structure, int(width))
        path = [(s.s, round(s.en, 2)) for s in steps]
    saddle = max(e for _, e in path)
    return dict(saddle_energy=saddle, barrier_from_start=round(saddle - path[0][1], 2),
                barrier_from_end=round(saddle - path[-1][1], 2), path=path)


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_melting_curve(seq, t_min=0.0, t_max=100.0, step=1.0, smoothing=2, params="turner2004", settings=None):
    """Heat capacity C(T) (kcal/(mol K)) from the ensemble free energy (RNAheat): [(T, C)].
    Cost: one partition function per temperature point (0.64 s at 100 nt, 3 s at 200, 16 s at 400 for 0-100 C in steps of 1)."""
    _check_bases(seq)
    st = {k: x for k, x in (settings or {}).items() if k != "temperature"}
    v = _v2()
    with v.LOCK:
        res = v.fc(seq, params, st).heat_capacity(float(t_min), float(t_max), float(step), int(smoothing))
    return [(float(r.temperature), float(r.heat_capacity)) for r in res]


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_consensus_fold(sequences, params="turner2004", settings=None):
    """RNAalifold consensus structure of equal-length aligned sequences ('-' gaps): dict(structure,
    energy, free_energy, covariation) as in vienna185_consensus_fold. Cost: about the number of sequences times a fold."""
    import RNA
    if not sequences or len({len(x) for x in sequences}) != 1:
        raise ValueError("sequences must be a non-empty list of equal-length strings")
    for x in sequences:
        _check_bases(x, "-")
    v = _v2()
    with v.LOCK:
        v.use_params(params)
        f = RNA.fold_compound(list(sequences), v.md(settings), RNA.OPTION_MFE | RNA.OPTION_PF)
        st, e = f.mfe()
        parts = f.eval_covar_structure(st) if hasattr(f, "eval_covar_structure") else None
    cov = round(parts, 2) if parts is not None else None
    return dict(structure=st, energy=round(e, 2), free_energy=None if cov is None else round(e - cov, 2), covariation=cov)


_V2_DIR = os.path.join(os.path.dirname(__file__), "..", "third_party", "ViennaRNA-2.7.2")
_V2_PARFILES = {"turner1999": "rna_turner1999.par", "andronescu2007": "rna_andronescu2007.par",
                "langdon2018": "rna_langdon2018.par"}


def _v2_cli_args(params, settings):
    """Command-line options for the ViennaRNA 2.7.2 programs."""
    args = []
    if params != "turner2004":
        if params not in _V2_PARFILES:
            raise ValueError(f"params must be one of {['turner2004', *_V2_PARFILES]}")
        args += ["-P", os.path.join(_V2_DIR, "share", "ViennaRNA", _V2_PARFILES[params])]
    for k, x in (settings or {}).items():
        if k == "temperature":
            args += ["-T", str(float(x))]
        elif k == "dangles":
            args += ["-d", str(int(x))]
        elif k == "no_gu" and x:
            args.append("--noGU")
        elif k == "no_closing_gu" and x:
            args.append("--noClosingGU")
        elif k == "tetraloops" and not x:
            args.append("--noTetra")
        elif k not in ("no_gu", "no_closing_gu", "tetraloops"):
            raise ValueError(f"setting {k!r} is not supported by this program")
    return args


@tool(flag="allow_other_engines")
@_v2_doc
def vienna2_2d_landscape(seq, structure_a, structure_b, max_distance_a=None, max_distance_b=None, max_seconds=30.0,
                         threads=1, params="turner2004", settings=None):
    """The Boltzmann ensemble of seq projected onto two reference structures (RNA2Dfold, Lorenz et
    al.): every structure is classed by its bp distance to structure_a and to structure_b, and for
    each class (dist_a, dist_b) the program reports its total probability, its lowest-energy
    structure and energy, and its free energy -RT ln Z(class). E.g. with structure_a = the target
    and structure_b = a rival, the classes near (0, d) are the target's basin and those near
    (d, 0) the rival's. Returns dict(finished, ensemble_energy, classes=[dict(dist_a, dist_b,
    probability, mfe, mfe_structure, free_energy)], remainder): with max_distance_a/_b only classes
    with dist_a <= max_distance_a and dist_b <= max_distance_b are computed and everything else is
    pooled into remainder (same fields), else remainder is None. Runs as a separate process with
    `threads` threads (counted against the run's cores), stopped after max_seconds (finished=False,
    other fields None). Cost: grows steeply with length (unlimited distances: 0.07 s at 60 nt,
    0.8 s at 100, 18 s at 150; with both distances limited to 10: 0.3 s at 100 nt, 1.3 s at 150).
    Settings: no_lonely_pairs is not supported by this program."""
    import subprocess
    _check_bases(seq)
    for st in (structure_a, structure_b):
        _check_seq(seq, st)
    args = [os.path.join(_V2_DIR, "bin", "RNA2Dfold"), "-p", "-j", str(int(threads)), *_v2_cli_args(params, settings)]
    if max_distance_a is not None:
        args += ["-K", str(int(max_distance_a))]
    if max_distance_b is not None:
        args += ["-L", str(int(max_distance_b))]
    try:
        r = subprocess.run(args, input=f"{seq}\n{structure_a}\n{structure_b}\n", capture_output=True, text=True,
                           timeout=max(0.0, max_seconds))
    except subprocess.TimeoutExpired:
        return dict(finished=False, ensemble_energy=None, classes=None, remainder=None)
    out = dict(finished=True, ensemble_energy=None, classes=[], remainder=None)
    for line in r.stdout.splitlines():
        if line.startswith("free energy of ensemble"):
            out["ensemble_energy"] = float(line.split("=")[1].split()[0])
            continue
        parts = line.split("\t")
        if len(parts) == 8 and parts[0].lstrip("-").isdigit():
            row = dict(dist_a=int(parts[0]), dist_b=int(parts[1]), probability=float(parts[2]), mfe=float(parts[5]),
                       free_energy=float(parts[6]), mfe_structure=parts[7].strip())
            if row["dist_a"] < 0:
                out["remainder"] = {k: x for k, x in row.items() if not k.startswith("dist")}
            else:
                out["classes"].append(row)
    return out


_RNAXPLORER = os.path.join(os.path.dirname(__file__), "..", "third_party", "RNAxplorer", "bin", "RNAxplorer")


@tool(flag="allow_other_engines")
def rnaxplorer_sample(seq, n_samples=1000, method="RSH", max_seconds=30.0, threads=1):
    """Diverse structures and local minima of seq's energy landscape (RNAxplorer 0.9.0, built on
    ViennaRNA 2.7.2; Entzian et al.): Boltzmann sampling with guiding potentials that penalize
    already well-sampled regions, so later samples move away from the MFE neighbourhood and
    reach alternative low-energy states (possible rivals and kinetic traps) that plain sampling
    rarely draws. method: "RSH" (repellant sampling heuristic, default) or "RS" (repellant
    sampling). Every sample is then descended by a gradient walk to its local minimum. Returns
    dict(finished, samples=[structure, ...], local_minima=[(structure, energy, n_samples_in_basin),
    ...] sorted by energy). Not seeded: repeated calls give different samples. Runs as a separate
    process with `threads` OpenMP threads (counted against the run's cores), stopped after
    max_seconds (finished=False, other fields None). Model: ViennaRNA 2.7.2 defaults only (Turner
    2004, 37 C, dangles 2): RNAxplorer 0.9.0's temperature option returns no samples and its
    parameter-file option crashes, so neither is offered. Cost: about 0.1-0.5 s for 1000 samples at 80 nt (grows with length and
    n_samples). Engine: ViennaRNA 2.7.2 energies, not the judge's (see the vienna2 tools)."""
    import subprocess
    _check_bases(seq)
    if method not in ("RSH", "RS"):
        raise ValueError('method must be "RSH" or "RS"')
    args = [_RNAXPLORER, "-M", method, "-n", str(int(n_samples)), f"--sequence={seq}"]
    env = dict(os.environ, OMP_NUM_THREADS=str(int(threads)))
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=max(0.0, max_seconds), env=env)
    except subprocess.TimeoutExpired:
        return dict(finished=False, samples=None, local_minima=None)
    samples, minima, section = [], [], None
    for line in r.stdout.splitlines():
        if line.startswith("Samples:"):
            section = "s"
        elif line.startswith("Local minima:"):
            section = "m"
        elif section == "s" and line and set(line) <= set("()."):
            samples.append(line)
        elif section == "m":
            parts = line.split()
            if len(parts) == 4 and parts[0].isdigit():
                minima.append((parts[1], float(parts[2]), int(parts[3])))
    return dict(finished=True, samples=samples, local_minima=sorted(minima, key=lambda m: m[1]))


# ---- LinearFold / LinearPartition (flag allow_other_engines) -----------------------------------

_LINEAR = os.path.join(os.path.dirname(__file__), "..", "third_party")


@tool(flag="allow_other_engines")
def linearfold_fold(seq, beam=100, params="vienna", dangles=2, zuker_delta=None):
    """Approximate MFE folding in linear time (LinearFold, Huang et al. 2019): left-to-right
    dynamic programming that keeps only the `beam` best states per position, so it can miss the
    true optimum (larger beam: closer to exact, slower; beam=0 means no pruning). params:
    "vienna" (ViennaRNA 2 Turner 2004 energies, kcal/mol) or "contrafold" (CONTRAfold v2 learned
    scores: higher is better, not energies). dangles: 0 or 2. Returns (structure, energy or score);
    with zuker_delta, a list of (structure, energy or score) Zuker suboptimals within that range
    (kcal/mol for vienna) instead. Not the judge's engine. Runs as a separate process. Cost: about
    linear in length, but at these lengths not faster than an exact fold: 23 ms at 150 nt and
    0.15 s at 400 nt (beam 100 or 0), vs 0.15 s for vienna2_fold at 400 nt; the linear-time
    advantage appears on much longer sequences. With beam 0 and params="vienna" the energy equals
    vienna2_fold's in our tests."""
    import subprocess
    _check_bases(seq)
    if params not in ("vienna", "contrafold") or dangles not in (0, 2):
        raise ValueError('params must be "vienna" or "contrafold"; dangles 0 or 2')
    exe = os.path.join(_LINEAR, "LinearFold", "bin", "linearfold_v" if params == "vienna" else "linearfold_c")
    args = [exe, str(int(beam)), "0", "0", "0", "0", "1" if zuker_delta is not None else "0",
            str(float(zuker_delta if zuker_delta is not None else 5.0)), "", "0", str(int(dangles))]
    out = subprocess.run(args, input=seq + "\n", capture_output=True, text=True, timeout=600).stdout
    if zuker_delta is not None:  # the list follows a header line; the line before it echoes the MFE
        out = out.split("Zuker suboptimal structures...", 1)[-1]
    rows = []
    for line in out.splitlines():
        m = re.match(r"^([().]+)\s+\(\s*(-?[\d.]+)\)", line.strip())
        if m and len(m.group(1)) == len(seq):
            rows.append((m.group(1), float(m.group(2))))
    if zuker_delta is None:
        return rows[0]
    return rows


@tool(flag="allow_other_engines")
def linearpartition_ensemble(seq, beam=100, params="vienna", dangles=2, cutoff=1e-3, mea_gamma=None,
                             threshknot=None):
    """Approximate partition function in linear time (LinearPartition, Zhang et al. 2020): the beam
    keeps the `beam` best states per position, so probabilities are approximate (beam=0: no
    pruning). params "vienna" (ViennaRNA 2 Turner 2004) or "contrafold" (CONTRAfold v2 learned
    model); dangles 0 or 2. Returns dict(ensemble_energy (vienna, kcal/mol) or log_partition
    (contrafold), pairs=[(i, j, p)] with p >= cutoff, and with mea_gamma: mea_structure (MEA,
    gamma as in the LinearPartition paper; default there is 3), with threshknot (a threshold, e.g.
    0.3): threshknot_pairs = [(i, j)], ThreshKnot's pairs, which may cross (pseudoknots, outside
    the judge's model)). Not the judge's engine. Runs as a separate process. Cost: 65 ms at 150 nt,
    0.59 s at 400 nt (beam 100); beam 0 is slightly slower and matched vienna2_partition in our
    tests (ensemble energy within 1e-4, pair probabilities within 2e-3)."""
    import subprocess
    import tempfile
    _check_bases(seq)
    if params not in ("vienna", "contrafold") or dangles not in (0, 2):
        raise ValueError('params must be "vienna" or "contrafold"; dangles 0 or 2')
    exe = os.path.join(_LINEAR, "LinearPartition", "bin", "linearpartition_v" if params == "vienna" else "linearpartition_c")
    with tempfile.TemporaryDirectory() as d:
        bpp, tk = os.path.join(d, "bpp.txt"), os.path.join(d, "tk")
        args = [exe, str(int(beam)), "0", "1", bpp, "", "0", str(float(cutoff)), "",
                "1" if mea_gamma is not None else "0", str(float(mea_gamma or 3.0)),
                "1" if threshknot is not None else "0", str(float(threshknot or 0.3)), tk + "_" if threshknot is not None else "",
                "", "0", "", "0", str(int(dangles)), ""]
        r = subprocess.run(args, input=seq + "\n", capture_output=True, text=True, timeout=600)
        out, info = r.stdout, r.stderr  # the ensemble free energy is printed on stderr
        res = {}
        m = re.search(r"Free Energy of Ensemble:\s*(-?[\d.]+)", info + out)
        if m:
            res["ensemble_energy"] = float(m.group(1))
        m = re.search(r"Log Partition Coefficient:\s*(-?[\d.]+)", info + out)
        if m:
            res["log_partition"] = float(m.group(1))
        pairs = []
        if os.path.exists(bpp):
            for line in open(bpp):
                parts = line.split()
                if len(parts) == 3 and parts[0].isdigit():
                    p = float(parts[2])
                    if p >= cutoff:
                        pairs.append((int(parts[0]) - 1, int(parts[1]) - 1, p))
        res["pairs"] = pairs
        if mea_gamma is not None:
            res["mea_structure"] = next((l.strip() for l in out.splitlines()
                                         if len(l.strip()) == len(seq) and set(l.strip()) <= set("().")), None)
        if threshknot is not None:
            tkp = []
            files = [f for f in os.listdir(d) if f.startswith("tk")]
            for f in files:
                for line in open(os.path.join(d, f)):
                    parts = line.split()
                    if len(parts) == 3 and parts[0].isdigit() and int(parts[2]) > int(parts[0]):
                        tkp.append((int(parts[0]) - 1, int(parts[2]) - 1))
            res["threshknot_pairs"] = sorted(tkp)
    return res


# ---- EternaFold / CONTRAfold (flag allow_other_engines) ----------------------------------------

_EF = os.path.join(os.path.dirname(__file__), "..", "third_party", "EternaFold")
_EF_PARAMS = {"eternafold": "EternaFoldParams.v1", "contrafold": "contrafold.params.complementary"}
_EF_NOTE = (" Model: model=\"eternafold\" (EternaFold, Wayment-Steele et al. 2022: CONTRAfold's model "
            "retrained on Eterna players' experimental data) or \"contrafold\" (CONTRAfold 2 default "
            "parameters, Do et al. 2006). Scores are learned log-linear scores (higher = more likely), "
            "not free energies, and the model is not the judge's. Runs the contrafold program as a "
            "separate process.")


def _ef_run(mode, seq, model, extra, structure=None):
    import subprocess
    import tempfile
    _check_bases(seq)
    if model not in _EF_PARAMS:
        raise ValueError('model must be "eternafold" or "contrafold"')
    with tempfile.TemporaryDirectory() as d:
        if structure is None:
            inp = os.path.join(d, "s.fa")
            open(inp, "w").write(f">s\n{seq}\n")
        else:
            partner = {}
            for i, j in structure_pairs(structure):
                partner[i], partner[j] = j, i
            inp = os.path.join(d, "s.bpseq")
            open(inp, "w").write("".join(f"{k + 1} {seq[k]} {partner[k] + 1 if k in partner else 0}\n" for k in range(len(seq))))
        args = [os.path.join(_EF, "bin", "contrafold"), mode, inp, "--params",
                os.path.join(_EF, "parameters", _EF_PARAMS[model]), *[a.replace("{d}", d) for a in extra]]
        r = subprocess.run(args, capture_output=True, text=True, timeout=600)
        files = {f: open(os.path.join(d, f)).read() for f in os.listdir(d) if f.startswith("out")}
    return r.stdout + r.stderr, files


@tool(flag="allow_other_engines")
def eternafold_fold(seq, model="eternafold", method="mea", gamma=6.0):
    """Predicted structure of seq. method: "mea" (maximum expected accuracy from posterior pair
    probabilities; gamma trades sensitivity for specificity, larger gamma predicts more pairs,
    default 6), "centroid" (centroid estimator, using gamma likewise) or "viterbi" (the single
    highest-scoring structure, the analogue of an MFE structure). Returns the structure.
    Cost: viterbi 7 ms at 100 nt, 18 ms at 200, 75 ms at 400; mea and centroid compute posterior
    probabilities first (about the cost of eternafold_partition)."""
    flags = {"mea": [], "centroid": ["--centroid"], "viterbi": ["--viterbi"]}
    if method not in flags:
        raise ValueError('method must be "mea", "centroid" or "viterbi"')
    out, _ = _ef_run("predict", seq, model, flags[method] + (["--gamma", str(float(gamma))] if method != "viterbi" else []))
    lines = out.splitlines()
    k = lines.index(">structure")
    return lines[k + 1].strip()


@tool(flag="allow_other_engines")
def eternafold_partition(seq, model="eternafold", cutoff=1e-3):
    """Partition function of seq's ensemble under the model: dict(log_partition, pairs=[(i, j, p)]
    with posterior probability p >= cutoff, p_unpaired = per-position probability of being
    unpaired). Cost: 45 ms at 100 nt, 0.14 s at 200, 0.83 s at 400."""
    out, files = _ef_run("predict", seq, model, ["--posteriors", str(float(min(cutoff, 1e-4))), "{d}/out.post"])
    pairs, paired = [], [0.0] * len(seq)
    for line in files.get("out.post", "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            i = int(parts[0]) - 1
            for x in parts[2:]:
                j, p = x.split(":")
                j, p = int(j) - 1, float(p)
                paired[i] += p
                paired[j] += p
                if p >= cutoff and j > i:
                    pairs.append((i, j, p))
    lp, _ = _ef_run("predict", seq, model, ["--partition"])
    m = re.search(r"Log partition coefficient for .*?:\s*(-?[\d.]+)", lp)
    return dict(log_partition=float(m.group(1)) if m else None, pairs=sorted(pairs),
                p_unpaired=[1.0 - x for x in paired])


@tool(flag="allow_other_engines")
def eternafold_sample(seq, k, model="eternafold"):
    """k structures sampled from the model's ensemble (stochastic traceback). Not seeded by the
    program: repeated calls give different samples. Cost: one partition function plus a little per
    sample."""
    out, _ = _ef_run("sample", seq, model, ["--nsamples", str(int(k))])
    return [l.strip() for l in out.splitlines() if len(l.strip()) == len(seq) and set(l.strip()) <= set("().")]


@tool(flag="allow_other_engines")
def eternafold_score(seq, structure, model="eternafold"):
    """The model's score of seq folded into `structure` (the Viterbi score with every position
    constrained to the structure): comparable to eternafold_fold(method="viterbi")'s structure's
    score, higher = more favourable. Returns None if the structure contains a pair the model can't
    form. Cost: about one fold."""
    _check_seq(seq, structure)
    if impossible_pairs(seq, structure):
        return None
    out, _ = _ef_run("predict", seq, model, ["--viterbi", "--partition", "--constraints"], structure=structure)
    m = re.search(r"Viterbi score for .*?:\s*(-?[\d.]+)", out)
    return float(m.group(1)) if m else None


for _f in (eternafold_fold, eternafold_partition, eternafold_sample, eternafold_score):
    _f.__doc__ = _f.__doc__.rstrip() + _EF_NOTE


# ---- RNAblueprint (no energy model, no flag) -----------------------------------------------------

_RBP_PY = os.environ.get("RIBOVOLVE_RNABLUEPRINT_PY", "/path/to/ribovolve/envs/rnablueprint/bin/python")


def _rbp(req):
    import subprocess
    structures = [req["structures"]] if isinstance(req["structures"], str) else list(req["structures"])
    if not structures or len({len(s) for s in structures}) != 1:
        raise ValueError("structures must be one dot-bracket string or a list of equal-length ones")
    for s in structures:
        structure_pairs(s)
    c = req.get("constraints")
    if c is not None and (len(c) != len(structures[0]) or set(c.upper()) - set("ACGUTWSMKRYBDHVN")):
        raise ValueError("constraints must have the structures' length and use IUPAC codes (ACGUWSMKRYBDHVN)")
    req = dict(req, structures=structures)
    r = subprocess.run([_RBP_PY, os.path.join(os.path.dirname(__file__), "_rnablueprint_helper.py")],
                       input=json.dumps(req), capture_output=True, text=True, timeout=600)
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise RuntimeError(f"RNAblueprint failed: {r.stderr[-500:]}")
    if not out["ok"]:
        raise ValueError(f"RNAblueprint: {out['error']}")
    return out["result"]


@tool()
def rnablueprint_sample(structures, k, constraints=None, seed=0):
    """k sequences drawn uniformly at random from ALL sequences compatible with every given
    structure (RNAblueprint, Hammer et al. 2017): every pair of every structure is A-U, G-C or G-U,
    so one call can satisfy a target and other structures at once (e.g. to keep a rival's pairs
    possible, or for multi-state designs). structures: a dot-bracket string or a list of them (same
    length; their combined pairs must form a bipartite dependency graph, else ValueError).
    constraints: None or an IUPAC string of the same length (A C G U, N any, R = A/G, Y = C/U,
    S = G/C, W = A/U, K = G/U, M = A/C, B/D/H/V = not A/C/G/U). No energy model: sequences are
    uniform over the compatible space (about a third of pairs G-C, the rest A-U/G-U; unpaired bases
    uniform), so they are not optimized for anything. seed: the random stream (same inputs and seed,
    same sequences). Runs in a separate Python process (its package needs Python 3.10). Cost: about
    0.3 s per call to start, then microseconds per sequence."""
    return _rbp(dict(op="sample", structures=structures, k=int(k), constraints=constraints, seed=int(seed)))


@tool()
def rnablueprint_resample(seq, structures, k, start, end=None, constraints=None, seed=0):
    """k variants of seq, each resampling uniformly only the positions that depend on position
    `start` (or on positions start..end), keeping every other position as in seq; dependency follows
    the given structures' pairs (RNAblueprint's dependency graph: positions linked by pairs, and
    for several structures by chains of pairs). With one structure, resampling a paired position
    redraws its pair and resampling an unpaired one redraws that base. seq must already be
    compatible with the structures and constraints. Returns a list of k sequences (they may
    repeat). Cost: about 0.3 s per call to start, then microseconds per variant."""
    _check_bases(seq)
    return _rbp(dict(op="resample", structures=structures, k=int(k), seq=seq, start=int(start),
                     end=None if end is None else int(end), constraints=constraints, seed=int(seed)))


@tool()
def rnablueprint_count(structures, constraints=None):
    """The number of sequences compatible with every given structure and the constraints (exact,
    as a float since it can exceed 10^100): the size of the space rnablueprint_sample draws from.
    Cost: about 0.3 s."""
    return float(_rbp(dict(op="count", structures=structures, k=0, constraints=constraints)))


# ---- RNAstructure (flag allow_other_engines; design also needs allow_existing) -----------------

_RS_NOTE = (" Engine: RNAstructure 6.x (Mathews lab; Turner 2004 nearest-neighbor parameters, with "
            "coaxial stacking in multibranch and exterior loops), not the judge's: its energies and "
            "structures differ from ViennaRNA 1.8.5. temperature in C (default 37). Runs the "
            "RNAstructure programs as separate processes; threads: OpenMP threads for the "
            "multithreaded builds (counted against the run's cores). RNAstructure's GPU builds are not "
            "offered: at 400 nt they were slower than the CPU builds in our tests.")


def _rs():
    from core import _rnastructure
    return _rnastructure


def _rs_t(temperature):
    return [] if temperature is None else ["-t", str(float(temperature) + 273.15)]


def _rs_doc(fn):
    fn.__doc__ = fn.__doc__.rstrip() + _RS_NOTE
    return fn


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_fold(seq, max_structures=1, percent=10, window=0, max_distance=None, temperature=None, threads=1):
    """Minimum free energy structure and suboptimal alternatives (RNAstructure Fold): up to
    max_structures structures within percent % of the MFE energy, each differing from the others by
    at least `window` (RNAstructure's window size; 0 = its default for the length), optionally
    with pairs no farther apart than max_distance. Returns [(structure, energy)], MFE first.
    Cost: 0.5 s at 400 nt with 8 threads, 1.8 s with 1 (about 10x the judge's fold)."""
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        args = [f"{d}/s.fa", f"{d}/o.ct", "-q", "-m", str(int(max_structures)), "-p", str(float(percent)),
                "-w", str(int(window)), *_rs_t(temperature)]
        if max_distance is not None:
            args += ["-md", str(int(max_distance))]
        rs.run("Fold", args, threads)
        return [(rs.to_brackets(len(seq), p), e) for p, e, _ in rs.read_ct(f"{d}/o.ct")]


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_energy(seq, structure, temperature=None):
    """Free energy of seq in `structure` (RNAstructure efn2). structure may contain pseudoknots,
    written with () [] {} <> for crossing pair sets (efn2 scores pseudoknots with its own
    approximate model). Returns (energy, uncertainty) as efn2 reports them (kcal/mol), or
    (inf, None) if a pair can't form. Cost: tens of ms (process start dominates)."""
    _check_bases(seq)
    rs = _rs()
    pairs = rs.from_brackets(structure)
    if len(structure) != len(seq):
        raise ValueError("structure must have seq's length")
    if any(seq[i] + seq[j] not in CANONICAL for i, j in pairs):
        return float("inf"), None
    with rs.Workdir() as d:
        rs.write_ct(f"{d}/s.ct", seq, pairs)
        rs.run("efn2", [f"{d}/s.ct", f"{d}/e.out", *_rs_t(temperature)])
        txt = open(f"{d}/e.out", encoding="utf-8", errors="replace").read()
    m = re.search(r"Energy\s*=\s*(-?[\d.]+)[^\d\n]*([\d.]+)?", txt)  # "Energy = -21.9 ± 0.6"
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None) if m else (None, None)


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_partition(seq, cutoff=1e-3, temperature=None, threads=1):
    """Partition function (RNAstructure partition): dict(ensemble_energy, pairs=[(i, j, p)] with
    p >= cutoff, p_unpaired per position). Cost: 1.7 s at 400 nt with 8 threads, 5.7 s with 1."""
    import math as _m
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        rs.run("partition", [f"{d}/s.fa", f"{d}/s.pfs", "-q", *_rs_t(temperature)], threads)
        txt = rs.run("EnsembleEnergy", [f"{d}/s.pfs"])
        rs.run("ProbabilityPlot", [f"{d}/s.pfs", f"{d}/pp.txt", "-t"])
        pairs, paired = [], [0.0] * len(seq)
        for line in open(f"{d}/pp.txt").read().splitlines()[2:]:
            parts = line.split()
            if len(parts) == 3:
                i, j, p = int(parts[0]) - 1, int(parts[1]) - 1, 10 ** (-float(parts[2]))
                paired[i] += p
                paired[j] += p
                if p >= cutoff:
                    pairs.append((min(i, j), max(i, j), p))
    m = re.search(r"Ensemble energy for .*?:\s*(-?[\d.]+)", txt)
    return dict(ensemble_energy=float(m.group(1)) if m else None, pairs=sorted(pairs),
                p_unpaired=[1.0 - x for x in paired])


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_mea(seq, gamma=1.0, max_structures=1, percent=10, window=0, temperature=None, threads=1):
    """Maximum expected accuracy structures (RNAstructure MaxExpect, from the partition function):
    the structure maximizing the expected number of correctly predicted pairs and unpaired bases
    (pairs weighted by gamma), plus up to max_structures - 1 alternatives within percent %.
    Returns [(structure, expected_accuracy_score)]. Cost: one partition function plus a little."""
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        rs.run("partition", [f"{d}/s.fa", f"{d}/s.pfs", "-q", *_rs_t(temperature)], threads)
        rs.run("MaxExpect", [f"{d}/s.pfs", f"{d}/m.ct", "-g", str(float(gamma)), "-s", str(int(max_structures)),
                             "-p", str(float(percent)), "-w", str(int(window))], threads)
        return [(rs.to_brackets(len(seq), p), e) for p, e, _ in rs.read_ct(f"{d}/m.ct")]


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_probknot(seq, iterations=1, min_helix=3, temperature=None, threads=1):
    """Pseudoknotted structure from pair probabilities (RNAstructure ProbKnot: pairs i-j where j is
    i's most probable partner and vice versa, helices of at least min_helix pairs). Pseudoknots are
    outside the judge's model (ViennaRNA 1.8.5 MFE structures are nested). Returns a structure in
    () [] {} <> notation. Cost: one partition function plus a little."""
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        rs.run("partition", [f"{d}/s.fa", f"{d}/s.pfs", "-q", *_rs_t(temperature)], threads)
        rs.run("ProbKnot", [f"{d}/s.pfs", f"{d}/k.ct", "-i", str(int(iterations)), "-m", str(int(min_helix))], threads)
        p, _, _ = rs.read_ct(f"{d}/k.ct")[0]
        return rs.to_brackets(len(seq), p)


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_sample(seq, k, seed, temperature=None, threads=1):
    """k structures sampled from the Boltzmann ensemble (RNAstructure stochastic); seed: integer
    random seed (same seed, same samples). Cost: one partition function plus a little per sample."""
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        rs.run("partition", [f"{d}/s.fa", f"{d}/s.pfs", "-q", *_rs_t(temperature)], threads)
        rs.run("stochastic", [f"{d}/s.pfs", f"{d}/st.ct", "-e", str(int(k)), "-s", str(int(seed) % (2 ** 31))], threads)
        return [rs.to_brackets(len(seq), p) for p, _, _ in rs.read_ct(f"{d}/st.ct")]


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_suboptimal(seq, delta, temperature=None):
    """All suboptimal structures within delta kcal/mol of the MFE (RNAstructure AllSub; RNAstructure
    limits the enumeration internally and can return fewer than exist for large delta). Returns
    [(structure, energy)] sorted by energy, each structure once (AllSub itself can list one twice). Cost: grows quickly with delta and length (seconds to
    minutes at 100+ nt for delta > 2)."""
    _check_bases(seq)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/s.fa", "s", seq)
        rs.run("AllSub", [f"{d}/s.fa", f"{d}/a.ct", "-a", str(float(delta)), *_rs_t(temperature)])
        seen = {}
        for p, e, _ in rs.read_ct(f"{d}/a.ct"):  # AllSub can write a structure more than once
            seen.setdefault(rs.to_brackets(len(seq), p), e)
        return sorted(seen.items(), key=lambda x: x[1])


def _rs_two(prog, a, b, temperature, threads):
    _check_bases(a)
    _check_bases(b)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_fasta(f"{d}/a.fa", "a", a)
        rs.write_fasta(f"{d}/b.fa", "b", b)
        rs.run(prog, [f"{d}/a.fa", f"{d}/b.fa", f"{d}/o.ct", *_rs_t(temperature)], threads)
        pairs, e, full = rs.read_ct(f"{d}/o.ct")[0]
    # the CT joins the strands with a linker of 'I' bases: map positions back to a + "&" + b
    idx = {}
    k = 0
    for pos, c in enumerate(full):
        if c != "I":
            idx[pos] = k
            k += 1
    ps = [(idx[i], idx[j]) for i, j in pairs if i in idx and j in idx]
    s = list("." * (len(a) + len(b)))
    for i, j in ps:
        s[i], s[j] = "(", ")"
    st = "".join(s)
    return st[:len(a)] + "&" + st[len(a):], e


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_bifold(a, b, temperature=None, threads=1):
    """Joint lowest free energy structure of two strands with intramolecular and intermolecular
    pairs (RNAstructure bifold): (structure "a-part&b-part", energy). Cost: about one fold of the
    combined length."""
    return _rs_two("bifold", a, b, temperature, threads)


@tool(flag="allow_other_engines")
@_rs_doc
def rnastructure_duplex(a, b, temperature=None, threads=1):
    """Lowest free energy duplex of two strands with intermolecular pairs only (RNAstructure
    DuplexFold): (structure "a-part&b-part", energy). Cost: proportional to len(a)*len(b)."""
    return _rs_two("DuplexFold", a, b, temperature, threads)


@tool(flag=("allow_existing", "allow_other_engines"))
def rnastructure_design(target, max_seconds, max_defect=None, seed=0, preselect=False, threads=1):
    """RNAstructure's design program (Bellaousov et al. 2018), a complete inverse-folding method:
    hierarchically decomposes the target, designs leaves by sampling and mutation, and
    recombines, minimizing the normalized ensemble defect (expected fraction of nucleotides not in
    their target state, under RNAstructure's partition function and Turner 2004 parameters, not
    the judge's model). max_defect: stop once the normalized defect is at or below it (program
    default if None); preselect: start from RNAstructure's pre-selected helix/loop sequences
    instead of random ones; seed: random seed. Stopped after max_seconds of wall-clock time.
    Returns dict(sequence, finished, normalized_defect) (sequence None if not finished). The
    sequence is not evaluated: pass it to model.evaluate. Runs as a separate process. Cost: seconds for ~50 nt (3 s for a 49-nt toy); much longer for
    long targets."""
    import subprocess
    pairs = structure_pairs(target)
    rs = _rs()
    with rs.Workdir() as d:
        rs.write_ct(f"{d}/t.ct", "N" * len(target), pairs)
        args = [f"{d}/t.ct", "-o", f"{d}/o.ct", "-s", str(int(seed) % (2 ** 31))]
        if max_defect is not None:
            args += ["-e", str(float(max_defect))]
        if preselect:
            args.append("-p")
        try:
            out = rs.run("design", args, threads, timeout=max(0.0, max_seconds))
        except subprocess.TimeoutExpired:
            return dict(sequence=None, finished=False, normalized_defect=None)
        seq = rs.read_ct(f"{d}/o.ct")[0][2]
    m = re.search(r"NED\s*=\s*([\d.eE+-]+)", out)
    return dict(sequence=seq, finished=True, normalized_defect=float(m.group(1)) if m else None)



_IR_PY = os.environ.get("RIBOVOLVE_INFRARED_PY", "/path/to/ribovolve/envs/infrared/bin/python")


@tool(flag="allow_other_engines")
def rnaredprint_sample(structures, k, energy_weights=None, energy_model="stacking", gc_weight=0.0, gc_target=None,
                       gc_tolerance=0.05, constraints=None, seed=0, max_seconds=60.0):
    """k sequences compatible with every given structure, sampled with probability proportional to
    exp(-sum_t energy_weights[t] * E_t(seq) + gc_weight * GC(seq)) (RNARedPrint's approach,
    Hammer, Ponty, Will et al. 2019, via the Infrared library): E_t is a simplified energy of the
    sequence in structure t (energy_model "stacking": nearest-neighbour stacking energies of
    stacked pairs; "basepair": per-pair energies with a terminal-pair term), not Turner loop
    energies and not the judge's model. energy_weights: one per structure (default 1 each; larger
    = stronger preference for low energy in that structure; 0 = only compatibility; a negative
    weight disfavours that structure). gc_target (fraction 0..1): instead of gc_weight, adapt the
    weights so samples have GC content within gc_tolerance of the target (multi-dimensional
    Boltzmann sampling). constraints: None or an IUPAC string. seed: random stream. Returns a list of
    dict(sequence, gc_content, energies=[E_t for each structure]). structures: one dot-bracket
    string or a list (all pairs of all structures must be satisfiable; the cost grows with the
    tree width of the combined dependency graph, so many crossing structures get slow). Runs in a
    separate Python process (its package needs Python 3.12), stopped after max_seconds (then
    RuntimeError). Cost: about 1 s per call to start, then milliseconds per sample for one or two
    structures of ~100 nt."""
    import subprocess
    structures = [structures] if isinstance(structures, str) else list(structures)
    if not structures or len({len(s) for s in structures}) != 1:
        raise ValueError("structures must be one dot-bracket string or a list of equal-length ones")
    for s in structures:
        structure_pairs(s)
    if energy_model not in ("stacking", "basepair"):
        raise ValueError('energy_model must be "stacking" or "basepair"')
    w = [1.0] * len(structures) if energy_weights is None else [float(x) for x in energy_weights]
    if len(w) != len(structures):
        raise ValueError("energy_weights needs one weight per structure")
    if constraints is not None and (len(constraints) != len(structures[0]) or set(constraints.upper()) - set("ACGUTWSMKRYBDHVN")):
        raise ValueError("constraints must have the structures' length and use IUPAC codes")
    req = dict(structures=structures, k=int(k), energy_weights=w, energy_model=energy_model, gc_weight=float(gc_weight),
               gc_target=None if gc_target is None else float(gc_target), gc_tolerance=float(gc_tolerance),
               constraints=constraints, seed=int(seed))
    try:
        r = subprocess.run([_IR_PY, os.path.join(os.path.dirname(__file__), "_infrared_helper.py")],
                           input=json.dumps(req), capture_output=True, text=True, timeout=max(0.0, max_seconds))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"rnaredprint_sample did not finish within {max_seconds} s")
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise RuntimeError(f"Infrared failed: {r.stderr[-500:]}")
    if not out["ok"]:
        raise ValueError(f"Infrared: {out['error']}")
    return out["result"]


_FASTMOTIF = os.path.join(os.path.dirname(__file__), "..", "third_party", "FastMotif", "bin", "fastmotif_main")


@tool(flag="allow_other_engines")
def fastmotif_scan(target, max_seconds=60.0, threads=1):
    """Minimal undesignable motifs of a target (FastMotif, Zhou, Tang, Mathews and Huang, RECOMB
    2024/2025): substructures for which a rival substructure has lower or equal free energy for
    EVERY sequence, so no sequence can make the target its unique MFE structure. Each motif comes
    with the rival(s) that prove it. Energy model: LinearFold's ViennaRNA 2 / Turner 2004
    parameters with dangles 2 and special hairpins, NOT the judge's ViennaRNA 1.8.5 (Turner 1999,
    dangles 1): a motif undesignable under Turner 2004 can be designable under the judge (all
    Eterna100 V1 targets have known solutions under 1.8.5). Returns dict(finished, motifs=[dict(
    start, end, internal_pairs, boundary_pairs, motif (dot-bracket patterns, "(*)" = a boundary
    pair whose inside is left out), rivals (rival structures, for the region start..end or the
    whole target as FastMotif reports them), target_region (the target's substructure the rival
    competes with))]); an empty list means none was found. Runs as a separate process with
    `threads` threads, stopped after max_seconds (finished=False, motifs None). Cost: seconds to
    minutes (18 s for an 80-nt three-way-junction example on 4 cores)."""
    import subprocess
    import tempfile
    structure_pairs(target)
    with tempfile.TemporaryDirectory() as d:
        for f in ("u.txt", "d.txt"):  # fresh, empty motif libraries per call (FastMotif appends to them)
            open(os.path.join(d, f), "w").close()
        env = dict(os.environ, OMP_NUM_THREADS=str(int(threads)), PATH_UNDESIGNABLE_LIB=os.path.join(d, "u.txt"),
                   PATH_DESIGNABLE_LIB=os.path.join(d, "d.txt"))
        try:
            r = subprocess.run([_FASTMOTIF, "--alg", "fastmotif"], input=target + "\n", capture_output=True, text=True,
                               cwd=d, env=env, timeout=max(0.0, max_seconds))
        except subprocess.TimeoutExpired:
            return dict(finished=False, motifs=None)
    motifs = []
    for line in r.stdout.splitlines():
        if line.startswith('{"bpairs"'):
            m = json.loads(line)
            motifs.append(dict(start=m["start"], end=m["end"], internal_pairs=[tuple(p) for p in m["ipairs"]],
                               boundary_pairs=[tuple(p) for p in m["bpairs"] if p[0] >= 0], motif=m["dot-bracket"],
                               rivals=m["y_rivals"], target_region=m["y_sub"]))
    return dict(finished=True, motifs=motifs)


# ---- LLM calls (flag allow_llm) ------------------------------------------------------------------

_LLM = {}  # set by the worker for runs with allow_llm: socket path and run id of the harness's proxy


@tool(flag="allow_llm")
def ask_llm(prompt, system=None, max_tokens=2000, effort="low", max_seconds=120.0):
    """Ask a large language model (Claude Sonnet 5, with adaptive thinking) a question and get its
    text answer, at run time, from inside the program. prompt: the question (str); system: an
    optional system prompt; max_tokens: ignored (kept for compatibility): every call may use up to
    16000 output tokens, thinking included, far more than answers normally need, so in practice they
    are not cut off; effort: "low", "medium" or "high" (how much it thinks: more is
    slower); max_seconds: give up waiting after this many seconds (TimeoutError). Returns
    dict(text, input_tokens, output_tokens, seconds). The model sees only what is in the prompt and
    keeps no memory between calls; its answers are not checked. Calls are not rationed: a program
    may make as many as it finds useful, and the only cost to the run is the time spent waiting for
    answers. A failed call raises RuntimeError with the reason; so does any call in a run where LLM
    calls are not offered (e.g. some instances), at once. Time (measured): about 1 s plus 75-105 output tokens per second, thinking
    included (a one-line answer 1-3 s; about 17 s for 1300 tokens at effort "low", 21 s for 2000 at
    "medium", 76 s for 8000 at "high"). The model runs outside the program's process and uses none
    of its cores, so the run's wall-clock budget is spent only while the program waits for an
    answer: calls can be made from a background thread (threading) while the program keeps working
    (a call in flight does not hold up other model calls), and several calls can be in flight at
    once."""
    import socket
    if not _LLM:
        raise RuntimeError("LLM calls are not available for this run")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(max(1.0, float(max_seconds)))
            s.connect(_LLM["socket"])
            with s.makefile("rwb") as f:
                f.write((json.dumps(dict(run=_LLM["run"], prompt=prompt, system=system, max_tokens=int(max_tokens),
                                         effort=effort)) + "\n").encode())
                f.flush()
                line = f.readline()
    except socket.timeout:
        raise TimeoutError(f"no answer within {max_seconds:g} s") from None
    if not line:
        raise RuntimeError("no answer from the LLM service")
    out = json.loads(line)
    if "error" in out:
        raise RuntimeError(out["error"])
    return out
