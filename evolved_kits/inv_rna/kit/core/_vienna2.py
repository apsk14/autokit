"""ViennaRNA 2.x (the `RNA` Python package) for the vienna2_* tools in core.api. Private.

A different engine from the judge's ViennaRNA 1.8.5 (core._vienna): its own library and its own
copies of every global. Both export the same C symbol names, but Python loads extension modules
and ctypes libraries with local symbol scope, so each resolves to itself (tests check the judge is
unchanged after Vienna 2 calls, in either import order).

RNA's parameter set is global, so every call takes LOCK and loads the requested set if another one
is loaded. Model settings go through a model-details object per call (never RNA.cvar globals).
"""
import json
import os
import select
import signal
import threading

import RNA

LOCK = threading.RLock()
PARAMS = {"turner2004": RNA.params_load_RNA_Turner2004, "turner1999": RNA.params_load_RNA_Turner1999,
          "andronescu2007": RNA.params_load_RNA_Andronescu2007, "langdon2018": RNA.params_load_RNA_Langdon2018}
_loaded = ["turner2004"]  # RNA's default
SETTINGS = {"temperature", "dangles", "no_lonely_pairs", "no_gu", "no_closing_gu", "tetraloops"}


def use_params(name):
    if name not in PARAMS:
        raise ValueError(f"params must be one of {sorted(PARAMS)}")
    if _loaded[0] != name:
        PARAMS[name]()
        # Without this, fold compounds created with an explicit model-details object can keep using
        # the previously loaded set (seen in 2.7.2: a fold compound created once without a model
        # object makes the new set take effect; tests check every switch order).
        RNA.fold_compound("GGGGAAAACCCC")
        _loaded[0] = name


def md(settings=None):
    settings = settings or {}
    bad = set(settings) - SETTINGS
    if bad:
        raise ValueError(f"unknown settings {sorted(bad)}; allowed: {sorted(SETTINGS)}")
    m = RNA.md()
    if "temperature" in settings:
        m.temperature = float(settings["temperature"])
    if "dangles" in settings:
        if settings["dangles"] not in (0, 1, 2, 3):
            raise ValueError("dangles must be 0, 1, 2 or 3")
        m.dangles = int(settings["dangles"])
    if "no_lonely_pairs" in settings:
        m.noLP = int(settings["no_lonely_pairs"])
    if "no_gu" in settings:
        m.noGU = int(settings["no_gu"])
    if "no_closing_gu" in settings:
        m.noGUclosure = int(settings["no_closing_gu"])
    if "tetraloops" in settings:
        m.special_hp = int(settings["tetraloops"])
    return m


def fc(seq, params, settings, options=None):
    """A fold compound for seq (call with LOCK held)."""
    use_params(params)
    m = md(settings)
    return RNA.fold_compound(seq, m, options) if options is not None else RNA.fold_compound(seq, m)


def subopt_stream(seq, delta, max_structures, max_seconds, params, settings):
    """Suboptimals within delta (kcal/mol), streamed from a forked child; (list, truncated)."""
    r, w = os.pipe()
    with LOCK:
        pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            import faulthandler
            faulthandler.disable()
            out = os.fdopen(w, "w", buffering=1)
            f = fc(seq, params, settings)
            f.subopt_cb(int(round(delta * 100)), lambda s, e, data=None: s and out.write(f"{s} {e}\n"))
            out.flush()
        finally:
            os._exit(0)
    os.close(w)
    got, data, truncated, done = [], b"", False, False
    import time
    deadline = time.monotonic() + max_seconds
    while not done:
        ready, _, _ = select.select([r], [], [], max(0.0, deadline - time.monotonic()))
        if not ready:
            truncated = True
            break
        chunk = os.read(r, 1 << 16)
        done = not chunk
        data += chunk
        lines = data.split(b"\n")
        data = b"" if done else lines.pop()
        for line in lines:
            parts = line.split()
            if len(parts) == 2:
                got.append((parts[0].decode(), round(float(parts[1]), 2)))
                if len(got) >= max_structures:
                    truncated = done = True
                    break
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    os.close(r)
    os.waitpid(pid, 0)
    return got, truncated
