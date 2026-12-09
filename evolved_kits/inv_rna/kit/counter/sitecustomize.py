"""Counts the judge folds a process makes, for the run's fold budget (see ribo_count.c).

Loaded automatically by Python when this directory is on PYTHONPATH. Does nothing unless RIBO_COUNTER names
the shared counter file. When core._vienna is imported it is patched: every call into libRNA's fold is charged
one fold (whichever function makes it) and refuses to run once the budget is used up, as do suboptimal and
zuker, whose output includes the MFE; the other functions are only logged. Results are unchanged.
"""
import functools
import importlib.machinery
import os
import sys

if os.environ.get("RIBO_COUNTER"):
    import ctypes

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ribo_slots as _S

    _lib = ctypes.CDLL(None)               # the preloaded library is already in the process
    try:
        _lib.ribo_add
    except AttributeError:                 # not preloaded: load it explicitly (same counter file)
        _lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libribocount.so"))
        _lib.ribo_attach(os.environ["RIBO_COUNTER"].encode(), 0)
    _lib.ribo_add.argtypes = [ctypes.c_int, ctypes.c_uint64]
    _lib.ribo_log.argtypes = [ctypes.c_int]
    _lib.ribo_over.restype = ctypes.c_int
    _lib.ribo_total.restype = ctypes.c_uint64
    _lib.ribo_limit.restype = ctypes.c_uint64

    class FoldBudgetExhausted(RuntimeError):
        pass

    def _refuse(kind):
        _lib.ribo_log(_S.LOGGED.index(kind))
        raise FoldBudgetExhausted(
            f"fold budget used up ({_lib.ribo_total()} of {_lib.ribo_limit()} judge folds): "
            "no more judge folds; submit your best design")

    def _charged(fn, slot):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            if _lib.ribo_over():
                _refuse("fold_refused")
            _lib.ribo_add(slot, 1)
            return fn(*a, **k)
        return wrapper

    def _logged(fn, slot):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            _lib.ribo_log(slot)
            return fn(*a, **k)
        return wrapper

    def _gated(fn, slot):
        """inverse_fold: its folds are counted inside the library; refuse to start one over budget."""
        @functools.wraps(fn)
        def wrapper(*a, **k):
            if _lib.ribo_over():
                _refuse("inverse_calls_refused")
            _lib.ribo_log(slot)
            return fn(*a, **k)
        return wrapper

    def _patch(mod):
        # every call from Python into libRNA's fold is one judge fold, whichever function makes it
        raw = mod._lib
        raw.fold = _charged(raw.fold, _S.CHARGED.index("fold"))
        for name, slot in _S.CHARGED_CALLS.items():
            if hasattr(mod, name):
                setattr(mod, name, _charged(getattr(mod, name), slot))
        for name in _S.LOGGED:
            f = getattr(mod, name, None)
            if callable(f) and name not in ("inverse_calls_refused", "fold_refused"):
                wrap = _gated if name == "inverse_fold" else _logged
                setattr(mod, name, wrap(f, _S.LOGGED.index(name)))
        mod._ribo_counted = True

    def _patch_log_all(slot_name):
        """Log every public function of a module (ViennaRNA 2.x pieces); results are unchanged."""
        slot = _S.LOGGED.index(slot_name)

        def patch(mod):
            import types
            for name in dir(mod):
                f = getattr(mod, name, None)
                if not name.startswith("_") and isinstance(f, types.FunctionType):
                    setattr(mod, name, _logged(f, slot))
            fc = getattr(mod, "fold_compound", None)       # the RNA package's object interface
            for meth, slot_name in _S.FOLD_COMPOUND_SLOTS.items():
                if fc is not None and hasattr(fc, meth):
                    setattr(fc, meth, _logged(getattr(fc, meth), _S.LOGGED.index(slot_name)))
        return patch

    _TARGETS = {"core._vienna": _patch, "core._vienna2": _patch_log_all("vienna2_tool_calls"),
                "RNA": _patch_log_all("rna_module_calls")}

    class _Finder:
        def find_spec(self, name, path, target=None):
            patcher = _TARGETS.pop(name, None)
            if patcher is None:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            real = spec.loader.exec_module

            def exec_module(module):
                real(module)
                patcher(module)
            spec.loader.exec_module = exec_module
            if not _TARGETS:
                sys.meta_path.remove(self)
            return spec

    sys.meta_path.insert(0, _Finder())
