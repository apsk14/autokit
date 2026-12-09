"""Oracle: budgeted access to the judge and the tools, for design programs (evolve/). Programs get
two views of it: Model (the target, the judge's evaluate calls and the run's enabled tools from
core.api) and Run (budget, resources, best so far, phase labels and notes). The budget is
wall-clock time; once it is used up, model calls raise BudgetExhausted (the worker also raises it
on a timer). The oracle remembers the best sequence the judge evaluated, so a program that crashes
or runs out of time still gets credit for it, and it records a trace of the run (improvements,
checkpoints, time per phase and per tool) for feedback.

Positions are 0-based throughout. Pairs are (i, j) with i < j.
"""
import multiprocessing
import os
import threading
import time
from dataclasses import dataclass, field
from functools import wraps
from typing import NamedTuple

from core import _vienna, api
from core.candidate import BASES
from core.evaluator import METRICS, Evaluator, _compute
from core.puzzle import Puzzle
from core.structure import CANONICAL, base_pairs, elements, pair_diff, pair_table


VIOLATION_GAP = 1.0   # kcal/mol added to gap, and 1 added to bp_distance, per pair a design rule is short by


class BudgetExhausted(Exception):
    """The wall-clock budget is used up. Raised by model calls made after that, and by the worker's
    timer at the deadline."""


@dataclass(frozen=True)
class Result:
    """One evaluated sequence. gap = target_energy - mfe (kcal/mol, >= 0 for valid sequences)."""
    seq: str
    valid: bool                 # False if a target pair can't pair (A-U, G-C, G-U only); not folded
    structure: str | None       # MFE structure (dot-bracket), None if not valid
    mfe: float | None
    target_energy: float | None
    gap: float                  # inf if not valid
    bp_distance: int            # NUMBER of base pairs differing from the target (number of target pairs if not valid)
    solved: bool                # MFE structure == target
    missing: tuple = ()         # target pairs absent from the MFE structure
    extra: tuple = ()           # MFE pairs absent from the target
    violations: int = 0         # design rules broken (see Oracle rules); folded into gap and bp_distance

    @property
    def wrong_pairs(self):
        """The pairs that differ from the target: missing + extra (len == bp_distance, unless the
        run has design rules: then bp_distance also counts `violations`)."""
        return self.missing + self.extra

    @property
    def bp(self):
        """Old name of bp_distance (a count, not a list), kept so older programs still run."""
        return self.bp_distance

    @property
    def key(self):
        """Sort key: solved first, then lower gap, then lower bp_distance."""
        return (not self.solved, self.gap, self.bp_distance)


class LoopTerm(NamedTuple):
    """One term of a structure's energy (see Oracle.loop_terms)."""
    kind: str            # "external", "stack", "interior" (incl. bulges), "hairpin", "multi"
    closing: tuple | None
    inner: tuple | None
    energy: float        # kcal/mol
    positions: tuple     # every position whose base this term's energy depends on


def term_positions(kind, closing, inner, pt):
    """Positions a Vienna 1.8.5 loop term depends on (-d1 dangles), from fold.c: stacks and bulges
    depend only on their pairs; interior loops also on the four mismatch bases next to the pairs
    (1x1, 2x1, 2x2 tables: all loop bases); hairpins of 3 only on the closing pair, of 4 on all six
    bases (tetraloop bonus), larger ones on the pair and the first and last loop bases; multiloops
    and the external loop on every pair touching the loop and the unpaired bases next to them."""
    n = len(pt)
    unpaired = lambda k: 0 <= k < n and pt[k] < 0
    if kind == "stack":
        return tuple(sorted({*closing, *inner}))
    if kind == "interior":
        (i, j), (p, q) = closing, inner
        out = {i, j, p, q}
        if p - i - 1 > 0 and j - q - 1 > 0:  # interior loop, not a bulge
            out |= {i + 1, j - 1, p - 1, q + 1}
        return tuple(sorted(out))
    if kind == "hairpin":
        i, j = closing
        size = j - i - 1
        return tuple(range(i, j + 1)) if size == 4 else (i, j) if size == 3 else (i, i + 1, j - 1, j)

    def branches(lo, hi):  # pairs directly inside (lo, hi); (-1, n) for the external loop
        out, k = [], lo + 1
        while k < hi:
            if pt[k] > k:
                out.append((k, pt[k]))
                k = pt[k] + 1
            else:
                k += 1
        return out
    lo, hi = closing if kind == "multi" else (-1, n)
    out = set(closing) if kind == "multi" else set()
    if kind == "multi":
        out |= {k for k in (lo + 1, hi - 1) if unpaired(k)}
    for p, q in branches(lo, hi):
        out |= {p, q} | {k for k in (p - 1, q + 1) if lo < k < hi and unpaired(k)}
    return tuple(sorted(out))


@dataclass
class _Phase:
    seconds: float = 0.0
    folds: int = 0
    energies: int = 0
    calls: int = 0
    improvements: int = 0


@dataclass
class Trace:
    improvements: list = field(default_factory=list)   # dicts: t_s, cpu_s, folds, phase, gap, bp, solved
    checkpoints: list = field(default_factory=list)    # (fraction of budget, best gap, best bp)
    phases: dict = field(default_factory=dict)         # name -> _Phase
    tools: dict = field(default_factory=dict)          # tool name -> {"calls", "seconds", "errors"}
    notes: list = field(default_factory=list)          # run.log() messages
    rejected: int = 0                                  # sequences with an unpairable target pair
    impossible_structures: int = 0                     # energy() calls on structures the sequence can't form
    inverse_calls: int = 0


def _fold_job(args):
    """Pool worker: everything Evaluation needs except the score (MFE only)."""
    seq, target = args
    return _compute(seq, target, False)


class Oracle:
    """Budgeted access to the judge and the tools for one target structure.

    budget: wall-clock seconds the program may use. workers: processes for parallel folding in
    evaluate_many (created here, before the program runs; 1 = fold in this process). flags /
    tool_overrides: which core.api tools the run offers (see api.enabled_tools). resources: what
    the run was given (cores, gpu, memory), reported to the program by run.resources().
    """

    def __init__(self, target, budget, puzzle_id=0, flags=None, tool_overrides=None, workers=1, resources=None,
                 fold_budget=None, rules=None, start=None):
        """rules: a core.validity.Validity for this target, or None. With rules, every sequence is
        first projected onto the locked positions (their bases are overwritten, so what is folded
        and returned always honours the locks), and each shortfall against the G-C / G-U / A-U
        rules, and each base by which the longest run exceeds a consecutive-run limit, adds
        VIOLATION_GAP to its gap and 1 to its bp_distance. A fold-correct sequence that
        breaks a rule is not `solved`. start: a sequence the run begins from, folded once before
        the program starts and available to it as model.start. Without rules nothing changes."""
        self.rules = rules if rules is not None and rules.constrained else None
        self.start = self._project(start) if start else None
        self.target = target
        self.n = len(target)
        self.pt = pair_table(target)
        self.pairs = sorted(base_pairs(target))
        self.elements = [dict(name=e.name, kind=e.kind, pairs=tuple(e.pairs), unpaired=tuple(e.unpaired))
                         for e in elements(target)]
        self.budget = budget
        # A fold budget makes a run deterministic: the program paces itself by work done, not by a
        # real clock, so the same seed takes the same branches. `budget` stays as a wall-clock
        # backstop for a program that stops folding and spins in pure Python.
        self.fold_budget = fold_budget
        self.on_improve = None   # optional callback(improvement dict): the worker saves each new best, in case it is killed
        self.flags = {**api.FLAGS, **(flags or {})}
        self.tools = api.enabled_tools(self.flags, tool_overrides)
        self.resources = dict(resources or {})
        self._ev = Evaluator(Puzzle(puzzle_id, "", 0, target), ensemble=False, metric=METRICS["gap"])
        self._pid = puzzle_id
        self._owner = os.getpid()
        self._lock = threading.RLock()
        self._pool = multiprocessing.get_context("fork").Pool(workers) if workers > 1 else None
        self.workers = workers
        self.best = None
        self.folds = 0
        self.energies = 0
        self.trace = Trace()
        self._phase = "main"
        self._next_checkpoint = 0.1
        self._t0 = time.monotonic()
        self._cpu0 = self._raw_cpu()
        self._phase_start = 0.0

    def close(self):
        if self._pool:
            self._pool.terminate()
            self._pool = None

    # ---- budget -------------------------------------------------------------------------------

    @staticmethod
    def _raw_cpu():
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    def time_used(self):
        """Wall-clock seconds since the run started."""
        return time.monotonic() - self._t0

    def cpu_used(self):
        """CPU seconds used so far by this process and its finished children (for analysis)."""
        return self._raw_cpu() - self._cpu0

    def remaining(self):
        """Wall-clock seconds left (may be negative once exhausted)."""
        return self.budget - self.time_used()

    def _charge(self):
        if os.getpid() != self._owner:
            raise RuntimeError("model calls must be made from the program's main process (child processes "
                               "can compute anything else; pass their sequences back to evaluate them)")
        used = self.time_used()
        while used >= self._next_checkpoint * self.budget and self._next_checkpoint <= 1.0001:
            b = self.best
            self.trace.checkpoints.append((round(self._next_checkpoint, 1), b.gap if b else None,
                                           b.bp_distance if b else None))
            self._next_checkpoint += 0.1
        if self.fold_budget is not None and self.folds >= self.fold_budget:
            raise BudgetExhausted(f"fold budget of {self.fold_budget:g} folds used up")
        if used >= self.budget:
            raise BudgetExhausted(f"wall-clock budget of {self.budget:g} s used up")
        self._stat().calls += 1

    def _stat(self, name=None):
        return self.trace.phases.setdefault(name or self._phase, _Phase())

    def phase(self, name):
        """Name the part of the program now running (e.g. "climb", "polish"); time, folds and
        improvements are credited to it in the run's trace."""
        with self._lock:
            now = self.time_used()
            if self._phase_start is not None:
                self._stat().seconds += now - self._phase_start
            self._phase, self._phase_start = str(name)[:40], now

    def log(self, message):
        """A short note for the run's feedback (at most 50 kept, 200 characters each)."""
        with self._lock:
            if len(self.trace.notes) < 50:
                self.trace.notes.append(str(message)[:200])

    # ---- the judge ----------------------------------------------------------------------------

    def _check(self, seq):
        if len(seq) != self.n or set(seq) - set(BASES):
            raise ValueError(f"sequence must be {self.n} characters of {BASES}")

    def _project(self, seq):
        """seq with every locked position set to its required base."""
        if not self.rules or not self.rules.locked or not seq:
            return seq
        s = list(seq)
        for i, b in self.rules.locked.items():
            s[i] = b
        return "".join(s)

    def _violations(self, seq):
        return self.rules.shortfall(seq) if self.rules else 0

    def _record(self, r):
        if r.valid and (self.best is None or r.key < self.best.key):
            self.best = r
            self._stat().improvements += 1
            # seq / structure are for analysis and for handing a run's trajectory to another
            # searcher; the feedback renderer names the fields it shows, so they never reach
            # the proposer (sequences stay stripped for puzzle targets).
            self.trace.improvements.append(dict(t_s=round(self.time_used(), 3), cpu_s=round(self.cpu_used(), 2),
                                                folds=self.folds, phase=self._phase, gap=r.gap, bp=r.bp_distance,
                                                solved=r.solved, seq=r.seq, structure=r.structure))
            if self.on_improve is not None:
                try:
                    self.on_improve(self.trace.improvements[-1])
                except Exception:   # a failed save must never end the run
                    pass
        return r

    def evaluate(self, seq):
        """Fold `seq` with the judge (one fold) and compare with the target. A sequence with a
        target pair that can't pair is not folded and comes back with valid=False."""
        return self.evaluate_many([seq])[0]

    def evaluate_many(self, seqs):
        """evaluate() for a list of sequences. Repeats are folded once (cached for the run); new
        sequences are folded in parallel across the run's worker processes when there are several."""
        with self._lock:
            seqs = list(seqs)
            for seq in seqs:
                self._check(seq)
            seqs = [self._project(s) for s in seqs]
            valid = [all(seq[i] + seq[j] in CANONICAL for i, j in self.pairs) for seq in seqs]
            if any(valid):
                self._charge()
            todo = list(dict.fromkeys(s for s, v in zip(seqs, valid) if v and self._ev.lookup(s) is None))
            if self._pool and len(todo) > 1:
                raws = self._pool.map(_fold_job, [(s, self.target) for s in todo],
                                      chunksize=max(1, len(todo) // (4 * self.workers)))
            else:
                raws = [_compute(s, self.target, False) for s in todo]
            for s, raw in zip(todo, raws):
                self._ev.add_folded(s, raw)
            self.folds += len(todo)
            self._stat().folds += len(todo)
            out = []
            for seq, v in zip(seqs, valid):
                if not v:
                    self.trace.rejected += 1
                    out.append(Result(seq, False, None, None, None, float("inf"), len(self.pairs), False))
                    continue
                e = self._ev.lookup(seq)
                missing, extra = pair_diff(e.structure, self.target)
                v = self._violations(seq)
                out.append(self._record(Result(seq, True, e.structure, e.mfe, e.target_energy,
                                               round(e.target_energy - e.mfe + VIOLATION_GAP * v, 2),
                                               e.bp_distance + v, e.solved and v == 0,
                                               tuple(missing), tuple(extra), v)))
            return out

    # ---- tools ------------------------------------------------------------------------------

    def call_tool(self, name, *args, **kwargs):
        """Call core.api tool `name` (if enabled for this run), timed and counted in the trace."""
        if name not in self.tools:
            raise AttributeError(f"tool {name!r} is not available in this run")
        with self._lock:
            self._charge()
        stats = self.trace.tools.setdefault(name, dict(calls=0, seconds=0.0, errors=0))
        t = time.monotonic()
        try:
            return api.TOOLS[name]["fn"](*args, **kwargs)
        except Exception:
            stats["errors"] += 1
            raise
        finally:
            stats["calls"] += 1
            stats["seconds"] = round(stats["seconds"] + time.monotonic() - t, 4)

    # Older programs (design(target, oracle, rng)) call these directly on the oracle.
    def energy(self, seq, structure=None):
        self._check(seq)
        with self._lock:
            self._charge()
            self.energies += 1
            self._stat().energies += 1
        e = api.vienna185_energy(seq, structure or self.target)
        if e == float("inf"):
            self.trace.impossible_structures += 1
        return e

    def loop_energies(self, seq, structure=None):
        """Old form: 4-tuples (kind, closing, inner, energy)."""
        return [t[:4] for t in self.loop_terms(seq, structure)]

    def loop_terms(self, seq, structure=None):
        self._check(seq)
        with self._lock:
            self._charge()
            self.energies += 1
            self._stat().energies += 1
        return api.vienna185_loop_energies(seq, structure or self.target)

    def inverse_fold(self, start, max_seconds, region=None):
        self._check(start)
        with self._lock:
            self._charge()
        self.trace.inverse_calls += 1
        seq = api.vienna185_inverse_fold(start, self.target, min(max_seconds, max(0.0, self.remaining())), region)["sequence"]
        return self.evaluate(seq)

    def summary(self):
        """Close the current phase; the trace is final after this."""
        self.phase(self._phase)
        return self.trace


class Model:
    """What a design program sees of the judge and the tools: the target's description, the
    judge's evaluate calls, energy/loop_energies defaulting to the target, and every core.api
    tool enabled for the run, as attributes (e.g. model.vienna185_energy). A view of an Oracle."""

    def __init__(self, oracle):
        self._o = oracle
        self.target, self.n, self.pt, self.pairs, self.elements = (
            oracle.target, oracle.n, oracle.pt, oracle.pairs, oracle.elements)
        # design rules, when the run has them: model.rules is a core.validity.Validity, model.locked
        # maps locked position -> base, model.start is the sequence the run began from (or None)
        self.rules, self.start = oracle.rules, oracle.start
        self.locked = dict(oracle.rules.locked) if oracle.rules else {}
        for name in oracle.tools:
            setattr(self, name, self._tool(name))

    def _tool(self, name):
        @wraps(api.TOOLS[name]["fn"])
        def call(*args, **kwargs):
            return self._o.call_tool(name, *args, **kwargs)
        return call

    def tools(self):
        """Names of the tools available in this run."""
        return list(self._o.tools)

    def evaluate(self, seq):
        return self._o.evaluate(seq)

    def evaluate_many(self, seqs):
        return self._o.evaluate_many(seqs)

    def energy(self, seq, structure=None):
        return self._o.energy(seq, structure)

    def loop_energies(self, seq, structure=None):
        return self._o.loop_terms(seq, structure)


class Run:
    """What a design program sees of its run: the wall-clock budget, its resources, the best
    result so far, and labels / notes for the feedback. A view of an Oracle."""

    def __init__(self, oracle):
        self._o = oracle

    @property
    def best(self):
        return self._o.best

    # remaining() / elapsed() are deliberately absent: a program that branches on the wall clock
    # is not reproducible from its seed. Pace with the fold counters below.

    def folds_used(self):
        """Judge folds done so far. Unlike elapsed(), this advances only with work, so a program
        that paces itself by folds takes the same branches on every run of the same seed."""
        return self._o.folds

    def fold_budget(self):
        """The run's fold budget, or None when it is limited by wall-clock time alone."""
        return self._o.fold_budget

    def folds_remaining(self):
        """Folds left in the budget (inf when there is no fold budget)."""
        fb = self._o.fold_budget
        return float("inf") if fb is None else max(0, fb - self._o.folds)

    def cpu_used(self):
        return self._o.cpu_used()

    def resources(self):
        """What this run was given: cores, fold workers, GPU (or None) and memory limits."""
        return dict(self._o.resources, n_cores=len(self._o.resources.get("cores") or []) or 1, fold_workers=self._o.workers)

    def phase(self, name):
        self._o.phase(name)

    def log(self, message):
        self._o.log(message)
