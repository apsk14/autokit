"""Run one of the solver programs in this directory on a target.

Each solver is a module defining `design(target, model, run, rng)`. It is handed a judge-backed
model, a run handle and a seeded random stream, and it reports candidate sequences to the judge as
it searches; whatever the judge scored best is what comes back here.

  from runner import run_solver, solvers
  print(solvers())                                   # names you can call
  r = run_solver("solver_c", target, seconds=120, seed=0)
  print(r["seq"], r["gap"], r["bp"], r["solved"], r["error"])
  for i in r["improvements"]:          # the search's trajectory, not just its answer
      print(i["t_s"], i["folds"], i["phase"], i["gap"], i["bp"], i["seq"])
  print(r["phases"], r["notes"])       # where its time went, and anything it logged

A solver stops when its time runs out, or earlier if it has nothing left to try. `seconds` is wall
clock, and it is the only limit. Different seeds give different searches.

run_solver blocks until the solver is done. A session instead runs the solver in a process of its
own that you can pause, resume, extend and inspect while it runs, and that outlives the script or
command that started it (start it from a command run under setsid, or from this file's CLI, which
detaches it for you). A session's clock stops while it is paused, so a solver paced against its
budget sees only the time it actually ran.

  from runner import start_solver, attach
  s = start_solver("solver_c", target, seconds=1200, seed=0, run_for=120, dir="c0")
  s.wait()                       # until it pauses (after 120 s of running) or finishes
  print(s.status())              # state, elapsed, budget, best gap/bp/seq, improvements so far
  s.resume(run_for=300)          # 300 s more, then pause again; run_for=None runs to the end
  s.extend(600)                  # raise its total budget by 600 s
  s.stop(); r = s.result()       # same dict as run_solver returns
  attach("c0")                   # the same session again, from any later script or command

  python /path/to/runner.py start solver_c target.txt 1200 --seed 0 --run-for 120 --dir c0
  python /path/to/runner.py status c0     (also: wait, resume [SECONDS], pause, extend SECONDS,
                                                stop, list)
"""
import importlib.util
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
# Nothing here is limited by folds: a solver stops when its time runs out, full stop. But several
# solvers do arithmetic on run.fold_budget() and raise TypeError on None, so the run handle reports
# a nominal figure, deliberately far more than any of them uses, purely so their pacing arithmetic
# works. The judge itself is given no fold limit, so this number can never end a run.
NOMINAL_FOLDS_PER_SECOND = 2000
GRACE = 2.0   # seconds past `seconds` before the alarm cuts a solver off


def solvers():
    return sorted(p.stem for p in HERE.glob("solver_*.py"))


def describe():
    """What is known about each solver, from descriptions.json next to this file (name -> text),
    one block per solver. Solvers with no entry are listed without one."""
    try:
        notes = json.loads((HERE / "descriptions.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        notes = {}
    return "\n".join(f"{n}: {notes.get(n, '(no description)')}" for n in solvers())


class _Run:
    """The run handle passed to a solver: progress reporting, pacing counters and the best so far."""

    def __init__(self, oracle, deadline, cores=8, nominal_folds=10 ** 9):
        self._o, self._deadline, self._cores = oracle, deadline, cores
        self._nominal = nominal_folds

    # pacing, by time or by work done
    def elapsed(self):
        return self._o.time_used()

    def remaining(self):
        return max(0.0, self._deadline - time.monotonic())

    def folds_used(self):
        return self._o.folds

    def fold_budget(self):
        """The caller's fold budget if one was set, else a nominal figure so that solvers which
        pace by folds have a number to work with. See the note at the top of the module."""
        return self._nominal

    def folds_remaining(self):
        return max(0, self._nominal - self._o.folds)

    def cpu_used(self):
        return self._o.cpu_used()

    def resources(self):
        # Same keys as core.oracle.Run.resources, which is what these programs read: they size
        # their worker pools from n_cores, and fall back to 1 if it is missing.
        return dict(cores=list(range(self._cores)), n_cores=self._cores,
                    fold_workers=self._cores, gpu=None, memory_gb=16)

    def phase(self, name):
        return self._o.phase(name)

    def log(self, message):
        return self._o.log(message)

    @property
    def best(self):
        return self._o.best


class _TimeUp(Exception):
    pass


def _load(name):
    path = HERE / (name if name.endswith(".py") else name + ".py")
    if not path.exists():
        raise FileNotFoundError(f"no solver {name!r}; available: {solvers()}")
    spec = importlib.util.spec_from_file_location("_solver_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "design"):
        raise NameError(f"{name} defines no design(target, model, run, rng)")
    return mod


def _nominal(seconds, fold_budget):
    return fold_budget if fold_budget is not None else max(100000, int(seconds * NOMINAL_FOLDS_PER_SECOND))


def _improvements(oracle, start=0):
    return [dict(t_s=i["t_s"], folds=i["folds"], phase=i["phase"], gap=i["gap"], bp=i["bp"],
                 solved=i["solved"], seq=i.get("seq"))
            for i in list(oracle.trace.improvements)[start:]]


def _result(name, seed, oracle, seconds, fold_budget, err):
    b = oracle.best
    tr = oracle.summary()
    # the search's own record, not just its final answer: every time it improved, which phase
    # it was in, and anything it chose to log. Intermediate sequences are included so a
    # trajectory can be picked up and continued rather than restarted.
    phases = {k: dict(seconds=round(v.seconds, 1), folds=v.folds, calls=v.calls,
                      improvements=v.improvements) for k, v in tr.phases.items()}
    return dict(name=name, seed=seed, seconds=round(seconds, 1),
                folds=oracle.folds, fold_budget=fold_budget, error=err,
                seq=getattr(b, "seq", None), structure=getattr(b, "structure", None),
                solved=bool(getattr(b, "solved", False)),
                gap=getattr(b, "gap", None), bp=getattr(b, "bp_distance", None),
                improvements=_improvements(oracle), phases=phases, notes=list(tr.notes),
                rejected=tr.rejected, inverse_calls=tr.inverse_calls)


def _rules(rules, target):
    """The design rules for a run: None picks up this session's puzzle.json when the puzzle has
    rules and `target` is its target; False turns rules off; a Validity or its dict (as
    Validity.to_dict makes it) is used as given. Returns a Validity or None."""
    from core.validity import PUZZLE_FILE, Validity
    if rules is False:
        return None
    if rules is None:
        if not PUZZLE_FILE.exists():
            return None
        rules = Validity.load()
        if rules.target != target:
            return None
    elif isinstance(rules, dict):
        rules = Validity.from_dict(rules)
    if rules.target != target:
        raise ValueError("rules are for a different target than the one being solved")
    return rules if rules.constrained else None


def run_solver(name, target, seconds=120, seed=0, fold_budget=None, quiet=True, cores=None,
               rules=None, start=None):
    """Run a solver and return its best design plus its trajectory.

    Design rules: when the puzzle has them (G-C cap, G-U / A-U minimums, locked positions) they
    apply to the run automatically. Locked positions are set to their required bases in every
    sequence the solver tries, so what it folds and returns honours them; every pair a rule is
    short by adds 1.0 kcal/mol to the gap and 1 to the base-pair distance it sees, and a design
    that folds right but breaks a rule is not `solved`. Solvers are not written for these rules, so
    they may handle them poorly. `rules=False` turns them off; `rules=` a core.validity.Validity
    (or its dict) uses those instead. `start=` is a sequence the run begins from: it is folded
    before the solver starts, so it counts as a design found, and the solver can read it as
    model.start (the solvers here do not).

    `seconds` is the only limit unless you set `fold_budget`, in which case the solver also stops
    after that many judge folds. There is no fold limit by default. `seconds` is the solver's
    whole budget, and each solver is expected to pace itself against it: a longer run is not just
    more of the same, since the later phases of a schedule start at a fraction of the budget.
    `cores` is how many worker processes the solver's folding may use; the default is every core
    this session has.
    """
    cores = cores or len(os.sched_getaffinity(0))
    from core.oracle import BudgetExhausted, Model, Oracle
    t0 = time.monotonic()
    oracle = Oracle(target, budget=seconds, fold_budget=fold_budget, workers=cores,
                    rules=_rules(rules, target), start=start)
    err = None
    try:
        mod = _load(name)
        # The judge only notices the clock when it is asked to fold, so a solver doing heavy work
        # of its own between folds can run far past `seconds`. This alarm is what actually enforces
        # the limit; GRACE gives the solver a moment to return its best before it is cut off.
        def _alarm(_sig, _frm):
            raise _TimeUp(f"{name} passed its {seconds:g} s limit")
        old_handler = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds + GRACE)
        run = _Run(oracle, t0 + seconds, cores=cores, nominal_folds=_nominal(seconds, fold_budget))
        try:
            if oracle.start:
                oracle.evaluate(oracle.start)
            mod.design(target, Model(oracle), run, random.Random(seed))
        except (BudgetExhausted, _TimeUp):
            pass
        except Exception as e:                      # a solver crashing should not lose its best
            import traceback
            err = f"{type(e).__name__}: {e}"
            if not quiet:
                traceback.print_exc(file=sys.stderr)
        return _result(name, seed, oracle, time.monotonic() - t0, fold_budget, err)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except (NameError, ValueError):
            pass
        oracle.close()


# ---- sessions: a solver in a process of its own, which can be paused, resumed and extended ----
#
# A session is a directory. The controller (start_solver / attach / the CLI) writes the spec and
# ctl.json there; the session process writes status.json, progress.jsonl (each improvement as it
# happens), result.json when it ends, and its log. Pausing stops the session's whole process group
# (its fold workers too). The session runs on a virtual clock - real time minus time spent paused -
# installed as time.monotonic/time.time/time.perf_counter before the judge or the solver is
# imported, so a paused solver's schedule, the judge's budget and the run handle all agree on how
# long it has actually run.

POLL = 0.2              # seconds between the session process's looks at its controls
# every session started from this home directory, wherever its own directory is; it is how a new
# session knows how many cores the ones already running are using
REGISTRY = Path(os.environ.get("HOME", ".")) / ".solver_sessions"
STOP_WAIT = 10.0        # seconds a stopped solver gets to return before its best is written anyway


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class Session:
    """A handle on a solver session directory. See the module docstring."""

    def __init__(self, dir):
        self.dir = Path(dir)
        if not (self.dir / "spec.json").exists():
            raise FileNotFoundError(f"{dir} is not a solver session")

    def __repr__(self):
        st = self.status()
        return f"Session({str(self.dir)!r}, {st.get('state')}, {st.get('elapsed')}/{st.get('budget')} s)"

    def _ctl(self, **change):
        # seq numbers each instruction; the session echoes the seq it has acted on in its status,
        # which is how wait() tells a fresh "paused" from one written before the latest resume
        ctl = _read_json(self.dir / "ctl.json", {})
        ctl.update(change, seq=int(ctl.get("seq", 0)) + 1)
        _write_json(self.dir / "ctl.json", ctl)
        return ctl["seq"]

    def _signal(self, sig):
        pid = _read_json(self.dir / "status.json", {}).get("pid")
        if pid:
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass

    def status(self):
        """state (starting, running, paused, finished), elapsed and budget in session seconds, the
        best so far (gap, bp, solved, seq), the number of improvements, the current phase."""
        st = _read_json(self.dir / "status.json", {"state": "starting"})
        if st.get("state") in ("running", "paused") and st.get("pid"):
            try:
                os.kill(st["pid"], 0)
            except ProcessLookupError:
                st["state"] = "finished" if (self.dir / "result.json").exists() else "died"
        return st

    def progress(self, start=0):
        """Improvements so far, in order (each as in run_solver's `improvements`)."""
        try:
            lines = (self.dir / "progress.jsonl").read_text().splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(x) for x in lines[start:] if x.strip()]

    def wait(self, timeout=None):
        """Block until the session is paused or finished (or `timeout` real seconds pass).
        Returns status()."""
        end = None if timeout is None else time.time() + timeout
        seq = int((_read_json(self.dir / "ctl.json", {}) or {}).get("seq", 0))
        while True:
            st = self.status()
            if st.get("state") in ("finished", "died"):
                return st
            if st.get("state") == "paused" and int(st.get("ctl_seq", -1)) >= seq:
                return st
            if end is not None and time.time() >= end:
                return st
            time.sleep(POLL)

    def resume(self, run_for=None):
        """Run on: for `run_for` more seconds and then pause, or (None) until the budget is used."""
        st = self.status()
        until = None if run_for is None else float(st.get("elapsed") or 0) + float(run_for)
        self._ctl(until=until)
        self._signal(signal.SIGCONT)
        return self

    def pause(self):
        """Pause as soon as possible (within about POLL seconds). Returns status() once paused."""
        self._ctl(until=0.0)
        return self.wait(timeout=30)

    def extend(self, seconds):
        """Raise the total budget by `seconds`. Solvers that read their remaining time as they go
        use it; ones that planned a schedule from the budget they started with keep that plan."""
        ctl = _read_json(self.dir / "ctl.json", {})
        budget = float(ctl.get("budget") or _read_json(self.dir / "spec.json")["seconds"]) + float(seconds)
        self._ctl(budget=budget)
        return budget

    def stop(self):
        """End the session now; its best so far becomes the result. Returns result()."""
        self._ctl(stop=True)
        self._signal(signal.SIGCONT)
        end = time.time() + STOP_WAIT + 10
        while self.status().get("state") not in ("finished", "died") and time.time() < end:
            time.sleep(POLL)
        if self.status().get("state") not in ("finished", "died"):
            self._signal(signal.SIGKILL)
        return self.result()

    def result(self):
        """The run_solver-style result once the session has finished, else None."""
        return _read_json(self.dir / "result.json")


def cores_in_use():
    """Cores claimed by sessions that are running now (paused and finished ones claim none)."""
    return sum(int(st.get("cores") or 0) for st in sessions().values() if st.get("state") == "running")


def start_solver(name, target, seconds, seed=0, cores=None, fold_budget=None, run_for=None, dir=None,
                 rules=None, start=None):
    """Start `name` on `target` in a session of its own and return a Session at once.

    `seconds` is the solver's total budget (what it plans against); `run_for`, if given, pauses it
    after that many seconds of running. `cores` defaults to the cores this session has that no
    running session has claimed (at least 1); pass it to choose. Sessions share the machine's
    cores, so claims above the total slow every session down. `dir` is where the session lives
    (default sessions/<name>_<seed>_<n>); attach(dir) gets it back later. `rules` and `start` are
    as for run_solver."""
    if not (HERE / (name if name.endswith(".py") else name + ".py")).exists():
        raise FileNotFoundError(f"no solver {name!r}; available: {solvers()}")
    if dir is None:
        k = 0
        while Path(f"sessions/{name}_{seed}_{k}").exists():
            k += 1
        dir = f"sessions/{name}_{seed}_{k}"
    d = Path(dir)
    if (d / "spec.json").exists():
        raise FileExistsError(f"{dir} already holds a session; attach({str(dir)!r}) to use it")
    d.mkdir(parents=True, exist_ok=True)
    cores = cores or max(1, len(os.sched_getaffinity(0)) - cores_in_use())
    r = _rules(rules, target)
    _write_json(d / "spec.json", dict(name=name, target=target, seconds=seconds, seed=seed,
                                      cores=cores, fold_budget=fold_budget,
                                      rules=r.to_dict() if r else None, start=start))
    _write_json(d / "ctl.json", dict(until=run_for, budget=seconds, stop=False, seq=0))
    with open(d / "log.txt", "a") as log:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_serve", str(d.resolve())],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    with open(REGISTRY, "a") as f:
        f.write(str(d.resolve()) + "\n")
    s = Session(d)
    t = time.time()
    while s.status().get("state") == "starting" and time.time() - t < 30:
        time.sleep(0.05)
    return s


def attach(dir):
    """The Session living in `dir`."""
    return Session(dir)


def sessions():
    """Every session started in this home directory, with its status."""
    try:
        dirs = list(dict.fromkeys(REGISTRY.read_text().split()))
    except FileNotFoundError:
        return {}
    return {d: Session(d).status() for d in dirs if Path(d, "spec.json").exists()}


def _serve(dir):
    """The session process: run the solver on a virtual clock, obeying ctl.json."""
    d = Path(dir)
    spec = _read_json(d / "spec.json")
    real_mono, real_time, real_perf = time.monotonic, time.time, time.perf_counter
    # paused: real seconds spent paused so far. frozen: while pausing, the virtual monotonic time
    # the clock is held at - from the decision to pause until the watcher has seen the resume, so
    # neither a solver still running for the moment SIGSTOP takes to land nor one already resumed
    # before the watcher has caught up ever sees the pause as elapsed time.
    paused, frozen = [0.0], [None]
    vmono = lambda: frozen[0] if frozen[0] is not None else real_mono() - paused[0]
    time.monotonic = vmono
    time.time = lambda: real_time() - (real_mono() - vmono())
    time.perf_counter = lambda: real_perf() - (real_mono() - vmono())
    from core.oracle import BudgetExhausted, Model, Oracle

    name, target, seconds, seed = spec["name"], spec["target"], spec["seconds"], spec["seed"]
    cores, fold_budget = spec["cores"], spec.get("fold_budget")
    t0 = time.monotonic()
    oracle = Oracle(target, budget=seconds, fold_budget=fold_budget, workers=cores,
                    rules=_rules(spec.get("rules") or False, target), start=spec.get("start"))
    run = _Run(oracle, t0 + seconds, cores=cores, nominal_folds=_nominal(seconds, fold_budget))
    state = dict(budget=float(seconds), stopping=False, done=False, written=0)
    lock = threading.Lock()

    def status(st, ctl=None):
        ctl = ctl if ctl is not None else (_read_json(d / "ctl.json", {}) or {})
        b = oracle.best
        _write_json(d / "status.json", dict(
            state=st, pid=os.getpid(), name=name, seed=seed, cores=cores,
            elapsed=round(time.monotonic() - t0, 1), budget=state["budget"],
            until=ctl.get("until"), ctl_seq=int(ctl.get("seq", 0)), folds=oracle.folds,
            phase=getattr(oracle, "_phase", None), improvements=state["written"],
            solved=bool(getattr(b, "solved", False)), gap=getattr(b, "gap", None),
            bp=getattr(b, "bp_distance", None), seq=getattr(b, "seq", None)))

    def flush():
        new = _improvements(oracle, state["written"])
        if new:
            with open(d / "progress.jsonl", "a") as f:
                f.write("".join(json.dumps(x) + "\n" for x in new))
            state["written"] += len(new)

    def finish(err):
        with lock:
            if state["done"]:
                return
            state["done"] = True
            flush()
            _write_json(d / "result.json", _result(name, seed, oracle, time.monotonic() - t0, fold_budget, err))
            status("finished")

    def _interrupt(_sig, _frm):
        raise _TimeUp("session stopped")
    signal.signal(signal.SIGUSR1, _interrupt)

    def watch():
        while not state["done"]:
            ctl = _read_json(d / "ctl.json", {}) or {}
            if ctl.get("budget") and float(ctl["budget"]) != state["budget"]:
                state["budget"] = float(ctl["budget"])
                oracle.budget = state["budget"]
                run._deadline = t0 + state["budget"]
            flush()
            elapsed = time.monotonic() - t0
            if (ctl.get("stop") or elapsed > state["budget"] + GRACE) and not state["stopping"]:
                state["stopping"] = True
                signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1)
                stopped_at = real_mono()
            if state["stopping"]:
                if real_mono() - stopped_at > STOP_WAIT:    # the solver is not returning: write anyway
                    finish("stopped while busy; its best so far is the result")
                    os.killpg(os.getpgrp(), signal.SIGKILL)
            elif ctl.get("until") is not None and elapsed >= float(ctl["until"]):
                t = real_mono()
                frozen[0] = t - paused[0]
                status("paused", ctl)
                os.killpg(os.getpgrp(), signal.SIGSTOP)     # lands asynchronously; the clock is frozen
                while True:                                 # until a resume or stop is written
                    c = _read_json(d / "ctl.json", {}) or {}
                    if c.get("stop") or c.get("until") is None or frozen[0] - t0 < float(c["until"]):
                        break
                    time.sleep(POLL)
                paused[0] += real_mono() - t
                frozen[0] = None
                continue
            status("running", ctl)
            time.sleep(POLL)

    status("running")
    threading.Thread(target=watch, daemon=True).start()
    err = None
    try:
        if oracle.start:
            oracle.evaluate(oracle.start)
        _load(name).design(target, Model(oracle), run, random.Random(seed))
    except (BudgetExhausted, _TimeUp):
        pass
    except Exception as e:
        import traceback
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finish(err)
    oracle.close()


def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="runner.py", description="solver sessions; see the module docstring")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("name"); p.add_argument("target_file"); p.add_argument("seconds", type=float)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--cores", type=int)
    p.add_argument("--run-for", type=float); p.add_argument("--fold-budget", type=int)
    p.add_argument("--dir")
    for c in ("status", "wait", "pause", "stop"):
        sub.add_parser(c).add_argument("dir")
    p = sub.add_parser("resume"); p.add_argument("dir"); p.add_argument("seconds", type=float, nargs="?")
    p = sub.add_parser("extend"); p.add_argument("dir"); p.add_argument("seconds", type=float)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    brief = lambda st: {k: v for k, v in st.items() if k != "seq"} | ({"seq": st["seq"]} if st.get("seq") else {})
    if a.cmd == "start":
        target = Path(a.target_file).read_text().strip() if Path(a.target_file).exists() else a.target_file
        s = start_solver(a.name, target, a.seconds, seed=a.seed, cores=a.cores, fold_budget=a.fold_budget,
                         run_for=a.run_for, dir=a.dir)
        print(s.dir); print(json.dumps(brief(s.status())))
        print(f"cores claimed by running sessions: {cores_in_use()} of {len(os.sched_getaffinity(0))}")
    elif a.cmd == "list":
        total = len(os.sched_getaffinity(0))
        for k, st in sessions().items():
            print(k, st.get("state"), st.get("elapsed"), "/", st.get("budget"), "s, cores", st.get("cores"),
                  "gap", st.get("gap"), "bp", st.get("bp"))
        print(f"cores claimed by running sessions: {cores_in_use()} of {total}")
    else:
        s = attach(a.dir)
        out = dict(status=s.status, wait=s.wait, pause=s.pause, stop=s.stop,
                   resume=lambda: (s.resume(a.seconds), s.status())[1],
                   extend=lambda: dict(budget=s.extend(a.seconds)))[a.cmd]()
        if a.cmd == "stop":
            out = {k: v for k, v in (out or {}).items() if k not in ("improvements",)}
        print(json.dumps(out if a.cmd in ("stop", "extend") else brief(out)))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "_serve":
        _serve(sys.argv[2])
    else:
        _cli(sys.argv[1:])
