#!/usr/bin/env python3
"""The kit's single entry point.  python run.py <command> [args...]

  selftest            prove the folder scores correctly, offline, in ~30 s
  score               score designs given on stdin, one per line, as TSV
  prompt [--whitebox] print the agent-facing prompt this kit would send
  fitted-state        render both predictors' fitted state as text
  design [args...]    run the LLM design loop (costs money; needs an OpenRouter key)
  paths               print every resolved path, so you can see what it reads

Commands are dispatched before any scorer import, because kitenv must set the environment
first -- objective and score_sd read their paths at module import time.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kitenv                                           # noqa: E402

KIT = kitenv.activate()
import target as _T                                      # noqa: E402


def _scorer(whitebox=False):
    from core import api as A
    import score_sd as SS
    seq = _T.sequence()
    assert seq, f"no transcript in the pack at {_T.path()}"
    return SS.SDScorer(seq, whitebox=whitebox), seq


def _digests(sc, seq, whitebox=False):
    """The two fitted-state renders, built exactly as run_sdgap.py builds them.

    Not re-derived here: run_sdgap's own sampler is imported, because a prompt preview that
    drifts from the prompt the run sends is worse than no preview. The sample is 200 designs
    drawn under this run's grammar -- the digests describe the models' behaviour over the
    space being searched, not over any training data.

    tox is ALWAYS rendered. potency is rendered only under whitebox, and when it is, it is
    solver_direct's own TreeSHAP importance summary -- the object that actually scores
    potency -- never the kit program's digest, which would describe a model that grades
    nothing here.
    """
    import random
    import run_sdgap as R
    import task_gaplock as TT
    import digest as TD
    sample, rng = [], random.Random(0)
    while len(sample) < 200:
        c, _ = TT.parse(R.stub_reply(seq, rng, 1).splitlines()[0])
        if c:
            sample.append(c)
    sc.A.load(sc._res, ctxs=[{"aso": c.aso(seq), "sugars": c.sugars, "backbone": list(c.bb),
                              "target": {"gene": _T.label(), "frame": _T.frame()},
                              "conditions": {}} for c in sample])
    return (sc.rules if whitebox else ""), TD.tox_block(sc, sample, top=20)


def cmd_selftest(argv):
    runpy.run_path(os.path.join(KIT, "selftest.py"), run_name="__main__")


def cmd_paths(argv):
    import json
    print(f"kit root: {KIT}\n")
    for k in sorted(k for k in os.environ if k.startswith(("ASO_", "LASO_"))):
        v = os.environ[k]
        mark = ""
        if v and ("/" in v) and not v.endswith(("/runs", "/cache")):
            mark = "   " + ("OK" if os.path.exists(v) else "MISSING")
        print(f"  {k:28s} {v or '(empty)'}{mark}")
    p = os.path.join(KIT, "PROVENANCE.json")
    if os.path.exists(p):
        d = json.load(open(p))
        print(f"\nbuilt {d['built_utc']} from {d['source_repo_head'][:12]}"
              f"{' (dirty)' if d['source_repo_dirty'] else ''}; "
              f"{d['n_files']} files, {d['total_bytes']/1e6:.1f} MB")


def cmd_score(argv):
    import task_gaplock as G
    sc, seq = _scorer()
    lines = [x.strip() for x in sys.stdin if x.strip() and not x.startswith("#")]
    cands, bad = [], []
    for ln in lines:
        c, err = G.parse(ln)
        (cands.append(c) if c else bad.append((ln, err)))
    for ln, err in bad:
        print(f"# REJECTED {err}\t{ln}", file=sys.stderr)
    if not cands:
        sys.exit("no legal designs on stdin")
    rows = sc.score(cands)
    cols = ("potency", "tox", "margin", "ps", "margin_premrna", "ot_worst_dg")
    print("\t".join(("design",) + cols))
    for c, r in zip(cands, rows):
        print("\t".join([c.line()] + [str(r.get(k)) for k in cols]))


def cmd_prompt(argv):
    import prompt_sdgap as TP
    import task_gaplock as TT
    wb = "--whitebox" in argv
    sc, seq = _scorer(whitebox=wb)
    pot, tox = _digests(sc, seq, whitebox=wb)
    sys.stdout.write(TP.static_block(seq, TT.EXONS, pot, tox))


def _kit_render(prog, state_file):
    """A program's own render of its fitted state. Same contract for every program.

    Modelled on tfbind/search/kit.py: a program knows its own layout, so the file that
    labels the fit ships beside the program and is rewritten with it. An older kit without
    render.py still builds -- it just gets a note instead.

    The program's directory goes on sys.path first, because a state pickle holds references
    to the program's own modules and will not unpickle without them -- which is the reason
    each program renders its OWN state rather than the harness rendering both.
    """
    import pickle
    import runpy
    pdir = os.path.join(KIT, "programs", prog)
    path = os.path.join(pdir, "render.py")
    if not os.path.exists(path):
        return f"(programs/{prog}/render.py absent; no fit-level render)"
    saved = list(sys.path)
    try:
        sys.path.insert(0, pdir)
        mod = runpy.run_path(path)
        with open(os.path.join(KIT, "state", state_file), "rb") as fh:
            return mod["render"](pickle.load(fh))
    except Exception as e:
        return f"(programs/{prog}/render.py failed: {type(e).__name__}: {e})"
    finally:
        sys.path[:] = saved


#: Which tox candidate is installed, for the heading. Read from the program's own provenance
#: when it ships one, so the heading cannot drift from the program after a swap.
_TOXID = ""


def _potency_section(pot):
    """The potency half of the fitted-state render, describing the program that GRADES.

    Two programs can supply this column (see score_sd.KIT_POTENCY): the kit's own evolved
    program, or solver_direct. Whichever is live is the one rendered and the one named. An
    earlier version of this file hard-coded solver_direct and stated that the kit program
    "grades nothing" -- which silently became false the moment the column was switched, and
    told the agent the model scoring it was inert. The text follows the switch now.
    """
    import score_sd as SS
    if getattr(SS, "KIT_POTENCY", False):
        return ("## potency -- programs/potency, state/potency_state.pkl\n\n"
                "This is the program grading the potency column in this run: the kit's own\n"
                "evolved program. It is RANK-trained -- fitted to order molecules within one\n"
                "experiment -- so only the ordering of its scores carries meaning, not their\n"
                "spacing or their absolute size.\n\n"
                "### What fit() learned -- rendered by programs/potency/render.py\n\n```\n"
                + _kit_render("potency", "potency_state.pkl") + "\n```\n\n"
                "## solver_direct -- NOT grading in this run\n\n"
                "state/sd_artifact.pkl is present and loadable, but the potency column does\n"
                "not come from it here, so its digest is omitted.\n")
    return ("## potency -- solver_direct, state/sd_artifact.pkl\n\n"
            "This is the program grading the potency column in this run. It is fitted by\n"
            "direct regression on measured knockdown, so its magnitude is meaningful.\n\n"
            "TreeSHAP mean |effect| per feature, stored inside the artifact at fit time. This\n"
            "render is disclosed to the agent ONLY under `--whitebox`; the default run\n"
            "discloses no potency fitted state at all.\n\n```\n" + (pot or "(empty)")
            + "\n```\n\n"
            "## state/potency_state.pkl -- NOT rendered\n\n"
            "That is the kit potency program's fitted state. It is loaded and the program runs,\n"
            "but the scorer takes the potency column from solver_direct in this run, so the kit\n"
            "program does not grade. Rendering its digest would describe a model that scores\n"
            "nothing here, so it is omitted.\n")


def cmd_fitted_state(argv):
    """Render both predictors' fitted state as text.

    Where this lives, and why it is a command rather than a static file: the design loop
    renders the state INTO the prompt at run start and never persists it, so there is no
    canonical file to read. `build_asokit.py` calls this once and stores the result as
    state/FITTED_STATE.md so the folder carries it, but the command stays the source of
    truth -- re-run it after swapping any state pickle and the render follows.
    """
    sc, seq = _scorer(whitebox=True)
    pot, tox = _digests(sc, seq, whitebox=True)
    w = sys.stdout.write
    w("# Rendered fitted state\n\n"
      "Generated by `python run.py fitted-state`. Both renders are over 200 designs drawn\n"
      "under this run's grammar -- they describe how the models behave across the space\n"
      "being searched, and contain no training data.\n\n"
      "Each program renders its OWN fitted state, through its own `programs/<name>/render.py`.\n"
      "The labelling lives in the kit, not in the harness: the harness cannot name a fitted\n"
      "array without knowing what the program meant by it. `render(state) -> str` is the\n"
      "whole contract, and `state` is exactly what that program's `fit()` returned.\n\n"
      f"## tox -- programs/tox, state/tox_state.pkl{_TOXID}\n\n"
      "### What fit() learned -- rendered by programs/tox/render.py\n\n```\n"
      + _kit_render("tox", "tox_state.pkl") + "\n```\n\n"
      "### How it behaves over the search space\n\n"
      "Exact per-feature contributions from the program's own `explain()`, averaged over 200\n"
      "designs drawn under this run's grammar. This render IS disclosed to the agent on\n"
      "every run.\n\n```\n" + tox + "\n```\n\n"
      + _potency_section(pot))


def cmd_design(argv):
    sys.argv = [os.path.join(KIT, "search", "sdgap", "run_sdgap.py")] + argv
    runpy.run_path(sys.argv[0], run_name="__main__")


CMDS = {"selftest": cmd_selftest, "score": cmd_score, "prompt": cmd_prompt,
        "design": cmd_design, "paths": cmd_paths, "fitted-state": cmd_fitted_state}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        sys.exit(__doc__)
    CMDS[sys.argv[1]](sys.argv[2:])
