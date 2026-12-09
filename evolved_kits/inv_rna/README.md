# RNA inverse folding kit

Give it a secondary structure; it returns an RNA sequence that folds into it. Five evolved
solvers, each a different search strategy, judged by ViennaRNA 1.8.5.

    kit/      the solvers and the folding interface. The only thing an agent is ever shown
    setup/    an environment, the 1.8.5 judge, and a workspace. Nothing else

An agent being handed this kit sees `kit/` and nothing above it, so this file is for
people: it is the one place that explains what the kit is rather than leaving you to read
it. Nothing here is visible from inside a run.

## Run it directly

    cd setup && ./setup.sh     # venv, builds ViennaRNA 1.8.5, lays out a workspace

`setup.sh` leaves a ready workspace at `external/work` -- a copy of `kit/` with the built
1.8.5 library beside it, which is what the harness makes per run. Work there, not in `kit/`:

    cd ../external/work && ../venv/bin/python -c "
    import sys; sys.path.insert(0, '.')
    from evolve_solvers.runner import run_solver

    target = '((((((....))))))((((....))))'
    r = run_solver('solver_a', target, seconds=30, seed=0)
    print(r['solved'], r['seq'], r['folds'])"

That returns `True CCGGCGGCAACGCCGGCGCCGAAAGGCG 1` -- solved on the first fold.

`run_solver(name, target, seconds=120, seed=0, fold_budget=None, cores=None, rules=None,
start=None)` returns a dict with `solved`, `seq`, `structure`, `folds` and the trajectory.
Two arguments are worth knowing:

- **`fold_budget` instead of `seconds`** makes a run reproducible. Wall-clock branching was
  what made earlier runs irreproducible; counting folds gives bit-identical replays. The
  counter is `counter/libribocount.so`, shipped compiled.
- **`rules`** carries the benchmark's own design constraints (G-C cap, G-U / A-U minimums,
  locked positions) when a puzzle has them. The solvers were not written for them and may
  handle them poorly. `rules=False` turns them off.

The five solvers are `solver_a` through `solver_e`; `evolve_solvers/descriptions.json` has
each one's own description of what it does, in its own words.

## The judge is ViennaRNA 1.8.5, not 2.x

Eterna100 V1 is defined against the 1.8.5 energy model. `pip install ViennaRNA` gives 2.x,
which folds everything and will report solves the benchmark does not accept. 1.8.5 is not
on PyPI, so `setup/setup.sh` builds it from the pinned upstream tarball and checks the
sha256. The kit loads it by a path relative to `core/`, which is why the workspace exists.

`setup.sh` asserts the built judge folds `GGGGAAAACCCC` to `('((((....))))', -5.4)` before
it finishes. The toml also pins ViennaRNA 2.7.2, which is a *reference* engine the kit can
compare against -- both are needed, and they are not interchangeable.

## What is in `kit/`

What was there when the reported runs were made.

| | |
|---|---|
| `evolve_solvers/` | the five evolved solvers, `runner.py`, `descriptions.json` |
| `core/` | the folding interface and the 1.8.5 bindings, 85 callables in `core.api` |
| `counter/` | the fold counter that makes budgets, and so replays, exact |

`core.load_eterna100_v1()` exists but raises `FileNotFoundError`: the puzzle list is not
shipped. The kit holds no target -- which puzzle is being solved is the harness's business.

Two optional engines are reached through `$RIBOVOLVE_INFRARED_PY` and
`$RIBOVOLVE_RNABLUEPRINT_PY`, separate interpreters that `setup.sh` does not install.
Everything above works without them; the `core.api` functions that use them will not.

`counter/libribocount.so` ships as a 17 KB x86-64 ELF. On another architecture it will not
load, and `setup.sh` rebuilds it in the workspace copy with one `gcc` line -- that branch is
written but untested, since the shipped object loads here.

## What is deliberately absent

**No puzzles and no solutions.** Eterna100 is a test set.

**No experiment apparatus.** The harness and its prompts live in `../experiments/inv_rna/`,
which calls this kit rather than the other way round.
