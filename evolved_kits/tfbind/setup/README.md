# Setting up the TF Bind kit

    ./setup.sh

A few seconds, no network, no dataset. It builds a Python environment and verifies the
fitted state. That is all it does, and all it is for.

## What is here

| | |
|---|---|
| `pyproject.toml` | the interpreter version and the two pins, `numpy` and `scipy` |
| `kit_state.json` | the sha256 and metadata of the fitted state the kit ships, for the check below |
| `setup.sh` | the environment, plus the three checks below |
| `../external/` | where the venv lands. Gitignored |

Nothing else belongs here. Fetching the landscape, scoring proposals against true labels,
reproducing a search -- that is experimental apparatus, and it lives in
`../../../experiments/tfbind/`, which calls this kit rather than the other way round.

## The kit carries a model, not a training set

`../kit/solver.py` has two entry points: `fit(seqs, values, rng)` returns a state, and
`score(x, state, rng)` turns that state into one number per sequence. The fitted state
ships inside the kit, as `kit/fitted_state_seed0.pkl`, so `score` works immediately with
no data anywhere:

    cd ../kit && ../external/venv/bin/python -c "
    import sys, pickle, numpy as np; sys.path.insert(0, '.')
    import solver, render
    state = pickle.load(open('fitted_state_seed0.pkl', 'rb'))
    x = np.random.default_rng(0).integers(0, 4, size=(8, 8)).astype('uint8')
    print(solver.score(x, state, np.random.default_rng(0)))
    print(render.render(state).splitlines()[0])"

The pickle holds only builtin containers and numpy arrays, so it unpickles without
importing the kit -- though scoring with it of course needs `solver.py`. Protocol 5.

Two things to know:

- **`fit()` and `score()` take integer-encoded sequences**, an `(n, 8)` array over `0..3`,
  not `"ACGT"` strings. Strings raise `ValueError`.
- **`render.py` needs a real fitted state.** On a state fit to synthetic noise the geometry
  component comes back unfitted and `render()` raises `TypeError`. The shipped state
  renders cleanly -- `setup.sh` checks exactly that.

## What `setup.sh` checks

1. The pickle's sha256 matches the one recorded beside it.
2. The kit's own `render.py`, run on that state, produces text identical to the
   `FITTED_STATE.md` the kit ships -- 38 lines, every coefficient group, to four decimals.
3. `score()` returns 256 finite numbers for 256 arbitrary sequences.

Check 2 is the one that matters. It is not a summary statistic; it is the kit asserting
that the state it has been handed is the state it was built around.

## The fit seed is part of the artifact

`solver.fit` is stochastic above 2,000 labels -- it draws two independent column-permuted
control sets. So `seed0` in the filename is identity, not decoration. Scoring is
deterministic given a state.

## What `../kit/` is

What was in the kit folder when the reported runs were made, plus the fitted state. Which
candidate it is, what it scored, and what every file in it does: `../README.md`.

## One environment variable to withhold

`ASSAY_VISIBLE` points at visible labels. The kit's `score()` can `np.load` it and read
exact labels, so it must not be present in the environment of any process running the kit
against a held-out split. Set it only in an experiment harness, never inherited.
