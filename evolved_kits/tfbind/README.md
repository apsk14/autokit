# TF Bind kit

A transcription-factor binding predictor, evolved rather than written. Give it DNA
sequences, get one number per sequence: higher means more bound. It was evolved on and is
reported for TFBind8 (8-mers, SIX6_REF_R1).

    kit/      the predictor. The only thing an agent is ever shown
    setup/    an environment and a check that the kit works. Nothing else


## Run it directly

    cd setup && ./setup.sh          # a Python env, then three checks. No network, no data

    cd ../kit && ../external/venv/bin/python -c "
    import sys, pickle, numpy as np; sys.path.insert(0, '.')
    import solver, render
    state = pickle.load(open('fitted_state_seed0.pkl', 'rb'))

    seqs = np.array([[0,1,2,3,0,1,2,3],         # ACGTACGT  -- nothing in particular
                     [3,3,2,0,3,0,1,0],         # TTGATACA  -- carries the SIX6 motif
                     [3,0,3,0,3,0,3,0]],        # TATATATA
                    dtype=np.uint8)
    print(solver.score(seqs, state, np.random.default_rng(0)))
    print(render.render(state).splitlines()[0])"

Those come back `+0.178`, `+2.724`, `+5.909`: the 39th, 97th and 100th percentile of all
65,536 8-mers. The motif-bearing sequence ranking high is the sanity check. `TATATATA`
being the single top-scoring 8-mer is a real property of this fit, not a bug -- `TA` and
`AT` are its two largest dinucleotide coefficients, +0.72 and +0.60.

Three things to know:

- **Sequences are integer-encoded**, an `(n, 8)` array over `0..3` for `A, C, G, T` --
  not `"ACGT"` strings, which raise `ValueError`.
- **`score()` needs a state.** `fitted_state_seed0.pkl` is the kit already fit, so you do
  not need any data. To fit your own, `solver.fit(seqs, values, rng)` takes the same
  encoding plus one label per sequence and returns a new state.
- **Scores are not calibrated.** They rank sequences; the units mean nothing on their own.

`render.render(state)` prints what the model has learned in words -- the strongest
positional contacts and sequence motifs, with signs. `kit/FITTED_STATE.md` is that output
for the shipped state, and `setup.sh` checks the two still agree.

## What is in `kit/`

Exactly what was there when the reported runs were made, plus the fitted state. The kit was
assembled by the harness's own rules: everything from the evolved candidate except its
evolution scaffolding (`CONTRACT.md`, `TOOLKIT.md`, `helix.toml`). The `*_experiment.py`
and `validate_*.py` scripts are deliberately kept -- the harness's comment is explicit that
they "are part of how it was built and the agent is allowed to read them."

| | |
|---|---|
| `solver.py` | the evolved predictor: `fit` and `score` |
| `fitted_state_seed0.pkl` | the kit fit at seed 0, 553 KB |
| `render.py`, `FITTED_STATE.md` | the kit describing its own fitted state |
| `core/`, `priors/` | DNA-shape and nearest-neighbour thermodynamic tables |
| `*_experiment.py`, `validate_*.py` | the program's own development scripts |
| `.agent_change_summary.md` | what the last accepted mutation changed, in its own words |

Two of those scripts cannot run from this folder alone, by design. `experiment.py` and
`inspect_assay.py` read `$ASSAY_TRAIN`, an evolution-time train/val split that is not
shipped, and `experiment.py` also wants `.dev_packages/` from its own `setup_dev.py`. They
are kept because they are part of how the program was built, not part of using it.

## Where it came from

Candidate `g13-s16`, evolved with HELIX from a blank seed on rung-50 data alone -- the
bottom 50% of the landscape by measured value, 32,898 rows, 16,449 reverse-complement
classes. Proposer `gpt-6.1-sol` at high effort, 60 turns, instance-level frontier, 15
visible instances with a minibatch of 6 gating admission and 30 held out. The run reached
generation 15: 22 candidates, 678 instance-evaluations, 4 h 09 m on 4 workers, $25.49.
`g13-s16` was selected for the highest median Spearman across the 30 held-out instances
(0.4682; next best 0.4677).

`solver.py` is byte-identical to the canonical candidate; `render.py` and `FITTED_STATE.md`
are the two files the harness installs into a kit folder.

What it scores, at fit seed 0 on rung 50:

| | |
|---|---|
| Spearman vs true, held-out half (32,768 sequences) | 0.7508 |
| Spearman vs true, all 65,536 | 0.8358 |
| Score everything, take the top 128, reveal: median true | 0.9233 (max 0.9998) |
| Kitted agent, 200 considerations, 8 seeds | 0.9115 +/- 0.0070 |
| GP-EI / Thompson, same budget | 0.9089 / 0.9006 |

`solver.fit` is stochastic above 2,000 labels -- it draws two independent column-permuted
control sets -- so `seed0` in the filename is identity, not decoration. Scoring is
deterministic given a state.

## What is deliberately absent

**No training data.** The kit carries the fitted model instead. The landscape table that
those numbers are measured against holds true labels for the whole space, hidden half
included, so it must never sit anywhere an agent can browse.

**No experiment apparatus.** Fetching the landscape, scoring proposals against true
labels, reproducing a search: that lives in `../experiments/tfbind/`, which calls this kit
rather than the other way round. Running it refits from the data and reproduces the four
numbers above, and confirms the refit is bitwise identical to the shipped pickle.
