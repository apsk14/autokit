# Setting up the inverse-folding kit

    ./setup.sh

One command. It builds the environment, builds the judge, assembles a workspace and verifies
it, and re-running skips whatever is already done. Everything lands in `../external/`
(override with `INV_RNA_EXTERNAL`); nothing is written into `../kit/`.

The Python half is just `pyproject.toml` -- setup.sh installs from it, so if you manage
environments your own way, that file is all you need from this directory:

    uv venv --python 3.14 && uv pip install -r pyproject.toml

Everything else setup.sh does is the part pip cannot: build the 1.8.5 judge, rebuild the
fold counter if needed, lay out a workspace.

Needs `uv`, `gcc`, `make` and `wget`, and about 270 MB. Measured from scratch on Linux
x86-64: the ViennaRNA build is the slow part.

## What `../kit/` is

The workspace the agent was handed: `core/` (the API and the judge's engine),
`evolve_solvers/` (the five evolved solvers and their runner), `counter/` (the fold-budget
counter). It is a preserved artifact and an agent reads it, so nothing here is added to it.

## What setup.sh does, and the one thing worth knowing

1. **Environment** -- `../external/venv`, Python 3.14 with `numpy==2.5.3`,
   `scipy==1.18.1`, `ViennaRNA==2.7.2`, installed with `uv pip install -r pyproject.toml`.
   The pins and the Python version live in that file and nowhere else -- setup.sh reads
   `requires-python` out of it rather than carrying its own copy.

2. **The judge: ViennaRNA 1.8.5**, downloaded from tbi.univie.ac.at against a pinned
   sha256 and built with the same flags as `eterna100-benchmarking/setup_external.sh`
   plus `-fPIC`.

   **This is the step that fails silently if skipped.** Eterna100 V1 is defined against the
   1.8.5 energy model. The `ViennaRNA` package in step 1 is 2.x -- a different model. Install
   only that and the kit will fold everything, produce plausible numbers, and report solves
   the benchmark does not accept. Both are present on purpose: `core.api` exposes
   `vienna185_*` (the judge) alongside `vienna2_*`, `rnastructure_*`, `eternafold_*` and
   `linearfold_*`, whose folds can differ. Only the judge's verdict counts.

3. **A workspace** at `../external/work` -- a copy of the kit with the built lib symlinked to
   `third_party/ViennaRNA-1.8.5/build/lib`, because `core/_vienna.py` loads it by a path
   relative to `core/`'s parent. The published harness makes a fresh copy per run; this makes
   one so there is something to run immediately. The kit itself stays pristine.

   The shipped `counter/libribocount.so` is a 17 KB x86-64 object. If it will not load,
   setup.sh rebuilds it **in the copy** with `counter/build.sh` (one gcc line). It is what
   makes a run's fold budget, and so its replay, deterministic.

4. **Verify** -- asserts the 1.8.5 judge folds `GGGGAAAACCCC` to
   `('((((....))))', -5.4)`, that `core.api` exposes its 85 callables, and that `solver_a`
   solves a test target. It exits non-zero if any of those fail.

## Running it

    cd ../external/work
    PYTHONPATH=$PWD:$PWD/evolve_solvers ../venv/bin/python -c "
    import runner
    print(runner.run_solver('solver_a', '((((....))))....((((....))))', seconds=20)['seq'])"

## No puzzle, and no benchmark

The kit holds no target. One is handed in as `puzzle.json` in the workspace root, beside
`core/`, and the harness rewrites `core/validity.py`'s puzzle path to match.

`core.load_eterna100_v1()` raises `FileNotFoundError`: the benchmark TSVs are not shipped,
for the same reason. Eterna100 is a test set, and which puzzle is being solved is the
harness's business. The targets are public --
`github.com/eternagame/eterna100-benchmarking` -- and carry no solution sequences (the
columns are `id`, `name`, `eterna_id`, `structure`). Drop them in `core/data/` to re-enable
that loader.

## Two optional engines

`core/_infrared_helper.py` and `core/_rnablueprint_helper.py` shell out to separate
interpreters named by `RIBOVOLVE_INFRARED_PY` and `RIBOVOLVE_RNABLUEPRINT_PY`. setup.sh does
not install them; everything verified above works without them, and the `core.api` functions
that use them will not.
