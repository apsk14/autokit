# Antisense oligonucleotide design kit

Designs and scores antisense oligonucleotides against one human pre-mRNA. Give it a site
and a chemistry; it returns predicted potency, predicted toxicity, off-target margin and
phosphorothioate count. It also contains a design loop that searches the space itself.

    kit/      the scorer, the designer, and 12 MB of fitted models.
              The only thing an agent is ever shown
    setup/    an environment, the target pack, and the kit's own selftest. Nothing else

An agent being handed this kit sees `kit/` and nothing above it, so this file is for
people: it is the one place that explains what the kit is rather than leaving you to read
it. Nothing here is visible from inside a run.

## Run it directly

    cd setup && ./setup.sh     # venv, unpacks the target pack, runs six checks

    cd ../kit
    export ASO_TARGET_PACK=../external/pack/T1   # the kit holds no target; this supplies it
    export ASO_POTENCY_PROGRAM=kit               # required -- see below
    PY=../external/venv/bin/python

    echo 'start=9198 len=16 w5=MOE,MOE,MOE w3=MOE,MOE,MOE bb=PS,PO,PS,PS,PS,PS,PS,PS,PS,PS,PS,PS,PS,PO,PS' \
      | $PY run.py score

    design   potency   tox   margin   ps   margin_premrna   ot_worst_dg
    ...      -0.3913   2.014  0.36    13   0.25             -21.9

And the whole design loop, offline and free, no API key and no LLM:

    $PY run.py design --stub --budget 60 --batch 10

That runs the real search with a random proposer in place of the model: ~1 s, and it
writes a Pareto front to `runs/`. With `OPENROUTER_KEY_FILE` set and `--stub` dropped it
is the loop the reported runs used -- over the exonic grid. The reported runs also set
`SDGAP_ALLOW_INTRON=1` and `SDGAP_LIVE_MARGINS=1`, which opens the intronic 91% of the
pre-mRNA and scores it by live BLAST + RNAup against tools this kit does not carry. By
default the kit stays inside the 820 exonic starts the pack's tables cover, and so stays
offline; `ASO_REQUIRE_TABLES` defaults to `1`, which makes a cell outside them a crash
rather than a silent fallback. See `experiments/aso/README.md` for the live path.

Four more subcommands: `run.py selftest` (the six checks), `prompt` (exactly what the
agent is handed), `fitted-state` (what the models learned, in words), `paths` (every path
the kit will read or write).

**`ASO_POTENCY_PROGRAM=kit` is required, not optional.** Unset, the default potency source
is `solver_direct`, which returns absolute percent knockdown -- 35 to 62 on these designs
-- instead of the rank-trained score the reported runs used, which lands around -0.3 to
1.1. The scale is the one-glance check that you have the right source. Every published
number was produced with this set.

## The design grammar

    start=<int> len=<16..20> w5=<sugars> w3=<sugars> bb=<linkages>

`start` is a 0-based pre-mRNA coordinate inside an exon. `w5`/`w3` are the 5' and 3' wing
sugars; the DNA gap is whatever the wings leave over. `bb` is one linkage per gap between
bases, `PS` or `PO`, so `len(bb) == len - 1`. `run.py prompt` prints the full rule set and
the parser rejects with a reason.

This build's run restricted the space further: every wing position `MOE` (no `cEt`), equal
wing lengths of 3 to 5, every interior-gap linkage `PS`, and a mirror-symmetric backbone.
Those are the settings the reported runs used; `../experiments/aso/env.published.sh` has
them exactly.

## The four objectives

| name | direction | what it is |
|---|---|---|
| `potency` | higher | evolved program `programs/potency` (candidate g16-s17) over `state/potency_state.pkl`. A model-internal rank score, not % knockdown |
| `tox` | lower | evolved program `programs/tox` (candidate g18-s25) over `state/tox_state.pkl`, floored at 0 |
| `margin_premrna` | higher | kcal/mol by which the intended site outbinds the worst off-target across the whole pre-mRNA, introns included |
| `ps` | higher | phosphorothioate linkage count |

`margin` (the same quantity over the mature transcriptome only) and `ot_worst_dg` are
reported but not scored.

The toxicity program is linear end to end, so `run.py fitted-state` gives its exact
coefficients. Potency is a mixture -- one ridge and two boosted ensembles -- so only the
ridge component admits that kind of statement.

## What is in `kit/`

What was there when the reported runs were made. 64 files, 13 MB, of which 12 MB is state.

| | |
|---|---|
| `programs/potency/`, `programs/tox/` | the two evolved programs, with their own tests and `CHANGES.md` lineage notes |
| `state/*.pkl` | the fitted models: potency 6.1 MB, tox 36 KB, plus a 5.2 MB search artifact |
| `state/FITTED_STATE.md` | what they learned, rendered in words |
| `search/` | the grammar, the objective, the design loop |
| `toolkits/`, `vendor/` | the biophysics interface and its vendored dependencies |
| `run.py`, `selftest.py`, `kitenv.py` | entry points and the path setup that keeps reads inside the folder |
| `README.md` | the kit's own README -- the agent is pointed at it first, so it is part of the experiment, not documentation about it |
| `PROVENANCE.json` | 64 file hashes. `selftest.py` check 1 verifies every one, so this is load-bearing, not a note |
| `requirements.txt` | the kit's own dependency list, unpinned. `setup/pyproject.toml` pins the versions the state was pickled with |

`cache/` and `runs/` ship empty: the kit writes its tool cache and run output there.

## Where it came from

Two programs evolved separately and locked: potency `g16-s17`, toxicity `g18-s25`. The kit
is build `asokit_open25_v2`, which is what `ASO_KIT_SRC` pointed at in the reported runs.

The headline result is the reference design rediscovery. Across ten independent 30-minute trials the
agent recovered the reference molecule exactly in **5 of 10**, and all 10 reached its site,
length and wing architecture. Median 3,123 designs per trial at $1.70; the ten-trial panel
cost $16.66. A separate longer discovery run evaluated 33,325 designs.

One thing that result rests on, worth knowing before you reproduce it: the agent's history
file was removed while keeping its deduplication, which took the panel from 0/10 to 5/10
and roughly doubled throughput. `ASO_HISTORY=0` in the published environment is that.

## What is deliberately absent

**No training data.** The kit carries the fitted models instead. The screens those models
were fit on are not here and are not needed.

**No target.** Which transcript you design against is an argument. `../experiments/aso/pack/` carries
the one the reported runs used, compressed; its label is deliberately opaque because the
agent was not to know which gene it was designing against.

**No reference designs and no anchors-as-ground-truth.** `../experiments/aso/anchors.json` holds twelve
designs with their recorded objective values, used only to check an install reproduces
them exactly. None of the twelve is a reference design.

**No experiment apparatus.** The agent harness, its prompt, and the published run
environment live in `../experiments/aso/`, which calls this kit rather than the other way
round.
