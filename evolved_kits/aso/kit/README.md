# asokit

Scores and designs antisense oligonucleotides against one human pre-mRNA, supplied as a target pack.
Runs offline: no network, no external binaries, no BLAST database.

    pip install -r requirements.txt
    export ASO_TARGET_PACK=/path/to/pack                # required; the kit holds no target
    python run.py selftest                              # ~5 s; proves the folder works
    python run.py score < designs.txt                   # one design per line -> TSV
    python run.py prompt                                # the prompt the agent is given
    python run.py fitted-state                          # what the models learned
    python run.py design --stub --budget 60 --batch 10   # full loop, no LLM, free
    OPENROUTER_KEY_FILE=~/key python run.py design --budget 1000 --batch 10
    python run.py paths                                 # every path it reads

## Design format

    start=<int> len=<16..20> w5=<sugars> w3=<sugars> bb=<linkages>

`start` is a 0-based pre-mRNA coordinate inside an exon; `w5`/`w3` are comma-separated wing
sugars drawn from `{MOE, cEt}`, the DNA gap is implied by what the wings leave over, and `bb` is one
linkage per gap between bases, `PS` or `PO`, so `len(bb) == len - 1`. The grammar's full rule
set is printed by `run.py prompt` and enforced by the parser, which rejects with a reason.

### Active rules (this build)

- every w5 and w3 position == MOE     cEt is not available in this run
- |w5| == |w3|                     the two wings must be the SAME length
- 3 <= |w5|, |w3| <= 5             wing length is restricted in this run
- bb[i] == PS for every INTERIOR-GAP linkage i, i.e. |w5| <= i < len-|w3|-1
- bb[i] == bb[len-2-i] for every linkage i   the backbone must be MIRROR-SYMMETRIC: whatever you set at linkage i must also be set at the mirror linkage (len-2-i). Indices are 0-based, as in bb[0]. For a 20-mer (19 linkages, bb[0]..bb[18]) that pairs linkage 0 with 18, 1 with 17, 2 with 16, 3 with 15, 4 with 14, and so on.

## Objectives

| name | direction | what it is |
|---|---|---|
| `potency` | higher | predicted potency score (`programs/potency`, `state/potency_state.pkl`). Evolved program; units are a model-internal rank/score, not raw % knockdown |
| `tox` | lower | predicted toxicity, floored at 0 (`programs/tox`, `state/tox_state.pkl`) |
| `margin_premrna` | higher | kcal/mol by which the intended site outbinds the worst off-target over the PRE-mRNA, introns included (`margin_premrna_table.json` in the pack). `None` (4 of 4,050 windows) means no valid off-target hit was found and counts as the worst value |
| `ps` | higher | phosphorothioate linkage count |

Also reported, not scored: `margin` (the same quantity over the mature transcriptome only, `margin_table_nofilter.json`) and `ot_worst_dg` (raw worst-case off-target energy).

The off-target tables are precomputed for all 4,050 legal `(start, length)` cells, because
those quantities depend only on the site: RNAup takes no chemistry arguments and RNAduplex
ignores the ones it accepts. A lookup is exact, and it makes a run replay identically.

## Layout

    run.py            the only entry point
    kitenv.py         points the code at this folder; call activate() before any import
    selftest.py       six checks
    PROVENANCE.json   sha256 and byte count of every file, for selftest check 1

    programs/potency  evolved program g16-s17
    programs/tox      evolved program g18-s25
    search/           scorer, grammar, prompt builder, design loop
    toolkits/core_api the toolkit the programs import as `core.api`
    vendor/           supporting modules

    state/            fitted models + FITTED_STATE.md                      (12 MB)
    cache/ runs/      scratch and output

## Requirements

Python 3.12 with numpy, scipy, scikit-learn, lightgbm and **ViennaRNA**. ViennaRNA is not
optional and its absence does not raise: the tox program catches a fold failure and returns a
zero exposure vector, which silently changes every tox number. `selftest` check 3 is there for
that. The fitted state is pickled sklearn and lightgbm objects, so a different major version
of either may refuse to load it.

## Scope

The kit holds no target. A pack (`ASO_TARGET_PACK`) supplies the transcript, exon
coordinates, the four off-target tables and the resource cache; the models take any
molecule plus a target context. Building a pack needs a pre-mRNA FASTA and the BLAST
databases, which are not in here.

`ASO_ANCHORS` may point at a JSON of pre-scored designs; `selftest` then also checks exact
reproduction. Without it that check is skipped and reported as skipped.

`state/potency_state.pkl` belongs to `programs/potency`, and in this configuration its output IS the
potency column.
