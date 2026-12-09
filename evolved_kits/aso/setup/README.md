# Setting up the ASO kit

    ./setup.sh

A minute, no network after the first run, no data. It installs the pins from
`pyproject.toml` into `../external/venv` and then proves the kit is intact:

| check | what it establishes |
|---|---|
| 64 files vs `PROVENANCE.json` | this is the folder that ran, unmodified |
| ViennaRNA folds | the engine the off-target objective needs is present |
| each program renders its own state | the two fitted models load and are the ones `state/FITTED_STATE.md` describes, to every coefficient |

That last check is the strong one, and it needs no target: a program renders its own
fitted state, and the render must match the shipped `FITTED_STATE.md` (memory addresses
in `repr()` normalised -- the only thing that varies run to run).

**What setup deliberately does not do: give the kit a target.** The kit holds none, and
`search/target.py` has no default on purpose. A pack supplies the sequence, the exon
coordinates and the four precomputed tables. The pack the reported runs used, and the
twelve anchors, are experiment material and live in `../../../experiments/aso/`:

    cd ../../../experiments/aso && ./verify.sh

Build your own with the kit's `scripts/build_target_pack.py` (needs a pre-mRNA FASTA and
BLAST databases), then export `ASO_TARGET_PACK` as an **absolute** path -- selftest check 6
compares opened files against that value as given, so a relative path makes legitimate
pack reads look external.

## Making a pack for your own target

    python check_pack.py /abs/path/to/your/pack

A pack is a directory of ten files. `check_pack.py` tells you which are present, what each
is for, and what breaks without it; every requirement in it was measured against the kit
rather than read off the code. Nine are required in practice:

| file | what it is |
|---|---|
| `target.json` | `label`, `frame`, `length`, `exons`, `lengths` -- the opaque name and the coordinates |
| `target_card.json` | exon/CDS coordinates, read by `Transcript.load` |
| `genomic.txt`, `cdna.txt` | the pre-mRNA and mature mRNA bases, 5'->3' |
| `margin_table.json` | on- vs off-target dG per `(start, len)` |
| `margin_table_nofilter.json` | the unfiltered form; a separate file so an override of one cannot silently redefine the other |
| `margin_premrna_table.json` | the pre-mRNA margin, needed for `ASO_MARGIN_KEY=margin_premrna` |
| `resources.pkl` | the per-site RNAup/accessibility cache |
| `offtarget_premrna_table.json` | worst-case off-target dG -- the one that fails **silently** |
| `PACK.json` | manifest, for whoever ships the pack; the kit never reads it |

Two of those rows are worth more than a table cell.

**`resources.pkl` is what makes the kit offline, not a speed-up.** Remove it and scoring
does not fall back to an empty cache as `score_sd.py:81` suggests -- it falls through to a
live `blastn` and dies on a missing binary. The cached entries are the reason the kit needs
no BLAST database inside the exonic grid.

**`offtarget_premrna_table.json` is the dangerous omission.** Without it the kit still
scores, and returns `ot_worst_dg = None`. That is one objective quietly absent rather than
an error, which is why the kit's selftest counts `None` cells per table instead of only
checking the files exist.

The tables are the real work: each cell needs BLAST against a transcriptome and a pre-mRNA
database plus an RNAup accessibility calculation, for every `(start, len)` inside an exon --
4,050 cells for a 9.2 kb transcript with five exons, which `check_pack.py` recomputes from
your own `target.json` so you can check your table's size against it. `premrna_fasta.py`,
`vendor/aso_learn/precompute_offtarget.py` and `vendor/aso_learn/thermo_precompute.py` ship
in the kit and have command-line entry points for parts of this.

One thing not to be misled by: the kit's error message points at
`scripts/build_target_pack.py`, which **does not ship** -- and in the source repository it
is an anonymiser, not a builder. It takes a transcript cache that already has these tables
and splits it into a pack plus a withheld identity file. It is not the path from a gene
name to a pack.

## What this kit can and cannot do offline

The pack's four tables cover the **exonic** grid only -- 820 start positions of the
9,224 legal ones (8.9%), in five blocks: 0-133, 4097-4178, 6756-6810, 7565-7667,
8778-9223. Inside that grid the kit scores with no network, no BLAST database and no
tool suite, which is what `setup.sh` demonstrates: all twelve anchors are exonic.

Outside it the kit is not self-contained, by design. The published runs set
`SDGAP_LIVE_MARGINS=1` and `SDGAP_ALLOW_INTRON=1`, which opens the other 91% of the
pre-mRNA and sends every intronic cell to a live `margin_premrna` -- BLAST against a
pre-mRNA database plus RNAup. `kitenv.py:54` says what that needs and what it costs:

    Live margin_premrna needs A.rnaup, which routes through tools.core.suite --
    not vendored in the shippable kit ... This ties the kit to a specific
    workstation and is not ship-safe.

So `evolved_kits/aso/` reproduces the kit and the exonic scoring surface; it does **not**
reproduce the published search. That needs three things no kit carries: the
`tools/` suite (>100 files with its own catalog), a pre-mRNA BLAST database, and a
`blastn` binary. They belong to the experiment, so they are `experiments/aso/`'s
problem, not `setup/`'s. Two scrubbed defaults matter only on that path and must be
set explicitly if you take it: `ASO_LIVE_TOOLKITS` (`kitenv.py`) and `LASO_BASE`
(`vendor/aso_learn/precompute_offtarget.py`).

## What `../kit/` is

Build `asokit_open25_v2` -- what `ASO_KIT_SRC` pointed at in the reported runs -- with
internal absolute paths scrubbed and the file hashes in `PROVENANCE.json` regenerated to
match; `PROVENANCE.json` records exactly which files under
`scrubbed_from_published_build`. Selftest passes with `max |delta| 0`, so the scrub is
behaviour-neutral.

One of those scrubs is binary. `state/potency_state.pkl` carried a dead `program` key
holding the absolute path of the evolution worktree, and so a username, so the state was
re-pickled at its original protocol with that string replaced. Nothing reads the key --
`search/objective.py` takes only `key` and `state` -- and the twelve anchors still
reproduce at `max |delta| 0`, which is what makes that claim checkable rather than
asserted.

Which programs it is, what the objectives are, and what it scored: `../README.md`.
