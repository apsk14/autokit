# Auto-evolved Kits for Nucleic Acid Design

[![Static Badge](https://img.shields.io/badge/arXiv-red?logo=arxiv)](https://arxiv.org/abs/2612.13014)

This is the official repository for Auto-Evolved Kits. It is a living, breathing repo with ongoing updates so stay tuned for updates!

- The [manuscript](https://arxiv.org/abs/2612.13014) is up on arxiv
- We have added the kits we use in the `evolved_kits/` dir
- Example experiments and kit evolution recipes are coming within the next few days

## Auto-Evolved kits

<img width="8504" height="5629" alt="kit_teaser_v2" src="https://github.com/user-attachments/assets/3db15682-258b-4403-9b16-1f0ed38f5465" />

**Auto-Evolved kits** are libraries of code automatically optimized by an LLM to help an agent solve a task. In our recent manuscript, we display the effectiveness of kits on nucleic acid design tasks, including RNA inverse folding, where they are having [success](https://x.com/RDasLab/status/2130675179890303414). This repository includes the kits we evolved, nucleic acid design task experiments using the kits, and our recipe for evolving them.


## Layout

    evolved_kits/<task>/
      kit/        the preserved artifact -- the only thing an agent should see
      setup/      dependencies, external-resource fetch, verification
      external/   default build target for envs and resources (gitignored)
      README.md   for people: what it does, how to call it directly

    experiments/<task>/    the apparatus: harnesses, prompts, oracles, target packs

`setup/` sits outside `kit/` on purpose. An agent browses its kit, so anything added inside
would change what it sees; the published harness excluded its own scaffolding for the same
reason. Hand an agent `kit/` -- or better, a copy of it, which is what every harness here
does -- and nothing else.

## The three kits

| kit | what it scores or solves | size | fitted state |
|---|---|---|---|
| `evolved_kits/aso` | antisense oligonucleotide design: potency, toxicity, specificity | 13 MB | 12 MB of pickles in the kit |
| `evolved_kits/inv_rna` | RNA inverse folding against the ViennaRNA 1.8.5 judge | 736 KB | none -- search algorithms, no model |
| `evolved_kits/tfbind` | transcription-factor binding surrogate (TFBind8 / TFBind10) | 950 KB | 553 KB pickle in the kit |

Each `setup/README.md` has its install and its verification command, measured on the
shipped copy.

Every kit carries a fitted model where it has one, and no training data. `setup/` and
`external/` exist to make `kit/` work and to do nothing else: an environment, a fitted
state, a check that the two agree. ASO and TF Bind both ship their fitted state inside
the kit, where the people who built those kits put it. Inverse folding has no fitted model
at all; it is search algorithms against the ViennaRNA 1.8.5 judge.

ASO needs one thing more, and it is an argument rather than a dataset: which transcript you
design against. The kit holds no target, by design -- a target pack is handed in through
`ASO_TARGET_PACK`. The pack the reported runs used is experiment material and ships with
`experiments/`, so it is not in this release; `evolved_kits/aso/setup/README.md` documents
every file a pack must contain, and `setup/check_pack.py` checks one you build.

Each kit also has a `README.md` one level above `kit/`, for people rather than agents: what
the predictor does, how to call it directly, where it came from and what it scored. An agent
is shown `kit/` and nothing above it, so none of that is visible from inside a run.

Anything that needs a dataset is experimental apparatus and lives in `experiments/`, which
calls the kits. That is also where the harnesses and prompts go. The landscape tables and
target packs carry true labels for data the kits are measured against, so they must never
sit anywhere an agent can browse.

## Start here

    cd evolved_kits/<task>/setup && ./setup.sh

Every kit's `setup.sh` ends in a check, offline and with no data download. Inverse folding
builds the 1.8.5 judge and solves a test target; TF Bind renders its own fitted state and
compares it to the shipped description; ASO verifies its 64 file hashes and both models'
rendered state. Scoring a real ASO molecule additionally needs a target pack -- see above.

## Two traps worth reading before you run anything

**The inverse-folding judge is ViennaRNA 1.8.5, not 2.x.** Eterna100 V1 is defined against
the 1.8.5 energy model. `pip install ViennaRNA` gives 2.x, which will fold everything and
report solves the benchmark does not accept. `evolved_kits/inv_rna/setup/setup.sh` builds
the right one.

**The ASO fitted state is version-sensitive.** It was pickled with scikit-learn 1.8.0 and
lightgbm 4.6.0. A different version may refuse to unpickle it, which is the most likely
reason a fresh install fails the selftest. `setup/pyproject.toml` pins them.


## License

MIT, see `LICENSE`.
