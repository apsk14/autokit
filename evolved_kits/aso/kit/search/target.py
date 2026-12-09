"""The target under design, loaded from an external pack. The kit itself holds none.

A pack is a directory named by ASO_TARGET_PACK. It carries everything specific to one
molecule -- the sequence, the exon coordinates, the four precomputed tables and the
re-keyed resource cache -- under an opaque label, and nothing that names a gene, a
transcript, a drug or a disease. `scripts/build_target_pack.py` makes one, and the gate in
`scripts/leakscan.py` is what holds the "nothing" up.

There is deliberately NO default. An earlier version of this code carried
exon coordinates and a gene symbol as literals, which meant the shippable kit
could not be made leak-free without editing its copies and so diverging from the
repository. A default here would recreate that: it would have to name the real cache
directory, whose path contains the gene symbol. Failing loudly with no pack set is the
property that makes the kit general-purpose rather than one target wearing a coat.

The operator-side pack built with `--identity` has the real gene in its card and
reproduces the published run exactly. It lives under the ground-truth directory and is
never granted to a sandbox. Both packs go through this same module.
"""
import functools, json, os

ENV = "ASO_TARGET_PACK"


def path():
    p = os.environ.get(ENV, "")
    if not p:
        raise SystemExit(
            f"{ENV} is not set. The kit holds no target: a pack supplies the sequence, the "
            f"exon coordinates and the precomputed tables. Build one with "
            f"scripts/build_target_pack.py, then point {ENV} at it.")
    if not os.path.isdir(p):
        raise SystemExit(f"{ENV}={p} is not a directory")
    return p


@functools.lru_cache(maxsize=None)
def spec():
    """target.json: label, frame, length, exons, lengths."""
    with open(os.path.join(path(), "target.json")) as fh:
        return json.load(fh)


@functools.lru_cache(maxsize=None)
def card():
    """The transcript card. Under an anonymised pack every identifying field is the label."""
    with open(os.path.join(path(), "target_card.json")) as fh:
        return json.load(fh)


def label():
    return spec()["label"]


def frame():
    return spec().get("frame", "pre_mrna")


def length():
    return int(spec()["length"])


def exons():
    """Exon bounds as a tuple of (start, end_exclusive), the form the grammar wants."""
    return tuple(tuple(e) for e in spec()["exons"])


def lengths():
    lo, hi = spec().get("lengths", [16, 20])
    return range(int(lo), int(hi) + 1)


@functools.lru_cache(maxsize=None)
def sequence():
    """The pre-mRNA as DNA, 5'->3', upper case -- read from the pack, never from a registry.

    Previously this came from the asset registry, which is keyed by gene symbol, so reaching it
    meant naming the target. The pack carries the bases, so neither is needed.
    """
    from transcript import Transcript
    t = Transcript.load(path())
    seq = t.pre if frame() == "pre_mrna" else t.mature
    return str(seq).upper().replace("U", "T")


def table(name):
    """Absolute path to one of the pack's precomputed tables."""
    return os.path.join(path(), name)


def resources():
    return os.path.join(path(), "resources.pkl")


def context_dir():
    """What Transcript.load reads: the pack doubles as the transcript cache."""
    return path()
