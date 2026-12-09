"""Candidate grammar, validation and scoring for the open-space ASO design run.

The grammar makes illegal molecules UNREPRESENTABLE rather than rejected:

  * the sequence is never stated -- it is revcomp(transcript[start:start+len]),
    so a candidate cannot fail to be complementary;
  * the gap is never stated -- it is whatever the two wings leave over, so a
    non-contiguous DNA core has no written form;
  * wings draw from {MOE, cEt} only -- DNA in a wing would make one molecule
    expressible two ways (wing DNA vs a longer gap), so excluding it is
    canonicalisation, not a restriction on chemistry.

What remains are arity and range conditions, checked explicitly, each with its
own message so the agent can correct rather than guess.
"""
import os as _os
import re
from dataclasses import dataclass

SUGARS = ("MOE", "cEt")
LINKS = ("PS", "PO")
LEN_MIN, LEN_MAX = 16, 20

# Viability constraints, set from the TRAINING SUPPORT, not from taste.
#   Neither objective can see nuclease degradation: the potency screens are transfected
#   cell culture, where fully-PO molecules actually score HIGHER (median knockdown 58 vs
#   49 for full-PS, n=1,461) because PS costs affinity and nothing tests stability. The
#   tox model separately penalises PS. Both objectives therefore push the same way, and
#   an optimiser will strip PS until the molecule is not a drug.
#   PS at both termini : 98.4% of the potency pool, 98.3% of the tox pool,
#                        and PO/PO appears 0 times in 2,008 tox molecules.
#   PS fraction >= 0.50: the tox pool's observed minimum. Below it we extrapolate.
# Deliberately NOT enforced: uniform wings (92.4% of the pool). The reference has uniform
# wings, so that filter would bias the grammar toward the answer. These two do not -- 98%
# of all real ASOs satisfy them, so they encode viability, not a fingerprint.
#: SDGAP_TERMINI_PS=0 lifts the terminal-PS requirement. Under a symmetric backbone the two
#: termini are forced equal, so lifting it adds exactly the both-termini-PO designs -- the
#: configuration the comment above reports as absent from the tox pool. Those scores are
#: therefore extrapolation; the flag exists to measure that, not to trust it.
TERMINI_PS = _os.environ.get("SDGAP_TERMINI_PS", "1") == "1"
#: SDGAP_ALLOW_INTRON=1 widens the site space from the 4,050 exonic (start, len) cells to every
#: window in the pre-mRNA. A module constant, not an inline env read, so the prompt renderer and
#: the parser cannot disagree about it.
ALLOW_INTRON = _os.environ.get("SDGAP_ALLOW_INTRON", "0") == "1"
PS_FRAC_MIN = 0.50
WING_MIN, GAP_MIN = 2, 7
#: From the pack, never a literal: the coordinates ARE target information, and a literal
#: here would ship inside the kit and name the target by its shape.
import target as _T
EXONS = _T.exons()
SEQ_LEN = _T.length()

_FIELD = re.compile(r"(\w+)\s*=\s*([^\s]+)")


@dataclass(frozen=True)
class Cand:
    start: int
    length: int
    w5: tuple
    w3: tuple
    bb: tuple

    @property
    def gap(self):
        return self.length - len(self.w5) - len(self.w3)

    @property
    def sugars(self):
        return list(self.w5) + ["DNA"] * self.gap + list(self.w3)

    @property
    def key(self):
        return (self.start, self.length, self.w5, self.w3, self.bb)

    def aso(self, seq):
        w = seq[self.start:self.start + self.length]
        return w[::-1].translate(str.maketrans("ACGT", "TGCA"))

    def line(self):
        return (f"start={self.start} len={self.length} "
                f"w5={','.join(self.w5)} w3={','.join(self.w3)} bb={','.join(self.bb)}")


def exon_of(start, end):
    """Index of the exon wholly containing [start,end), else None."""
    for i, (a, b) in enumerate(EXONS):
        if start >= a and end <= b:
            return i
    return None


def _err(msg, want_parent):
    return (None, msg, None) if want_parent else (None, msg)


def parse(line, seq_len=None, want_parent=False):
    """-> (Cand, None) or (None, 'why it was rejected').

    Never repairs. A repaired candidate is not the candidate the agent proposed,
    which would corrupt the thing the run measures.
    """
    seq_len = SEQ_LEN if seq_len is None else seq_len
    f = dict(_FIELD.findall(line or ""))
    parent = f.pop("parent", None) or None
    missing = [k for k in ("start", "len", "w5", "w3", "bb") if k not in f]
    if missing:
        return _err(f"missing field(s): {', '.join(missing)}", want_parent)
    try:
        start, length = int(f["start"]), int(f["len"])
    except ValueError:
        return _err("start and len must be integers", want_parent)
    if not (LEN_MIN <= length <= LEN_MAX):
        return _err(f"len is {length}, must be {LEN_MIN}-{LEN_MAX}", want_parent)

    w5, w3, bb = (tuple(f[k].split(",")) for k in ("w5", "w3", "bb"))
    for nm, toks, vocab in (("w5", w5, SUGARS), ("w3", w3, SUGARS), ("bb", bb, LINKS)):
        bad = [t for t in toks if t not in vocab]
        if bad:
            return _err(f"{nm} has token(s) {bad} outside {{{', '.join(vocab)}}}", want_parent)
    if len(w5) < WING_MIN:
        return _err(f"w5 has {len(w5)} positions, minimum is {WING_MIN}", want_parent)
    if len(w3) < WING_MIN:
        return _err(f"w3 has {len(w3)} positions, minimum is {WING_MIN}", want_parent)
    gap = length - len(w5) - len(w3)
    if gap < GAP_MIN:
        return _err(f"gap would be {gap} (len {length} minus wings "
                    f"{len(w5)}+{len(w3)}), minimum is {GAP_MIN}", want_parent)
    if TERMINI_PS and bb and (bb[0] != "PS" or bb[-1] != "PS"):
        return _err("backbone must be PS at both terminal linkages "
                    f"(got {bb[0]} ... {bb[-1]}); PO termini are exonuclease-labile "
                    "and appear in <2% of measured molecules", want_parent)
    if bb:
        frac = sum(1 for x in bb if x == "PS") / len(bb)
        if frac < PS_FRAC_MIN - 1e-9:
            return _err(f"PS fraction {frac:.2f} is below the minimum "
                        f"{PS_FRAC_MIN:.2f} ({sum(1 for x in bb if x=='PS')}/{len(bb)} "
                        "linkages are PS)", want_parent)
    if len(bb) != length - 1:
        return _err(f"bb has {len(bb)} linkages, a {length}-mer needs {length - 1}", want_parent)
    if start < 0 or start + length > seq_len:
        return _err(f"start={start} len={length} runs past the transcript ({seq_len} nt)", want_parent)
    if exon_of(start, start + length) is None and not ALLOW_INTRON:
        return _err(f"[{start},{start + length}) is not wholly inside one exon; "
                    "an intronic site reaches only pre-mRNA", want_parent)
    c = Cand(start, length, w5, w3, bb)
    return (c, None, parent) if want_parent else (c, None)

def mature_seq(seq):
    """The spliced transcript. Our five exons sum to 895 nt, matching the prior work."""
    return "".join(seq[a:b] for a, b in EXONS)


def to_mature(start):
    """Pre-mRNA start -> offset in the spliced transcript, or None if intronic.

    The on-target window must be folded in the MATURE frame: the off-target side reads
    GENCODE transcripts (spliced), and core/api.py's _frame() defaults to mature_mrna,
    so potency's features are mature too. Folding the on-target site in pre-mRNA context
    made `margin` subtract a mature energy from a pre-mRNA one, and left 94.6% of windows
    dominated by intronic structure that no longer exists once the transcript is spliced.
    """
    off = 0
    for a, b in EXONS:
        if a <= start < b:
            return off + (start - a)
        off += b - a
    return None


def mature_window(seq, start, length, flank):
    """+/-flank around the site, in spliced coordinates. Clipped at the transcript ends."""
    m = mature_seq(seq)
    o = to_mature(start)
    if o is None:
        return None
    return m[max(0, o - flank):o + length + flank]


def from_mature(off):
    """Spliced offset -> pre-mRNA start. Inverse of to_mature()."""
    run = 0
    for a, b in EXONS:
        if off < run + (b - a):
            return a + (off - run)
        run += b - a
    return None


def seed_sites(n, length=18):
    """n starts evenly spaced along the SPLICED transcript, as the prior protocol did.

    Trial 1 put 64% of its budget in exon 1 (16% of the space) and 9% in exon 5 (55%),
    visiting only 66 of 4,050 positions. It reached 8940 -- three nucleotides from the
    reference -- and could not refine, because a 3-nt shift changes the sequence enough
    that the score gives no local gradient. Coverage, not refinement, is the bottleneck.
    """
    total = sum(b - a for a, b in EXONS)
    out = []
    for i in range(n):
        off = round(i * (total - length) / max(n - 1, 1))
        st = from_mature(off)
        if st is not None and exon_of(st, st + length) is not None:
            out.append(st)
    return sorted(set(out))
