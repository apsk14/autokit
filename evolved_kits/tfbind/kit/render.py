"""Describe what fit() learned, for whoever reads this kit.

This kit's renderer, customised from the default. The default could only print
`coef[4071] = +0.72`, which says nothing: an index is not a fact about DNA.
Everything `coef` holds is labellable, because `fit` returns the code book it
built, and this file inverts it.

Layout, as `fit` returns it: (groups, vocabularies, coef, geometry, density).
`coef` is one flat vector over three families concatenated in this order:

    positional contacts   sum(4**len(positions)) over groups
    contiguous motifs     sum(len(v)) over vocabularies
    spaced triples        64 per gap pattern

Every family codes its bases base-4 with the FIRST position least significant
(`powers = 4 ** np.arange(k)`; see `_contacts`, `_word_codes`). Build a word by
appending, not prepending, or every label comes out reversed.
"""

import itertools

import numpy as np

BASES = "ACGT"
TOP = 6


def _word(code, k):
    """Base-4 code -> DNA word. First base is least significant."""
    s = ""
    for _ in range(k):
        s += BASES[code & 3]
        code >>= 2
    return s


def _spaced_patterns(L=8, order=3):
    """The gap patterns `_cooperative_motifs` keeps, in the order it builds."""
    out = []
    for width in range(order + 1, L + 1):
        for middle in itertools.combinations(range(1, width - 1), order - 2):
            pattern = np.array((0,) + middle + (width - 1,))
            if tuple(pattern) > tuple(width - 1 - pattern[::-1]):
                continue
            out.append(tuple(int(i) for i in pattern))
    return out


def _labels(groups, vocabularies, n_coef, L=8):
    """index -> (family, label) for every entry of coef."""
    lab = {}
    off = 0
    for positions, _w in groups:
        k = len(positions)
        for c in range(4 ** k):
            word = _word(c, k)
            lab[off + c] = ("contact", "".join(
                f"{p + 1}{b}" for p, b in zip(positions, word)))
        off += 4 ** k
    n_contact = off
    for order, vocab in enumerate(vocabularies, start=1):
        for col, code in enumerate(vocab):
            lab[off + col] = ("motif", _word(int(code), order))
        off += len(vocab)
    n_motif = off - n_contact
    for pattern in _spaced_patterns(L):
        for c in range(64):
            w = _word(c, 3)
            s = ["."] * (pattern[-1] + 1)
            for p, b in zip(pattern, w):
                s[p] = b
            lab[off + c] = ("spaced", "".join(s))
        off += 64
    return lab, n_contact, n_motif, off


def _extremes(coef, idx, lab, title, out):
    if not len(idx):
        return
    v = coef[idx]
    tot = np.abs(coef).sum()
    share = 100 * np.abs(v).sum() / tot if tot else 0.0
    hi = idx[np.argsort(-v)[:TOP]]
    lo = idx[np.argsort(v)[:TOP]]
    out.append(f"{title}: {len(idx):,} entries, {share:.1f}% of total |coef|, "
               f"range {v.min():+.4f} to {v.max():+.4f}, SD {v.std():.4f}")
    fmt = lambda ii: ", ".join(
        f"{lab[int(i)][1]} {coef[int(i)]:+.4f}" for i in ii)
    if len(idx) <= 2 * TOP:
        # Small family: two lists would just be each other reversed.
        out.append("    all: " + fmt(idx[np.argsort(-v)]))
    else:
        out.append("    strongest +: " + fmt(hi))
        out.append("    strongest -: " + fmt(lo))


def render(state):
    if state is None:
        return "fit() returned nothing, so this kit carries no fitted state."
    groups, vocabularies, coef, geometry, density = state
    coef = np.asarray(coef)
    lab, n_contact, n_motif, total = _labels(groups, vocabularies, coef.size)

    out = ["# What this kit currently knows", "",
           "Written by this kit's own render.py, overwritten on every refit.",
           "Positions are 1-based. Words read 5'->3'. Both strands share one "
           "coefficient, so a word and its reverse complement are the same "
           "entry.", "",
           f"coef: {coef.size:,} entries, range {coef.min():+.4f} to "
           f"{coef.max():+.4f}, mean {coef.mean():+.3g}, SD {coef.std():.4f}.",
           ""]
    if total != coef.size:
        out.append(f"NOTE: labels cover {total:,} of {coef.size:,} entries; "
                   f"the rest are unlabelled.\n")

    idx = np.arange(coef.size)
    fam = np.array([lab.get(int(i), ("?", ""))[0] for i in idx])
    _extremes(coef, idx[fam == "contact"], lab, "Positional contacts", out)
    out.append("")
    # Per word length, because a 2-mer and a 7-mer are not comparable: the
    # long ones carry most of the mass between them but little individually.
    off = n_contact
    for order, vocab in enumerate(vocabularies, start=1):
        blk = np.arange(off, off + len(vocab))
        _extremes(coef, blk, lab, f"Contiguous motifs, length {order}", out)
        off += len(vocab)
    out.append("")
    _extremes(coef, idx[fam == "spaced"], lab, "Spaced triples", out)
    out.append("")

    geo = [np.asarray(g) for g in geometry]
    out.append(f"geometry: {len(geo)} tables of {geo[0].size} "
               f"({min(float(g.min()) for g in geo):+.4f} to "
               f"{max(float(g.max()) for g in geo):+.4f})")
    logs, blend = density
    out.append(f"density: {len(logs)} log-tables by word length "
               f"({', '.join(str(np.asarray(t).shape) for t in logs)}), "
               f"blended at {float(blend):.4f}")
    return "\n".join(out)
