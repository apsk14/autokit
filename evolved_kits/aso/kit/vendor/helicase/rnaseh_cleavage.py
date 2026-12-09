"""RNase H1 cleavage-preference scorer -- Kielpinski 2017 (NAR 45:12932, PMC5728404).

Reimplements spaseq::scoreSequence / predictFC (GPL-3 R package, github.com/lkie/spaseq)
in Python against the frozen table kielpinski2017_RNASEH1_R4b_2nt_a.txt.

CONVENTIONS, all taken from the package's own docs -- do not "fix" these:
  * The table is keyed by the RNA (target) strand, written with T not U. spaseq's roxygen
    says so twice: "@param rnaSequence Sequence to be scored. Provide the RNA strand, but
    with T (not U)". So the sequence to score is the TARGET SITE = revcomp(ASO), never the ASO.
  * Row order is makeAllKmers(2) = sorted 16 dinucleotides AA,AC,AG,AT,CA,...,TT.
  * Columns 8:15 (1-based, inclusive) are the informative window -> 8 columns, kmer length 9,
    the paper's "9 nt wide dinucleotide model". Columns 1-5 are constrained to ~0.
  * Cleavage occurs after nucleotide 6 of the 9-nt window (spaseq info.txt passes 6).
  * SIGN: H-SPA sequences the UNCLEAVED molecules against an undigested control, so a
    well-cleaved sequence is DEPLETED. MORE NEGATIVE log2FC = MORE CLEAVABLE. (Confirmed by
    predictCleavages() taking min() to report "best cleavage".)
"""
import numpy as np

DINUCS = [a + b for a in "ACGT" for b in "ACGT"]        # == makeAllKmers(2), sorted
_IDX = {d: i for i, d in enumerate(DINUCS)}
_RC = str.maketrans("ACGT", "TGCA")
CLEAVAGE_SITE = 6                                        # after nt 6 of the 9-nt window


def load_table(path, col_lo=8, col_hi=15):
    """-> (16, col_hi-col_lo+1) matrix of log2FC, rows in DINUCS order."""
    lines = open(path).read().strip().split("\n")
    rows = {}
    for ln in lines[1:]:
        p = ln.split()
        rows[p[0].strip('"')] = [float(x) for x in p[1:]]
    missing = [d for d in DINUCS if d not in rows]
    if missing:
        raise ValueError("table missing dinucleotides: %s" % missing)
    M = np.array([rows[d] for d in DINUCS], dtype=float)
    return M[:, col_lo - 1:col_hi]


def normalizers(ncol, unit=2):
    """predictFC's overlap correction, derived exactly as the R does (not hardcoded).
    A nucleotide interior to the window is covered by `unit` kmers, the two end nucleotides
    by one -- so end columns get a larger weight."""
    kmer_len = ncol + unit - 1
    W = np.zeros((kmer_len - unit + 1, kmer_len))
    for w in range(W.shape[0]):
        W[w, w:w + unit] = 1
    cs = W.sum(axis=0)
    return np.array([float((1.0 / cs[i:i + unit]).sum() / unit) for i in range(ncol)])


def revcomp_dna(s):
    return s.upper().translate(_RC)[::-1]


def target_site_of(aso_dna):
    """The RNA target site an ASO hybridizes to, 5'->3', written with T (spaseq convention)."""
    return revcomp_dna(aso_dna)


def score_sequence(seq, M, norm):
    """-> array of len(seq); out[i] = log2FC cleavability of the bond 3' of seq[i].
    NaN where no window covers the bond (first CLEAVAGE_SITE-1 and last kmer-CLEAVAGE_SITE)."""
    seq = seq.upper()
    ncol = M.shape[1]
    kmer = ncol + 1
    out = np.full(len(seq), np.nan)
    if len(seq) < kmer:
        return out
    for p in range(len(seq) - kmer + 1):
        w = seq[p:p + kmer]
        s = 0.0
        ok = True
        for i in range(ncol):
            j = _IDX.get(w[i:i + 2])
            if j is None:                                 # non-ACGT -> leave this bond NaN
                ok = False
                break
            s += M[j, i] * norm[i]
        if ok:
            out[p + CLEAVAGE_SITE - 1] = s
    return out


def _selftest():
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else ".",
                     "")
    T = "/path/to/ribovolve/aso/priors/kielpinski2017_RNASEH1_R4b_2nt_a.txt"
    M15 = load_table(T, 1, 15)
    assert M15.shape == (16, 15), M15.shape
    # cols 1-5 are the constrained/uninformative positions, 6-15 carry the signal
    mag = np.abs(M15).mean(axis=0)
    assert mag[:5].max() < 0.015, mag[:5]
    assert mag[5:].min() > 0.03, mag[5:]

    M = load_table(T)
    assert M.shape == (16, 8), M.shape
    norm = normalizers(8, 2)
    assert np.allclose(norm, [0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75]), norm

    # a 9-mer's score is the normalizer-weighted sum of its 8 dinucleotide entries
    w = "ACGTACGTA"
    man = sum(M[_IDX[w[i:i + 2]], i] * norm[i] for i in range(8))
    out = score_sequence(w, M, norm)
    assert np.isfinite(out[CLEAVAGE_SITE - 1]) and abs(out[CLEAVAGE_SITE - 1] - man) < 1e-12

    # padding matches R: c(rep(NA, 5), values, rep(NA, 3))
    L = 20
    o = score_sequence("A" * L, M, norm)
    assert len(o) == L
    assert np.isnan(o[:CLEAVAGE_SITE - 1]).all()
    assert np.isnan(o[-(9 - CLEAVAGE_SITE):]).all()
    assert np.isfinite(o[CLEAVAGE_SITE - 1:L - (9 - CLEAVAGE_SITE)]).all()
    assert np.isfinite(o).sum() == L - 8

    # orientation helper
    assert target_site_of("GCAGATATTTCAATATACAG") == "CTGTATATTGAAATATCTGC"
    # non-ACGT is tolerated, not crashed on
    assert np.isnan(score_sequence("ACGTNCGTA", M, norm)).all()
    print("rnaseh selftest OK  (16x8 table, norm %s)" % np.round(norm, 3).tolist())


if __name__ == "__main__":
    _selftest()
