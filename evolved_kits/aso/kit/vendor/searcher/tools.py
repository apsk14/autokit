"""Browsing tools over the Transcript. These are CHEAP and un-budgeted -- the agent uses them to
navigate the 486k transcript without ever putting the bulk sequence in context. Each returns a
small, targeted result (coordinates, a short slice, per-span features, or a coarse map). The
expensive per-ASO evaluation (surrogate score + structure fold + off-target BLAST) is a SEPARATE,
budgeted tool (score_candidate, built on the feature pipeline).
"""
import re

import numpy as np

_IUPAC = {"A": "A", "C": "C", "G": "G", "U": "U", "T": "U",
          "R": "[AG]", "Y": "[CU]", "S": "[GC]", "W": "[AU]", "K": "[GU]", "M": "[AC]",
          "B": "[CGU]", "D": "[AGU]", "H": "[ACU]", "V": "[ACG]", "N": "[ACGU]"}


def _to_regex(pattern):
    """IUPAC motif -> regex. If it already looks like a regex (has [](){}|.*+), use as-is."""
    if any(ch in pattern for ch in "[]().|*+?{}"):
        return pattern.upper().replace("T", "U")
    return "".join(_IUPAC.get(ch, ch) for ch in pattern.upper())


def _gc(s):
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _au(s):
    return (s.count("A") + s.count("U")) / max(1, len(s))


def _max_homopolymer(s):
    best = run = 1
    for i in range(1, len(s)):
        run = run + 1 if s[i] == s[i - 1] else 1
        best = max(best, run)
    return best


def find_motif(t, pattern, max_hits=40):
    """Grep the pre-mRNA for a motif (IUPAC or regex), overlapping. Returns hit count, a per-region
    breakdown, and a capped sample of positions spread across the transcript (with their ASO)."""
    rgx = _to_regex(pattern)
    hits = [m.start() for m in re.finditer(f"(?={rgx})", t.pre)]
    n = len(hits)
    from collections import Counter
    reg = Counter(t.region(h) for h in hits[:5000])
    if n > max_hits:
        idx = np.linspace(0, n - 1, max_hits).astype(int)
        shown = [hits[i] for i in idx]
    else:
        shown = hits
    return {"pattern": pattern, "regex": rgx, "n_hits": n,
            "region_counts": dict(reg),
            "positions": [{"pos": int(h), "region": t.region(h), "aso": t.aso(h)} for h in shown]}


def region_features(t, start, end, step=1, max_rows=400):
    """Per-position cheap features over a SMALL span (region, GC, splice distance, an AU-based
    accessibility proxy, max homopolymer run). Capped; increase `step` to cover a wider span."""
    end = min(end, start + max_rows * step)
    rows = []
    for p in range(max(0, start), min(end, t.n_positions()), step):
        site = t.site(p)
        rows.append({"pos": int(p), "region": t.region(p), "gc": round(_gc(site), 2),
                     "dist_splice": t.dist_to_splice(p),
                     "au_access_proxy": round(_au(t.window(p, half=30)), 2),
                     "max_homopolymer": _max_homopolymer(site)})
    return rows


def subsequence(t, start, end):
    """A short slice of the pre-mRNA (capped at 500 nt)."""
    end = min(end, start + 500)
    return {"start": int(start), "end": int(end), "seq": t.pre[start:end]}


def overview(t):
    """Coarse map the agent gets up front: per exon/intron segment with region label, span, GC.
    Small (a few dozen rows), gives the landscape without any bulk sequence."""
    segs = []
    prev_end = 0
    for i, (a, b) in enumerate(t.exons):
        if a > prev_end:
            segs.append(("intron", prev_end, a))
        segs.append(("exon", a, b))
        prev_end = b
    if prev_end < len(t.pre):
        segs.append(("intron", prev_end, len(t.pre)))
    rows = []
    for kind, a, b in segs:
        sub = t.pre[a:b]
        reg = t.region(a) if kind == "exon" else "intron"
        rows.append({"kind": kind, "region": reg, "start": int(a), "end": int(b),
                     "len": int(b - a), "gc": round(_gc(sub), 2)})
    return {"gene": t.gene, "transcript_id": t.transcript_id, "pre_mrna_len": len(t.pre),
            "aso_len": t.aso_len, "cds_mature": list(t.cds_mature), "segments": rows}


if __name__ == "__main__":
    import os
    from transcript import Transcript
    t = Transcript.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "psd3"))
    print("=== overview (first 6 segments) ===")
    ov = overview(t)
    for r in ov["segments"][:6]:
        print("  ", r)
    print("=== find_motif GGGG (quadruplex-ish, often avoid) ===")
    m = find_motif(t, "GGGG")
    print("  n_hits:", m["n_hits"], "| region_counts:", m["region_counts"])
    print("  first 2 positions:", m["positions"][:2])
    print("=== region_features around a measured CDS site (212381) ===")
    for r in region_features(t, 212375, 212385):
        print("  ", r)
