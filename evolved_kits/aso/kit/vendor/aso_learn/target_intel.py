"""Per-target preprocessing: align ASOs to genomic coords, classify region
(5'UTR / CDS-exon / 3'UTR / intron / splice junction), fold the target mRNA,
and cache everything so design-time GEPA has full target intelligence available.

Pipeline (per gene, run once, cached):
  1. Ensembl REST lookup: gene symbol → canonical transcript
  2. Fetch mature mRNA (cDNA) and pre-mRNA (genomic / unspliced)
  3. Get exon coordinates + UTR/CDS boundaries
  4. ViennaRNA fold of the mature mRNA -> dot-bracket
  5. For each ASO targeting this gene: align via revcomp search, classify region,
     extract local dot-bracket ±150 bp from the precomputed full fold

The cache is keyed by gene symbol; per-ASO annotations are keyed by (aso_seq, gene).
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from aso_learn.paths import CACHE_DIR
from typing import Optional

import requests

ENSEMBL_BASE = "https://rest.ensembl.org"
CACHE_PATH = CACHE_DIR / ".target_intel.pkl"


def _get(endpoint: str, params: dict | None = None, max_retries: int = 4) -> dict | None:
    """GET an Ensembl REST endpoint with rate-limit handling and basic retry."""
    headers = {"Content-Type": "application/json"}
    url = ENSEMBL_BASE + endpoint
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, params=params or {}, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:  # rate limited
                wait = float(r.headers.get("Retry-After", "1"))
                time.sleep(wait + 0.1)
                continue
            if r.status_code in (502, 503, 504):  # transient server error
                time.sleep(2 * (attempt + 1))
                continue
            return None  # 404 / other → caller decides
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def fetch_gene_info(symbol: str) -> dict | None:
    """Resolve gene symbol → canonical transcript metadata.

    Returns dict with: gene_id, transcript_id, chrom, strand, txn_start, txn_end,
    exons (list of (start, end) in transcript-relative coords for the mature mRNA),
    cds_start_tx, cds_end_tx (5'UTR ends at cds_start_tx; 3'UTR starts at cds_end_tx).
    """
    lookup = _get(f"/lookup/symbol/human/{symbol}", {"expand": 1})
    if not lookup or "Transcript" not in lookup:
        return None
    # Pick canonical (or longest CDS as fallback)
    canonical_id = lookup.get("canonical_transcript")
    if canonical_id and "." in canonical_id:
        canonical_id = canonical_id.split(".")[0]
    txns = lookup["Transcript"]
    canonical = None
    for t in txns:
        if t.get("id") == canonical_id or t.get("is_canonical") == 1:
            canonical = t
            break
    if canonical is None:
        # fallback: longest CDS
        canonical = max(txns, key=lambda t: (t.get("Translation", {}) or {}).get("length", 0))

    tid = canonical["id"]
    chrom = canonical.get("seq_region_name")
    strand = canonical.get("strand", 1)
    txn_start = canonical.get("start")
    txn_end = canonical.get("end")

    # Get full transcript info with exons + translation (UTR boundaries)
    full = _get(f"/lookup/id/{tid}", {"expand": 1, "utr": 1})
    if not full:
        return None

    exons_genomic = [(e["start"], e["end"]) for e in full.get("Exon", [])]
    translation = full.get("Translation") or {}
    cds_start_genomic = translation.get("start")
    cds_end_genomic = translation.get("end")

    return {
        "gene_symbol": symbol,
        "gene_id": lookup.get("id"),
        "transcript_id": tid,
        "chrom": chrom,
        "strand": strand,
        "txn_start_genomic": txn_start,
        "txn_end_genomic": txn_end,
        "exons_genomic": exons_genomic,           # in genomic coords (1-based)
        "cds_start_genomic": cds_start_genomic,
        "cds_end_genomic": cds_end_genomic,
        "biotype": canonical.get("biotype"),
    }


def fetch_sequence(transcript_id: str, seq_type: str) -> str | None:
    """Fetch transcript sequence. seq_type:
      'cdna'    -> mature mRNA (introns removed)
      'genomic' -> pre-mRNA (with introns)
      'cds'     -> coding sequence only
      'utr5' / 'utr3' (use 'cdna' and slice instead)
    """
    res = _get(f"/sequence/id/{transcript_id}", {"type": seq_type})
    if not res:
        return None
    return res.get("seq")


def fold_mrna(mrna: str, max_len: int = 8000) -> str | None:
    """ViennaRNA MFE fold of a mature mRNA. Returns dot-bracket string of same length.
    For very long transcripts (>max_len), use sliding windows (not implemented yet —
    returns None and caller decides whether to skip or use LinearFold)."""
    if not mrna:
        return None
    if len(mrna) > max_len:
        return None  # caller fallback
    import RNA
    fc = RNA.fold_compound(mrna.replace("T", "U"))
    structure, _mfe = fc.mfe()
    return structure


def align_aso_to_premrna(aso_5to3: str, pre_mrna: str) -> Optional[tuple[int, int]]:
    """Locate the ASO's reverse-complement in the pre-mRNA. Returns (start, end_exclusive)
    in pre-mRNA coords. Returns None if not found.

    ASOs are antisense, so revcomp(aso) is the substring of the target RNA they bind.
    """
    comp = str.maketrans("ACGUTacgut", "UGCAAugcaa")
    rc = aso_5to3.upper().replace("T", "U").translate(comp)[::-1]
    seq = pre_mrna.upper().replace("T", "U")
    idx = seq.find(rc)
    if idx < 0:
        return None
    return (idx, idx + len(rc))


def classify_region(
    position_in_premrna: int,
    pre_mrna_len: int,
    exons_in_premrna: list[tuple[int, int]],  # (start_in_premrna, end_in_premrna), 0-based
    cds_start_in_mature: int | None,           # CDS start in MATURE mRNA coords (0-based)
    cds_end_in_mature: int | None,
) -> str:
    """Classify a position in the pre-mRNA. exons_in_premrna gives intervals (0-based,
    end-exclusive) within the pre-mRNA that are exonic. cds_*_in_mature gives the CDS
    boundaries in mature-mRNA coordinates; we'll convert to pre-mRNA coords using exons."""
    in_exon = False
    overlapping_exon_idx = None
    for i, (es, ee) in enumerate(exons_in_premrna):
        if es <= position_in_premrna < ee:
            in_exon = True
            overlapping_exon_idx = i
            break
    if not in_exon:
        return "intron"
    # Within an exon — figure out UTR vs CDS by converting position to mature-mRNA coords
    mature_pos = 0
    for i, (es, ee) in enumerate(exons_in_premrna):
        if i < overlapping_exon_idx:
            mature_pos += (ee - es)
        else:
            mature_pos += (position_in_premrna - es)
            break
    if cds_start_in_mature is None or cds_end_in_mature is None:
        return "exon"  # non-coding transcript
    if mature_pos < cds_start_in_mature:
        return "5UTR"
    if mature_pos >= cds_end_in_mature:
        return "3UTR"
    return "CDS_exon"


def detect_splice_junction(
    aso_position: tuple[int, int],
    exons_in_premrna: list[tuple[int, int]],
    margin: int = 0,
) -> bool:
    """Returns True if the ASO binding window crosses an exon-intron boundary."""
    start, end = aso_position
    for (es, ee) in exons_in_premrna:
        if start < es < end or start < ee < end:
            return True
    return False


def build_premrna_exon_intervals(gene_info: dict, pre_mrna_seq: str) -> list[tuple[int, int]] | None:
    """Convert genomic exon coords → pre-mRNA-relative coords (0-based, end-exclusive)."""
    exons = gene_info["exons_genomic"]
    txn_start = gene_info["txn_start_genomic"]
    txn_end = gene_info["txn_end_genomic"]
    strand = gene_info.get("strand", 1)
    if strand == 1:
        # exon start/end are genomic; pre-mRNA[0] corresponds to txn_start
        return [(es - txn_start, ee - txn_start + 1) for (es, ee) in exons]
    else:
        # negative strand — pre-mRNA[0] corresponds to txn_end (in genomic), reading 3'->5'
        # exon (es, ee) on minus strand maps to (txn_end - ee, txn_end - es + 1)
        return [(txn_end - ee, txn_end - es + 1) for (es, ee) in exons]


def cds_in_mature_coords(gene_info: dict, exons_in_premrna: list[tuple[int, int]]) -> tuple[int | None, int | None]:
    """Convert genomic CDS start/end → mature-mRNA coords (0-based)."""
    cds_s = gene_info.get("cds_start_genomic")
    cds_e = gene_info.get("cds_end_genomic")
    if cds_s is None or cds_e is None:
        return (None, None)
    strand = gene_info.get("strand", 1)
    txn_start = gene_info["txn_start_genomic"]
    txn_end = gene_info["txn_end_genomic"]
    if strand == 1:
        cds_s_premrna = cds_s - txn_start
        cds_e_premrna = cds_e - txn_start + 1
    else:
        cds_s_premrna = txn_end - cds_e
        cds_e_premrna = txn_end - cds_s + 1

    # cumulative exon length to convert pre-mRNA position → mature position
    def premrna_to_mature(pos):
        m = 0
        for (es, ee) in exons_in_premrna:
            if pos < es:
                return None  # in intron
            if es <= pos < ee:
                return m + (pos - es)
            m += (ee - es)
        return None

    return (premrna_to_mature(cds_s_premrna), premrna_to_mature(cds_e_premrna))


def build_target_intel(gene_symbol: str) -> dict | None:
    """Full per-gene preprocessing. Returns a dict with all the cached info."""
    info = fetch_gene_info(gene_symbol)
    if not info:
        return None
    tid = info["transcript_id"]
    cdna = fetch_sequence(tid, "cdna")
    genomic = fetch_sequence(tid, "genomic")
    if cdna is None or genomic is None:
        return None

    exons_premrna = build_premrna_exon_intervals(info, genomic)
    cds_s_mat, cds_e_mat = cds_in_mature_coords(info, exons_premrna) if exons_premrna else (None, None)

    dot_bracket_mature = fold_mrna(cdna)  # None if too long

    return {
        **info,
        "mature_mrna": cdna,
        "pre_mrna": genomic,
        "mature_len": len(cdna),
        "pre_mrna_len": len(genomic),
        "exons_in_premrna": exons_premrna,
        "cds_start_in_mature": cds_s_mat,
        "cds_end_in_mature": cds_e_mat,
        "dot_bracket_mature": dot_bracket_mature,
    }


def cds_in_premrna_coords(gene_info: dict) -> tuple[int | None, int | None]:
    """CDS span in PRE-MRNA frame (0-based, end-exclusive)."""
    cds_s = gene_info.get("cds_start_genomic")
    cds_e = gene_info.get("cds_end_genomic")
    if cds_s is None or cds_e is None:
        return (None, None)
    strand = gene_info.get("strand", 1)
    txn_start = gene_info["txn_start_genomic"]
    txn_end = gene_info["txn_end_genomic"]
    if strand == 1:
        return (cds_s - txn_start, cds_e - txn_start + 1)
    else:
        return (txn_end - cds_e, txn_end - cds_s + 1)


def compute_window_with_pf(full_seq: str, position: tuple[int, int], flank: int = 150) -> dict:
    """Compute a local structure window via the ViennaRNA partition function.

    Returns dict with:
      window_in_frame:          (lo, hi) — coords of window in the substrate sequence
      seq:                      RNA window sequence (window length = end-start+2*flank, capped)
      per_base_unpaired_prob:   list of P(i unpaired) across ensemble, length == len(seq)
      per_base_entropy:         list of Shannon entropy across states per position
      dot_bracket_mfe:          MFE dot-bracket (human-readable)
    """
    import RNA
    import math
    start, end = position
    lo = max(0, start - flank)
    hi = min(len(full_seq), end + flank)
    seq = full_seq[lo:hi].upper().replace("T", "U")
    n = len(seq)
    if n == 0:
        return {"window_in_frame": (lo, hi), "seq": "",
                "per_base_unpaired_prob": [], "per_base_entropy": [], "dot_bracket_mfe": ""}

    fc = RNA.fold_compound(seq)
    dot_bracket, _mfe = fc.mfe()
    fc.pf()
    bpp = fc.bpp()  # 1-indexed, upper-triangular: bpp[i][j] = P(pair (i,j)) for 1<=i<j<=n

    unpaired_probs = []
    entropies = []
    for i in range(1, n + 1):
        paired_with = []
        for j in range(1, n + 1):
            if i == j:
                continue
            ii, jj = min(i, j), max(i, j)
            try:
                p = bpp[ii][jj]
            except (IndexError, KeyError):
                p = 0.0
            if p > 0:
                paired_with.append(float(p))
        p_unp = max(0.0, min(1.0, 1.0 - sum(paired_with)))
        # Shannon entropy across {unpaired, paired-with-j1, paired-with-j2, ...}
        h = 0.0
        for p in [p_unp, *paired_with]:
            if p > 1e-12:
                h -= p * math.log(p)
        unpaired_probs.append(round(p_unp, 4))
        entropies.append(round(h, 4))

    return {
        "window_in_frame":        (lo, hi),
        "seq":                    seq,
        "per_base_unpaired_prob": unpaired_probs,
        "per_base_entropy":       entropies,
        "dot_bracket_mfe":        dot_bracket,
    }


def annotate_aso_v2(aso_5to3: str, intel: dict, struct_window: int = 150) -> dict | None:
    """v2 annotation: dual alignment to pre-mRNA + mature mRNA, substrate inference,
    partition-function folds with per-base unpaired-prob + per-base entropy.

    Returns None if the ASO aligns to neither substrate; otherwise a dict matching the
    v6 ctx["target"] / ctx["structure_window"] schema (minus the gene-level fields, which
    the caller fills in)."""
    pre_mrna = intel.get("pre_mrna", "")
    mature_mrna = intel.get("mature_mrna", "")
    pre_pos = align_aso_to_premrna(aso_5to3, pre_mrna) if pre_mrna else None
    mature_pos = align_aso_to_premrna(aso_5to3, mature_mrna) if mature_mrna else None

    if pre_pos is None and mature_pos is None:
        return None

    if pre_pos is not None and mature_pos is None:
        substrate = "pre_mRNA"
    elif pre_pos is None and mature_pos is not None:
        substrate = "mature_mRNA"
    else:
        substrate = "either"

    out: dict = {
        "substrate":              substrate,
        "binding_in_pre_mrna":    pre_pos,
        "binding_in_mature_mrna": mature_pos,
        "region":                 None,
        "pre_mrna_window":        None,
        "mature_mrna_window":     None,
    }

    if pre_pos is not None:
        exons_premrna = intel.get("exons_in_premrna") or []
        region = classify_region(
            pre_pos[0], intel.get("pre_mrna_len", len(pre_mrna)), exons_premrna,
            intel.get("cds_start_in_mature"), intel.get("cds_end_in_mature"),
        )
        if detect_splice_junction(pre_pos, exons_premrna):
            region = "splice_junction"
        out["region"] = region
        out["pre_mrna_window"] = compute_window_with_pf(pre_mrna, pre_pos, struct_window)
    else:
        # mature-only → ASO is on a post-splice junction
        out["region"] = "exon_exon_junction"

    if mature_pos is not None:
        out["mature_mrna_window"] = compute_window_with_pf(mature_mrna, mature_pos, struct_window)

    return out


def annotate_aso(aso_5to3: str, intel: dict, struct_window: int = 150) -> dict | None:
    """LEGACY (v1) annotation — pre-mRNA only, MFE-only, single dot-bracket window."""
    pos = align_aso_to_premrna(aso_5to3, intel["pre_mrna"])
    if pos is None:
        return None
    start, end = pos
    region = classify_region(
        start, intel["pre_mrna_len"], intel["exons_in_premrna"],
        intel["cds_start_in_mature"], intel["cds_end_in_mature"],
    )
    on_junction = detect_splice_junction(pos, intel["exons_in_premrna"])
    if on_junction:
        region = "splice_junction"

    # Local dot-bracket window from pre-mRNA fold isn't available; we fold a ±struct_window
    # slice on demand. (Folding full pre-mRNA isn't reliable for long transcripts.)
    flank = struct_window
    lo, hi = max(0, start - flank), min(intel["pre_mrna_len"], end + flank)
    window_seq = intel["pre_mrna"][lo:hi].upper().replace("T", "U")
    import RNA
    fc = RNA.fold_compound(window_seq)
    window_db, _ = fc.mfe()
    rel_start = start - lo  # ASO start within the windowed sequence
    rel_end = end - lo
    site_unpaired_frac = (
        sum(1 for c in window_db[rel_start:rel_end] if c == ".") / max(1, rel_end - rel_start)
    )

    return {
        "target_position": pos,
        "region": region,
        "on_splice_junction": on_junction,
        "exon_index_in_premrna": next(
            (i for i, (es, ee) in enumerate(intel["exons_in_premrna"]) if es <= start < ee),
            None,
        ),
        "dot_bracket_window": window_db,
        "window_seq": window_seq,
        "window_start": lo,
        "window_end": hi,
        "site_unpaired_frac_300bp": round(site_unpaired_frac, 4),
    }


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return pickle.load(open(CACHE_PATH, "rb"))
    return {"genes": {}, "asos": {}}


def save_cache(cache: dict):
    pickle.dump(cache, open(CACHE_PATH, "wb"))
