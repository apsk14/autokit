"""Runtime resource layer for evolved ASO scorers.

The raw `ctx` carries only literal dataset inputs (sequence, chemistry, target ids/coords,
the mRNA context sequence, conditions). DERIVED quantities — precomputed RNA folding,
duplex thermodynamics, off-target burden — are NOT in ctx; a program requests them here:

    import aso_resources as R
    s = R.structure(ctx)     # {'pre_mrna': {...}|None, 'mature_mrna': {...}|None} or None
    t = R.thermo(ctx)        # {'aso_mfe','aso_paired_frac','dGint'} or {}
    o = R.off_target(ctx)    # {'available',...} or {}
    g = R.region(ctx)        # {'exon_intron','utr_cds','dist_to_splice','rel_transcript_pos','substrate'} or {}

These are cheap LOOKUPS into a precomputed store keyed by (aso, target site) — the same
numbers OligoAI's pipeline produced, just fetched on request instead of pre-injected, so
the program chooses its own representation. Always handle a miss (None / {}). If you want a
DIFFERENT feature (e.g. fold a custom window), compute it yourself from ctx['rna_context']
with a library like ViennaRNA — but memoize, since score() is called on every ASO.

The engine calls load() once before scoring; programs never call it.
"""
import hashlib

_STORE: dict = {}


def load(store: dict, ctxs=None):
    """Install the resource store for this process (engine / probe / final_eval).

    `ctxs` is accepted and IGNORED here; aso_api.load uses it to build its
    content index, so one call line works for either module."""
    global _STORE
    _STORE = store


def resource_key(ctx: dict) -> str:
    """Stable key for a record's derived data, computable from raw ctx alone."""
    t = ctx.get("target") or {}
    if t.get("available"):
        parts = [ctx.get("aso", ""), str(t.get("transcript_id")), str(t.get("substrate")),
                 str(t.get("binding_in_pre_mrna")), str(t.get("binding_in_mature_mrna"))]
    else:
        parts = [ctx.get("aso", "")]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def _get(ctx):
    return _STORE.get(resource_key(ctx))


def has(ctx) -> bool:
    return resource_key(ctx) in _STORE


def structure(ctx):
    e = _get(ctx)
    return e.get("structure") if e else None


def thermo(ctx) -> dict:
    e = _get(ctx)
    return (e.get("thermo") or {}) if e else {}


def off_target(ctx) -> dict:
    e = _get(ctx)
    return (e.get("off_target") or {}) if e else {}


def region(ctx) -> dict:
    """Genomic-location annotation DERIVED by pure arithmetic from the coordinates already in
    ctx['target'] (binding site vs exon list vs CDS) — no store lookup, no external DB. Returns
    {} when target/coords are unavailable; individual fields are None when their inputs are missing.
      exon_intron        : 'exonic' | 'intronic' | 'splice_site'   (splice_site = straddles an exon boundary)
      utr_cds            : "5'UTR" | 'CDS' | "3'UTR"
      dist_to_splice     : nt from the nearest binding edge to the nearest exon boundary (int)
      rel_transcript_pos : 5'->3' fractional position of the binding site in the mature mRNA (0..1)
      substrate          : 'pre_mRNA' | 'mature_mRNA' | 'either'   (which RNA species holds the site)
    Always handle missing fields (any value may be None).
    """
    t = ctx.get("target") or {}
    if not t.get("available"):
        return {}
    out = {"exon_intron": None, "utr_cds": None, "dist_to_splice": None,
           "rel_transcript_pos": None, "substrate": t.get("substrate")}

    bp = t.get("binding_in_pre_mrna"); exons = t.get("exons_in_pre_mrna") or []
    if bp and bp[0] is not None and bp[1] is not None and exons:
        s, e = bp
        inside = any(x0 <= s and e <= x1 for x0, x1 in exons)
        overlaps = any(x0 < e and s < x1 for x0, x1 in exons)
        out["exon_intron"] = "exonic" if inside else ("splice_site" if overlaps else "intronic")
        bounds = [x for ex in exons for x in ex]
        out["dist_to_splice"] = min(min(abs(s - b), abs(e - b)) for b in bounds)

    bm = t.get("binding_in_mature_mrna"); cds = t.get("cds_in_mature_mrna")
    if bm and bm[0] is not None:
        if cds and cds[0] is not None and cds[1] is not None:
            s = bm[0]
            out["utr_cds"] = "5'UTR" if s < cds[0] else ("3'UTR" if s > cds[1] else "CDS")
        ml = t.get("mature_mrna_len")
        if ml:
            out["rel_transcript_pos"] = round(bm[0] / ml, 4)
    return out
