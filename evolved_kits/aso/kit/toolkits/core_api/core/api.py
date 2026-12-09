"""The ASO domain toolkit — `import core.api as A`.

Everything here is a lookup into precomputed data, a call to an external biophysics program,
or generic arithmetic. Nothing in it has been fitted to knockdown measurements, and nothing
here predicts knockdown. Several calls measure overlapping quantities with different models;
none is privileged, and choosing among them is the program's job.

Four layers, cheapest first:

  1. in-process memo                       ~0 ms
  2. the run's precomputed store           ~0 ms   (installed by load(); covers the dataset)
  3. the tool cache on disk                ~0.04 ms (content-addressed, shared across procs)
  4. a live tool call                      24-200 ms (cold; whatever is not cached yet)

A call that a dataset ASO already has an answer for never reaches layer 4. A call on a
sequence or window you invented pays cold cost once and is cached from then on.

Every function returns `{}` / `None` on a miss rather than raising. Handle that.
"""
from __future__ import annotations

import functools
import json
import os
import sys

# --- paths and environment --------------------------------------------------
# The external tools live in their own environments under LASO_TOOLS_HOME, and RNAup /
# RNAduplex / blastn come off the laso_centralia bin. Set here as well as in helix.toml so
# the toolkit works whichever way the evaluator was launched.
_TOOLS_HOME = os.environ.setdefault("LASO_TOOLS_HOME", "/path/to/ribovolve/aso/tool_home")
_BIN = "/path/to/envs/laso_centralia/bin"
if _BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{os.environ.get('PATH', '')}:{_BIN}".strip(":")

_ASSETS = os.environ.get("ASO_ASSETS", "/path/to/LASO/aso_tfbind/assets")
_REGISTRY_PATH = os.environ.get(
    "ASO_TOOLS_PKG", "/path/to/ribovolve/aso/toolkits")
if _REGISTRY_PATH not in sys.path:
    sys.path.insert(0, _REGISTRY_PATH)

_LASO = os.environ.get("LASO_ROOT", "/path/to/LASO")
for _p in (_LASO, os.path.join(_LASO, "helicase")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aso_api as _A          # noqa: E402  the record-keyed precompute + generic biophysics

# Tools that are admissible here. Deliberately absent: any program that predicts knockdown or
# ships curated oligo datasets (oligoformer, oligogym) -- those would be solving the task
# rather than describing the molecule, and one of them carries leakage risk against our own
# held-out genes. risearch2 has no adapter.
_TOOL_IDS = ("rnaduplex", "rnaup", "intarna", "oligoscreen", "linearpartition",
             "offtarget_blast", "transcript_coords")

#: Measured per-call cost on this box, 320-nt target window: (cold ms, warm-cache ms).
COSTS = {
    "duplex_dg": (0.0, 0.0), "thermo": (0.0, 0.0), "self_structure": (0.0, 0.0),
    "window": (0.0, 0.0), "unpaired": (0.0, 0.0), "accessibility": (0.0, 0.0),
    "region": (0.0, 0.0), "off_target": (0.0, 0.0), "off_target_hits": (0.0, 0.0),
    "rnaseh": (0.0, 0.0), "cleavability": (0.0, 0.0),
    "fold": (15.0, 0.04), "rnaduplex": (24.0, 0.04), "oligoscreen": (41.0, 0.04),
    "intarna": (70.0, 0.04), "rnaup": (194.0, 0.04), "linearpartition": (120.0, 0.04),
    "offtarget_blast": (2000.0, 0.04),
    "transcript": (1.0, 0.0), "conservation": (0.5, 0.0), "variation": (0.5, 0.0),
}

_MEMO: dict = {}
_WIN: dict = {}          # (aso, gene, frame) -> window sequence, built by load()
_SUITE = {"s": None}


# =========================================================== setup

def load(store: dict, ctxs=None) -> None:
    """Install the run's precomputed store. Called by the evaluator, not by your program."""
    _A.load(store, ctxs=ctxs)
    _MEMO.clear()
    _WIN.clear()
    for ctx in (ctxs or []):
        aso = _rna(ctx.get("aso", ""))
        gene = _gene_of(ctx.get("target"))
        rc = ctx.get("rna_context") or {}
        for fr in ("pre_mrna", "mature_mrna"):
            if rc.get(fr):
                _WIN.setdefault((aso, gene, fr), rc[fr])


def _suite():
    if _SUITE["s"] is None:
        from tools.core.suite import ToolSuite
        _SUITE["s"] = ToolSuite.select(tools=_TOOL_IDS, build_if_missing=False,
                                       allow_unavailable=True, echo=False)
    return _SUITE["s"]


def _call(tool_id: str, **inputs):
    """One external tool call, cached. `{}` if the tool is unavailable or errors."""
    k = (tool_id, tuple(sorted((str(a), str(b)) for a, b in inputs.items())))
    if k in _MEMO:
        return _MEMO[k]
    try:
        out = _suite().call(tool_id, **inputs) or {}
    except Exception:
        out = {}
    _MEMO[k] = out
    return out


# =========================================================== helpers

def _rna(s) -> str:
    return str(s or "").upper().replace("T", "U")


def _dna(s) -> str:
    return str(s or "").upper().replace("U", "T")


def _gene_of(target) -> str:
    t = target or {}
    return str(t.get("gene") or t.get("gene_symbol") or "").upper()


def revcomp(seq: str, rna: bool = False) -> str:
    """Reverse complement. `rna=True` spells it with U."""
    comp = {"A": "U" if rna else "T", "C": "G", "G": "C",
            "T": "A", "U": "A", "N": "N"}
    return "".join(comp.get(c, "N") for c in str(seq).upper()[::-1])


def target_site(aso: str) -> str:
    """The RNA site an ASO binds: its reverse complement, DNA spelling."""
    return _A.target_site_of(aso)


def _frame(target, frame=None) -> str:
    if frame:
        return frame
    sub = str((target or {}).get("substrate") or "").lower()
    return "pre_mrna" if sub.startswith("pre") else "mature_mrna"


def _coords(target, frame):
    t = target or {}
    key = "binding_in_pre_mrna" if frame == "pre_mrna" else "binding_in_mature_mrna"
    c = t.get(key)
    if isinstance(c, (list, tuple)) and len(c) >= 2 and c[0] is not None:
        return int(c[0]), int(c[1])
    return None


# =========================================================== the molecule

def thermo(aso, sugars=None, backbone=None) -> dict:
    """Chemistry-aware nearest-neighbour thermodynamics for any ASO, measured or invented.

      dGint           ASO:target hybrid duplex dG37, kcal/mol (more negative = tighter).
                      Sugimoto DNA:RNA + Kierzek 2'-OMe + Wang PS increment. Computed on the
                      perfect complement, so it is a property of the molecule, not the site.
      aso_mfe         the ASO's own fold MFE -- self-structure competes with target binding
      aso_paired_frac fraction of ASO bases paired in that fold
    """
    if _TOX_THERMO:
        v = _TOX_THERMO.get((_dna(aso), tuple(sugars or ()), tuple(backbone or ())))
        if v is not None:
            return dict(v)
    return _A.thermo_of(aso, sugars, backbone) or {}


def duplex_dg(aso, sugars=None, backbone=None):
    """`thermo()['dGint']` alone, or None."""
    return _A.duplex_dg(aso, sugars, backbone)


def self_structure(aso, sugars=None, backbone=None) -> dict:
    """`aso_mfe` and `aso_paired_frac` alone."""
    t = thermo(aso, sugars, backbone)
    return {k: t[k] for k in ("aso_mfe", "aso_paired_frac") if k in t}


def oligoscreen(aso) -> dict:
    """RNAstructure's four thermodynamic terms for one oligo, none of them available above.

      dg_duplex        the oligo against its perfect complement (DNA parameters)
      dg_bimolecular   SELF-DIMER: two copies of the oligo binding each other
      dg_unimolecular  the oligo folding back on itself
      dg_2bp_5p        stability of the terminal two base pairs, 5' end
      dg_2bp_3p        ... and 3' end. Terminal stability drives nuclease resistance.
    """
    out = _call("oligoscreen", sequence=_dna(aso))
    rows = out.get("rows") or []
    return dict(rows[0]) if rows else {}


# =========================================================== the site

def window(aso, target, frame=None):
    """The RNA sequence of the +-150 nt window around this ASO's binding site, or None.

    This is the local neighbourhood the site sits in. Hand it to `fold`, `accessibility`,
    `rnaup`, `intarna` or `linearpartition`, or slice it yourself.
    """
    return _WIN.get((_rna(aso), _gene_of(target), _frame(target, frame)))


def fold(rna_seq) -> dict:
    """Partition-function fold of any RNA window.

      per_base_unpaired_prob   ensemble P(unpaired) per base -- how reachable each base is
      per_base_entropy         positional entropy
      dot_bracket_mfe          the single MFE structure, for reference
    """
    return _A.fold_window(rna_seq) or {}


def unpaired(aso, target, frame=None):
    """P(unpaired) along this ASO's own binding site: a list as long as the ASO, or None."""
    fr = _frame(target, frame)
    w, c = window(aso, target, fr), _coords(target, fr)
    if not w:
        return None
    f = fold(w)
    pu = f.get("per_base_unpaired_prob")
    if pu is None:
        return None
    # the window is centred on the site, so the site is the middle len(aso) bases
    n = len(str(aso))
    lo = max(0, (len(pu) - n) // 2)
    return list(pu[lo:lo + n])


def accessibility(aso, target, frame=None, flank: int = 0):
    """Mean P(unpaired) over the binding site, optionally widened by `flank` bases."""
    fr = _frame(target, frame)
    w = window(aso, target, fr)
    if not w:
        return None
    n = len(str(aso))
    lo = max(0, (len(w) - n) // 2 - flank)
    hi = min(len(w), lo + n + 2 * flank)
    return _A.accessibility(w, lo, hi)


def region(aso=None, target=None) -> dict:
    """Where the site sits, as arithmetic on the coordinates you were given.

      exon_intron, utr_cds, dist_to_splice, rel_transcript_pos, substrate
    """
    t = dict(target or {})
    if not t:
        return {}
    t.setdefault("available", True)
    return _A.region({"aso": aso or "", "target": t}) or {}


def transcript(gene, frame="pre_mrna"):
    """The FULL-LENGTH transcript for a gene, not just the local window.

    `frame` is "pre_mrna" (introns present; median ~35 kb, up to ~580 kb) or "mature_mrna".
    Returns the sequence, or None for a gene with no asset. Also available: `transcript_meta`.
    """
    d = _asset("transcripts", gene)
    return (d or {}).get(frame)


def transcript_meta(gene) -> dict:
    """Coordinates for a gene's transcript: chrom, strand, exons, CDS, lengths."""
    d = _asset("transcripts", gene) or {}
    return {k: v for k, v in d.items() if k not in ("pre_mrna", "mature_mrna")}


def linearpartition(rna_seq) -> dict:
    """Per-base unpaired probability over a WHOLE transcript, which `fold` cannot do.

      unpaired_probability   one value per base
    Linear-time, so a 35 kb pre-mRNA is tractable; it is still the most expensive call here.
    """
    return _call("linearpartition", sequence=_rna(rna_seq))


# =========================================================== binding, several models

def rnaduplex(aso, rna, sugars=None, backbone=None) -> dict:
    """ViennaRNA RNAduplex: the best duplex between two sequences, mismatches allowed.

    Unlike `duplex_dg` this is not restricted to the perfect complement, so it answers
    "how well would this ASO bind THIS window" -- including a shifted or imperfect site.
    It uses RNA:RNA parameters and knows nothing about sugar chemistry.

      dg, structure, query_start/_end, target_start/_end
    """
    return _call("rnaduplex", query=_rna(aso), target=_rna(rna))


def rnaup(aso, rna) -> dict:
    """ViennaRNA RNAup: binding energy SPLIT into pairing and the cost of opening the site.

      dGint   the pairing (hybridization) term
      dGu_l   the cost of opening the target site         <- the site-dependent part
      dGu_s   the cost of opening the ASO's own structure
      total_energy = dGint + dGu_l + dGu_s
    The most expensive of the duplex models and the only one that separates the two effects.
    """
    return _call("rnaup", query=_rna(aso), target=_rna(rna))


def intarna(aso, rna) -> dict:
    """IntaRNA: hybridization charged for opening BOTH strands, seed-aware.

      dg_total, dg_hybrid, dg_opening_target, dg_opening_query
    A different accounting of the same physics as `rnaup`; they do not have to agree.
    """
    return _call("intarna", query=_rna(aso), target=_rna(rna))


# =========================================================== the enzyme

def rnaseh(aso, sugars=None) -> dict:
    """RNase H1's measured sequence preference over this ASO's cleavable gap.

    From H-SPA on 4-nt-gap substrates (Kielpinski 2017, NAR 45:12932): a biophysical
    property of the enzyme measured on synthetic substrates, not ASO efficacy data.

      gap_mean, gap_best, gap_n_hot, n_gap_bonds   over the DNA gap only
      wing_mean                                    the same quantity over the wings

    Sign: the assay sequences the molecules that were NOT cut, so a well-cut site is
    depleted and a real effect is a NEGATIVE correlation with inhibition. The enzyme cannot
    cut opposite MOE/cEt wings, so `wing_mean` is a negative control rather than a feature:
    if it predicts as well as `gap_mean`, what you found is composition. Pass `sugars` or the
    gap cannot be located.
    """
    return _A.rnaseh_site_score(aso, sugars) or {}



def linkage_regions(sugars, backbone=None) -> dict:
    """Which internucleotide linkages sit in the DNA gap, the wings, or the junction.

    A gapmer has n nucleotides and n-1 linkages; linkage i joins nucleotides i and i+1.
    The gap is the stretch of DNA sugars; the wings are the modified residues flanking it. A
    linkage spanning the boundary between them belongs to neither.

      gap, wings, junction    lists of linkage indices
      n_gap, n_wings          counts
      gap_span                (first, last) nucleotide index of the DNA gap, or None

    With `backbone` given, the same split is also returned as occupancy fractions:

      gap_ps_frac, wings_ps_frac, junction_ps_frac, ps_frac, n_ps

    This is arithmetic on the chemistry you were handed -- no measurement, no fitted
    quantity, and it says nothing about which region matters or in which direction. It exists
    because an aggregate over all linkages cannot distinguish the regions; whether the
    distinction carries signal, and in which direction, is yours to find out.
    """
    sug = list(sugars or [])
    n = len(sug)
    if n < 2:
        return {}
    w5 = 0
    while w5 < n and sug[w5] != "DNA":
        w5 += 1
    w3 = 0
    while w3 < n and sug[n - 1 - w3] != "DNA":
        w3 += 1
    glo, ghi = w5, n - w3 - 1               # DNA gap spans nucleotides [glo, ghi]
    gap, wings, junction = [], [], []
    for i in range(n - 1):
        if glo <= i and i + 1 <= ghi:
            gap.append(i)
        elif (i + 1) < glo or i > ghi:
            wings.append(i)
        else:
            junction.append(i)
    out = {"gap": gap, "wings": wings, "junction": junction,
           "n_gap": len(gap), "n_wings": len(wings),
           "gap_span": (glo, ghi) if glo <= ghi else None}
    bb = list(backbone or [])
    if len(bb) == n - 1:
        frac = lambda idx: (sum(1 for i in idx if bb[i] == "PS") / len(idx)) if idx else None
        out.update({"gap_ps_frac": frac(gap), "wings_ps_frac": frac(wings),
                    "junction_ps_frac": frac(junction),
                    "ps_frac": sum(1 for x in bb if x == "PS") / len(bb),
                    "n_ps": sum(1 for x in bb if x == "PS")})
    return out


def cleavability(rna_seq):
    """Per-bond cleavage preference along any RNA site. Keyed by the RNA strand: pass
    `target_site(aso)`, never the ASO itself."""
    return _A.rnaseh_cleavability(rna_seq)


def scan_sites(transcript_seq, length=20, layout=(5, 10, 5)):
    """Rank every candidate site on a transcript by cleavage preference. Design-time."""
    return _A.scan_rnaseh_sites(transcript_seq, length, layout)


# =========================================================== off-target

def off_target(aso, gene=None) -> dict:
    """Off-target burden, summarised: BLAST against GENCODE v47 excluding the intended gene.

      n_hits, max_bitscore, sum_bitscore, n_perfect_matches, n_unique_genes

    GENCODE holds spliced transcripts, so homology inside another gene's intron is not
    represented here at all.
    """
    return _A.off_target_of(aso, gene) or {}


def off_target_hits(aso, gene=None) -> list:
    """The SAME search, per hit instead of summarised: one dict per alignment with
    `tx`, `gene`, `pident`, `length`, `bitscore`. The summary above is five numbers taken
    over this list; the distribution, the gene identities and the length/identity trade-off
    are only visible here."""
    try:
        from aso_learn.feature_context import _load_offtarget_cache
        cache = _load_offtarget_cache() or {}
    except Exception:
        return []
    asos = cache.get("asos") or {}
    for cand in (_dna(aso), str(aso).upper(), _rna(aso)):
        if cand in asos:
            hits = asos[cand] or []
            g = str(gene or "").upper()
            return [dict(h) for h in hits if str(h.get("gene", "")).upper() != g]
    return []


def offtarget_blast(aso, gene=None) -> dict:
    """Run the search live, for an ASO that is not in the precompute. Seconds per call."""
    return _call("offtarget_blast", query=_dna(aso), exclude_gene=str(gene or ""))


# =========================================================== the genome

def conservation(target=None, gene=None, frame=None, aso=None) -> dict:
    """Per-base evolutionary conservation (phyloP, 100-way, hg38) over the binding site.

      mean_conservation, per_base

    A wholly separate axis from structure and thermodynamics: how much selection has acted
    on this stretch of sequence. Frozen per gene before the run -- no network at score time.
    """
    g = gene or _gene_of(target)
    d = _asset("genomic", g) or {}
    track = d.get("phyloP") or {}
    if not track:
        return {}
    return _site_slice(track, d, target, aso, frame, "per_base", "mean_conservation")


def variation(target=None, gene=None, frame=None, aso=None) -> dict:
    """Known human variants inside the binding site, with population frequency where known.

      n_variants, variants [{id, position, alleles, allele_frequency}]

    A variant under the ASO can abolish pairing in carriers. Frozen per gene before the run.
    """
    g = gene or _gene_of(target)
    d = _asset("genomic", g) or {}
    if "variants" not in d:
        return {}
    lo, hi = _genomic_span(d, target, aso, frame)
    if lo is None:
        return {"n_variants": None, "variants": []}
    v = [x for x in d["variants"] if lo <= int(x.get("position", -1)) <= hi]
    return {"n_variants": len(v), "variants": v}


# =========================================================== assets

@functools.lru_cache(maxsize=512)
def _asset(kind, name):
    if not name:
        return None
    p = os.path.join(_ASSETS, kind, f"{str(name).upper()}.json")
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return None


def _genomic_span(d, target, aso, frame):
    """Genomic start/end of the binding site, from the gene's exon map. (None, None) on a miss."""
    fr = _frame(target, frame)
    c = _coords(target, fr)
    n = len(str(aso or "")) or (c[1] - c[0] + 1 if c else 0)
    if not c or not n:
        return None, None
    exons = d.get("exons_genomic") or []
    tx_lo = d.get("tx_start")
    if tx_lo is None or not exons:
        return None, None
    # pre-mRNA coordinates are offsets from the transcription start; mature ones need the
    # exon map to be walked. Only the pre-mRNA frame is resolved here.
    if fr != "pre_mrna":
        return None, None
    strand = d.get("strand", "+")
    if strand == "-":
        hi = int(tx_lo) + int(d.get("pre_mrna_len", 0)) - int(c[0])
        return hi - n + 1, hi
    lo = int(tx_lo) + int(c[0])
    return lo, lo + n - 1


def _site_slice(track, d, target, aso, frame, field, mean_field):
    lo, hi = _genomic_span(d, target, aso, frame)
    base = track.get("start")
    vals = track.get(field) or []
    if lo is None or base is None or not vals:
        return {}
    i, j = lo - int(base), hi - int(base) + 1
    if i < 0 or j > len(vals):
        return {}
    sl = [v for v in vals[i:j] if v is not None]
    if not sl:
        return {}
    return {field: list(vals[i:j]), mean_field: sum(sl) / len(sl)}


def costs() -> dict:
    """{call: (cold_ms, warm_ms)} for every call here. A warm call is a disk cache hit."""
    return dict(COSTS)


def available() -> dict:
    """Which external tools can actually run in this process."""
    try:
        return {t: True for t in _suite().tool_ids}
    except Exception:
        return {}


# =========================================================== rodent off-target (tox corpus)

_TOX: dict = {}          # normalized ASO -> that molecule's precomputed record
_TOX_THERMO: dict = {}   # (aso, sugars, backbone) -> thermo dict, for a corpus in no index


def load_tox_store(store: dict) -> None:
    """Install the toxicity corpus's MOLECULE-keyed precompute. Evaluator-only.

    Separate from `load()` because the two stores are keyed differently: the efficacy store is
    keyed by sha1(aso | transcript | coords), which a sequence alone cannot reconstruct, while
    this one is keyed by the bare ASO. Calling `off_target()` on a tox molecule therefore misses
    the efficacy index and charges a live blastn against a budget of 0 -- which is why the
    burden looked unavailable here. It was always present; it just needed its own door.
    """
    _TOX.clear()
    for k, v in (store or {}).items():
        if isinstance(v, dict):
            _TOX[_dna(str(k))] = v


def load_tox_thermo(path: str) -> int:
    """Install a precomputed thermo table for a corpus that is in no thermo index.

    The toxicity molecules are absent from the efficacy store, from its content re-index (the
    schemas differ) and from thermo_cache.pkl, so `thermo()` fell through to a LIVE 408 ms
    compute for every one of them, memoized per process only -- about ten minutes of every
    evaluation. The values are identical either way: aso_api's tier 4 calls the same function
    the precompute batch calls. This only removes the cost. Returns how many rows were loaded.
    """
    import pickle as _p
    _TOX_THERMO.clear()
    try:
        with open(path, "rb") as fh:
            for k, v in (_p.load(fh) or {}).items():
                _TOX_THERMO[(_dna(k[0]), tuple(k[1]), tuple(k[2]))] = v
    except Exception:
        return 0
    return len(_TOX_THERMO)


def rodent_off_target(aso) -> dict:
    """Off-target hybridization burden against the MOUSE and RAT transcriptomes.

      mouse_n_hits, mouse_n_perfect, mouse_max_bits, mouse_sum_bits, mouse_n_genes
      rat_n_hits,   rat_n_perfect,   rat_max_bits,   rat_sum_bits,   rat_n_genes

    Takes NO gene. The burden is counted against the whole transcriptome without excluding an
    intended target, so unlike `off_target` it carries nothing about which gene a molecule was
    aimed at. Precomputed for every molecule in this corpus, so the call is free; `{}` on a miss.

    Mouse and rat are correlated -- the studies span both species -- so they are two readings of
    one quantity, not two quantities.
    """
    v = _TOX.get(_dna(str(aso or "")))
    if not isinstance(v, dict):
        return {}
    return dict(v.get("off_target") or {})


__all__ = [
    "load", "revcomp", "target_site", "costs", "available",
    "thermo", "duplex_dg", "self_structure", "oligoscreen",
    "window", "fold", "unpaired", "accessibility", "region",
    "transcript", "transcript_meta", "linearpartition",
    "rnaduplex", "rnaup", "intarna",
    "rnaseh", "cleavability", "scan_sites",
    "off_target", "off_target_hits", "offtarget_blast",
    "conservation", "variation",
    "load_tox_store", "load_tox_thermo", "rodent_off_target",
]
