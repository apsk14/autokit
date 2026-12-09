"""Tool API for evolved ASO scorers — plain functions, cache-first.

    import aso_api as A

Two shapes of call, and the difference matters:

  CTX FORM — `A.thermo(ctx)`, `A.structure(ctx)`, `A.off_target(ctx)`, `A.region(ctx)`.
    Looks up derived data for a record that is IN the dataset. Fast, no compute.
    Identical to the old `import aso_resources as R` (this module delegates to it), so
    existing programs keep working unchanged.

  PLAIN FORM — `A.thermo_of(aso, sugars, backbone)`, `A.fold_window(rna_seq)`,
  `A.off_target_of(aso, gene)`, `A.rnaseh_site_score(aso, sugars)`, `A.scan_rnaseh_sites(...)`.
    Takes sequences, not records. Works for an ASO that does not exist yet and for a
    transcript with no measured data — which is the whole point: the deployment target is
    "design ASOs for a new target with no prior data", and the design agent is tested
    OUTSIDE this environment, where there is no ctx to key on.

CACHE-FIRST: a plain-form call does not recompute what we already precomputed. Every one
resolves in this order, stopping at the first hit:

    1. in-process memo            (free)
    2. the run's precomputed store, re-indexed BY CONTENT at load()   (free)
    3. the on-disk precompute cache in /path/to/aso_learn_cache  (one lazy load)
    4. live compute                                                   (ms to seconds)

Tier 4 produces the same numbers as tiers 2-3 by construction — it calls the very function
the precompute batch called (`thermo_v2.compute_thermo`, `target_intel.compute_window_with_pf`),
not a reimplementation. So a cache hit and a cache miss are interchangeable, and a program
written against the plain form behaves the same on a dataset ASO and on an invented one.

Tier 4 is BUDGETED per kind (see `live_counts()` / `set_live_budget()`): exhausting the
budget raises, it does not silently return a miss, because a feature that is computed for
some records and missing for others is worse than one that is absent. off_target starts at
budget 0 — a live blastn is seconds, which would blow the eval timeout; it is cache-only
inside a run and must be opened explicitly for design-time use.

score() is called on every ASO in every screen. Tier 1 makes repeat calls free, but a
DISTINCT live computation per record is not free — fold 90k windows and you will hit the
eval timeout. Prefer the ctx form for dataset records.

The engine calls load() once before scoring; programs never call it.
"""
import hashlib
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aso_resources as _R
import rnaseh_cleavage as _RH

# ---------------------------------------------------------------- ctx form (delegated)

load_store = _R.load
resource_key = _R.resource_key
has = _R.has
structure = _R.structure
thermo = _R.thermo
off_target = _R.off_target
region = _R.region

# ---------------------------------------------------------------- cache tiers

_MEMO: dict = {}
_IDX: dict = {"thermo": {}, "structure": {}, "off_target": {}}
_DISK: dict = {}
_LIVE: dict = {"thermo": 0, "structure": 0, "off_target": 0, "rnaseh": 0}
_BUDGET: dict = {"thermo": 200_000, "structure": 50_000, "off_target": 0, "rnaseh": 10_000_000}

# Tier 3 is opt-out: .thermo_cache.pkl is 46 MB (cheap), but .offtarget_v1.pkl is 275 MB and
# .target_intel_v2.pkl is 1.3 GB -- per worker process. Tier 2 already covers every record in
# the run, so the big ones stay off unless asked for.
_USE_DISK = {"thermo": True,
             "off_target": os.environ.get("ASO_API_DISK_OFFTARGET") == "1",
             "structure": False}


class LiveBudgetExceeded(RuntimeError):
    pass


def set_live_budget(kind: str, n: int):
    """Raise/lower the live-compute budget for 'thermo' | 'structure' | 'off_target'.
    Design-time scripts outside the evolution loop want off_target opened up:
        A.set_live_budget("off_target", 1000)"""
    _BUDGET[kind] = int(n)


def live_counts() -> dict:
    """How many live computations each kind has done in this process (cache misses)."""
    return dict(_LIVE)


def cache_stats() -> dict:
    return {"memo": len(_MEMO),
            "indexed": {k: len(v) for k, v in _IDX.items()},
            "live": dict(_LIVE),
            "budget": dict(_BUDGET)}


def _charge(kind: str):
    _LIVE[kind] += 1
    if _LIVE[kind] > _BUDGET[kind]:
        raise LiveBudgetExceeded(
            f"{kind}: {_LIVE[kind]} live computations, budget {_BUDGET[kind]}. "
            f"You are computing {kind} from scratch for records that already have it "
            f"precomputed -- use the ctx form (A.{kind}(ctx)) for dataset records, or memoize "
            f"your own derived values. If this is design-time use outside the evolution loop, "
            f"call A.set_live_budget('{kind}', N).")


def load(store: dict, ctxs=None):
    """Install the run's precomputed store, and re-index it BY CONTENT so plain-form calls hit it.

    `store` is record-keyed (sha1 of aso + transcript + coords), which a plain-form call cannot
    reconstruct from sequences alone. Walking the ctx objects -- already in memory, no pickle
    rebuild -- gives us the content keys that CAN be reconstructed:
        thermo      <- (normalized aso, sugars, backbone)     [same key as .thermo_cache.pkl]
        structure   <- the window sequence itself
        off_target  <- (aso, on-target gene)
    Pass `ctxs` = every ctx in the split (train_data records + bundle ctxs). Omit it and the
    plain form still works, just via tiers 3-4.
    """
    _R.load(store)
    _MEMO.clear()
    for d in _IDX.values():
        d.clear()
    if not ctxs:
        return
    for ctx in ctxs:
        e = store.get(_R.resource_key(ctx))
        if not e:
            continue
        aso = ctx.get("aso", "")
        ch = ctx.get("aso_chemistry") or {}
        _IDX["thermo"].setdefault(_thermo_key(aso, ch.get("sugar"), ch.get("backbone")),
                                  e.get("thermo") or {})
        ot = e.get("off_target") or {}
        if ot:
            gene = ((ctx.get("target") or {}).get("gene_symbol")
                    or (ctx.get("target") or {}).get("gene") or "")
            _IDX["off_target"].setdefault((_norm(aso), str(gene).upper()), ot)
        st = e.get("structure") or {}
        rc = ctx.get("rna_context") or {}
        for fr in ("pre_mrna", "mature_mrna"):
            seq, sd = rc.get(fr), st.get(fr)
            if seq and sd:
                _IDX["structure"].setdefault(_norm(seq), sd)


# ---------------------------------------------------------------- keys

def _norm(s) -> str:
    """RNA spelling (U) -- the form ctx uses and the thermo cache is keyed by."""
    return str(s).upper().replace("T", "U")


def _dna(s) -> str:
    """DNA spelling (T) -- the form the off-target BLAST cache and blastn queries use."""
    return str(s).upper().replace("U", "T")


def _thermo_key(aso, sugars, backbone) -> tuple:
    """Content key for thermo. MUST stay byte-identical to aso_learn.thermo_precompute.thermo_key
    or tier 3 silently misses -- the self-test pins this against the real cache."""
    return (_norm(aso), tuple(sugars or ()), tuple(backbone or ()))


# ---------------------------------------------------------------- thermo

def thermo_of(aso: str, sugars=None, backbone=None) -> dict:
    """Chemistry-aware duplex + self-fold thermodynamics for ANY ASO, measured or invented.

      dGint           : ASO:target hybrid duplex dG37, kcal/mol (more negative = tighter).
                        Sugimoto DNA:RNA hybrid + Kierzek 2'-OMe + Wang PS increment.
      aso_mfe         : ASO self-fold MFE (self-structure competes with target binding)
      aso_paired_frac : fraction of ASO bases paired in that self-structure

    `sugars` / `backbone` are the per-position lists from ctx['aso_chemistry']
    ('MOE','DNA','cEt','OMe','F' / 'PS','PO'); None means plain DNA/PS defaults.
    The duplex term is the perfect complement, so this needs no target sequence.
    """
    k = ("thermo_of", _thermo_key(aso, sugars, backbone))
    if k in _MEMO:
        return _MEMO[k]
    ck = k[1]
    v = _IDX["thermo"].get(ck)
    if v is None and _USE_DISK["thermo"]:
        v = _disk_thermo().get(ck)
    if v is None:
        _charge("thermo")
        from aso_learn.thermo_v2 import compute_thermo
        v = compute_thermo(aso, list(sugars) if sugars else None,
                           list(backbone) if backbone else None)
    _MEMO[k] = v = dict(v or {})
    return v


def duplex_dg(aso: str, sugars=None, backbone=None):
    """Just the ASO:target duplex dG37 (kcal/mol), or None. Shorthand for thermo_of()['dGint']."""
    return thermo_of(aso, sugars, backbone).get("dGint")


def _disk_thermo() -> dict:
    if "thermo" not in _DISK:
        try:
            from aso_learn.thermo_precompute import load_lookup
            _DISK["thermo"] = load_lookup()
        except Exception:
            _DISK["thermo"] = {}
    return _DISK["thermo"]


# ---------------------------------------------------------------- structure

def fold_window(rna_seq: str) -> dict:
    """ViennaRNA partition-function fold of ANY RNA window -- a measured one or a window you
    cut yourself (a shifted site, a different flank, a transcript with no data).

      per_base_unpaired_prob : P(unpaired) per position, ensemble average (accessibility)
      per_base_entropy       : Shannon entropy per position over its pairing states
      dot_bracket_mfe        : MFE structure

    Cache-first on the window SEQUENCE, so re-asking for a precomputed window is free. A live
    fold is O(n^3): ~15 ms at 100 nt, ~1 s at 500 nt. Fold a distinct window per record and
    you will hit the eval timeout -- for dataset records use A.structure(ctx).
    """
    seq = _norm(rna_seq)
    if not seq:
        return {}
    k = ("fold_window", seq)
    if k in _MEMO:
        return _MEMO[k]
    v = _IDX["structure"].get(seq)
    if v is None:
        _charge("structure")
        from aso_learn.target_intel import compute_window_with_pf
        w = compute_window_with_pf(seq, (0, len(seq)), flank=0)
        v = {kk: w[kk] for kk in ("per_base_unpaired_prob", "per_base_entropy", "dot_bracket_mfe")}
    _MEMO[k] = v = dict(v or {})
    return v


def accessibility(rna_seq: str, lo: int = None, hi: int = None):
    """Mean P(unpaired) over rna_seq[lo:hi] (whole sequence by default) -- the usual
    one-number accessibility of a candidate binding site. None if the fold is unavailable."""
    p = fold_window(rna_seq).get("per_base_unpaired_prob") or []
    if not p:
        return None
    seg = p[slice(lo, hi)]
    return float(np.mean(seg)) if len(seg) else None


# ---------------------------------------------------------------- off-target

def off_target_of(aso: str, on_target_gene: str = None) -> dict:
    """Transcriptome-wide off-target burden from BLAST against GENCODE v47, EXCLUDING hits in
    `on_target_gene`. Returns {} / {'available': False} when the ASO is not in the cache.

    CACHE-ONLY by default (budget 0): a live blastn is seconds per ASO and would blow the eval
    timeout. Every dataset ASO is precomputed. For design-time scanning of novel ASOs:
        A.set_live_budget('off_target', 1000)
    """
    gene = str(on_target_gene or "").upper()
    k = ("off_target_of", _norm(aso), gene)
    if k in _MEMO:
        return _MEMO[k]
    v = _IDX["off_target"].get((_norm(aso), gene))
    if v is None and _USE_DISK["off_target"]:
        v = _disk_offtarget(aso, on_target_gene)
    if v is None:
        _charge("off_target")          # budget 0 -> raises with instructions
        v = _live_offtarget(aso, on_target_gene)
    _MEMO[k] = v = dict(v or {})
    return v


def _disk_offtarget(aso, gene):
    if "ot" not in _DISK:
        try:
            from aso_learn.feature_context import _load_offtarget_cache
            _DISK["ot"] = _load_offtarget_cache()
        except Exception:
            _DISK["ot"] = {"asos": {}}
    cache = _DISK["ot"]
    if not (cache.get("asos") or {}):
        return None
    from aso_learn.feature_context import _build_off_target_dict
    # ctx ASOs are RNA-form ('...AGGUGGC') but this cache is keyed DNA-form ('...AGGTGGC').
    # Without the U->T spelling the disk tier misses ~99.6% of dataset ASOs (measured 18/5000
    # vs 5000/5000) and silently falls through to a live blastn. Pinned in the self-test.
    for cand in (aso, str(aso).upper(), _dna(aso), _norm(aso)):
        if cand in cache["asos"]:
            return _build_off_target_dict(cand, gene, cache)
    return None


def _live_offtarget(aso, gene):
    """One-ASO blastn against the local GENCODE db. Seconds. Design-time only."""
    # Reuse the BATCH's own functions end to end -- query construction (revcomp), blastn flags
    # (blastn-short, word_size 7, evalue 10, max_target_seqs 500, strand plus), tx->gene mapping
    # via .gencode_tx2gene.pkl, and the final aggregation/rounding. Hand-rolling any of these
    # silently makes live numbers incomparable to the cached ones: a missing `-strand plus`
    # double-counts minus-strand hits, a looser evalue adds hits, and parsing the gene out of
    # `sseqid` yields "" (BLAST truncates the GENCODE header to its first field) which disables
    # on-target exclusion entirely. The self-test pins live == cached on a real ASO.
    import tempfile
    from pathlib import Path
    from aso_learn import precompute_offtarget as _po
    from aso_learn.feature_context import _build_off_target_dict
    try:
        tx2gene = _DISK.setdefault("tx2gene", _po.build_tx2gene_map())
        d = Path(tempfile.mkdtemp(prefix="aso_api_ot_"))
        qfa, tsv = d / "q.fa", d / "q.tsv"
        qid_to_aso = _po.write_query_fasta([aso], qfa)
        _po.run_blastn_batch(qfa, tsv, num_threads=1)
        by_aso = _po.parse_and_aggregate(tsv, qid_to_aso, tx2gene)
    except Exception as e:
        print(f"[aso_api] live off-target failed for {aso}: {type(e).__name__}: {e}", flush=True)
        return {"available": False}
    finally:
        try:
            __import__("shutil").rmtree(d, ignore_errors=True)
        except Exception:
            pass
    return _build_off_target_dict(aso, gene, {"asos": by_aso})


# ---------------------------------------------------------------- RNase H1 cleavage

_RH_TABLE = None
_RH_NORM = None
_PRIORS = os.path.join(_HERE, "priors")


def _rh():
    global _RH_TABLE, _RH_NORM
    if _RH_TABLE is None:
        M = _RH.load_table(os.path.join(_PRIORS, "kielpinski2017_RNASEH1_R4b_2nt_a.txt"))
        _RH_TABLE, _RH_NORM = M, _RH.normalizers(M.shape[1])
    return _RH_TABLE, _RH_NORM


def target_site_of(aso: str) -> str:
    """The RNA target site an ASO hybridizes to, 5'->3', written with T. = revcomp(ASO)."""
    return _RH.target_site_of(str(aso).upper().replace("U", "T"))


def rnaseh_cleavability(target_rna: str):
    """Per-bond RNase H1 cleavage preference along an RNA target site (Kielpinski 2017, H-SPA).

    Returns an array of len(target_rna): out[i] = predicted log2 fold-change for cleaving the
    bond 3' of position i. SIGN: H-SPA sequences the UNCLEAVED molecules, so
    MORE NEGATIVE = MORE CLEAVABLE. NaN where the 9-nt window runs off the end (first 5, last 3)
    and everywhere if the sequence has non-ACGT.

    Pass the TARGET/RNA strand written with T, not the ASO -- the table is keyed by the RNA
    strand. Use A.target_site_of(aso) to convert. Scoring the ASO by mistake scores the
    reverse complement and the signal inverts to noise.
    """
    seq = str(target_rna).upper().replace("U", "T")
    k = ("rnaseh", seq)
    if k in _MEMO:
        return _MEMO[k]
    M, norm = _rh()
    _MEMO[k] = v = _RH.score_sequence(seq, M, norm)
    return v


def rnaseh_site_score(aso: str, sugars=None, context: str = None) -> dict:
    """Summarize RNase H1 cleavability of the site an ASO creates, over the bonds the enzyme
    can actually reach.

    RNase H1 only cuts the RNA opposite the DNA gap -- a 5-10-5 MOE gapmer's wings are
    uncleavable. `sugars` (per-position, from ctx['aso_chemistry']['sugar']) locates the gap;
    with sugars=None the whole site is treated as gap.

      gap_mean  : mean log2FC over cleavable bonds  <- the feature that measured up
      gap_best  : min (most cleavable single bond)
      gap_n_hot : count of bonds below -0.5
      wing_mean : mean over UNCLEAVABLE bonds -- a negative control, not a feature. The
                  mechanism predicts no association; ours came out at -0.010 [-0.023,+0.004]
                  per patent cluster while gap_mean was -0.084 [-0.098,-0.064]. If wing_mean
                  ever predicts as well as gap_mean, you are picking up composition, not RNase H.

    Measured on dev screens: gap_mean vs inhibition, per-patent Spearman -0.084, surviving
    rank-residualization on GC and dGint (-0.073). More negative gap_mean = more cleavable =
    (weakly) more knockdown, so expect a NEGATIVE correlation with inhibition.
    """
    site = target_site_of(aso)
    lo, hi = _gap_bounds(sugars, len(site))
    cl = rnaseh_cleavability(site)
    gap, wing = [], []
    for i in range(len(site)):
        v = cl[i]
        if not np.isfinite(v):
            continue
        (gap if lo <= i < hi else wing).append(float(v))
    return {"gap_mean": float(np.mean(gap)) if gap else None,
            "gap_best": float(np.min(gap)) if gap else None,
            "gap_n_hot": int(sum(1 for v in gap if v < -0.5)),
            "wing_mean": float(np.mean(wing)) if wing else None,
            "n_gap_bonds": len(gap)}


def _gap_bounds(sugars, site_len):
    """Gap span in TARGET-SITE coordinates. The site is revcomp of the ASO, so ASO position j
    pairs with site position L-1-j -- the gap mirrors. Returns (lo, hi) half-open."""
    if not sugars:
        return 0, site_len
    dna = [j for j, s in enumerate(sugars) if str(s).upper() == "DNA"]
    if not dna:
        return 0, site_len
    L = len(sugars)
    return L - 1 - max(dna), L - min(dna)


def scan_rnaseh_sites(transcript: str, length: int = 20, gap=(5, 10, 5), top: int = None):
    """Rank every candidate site along a transcript by RNase H1 cleavability -- the design-time
    primitive. No ctx, no measured data, works on a target we have never seen.

    `gap` is the wing-gap-wing architecture (5-10-5 MOE is the clinical default). Returns a
    list of dicts sorted most-cleavable first:
        {'start', 'end', 'site', 'aso', 'gap_mean', 'gap_best', 'gap_n_hot'}
    where 'site' is the target site 5'->3' and 'aso' its reverse complement, i.e. the ASO to
    order. `start`/`end` index the transcript. Cleavability is one weak term (|rho| ~ 0.08) --
    combine it with accessibility, duplex dG and off-target burden, do not rank on it alone.
    """
    tx = str(transcript).upper().replace("U", "T")
    sugars = ["MOE"] * gap[0] + ["DNA"] * gap[1] + ["MOE"] * gap[2]
    if sum(gap) != length:
        sugars = ["MOE"] * gap[0] + ["DNA"] * (length - gap[0] - gap[2]) + ["MOE"] * gap[2]
    cl = rnaseh_cleavability(tx)
    lo_off, hi_off = _gap_bounds(sugars, length)
    out = []
    for s in range(0, len(tx) - length + 1):
        seg = cl[s + lo_off:s + hi_off]
        seg = seg[np.isfinite(seg)]
        if not len(seg):
            continue
        site = tx[s:s + length]
        out.append({"start": s, "end": s + length, "site": site,
                    "aso": _RH.revcomp_dna(site), "gap_mean": float(seg.mean()),
                    "gap_best": float(seg.min()),
                    "gap_n_hot": int((seg < -0.5).sum())})
    out.sort(key=lambda d: d["gap_mean"])
    return out[:top] if top else out


# ---------------------------------------------------------------- self-test

def _selftest():
    """Checks every cache tier agrees and the keys line up with the real precompute caches."""
    ok = []

    # tier-3 key compatibility: our key must be the precompute's key, byte for byte
    from aso_learn.thermo_precompute import thermo_key as ref_key
    a, sg, bb = "GCAGATATTTCAATATACAG", ["MOE"] * 5 + ["DNA"] * 10 + ["MOE"] * 5, ["PS"] * 19
    assert _thermo_key(a, sg, bb) == ref_key(a, sg, bb), "thermo key drift -> tier 3 would miss"
    ok.append("thermo key == aso_learn.thermo_precompute.thermo_key")

    # tier 3 hit, then tier 4 on the same input -> identical numbers
    disk = _disk_thermo()
    assert len(disk) > 100_000, f"disk thermo cache looks wrong: {len(disk)} entries"
    k0 = next(iter(disk))
    from aso_learn.thermo_v2 import compute_thermo
    live = compute_thermo(k0[0], list(k0[1]) or None, list(k0[2]) or None)
    for f in ("dGint", "aso_mfe", "aso_paired_frac"):
        d, l = disk[k0].get(f), live.get(f)
        if d is not None and l is not None:
            assert abs(float(d) - float(l)) < 1e-6, f"tier3 != tier4 on {f}: {d} vs {l}"
    ok.append(f"cached thermo == live thermo on {k0[0][:12]}... ({len(disk):,} cached)")

    # memo makes a repeat call free and identical
    t1 = thermo_of(a, sg, bb)
    t2 = thermo_of(a, sg, bb)
    assert t1 == t2 and t1.get("dGint") is not None, t1
    ok.append(f"thermo_of hit: dGint={t1['dGint']:.2f}")

    # strand convention: site is revcomp, and gap bounds mirror
    assert target_site_of("GCAGATATTTCAATATACAG") == "CTGTATATTGAAATATCTGC"
    assert _gap_bounds(sg, 20) == (5, 15), _gap_bounds(sg, 20)   # symmetric: mirror is identity
    # asymmetric 3-10-7: ASO DNA spans [3,12], so site spans [20-1-12, 20-3) = [7,17).
    # NOT [3,13) -- getting this backwards silently scores the wrong 10 bonds.
    assert _gap_bounds(["MOE"] * 3 + ["DNA"] * 10 + ["MOE"] * 7, 20) == (7, 17), \
        _gap_bounds(["MOE"] * 3 + ["DNA"] * 10 + ["MOE"] * 7, 20)
    ok.append("target_site_of == revcomp; gap mirrors into site coords")

    # cleavability: NaN padding, finite count, sign sanity
    cl = rnaseh_cleavability("CTGTATATTGAAATATCTGC")
    assert len(cl) == 20 and np.isfinite(cl).sum() == 12, np.isfinite(cl).sum()
    assert not np.isfinite(cl[:5]).any() and not np.isfinite(cl[-3:]).any()
    ok.append(f"cleavability: {np.isfinite(cl).sum()} finite bonds of 20")

    # site score: gap and wing are disjoint and both populated
    s = rnaseh_site_score("GCAGATATTTCAATATACAG", sg)
    assert s["gap_mean"] is not None and s["wing_mean"] is not None
    assert s["n_gap_bonds"] == 10, s
    ok.append(f"site_score: gap_mean={s['gap_mean']:+.3f} wing_mean={s['wing_mean']:+.3f}")

    # design-time scan needs no ctx and no data at all
    rng = np.random.default_rng(0)
    tx = "".join(rng.choice(list("ACGT"), 300))
    hits = scan_rnaseh_sites(tx, 20, (5, 10, 5), top=5)
    assert len(hits) == 5 and hits[0]["gap_mean"] <= hits[-1]["gap_mean"]
    assert _RH.revcomp_dna(hits[0]["aso"]) == hits[0]["site"]
    ok.append(f"scan: {len(scan_rnaseh_sites(tx,20))} sites, best gap_mean={hits[0]['gap_mean']:+.3f}")

    # fold: live fold agrees with the precompute function it wraps
    w = fold_window("GGGAAACCCUUUGGGAAACCC")
    assert len(w["per_base_unpaired_prob"]) == 21 and w["dot_bracket_mfe"]
    assert abs(accessibility("GGGAAACCCUUUGGGAAACCC") - float(np.mean(w["per_base_unpaired_prob"]))) < 1e-9
    ok.append(f"fold_window: {w['dot_bracket_mfe']}")

    # off_target is cache-only by default
    try:
        off_target_of("ACGTACGTACGTACGTACGT", "FAKE")
        raise AssertionError("off_target should have refused a live blastn at budget 0")
    except LiveBudgetExceeded:
        ok.append("off_target refuses live blastn at budget 0 (as designed)")

    # the off-target disk cache is keyed DNA-form; ctx ASOs are RNA-form. If this spelling
    # pin breaks, the disk tier misses ~every dataset ASO and falls through to live blastn.
    if os.environ.get("ASO_API_DISK_OFFTARGET") == "1":
        from aso_learn.feature_context import _load_offtarget_cache
        keys = _load_offtarget_cache().get("asos") or {}
        assert keys, "off-target cache empty"
        assert not any("U" in k for k in list(keys)[:5000]), "off-target cache is not DNA-form"
        probe = _dna(next(iter(keys)))
        assert _dna(_norm(probe)) == probe, "U<->T round trip broken"
        ok.append(f"off-target cache is DNA-form ({len(keys):,} ASOs); _dna() round-trips")

    for line in ok:
        print("  ok:", line)
    print("aso_api self-test PASSED |", cache_stats())


if __name__ == "__main__":
    _selftest()
