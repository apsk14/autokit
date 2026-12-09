"""Machine-interpretable ASO efficacy scorer with PER-FEATURE contributions.

Model: LightGBM LambdaRank (screen_id as query groups) + exact TreeSHAP
(pred_contrib), decomposing raw margin into per-feature contributions that sum
exactly to score(ctx). Falls back to LightGBM regression on within-screen rank
target, then standardized Ridge.

Target: within-screen RANK linearly mapped to [-1,+1] for regression fallback;
LambdaRank uses integer-quantized within-screen ranks (relevance grades 0..30).

Feature families (all exposed individually in explain() at design resolution):
  * seq:*      — length, GC/purine/base fractions, half-half GC/purine asymmetry,
                 Shannon entropy (base + dinuc), homopolymer runs, motif counts,
                 self-complementary stem
  * dinuc:*    — 16 dinucleotide frequencies
  * trinuc:*   — 64 trinucleotide frequencies
  * pos:*      — position-specific base one-hots (0..20 x ACGU)
  * pos5end/pos3end — length-invariant 5'/3' end position bases (10 per end)
  * end5_dinuc / end3_dinuc — first-2 / last-2 nt one-hots (32 features)
  * chem:*     — gap len/frac, wing lens, MOE/cEt/OMe/F counts, PS frac,
                 gap_gc, wing5_gc, wing3_gc (split), gap_start/end/center_rel,
                 gap_off_center
  * chempos:*  — is-DNA-at-position-j one-hots (0..20)
  * struct:*   — target site up mean/min/frac_hi/5'/3'/center, flank5/flank3/all
                 flank up, ent mean, mfe, site_open_dg (target-opening energy)
  * thermo:*   — dGint (chem-aware nn_tm hybrid duplex), aso_mfe, aso_paired_frac,
                 dg_overall (OligoWalk-style net: dGint - aso_mfe + site_open_dg)
  * region:*   — exon/intron & UTR/CDS one-hots, dist_to_splice + abslog,
                 rel_pos, substrate
  * off:*      — off-target burden (log hits, max bitscore, perfect matches)
  * tgt:*      — window gc/len, site_gc/pur/g-run/c-run/cpg, flank5/3 gc,
                 g-quadruplex propensity proxy
  * nl:*       — nonlinear cross-family interactions (18 features)

explain(ctx) returns per-feature TreeSHAP contributions + constant "intercept";
they sum exactly to score(ctx). rules() lists top features and directions.
"""

import math
from collections import Counter

import numpy as np

_B2I = {"A": 0, "C": 1, "G": 2, "U": 3}
_BASES = "ACGU"
_MAXL = 21
_END_K = 10  # end-anchored positional feature depth

_UP_KEYS = ("per_base_unpaired_prob", "up", "unpaired", "unpaired_prob", "p_unpaired", "pu",
            "accessibility", "prob_unpaired", "open", "unpair")
_ENT_KEYS = ("per_base_entropy", "entropy", "ent", "shannon", "shannon_entropy")
_MFE_KEYS = ("mfe", "MFE", "window_mfe", "min_free_energy")
_RT = 0.6163   # kcal/mol at 37C, for the OligoWalk-style target-opening energy -RT*sum(ln p_unpaired)

# base = pairs with (RNA target). ASO A pairs with target U, etc.
_COMP = {"A": "U", "U": "A", "C": "G", "G": "C"}

_CHEM = ["n_sugar", "gap_len", "gap_frac", "wing5_len", "wing3_len",
         "n_moe", "n_cet", "n_ome", "n_f", "ps_frac", "n_sugar_types",
         "gap_gc", "wing5_gc", "wing3_gc", "has_pattern",
         "gap_start_rel", "gap_end_rel", "gap_center_rel", "gap_off_center"]

_STRUCT = ["site_up_mean", "site_up_min", "site_up_frac_hi", "site_up5",
           "site_up3", "site_up_center", "flank5_up_mean", "flank3_up_mean",
           "flank_up_mean", "site_ent_mean", "mfe", "site_open_dg"]

_DIN = [a + b for a in _BASES for b in _BASES]
_TRI = [a + b + c for a in _BASES for b in _BASES for c in _BASES]


def _sf(x, default=np.nan):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _clean(v):
    return str(v).replace(":", "_").replace(" ", "_").replace("=", "_")[:24]


def _get_array(d, keys):
    for k in keys:
        if k in d:
            try:
                a = np.asarray(d[k], dtype=np.float32).ravel()
                if a.size:
                    return a
            except Exception:
                pass
    return None


def _span(ctx, lw, aso_len):
    t = ctx.get("target") or {}
    if isinstance(t, dict):
        for key in ("binding_in_pre_mrna", "binding_in_mature_mrna"):
            b = t.get(key)
            s = e = None
            if isinstance(b, (list, tuple)) and len(b) >= 2:
                s, e = _sf(b[0], None), _sf(b[1], None)
            elif isinstance(b, dict):
                s = _sf(b.get("start", b.get("beg")), None)
                e = _sf(b.get("end", b.get("stop")), None)
            if s is None or e is None:
                continue
            s, e = int(s), int(e)
            if 0 <= s < e <= lw and (e - s) >= max(6, aso_len - 4):
                return s, e
    c = lw // 2
    s = max(0, c - max(1, aso_len) // 2)
    e = min(lw, s + max(1, aso_len))
    if e <= s:
        e = min(lw, s + 1)
    return s, e


def _self_stem(s):
    """Max complementary base-pair run in the ASO itself (proxy for hairpin)."""
    n = len(s)
    if n < 4:
        return 0
    best = 0
    for i in range(n - 3):
        for j in range(i + 3, n):
            # try alignment at gap i..j
            k = 0
            while (i + k) < (j - k) and _COMP.get(s[i + k]) == s[j - k]:
                k += 1
            if k > best:
                best = k
    return best


def _shannon(counts):
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for v in counts.values():
        if v > 0:
            p = v / tot
            h -= p * math.log(p, 2)
    return h


def _gquad_score(s):
    """Simple G-quadruplex propensity proxy: count of G-tract runs >=3."""
    n = len(s)
    runs = 0
    i = 0
    while i < n:
        if s[i] == "G":
            j = i
            while j < n and s[j] == "G":
                j += 1
            if (j - i) >= 3:
                runs += 1
            i = j
        else:
            i += 1
    return runs


def _resource_raw(R, ctx):
    d = {"has_struct": 0.0, "has_thermo": 0.0, "has_region": 0.0, "has_off": 0.0,
         "ei": None, "uc": None, "dist_to_splice": np.nan, "rel_pos": np.nan,
         "substrate_pre": np.nan, "n_hits": np.nan, "max_bitscore": np.nan,
         "n_perfect": np.nan, "dGint": np.nan, "aso_mfe": np.nan,
         "aso_paired_frac": np.nan, "dg_overall": np.nan, "tgt_available": 0.0,
         "window_gc": np.nan, "window_len": np.nan,
         "site_gc": np.nan, "site_pur": np.nan, "site_grun": np.nan,
         "site_crun": np.nan, "site_cpg": np.nan, "site_gquad": np.nan,
         "flank5_gc": np.nan, "flank3_gc": np.nan}
    for k in _STRUCT:
        d[k] = np.nan
    aso_len = len(str(ctx.get("aso") or ""))
    t = ctx.get("target") or {}
    if isinstance(t, dict) and t.get("available"):
        d["tgt_available"] = 1.0

    site_seq = ""
    flank5_seq = ""
    flank3_seq = ""

    rc = ctx.get("rna_context") or {}
    pre = ""
    if isinstance(rc, dict):
        pre = str(rc.get("pre_mrna") or rc.get("mature_mrna") or "").upper()
        if pre:
            d["window_gc"] = (pre.count("G") + pre.count("C")) / float(len(pre))
            d["window_len"] = float(len(pre))

    if pre:
        # find binding-site span from target coords in window (if present); else assume center span
        s_, e_ = _span(ctx, len(pre), aso_len)
        site_seq = pre[s_:e_]
        flank5_seq = pre[max(0, s_ - 20):s_]
        flank3_seq = pre[e_:min(len(pre), e_ + 20)]

    if site_seq:
        L = len(site_seq)
        d["site_gc"] = (site_seq.count("G") + site_seq.count("C")) / float(L)
        d["site_pur"] = (site_seq.count("A") + site_seq.count("G")) / float(L)
        # max G-run and C-run
        gmax = cmax = cur_g = cur_c = 0
        for ch in site_seq:
            if ch == "G":
                cur_g += 1
                if cur_g > gmax:
                    gmax = cur_g
            else:
                cur_g = 0
            if ch == "C":
                cur_c += 1
                if cur_c > cmax:
                    cmax = cur_c
            else:
                cur_c = 0
        d["site_grun"] = float(gmax)
        d["site_crun"] = float(cmax)
        d["site_cpg"] = float(site_seq.count("CG"))
        d["site_gquad"] = float(_gquad_score(site_seq))
    if flank5_seq:
        d["flank5_gc"] = (flank5_seq.count("G") + flank5_seq.count("C")) / float(len(flank5_seq))
    if flank3_seq:
        d["flank3_gc"] = (flank3_seq.count("G") + flank3_seq.count("C")) / float(len(flank3_seq))

    if R is None:
        return d

    try:
        st = R.structure(ctx)
    except Exception:
        st = None
    # structure is nested by frame: {'pre_mrna': {...}, 'mature_mrna': {...}}. Descend to the populated
    # binding frame (prefer pre-mRNA, the substrate for gapmers) before reading the accessibility arrays.
    if isinstance(st, dict) and ("pre_mrna" in st or "mature_mrna" in st):
        st = st.get("pre_mrna") or st.get("mature_mrna")
    if st:
        up = _get_array(st, _UP_KEYS)
        if up is not None and up.size:
            lw = int(up.size)
            s, e = _span(ctx, lw, aso_len)
            site = up[s:e]
            if site.size:
                d["has_struct"] = 1.0
                d["site_up_mean"] = float(site.mean())
                d["site_up_min"] = float(site.min())
                d["site_up_frac_hi"] = float((site > 0.5).mean())
                d["site_up5"] = float(site[:3].mean())
                d["site_up3"] = float(site[-3:].mean())
                # OligoWalk-style target-opening energy: cost to make the binding site single-stranded.
                # Independent-base accessibility: -RT * sum(ln p_unpaired) over the footprint (>=0).
                d["site_open_dg"] = float(-_RT * np.log(np.clip(site, 1e-3, 1.0)).sum())
                m = site.size // 2
                d["site_up_center"] = float(site[max(0, m - 1):m + 2].mean())
                fl5 = up[max(0, s - 20):s]
                fl3 = up[e:min(lw, e + 20)]
                if fl5.size:
                    d["flank5_up_mean"] = float(fl5.mean())
                if fl3.size:
                    d["flank3_up_mean"] = float(fl3.mean())
                fl = np.concatenate([fl5, fl3])
                if fl.size:
                    d["flank_up_mean"] = float(fl.mean())
                ent = _get_array(st, _ENT_KEYS)
                if ent is not None and ent.size >= e:
                    d["site_ent_mean"] = float(ent[s:e].mean())
                for k in _MFE_KEYS:
                    if k in st:
                        v = _sf(st.get(k))
                        if v == v:
                            d["mfe"] = v
                        break
    try:
        th = R.thermo(ctx)
    except Exception:
        th = None
    if th:
        d["has_thermo"] = 1.0
        d["dGint"] = _sf(th.get("dGint"))
        d["aso_mfe"] = _sf(th.get("aso_mfe"))
        d["aso_paired_frac"] = _sf(th.get("aso_paired_frac"))
    # OligoWalk-style net binding: duplex - oligo self-opening - target opening.
    #   dg_overall = dGint - aso_mfe + site_open_dg   (aso_mfe<=0, so -aso_mfe is the self-structure
    #   penalty; site_open_dg>=0 is the target-opening penalty). Needs both struct + thermo present.
    so = d.get("site_open_dg", np.nan)
    dgi = d.get("dGint", np.nan)
    am = d.get("aso_mfe", np.nan)
    if so == so and dgi == dgi:
        d["dg_overall"] = float(dgi - (am if am == am else 0.0) + so)
    try:
        rg = R.region(ctx)
    except Exception:
        rg = None
    if rg:
        d["has_region"] = 1.0
        ei = rg.get("exon_intron")
        uc = rg.get("utr_cds")
        d["ei"] = None if ei is None else str(ei)
        d["uc"] = None if uc is None else str(uc)
        d["dist_to_splice"] = _sf(rg.get("dist_to_splice"))
        d["rel_pos"] = _sf(rg.get("rel_transcript_pos"))
        sub = rg.get("substrate")
        if sub is not None:
            d["substrate_pre"] = 1.0 if "pre" in str(sub).lower() else 0.0
    try:
        ot = R.off_target(ctx)
    except Exception:
        ot = None
    if ot:
        d["has_off"] = 1.0
        d["n_hits"] = _sf(ot.get("n_hits"))
        d["max_bitscore"] = _sf(ot.get("max_bitscore"))
        d["n_perfect"] = _sf(ot.get("n_perfect_matches"))
    return d


def _assemble(ctxs, raws, ei_cats, uc_cats, want_names=True):
    N = len(ctxs)
    P = np.full((N, _MAXL), -1, dtype=np.int8)
    lens = np.zeros(N, np.float32)
    runs = np.zeros((N, 4), np.float32)
    motif = np.zeros((N, 4), np.float32)  # cpg, ucc, ggg, cccc
    chem = np.zeros((N, len(_CHEM)), np.float32)
    chem[:, 9] = np.nan   # ps_frac
    chem[:, 11] = np.nan  # gap_gc
    chem[:, 12] = np.nan  # wing5_gc
    chem[:, 13] = np.nan  # wing3_gc
    chem[:, 15] = np.nan  # gap_start_rel
    chem[:, 16] = np.nan  # gap_end_rel
    chem[:, 17] = np.nan  # gap_center_rel
    chem[:, 18] = np.nan  # gap_off_center
    P5 = np.full((N, _END_K), -1, dtype=np.int8)
    P3 = np.full((N, _END_K), -1, dtype=np.int8)
    chempos = np.zeros((N, _MAXL), np.float32)  # is DNA at pos j
    # seq stats
    gc5h = np.zeros(N, np.float32)   # 5'-half GC
    gc3h = np.zeros(N, np.float32)   # 3'-half GC
    pur5h = np.zeros(N, np.float32)
    pur3h = np.zeros(N, np.float32)
    ent_b = np.zeros(N, np.float32)
    ent_d = np.zeros(N, np.float32)
    selfstem = np.zeros(N, np.float32)
    e5din = np.zeros((N, 16), np.float32)  # end5 dinuc one-hots
    e3din = np.zeros((N, 16), np.float32)  # end3 dinuc one-hots
    din2idx = {d: i for i, d in enumerate(_DIN)}

    for i in range(N):
        c = ctxs[i]
        if not isinstance(c, dict):
            c = {}
        s = str(c.get("aso") or "").upper().replace("T", "U")
        Ls = len(s)
        lens[i] = Ls
        n = min(Ls, _MAXL)
        row = P[i]
        for j in range(n):
            row[j] = _B2I.get(s[j], -1)
        for j in range(min(_END_K, Ls)):
            P5[i, j] = _B2I.get(s[j], -1)
            P3[i, j] = _B2I.get(s[Ls - 1 - j], -1)
        # end dinucs
        if Ls >= 2:
            d5 = s[0:2]
            d3 = s[Ls - 2:Ls]
            if d5 in din2idx:
                e5din[i, din2idx[d5]] = 1.0
            if d3 in din2idx:
                e3din[i, din2idx[d3]] = 1.0
        # homopolymer runs
        best = [0, 0, 0, 0]
        cur = 0
        last = ""
        for ch in s:
            if ch == last:
                cur += 1
            else:
                last = ch
                cur = 1
            k = _B2I.get(ch, -1)
            if k >= 0 and cur > best[k]:
                best[k] = cur
        runs[i] = best
        motif[i, 0] = s.count("CG")
        motif[i, 1] = s.count("UCC")
        motif[i, 2] = 1.0 if "GGG" in s else 0.0
        motif[i, 3] = 1.0 if "CCCC" in s else 0.0
        # half-half stats
        if Ls > 0:
            half = Ls // 2
            h5 = s[:half] if half else ""
            h3 = s[Ls - half:] if half else ""
            if h5:
                gc5h[i] = (h5.count("G") + h5.count("C")) / float(len(h5))
                pur5h[i] = (h5.count("A") + h5.count("G")) / float(len(h5))
            if h3:
                gc3h[i] = (h3.count("G") + h3.count("C")) / float(len(h3))
                pur3h[i] = (h3.count("A") + h3.count("G")) / float(len(h3))
            # entropy
            bc = Counter(s)
            ent_b[i] = _shannon(bc)
            dc = Counter(s[k:k + 2] for k in range(Ls - 1))
            ent_d[i] = _shannon(dc)
            # self-stem
            selfstem[i] = _self_stem(s)
        # chemistry
        chm = c.get("aso_chemistry") or {}
        sugar = [str(t).upper() for t in (chm.get("sugar") or [])]
        bb = [str(t).upper() for t in (chm.get("backbone") or [])]
        nsu = len(sugar)
        chem[i, 0] = nsu
        chem[i, 14] = 1.0 if nsu else 0.0
        if nsu:
            w5 = 0
            for t in sugar:
                if t == "DNA":
                    break
                w5 += 1
            w3 = 0
            for t in reversed(sugar):
                if t == "DNA":
                    break
                w3 += 1
            gap_len = sum(1 for t in sugar if t == "DNA")
            chem[i, 1] = gap_len
            chem[i, 2] = gap_len / float(nsu)
            chem[i, 3] = w5
            chem[i, 4] = w3
            chem[i, 5] = sum(1 for t in sugar if t == "MOE")
            chem[i, 6] = sum(1 for t in sugar if t == "CET")
            chem[i, 7] = sum(1 for t in sugar if t == "OME")
            chem[i, 8] = sum(1 for t in sugar if t == "F")
            chem[i, 9] = (sum(1 for t in bb if t == "PS") / float(len(bb))) if bb else np.nan
            chem[i, 10] = float(len(set(sugar)))
            # gap position
            # find first and last DNA index
            first_dna = -1
            last_dna = -1
            for j, t in enumerate(sugar):
                if t == "DNA":
                    if first_dna < 0:
                        first_dna = j
                    last_dna = j
            if first_dna >= 0:
                chem[i, 15] = first_dna / float(nsu)
                chem[i, 16] = last_dna / float(nsu)
                gc_ = (first_dna + last_dna) / 2.0
                chem[i, 17] = gc_ / float(nsu)
                chem[i, 18] = abs(gc_ / float(nsu) - 0.5)
            # chempos: is DNA at position j
            for j, t in enumerate(sugar):
                if j < _MAXL:
                    chempos[i, j] = 1.0 if t == "DNA" else 0.0
            if nsu == Ls and Ls:
                gg = gk = wg5 = wk5 = wg3 = wk3 = 0
                for j2, t in enumerate(sugar):
                    ingc = 1 if s[j2] in "GC" else 0
                    if t == "DNA":
                        gk += 1
                        gg += ingc
                    else:
                        # wing side by whether before or after gap
                        if first_dna >= 0 and j2 < first_dna:
                            wk5 += 1
                            wg5 += ingc
                        else:
                            wk3 += 1
                            wg3 += ingc
                chem[i, 11] = (gg / float(gk)) if gk else np.nan
                chem[i, 12] = (wg5 / float(wk5)) if wk5 else np.nan
                chem[i, 13] = (wg3 / float(wk3)) if wk3 else np.nan

    valid = P >= 0
    vcnt = valid.sum(1).astype(np.float32)
    vcnt[vcnt < 1.0] = 1.0
    fA = (P == 0).sum(1).astype(np.float32) / vcnt
    fC = (P == 1).sum(1).astype(np.float32) / vcnt
    fG = (P == 2).sum(1).astype(np.float32) / vcnt
    fU = (P == 3).sum(1).astype(np.float32) / vcnt
    gcf = fC + fG
    pur = fA + fG
    gc_asym = gc5h - gc3h
    pur_asym = pur5h - pur3h

    # dinuc/trinuc
    a = P[:, :-1].astype(np.int32)
    b = P[:, 1:].astype(np.int32)
    ok2 = (a >= 0) & (b >= 0)
    idx2 = a * 4 + b
    rec = np.broadcast_to(np.arange(N, dtype=np.int64)[:, None], a.shape)
    cnt2 = np.bincount((rec[ok2] * 16 + idx2[ok2]), minlength=N * 16).reshape(N, 16).astype(np.float32)
    den2 = ok2.sum(1).astype(np.float32)
    den2[den2 < 1] = 1.0
    DI = cnt2 / den2[:, None]

    a3 = P[:, :-2].astype(np.int32)
    b3 = P[:, 1:-1].astype(np.int32)
    c3 = P[:, 2:].astype(np.int32)
    ok3 = (a3 >= 0) & (b3 >= 0) & (c3 >= 0)
    idx3 = a3 * 16 + b3 * 4 + c3
    rec3 = np.broadcast_to(np.arange(N, dtype=np.int64)[:, None], a3.shape)
    cnt3 = np.bincount((rec3[ok3] * 64 + idx3[ok3]), minlength=N * 64).reshape(N, 64).astype(np.float32)
    den3 = ok3.sum(1).astype(np.float32)
    den3[den3 < 1] = 1.0
    TRI = cnt3 / den3[:, None]

    OH = np.zeros((N, _MAXL, 4), np.float32)
    for bi in range(4):
        OH[:, :, bi] = (P == bi)
    POS = OH.reshape(N, _MAXL * 4)

    OH5 = np.zeros((N, _END_K, 4), np.float32)
    OH3 = np.zeros((N, _END_K, 4), np.float32)
    for bi in range(4):
        OH5[:, :, bi] = (P5 == bi)
        OH3[:, :, bi] = (P3 == bi)
    P5f = OH5.reshape(N, _END_K * 4)
    P3f = OH3.reshape(N, _END_K * 4)

    cols = []
    names = []

    def add(nm, col):
        cols.append(np.asarray(col, np.float32).reshape(N))
        if want_names:
            names.append(nm)

    add("seq_len", lens)
    add("seq_gc", gcf)
    add("seq_purine", pur)
    add("seq_frac_A", fA)
    add("seq_frac_C", fC)
    add("seq_frac_G", fG)
    add("seq_frac_U", fU)
    add("seq_gc_5half", gc5h)
    add("seq_gc_3half", gc3h)
    add("seq_gc_asym", gc_asym)
    add("seq_pur_5half", pur5h)
    add("seq_pur_3half", pur3h)
    add("seq_pur_asym", pur_asym)
    add("seq_ent_base", ent_b)
    add("seq_ent_dinuc", ent_d)
    add("seq_self_stem", selfstem)
    for bi, bn in enumerate(_BASES):
        add("seq_maxrun_" + bn, runs[:, bi])
    add("seq_cpg_count", motif[:, 0])
    add("seq_ucc_count", motif[:, 1])
    add("seq_has_GGG", motif[:, 2])
    add("seq_has_CCCC", motif[:, 3])
    for k, dn in enumerate(_DIN):
        add("dinuc_" + dn, DI[:, k])
    for k, tn in enumerate(_TRI):
        add("trinuc_" + tn, TRI[:, k])
    for j in range(_MAXL):
        for bi, bn in enumerate(_BASES):
            add("pos%02d_%s" % (j, bn), POS[:, j * 4 + bi])
    for j in range(_END_K):
        for bi, bn in enumerate(_BASES):
            add("pos5end_%d_%s" % (j, bn), P5f[:, j * 4 + bi])
            add("pos3end_%d_%s" % (j, bn), P3f[:, j * 4 + bi])
    for k, dn in enumerate(_DIN):
        add("end5_dinuc_" + dn, e5din[:, k])
        add("end3_dinuc_" + dn, e3din[:, k])
    for k, cn in enumerate(_CHEM):
        add("chem_" + cn, chem[:, k])
    for j in range(_MAXL):
        add("chempos_dna_%02d" % j, chempos[:, j])

    def rcol(key):
        return np.array([r.get(key, np.nan) for r in raws], np.float32)

    add("struct_has", rcol("has_struct"))
    for k in _STRUCT:
        add("struct_" + k, rcol(k))
    add("thermo_has", rcol("has_thermo"))
    add("thermo_dGint", rcol("dGint"))
    add("thermo_aso_mfe", rcol("aso_mfe"))
    add("thermo_aso_paired_frac", rcol("aso_paired_frac"))
    add("thermo_dg_overall", rcol("dg_overall"))
    add("region_has", rcol("has_region"))
    ds = rcol("dist_to_splice")
    add("region_dist_to_splice", ds)
    dsl = np.full(N, np.nan, np.float32)
    mds = np.isfinite(ds)
    dsl[mds] = np.log1p(np.abs(ds[mds]))
    add("region_dist_splice_abslog", dsl)
    add("region_rel_pos", rcol("rel_pos"))
    add("region_substrate_pre", rcol("substrate_pre"))
    ei = [r.get("ei") for r in raws]
    uc = [r.get("uc") for r in raws]
    for v in ei_cats:
        add("region_ei_" + _clean(v), np.array([1.0 if x == v else 0.0 for x in ei], np.float32))
    known = set(ei_cats)
    add("region_ei_other", np.array([1.0 if (x is not None and x not in known) else 0.0 for x in ei], np.float32))
    for v in uc_cats:
        add("region_uc_" + _clean(v), np.array([1.0 if x == v else 0.0 for x in uc], np.float32))
    knownu = set(uc_cats)
    add("region_uc_other", np.array([1.0 if (x is not None and x not in knownu) else 0.0 for x in uc], np.float32))
    add("off_has", rcol("has_off"))
    nh = rcol("n_hits")
    nhl = np.full(N, np.nan, np.float32)
    mnh = np.isfinite(nh)
    nhl[mnh] = np.log1p(np.maximum(nh[mnh], 0.0))
    add("off_n_hits_log", nhl)
    add("off_max_bitscore", rcol("max_bitscore"))
    add("off_n_perfect", rcol("n_perfect"))
    add("tgt_available", rcol("tgt_available"))
    add("tgt_window_gc", rcol("window_gc"))
    add("tgt_window_len", rcol("window_len"))
    tgt_site_gc = rcol("site_gc")
    add("tgt_site_gc", tgt_site_gc)
    add("tgt_site_pur", rcol("site_pur"))
    add("tgt_site_grun", rcol("site_grun"))
    add("tgt_site_crun", rcol("site_crun"))
    add("tgt_site_cpg", rcol("site_cpg"))
    add("tgt_site_gquad", rcol("site_gquad"))
    tgt_flank5_gc = rcol("flank5_gc")
    tgt_flank3_gc = rcol("flank3_gc")
    add("tgt_flank5_gc", tgt_flank5_gc)
    add("tgt_flank3_gc", tgt_flank3_gc)
    flank_gc_mean = (np.where(np.isfinite(tgt_flank5_gc), tgt_flank5_gc, 0.0) +
                     np.where(np.isfinite(tgt_flank3_gc), tgt_flank3_gc, 0.0)) / 2.0
    add("tgt_flank_gc_mean", flank_gc_mean.astype(np.float32))
    add("tgt_flank_gc_asym", (tgt_flank5_gc - tgt_flank3_gc).astype(np.float32))
    # nonlinear interactions
    upm = rcol("site_up_mean")
    dg = rcol("dGint")
    gaplen = chem[:, 1]
    gapfrac = chem[:, 2]
    wing5len = chem[:, 3]
    wing3len = chem[:, 4]
    add("nl_gc2", (gcf * gcf).astype(np.float32))
    add("nl_up2", (upm * upm).astype(np.float32))
    add("nl_dG2", (dg * dg).astype(np.float32))
    add("nl_up_x_dG", (upm * dg).astype(np.float32))
    add("nl_gc_x_dG", (gcf * dg).astype(np.float32))
    add("nl_len2", (lens * lens).astype(np.float32))
    add("nl_gc_x_len", (gcf * lens).astype(np.float32))
    add("nl_dG_x_len", (dg * lens).astype(np.float32))
    add("nl_gap_x_dG", (gaplen * dg).astype(np.float32))
    add("nl_gapfrac_x_dG", (gapfrac * dg).astype(np.float32))
    add("nl_up_x_gap", (upm * gaplen).astype(np.float32))
    add("nl_up_x_len", (upm * lens).astype(np.float32))
    add("nl_wing5_x_wing3", (wing5len * wing3len).astype(np.float32))
    add("nl_selfstem_x_dG", (selfstem * dg).astype(np.float32))
    add("nl_ent_x_gc", (ent_b * gcf).astype(np.float32))
    add("nl_gcasym_x_dG", (gc_asym * dg).astype(np.float32))
    add("nl_site_x_flank_gc", (tgt_site_gc * flank_gc_mean).astype(np.float32))
    add("nl_up_x_selfstem", (upm * selfstem).astype(np.float32))
    add("nl_gc_x_up", (gcf * upm).astype(np.float32))

    X = np.column_stack(cols).astype(np.float32) if cols else np.zeros((N, 0), np.float32)
    return X, names


def build_scorer(train):
    try:
        import aso_resources as R
    except Exception:
        R = None
    recs = [r for r in (train or []) if isinstance(r, dict) and isinstance(r.get("ctx"), dict)]
    if not recs:
        def score0(ctx):
            return 0.0
        score0.explain = lambda ctx: {"intercept": 0.0}
        score0.rules = lambda: "no training records"
        return score0

    ctxs = [r["ctx"] for r in recs]
    y = np.array([_sf(r.get("y"), 0.0) for r in recs], np.float64)
    sid = np.array([str(r.get("screen_id", "")) for r in recs])

    # within-screen rank target in [-1, +1]
    yr = np.zeros_like(y)
    for s in np.unique(sid):
        m = sid == s
        yy = y[m]
        n = yy.size
        if n < 2:
            yr[m] = 0.0
            continue
        # rank ties averaged
        order = np.argsort(yy, kind="mergesort")
        rk = np.empty(n, dtype=np.float64)
        rk[order] = np.arange(n)
        # break ties by averaging
        u, inv, cnt = np.unique(yy, return_inverse=True, return_counts=True)
        if (cnt > 1).any():
            # average rank per unique
            sum_rk = np.zeros_like(u, dtype=np.float64)
            np.add.at(sum_rk, inv, rk)
            avg = sum_rk / cnt
            rk = avg[inv]
        yr[m] = 2.0 * rk / (n - 1) - 1.0

    raws = [_resource_raw(R, c) for c in ctxs]
    ce = Counter(r["ei"] for r in raws if r["ei"] is not None)
    cu = Counter(r["uc"] for r in raws if r["uc"] is not None)
    ei_cats = [k for k, _ in ce.most_common(8)]
    uc_cats = [k for k, _ in cu.most_common(8)]

    X, names = _assemble(ctxs, raws, ei_cats, uc_cats, True)
    ok = np.isfinite(yr)
    Xf = X[ok]
    yf = yr[ok]
    sidf = sid[ok]
    F = X.shape[1]
    base_const = float(yf.mean()) if yf.size else 0.0

    booster = None
    coef = None
    mu = None
    sdv = None
    inter = base_const
    kind = "ridge"

    # Prefer LambdaRank if lightgbm available. Group by screen_id.
    try:
        import lightgbm as lgb
        # Sort by screen so groups are contiguous
        order_idx = np.argsort(sidf, kind="mergesort")
        Xs = Xf[order_idx]
        ys = yf[order_idx]
        ss = sidf[order_idx]
        # group sizes
        _, group_sizes = np.unique(ss, return_counts=True)
        # LambdaRank needs integer non-negative relevance grades. Quantize per-screen rank.
        # Map rank in [-1,+1] to grade 0..31.
        rel = np.clip(np.round((ys + 1.0) * 15.5), 0, 31).astype(np.int32)
        try:
            mdl = lgb.LGBMRanker(objective="lambdarank",
                                 n_estimators=900, learning_rate=0.04,
                                 num_leaves=63, min_child_samples=100,
                                 subsample=0.9, subsample_freq=1,
                                 colsample_bytree=0.7, reg_lambda=1.0,
                                 n_jobs=-1, verbose=-1,
                                 label_gain=list(range(32)))
            mdl.fit(Xs, rel, group=group_sizes)
            booster = mdl.booster_
            kind = "lightgbm_lambdarank"
            base_const = float(booster.predict(Xs[:1], pred_contrib=True)[0, -1])
        except Exception as e_rank:
            print("[solver] lambdarank failed:", e_rank)
            booster = None

        if booster is None:
            mdl = lgb.LGBMRegressor(objective="regression", n_estimators=800,
                                    learning_rate=0.04, num_leaves=63,
                                    min_child_samples=100, subsample=0.9,
                                    subsample_freq=1, colsample_bytree=0.7,
                                    reg_lambda=1.0, n_jobs=-1, verbose=-1)
            mdl.fit(Xf, yf)
            booster = mdl.booster_
            kind = "lightgbm_regression"
            base_const = float(booster.predict(Xf[:1], pred_contrib=True)[0, -1])
    except Exception as e:
        print("[solver] lightgbm unavailable:", e)
        booster = None

    if booster is None:
        try:
            from sklearn.linear_model import Ridge
            Xi = np.where(np.isfinite(Xf), Xf, 0.0).astype(np.float64)
            mu = Xi.mean(0)
            sdv = Xi.std(0)
            sdv[sdv < 1e-9] = 1.0
            Z = (Xi - mu) / sdv
            rg = Ridge(alpha=30.0)
            rg.fit(Z, yf)
            coef = rg.coef_.astype(np.float64)
            inter = float(rg.intercept_)
            kind = "ridge"
        except Exception:
            coef = np.zeros(F)
            mu = np.zeros(F)
            sdv = np.ones(F)
            inter = base_const
            kind = "constant"

    # Precompute rules() from training-set TreeSHAP importance.
    try:
        n = Xf.shape[0]
        sub = np.random.default_rng(0).choice(n, size=min(4000, n), replace=False)
        if booster is not None:
            C = booster.predict(Xf[sub], pred_contrib=True)[:, :-1]
        else:
            Z = (np.where(np.isfinite(Xf[sub]), Xf[sub], 0.0).astype(np.float64) - mu) / sdv
            C = Z * coef[None, :]
        mabs = np.abs(C).mean(0)
        msgn = C.mean(0)
    except Exception:
        mabs = np.zeros(F)
        msgn = np.zeros(F)
    order = np.argsort(-mabs)

    L = []
    L.append("ASO knockdown scorer — model=%s, %d fitted features, target=within-screen rank in [-1,+1]." % (kind, F))
    L.append("score(ctx) = constant intercept (%.4f) + sum over all PER-FEATURE contributions from explain(ctx)." % base_const)
    L.append("Positive mean_eff => higher feature value raises predicted (rank-normalized) knockdown potency.")
    L.append("")
    L.append("TOP 100 FITTED PER-FEATURE EFFECTS (mean|eff| desc):")
    for j in order[:100]:
        if mabs[j] <= 0:
            break
        L.append("  %-32s mean|eff|=%.4f mean_eff=%+.4f" % (names[j], mabs[j], msgn[j]))
    L.append("")
    L.append("GUIDE for ASO/target design (use explain(ctx) to pick the biggest negative contribution to fix):")
    L.append(" * Prefer target sites with high struct_site_up_mean / site_up5 / site_up3 (single-stranded, accessible)")
    L.append(" * Aim for strong duplex: more negative thermo_dGint")
    L.append(" * Balance seq_gc near ~0.5 (nl_gc2 curvature penalizes extremes)")
    L.append(" * Avoid seq_has_GGG / seq_has_CCCC and long homopolymer runs (seq_maxrun_*)")
    L.append(" * Minimize seq_self_stem (internal hairpins compete with target binding)")
    L.append(" * Maintain sequence complexity: high seq_ent_base / seq_ent_dinuc")
    L.append(" * Lower off_n_hits_log / off_n_perfect burdens is better")
    L.append(" * Prefer favorable region_uc_* / region_ei_* categories and moderate region_dist_to_splice")
    L.append(" * Chemistry: check chem_gap_len, wing lengths, chem_ps_frac; centered gap (chem_gap_center_rel ~0.5) canonical")
    L.append(" * Target-site composition: tgt_site_gc balanced; avoid tgt_site_gquad (competing G-quadruplexes)")
    L.append(" * End identity matters: pos5end_0_* and pos3end_0_* — terminal base + end dinucleotides drive stability")
    L.append(" * explain(ctx) exposes contribution of each named feature so an agent can pick the biggest negative one to fix")
    rules_text = "\n".join(L)

    def _row(ctx):
        c = ctx if isinstance(ctx, dict) else {}
        raw = _resource_raw(R, c)
        X1, _ = _assemble([c], [raw], ei_cats, uc_cats, False)
        return X1[0]

    def explain(ctx):
        try:
            row = _row(ctx)
            if booster is not None:
                pc = booster.predict(row.reshape(1, -1), pred_contrib=True)[0]
                out = {names[j]: float(pc[j]) for j in range(F)}
                out["intercept"] = float(pc[-1])
                return out
            else:
                z = (np.where(np.isfinite(row), row, 0.0).astype(np.float64) - mu) / sdv
                vals = coef * z
                out = {names[j]: float(vals[j]) for j in range(F)}
                out["intercept"] = float(inter)
                return out
        except Exception:
            return {"intercept": float(base_const)}

    def score(ctx):
        try:
            return float(sum(explain(ctx).values()))
        except Exception:
            return float(base_const)

    try:
        print("[solver] kind=%s n_feat=%d n_train=%d" % (kind, F, len(yf)))
    except Exception:
        pass

    score.explain = explain
    score.rules = lambda: rules_text
    return score
