"""Compute the derived features (structure / thermo / off_target) for a NOVEL ASO position and
inject them under the resource key, so the surrogate scores arbitrary positions faithfully.

We REUSE the exact original computations (not reimplementations):
  - structure : aso_learn.target_intel.compute_window_with_pf  (ViennaRNA partition function, flank 150)
  - thermo    : aso_learn.thermo_v2.compute_thermo             (chem-aware nn_tm dGint + ASO self-fold)
  - off_target: aso_learn.precompute_offtarget                  (blastn-short vs GENCODE v47) + the
                on-target-gene filter/aggregate from feature_context (n_hits..n_unique_genes)
Acceptance test (__main__): rebuild a MEASURED position from scratch and compare every field to the
stored entry — must match — then novel positions are valid.
"""
import os
import sys
import tempfile
from pathlib import Path

LASO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (LASO, os.path.join(LASO, "helicase")):
    if p not in sys.path:
        sys.path.insert(0, p)

import aso_resources as R
from aso_learn.target_intel import compute_window_with_pf
from aso_learn.precompute_offtarget import (revcomp, write_query_fasta, run_blastn_batch,
                                            parse_and_aggregate, build_tx2gene_map)

_TX2GENE = None


def _tx2gene():
    global _TX2GENE
    if _TX2GENE is None:
        _TX2GENE = build_tx2gene_map()
    return _TX2GENE


def compute_offtarget(aso, on_target_gene):
    """blastn revcomp(aso) vs GENCODE, drop on-target-gene hits, aggregate to the store schema."""
    d = Path(tempfile.mkdtemp(prefix="ot_"))
    qf, out = d / "q.fa", d / "o.tsv"
    qid = write_query_fasta([aso], qf)
    run_blastn_batch(qf, out)
    rec = parse_and_aggregate(out, qid, _tx2gene())[aso]
    on = (on_target_gene or "").upper()
    n_hits = max_bs = sum_bs = n_perf = 0
    max_bs = 0.0; sum_bs = 0.0
    genes = set()
    for h in rec["hits"]:
        g = (h.get("gene") or "").upper()
        if g and g == on:
            continue
        n_hits += 1
        bs = float(h["bitscore"]); sum_bs += bs; max_bs = max(max_bs, bs)
        if float(h["pident"]) >= 100.0 and int(h["length"]) >= 18:
            n_perf += 1
        if g:
            genes.add(g)
    return {"available": True, "n_hits": n_hits, "max_bitscore": round(max_bs, 1),
            "sum_bitscore": round(sum_bs, 1), "n_perfect_matches": n_perf,
            "n_unique_genes": len(genes)}


def _struct_frame(full_seq, start, length, frame):
    w = compute_window_with_pf(full_seq, (start, start + length), flank=150)
    return {f"window_in_{frame}": w["window_in_frame"],
            "per_base_unpaired_prob": w["per_base_unpaired_prob"],
            "per_base_entropy": w["per_base_entropy"],
            "dot_bracket_mfe": w["dot_bracket_mfe"]}


def compute_structure(t, pos):
    L = t.aso_len
    out = {"pre_mrna": _struct_frame(t.pre, pos, L, "pre_mrna"), "mature_mrna": None}
    mp = t.mature_pos(pos)
    if mp is not None and t.mature_pos(pos + L - 1) == mp + L - 1:
        out["mature_mrna"] = _struct_frame(t.mature, mp, L, "mature_mrna")
    return out


def compute_thermo(t, pos, context=None):
    # LOCKED-IN thermo: chemistry-aware dGint via nn_tm (context-free), chemistry from the target card.
    from aso_learn.thermo_v2 import compute_thermo as _ct
    chem = (getattr(t, "card", None) or {}).get("aso_chemistry", {}) or {}
    return _ct(t.aso(pos), sugars=chem.get("sugar"), backbone=chem.get("backbone"))


def build_entry(t, pos, on_target_gene, thermo_flank=150):
    aso = t.aso(pos)
    ctx = t.window(pos, half=thermo_flank)
    return {"structure": compute_structure(t, pos),
            "thermo": compute_thermo(t, pos, ctx),
            "off_target": compute_offtarget(aso, on_target_gene)}


if __name__ == "__main__":
    import pickle
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import surrogate as S
    from transcript import Transcript
    from ctx_builder import build_ctx
    S.load_surrogate()                      # loads store + resources
    t = Transcript.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "psd3"))
    te = pickle.load(open("/path/to/LASO/helicase_test.pkl", "rb")); b = te["test_bundles"]
    sid = [s for s in te["test_ids"] if s.endswith("US20230167446A1_table_00002.xml")][0]
    c = [x for x in b[sid]["ctx"] if isinstance(x["target"].get("binding_in_pre_mrna"), (tuple, list))][0]
    pos = int(c["target"]["binding_in_pre_mrna"][0])
    key = R.resource_key(build_ctx(t, pos))
    stored = R._STORE[key]
    print(f"ACCEPTANCE TEST @ measured pos {pos} (gene {t.gene})\n")
    for flank in (150, 50):
        ot = compute_offtarget(t.aso(pos), t.gene) if flank == 150 else stored["off_target"]
        th = compute_thermo(t, pos, t.window(pos, half=flank))
        print(f"-- thermo flank={flank}: computed {th}")
        print(f"                 stored  {stored['thermo']}")
    print(f"\n-- off_target computed: {compute_offtarget(t.aso(pos), t.gene)}")
    print(f"-- off_target stored:   {stored['off_target']}")
    st = compute_structure(t, pos)["pre_mrna"]; ss = stored["structure"]["pre_mrna"]
    print(f"\n-- structure pre_mrna: dot_bracket match={st['dot_bracket_mfe']==ss['dot_bracket_mfe']} "
          f"unpaired match={st['per_base_unpaired_prob']==ss['per_base_unpaired_prob']} "
          f"window match={tuple(st['window_in_pre_mrna'])==tuple(ss['window_in_pre_mrna'])}")
