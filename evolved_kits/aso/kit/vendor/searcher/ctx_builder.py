"""Build the `ctx` dict the surrogate scores, for an ARBITRARY pre-mRNA position -- reproducing the
dataset's ctx schema exactly, so a novel candidate is scored the same way a measured one was.

This builds the SEQUENCE/CHEMISTRY/POSITION part of ctx from the Transcript. Derived features that
the surrogate pulls from `aso_resources` (structure, off-target, thermo, accessibility) are injected
separately once the feature pipeline is wired in (see build_status). The __main__ validates the
built ctx field-by-field against the real dataset ctx for a measured ASO.
"""
import os


def build_ctx(t, pos, screen_id="search", conditions=None):
    """ctx for a fixed-chemistry ASO at pre-mRNA start `pos` on transcript `t`."""
    L = t.aso_len
    mp = t.mature_pos(pos)
    binding_pre = (pos, pos + L)
    binding_mat = (mp, mp + L) if mp is not None else None
    # mature window if exonic (whole ASO inside one exon), else empty (intronic -> pre only)
    mat_win = None
    if mp is not None and t.mature_pos(pos + L - 1) == mp + L - 1:
        lo, hi = max(0, mp - 150), mp + L + 150
        mat_win = t.mature[lo:hi]
    target = {
        "available": "True",
        "gene": t.gene,
        "transcript_id": t.transcript_id,
        "substrate": "either" if mp is not None else "pre_mRNA",
        "binding_in_pre_mrna": binding_pre,
        "binding_in_mature_mrna": binding_mat,
        "pre_mrna_len": len(t.pre),
        "mature_mrna_len": len(t.mature),
        "exons_in_pre_mrna": [tuple(e) for e in t.exons],
        "cds_in_pre_mrna": tuple(t.card["cds_in_pre_mrna"]),
        "cds_in_mature_mrna": tuple(t.cds_mature),
    }
    return {
        "aso": t.aso(pos),
        "aso_chemistry": t.card["aso_chemistry"],
        "target": target,
        "conditions": conditions if conditions is not None else t.card.get("conditions"),
        "screen_id": screen_id,
        "rna_context": {"pre_mrna": t.window(pos, half=150), "mature_mrna": mat_win},
    }


if __name__ == "__main__":
    import pickle
    from transcript import Transcript
    HERE = os.path.dirname(os.path.abspath(__file__))
    t = Transcript.load(os.path.join(HERE, "cache", "psd3"))
    te = pickle.load(open("/path/to/LASO/helicase_test.pkl", "rb"))
    b = te["test_bundles"]
    sid = [s for s in te["test_ids"] if s.endswith("US20230167446A1_table_00002.xml")][0]
    # pick a measured ASO with a pre-mRNA position, rebuild its ctx from the transcript, compare
    for c in b[sid]["ctx"]:
        bp = c["target"].get("binding_in_pre_mrna")
        if isinstance(bp, (tuple, list)):
            pos = int(bp[0])
            break
    mine = build_ctx(t, pos)
    print(f"pos {pos}")
    print(f"  aso match:        {mine['aso'] == c['aso']}   ({mine['aso']})")
    print(f"  pre-window match: {mine['rna_context']['pre_mrna'] == c['rna_context']['pre_mrna'].upper().replace('T','U')}")
    print(f"  mat-window match: {mine['rna_context']['mature_mrna'] == c['rna_context']['mature_mrna'].upper().replace('T','U')}")
    print(f"  binding_pre:  mine={mine['target']['binding_in_pre_mrna']} data={c['target'].get('binding_in_pre_mrna')}")
    print(f"  binding_mat:  mine={mine['target']['binding_in_mature_mrna']} data={c['target'].get('binding_in_mature_mrna')}")
    print(f"  dataset ctx keys: {sorted(c.keys())}")
    print(f"  built   ctx keys: {sorted(mine.keys())}")
