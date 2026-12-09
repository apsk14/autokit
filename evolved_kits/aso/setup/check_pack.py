"""Check a target pack before handing it to the kit.

The kit holds no target: ASO_TARGET_PACK supplies one. A pack that is merely INCOMPLETE
does not always fail loudly -- drop offtarget_premrna_table.json and the kit still scores,
with ot_worst_dg = None -- so this checks for presence, shape and that silent case.

    python check_pack.py /abs/path/to/pack

Every requirement below was measured against the kit, not read off the code.
"""
import json, os, sys

# name -> (required?, what it is, what happens without it)
SPEC = {
    "target.json":       (True,  "label, frame, length, exons, ASO length range", "the kit cannot place a site"),
    "target_card.json":  (True,  "exon/CDS coordinates Transcript.load reads",    "Transcript.load fails"),
    "genomic.txt":       (True,  "the pre-mRNA bases, 5'->3'",                    "no sequence"),
    "cdna.txt":          (True,  "the mature mRNA bases",                         "scoring raises"),
    "margin_table.json": (True,  "on- vs off-target dG per (start, len)",         "scoring raises"),
    "margin_table_nofilter.json": (True, "unfiltered margin, one value per legal cell", "scoring raises"),
    "margin_premrna_table.json":  (True, "pre-mRNA margin; needed for ASO_MARGIN_KEY=margin_premrna", "margin_premrna is unavailable"),
    "resources.pkl":     (True,  "RNAup/accessibility cache keyed per site",      "falls through to a live blastn and dies: this file is what keeps the kit OFFLINE, not a speed-up"),
    "offtarget_premrna_table.json": (False, "worst-case off-target dG per cell",   "SILENT: the kit scores with ot_worst_dg = None"),
    "PACK.json":         (False, "manifest of the above, for checksumming",        "nothing; this file is for whoever ships the pack"),
}

def main(pack):
    if not os.path.isdir(pack):
        sys.exit(f"not a directory: {pack}")
    if not os.path.isabs(pack):
        print("  WARN  pass an ABSOLUTE path: selftest check 6 compares opened files\n"
              "        against ASO_TARGET_PACK as given, so a relative path makes\n"
              "        legitimate pack reads look external.")
    bad = []
    for name, (req, what, without) in SPEC.items():
        if os.path.exists(os.path.join(pack, name)):
            print(f"  ok    {name:30s} {what}")
        elif req:
            print(f"  FAIL  {name:30s} MISSING -- {without}")
            bad.append(name)
        else:
            print(f"  warn  {name:30s} missing -- {without}")

    # shape of the two small files, and the grid the tables must cover
    try:
        spec = json.load(open(os.path.join(pack, "target.json")))
        need = {"label", "frame", "length", "exons", "lengths"}
        miss = need - set(spec)
        print(f"  {'ok   ' if not miss else 'FAIL '} target.json keys"
              f"{'' if not miss else ' MISSING ' + str(sorted(miss))}"
              f"   label={spec.get('label')!r} length={spec.get('length')} "
              f"exons={len(spec.get('exons', []))} lengths={spec.get('lengths')}")
        if miss: bad += sorted(miss)
        lo, hi = spec["lengths"]
        cells = sum(max(0, e - s - L + 1) for s, e in spec["exons"] for L in range(lo, hi + 1))
        print(f"  note  the tables should hold {cells} exonic cells "
              f"(every (start, len) inside an exon); a cell the kit asks for and the\n"
              f"        table lacks is a crash under ASO_REQUIRE_TABLES=1, the kit's default.")
    except Exception as e:
        print(f"  FAIL  target.json unreadable: {type(e).__name__}: {e}"); bad.append("target.json")

    print("\n" + ("PACK OK" if not bad else f"PACK INCOMPLETE: {len(bad)} problem(s)"))
    return 1 if bad else 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
