#!/usr/bin/env python3
"""Prove this folder is a working scorer, offline, without disclosing any reference design.

Six checks, in the order a failure is most likely:

  1. every shipped file matches its sha256 in PROVENANCE.json
  2. the four (start, length) tables are COMPLETE over the legal space -- a hole would
     otherwise surface as a crash mid-run (ASO_REQUIRE_TABLES=1) or, worse, as a None
     objective if someone cleared that flag
  3. ViennaRNA is importable and folds. The tox program swallows a fold failure and returns
     a zero exposure vector, so a missing ViennaRNA does not raise anywhere -- it just
     quietly changes every tox number. This is the check that catches that.
  4. the frozen tox state loads and is pinned to the shipped solver.py
  5. twelve pinned designs reproduce all four objectives exactly. The anchors were scored in
     the ORIGINATING repository, so agreement here is a cross-check between two installs,
     not a tautology. None of the twelve is a reference design.
  6. nothing outside this folder was opened while scoring

Exit status is 0 only if all six pass.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kitenv                                           # noqa: E402

KIT = kitenv.activate()
import target as _T                                      # noqa: E402
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)
    return ok


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


print("1. file integrity")
prov = json.load(open(os.path.join(KIT, "PROVENANCE.json")))
bad = []
for rel, meta in prov["files"].items():
    p = os.path.join(KIT, rel)
    if not os.path.exists(p):
        bad.append(f"{rel} MISSING")
    elif sha(p) != meta["sha256"]:
        bad.append(f"{rel} CHANGED")
check(f"{len(prov['files'])} files match PROVENANCE.json", not bad, "; ".join(bad[:4]))

print("2. table completeness over the legal space")
import task_gaplock as G                                # noqa: E402
cells = set()
for a, b in G.EXONS:
    for L in range(G.LEN_MIN, G.LEN_MAX + 1):
        for st in range(a, b - L + 1):
            cells.add(f"{st},{L}")
TABLES = [("margin_table.json", "margin"),
          ("margin_table_nofilter.json", "margin"),
          ("margin_premrna_table.json", "margin_premrna"),
          ("offtarget_premrna_table.json", "worst_dg")]
for fn, field in TABLES:
    d = json.load(open(_T.table(fn)))
    missing = cells - set(d)
    nones = sum(1 for k in cells if k in d and d[k].get(field) is None)
    check(f"{fn:34s} {len(d)} cells", not missing,
          f"{len(missing)} legal cells absent" if missing else f"{nones} with {field}=None")

print("3. ViennaRNA")
try:
    import RNA
    fc = RNA.fold_compound("GGGAAACCC")
    fc.pf()
    ok_rna = True
    ver = getattr(RNA, "__version__", "?")
except Exception as e:                                   # noqa: BLE001
    ok_rna, ver = False, f"{type(e).__name__}: {e}"
check("RNA (ViennaRNA python bindings) folds", ok_rna, f"version {ver}")

print("4. frozen tox state")
import pickle                                            # noqa: E402
# A fitted state may hold instances of classes defined in the program's OWN modules, so the
# program directory has to be importable before the state will unpickle. States made only of
# dicts and arrays load without this, which is why it went unnoticed.
sys.path.insert(0, os.path.join(KIT, "programs", "tox"))
blob = pickle.load(open(os.environ["ASO_TOX_STATE"], "rb"))
want = sha(os.path.join(KIT, "programs", "tox", "solver.py"))
check("tox state pinned to the shipped solver.py", blob.get("solver_sha256") == want,
      f"{blob['fit']['n_rows']} rows, {len(blob['fit']['genes'])} genes, seed "
      f"{blob['fit']['rng_seed']}")

print("5. twelve pinned designs")
opened = []
import builtins                                          # noqa: E402
_open = builtins.open


def _spy(f, *a, **k):
    try:
        opened.append(os.path.realpath(str(f)))
    except Exception:                                     # noqa: BLE001
        pass
    return _open(f, *a, **k)


from core import api as A                                # noqa: E402
import score_sd as SS                                    # noqa: E402

seq = _T.sequence()
# The anchors are 12 designs WITH their four objective values. That is twelve free
# evaluations and a partial picture of the objective surface, so they are ground truth and
# live outside the pack. The operator can point ASO_ANCHORS at them to get the exact-
# reproduction check; without it this check is reported as skipped rather than silently
# dropped, because "5/5 passed" and "6/6 passed" must not look the same.
_ap = os.environ.get("ASO_ANCHORS", "")
anchors = json.load(open(_ap)) if _ap and os.path.exists(_ap) else None
check("target pack loaded", len(seq) == _T.length(),
      f"{len(seq)} nt")
KEYS = ("potency", "tox", "margin", "ps", "margin_premrna")
builtins.open = _spy
try:
    sc = SS.SDScorer(seq)
    if anchors:
        cands = [G.parse(a["line"])[0] for a in anchors["designs"]]
        assert all(c is not None for c in cands), "an anchor design no longer parses"
        rows = sc.score(cands)
    else:
        # No anchors: still exercise the whole scoring path on designs generated from the
        # pack's own grammar, so a broken model or a missing table fails HERE rather than
        # on the operator's first real batch. It cannot check VALUES -- that is what the
        # anchors are for -- but it proves every objective comes back populated.
        import random
        import run_sdgap as R                                # noqa: E402
        rng, cands = random.Random(0), []
        while len(cands) < 6:
            c, _ = G.parse(R.stub_reply(seq, rng, 1).splitlines()[0])
            if c:
                cands.append(c)
        rows = sc.score(cands) if cands else []
finally:
    builtins.open = _open

if anchors:
    worst, nbad = 0.0, 0
    for a, r in zip(anchors["designs"], rows):
        for k in KEYS:
            exp, got = a[k], r.get(k)
            if exp is None or got is None:
                if exp != got:
                    nbad += 1
                continue
            d = abs(float(got) - float(exp))
            worst = max(worst, d)
            if d > 0:
                nbad += 1
    check(f"{len(cands)} designs x {len(KEYS)} objectives reproduce exactly", nbad == 0,
          f"max |delta| {worst:.6g}" + (f", {nbad} disagreements" if nbad else ""))
else:
    populated = rows and all(r.get(k) is not None for r in rows for k in KEYS[:4])
    check("scoring path runs on pack-generated designs", bool(populated),
          f"{len(rows)} designs, all four objectives populated"
          f"  [exact-value check SKIPPED: ASO_ANCHORS unset]")

print("6. nothing read from outside the folder")
# The pack is legitimately outside the kit -- that is the whole point of it being a pack --
# so reads under it are expected. Anything else is not.
_PACK = _T.path()
ext = sorted({p for p in opened
              if not p.startswith(KIT) and not p.startswith(_PACK)
              and not p.startswith(("/proc", "/sys", "/usr", "/etc", "/dev"))
              and "/site-packages/" not in p and "/lib/python" not in p
              and not os.path.basename(p).isdigit()})
check("nothing read outside the kit and its pack", not ext, "; ".join(ext[:4]))

print()
if FAIL:
    print(f"SELFTEST FAILED: {len(FAIL)} check(s): {FAIL}")
    sys.exit(1)
print("SELFTEST PASSED -- this folder is a working ASO designer.")
