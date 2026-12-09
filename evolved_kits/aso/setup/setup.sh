#!/usr/bin/env bash
# One command to make ../kit/ runnable. Idempotent, offline, no data.
#
# This installs the environment and proves the kit is intact. It does NOT give the kit a
# target: the kit holds none by design (see ../kit/search/target.py), so scoring a real
# molecule needs a pack, and the pack the reported runs used is experiment material and
# lives in ../../../experiments/aso/. See README.md.
set -euo pipefail
cd "$(dirname "$0")"
SETUP="$PWD"; KIT="$(cd ../kit && pwd)"; EXT="${ASO_EXTERNAL:-$(cd .. && pwd)/external}"
mkdir -p "$EXT"
PY="$EXT/venv/bin/python"

echo "== 1/2  python environment  ->  $EXT/venv"
PYVER=$(sed -n 's/^requires-python *= *"==\([0-9.]*\)\.\*"/\1/p' pyproject.toml)
[ -n "$PYVER" ] || { echo "could not read requires-python from pyproject.toml" >&2; exit 1; }
if [ ! -x "$PY" ]; then
  command -v uv >/dev/null || { echo "need uv: https://docs.astral.sh/uv/" >&2; exit 1; }
  uv venv --python "$PYVER" "$EXT/venv" >/dev/null
  uv pip install --python "$PY" -r pyproject.toml >/dev/null
fi
echo "   ok  python $PYVER, pins from pyproject.toml"

echo "== 2/2  the kit is intact and its models load"
cd "$KIT"
"$PY" - "$KIT" <<'EOF'
import hashlib, json, os, pickle, re, runpy, sys
KIT = sys.argv[1]
fail = []

# (a) every shipped file is the file that shipped
prov = json.load(open(f"{KIT}/PROVENANCE.json"))
bad = [f for f, m in prov["files"].items()
       if hashlib.sha256(open(f"{KIT}/{f}", "rb").read()).hexdigest() != m["sha256"]]
print(f"   ok  {len(prov['files'])} files match PROVENANCE.json" if not bad
      else f"   FAIL  {len(bad)} file(s) differ: {bad[:4]}")
fail += bad

# (b) the folding engine the off-target objective needs
import RNA
s, e = RNA.fold("GGGGAAAACCCC")
ok = (s == "((((....))))")
print(f"   ok  ViennaRNA {RNA.__version__} folds" if ok else "   FAIL  ViennaRNA")
if not ok: fail.append("vienna")

# (c) each evolved program renders its OWN fitted state, and that render is the one
#     shipped in state/FITTED_STATE.md. Memory addresses in repr() are normalised --
#     they are the only thing that varies between runs.
sys.path.insert(0, KIT)
shipped = open(f"{KIT}/state/FITTED_STATE.md").read()
norm = lambda t: re.sub(r"0x[0-9a-f]+", "0xADDR", t)
for prog, st in (("potency", "potency_state.pkl"), ("tox", "tox_state.pkl")):
    pdir = f"{KIT}/programs/{prog}"
    sys.path.insert(0, pdir)
    blob = pickle.load(open(f"{KIT}/state/{st}", "rb"))
    state = blob["state"] if isinstance(blob, dict) and "state" in blob else blob
    out = runpy.run_path(f"{pdir}/render.py")["render"](state)
    ok = norm(out.strip()) in norm(shipped)
    print(f"   ok  {prog}: render of its state matches state/FITTED_STATE.md"
          f"  ({len(out.splitlines())} lines)" if ok
          else f"   FAIL  {prog}: render does not match state/FITTED_STATE.md")
    if not ok: fail.append(prog)

sys.exit(1 if fail else 0)
EOF

echo
echo "SETUP OK"
echo
echo "The environment is installed and the kit is intact. To score a molecule the kit needs"
echo "a target pack -- it holds none. Check one with:"
echo
echo "    python check_pack.py /abs/path/to/pack      # what a pack must contain"
echo
if [ -x "$SETUP/../../../experiments/aso/verify.sh" ]; then
  echo "A ready-made pack and the kit's full six-check selftest:"
  echo
  echo "    cd ../../../experiments/aso && ./verify.sh"
else
  echo "The reported run's target pack ships in experiments/, which is not in this release"
  echo "yet -- see the repository README. Until then you supply your own: README.md lists"
  echo "every file a pack must contain, what computes it, and which omission fails"
  echo "SILENTLY. Then export ASO_TARGET_PACK as an ABSOLUTE path."
  echo
  echo "Note the kit's own error message points at scripts/build_target_pack.py, which"
  echo "does NOT ship -- and upstream it anonymises an existing transcript cache rather"
  echo "than building one. It is not the path from a gene name to a pack."
fi
