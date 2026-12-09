#!/usr/bin/env bash
# One command to make ../kit/ runnable.
#
#   ./setup.sh
#
# No network, no dataset, a few seconds. The kit carries a fitted model rather than the
# data it was fit on: kit/fitted_state_seed0.pkl is 553 KB, and scoring from it is the
# whole of what the kit does.
#
# This script does nothing else on purpose. Fetching the landscape, scoring proposals
# against true labels, reproducing a search -- that is experimental apparatus and lives in
# ../../../experiments/tfbind/, which calls this kit rather than the other way round.
#
# The venv lands in ../external/ (override with TFBIND_EXTERNAL=/somewhere). Nothing is
# ever written inside ../kit/: that folder is the preserved artifact.
set -euo pipefail
cd "$(dirname "$0")"
KIT="$(cd ../kit && pwd)"; RECORD="$PWD/kit_state.json"
EXT="${TFBIND_EXTERNAL:-$(cd .. && pwd)/external}"

say() { printf '\n== %s\n' "$1"; }
mkdir -p "$EXT"

# --- 1. Python ---------------------------------------------------------------
# Pins live in pyproject.toml, not here. If you manage Python environments your own way,
# that file is all you need from this script.
say "1/2  python environment -> $EXT/venv"
command -v uv >/dev/null || { echo "need uv: https://docs.astral.sh/uv/"; exit 1; }
PY_VER="$(sed -n 's/^requires-python *= *"==\([0-9.]*\)\.\*"/\1/p' pyproject.toml)"
if [ ! -x "$EXT/venv/bin/python" ]; then
    uv venv --python "${PY_VER:?could not read requires-python from pyproject.toml}" "$EXT/venv" >/dev/null
    uv pip install --quiet --python "$EXT/venv/bin/python" -r pyproject.toml
fi
PY="$EXT/venv/bin/python"
"$PY" -c "import numpy, scipy" && echo "   ok  python $PY_VER, pins from pyproject.toml"

# --- 2. The fitted state -----------------------------------------------------
# sha256 against the recorded one, then have the kit describe what it holds and compare
# that description to the FITTED_STATE.md the kit ships -- every coefficient group, to
# four decimals. If those agree, this is the model the paper's numbers came from.
say "2/2  verify the fitted state"
( cd "$KIT" && "$PY" - "$RECORD" <<'EOF'
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np

side = json.loads(Path(sys.argv[1]).read_text())
pkl = Path(side["file"])            # cwd is the kit
blob = pkl.read_bytes()
got = hashlib.sha256(blob).hexdigest()
if got != side["sha256"]:
    raise SystemExit(f"   sha256 MISMATCH\n     file     {got}\n     recorded {side['sha256']}")
print(f"   ok  {pkl.name}  {len(blob)/1e3:.0f} KB  sha256 matches "
      f"({side['task']}, rung p{side['rung']:g}, fit seed {side['fit_seed']}, "
      f"{side['fit_classes']:,} classes)")

sys.path.insert(0, ".")
import render, solver
state = pickle.loads(blob)

body = render.render(state).strip().splitlines()
ship = Path("FITTED_STATE.md").read_text().strip().splitlines()
head = next((i for i, l in enumerate(ship) if l == body[0]), None)
if head is None or ship[head:] != body:
    raise SystemExit("   the kit's description of this state DIFFERS from its own "
                     "FITTED_STATE.md")
print(f"   ok  the kit's own render of it is identical to kit/FITTED_STATE.md, "
      f"{len(body)} lines")

x = np.random.default_rng(7).integers(0, 4, size=(256, side["seq_len"])).astype(np.uint8)
s = np.asarray(solver.score(x, state, np.random.default_rng(0)), dtype=float)
if s.shape != (256,) or not np.isfinite(s).all():
    raise SystemExit(f"   score() returned {s.shape}, finite={np.isfinite(s).all()}")
print(f"   ok  scores 256 arbitrary sequences from the state alone, "
      f"range [{s.min():.3f}, {s.max():.3f}]")
EOF
) || exit 1

cat <<EOF

SETUP OK
  env     $EXT/venv/bin/python
  state   kit/fitted_state_seed0.pkl

Score sequences:
  cd $KIT && $PY -c "
  import sys, pickle, numpy as np; sys.path.insert(0, '.')
  import solver
  state = pickle.load(open('fitted_state_seed0.pkl', 'rb'))
  x = np.random.default_rng(0).integers(0, 4, size=(8, 8)).astype('uint8')
  print(solver.score(x, state, np.random.default_rng(0)))"

x is (n, 8) over 0..3, not strings. See README.md.
EOF
