#!/usr/bin/env bash
# One command to make ../kit/ runnable. Idempotent: re-running skips finished steps.
#
# Everything lands in ../external/ (override with INV_RNA_EXTERNAL). Nothing is written
# into ../kit/ -- it is a preserved artifact, and an agent reads it, so it stays as shipped.
set -euo pipefail
cd "$(dirname "$0")"
SETUP="$PWD"
KIT="$(cd ../kit && pwd)"
EXT="${INV_RNA_EXTERNAL:-$(cd .. && pwd)/external}"
mkdir -p "$EXT"

say() { printf '\n== %s\n' "$*"; }

# --- 1. Python ---------------------------------------------------------------
# Pins live in pyproject.toml, not here. If you manage Python environments your own way,
# that file is all you need from this script -- the rest of it is the part pip cannot do.
say "1/4  python environment -> $EXT/venv"
PY_VER="$(sed -n 's/^requires-python *= *"==\([0-9.]*\)\.\*"/\1/p' pyproject.toml)"
if [ ! -x "$EXT/venv/bin/python" ]; then
    uv venv --python "${PY_VER:?could not read requires-python from pyproject.toml}" "$EXT/venv" >/dev/null
    uv pip install --quiet --python "$EXT/venv/bin/python" -r pyproject.toml
fi
"$EXT/venv/bin/python" -c "import numpy, scipy, RNA" && echo "   ok  python $PY_VER, pins from pyproject.toml"

# --- 2. The judge: ViennaRNA 1.8.5 ------------------------------------------
# NOT the ViennaRNA package above, which is 2.x and a different energy model. Eterna100 V1
# is defined against 1.8.5; install only 2.x and the kit folds everything and reports solves
# the benchmark does not accept.
say "2/4  ViennaRNA 1.8.5 (the judge)"
VER=ViennaRNA-1.8.5
SHA256=f4e2d94beaf77165e8321758e4ab0ad1c5d49879cefa12e48b07d09ed2d0ecf9
LIB="$EXT/third_party/$VER/build/lib/libRNA.so"
if [ ! -f "$LIB" ]; then
    mkdir -p "$EXT/third_party"; cd "$EXT/third_party"
    if [ ! -d "$VER" ]; then
        wget -q "https://www.tbi.univie.ac.at/RNA/download/sourcecode/1_8_x/$VER.tar.gz"
        echo "$SHA256  $VER.tar.gz" | sha256sum -c -
        tar -xzf "$VER.tar.gz"; rm "$VER.tar.gz"
    fi
    cd "$VER"
    # Same flags as eterna100-benchmarking/setup_external.sh, plus -fPIC for the .so.
    ./configure CFLAGS="-std=gnu89 -fcommon -g -O2 -fPIC" \
        --without-perl --without-forester --without-kinfold --prefix="$(pwd)/build" >/dev/null
    make -j"$(nproc)" >/dev/null 2>&1
    make install >/dev/null
    gcc -shared -o build/lib/libRNA.so lib/*.o -lm
    cd "$SETUP"
fi
echo "   ok  $LIB"

# --- 3. A workspace ---------------------------------------------------------
# The kit loads the judge by a path relative to core/'s parent, so the built lib has to sit
# beside core/. The published harness makes a fresh per-run copy of the kit and symlinks it
# in; this does the same thing once, so there is something to run now.
say "3/4  workspace -> $EXT/work"
rm -rf "$EXT/work"; mkdir -p "$EXT/work/third_party/$VER/build"
cp -r "$KIT/." "$EXT/work/"
ln -s "$EXT/third_party/$VER/build/lib" "$EXT/work/third_party/$VER/build/lib"
# The shipped counter .so is x86-64. Rebuild it in the COPY if it will not load here; it is
# what makes a run's fold budget, and so its replay, deterministic.
if ! "$EXT/venv/bin/python" -c "
import ctypes, sys; ctypes.CDLL('$EXT/work/counter/libribocount.so')" 2>/dev/null; then
    echo "   counter .so will not load here -- rebuilding in the workspace copy"
    bash "$EXT/work/counter/build.sh"
fi
echo "   ok"

# --- 4. Verify --------------------------------------------------------------
say "4/4  verify"
cd "$EXT/work"
PYTHONPATH="$EXT/work:$EXT/work/evolve_solvers" "$EXT/venv/bin/python" - <<'PY'
import core
from core import _vienna
got = _vienna.fold("GGGGAAAACCCC")
assert got == ("((((....))))", -5.4), f"1.8.5 judge gave {got}"
print(f"   judge 1.8.5 folds       {got}")
import core.api as A
print(f"   core.api callables      {sum(1 for n in dir(A) if not n.startswith('_'))}")
import runner
r = runner.run_solver("solver_a", "((((....))))....((((....))))", seconds=20, seed=0)
assert r["solved"], "solver_a did not solve the test target"
print(f"   solver_a solved         {r['seq']}")
PY
printf '\nSETUP OK\n  workspace  %s\n  python     %s\n  run with   PYTHONPATH=%s:%s/evolve_solvers\n' \
    "$EXT/work" "$EXT/venv/bin/python" "$EXT/work" "$EXT/work"
