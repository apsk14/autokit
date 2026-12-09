#!/bin/bash
# Build the fold-counter library next to its source.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O2 -fPIC -shared -Wall -o libribocount.so ribo_count.c -ldl
echo built "$(pwd)/libribocount.so"
