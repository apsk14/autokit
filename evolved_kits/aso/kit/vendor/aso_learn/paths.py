"""Location of the heavy precompute caches.

These .pkl caches (target-intel, off-target, thermo, splits) are DATA, not code, so they live on the
shared /work volume, not in the code dir. Override with the LASO_CACHE env var if they're elsewhere.
"""
import os
from pathlib import Path

CACHE_DIR = Path(os.environ.get("LASO_CACHE", "/path/to/aso_learn_cache"))
