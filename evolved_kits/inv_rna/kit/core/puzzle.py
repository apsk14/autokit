import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Puzzle:
    id: int         # Eterna100 puzzle number (1-100)
    name: str
    eterna_id: int  # puzzle ID on eternagame.org, for looking up locked bases later
    target: str     # dot-bracket


def load_eterna100_v1():
    with open(DATA_DIR / "eterna100_v1.tsv") as f:
        rows = csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t")
        return [Puzzle(int(r["id"]), r["name"], int(r["eterna_id"]), r["structure"]) for r in rows]
