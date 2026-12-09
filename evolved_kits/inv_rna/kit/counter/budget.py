"""Print the run's budget: the numbers the harness refreshes in budget.json (the working directory)."""
import json
import sys

try:
    b = json.load(open("budget.json"))
except (OSError, ValueError):
    sys.exit("no budget.json here (run this from your scratch directory)")
print(b["line"])
f = b["judge_folds"]
print("judge folds by source:", ", ".join(f"{k} {v:,}" for k, v in f["by_source"].items()))
print("not charged (calls so far):", ", ".join(f"{k} {v:,}" for k, v in b["not_charged_calls"].items() if v) or "none")
