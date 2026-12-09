"""Is a design a valid answer to a puzzle? The one check the judge uses, and the agent can call.

A puzzle is a target structure plus, optionally, Eterna's design constraints:
  max_gc_pairs   at most this many G-C pairs        (Eterna "GC")
  min_gu_pairs   at least this many G-U pairs       (Eterna "GU")
  min_au_pairs   at least this many A-U pairs       (Eterna "AU")
  max_consecutive  {"G": 4, "C": 4}: the longest run of that base must be BELOW the value
                 (Eterna "CONSECUTIVE_G,4": no GGGG; eterna-validator's rule is run < value)
  locks          positions whose base is fixed to begin_sequence ('x' in Eterna's lock string)
Pairs are counted over the target's base pairs. A design is valid only if its MFE structure is the
target, so for a valid design these are also the pairs it forms.

    v = Validity.load()            # inside the sandbox: this puzzle's rules, /work/puzzle.json
    r = v.check(seq)
    r.valid, r.problems            # problems: one line per thing that broke, empty when valid
    print(r)                       # VALID / INVALID with every problem spelled out
    v.check(seq, constraints_only=True)   # the constraints alone, without folding: much faster
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from core.structure import base_pairs, pair_diff

PUZZLE_FILE = Path("/work/puzzle.json")
PAIR_KINDS = {"GC": {"GC", "CG"}, "GU": {"GU", "UG"}, "AU": {"AU", "UA"}}


@dataclass
class Result:
    valid: bool
    problems: list = field(default_factory=list)   # [(kind, message)], kind in fold/locks/GC/GU/AU/sequence
    counts: dict = field(default_factory=dict)     # {"GC": n, "GU": n, "AU": n} over the target's pairs
    mfe: str = None
    bp: int = None                                 # base-pair distance of the MFE fold to the target
    gap: float = None                              # energy of the target fold minus the MFE, kcal/mol
    folded: bool = True                            # False: constraints only, the fold was not checked

    def __str__(self):
        if not self.folded:
            if self.valid:
                return "CONSTRAINTS MET (fold not checked): " + self.summary()
            return (f"CONSTRAINTS BROKEN ({len(self.problems)} problem{'s' * (len(self.problems) != 1)}, "
                    "fold not checked):\n" + "\n".join(f"- {m}" for _, m in self.problems))
        if self.valid:
            return "VALID: " + self.summary()
        return (f"INVALID ({len(self.problems)} problem{'s' * (len(self.problems) != 1)}):\n"
                + "\n".join(f"- {m}" for _, m in self.problems))

    def summary(self):
        return ", ".join(f"{k} pairs {n}" for k, n in self.counts.items()) if self.counts else ""


class Validity:
    def __init__(self, target, max_gc_pairs=None, min_gu_pairs=None, min_au_pairs=None,
                 locks=None, begin_sequence=None, max_consecutive=None):
        self.target = target
        self.max_consecutive = {b: int(v) for b, v in (max_consecutive or {}).items()}
        self.max_gc_pairs, self.min_gu_pairs, self.min_au_pairs = max_gc_pairs, min_gu_pairs, min_au_pairs
        locks = locks or ""
        self.locked = {i: begin_sequence[i] for i, c in enumerate(locks) if c == "x"}
        self.pairs = sorted(base_pairs(target))

    @classmethod
    def from_dict(cls, d):
        return cls(d["structure"], d.get("max_gc_pairs"), d.get("min_gu_pairs"), d.get("min_au_pairs"),
                   d.get("locks"), d.get("begin_sequence"), d.get("max_consecutive"))

    @classmethod
    def load(cls, path=PUZZLE_FILE):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        locks = "".join("x" if i in self.locked else "o" for i in range(len(self.target)))
        begin = "".join(self.locked.get(i, "A") for i in range(len(self.target)))
        return dict(structure=self.target, max_gc_pairs=self.max_gc_pairs, min_gu_pairs=self.min_gu_pairs,
                    min_au_pairs=self.min_au_pairs, locks=locks, begin_sequence=begin,
                    max_consecutive=self.max_consecutive or None)

    @property
    def constrained(self):
        return bool(self.locked) or bool(self.max_consecutive) or any(x is not None for x in
                                        (self.max_gc_pairs, self.min_gu_pairs, self.min_au_pairs))

    def describe(self):
        """The rules in words, one per line."""
        lines = [f"- its MFE structure under the judge is exactly the target ({len(self.target)} nt)"]
        if self.max_gc_pairs is not None:
            lines.append(f"- at most {self.max_gc_pairs} G-C pairs (G-C or C-G) among the target's pairs")
        if self.min_gu_pairs is not None:
            lines.append(f"- at least {self.min_gu_pairs} G-U pairs (G-U or U-G) among the target's pairs")
        if self.min_au_pairs is not None:
            lines.append(f"- at least {self.min_au_pairs} A-U pairs (A-U or U-A) among the target's pairs")
        for b, v in sorted(self.max_consecutive.items()):
            lines.append(f"- no run of {v} or more consecutive {b} in the sequence (the longest run of {b} must be below {v})")
        if self.locked:
            lines.append(f"- {len(self.locked)} locked positions (0-indexed) keep their given base: "
                         + " ".join(f"{i}{b}" for i, b in sorted(self.locked.items())))
        return "\n".join(lines)

    def counts(self, seq):
        out = {k: 0 for k in PAIR_KINDS}
        for i, j in self.pairs:
            for k, members in PAIR_KINDS.items():
                if seq[i] + seq[j] in members:
                    out[k] += 1
        return out

    def runs(self, seq):
        """{base: longest run of that base} for the bases with a consecutive limit."""
        return {b: max((len(m) for m in re.findall(f"{b}+", seq)), default=0) for b in self.max_consecutive}

    def shortfall(self, seq):
        """How many pairs the G-C / G-U / A-U rules are short by (0 when all three hold)."""
        c = self.counts(seq)
        over = sum(max(0, r - (self.max_consecutive[b] - 1)) for b, r in self.runs(seq).items())
        return over + ((max(0, c["GC"] - self.max_gc_pairs) if self.max_gc_pairs is not None else 0)
                + (max(0, self.min_gu_pairs - c["GU"]) if self.min_gu_pairs is not None else 0)
                + (max(0, self.min_au_pairs - c["AU"]) if self.min_au_pairs is not None else 0))

    def check(self, seq, constraints_only=False):
        """Every rule `seq` breaks. constraints_only=True skips folding: `valid` then means the
        length, alphabet, locks and pair counts are all right, and says nothing about the fold."""
        fold = not constraints_only
        seq = "".join(str(seq).split()).upper().replace("T", "U")
        n = len(self.target)
        if len(seq) != n:
            return Result(False, [("sequence", f"sequence is {len(seq)} nt, the target is {n} nt")], folded=fold)
        if set(seq) - set("ACGU"):
            return Result(False, [("sequence", f"contains {sorted(set(seq) - set('ACGU'))}; only A/C/G/U allowed")], folded=fold)
        problems = []
        wrong = [(i, b, seq[i]) for i, b in sorted(self.locked.items()) if seq[i] != b]
        if wrong:
            problems.append(("locks", f"{len(wrong)} locked position{'s' * (len(wrong) != 1)} changed "
                             "(position: required, found): " + ", ".join(f"{i}: {b}, {s}" for i, b, s in wrong)))
        c = self.counts(seq)
        for kind, limit, most in (("GC", self.max_gc_pairs, True), ("GU", self.min_gu_pairs, False),
                                  ("AU", self.min_au_pairs, False)):
            if limit is None:
                continue
            if most and c[kind] > limit:
                problems.append((kind, f"{c[kind]} {kind} pairs, at most {limit} allowed ({c[kind] - limit} too many)"))
            if not most and c[kind] < limit:
                problems.append((kind, f"{c[kind]} {kind} pairs, at least {limit} required ({limit - c[kind]} too few)"))
        for b, run in sorted(self.runs(seq).items()):
            if run >= self.max_consecutive[b]:
                problems.append((f"CONSECUTIVE_{b}", f"longest run of {b} is {run}, must be below {self.max_consecutive[b]}"
                                 f" ({run - self.max_consecutive[b] + 1} too many in the longest run)"))
        r = Result(False, problems, c, folded=fold)
        if fold:
            from core import _vienna
            r.mfe, e = _vienna.fold(seq)
            r.gap = round(_vienna.energy(seq, self.target) - e, 4)
            missing, extra = pair_diff(r.mfe, self.target)
            r.bp = len(missing) + len(extra)
            if r.mfe != self.target:
                problems.insert(0, ("fold", f"MFE structure is not the target: base-pair distance {r.bp}, "
                                    f"energy gap {r.gap} kcal/mol; target pairs missing {missing}; "
                                    f"extra pairs {extra}\n  its MFE fold:\n  {r.mfe}"))
        r.valid = not problems
        return r
