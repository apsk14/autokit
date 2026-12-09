import itertools
from dataclasses import dataclass, field

BASES = "ACGU"
_ids = itertools.count()


def reset_ids():
    """Restart candidate ids at 0, e.g. at the start of each search, so ids are reproducible."""
    global _ids
    _ids = itertools.count()


class EditError(ValueError):
    """An edit list was rejected. The message lists every problem, so it can go back to the model."""


@dataclass(eq=False)
class Candidate:
    """A sequence for a puzzle. `result` is filled in by Evaluator; don't change `seq` after that."""
    seq: str
    puzzle_id: int
    parent: "Candidate | None" = field(default=None, repr=False)
    edits: tuple = ()      # ((i, old, new), ...) that turned parent.seq into seq, 0-indexed
    generation: int = 0
    origin: str = ""       # how it was made, e.g. "random", "llm"
    meta: dict = field(default_factory=dict, repr=False)  # anything else: prompt, reasoning, ...
    result: "Evaluation | None" = field(default=None, repr=False)
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def evaluated(self):
        return self.result is not None

    def mutate(self, edits, origin="mutate", **meta):
        """New child with `edits` applied: a list of (index, old, new). All or nothing.

        Raises EditError, naming every bad edit, if any `old` doesn't match the current
        nucleotide, an index is out of range or repeated, `new` isn't A/C/G/U, or old == new.
        """
        seq = list(self.seq)
        problems, seen, clean = [], set(), []
        for e in edits:
            try:
                i, old, new = e
                old, new = str(old).upper(), str(new).upper()
            except (TypeError, ValueError):
                problems.append(f"{e!r}: expected (index, old, new)")
                continue
            if not isinstance(i, int) or not 0 <= i < len(seq):
                problems.append(f"{e!r}: index must be an integer in 0-{len(seq) - 1}")
                continue
            if i in seen:
                problems.append(f"{e!r}: position {i} edited twice")
            if old != seq[i]:
                problems.append(f"{e!r}: position {i} is {seq[i]}, not {old}")
            if new not in BASES:
                problems.append(f"{e!r}: new nucleotide must be one of {BASES}")
            elif new == old:
                problems.append(f"{e!r}: old and new are the same")
            seen.add(i)
            clean.append((i, old, new))
        if not clean and not problems:
            problems.append("no edits given")
        if problems:
            raise EditError("edits rejected, none applied:\n" + "\n".join(problems))
        for i, _, new in clean:
            seq[i] = new
        return Candidate("".join(seq), self.puzzle_id, parent=self, edits=tuple(clean),
                         generation=self.generation + 1, origin=origin, meta=meta)
