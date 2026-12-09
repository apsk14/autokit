"""Dot-bracket helpers: pair tables, diffs, and splitting a structure into helices and loops.
All indices are 0-based. No folding here.
"""
from dataclasses import dataclass

CANONICAL = {"AU", "UA", "GC", "CG", "GU", "UG"}


def pair_table(structure):
    """pt[i] = j if i pairs with j, else -1."""
    pt = [-1] * len(structure)
    stack = []
    for i, c in enumerate(structure):
        if c == "(":
            stack.append(i)
        elif c == ")":
            j = stack.pop()
            pt[i], pt[j] = j, i
    assert not stack, f"unbalanced structure: {structure}"
    return pt


def base_pairs(structure):
    """Set of (i, j) pairs with i < j."""
    return {(i, j) for i, j in enumerate(pair_table(structure)) if i < j}


def bp_distance(s1, s2):
    """Number of base pairs in one structure but not the other (same as Vienna's bp_distance)."""
    return len(base_pairs(s1) ^ base_pairs(s2))


def pair_diff(structure, reference):
    """(missing, extra): sorted pairs in `reference` but not `structure`, and vice versa."""
    have, want = base_pairs(structure), base_pairs(reference)
    return sorted(want - have), sorted(have - want)


def stacks(pairs):
    """Group pairs into runs of stacked pairs (i, j), (i+1, j-1), ... Each run is a list."""
    runs = []
    for i, j in sorted(pairs):
        if runs and runs[-1][-1] == (i - 1, j + 1):
            runs[-1].append((i, j))
        else:
            runs.append([(i, j)])
    return runs


def can_pair(a, b):
    return a + b in CANONICAL


def unpairable(seq, target):
    """Target pairs (i, j) whose bases in `seq` can't pair. A design with any can't be solved."""
    return [(i, j) for i, j in sorted(base_pairs(target)) if not can_pair(seq[i], seq[j])]


@dataclass(frozen=True)
class Element:
    """A helix or loop of a structure."""
    name: str       # H1, HP1, IL1, B1, ML1, EXT
    kind: str       # helix, hairpin, interior, bulge, multiloop, external
    pairs: tuple    # helix: its stacked pairs, outermost first. loop: closing pair, then branches
    unpaired: tuple # positions unpaired in this loop (empty for helices)


def elements(structure):
    """Split a structure into helices (runs of stacked pairs) and loops, ordered by position."""
    pt = pair_table(structure)
    n = len(pt)
    found = []

    helices = {}  # outermost pair -> list of pairs
    for i, j in sorted(base_pairs(structure)):
        outer = next((h for h in helices if helices[h][-1] == (i - 1, j + 1)), None)
        helices.setdefault(outer or (i, j), []).append((i, j))
    found += [("helix", tuple(ps), ()) for ps in helices.values()]

    def walk(start, stop):
        branches, unpaired, k = [], [], start
        while k < stop:
            if pt[k] > k:
                branches.append((k, pt[k]))
                k = pt[k] + 1
            else:
                unpaired.append(k)
                k += 1
        return branches, unpaired

    branches, unpaired = walk(0, n)
    if unpaired:
        found.append(("external", tuple(branches), tuple(unpaired)))
    for i, j in sorted(base_pairs(structure)):
        branches, unpaired = walk(i + 1, j)
        if not branches:
            kind = "hairpin"
        elif len(branches) == 1:
            if not unpaired:
                continue  # stacked pair, part of a helix
            k, l = branches[0]
            kind = "bulge" if k == i + 1 or l == j - 1 else "interior"
        else:
            kind = "multiloop"
        found.append((kind, ((i, j), *branches), tuple(unpaired)))

    prefix = {"helix": "H", "hairpin": "HP", "interior": "IL", "bulge": "B", "multiloop": "ML"}
    counts = {}
    out = []
    def start(e):  # first position, helices before the loop they close
        kind, pairs, unp = e
        return min([*unp, *(i for i, _ in pairs)]), kind != "helix"

    for kind, pairs, unp in sorted(found, key=start):
        if kind == "external":
            name = "EXT"
        else:
            counts[kind] = counts.get(kind, 0) + 1
            name = f"{prefix[kind]}{counts[kind]}"
        out.append(Element(name, kind, pairs, unp))
    return out


def ranges(positions):
    """[3, 4, 5, 9] -> '3-5,9'."""
    out, positions = [], sorted(positions)
    for p in positions:
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
