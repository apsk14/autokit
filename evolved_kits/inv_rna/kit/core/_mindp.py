"""Lowest-energy sequences for a fixed target structure under ViennaRNA 1.8.5's energy evaluation
(energy_of_struct, judge settings: 37 C, dangles 1). Private: used by core.api.

The energy of a sequence in a fixed structure is a sum of loop terms (fold.c: HairpinE,
LoopEnergy, ML_Energy). Every unpaired base belongs to exactly one loop and every pair is shared
by exactly two loops (the one it closes and the one it is a branch of), so the loops form a tree
and the minimum is exact by dynamic programming over that tree:
  F[pair][pair type] = best energy of everything enclosed by the pair, given the pair's bases.
Hairpins and interior loops enumerate the loop's energy-relevant unpaired bases (at most 4).
Multiloops and the exterior loop follow ML_Energy's walk around the loop with dangles 1: each
helix pays MLintern (exterior: terminal AU only); each gap between consecutive helices pays,
with u unpaired bases, nothing (u = 0), min(3' dangle of the previous helix, 5' dangle of the next)
on the single base (u = 1), or both dangles on the two edge bases (u >= 2). A chain DP over the
helix types around the loop is exact. Unpaired bases no term reads are "free".

All energies are integer dcal/mol, as in the C code. Results are kept as k-best lists of
(energy, assignment) where an assignment is a tree of (position, base) tuples flattened at the end.
"""
import heapq
import itertools
import math

from core import _vienna

BASES = "ACGU"
PAIR_TYPE = {"CG": 1, "GC": 2, "GU": 3, "UG": 4, "AU": 5, "UA": 6}
BIDX = {"A": 1, "C": 2, "G": 3, "U": 4}


def _top(items, k):
    return heapq.nsmallest(k, items, key=lambda x: x[0])


def _add(a, b, k):
    """k best of x + y for x in a, y in b (both sorted)."""
    if not a or not b:
        return []
    out, seen, heap = [], {(0, 0)}, [(a[0][0] + b[0][0], 0, 0)]
    while heap and len(out) < k:
        e, i, j = heapq.heappop(heap)
        out.append((e, (a[i][1], b[j][1])))
        for ni, nj in ((i + 1, j), (i, j + 1)):
            if ni < len(a) and nj < len(b) and (ni, nj) not in seen:
                seen.add((ni, nj))
                heapq.heappush(heap, (a[ni][0] + b[nj][0], ni, nj))
    return out


def _flatten(tree, out):
    stack = [tree]
    while stack:
        t = stack.pop()
        if not t:
            continue
        if isinstance(t[0], int):  # a (position, base) leaf
            out[t[0]] = t[1]
        else:
            stack.extend(t)


class _DP:
    def __init__(self, target, allowed, k):
        self.t, self.n, self.k, self.allowed = target, len(target), k, allowed
        self.p = _vienna.raw_params()
        self.pt = [-1] * self.n
        stack = []
        for i, c in enumerate(target):
            if c == "(":
                stack.append(i)
            elif c == ")":
                j = stack.pop()
                self.pt[i], self.pt[j] = j, i
        self.memo = {}

    # -- loop terms (fold.c, integer dcal) ---------------------------------------------------
    def _extrap(self, table, n):
        p = self.p
        return int(p[table][n]) if n <= 30 else int(p[table][30]) + int(p["lxc"] * math.log(n / 30.0))

    def hairpin(self, i, j, x, y, s):
        """s: dict position -> base for the loop's relevant bases."""
        p, size, t = self.p, j - i - 1, PAIR_TYPE[x + y]
        e = self._extrap("hairpin", size)
        if size == 4 and p["tetra_loop"]:
            tl = x + "".join(s[q] for q in range(i + 1, j)) + y
            at = p["Tetraloops"].find(tl)
            if at >= 0:
                e += int(p["TETRA_ENERGY"][at // 7])
        if size == 3:
            if t > 2:
                e += int(p["TerminalAU"])
        else:
            e += int(p["mismatchH"][t][BIDX[s[i + 1]]][BIDX[s[j - 1]]])
        return e

    def interior(self, i, j, pp, q, xi, xj, xp, xq, s):
        p = self.p
        n1, n2 = pp - i - 1, j - q - 1
        t, t2 = PAIR_TYPE[xi + xj], PAIR_TYPE[xq + xp]
        nl, ns = max(n1, n2), min(n1, n2)
        if nl == 0:
            return int(p["stack"][t][t2])
        if ns == 0:
            e = self._extrap("bulge", nl)
            if nl == 1:
                return e + int(p["stack"][t][t2])
            return e + (int(p["TerminalAU"]) if t > 2 else 0) + (int(p["TerminalAU"]) if t2 > 2 else 0)
        si1, sj1 = BIDX[s[i + 1]], BIDX[s[j - 1]]
        sp1, sq1 = BIDX[s[pp - 1]], BIDX[s[q + 1]]
        if ns == 1:
            if nl == 1:
                return int(p["int11"][t][t2][si1][sj1])
            if nl == 2:
                if n1 == 1:
                    return int(p["int21"][t][t2][si1][sq1][sj1])
                return int(p["int21"][t2][t][sq1][si1][sp1])
        elif n1 == 2 and n2 == 2:
            return int(p["int22"][t][t2][si1][sp1][sq1][sj1])
        e = self._extrap("internal_loop", n1 + n2)
        e += min(int(p["MAX_NINIO"]), (nl - ns) * int(p["F_ninio"][2]))
        return e + int(p["mismatchI"][t][si1][sj1]) + int(p["mismatchI"][t2][sq1][sp1])

    # -- variables -----------------------------------------------------------------------------
    def pair_options(self, i, j):
        return [x + y for x in self.allowed[i] for y in self.allowed[j] if x + y in PAIR_TYPE]

    def enum_bases(self, positions):
        positions = sorted(set(positions))
        for combo in itertools.product(*(self.allowed[q] for q in positions)):
            yield dict(zip(positions, combo))

    # -- DP ------------------------------------------------------------------------------------
    def inside(self, i, j):
        """{pair string xy: k-best [(energy, assignment)]} for everything enclosed by (i, j)."""
        if (i, j) in self.memo:
            return self.memo[(i, j)]
        branches, q = [], i + 1
        while q < j:
            if self.pt[q] > q:
                branches.append((q, self.pt[q]))
                q = self.pt[q] + 1
            else:
                q += 1
        out = {}
        if not branches:  # hairpin
            size = j - i - 1
            rel = list(range(i + 1, j)) if size == 4 else ([] if size == 3 else [i + 1, j - 1])
            for xy in self.pair_options(i, j):
                cands = []
                for s in self.enum_bases(rel):
                    cands.append((self.hairpin(i, j, xy[0], xy[1], s), tuple(s.items())))
                out[xy] = _top(cands, self.k)
        elif len(branches) == 1:  # stack, bulge or interior loop
            pp, q = branches[0]
            child = self.inside(pp, q)
            n1, n2 = pp - i - 1, j - q - 1
            rel = [] if min(n1, n2) == 0 else [i + 1, j - 1, pp - 1, q + 1]
            if min(n1, n2) == 1 and max(n1, n2) == 1:
                rel = [i + 1, j - 1]
            for xy in self.pair_options(i, j):
                cands = []
                for zw, sub in child.items():
                    local = [(self.interior(i, j, pp, q, xy[0], xy[1], zw[0], zw[1], s),
                              ((pp, zw[0]), (q, zw[1])) + tuple(s.items())) for s in self.enum_bases(rel)]
                    cands += _add(_top(local, self.k), sub, self.k)
                out[xy] = _top(cands, self.k)
        else:
            for xy in self.pair_options(i, j):
                out[xy] = self.loop_chain((i, j, xy), branches)
        self.memo[(i, j)] = out
        return out

    def gap_options(self, prev_type, prev_3, next_type, next_5):
        """k-best gap terms between a helix ending at prev_3 (its 3' base; type as in ML_Energy)
        and the next helix starting at next_5, with dangles 1."""
        p, u = self.p, next_5 - prev_3 - 1
        if u == 0:
            return [(0, ())]
        n = self.n
        cands = []
        if u == 1:
            for s in self.enum_bases([prev_3 + 1]):
                b = BIDX[s[prev_3 + 1]]
                d3 = int(p["dangle3"][prev_type][b]) if prev_3 + 1 <= n else 0
                d5 = int(p["dangle5"][next_type][b]) if next_5 > 0 else 0
                cands.append((min(d3, d5), tuple(s.items())))
        else:
            for s in self.enum_bases([prev_3 + 1, next_5 - 1]):
                d3 = int(p["dangle3"][prev_type][BIDX[s[prev_3 + 1]]])
                d5 = int(p["dangle5"][next_type][BIDX[s[next_5 - 1]]])
                cands.append((d3 + d5, tuple(s.items())))
        return _top(cands, self.k)

    def loop_chain(self, closing, branches):
        """Multiloop closed by `closing` = (i, j, xy), or the exterior loop (closing None), as in
        ML_Energy with dangles 1. Positions here are 0-based; virtual ends are -1 and n."""
        p = self.p
        ext = closing is None
        if ext:
            ml = lambda t: int(p["MLintern"][t]) - int(p["MLintern"][1])
            start = (0, -1, [(0, ())])  # (type, 3' position, k-best so far)
            extra = 0
        else:
            i, j, xy = closing
            ml = lambda t: int(p["MLintern"][t])
            start = (PAIR_TYPE[xy[1] + xy[0]], i, [(0, ())])
            extra = int(p["MLclosing"])
        # states: {type of previous helix: (its 3' position, k-best)}; the 3' position is the same for
        # every type (it is the branch's 3' end), so keep it alongside
        states = {start[0]: start[2]}
        prev3 = start[1]
        for (bp, bq) in branches:
            child = self.inside(bp, bq)
            new = {}
            for zw, sub in child.items():
                tt = PAIR_TYPE[zw]
                cands = []
                for pt_, lst in states.items():
                    g = self.gap_options(pt_, prev3, tt, bp)
                    step = [(e + ml(tt), (a, (bp, zw[0]), (bq, zw[1]))) for e, a in g]
                    cands += _add(_add(lst, step, self.k), sub, self.k)
                new[tt] = _top(cands, self.k)
            states, prev3 = new, bq
        # close the loop
        if ext:
            end_type, end5 = 0, self.n
        else:
            end_type, end5 = PAIR_TYPE[xy[1] + xy[0]], j
        cands = []
        for pt_, lst in states.items():
            g = self.gap_options(pt_, prev3, end_type, end5)
            g = [(e + ml(end_type) + extra, a) for e, a in g]
            cands += _add(lst, g, self.k)
        return _top(cands, self.k)

    def solve(self):
        branches, q = [], 0
        while q < self.n:
            if self.pt[q] > q:
                branches.append((q, self.pt[q]))
                q = self.pt[q] + 1
            else:
                q += 1
        return self.loop_chain(None, branches)


def min_energy_sequences(target, fixed=None, k=1, free_base="A"):
    """[(sequence, energy kcal/mol)] for the k lowest-energy sequences in `target`."""
    n = len(target)
    fixed = fixed or "N" * n
    allowed = [BASES if c == "N" else c for c in fixed]
    dp = _DP(target, allowed, int(k))
    best = dp.solve()
    out = []
    for e, tree in best:
        seq = [c if c != "N" else free_base for c in fixed]
        assign = {}
        _flatten(tree, assign)
        for pos, b in assign.items():
            seq[pos] = b
        out.append(("".join(seq), round(e / 100.0, 2)))
    return out
