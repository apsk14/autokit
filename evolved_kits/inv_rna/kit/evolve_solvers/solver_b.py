# APPROACH: Retain the certified sparse-folding linkage pyramid, and independently enumerate exact discrete neighborhoods around its remaining structural defects.
# CHANGES: Add deterministic double-mutant scanning and complete small-block redesign, with resumable best-first exploration; no ensemble objective or learned repair inequalities are used.

import math
import time
import itertools
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(inline="always")
def pair_kind(base):
    return 0 if base == 2 else 1


@njit(inline="always")
def gap_energy(s, left, right, lt, rt, par):
    length = right - left - 1
    if length <= 0:
        return 0
    a = min(0, par[9][lt, s[left + 1]])
    b = min(0, par[10][rt, s[right - 1]])
    if length == 1:
        return min(a, b)
    return a + b


@njit(inline="always")
def hairpin_energy(s, i, j, par):
    length = j - i - 1
    state = pair_kind(s[i])
    value = par[0][length]
    if length >= 4:
        value += par[4][state, s[i + 1], s[j - 1]]
    if length == 4:
        code = 0
        for k in range(i, j + 1):
            code = 3 * code + s[k]
        value += par[11][code]
    return value


@njit(inline="always")
def interior_energy(s, i, j, p, q, par):
    left = p - i - 1
    right = j - q - 1
    a = pair_kind(s[i])
    b = pair_kind(s[p])
    if left == 0 and right == 0:
        return par[3][a, b]
    if left == 0 or right == 0:
        value = par[1][left + right]
        if left + right == 1:
            value += par[3][a, b]
        return value
    if left == 1 and right == 1:
        return par[6][a, b, s[i + 1], s[j - 1]]
    if left == 1 and right == 2:
        return par[7][a, b, s[i + 1], s[q + 1], s[j - 1]]
    if left == 2 and right == 1:
        return par[7][1 - b, 1 - a, s[q + 1], s[i + 1], s[p - 1]]
    if left == 2 and right == 2:
        return par[8][a, b, s[i + 1], s[p - 1], s[q + 1], s[j - 1]]
    value = par[2][left + right]
    value += min(par[16], par[15] * abs(left - right))
    value += par[5][a, s[i + 1], s[j - 1]]
    value += par[5][1 - b, s[q + 1], s[p - 1]]
    return value


@njit(nogil=True)
def planted_energy(s, openings, target_pt, kids, counts, par):
    n = len(s)
    total = 0
    for z in range(len(openings)):
        i = openings[z]
        j = target_pt[i]
        count = counts[i]
        if count == 0:
            total += hairpin_energy(s, i, j, par)
        elif count == 1:
            p = kids[i, 0]
            total += interior_energy(s, i, j, p, target_pt[p], par)
        else:
            total += par[12] + par[13] * (count + 1)
            previous = i
            previous_type = 1 - pair_kind(s[i])
            for k in range(count):
                p = kids[i, k]
                state = pair_kind(s[p])
                total += gap_energy(s, previous, p, previous_type, state, par)
                total += par[14] * (p - previous - 1)
                previous = target_pt[p]
                previous_type = state
            total += gap_energy(s, previous, j, previous_type, 1 - pair_kind(s[i]), par)
            total += par[14] * (j - previous - 1)

    count = counts[n]
    if count:
        first = kids[n, 0]
        if first > 0:
            total += min(0, par[10][pair_kind(s[first]), s[first - 1]])
        previous = target_pt[first]
        previous_type = pair_kind(s[first])
        for k in range(1, count):
            p = kids[n, k]
            state = pair_kind(s[p])
            total += gap_energy(s, previous, p, previous_type, state, par)
            previous = target_pt[p]
            previous_type = state
        if previous + 1 < n:
            total += min(0, par[9][previous_type, s[previous + 1]])
    return total


@njit(inline="always")
def prediction_loop_energy(s, prediction, i, j, par):
    count = 0
    first = -1
    p = i + 1
    while p < j:
        q = prediction[p]
        if q > p:
            if count == 0:
                first = p
            count += 1
            p = q + 1
        else:
            p += 1
    if count == 0:
        return hairpin_energy(s, i, j, par)
    if count == 1:
        return interior_energy(s, i, j, first, prediction[first], par)
    total = par[12] + par[13] * (count + 1)
    previous = i
    previous_type = 1 - pair_kind(s[i])
    p = i + 1
    while p < j:
        q = prediction[p]
        if q > p:
            state = pair_kind(s[p])
            total += gap_energy(s, previous, p, previous_type, state, par)
            total += par[14] * (p - previous - 1)
            previous = q
            previous_type = state
            p = q + 1
        else:
            p += 1
    total += gap_energy(s, previous, j, previous_type, 1 - pair_kind(s[i]), par)
    total += par[14] * (j - previous - 1)
    return total


@njit(nogil=True)
def structure_energy(s, prediction, par):
    n = len(s)
    infinity = 100000000
    for i in range(n):
        j = prediction[i]
        if j > i:
            if s[i] == 0 or s[j] == 0 or s[i] == s[j]:
                return infinity
    total = 0
    for i in range(n):
        j = prediction[i]
        if j > i:
            total += prediction_loop_energy(s, prediction, i, j, par)
    previous = -1
    previous_type = 0
    p = 0
    while p < n:
        q = prediction[p]
        if q > p:
            state = pair_kind(s[p])
            if previous < 0:
                if p > 0:
                    total += min(0, par[10][state, s[p - 1]])
            else:
                total += gap_energy(s, previous, p, previous_type, state, par)
            previous = q
            previous_type = state
            p = q + 1
        else:
            p += 1
    if previous >= 0 and previous + 1 < n:
        total += min(0, par[9][previous_type, s[previous + 1]])
    return total


@njit(nogil=True)
def target_subtree_energies(s, openings, target_pt, kids, counts, par):
    values = np.zeros(len(s), dtype=np.int32)
    for z in range(len(openings) - 1, -1, -1):
        i = openings[z]
        j = target_pt[i]
        count = counts[i]
        if count == 0:
            value = hairpin_energy(s, i, j, par)
        elif count == 1:
            p = kids[i, 0]
            value = interior_energy(s, i, j, p, target_pt[p], par) + values[p]
        else:
            value = par[12] + par[13] * (count + 1)
            previous = i
            previous_type = 1 - pair_kind(s[i])
            for k in range(count):
                p = kids[i, k]
                state = pair_kind(s[p])
                value += values[p]
                value += gap_energy(s, previous, p, previous_type, state, par)
                value += par[14] * (p - previous - 1)
                previous = target_pt[p]
                previous_type = state
            value += gap_energy(s, previous, j, previous_type, 1 - pair_kind(s[i]), par)
            value += par[14] * (j - previous - 1)
        values[i] = value
    return values


@njit(nogil=True)
def closed_region_energy(s, prediction, lo, hi, par):
    for i in range(lo, hi + 1):
        j = prediction[i]
        if j > i:
            if s[i] == 0 or s[j] == 0 or s[i] == s[j]:
                return 100000000
    total = 0
    for i in range(lo, hi + 1):
        j = prediction[i]
        if j > i:
            total += prediction_loop_energy(s, prediction, i, j, par)
    return total


@njit(nogil=True)
def mosaic_bound(s, et, openings, target_pt, kids, counts,
                 rows, lows, highs, full, uses, threshold, par):
    if len(lows) == 0:
        return 0
    target_values = target_subtree_energies(s, openings, target_pt, kids, counts, par)
    n = len(s)
    dp = np.zeros(n + 1, dtype=np.int32)
    cursor = 0
    for end in range(n):
        dp[end + 1] = dp[end]
        while cursor < len(lows) and highs[cursor] == end:
            lo = lows[cursor]
            if full[cursor]:
                rival = structure_energy(s, rows[cursor], par)
                gain = et - rival
            else:
                rival = closed_region_energy(s, rows[cursor], lo, end, par)
                gain = target_values[lo] - rival
            if gain > 0:
                uses[cursor] += min(gain, 100)
                candidate = dp[lo] + gain
                if candidate > dp[end + 1]:
                    dp[end + 1] = candidate
                    if candidate > threshold:
                        return candidate
            cursor += 1
    return dp[n]


@njit(nogil=True)
def sparse_fold(s, par):
    n = len(s)
    active = np.empty(n, dtype=np.int32)
    m = 0
    for i in range(n):
        if s[i] != 0:
            active[m] = i
            m += 1

    infinity = 100000000
    unpaired_cost = par[14]
    left_dangle = np.zeros(m, dtype=np.int32)
    right_dangle = np.zeros(m, dtype=np.int32)
    for a in range(m):
        p = active[a]
        state = pair_kind(s[p])
        if p + 1 < n:
            left_dangle[a] = min(0, par[9][1 - state, s[p + 1]])
        if p > 0:
            right_dangle[a] = min(0, par[10][state, s[p - 1]])

    partners = np.empty((m, m), dtype=np.int32)
    degree = np.zeros(m, dtype=np.int32)
    for a in range(m):
        i = active[a]
        count = 0
        for b in range(a + 1, m):
            j = active[b]
            if j - i >= 4 and s[i] != s[j]:
                partners[a, count] = b
                count += 1
        degree[a] = count

    before = np.zeros((m, m), dtype=np.int32)
    for p in range(m):
        k = 0
        for b in range(m):
            while k < degree[p] and partners[p, k] < b:
                k += 1
            before[p, b] = k

    gap = np.zeros((m, m), dtype=np.int32)
    for a in range(m):
        for b in range(a + 1, m):
            length = active[b] - active[a] - 1
            if length == 1:
                gap[a, b] = min(left_dangle[a], right_dangle[b])
            elif length >= 2:
                gap[a, b] = left_dangle[a] + right_dangle[b]

    v = np.full((m, m), infinity, dtype=np.int32)
    mode = np.zeros((m, m), dtype=np.int8)
    inner_p = np.full((m, m), -1, dtype=np.int32)
    inner_q = np.full((m, m), -1, dtype=np.int32)
    multi_end = np.full((m, m), -1, dtype=np.int32)
    one_start = np.full((m, m), -1, dtype=np.int32)
    many_start = np.full((m, m), -1, dtype=np.int32)
    many_previous = np.full((m, m), -1, dtype=np.int32)
    many_kind = np.zeros((m, m), dtype=np.int8)

    for a in range(m - 1, -1, -1):
        i = active[a]
        one = np.full(m, infinity, dtype=np.int32)
        many = np.full(m, infinity, dtype=np.int32)
        feed = a + 1
        far_value = infinity
        far_end = -1
        far_kind = 0

        for pidx in range(a + 1, m):
            p = active[pidx]
            while feed < pidx and active[feed] <= p - 3:
                if one[feed] <= many[feed]:
                    old = one[feed]
                    kind = 1
                else:
                    old = many[feed]
                    kind = 2
                if old < infinity:
                    value = old + left_dangle[feed] - unpaired_cost * active[feed]
                    if value < far_value:
                        far_value = value
                        far_end = feed
                        far_kind = kind
                feed += 1

            predecessor = infinity
            predecessor_end = -1
            predecessor_kind = 0
            if far_end >= 0:
                predecessor = far_value + right_dangle[pidx] + unpaired_cost * (p - 1)
                predecessor_end = far_end
                predecessor_kind = far_kind
            for e in range(feed, pidx):
                if one[e] <= many[e]:
                    old = one[e]
                    kind = 1
                else:
                    old = many[e]
                    kind = 2
                if old >= infinity:
                    continue
                candidate = old + gap[e, pidx] + unpaired_cost * (p - active[e] - 1)
                if candidate < predecessor:
                    predecessor = candidate
                    predecessor_end = e
                    predecessor_kind = kind

            first = gap[a, pidx] + unpaired_cost * (p - i - 1)
            for k in range(degree[pidx]):
                qidx = partners[pidx, k]
                branch = v[pidx, qidx] + par[13]
                candidate = first + branch
                if candidate < one[qidx]:
                    one[qidx] = candidate
                    one_start[a, qidx] = pidx
                if predecessor_end >= 0:
                    candidate = predecessor + branch
                    if candidate < many[qidx]:
                        many[qidx] = candidate
                        many_start[a, qidx] = pidx
                        many_previous[a, qidx] = predecessor_end
                        many_kind[a, qidx] = predecessor_kind

        closing_feed = a + 1
        closing_far = infinity
        closing_end = -1
        for outer_index in range(degree[a]):
            b = partners[a, outer_index]
            j = active[b]
            best = hairpin_energy(s, i, j, par)
            best_mode = 0
            bp = -1
            bq = -1
            be = -1

            for pidx in range(a + 1, b):
                p = active[pidx]
                left = p - i - 1
                if left > 30:
                    break
                for k in range(before[pidx, b] - 1, -1, -1):
                    qidx = partners[pidx, k]
                    q = active[qidx]
                    right = j - q - 1
                    if left + right > 30:
                        break
                    candidate = v[pidx, qidx] + interior_energy(s, i, j, p, q, par)
                    if candidate < best:
                        best = candidate
                        best_mode = 1
                        bp = pidx
                        bq = qidx

            while closing_feed < b and active[closing_feed] <= j - 3:
                old = many[closing_feed]
                if old < infinity:
                    value = old + left_dangle[closing_feed] - unpaired_cost * active[closing_feed]
                    if value < closing_far:
                        closing_far = value
                        closing_end = closing_feed
                closing_feed += 1

            multi_value = infinity
            multi_endpoint = -1
            if closing_end >= 0:
                multi_value = closing_far + right_dangle[b] + unpaired_cost * (j - 1)
                multi_endpoint = closing_end
            for e in range(closing_feed, b):
                if many[e] >= infinity:
                    continue
                candidate = many[e] + gap[e, b] + unpaired_cost * (j - active[e] - 1)
                if candidate < multi_value:
                    multi_value = candidate
                    multi_endpoint = e
            if multi_endpoint >= 0:
                candidate = multi_value + par[12] + par[13]
                if candidate < best:
                    best = candidate
                    best_mode = 2
                    be = multi_endpoint

            v[a, b] = best
            mode[a, b] = best_mode
            inner_p[a, b] = bp
            inner_q[a, b] = bq
            multi_end[a, b] = be

    exterior = np.full(m, infinity, dtype=np.int32)
    exterior_start = np.full(m, -1, dtype=np.int32)
    exterior_previous = np.full(m, -1, dtype=np.int32)
    feed = 0
    far_value = infinity
    far_end = -1
    for pidx in range(m):
        p = active[pidx]
        while feed < pidx and active[feed] <= p - 3:
            if exterior[feed] < infinity:
                value = exterior[feed] + left_dangle[feed]
                if value < far_value:
                    far_value = value
                    far_end = feed
            feed += 1

        best = right_dangle[pidx]
        previous = -1
        if far_end >= 0:
            candidate = far_value + right_dangle[pidx]
            if candidate < best:
                best = candidate
                previous = far_end
        for e in range(feed, pidx):
            if exterior[e] >= infinity:
                continue
            candidate = exterior[e] + gap[e, pidx]
            if candidate < best:
                best = candidate
                previous = e
        for k in range(degree[pidx]):
            qidx = partners[pidx, k]
            candidate = best + v[pidx, qidx]
            if candidate < exterior[qidx]:
                exterior[qidx] = candidate
                exterior_start[qidx] = pidx
                exterior_previous[qidx] = previous

    minimum = 0
    last = -1
    for e in range(m):
        candidate = exterior[e] + left_dangle[e]
        if candidate < minimum:
            minimum = candidate
            last = e

    prediction = np.full(n, -1, dtype=np.int32)
    task_a = np.empty(2 * m + 8, dtype=np.int32)
    task_b = np.empty(2 * m + 8, dtype=np.int32)
    tasks = 0
    e = last
    while e >= 0:
        task_a[tasks] = exterior_start[e]
        task_b[tasks] = e
        tasks += 1
        e = exterior_previous[e]

    while tasks > 0:
        tasks -= 1
        a = task_a[tasks]
        b = task_b[tasks]
        i = active[a]
        j = active[b]
        prediction[i] = j
        prediction[j] = i
        kind = mode[a, b]
        if kind == 1:
            task_a[tasks] = inner_p[a, b]
            task_b[tasks] = inner_q[a, b]
            tasks += 1
        elif kind == 2:
            e = multi_end[a, b]
            path_kind = 2
            while e >= 0:
                if path_kind == 1:
                    task_a[tasks] = one_start[a, e]
                    task_b[tasks] = e
                    tasks += 1
                    break
                task_a[tasks] = many_start[a, e]
                task_b[tasks] = e
                tasks += 1
                path_kind = many_kind[a, e]
                e = many_previous[a, e]
    return minimum, prediction


def make_parameters(model, n):
    source = model.vienna185_params()
    letters = "ACG"
    types = ("GC", "CG")

    def cents(value):
        return int(round(100.0 * float(value)))

    def size_table(name):
        result = np.zeros(n + 1, dtype=np.int32)
        table = source[name]
        for k in range(n + 1):
            if k in table:
                result[k] = cents(table[k])
            elif k > 30:
                result[k] = cents(table[30]) + int(
                    100.0 * source["loop_extrapolation"] * math.log(k / 30.0))
            else:
                result[k] = 1000000
        return result

    stack = np.zeros((2, 2), dtype=np.int32)
    mh = np.zeros((2, 3, 3), dtype=np.int32)
    mi = np.zeros((2, 3, 3), dtype=np.int32)
    d3 = np.zeros((2, 3), dtype=np.int32)
    d5 = np.zeros((2, 3), dtype=np.int32)
    int11 = np.zeros((2, 2, 3, 3), dtype=np.int32)
    int21 = np.zeros((2, 2, 3, 3, 3), dtype=np.int32)
    int22 = np.zeros((2, 2, 3, 3, 3, 3), dtype=np.int32)
    for a, outer in enumerate(types):
        for x, bx in enumerate(letters):
            d3[a, x] = cents(source["dangle3"].get((outer, bx), 0.0))
            d5[a, x] = cents(source["dangle5"].get((outer, bx), 0.0))
            for y, by in enumerate(letters):
                mh[a, x, y] = cents(source["mismatch_hairpin"].get((outer, bx, by), 0.0))
                mi[a, x, y] = cents(source["mismatch_interior"].get((outer, bx, by), 0.0))
        for b, inner in enumerate(types):
            reverse = inner[::-1]
            stack[a, b] = cents(source["stack"][(outer, reverse)])
            for x, bx in enumerate(letters):
                for y, by in enumerate(letters):
                    int11[a, b, x, y] = cents(source["int11"][(outer, reverse, bx, by)])
                    for z, bz in enumerate(letters):
                        int21[a, b, x, y, z] = cents(source["int21"][(outer, reverse, bx, by, bz)])
                        for w, bw in enumerate(letters):
                            int22[a, b, x, y, z, w] = cents(
                                source["int22"][(outer, reverse, bx, by, bz, bw)])
    tetra = np.zeros(729, dtype=np.int32)
    for word, bonus in source.get("tetraloops", {}).items():
        if len(word) == 6 and all(b in letters for b in word):
            code = 0
            for b in word:
                code = 3 * code + letters.index(b)
            tetra[code] = cents(bonus)
    ml = source["multiloop"]
    ni = source["ninio"]
    return (
        size_table("hairpin"), size_table("bulge"), size_table("interior"),
        stack, mh, mi, int11, int21, int22, d3, d5, tetra,
        cents(ml["closing"]), cents(ml["per_branch"]), cents(ml["per_unpaired"]),
        cents(ni["per_nt"]), cents(ni["max"]),
    )


@njit(nogil=True)
def mutual_information(genomes):
    samples, dimensions = genomes.shape
    marginal = np.zeros((dimensions, 6), dtype=np.float64)
    entropy = np.zeros(dimensions, dtype=np.float64)
    result = np.zeros((dimensions, dimensions), dtype=np.float64)
    for u in range(dimensions):
        for r in range(samples):
            marginal[u, genomes[r, u]] += 1.0
        for a in range(6):
            p = marginal[u, a] / samples
            if p > 0.0:
                entropy[u] -= p * math.log(p)
    for u in range(dimensions):
        if entropy[u] < 1e-10:
            continue
        for v in range(u):
            if entropy[v] < 1e-10:
                continue
            joint = np.zeros((6, 6), dtype=np.float64)
            for r in range(samples):
                joint[genomes[r, u], genomes[r, v]] += 1.0
            mi = 0.0
            for a in range(6):
                for b in range(6):
                    count = joint[a, b]
                    if count > 0.0:
                        mi += count / samples * math.log(
                            count * samples / (marginal[u, a] * marginal[v, b]))
            value = mi / math.sqrt(entropy[u] * entropy[v])
            result[u, v] = value
            result[v, u] = value
    return result


def design(target, model, run, rng):
    started = time.monotonic()
    n = len(target)
    pairs = list(model.pairs)
    pt = list(model.pt)
    pair_set = set(pairs)
    if not pairs:
        model.evaluate("A" * n)
        return

    fallback = ["A"] * n
    for i, j in pairs:
        fallback[i], fallback[j] = "G", "C"
    bootstrap = model.evaluate("".join(fallback))
    if bootstrap.solved:
        return

    run.phase("pyramid-founders")
    children = {-1: []}
    unpaired = {-1: []}
    parent = {}
    nesting = [-1]
    for p, c in enumerate(target):
        if c == "(":
            parent[p] = nesting[-1]
            children[nesting[-1]].append(p)
            children[p] = []
            unpaired[p] = []
            nesting.append(p)
        elif c == ")":
            nesting.pop()
        else:
            unpaired[nesting[-1]].append(p)

    helices = []
    for i, j in pairs:
        if (i - 1, j + 1) in pair_set:
            continue
        h = []
        while (i, j) in pair_set:
            h.append((i, j))
            i += 1
            j -= 1
        helices.append(h)

    initial = ["A"] * n
    for h in helices:
        for k, (i, j) in enumerate(h):
            initial[i], initial[j] = ("GC", "CG")[k % 2]
    for closing, ups in unpaired.items():
        if closing >= 0 and not children[closing] and len(ups) > 3:
            initial[ups[0]] = "G"
    first = model.evaluate("".join(initial))
    if first.solved:
        return

    reading = set()
    gaps_by_loop = {}
    for closing, branches in children.items():
        previous = closing + 1 if closing >= 0 else 0
        end = pt[closing] if closing >= 0 else n
        gaps = []
        for branch in branches:
            gaps.append(list(range(previous, branch)))
            previous = pt[branch] + 1
        gaps.append(list(range(previous, end)))
        gaps_by_loop[closing] = gaps
        if closing < 0 or len(branches) > 1:
            for positions in gaps:
                if positions:
                    reading.update((positions[0], positions[-1]))
        elif not branches:
            positions = gaps[0]
            if len(positions) == 4:
                reading.update(positions)
            elif len(positions) >= 5:
                reading.update((positions[0], positions[-1]))
        else:
            left, right = gaps
            if left and right:
                if len(left) <= 2 and len(right) <= 2:
                    reading.update(left)
                    reading.update(right)
                else:
                    reading.update((left[0], left[-1], right[0], right[-1]))
            elif len(left) + len(right) <= 3:
                reading.update(left)
                reading.update(right)

    units = [tuple(p) for p in pairs]
    position_unit = [-1] * n
    for u, (i, j) in enumerate(pairs):
        position_unit[i] = position_unit[j] = u
    for p in sorted(reading):
        if pt[p] < 0:
            position_unit[p] = len(units)
            units.append((p,))
    d = len(units)
    npairs = len(pairs)
    pair_options = ("GC", "CG", "AU", "UA", "GU", "UG")
    base_options = "AGCU"

    def decode(genes):
        chars = ["A"] * n
        for u, positions in enumerate(units):
            if u < npairs:
                i, j = positions
                chars[i], chars[j] = pair_options[genes[u]]
            else:
                chars[positions[0]] = base_options[genes[u]]
        return "".join(chars)

    def encode(seq):
        genes = []
        for u, positions in enumerate(units):
            if u < npairs:
                i, j = positions
                word = seq[i] + seq[j]
                if word not in pair_options:
                    word = "GC"
                genes.append(pair_options.index(word))
            else:
                genes.append(base_options.index(seq[positions[0]]))
        return tuple(genes)

    def reduced(seq):
        chars = list(seq)
        for i, j in pairs:
            if chars[i] + chars[j] not in ("GC", "CG"):
                word = "CG" if chars[i] == "C" or chars[j] == "G" else "GC"
                chars[i], chars[j] = word
        for p in range(n):
            if pt[p] < 0 and (p not in reading or chars[p] == "U"):
                chars[p] = "A"
        return decode(encode("".join(chars)))

    physical = []
    physical_seen = set()

    def add_group(group):
        group = tuple(sorted(set(group)))
        if len(group) > 1 and group not in physical_seen:
            physical_seen.add(group)
            physical.append(group)

    helix_for_unit = {}
    for h in helices:
        hu = tuple(position_unit[i] for i, j in h)
        add_group(hu)
        for u in hu:
            helix_for_unit[u] = hu

    loop_groups = {}
    for closing, branches in children.items():
        group = set()
        if closing >= 0:
            group.update(helix_for_unit[position_unit[closing]])
        for branch in branches:
            group.update(helix_for_unit[position_unit[branch]])
        for p in unpaired[closing]:
            if position_unit[p] >= 0:
                group.add(position_unit[p])
        group = tuple(sorted(group))
        loop_groups[closing] = group
        add_group(group)
    for closing in children:
        if closing >= 0:
            above = parent[closing]
            group = set(loop_groups[closing])
            group.update(loop_groups[above])
            if len(group) <= 30:
                add_group(group)

    # Small faces of sequence space are enumerated, not sampled from donors.
    # Primitive loop scopes complement the larger physical linkage groups.
    surgery_blocks = set()
    for group in physical:
        if 2 <= len(group) <= 8:
            surgery_blocks.add(group)
    for closing, branches in children.items():
        scope = set()
        if closing >= 0:
            scope.add(position_unit[closing])
        scope.update(position_unit[p] for p in branches)
        scope.update(position_unit[p] for p in unpaired[closing] if position_unit[p] >= 0)
        if 2 <= len(scope) <= 8:
            surgery_blocks.add(tuple(sorted(scope)))
            extended = set(scope)
            for u in tuple(scope):
                if u < npairs:
                    extended.update(helix_for_unit[u])
            if len(extended) <= 8:
                surgery_blocks.add(tuple(sorted(extended)))
    surgery_blocks = sorted(surgery_blocks)

    prior = np.zeros((d, d), dtype=np.float64)
    for group in physical:
        strength = 0.12 / math.sqrt(len(group))
        for u in group:
            for v in group:
                if u != v:
                    prior[u, v] = max(prior[u, v], strength)

    singletons = [(u,) for u in range(d)]
    real_results = {first.seq: first, bootstrap.seq: bootstrap}
    judge_queue = []
    raw_folds = 0
    assemblies = 0
    founder_count = 0
    cached_trials = 0
    pruned_trials = 0
    screen_checks = 0
    mosaic_skips = 0
    report_count = 0
    elite_limit = None

    def fitness(state, family):
        w = 0 if family == 0 else 3
        return state["gap"] + w * state["dist"], state["gap"], state["dist"]

    def judged_state(result):
        return {
            "seq": result.seq, "genes": encode(result.seq),
            "gap": max(0, int(round(result.gap * 100.0))),
            "dist": result.bp_distance,
        }

    best = [None, None]
    archive = []
    pending_archive = []

    def remember(states):
        nonlocal assemblies, archive, elite_limit
        for state in states:
            assemblies += 1
            pending_archive.append(state)
            for family in (0, 1):
                if best[family] is None or fitness(state, family) < fitness(best[family], family):
                    best[family] = state
            if state["gap"] == 0:
                judge_queue.append(state["seq"])
        if len(pending_archive) >= 192:
            values = {s["seq"]: s for s in archive + pending_archive}
            pending_archive.clear()
            values = list(values.values())
            selected = {}
            cutoffs = []
            for family in (0, 1):
                ranked = sorted(values, key=lambda s, f=family: fitness(s, f))
                chosen = ranked[:48]
                for state in chosen:
                    selected[state["seq"]] = state
                if len(chosen) == 48:
                    cutoffs.append(fitness(chosen[-1], family)[0])
            archive = list(selected.values())
            elite_limit = max(cutoffs) if len(cutoffs) == 2 else None

    def verify(sequences):
        unknown = list(dict.fromkeys(seq for seq in sequences if seq not in real_results))
        if not unknown:
            return any(real_results[seq].solved for seq in sequences if seq in real_results)
        results = model.evaluate_many(unknown)
        for result in results:
            real_results[result.seq] = result
            if result.solved:
                return True
        return False

    seed_sequences = [reduced(first.seq)]
    try:
        seed_sequences.extend(
            reduced(seq) for seq, energy in model.vienna185_min_energy_sequence(target, k=8))
    except ValueError:
        pass
    for style in range(24):
        genes = [0] * d
        for hi, h in enumerate(helices):
            orientation = (hi + style) % 2
            if style >= 8:
                orientation = rng.randrange(2)
            for k, (i, j) in enumerate(h):
                u = position_unit[i]
                if style % 3 == 0:
                    genes[u] = orientation
                elif style % 3 == 1:
                    genes[u] = orientation ^ (k % 2)
                else:
                    genes[u] = rng.randrange(2)
        for u in range(npairs, d):
            p = units[u][0]
            genes[u] = 1 if initial[p] == "G" else 0
            if style >= 12 and rng.random() < 0.5:
                genes[u] = rng.randrange(2)
        seed_sequences.append(decode(tuple(genes)))
    seed_sequences = list(dict.fromkeys(seed_sequences))

    use_sparse = 2 * npairs < 0.78 * n
    max_interior = 0
    for closing, branches in children.items():
        if closing >= 0 and len(branches) == 1:
            max_interior = max(max_interior, sum(len(g) for g in gaps_by_loop[closing]))
    if max_interior > 30:
        use_sparse = False

    raw_cache = OrderedDict()
    cores = max(1, min(16, int(run.resources().get("n_cores", 1))))
    par = None
    pruning_enabled = False
    translation = np.zeros(256, dtype=np.int8)
    translation[ord("C")] = 1
    translation[ord("G")] = 2

    def numeric(seq):
        return translation[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

    if use_sparse:
        run.phase("compile-min-plus-folding-grammar")
        par = make_parameters(model, n)
        openings = np.array([i for i, j in pairs], dtype=np.int32)
        tpt = np.array(pt, dtype=np.int32)
        max_degree = max(1, max(len(v) for v in children.values()))
        kids = np.full((n + 1, max_degree), -1, dtype=np.int32)
        counts = np.zeros(n + 1, dtype=np.int32)
        for closing, branches in children.items():
            row = n if closing < 0 else closing
            counts[row] = len(branches)
            for k, p in enumerate(branches):
                kids[row, k] = p

        def calculate_prepared(item):
            seq, bases, et = item
            mfe, prediction = sparse_fold(bases, par)
            common = sum(1 for i, j in pairs if prediction[i] == j)
            count = int(np.count_nonzero(prediction >= 0)) // 2
            return {
                "seq": seq, "genes": encode(seq),
                "gap": max(0, int(et) - int(mfe)),
                "dist": npairs + count - 2 * common,
                "prediction": prediction, "mfe": int(mfe),
            }

        def calculate(seq):
            bases = numeric(seq)
            et = int(planted_energy(bases, openings, tpt, kids, counts, par))
            return calculate_prepared((seq, bases, et))

        warm = calculate(seed_sequences[0])
        raw_cache[warm["seq"]] = warm
        raw_folds += 1
        pruning_enabled = (
            int(structure_energy(numeric(warm["seq"]), warm["prediction"], par)) == warm["mfe"])

    cert_records = {}
    cert_seen = OrderedDict()
    cert_keys = []
    cert_rows = np.empty((0, n), dtype=np.int32)
    cert_lows = np.empty(0, dtype=np.int32)
    cert_highs = np.empty(0, dtype=np.int32)
    cert_full = np.empty(0, dtype=np.bool_)
    cert_uses = np.empty(0, dtype=np.int64)
    cert_serial = 0

    def harvest_certificates(state):
        nonlocal cert_serial
        prediction = state.get("prediction")
        if prediction is None:
            return
        fingerprint = prediction.tobytes()
        if fingerprint in cert_seen:
            return
        cert_seen[fingerprint] = True
        if len(cert_seen) > 2048:
            cert_seen.popitem(last=False)

        def add(lo, hi, is_full):
            nonlocal cert_serial
            segment = prediction if is_full else prediction[lo:hi + 1]
            key = lo, hi, is_full, segment.tobytes()
            existing = cert_records.get(key)
            cert_serial += 1
            if existing is not None:
                existing["last"] = cert_serial
                return
            row = np.full(n, -1, dtype=np.int32)
            if is_full:
                row[:] = prediction
            else:
                row[lo:hi + 1] = segment
            cert_records[key] = {
                "row": row, "lo": lo, "hi": hi, "full": is_full,
                "score": 0.0, "last": cert_serial,
            }

        add(0, n - 1, True)
        for i, j in pairs:
            if prediction[i] != j:
                continue
            branches = []
            p = i + 1
            while p < j:
                q = int(prediction[p])
                if q > p:
                    branches.append(p)
                    p = q + 1
                else:
                    p += 1
            if branches != children[i]:
                add(i, j, False)

    def refresh_certificates(states):
        nonlocal cert_rows, cert_lows, cert_highs, cert_full
        nonlocal cert_uses, cert_keys, cert_records
        if not use_sparse or not pruning_enabled:
            return
        for key, use in zip(cert_keys, cert_uses):
            record = cert_records.get(key)
            if record is not None:
                record["score"] += float(use)
        for record in cert_records.values():
            record["score"] *= 0.94
        for state in states:
            if state is not None:
                harvest_certificates(state)

        selected = {}
        for is_full, exploit, recent in ((False, 64, 32), (True, 8, 8)):
            candidates = [(key, record) for key, record in cert_records.items()
                          if record["full"] == is_full]
            ranked = sorted(candidates,
                            key=lambda item: (item[1]["score"], item[1]["last"]), reverse=True)
            for key, record in ranked[:exploit]:
                selected[key] = record
            newest = sorted(candidates, key=lambda item: item[1]["last"], reverse=True)
            for key, record in newest[:recent]:
                selected[key] = record
        chosen = sorted(selected.items(), key=lambda item: (
            item[1]["hi"], item[1]["lo"], item[1]["full"],
            -item[1]["score"], -item[1]["last"]))
        cert_keys = [key for key, record in chosen]
        if chosen:
            cert_rows = np.stack([r["row"] for key, r in chosen])
            cert_lows = np.array([r["lo"] for key, r in chosen], dtype=np.int32)
            cert_highs = np.array([r["hi"] for key, r in chosen], dtype=np.int32)
            cert_full = np.array([r["full"] for key, r in chosen], dtype=np.bool_)
        else:
            cert_rows = np.empty((0, n), dtype=np.int32)
            cert_lows = np.empty(0, dtype=np.int32)
            cert_highs = np.empty(0, dtype=np.int32)
            cert_full = np.empty(0, dtype=np.bool_)
        cert_uses = np.zeros(len(chosen), dtype=np.int64)
        if len(cert_records) > 1600:
            keep = set(selected)
            useful = sorted(cert_records, key=lambda key: (
                cert_records[key]["score"], cert_records[key]["last"]), reverse=True)
            keep.update(useful[:700])
            newest = sorted(cert_records, key=lambda key: cert_records[key]["last"], reverse=True)
            keep.update(newest[:400])
            cert_records = {key: record for key, record in cert_records.items() if key in keep}

    pyramids = [[], []]
    max_levels = 18
    level_capacity = 224

    def new_level():
        return {"members": [], "seen": set(), "insertions": 0, "fos": None, "built_at": -100}

    def ensure_level(family, level):
        while len(pyramids[family]) <= level:
            pyramids[family].append(new_level())
        return pyramids[family][level]

    def insert(level_data, state, family):
        if state["seq"] in level_data["seen"]:
            return
        level_data["seen"].add(state["seq"])
        level_data["insertions"] += 1
        members = level_data["members"]
        if len(members) < level_capacity:
            members.append(state)
        else:
            probability = level_capacity / level_data["insertions"]
            if rng.random() < probability:
                index = rng.randrange(level_capacity)
                champion = min(range(len(members)), key=lambda k: fitness(members[k], family))
                if index == champion:
                    index = (index + 1) % level_capacity
                members[index] = state
            elif fitness(state, family) < fitness(
                    max(members, key=lambda s: fitness(s, family)), family):
                index = rng.randrange(min(12, len(members)))
                members[index] = state
        if len(level_data["seen"]) > 12000:
            level_data["seen"] = {s["seq"] for s in members}

    def linkage_fos(level_data):
        members = level_data["members"]
        count = len(members)
        if (level_data["fos"] is not None
                and level_data["insertions"] - level_data["built_at"] < 16):
            return level_data["fos"]
        groups = list(singletons) + list(physical)
        if count >= 8 and d > 1:
            sample = members
            if count > 160:
                sample = rng.sample(members, 160)
            genomes = np.array([s["genes"] for s in sample], dtype=np.int8)
            information = mutual_information(genomes)
            similarity = information + prior
            size = 2 * d - 1
            matrix = np.full((size, size), -1e20, dtype=np.float64)
            for i in range(d):
                for j in range(i):
                    matrix[i, j] = similarity[i, j] + rng.random() * 0.0001
            clusters = [(u,) for u in range(d)]
            weights = [1] * d
            active = set(range(d))
            max_group = max(12, min(48, d // 2))
            for unused in range(d - 1):
                flat = int(np.argmax(matrix))
                a, b = divmod(flat, size)
                if a not in active or b not in active:
                    break
                merged = tuple(sorted(clusters[a] + clusters[b]))
                c = len(clusters)
                clusters.append(merged)
                weights.append(weights[a] + weights[b])
                for k in active:
                    if k == a or k == b:
                        continue
                    va = matrix[max(a, k), min(a, k)]
                    vb = matrix[max(b, k), min(b, k)]
                    matrix[c, k] = (weights[a] * va + weights[b] * vb) / weights[c]
                matrix[a, :] = -1e20
                matrix[:, a] = -1e20
                matrix[b, :] = -1e20
                matrix[:, b] = -1e20
                active.remove(a)
                active.remove(b)
                active.add(c)
                if 1 < len(merged) <= max_group:
                    groups.append(merged)
        groups = list(dict.fromkeys(groups))
        level_data["fos"] = groups
        level_data["built_at"] = level_data["insertions"]
        return groups

    native = not use_sparse

    def point_allele(u, old):
        if not native:
            if u < npairs:
                return 1 - old
            if rng.random() < 0.94:
                return 1 - old if old < 2 else rng.randrange(2)
            return rng.choice([v for v in range(3) if v != old])
        count = 6 if u < npairs else 4
        if u < npairs and old < 2 and rng.random() < 0.45:
            return 1 - old
        return rng.choice([v for v in range(count) if v != old])

    seed_queue = [encode(seq) for seq in seed_sequences]
    rng.shuffle(seed_queue)

    def random_founder(family):
        nonlocal founder_count
        founder_count += 1
        if seed_queue:
            return seed_queue.pop()
        r = rng.random()
        available = archive + pending_archive[-32:]
        if available and r < 0.22:
            order = sorted(available, key=lambda s: fitness(s, family))[:32]
            base = rng.choice(order)
            genes = list(base["genes"])
            if len(order) > 1 and rng.random() < 0.5:
                donor = rng.choice(order)["genes"]
                for group in rng.sample(physical, min(len(physical), rng.randint(2, 6))):
                    for u in group:
                        genes[u] = donor[u]
            changes = max(3, int(d * rng.uniform(0.06, 0.25)))
            for u in rng.sample(range(d), min(d, changes)):
                genes[u] = point_allele(u, genes[u])
            return tuple(genes)
        genes = [0] * d
        style = rng.randrange(4)
        for h in helices:
            orientation = rng.randrange(2)
            for k, (i, j) in enumerate(h):
                if style == 0:
                    allele = orientation
                elif style == 1:
                    allele = orientation ^ (k % 2)
                else:
                    allele = rng.randrange(2)
                if native and rng.random() < 0.10:
                    allele = rng.randrange(6)
                genes[position_unit[i]] = allele
        for u in range(npairs, d):
            r = rng.random()
            genes[u] = 0 if r < 0.48 else (1 if r < 0.97 else 2)
            if native and rng.random() < 0.05:
                genes[u] = 3
        return tuple(genes)

    def make_job(state, family):
        groups = list(singletons)
        rng.shuffle(groups)
        return {
            "state": state, "family": family, "stage": "local",
            "pass": 0, "level": 0, "top_visits": 0,
            "groups": groups, "index": 0, "gain": False,
        }

    def enter_level(job, level):
        family = job["family"]
        data = ensure_level(family, level)
        insert(data, job["state"], family)
        groups = list(linkage_fos(data))
        rng.shuffle(groups)
        job["stage"] = "mix"
        job["level"] = level
        job["groups"] = groups
        job["index"] = 0
        job["gain"] = False

    def next_proposal(job):
        for unused in range(2000):
            if job["index"] >= len(job["groups"]):
                if job["stage"] == "local":
                    job["pass"] += 1
                    if job["gain"] and job["pass"] < 5:
                        job["groups"] = list(singletons)
                        rng.shuffle(job["groups"])
                        job["index"] = 0
                        job["gain"] = False
                        continue
                    enter_level(job, 0)
                    continue
                if job["gain"]:
                    next_level = job["level"] + 1
                    if next_level < max_levels:
                        enter_level(job, next_level)
                        continue
                    job["top_visits"] += 1
                    if job["top_visits"] < 4:
                        enter_level(job, max_levels - 1)
                        continue
                return None
            group = job["groups"][job["index"]]
            job["index"] += 1
            genes = list(job["state"]["genes"])
            changed = False
            if job["stage"] == "local":
                u = group[0]
                genes[u] = point_allele(u, genes[u])
                changed = True
            else:
                data = pyramids[job["family"]][job["level"]]
                members = data["members"]
                for attempt in range(7):
                    donor = rng.choice(members)["genes"]
                    if any(donor[u] != genes[u] for u in group):
                        for u in group:
                            genes[u] = donor[u]
                        changed = True
                        break
                if not changed and len(group) == 1 and rng.random() < 0.08:
                    u = group[0]
                    genes[u] = point_allele(u, genes[u])
                    changed = True
            if changed:
                return tuple(genes)
        return None

    slots = max(12, min(32, cores * 3))
    jobs = [None] * slots
    job_families = [1 if k % 4 == 0 else 0 for k in range(slots)]
    raw_deadline = 1510.0
    last_report = time.monotonic()
    ticks = 0
    raw_disagreement = 0

    # This search has no random draws and does not insert into the pyramid.
    # Its only communication back is exact cached folds and judge evaluations.
    surgery_pool = {}
    surgery_expanded = set()
    surgery_work = None
    surgery_seconds = 0.0
    surgery_folds = 0
    surgery_round = 0
    surgery_best = None

    def surgery_key(state):
        return state["gap"], state["dist"]

    def surgery_weighted(state):
        return state["gap"] + 2 * state["dist"], state["gap"], state["dist"]

    def surgery_trim():
        nonlocal surgery_pool
        if len(surgery_pool) <= 80:
            return
        values = list(surgery_pool.values())
        chosen = {}
        for key in (surgery_key, surgery_weighted):
            ranked = sorted(values, key=key)
            selected = []
            for state in ranked:
                if len(selected) >= 24:
                    break
                genes = state["genes"]
                if selected and all(
                    sum(a != b for a, b in zip(genes, old["genes"])) < 2
                    for old in selected
                ):
                    continue
                selected.append(state)
                chosen[state["seq"]] = state
        # Preserve alternative structural phenotypes, not just numerical ties.
        fingerprints = set()
        for state in sorted(values, key=surgery_weighted):
            prediction = state.get("prediction")
            if prediction is None:
                continue
            fingerprint = prediction.tobytes()
            if fingerprint not in fingerprints:
                fingerprints.add(fingerprint)
                chosen[state["seq"]] = state
                if len(fingerprints) >= 16:
                    break
        surgery_pool = chosen

    def surgery_neighbors(base):
        genes = base["genes"]
        prediction = base["prediction"]
        weights = [0] * d
        direct = set()
        for p in range(n):
            if prediction[p] != pt[p]:
                u = position_unit[p]
                if u >= 0:
                    direct.add(u)
                    weights[u] += 5
                for q in (p - 2, p - 1, p + 1, p + 2):
                    if 0 <= q < n:
                        v = position_unit[q]
                        if v >= 0:
                            weights[v] += 2 if abs(q - p) == 1 else 1
        for group in surgery_blocks:
            if any(u in direct for u in group):
                for u in group:
                    weights[u] += 1
        ranked = sorted(range(d), key=lambda u: (-weights[u], u))
        focus = [u for u in ranked if weights[u] > 0][:32]
        alternatives = [
            tuple(a for a in range(2 if u < npairs else 3) if a != genes[u])
            for u in range(d)
        ]

        def mutations():
            # All single changes are covered, including indirect suppressors.
            for u in ranked:
                for a in alternatives[u]:
                    g = list(genes)
                    g[u] = a
                    yield tuple(g)

            # Scan both mutations together even when each single is detrimental.
            for x, u in enumerate(focus):
                for v in focus[x + 1:]:
                    for a in alternatives[u]:
                        for b in alternatives[v]:
                            g = list(genes)
                            g[u], g[v] = a, b
                            yield tuple(g)

            # Complete factorial redesign of a few implicated physical blocks.
            # This crosses higher-order barriers without an acceptance walk.
            ranked_blocks = []
            for group in surgery_blocks:
                if not any(u in direct for u in group):
                    continue
                count = 1
                for u in group:
                    count *= 2 if u < npairs else 3
                if count > 2048:
                    continue
                score = sum(weights[u] for u in group) / math.sqrt(len(group))
                ranked_blocks.append((-score, group))
            ranked_blocks.sort()
            for unused, group in ranked_blocks[:4]:
                domains = [range(2 if u < npairs else 3) for u in group]
                for alleles in itertools.product(*domains):
                    changes = sum(genes[u] != a for u, a in zip(group, alleles))
                    if changes < 3:
                        continue
                    g = list(genes)
                    for u, a in zip(group, alleles):
                        g[u] = a
                    yield tuple(g)

        return mutations()

    with ThreadPoolExecutor(max_workers=cores) as workers:
        def filtered_calculate(item):
            seq, bases, et, threshold = item
            if threshold is not None and pruning_enabled and len(cert_lows) > 0:
                bound = int(mosaic_bound(
                    bases, et, openings, tpt, kids, counts,
                    cert_rows, cert_lows, cert_highs, cert_full, cert_uses,
                    threshold, par))
                if bound > threshold:
                    return {
                        "seq": seq, "genes": encode(seq), "gap": bound,
                        "dist": 0, "screened": True,
                    }
            return calculate_prepared((seq, bases, et))

        def evaluate_genomes(genomes, parent_states=None):
            nonlocal raw_folds, cached_trials, pruned_trials
            nonlocal screen_checks, mosaic_skips
            sequences = [decode(g) for g in genomes]
            unique = list(dict.fromkeys(sequences))
            if native:
                unknown = [s for s in unique if s not in real_results]
                if unknown:
                    results = model.evaluate_many(unknown)
                    for result in results:
                        real_results[result.seq] = result
                        if result.solved:
                            return [], True
                states = [judged_state(real_results[s]) for s in sequences]
                remember(states)
                return states, False

            unknown = [s for s in unique if s not in raw_cache]
            cached_trials += len(sequences) - len(unknown)
            owners_by_seq = {}
            if parent_states is not None and elite_limit is not None and pruning_enabled:
                for seq, descriptor in zip(sequences, parent_states):
                    owners_by_seq.setdefault(seq, []).append(descriptor)

            prepared = []
            rejected = {}
            for seq in unknown:
                bases = numeric(seq)
                et = int(planted_energy(bases, openings, tpt, kids, counts, par))
                descriptors = owners_by_seq.get(seq)
                bound = -1
                threshold = None
                if descriptors:
                    threshold = max(
                        elite_limit,
                        max(fitness(state, family)[0] for state, family in descriptors))
                    for state, family in descriptors[:3]:
                        prediction = state.get("prediction")
                        if prediction is None:
                            continue
                        screen_checks += 1
                        rival = int(structure_energy(bases, prediction, par))
                        if rival < 100000000:
                            bound = max(bound, et - rival)
                            if bound > threshold:
                                break
                if threshold is not None and bound > threshold:
                    rejected[seq] = {
                        "seq": seq, "genes": encode(seq), "gap": int(bound), "dist": 0,
                    }
                    pruned_trials += 1
                else:
                    prepared.append((seq, bases, et, threshold))

            if prepared:
                for state in workers.map(filtered_calculate, prepared):
                    if state.get("screened", False):
                        rejected[state["seq"]] = state
                        pruned_trials += 1
                        mosaic_skips += 1
                    else:
                        raw_cache[state["seq"]] = state
                        raw_folds += 1
            states = [rejected[s] if s in rejected else raw_cache[s] for s in sequences]
            remember(states)
            if len(raw_cache) > 26000:
                while len(raw_cache) > 18000:
                    raw_cache.popitem(last=False)
            return states, False

        def surgery_burst():
            nonlocal surgery_pool, surgery_work, surgery_seconds
            nonlocal surgery_folds, surgery_round, surgery_best
            nonlocal raw_folds
            if native or raw_disagreement != 0 or not pruning_enabled:
                return False
            sources = [s for s in best if s is not None and s.get("prediction") is not None]
            sources.extend(sorted(archive, key=surgery_key)[:4])
            for state in sources:
                if state["gap"] <= 100 and state.get("prediction") is not None:
                    surgery_pool[state["seq"]] = state
                    if surgery_best is None or surgery_key(state) < surgery_key(surgery_best):
                        surgery_best = state
            if not surgery_pool:
                return False

            elapsed = time.monotonic() - started
            allowance = min(80.0, 0.16 * elapsed) - surgery_seconds
            if allowance < 0.25:
                return False
            entered = time.monotonic()
            deadline = entered + min(1.6, allowance)
            run.phase("exhaustive-defect-surgery")
            checks = []
            while time.monotonic() < deadline:
                if surgery_work is not None:
                    base = surgery_work["base"]
                    candidates = [
                        s for s in surgery_pool.values()
                        if s["seq"] not in surgery_expanded
                    ]
                    if candidates:
                        candidate = min(candidates, key=surgery_key)
                        # Follow a strict improvement immediately; the interrupted
                        # neighborhood remains represented by its cached evaluations.
                        if surgery_key(candidate) < surgery_key(base):
                            surgery_work = None

                if surgery_work is None:
                    candidates = [
                        s for s in surgery_pool.values()
                        if s["seq"] not in surgery_expanded
                    ]
                    if not candidates:
                        break
                    surgery_round += 1
                    order = surgery_weighted if surgery_round % 3 == 0 else surgery_key
                    base = min(candidates, key=order)
                    surgery_expanded.add(base["seq"])
                    surgery_work = {
                        "base": base, "iterator": surgery_neighbors(base), "seen": set(),
                    }

                base = surgery_work["base"]
                prepared = []
                found = []
                finished = False
                threshold = max(60, base["gap"] + 35)
                # Fixed-size blocks make exhaustive searches resumable and keep
                # them subordinate to the accuracy-preserving pyramid.
                attempts = 0
                while len(prepared) < 192 and attempts < 1800:
                    attempts += 1
                    try:
                        genes = next(surgery_work["iterator"])
                    except StopIteration:
                        finished = True
                        break
                    if genes in surgery_work["seen"]:
                        continue
                    surgery_work["seen"].add(genes)
                    seq = decode(genes)
                    cached = raw_cache.get(seq)
                    if cached is not None:
                        found.append(cached)
                        continue
                    bases = numeric(seq)
                    et = int(planted_energy(bases, openings, tpt, kids, counts, par))
                    # A single valid rival can safely exclude a sequence from
                    # this bounded excursion. It does not supply its fitness.
                    rival = int(structure_energy(bases, base["prediction"], par))
                    if rival < 100000000 and et - rival > threshold:
                        continue
                    prepared.append((seq, bases, et))

                if prepared:
                    computed = list(workers.map(calculate_prepared, prepared))
                    for state in computed:
                        raw_cache[state["seq"]] = state
                    raw_folds += len(computed)
                    surgery_folds += len(computed)
                    found.extend(computed)

                for state in found:
                    if state["gap"] <= threshold:
                        surgery_pool[state["seq"]] = state
                    if surgery_best is None or surgery_key(state) < surgery_key(surgery_best):
                        surgery_best = state
                        checks.append(state["seq"])
                    if state["gap"] == 0:
                        checks.append(state["seq"])
                surgery_trim()
                if finished:
                    surgery_work = None
                if checks:
                    if verify(list(dict.fromkeys(checks))):
                        surgery_seconds += time.monotonic() - entered
                        return True
                    checks.clear()
                if not prepared and not found and not finished and attempts == 0:
                    break
            surgery_seconds += time.monotonic() - entered
            if len(raw_cache) > 26000:
                while len(raw_cache) > 18000:
                    raw_cache.popitem(last=False)
            return False

        initial_states, solved = evaluate_genomes([encode(s) for s in seed_sequences])
        if solved:
            return
        remember(initial_states)

        if use_sparse:
            for state in initial_states:
                if int(structure_energy(
                        numeric(state["seq"]), state["prediction"], par)) != state["mfe"]:
                    pruning_enabled = False
                    break
            checks = [seed_sequences[0]]
            checks.extend(s["seq"] for s in best if s is not None)
            checks.extend(judge_queue)
            judge_queue.clear()
            if verify(list(dict.fromkeys(checks))):
                return
            disagreements = []
            for state in initial_states:
                real = real_results.get(state["seq"])
                if real is not None:
                    disagreements.append(abs(state["gap"] - int(round(100 * real.gap))))
            if disagreements:
                raw_disagreement = max(disagreements)
            run.log("Grammar/judge discrepancy %.3g kcal/mol; certificates %s" % (
                raw_disagreement * 0.01, "enabled" if pruning_enabled else "disabled"))
            refresh_certificates(initial_states)
            if pruning_enabled and len(cert_lows):
                warm_bases = numeric(seed_sequences[0])
                mosaic_bound(
                    warm_bases,
                    int(planted_energy(warm_bases, openings, tpt, kids, counts, par)),
                    openings, tpt, kids, counts, cert_rows, cert_lows,
                    cert_highs, cert_full, cert_uses, 100000000, par)
                cert_uses[:] = 0

        run.phase("full-alphabet-genetic-pyramid" if native else "certified-min-plus-pyramid")
        while time.monotonic() - started < 1788.0:
            ticks += 1
            elapsed = time.monotonic() - started
            if not native and elapsed >= raw_deadline:
                run.phase("alphabet-expansion")
                checks = [s["seq"] for s in archive + pending_archive]
                checks.extend(s["seq"] for s in best if s is not None)
                if surgery_best is not None:
                    checks.append(surgery_best["seq"])
                if verify(list(dict.fromkeys(checks))):
                    return
                native = True
                source = archive + pending_archive
                for family in (0, 1):
                    if best[family] is not None:
                        source.append(best[family])
                if surgery_best is not None:
                    source.append(surgery_best)
                selected = {}
                for family in (0, 1):
                    for state in sorted(source, key=lambda s, f=family: fitness(s, f))[:48]:
                        selected[state["seq"]] = state
                seed_queue = [state["genes"] for state in selected.values()]
                rng.shuffle(seed_queue)
                jobs = [None] * slots
                best = [None, None]
                archive = []
                pending_archive.clear()
                elite_limit = None
                judge_queue.clear()
                run.phase("full-alphabet-genetic-pyramid")

            empty = [k for k, job in enumerate(jobs) if job is None]
            if empty:
                genomes = [random_founder(job_families[k]) for k in empty]
                states, solved = evaluate_genomes(genomes)
                if solved:
                    return
                for k, state in zip(empty, states):
                    jobs[k] = make_job(state, job_families[k])

            proposals = []
            owners = []
            for k, job in enumerate(jobs):
                genes = next_proposal(job)
                if genes is None:
                    jobs[k] = None
                else:
                    proposals.append(genes)
                    owners.append(k)
            if proposals:
                descriptors = [(jobs[k]["state"], jobs[k]["family"]) for k in owners]
                states, solved = evaluate_genomes(proposals, descriptors)
                if solved:
                    return
                for k, state in zip(owners, states):
                    job = jobs[k]
                    family = job["family"]
                    old_fitness = fitness(job["state"], family)
                    new_fitness = fitness(state, family)
                    if new_fitness <= old_fitness:
                        if new_fitness < old_fitness:
                            job["gain"] = True
                        job["state"] = state

            if not native and ticks % 16 == 0:
                sources = [job["state"] for job in jobs if job is not None]
                sources.extend(state for state in best if state is not None)
                refresh_certificates(sources)

            if not native and (ticks % 96 == 0 or judge_queue):
                run.phase("judge-pyramid-assemblies")
                checks = list(dict.fromkeys(judge_queue))
                judge_queue.clear()
                checks.extend(s["seq"] for s in best if s is not None)
                if verify(list(dict.fromkeys(checks))):
                    return
                if ticks % 96 == 0:
                    if surgery_burst():
                        return
                run.phase("certified-min-plus-pyramid")

            if time.monotonic() - last_report > 100.0 and report_count < 16:
                last_report = time.monotonic()
                report_count += 1
                primary = best[0]
                depths = [len(p) for p in pyramids]
                sizes = [sum(len(level["members"]) for level in pyramid) for pyramid in pyramids]
                if primary is not None:
                    run.log(
                        "Founders %d, assemblies %d, grammar folds %d; skips %d; "
                        "gap %.3f distance %d; depths %s, stored %s; "
                        "surgery %d folds, %.1fs, best %s" % (
                            founder_count, assemblies, raw_folds, pruned_trials,
                            primary["gap"] * 0.01, primary["dist"], str(depths), str(sizes),
                            surgery_folds, surgery_seconds,
                            str(surgery_key(surgery_best)) if surgery_best is not None else "none"))
            if native and run.folds_remaining() <= 0:
                return

        checks = list(dict.fromkeys(judge_queue))
        checks.extend(s["seq"] for s in best if s is not None)
        if surgery_best is not None:
            checks.append(surgery_best["seq"])
        if checks:
            verify(list(dict.fromkeys(checks)))