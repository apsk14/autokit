# APPROACH: Preserve the reproducible hierarchical/contextual search as an independent safety backbone.
# Add a small linkage-learning lane: fit a weighted dependency tree to successful helix-module configurations,
# sample coherent whole-design recombinations, and reconcile thermodynamic interfaces before judging them.
# CHANGES: Replace the unused fragment-assembly prefix with at most 512 correlation-guided trials distributed
# across the search. The new lane has its own random stream and never changes the backbone population or RNG.

import itertools
import math
import random


def term_field(term, name, index):
    if isinstance(term, dict):
        return term[name]
    if hasattr(term, name):
        return getattr(term, name)
    return term[index]


class LinkageLane:
    def __init__(
        self, target, model, run, origin, helices, module_positions,
        groups, pairs, pair_helix
    ):
        self.target = target
        self.model = model
        self.run = run
        self.origin = origin
        self.helices = helices
        self.positions = module_positions
        self.groups = groups
        self.pairs = pairs
        self.pair_helix = pair_helix
        self.rng = random.Random(830177)
        self.spent = 0
        self.slot = 0
        self.seen = set()
        self.limit = min(512, max(0, run.fold_budget() // 500))
        self.thresholds = [int(768 * 1.5 ** i) for i in range(16)]
        rules = model.rules
        self.enabled = len(helices) >= 4 and self.limit >= 16
        if rules is not None:
            if (
                rules.min_gu_pairs or rules.min_au_pairs
                or rules.max_consecutive
                or (
                    rules.max_gc_pairs is not None
                    and rules.max_gc_pairs < len(pairs)
                )
            ):
                self.enabled = False
        self.interfaces = [
            k for k, g in enumerate(groups)
            if len({pair_helix[v] for v in g["deps"]}) > 1
        ]

    def attempt(self, population, archive, champion, lex_champion, backbone_seen):
        if not self.enabled or self.spent >= self.limit:
            return False
        progress = self.run.folds_used() - self.origin - self.spent
        if self.slot >= len(self.thresholds):
            return False
        if progress < self.thresholds[self.slot]:
            return False
        self.slot += 1

        rng = self.rng
        nh = len(self.helices)
        pool = population[:] + [champion, lex_champion]
        for bucket in archive.values():
            pool.extend(bucket)
        unique = {}
        for c in pool:
            unique[c["seq"]] = c
        pool = list(unique.values())
        if len(pool) < 8:
            return False

        weight = rng.choice((0.045, 0.13, 0.30))
        pool.sort(
            key=lambda c: c["result"].gap
            + weight * c["result"].bp_distance
        )
        pool = pool[:128]
        best_value = (
            pool[0]["result"].gap
            + weight * pool[0]["result"].bp_distance
        )
        temperature = rng.choice((0.55, 1.1, 1.8))
        weights = [
            math.exp(
                -min(
                    30.0,
                    (
                        c["result"].gap
                        + weight * c["result"].bp_distance
                        - best_value
                    ) / temperature,
                )
            )
            for c in pool
        ]
        total = sum(weights)
        weights = [w / total for w in weights]
        ns = len(pool)

        signatures = [
            [
                tuple(c["pairwords"][v] for v in self.helices[h])
                for h in range(nh)
            ]
            for c in pool
        ]
        marginals = []
        for h in range(nh):
            counts = {}
            for q in range(ns):
                key = signatures[q][h]
                counts[key] = counts.get(key, 0.0) + weights[q]
            marginals.append(counts)

        information = [[0.0] * nh for unused in range(nh)]
        for h in range(nh):
            for k in range(h):
                joint = {}
                for q in range(ns):
                    key = (signatures[q][h], signatures[q][k])
                    joint[key] = joint.get(key, 0.0) + weights[q]
                mi = 0.0
                for (x, y), p in joint.items():
                    mi += p * math.log(
                        max(
                            1e-12,
                            p / (marginals[h][x] * marginals[k][y]),
                        )
                    )
                bias = (
                    (len(marginals[h]) - 1)
                    * (len(marginals[k]) - 1)
                    / max(20.0, 2.0 * ns)
                )
                information[h][k] = information[k][h] = max(
                    0.0, mi - 0.25 * bias
                )

        # A light physical prior resolves uncertain statistical edges.
        for c, w in zip(pool, weights):
            for h, k in c["contacts"]:
                if h != k:
                    information[h][k] += 0.08 * w
                    information[k][h] += 0.08 * w
        for group in self.groups:
            hs = sorted({self.pair_helix[v] for v in group["deps"]})
            for h in hs:
                for k in hs:
                    if h != k:
                        information[h][k] += 0.012

        root = rng.randrange(nh)
        parent = [-1] * nh
        order = [root]
        included = {root}
        while len(order) < nh:
            best = None
            for h in order:
                for k in range(nh):
                    if k in included:
                        continue
                    edge = information[h][k]
                    edge = edge * (0.85 + 0.3 * rng.random())
                    edge += 1e-9 * rng.random()
                    if best is None or edge > best[0]:
                        best = (edge, h, k)
            unused, h, k = best
            parent[k] = h
            included.add(k)
            order.append(k)

        local_weights = []
        for h in range(nh):
            local_weights.append([
                weights[q] * math.exp(-0.35 * pool[q]["tests"][h])
                for q in range(ns)
            ])

        interface_words = {}
        for k in self.interfaces:
            words = list(dict.fromkeys(c["loopwords"][k] for c in pool))
            positions = self.groups[k]["positions"]
            if len(positions) <= 2:
                words.extend(
                    "".join(w)
                    for w in itertools.product("AGCU", repeat=len(positions))
                )
            interface_words[k] = list(dict.fromkeys(words))[:48]

        count = min(32, self.limit - self.spent, self.run.folds_remaining())
        proposals = []
        pending = set()
        attempts = 0
        self.run.phase("learned module linkage")
        while len(proposals) < count and attempts < count * 12:
            attempts += 1
            anchor = rng.choices(range(ns), weights=weights, k=1)[0]
            partial = attempts % 3 != 0
            released = set(range(nh))
            if partial:
                released = {rng.randrange(nh)}
                wanted = rng.randint(2, max(2, min(nh, nh // 2 + 1)))
                while len(released) < wanted:
                    if rng.random() < 0.75:
                        edges = [
                            (h, k)
                            for k, h in enumerate(parent)
                            if h >= 0 and ((h in released) != (k in released))
                        ]
                        if edges:
                            h, k = rng.choice(edges)
                            released.update((h, k))
                            continue
                    released.add(rng.randrange(nh))

            donors = [anchor] * nh
            for h in order:
                if h not in released:
                    continue
                p = parent[h]
                ws = local_weights[h][:]
                if p >= 0:
                    required = signatures[donors[p]][p]
                    mass = max(1e-8, marginals[p][required])
                    for q in range(ns):
                        ws[q] *= (
                            0.10
                            + 0.90
                            * int(signatures[q][p] == required) / mass
                        )
                if partial:
                    for child in range(nh):
                        if parent[child] == h and child not in released:
                            required = signatures[anchor][child]
                            mass = max(1e-8, marginals[child][required])
                            for q in range(ns):
                                ws[q] *= (
                                    0.25
                                    + 0.75
                                    * int(signatures[q][child] == required)
                                    / mass
                                )
                donors[h] = rng.choices(range(ns), weights=ws, k=1)[0]

            a = list(pool[anchor]["seq"])
            for h, q in enumerate(donors):
                source = pool[q]["seq"]
                for i in self.positions[h]:
                    a[i] = source[i]

            # Only reconcile interfaces whose donor context was actually broken.
            for k in self.interfaces:
                group = self.groups[k]
                positions = group["positions"]
                source = pool[donors[group["owner"]]]
                context = tuple(
                    a[self.pairs[v][0]] + a[self.pairs[v][1]]
                    for v in group["deps"]
                )
                old_context = tuple(
                    source["pairwords"][v] for v in group["deps"]
                )
                if context == old_context:
                    continue
                current = "".join(a[i] for i in positions)
                words = interface_words[k]
                if len(words) > 10:
                    words = rng.sample(words, 10)
                words = list(dict.fromkeys([current] + words))
                scores = []
                for word in words:
                    for i, b in zip(positions, word):
                        a[i] = b
                    scores.append(self.model.energy("".join(a)))
                e0 = min(scores)
                if rng.random() < 0.65:
                    word = words[min(range(len(words)), key=lambda q: scores[q])]
                else:
                    word = rng.choices(
                        words,
                        weights=[
                            math.exp(-min(40.0, (e - e0) / 0.35))
                            for e in scores
                        ],
                        k=1,
                    )[0]
                for i, b in zip(positions, word):
                    a[i] = b

            s = "".join(a)
            if s in pending or s in self.seen or s in backbone_seen:
                continue
            pending.add(s)
            proposals.append(s)

        if proposals:
            before = self.run.folds_used()
            results = self.model.evaluate_many(proposals)
            self.spent += self.run.folds_used() - before
            for r in results:
                self.seen.add(r.seq)
                if r.solved:
                    return True
        return False


def design(target, model, run, rng):
    reference_design(target, model, run, random.Random(200))


def reference_design(target, model, run, rng):
    fold_origin = run.folds_used()
    n = len(target)
    pairs = [tuple(p) for p in model.pairs]
    pt = model.pt
    locked = dict(model.locked)
    rules = model.rules
    m = len(pairs)
    pair_lookup = {p: v for v, p in enumerate(pairs)}
    pair_index = [-1] * n
    options = []
    types = {"GC": 0, "CG": 0, "GU": 1, "UG": 1, "AU": 2, "UA": 2}

    for v, (i, j) in enumerate(pairs):
        pair_index[i] = pair_index[j] = v
        options.append([
            w for w in ("GC", "CG", "AU", "UA", "GU", "UG")
            if (i not in locked or locked[i] == w[0])
            and (j not in locked or locked[j] == w[1])
        ])

    if any(not ws for ws in options):
        a = ["A"] * n
        for i, b in locked.items():
            a[i] = b
        model.evaluate("".join(a))
        return

    max_gc = rules.max_gc_pairs if rules is not None else None
    min_gu = (rules.min_gu_pairs or 0) if rules is not None else 0
    min_au = (rules.min_au_pairs or 0) if rules is not None else 0
    limits = dict(rules.max_consecutive) if rules is not None else {}
    quotas = max_gc is not None or min_gu > 0 or min_au > 0

    def quota_cost(c):
        return (
            (max(0, c[0] - max_gc) if max_gc is not None else 0)
            + max(0, min_gu - c[1]) + max(0, min_au - c[2])
        )

    def choose_pair(v, bias=30.0, different=None):
        ws = options[v]
        available = [w for w in ws if w != different]
        if not available:
            return ws[0]
        weights = [
            bias if types[w] == 0 else 2.0 if types[w] == 2 else 0.4
            for w in available
        ]
        return rng.choices(available, weights=weights, k=1)[0]

    def repair(sequence):
        a = list(sequence)
        for i, b in locked.items():
            a[i] = b
        for v, (i, j) in enumerate(pairs):
            if a[i] + a[j] not in options[v]:
                w = min(
                    options[v],
                    key=lambda w: (
                        int(w[0] != a[i]) + int(w[1] != a[j]),
                        types[w] != 0,
                    ),
                )
                a[i], a[j] = w

        if quotas:
            counts = [0, 0, 0]
            for i, j in pairs:
                counts[types[a[i] + a[j]]] += 1
            cost = quota_cost(counts)
            order = list(range(m))
            rng.shuffle(order)
            for unused in range(m + 2):
                if cost == 0:
                    break
                best = None
                best_delta = 0
                for v in order:
                    i, j = pairs[v]
                    old = types[a[i] + a[j]]
                    for w in options[v]:
                        new = types[w]
                        if old == new:
                            continue
                        nc = counts[:]
                        nc[old] -= 1
                        nc[new] += 1
                        delta = quota_cost(nc) - cost
                        if delta < best_delta:
                            best_delta = delta
                            best = (i, j, w, nc)
                if best is None:
                    break
                i, j, w, counts = best
                a[i], a[j] = w
                cost += best_delta

        if limits:
            old_cost = rules.shortfall("".join(a))
            for unused in range(20):
                bad = set()
                for b, limit in limits.items():
                    start = 0
                    while start < n:
                        if a[start] != b:
                            start += 1
                            continue
                        end = start + 1
                        while end < n and a[end] == b:
                            end += 1
                        if end - start >= limit:
                            bad.update(range(start, end))
                        start = end
                if not bad:
                    break
                best = None
                best_key = (old_cost, float("inf"))
                visited = set()
                for i in sorted(bad):
                    if i in locked:
                        continue
                    v = pair_index[i]
                    if v >= 0:
                        if v in visited:
                            continue
                        visited.add(v)
                        positions, words = pairs[v], options[v]
                    else:
                        positions, words = (i,), ("A", "G", "C", "U")
                    old = tuple(a[p] for p in positions)
                    for word in words:
                        for p, b in zip(positions, word):
                            a[p] = b
                        s = "".join(a)
                        cost = rules.shortfall(s)
                        if cost < old_cost:
                            key = (cost, model.energy(s))
                            if key < best_key:
                                best_key = key
                                best = (positions, word)
                    for p, b in zip(positions, old):
                        a[p] = b
                if best is None:
                    break
                positions, word = best
                for p, b in zip(positions, word):
                    a[p] = b
                old_cost = best_key[0]
                if old_cost == 0:
                    break
        return "".join(a)

    def plain_seed(bias=30.0):
        a = ["A"] * n
        for v, (i, j) in enumerate(pairs):
            a[i], a[j] = choose_pair(v, bias)
        return repair(a)

    run.phase("first seeds")
    first = model.evaluate(plain_seed())
    if first.solved:
        return
    if len(locked) == n:
        return

    seen = {first.seq}
    initial_results = [first]
    fixed = None
    if locked:
        a = ["N"] * n
        for i, b in locked.items():
            a[i] = b
        fixed = "".join(a)
    try:
        minimum = model.vienna185_min_energy_sequence(target, fixed=fixed, k=1)
    except ValueError:
        minimum = []
    if minimum:
        s = repair(minimum[0][0])
        if s not in seen:
            r = model.evaluate(s)
            seen.add(r.seq)
            initial_results.append(r)
            if r.solved:
                return

    helices = []
    pair_helix = [-1] * m
    for element in model.elements:
        if element["kind"] == "helix":
            vs = [
                pair_lookup[tuple(p)] for p in element["pairs"]
                if tuple(p) in pair_lookup
            ]
            if vs:
                h = len(helices)
                helices.append(vs)
                for v in vs:
                    pair_helix[v] = h
    for v in range(m):
        if pair_helix[v] < 0:
            pair_helix[v] = len(helices)
            helices.append([v])
    if not helices:
        helices = [[]]
    nh = len(helices)

    owner = [-1] * n
    for v, (i, j) in enumerate(pairs):
        owner[i] = owner[j] = pair_helix[v]
    for element in model.elements:
        if element["kind"] in ("helix", "external"):
            continue
        ep = element["pairs"]
        if ep and tuple(ep[0]) in pair_lookup:
            h = pair_helix[pair_lookup[tuple(ep[0])]]
            for i in element["unpaired"]:
                owner[i] = h
    paired_positions = [i for i in range(n) if pair_index[i] >= 0]
    for i in range(n):
        if owner[i] < 0:
            if paired_positions:
                near = min(paired_positions, key=lambda j: abs(i - j))
                owner[i] = owner[near]
            else:
                owner[i] = 0

    module_positions = [[] for unused in range(nh)]
    for i in range(n):
        module_positions[owner[i]].append(i)
    mutable_positions = [
        [i for i in positions if i not in locked]
        for positions in module_positions
    ]
    movable_pairs = [
        [v for v in vs if len(options[v]) > 1] for vs in helices
    ]

    thermo_terms = model.loop_energies(first.seq)
    factor_positions = [
        tuple(sorted(set(term_field(term, "positions", 4))))
        for term in thermo_terms
    ]
    position_factors = [[] for unused in range(n)]
    for q, positions in enumerate(factor_positions):
        for i in positions:
            position_factors[i].append(q)

    groups = []
    covered = set()
    for term in thermo_terms:
        kind = term_field(term, "kind", 0)
        positions = list(term_field(term, "positions", 4))
        unpaired = sorted({
            i for i in positions if pt[i] < 0 and i not in locked
        })
        if not unpaired:
            continue
        if kind in ("multi", "multiloop", "external"):
            for i in unpaired:
                deps = sorted({
                    pair_index[j] for j in (i - 1, i + 1)
                    if 0 <= j < n and pair_index[j] >= 0
                })
                if deps:
                    groups.append({
                        "positions": (i,), "deps": tuple(deps),
                        "owner": owner[i], "cache": {},
                    })
                    covered.add(i)
        elif kind in ("hairpin", "interior", "bulge"):
            deps = sorted({
                pair_index[i] for i in positions if pair_index[i] >= 0
            })
            groups.append({
                "positions": tuple(unpaired), "deps": tuple(deps),
                "owner": owner[unpaired[0]], "cache": {},
            })
            covered.update(unpaired)

    group_by_pair = [[] for unused in range(m)]
    module_groups = [[] for unused in range(nh)]
    for k, group in enumerate(groups):
        module_groups[group["owner"]].append(k)
        for v in group["deps"]:
            group_by_pair[v].append(k)

    free_blocks = []
    i = 0
    while i < n:
        if pt[i] >= 0 or i in locked or i in covered:
            i += 1
            continue
        start, h = i, owner[i]
        while (
            i < n and pt[i] < 0 and i not in locked
            and i not in covered and owner[i] == h and i - start < 8
        ):
            i += 1
        free_blocks.append((h, tuple(range(start, i))))
    module_free = [[] for unused in range(nh)]
    for h, positions in free_blocks:
        module_free[h].append(positions)

    library_count = 0

    def loop_library(k, a):
        nonlocal library_count
        group = groups[k]
        key = tuple(a[pairs[v][0]] + a[pairs[v][1]] for v in group["deps"])
        cache = group["cache"]
        if key in cache:
            return cache[key]
        positions = group["positions"]
        old = tuple(a[i] for i in positions)
        candidates = {}

        def test(word):
            word = tuple(word)
            if word in candidates:
                return candidates[word]
            for i, b in zip(positions, word):
                a[i] = b
            e = model.energy("".join(a))
            candidates[word] = e
            return e

        if len(positions) <= 5:
            for word in itertools.product("AGCU", repeat=len(positions)):
                test(word)
        else:
            for start in (tuple("A" for unused in positions), old):
                current = list(start)
                test(current)
                for unused in range(3):
                    changed = False
                    for q in range(len(positions)):
                        best_b, best_e = current[q], test(current)
                        for b in "AGCU":
                            trial = current[:]
                            trial[q] = b
                            e = test(trial)
                            if e < best_e - 1e-8:
                                best_b, best_e = b, e
                        if best_b != current[q]:
                            current[q] = best_b
                            changed = True
                    if not changed:
                        break
        for i, b in zip(positions, old):
            a[i] = b
        minimum_e = min(candidates.values())
        preference = {"A": 0, "G": 1, "C": 3, "U": 4}
        words = sorted(
            candidates,
            key=lambda w: (
                round(candidates[w] - minimum_e, 6),
                sum(preference[b] for b in w), w,
            ),
        )
        if len(words) > 512:
            words = words[:128] + rng.sample(words[128:], 384)
        energies = [max(0.0, candidates[w] - minimum_e) for w in words]
        value = (
            tuple(words),
            tuple(math.exp(-e / 0.32) for e in energies),
            tuple(math.exp(-e / 0.85) for e in energies),
        )
        cache[key] = value
        library_count += 1
        return value

    def set_loop(a, k, style=0):
        words, narrow, broad = loop_library(k, a)
        if style == 0:
            word = words[0]
        elif style == 1:
            word = rng.choices(words, weights=narrow, k=1)[0]
        elif style == 2:
            word = rng.choices(words, weights=broad, k=1)[0]
        else:
            word = rng.choice(words)
        for i, b in zip(groups[k]["positions"], word):
            a[i] = b

    def project_neighbors(a, changed, style=0):
        touched = set()
        for v in changed:
            touched.update(group_by_pair[v])
        for k in sorted(touched):
            set_loop(a, k, style)

    def random_sequence(style=0):
        a = list(plain_seed(40.0 if style < 2 else 9.0))
        if style >= 2:
            for h, positions in free_blocks:
                if rng.random() < 0.1:
                    pattern = rng.choice(("G", "C", "AAAG", "AACA", "AAAU"))
                    for q, i in enumerate(positions):
                        a[i] = pattern[q % len(pattern)]
        for k in range(len(groups)):
            s = 0 if style == 0 or rng.random() < 0.65 else 1
            set_loop(a, k, s)
        return repair(a)

    families = []
    family_seen = set()

    def add_family(hs):
        hs = tuple(sorted(set(hs)))
        if hs and hs not in family_seen:
            family_seen.add(hs)
            families.append(hs)

    for h in range(nh):
        add_family((h,))
    for element in model.elements:
        add_family([
            pair_helix[pair_lookup[tuple(p)]]
            for p in element["pairs"] if tuple(p) in pair_lookup
        ])
    regions = []
    for h, vs in enumerate(helices):
        if not vs:
            continue
        lo, hi = pairs[vs[0]]
        regions.append((hi - lo + 1, h, lo, hi))
        descendants = []
        for q, qs in enumerate(helices):
            if qs:
                i, j = pairs[qs[0]]
                if lo <= i and j <= hi:
                    descendants.append(q)
        add_family(descendants)
    regions.sort()
    motif_locations = {}
    for size, h, lo, hi in regions:
        motif_locations.setdefault(target[lo:hi + 1], []).append((lo, hi))
    motifs = {}

    def remember_motif(sequence, lo, hi):
        shape = target[lo:hi + 1]
        word = sequence[lo:hi + 1]
        bucket = motifs.setdefault(shape, [])
        if word not in bucket:
            bucket.append(word)
            if len(bucket) > 40:
                del bucket[rng.randrange(1, len(bucket))]

    def native_repair(sequence, region=None, seconds=0.4):
        result = model.vienna185_inverse_fold(
            sequence, target, max_seconds=seconds, region=region,
            locked=tuple(locked), give_up=False, seed=rng.getrandbits(31),
        )
        s = result["sequence"]
        if result.get("finished") and result.get("distance") == 0:
            if region is not None:
                remember_motif(s, region[0], region[1])
        return repair(s)

    run.phase("hierarchical inverse seeds")
    start = min(initial_results, key=lambda r: r.gap + 0.15 * r.bp_distance).seq
    s = native_repair(start, seconds=3.0 if n >= 200 else 5.0)
    if s not in seen:
        r = model.evaluate(s)
        seen.add(r.seq)
        initial_results.append(r)
        if r.solved:
            return

    assembly = min(initial_results, key=lambda r: r.gap + 0.15 * r.bp_distance).seq
    attempts = 0
    for size, h, lo, hi in regions:
        if size > 160 or attempts >= 18:
            continue
        attempts += 1
        s = native_repair(
            assembly, (lo, hi), 0.18 if size <= 60 else 0.45
        )
        if s == assembly:
            continue
        assembly = s
        if s not in seen:
            r = model.evaluate(s)
            seen.add(r.seq)
            initial_results.append(r)
            if r.solved:
                return

    def make_candidate(r):
        missing = [0] * nh
        tests = [0.0] * nh
        contacts = []
        for p in r.missing:
            v = pair_lookup.get(tuple(p))
            if v is not None:
                h = pair_helix[v]
                missing[h] += 1
                tests[h] += 2.0
        for i, j in r.extra:
            hi, hj = owner[i], owner[j]
            tests[hi] += 0.35
            if hj != hi:
                tests[hj] += 0.35
                contacts.append((hi, hj))
        mask = 0
        for h in range(nh):
            if missing[h] == 0:
                mask |= 1 << h
        s = r.seq
        return {
            "result": r, "seq": s, "tests": tests, "missing": missing,
            "mask": mask, "contacts": contacts,
            "pairwords": tuple(s[i] + s[j] for i, j in pairs),
            "loopwords": tuple(
                "".join(s[i] for i in group["positions"]) for group in groups
            ),
            "pf": None, "pd": None,
        }

    def merit(c):
        r = c["result"]
        return r.gap + 0.13 * r.bp_distance

    def objective(c, weight):
        r = c["result"]
        return r.gap + weight * r.bp_distance

    def distance(a, b):
        return (
            sum(x != y for x, y in zip(a["pairwords"], b["pairwords"]))
            + 0.35 * sum(x != y for x, y in zip(a["loopwords"], b["loopwords"]))
            + 0.025 * sum(x != y for x, y in zip(a["seq"], b["seq"]))
        )

    workers = max(1, run.resources()["fold_workers"])
    batch_size = max(16, min(64, workers * 4))
    population_size = max(48, min(96, workers * 8))

    def submit(sequences):
        if not sequences:
            return []
        sequences = sequences[:int(run.folds_remaining())]
        if not sequences:
            return []
        results = (
            model.evaluate_many(sequences) if len(sequences) > 1
            else [model.evaluate(sequences[0])]
        )
        answer = []
        for r in results:
            seen.add(r.seq)
            if r.valid:
                answer.append(make_candidate(r))
        return answer

    run.phase("contextual population")
    population = [make_candidate(r) for r in initial_results if r.valid]
    initial_attempts = 0
    while len(population) < population_size and initial_attempts < population_size * 10:
        seqs, pending = [], set()
        while len(seqs) < min(batch_size, population_size - len(population)):
            initial_attempts += 1
            if initial_attempts >= population_size * 10:
                break
            s = random_sequence(initial_attempts % 3)
            if s not in seen and s not in pending:
                pending.add(s)
                seqs.append(s)
        candidates = submit(seqs)
        if any(c["result"].solved for c in candidates):
            return
        population.extend(candidates)
        if run.folds_remaining() <= 0:
            return
    if not population:
        return

    champion = min(population, key=merit)
    lex_champion = min(
        population, key=lambda c: (c["result"].gap, c["result"].bp_distance)
    )
    archive = {}

    def archive_add(c):
        bucket = archive.setdefault(c["mask"], [])
        if any(q["seq"] == c["seq"] for q in bucket):
            return
        bucket.append(c)
        bucket.sort(key=merit)
        if len(bucket) > 3:
            best = bucket[0]
            viable = [q for q in bucket[1:] if merit(q) <= merit(best) + 1.8]
            keep = [best]
            while viable and len(keep) < 3:
                q = max(
                    viable,
                    key=lambda q: min(distance(q, p) for p in keep)
                    - 0.7 * (merit(q) - merit(best)),
                )
                keep.append(q)
                viable.remove(q)
            archive[c["mask"]] = keep
        if len(archive) > 192:
            ranked = sorted(archive, key=lambda k: merit(archive[k][0]))
            keep = set(ranked[:144])
            keep.update(rng.sample(ranked[144:], min(32, len(ranked) - 144)))
            for key in list(archive):
                if key not in keep:
                    del archive[key]

    for c in population:
        archive_add(c)

    def select_parent(pool):
        sample = rng.sample(pool, min(28, len(pool)))
        if rng.random() < 0.35:
            weight = rng.choice((0.035, 0.13, 0.35, 0.8))
            return min(
                rng.sample(sample, min(4, len(sample))),
                key=lambda c: objective(c, weight),
            )
        cases = list(range(nh))
        rng.shuffle(cases)
        for h in cases[:min(9, nh)]:
            best = min(c["tests"][h] for c in sample)
            sample = [c for c in sample if c["tests"][h] <= best + 1e-8]
            if len(sample) == 1:
                break
        return rng.choice(sample)

    def helix_weights(c, ensemble=False):
        weights = [0.18 + t for t in c["tests"]]
        if ensemble and c["pd"] is not None:
            pd = c["pd"]
            for h in range(nh):
                weights[h] += 0.12 * sum(pd[i] for i in module_positions[h])
        return weights

    def change_pairs(a, h, strong=False):
        ps = movable_pairs[h]
        if not ps:
            return
        if strong or rng.random() < 0.62:
            chosen = ps
        else:
            chosen = [rng.choice(ps)]
        changed = []
        reverse = rng.random() < 0.55
        for v in chosen:
            i, j = pairs[v]
            old = a[i] + a[j]
            if reverse and old[::-1] in options[v] and old[::-1] != old:
                word = old[::-1]
            else:
                word = choose_pair(
                    v, 38.0 if len(helices[h]) <= 3 else 15.0, old
                )
            a[i], a[j] = word
            changed.append(v)
        if rng.random() < 0.86:
            z = rng.random()
            style = 0 if z < 0.64 else 1 if z < 0.91 else 2
            project_neighbors(a, changed, style)

    def change_position(a, i, opposite=None):
        if i in locked:
            return
        v = pair_index[i]
        if v >= 0:
            p, q = pairs[v]
            old = a[p] + a[q]
            words = [w for w in options[v] if w != old]
            if opposite is not None:
                slot = 0 if i == p else 1
                safe = [w for w in words if w[slot] + opposite not in types]
                if safe and rng.random() < 0.85:
                    words = safe
            if words:
                word = rng.choice(words)
                a[p], a[q] = word
                if rng.random() < 0.7:
                    project_neighbors(a, (v,), 0 if rng.random() < 0.7 else 1)
        else:
            words = [b for b in "AGCU" if b != a[i]]
            if opposite is not None:
                safe = [b for b in words if b + opposite not in types]
                if safe and rng.random() < 0.9:
                    words = safe
            a[i] = rng.choices(
                words, weights=[5 if b == "A" else 1 for b in words], k=1
            )[0]

    def mutate_module(a, h, c, strong=False):
        z = rng.random()
        gs = module_groups[h]
        fs = module_free[h]
        if movable_pairs[h] and (z < 0.42 or (not gs and not fs)):
            change_pairs(a, h, strong)
        elif gs and z < 0.77:
            k = rng.choice(gs)
            if rng.random() < 0.2:
                change_position(a, rng.choice(groups[k]["positions"]))
            else:
                u = rng.random()
                style = 0 if u < 0.12 else 1 if u < 0.55 else 2 if u < 0.9 else 3
                set_loop(a, k, style)
            if strong and rng.random() < 0.45:
                change_pairs(a, h, True)
        elif fs and z < 0.94:
            positions = rng.choice(fs)
            if strong or rng.random() < 0.28:
                pattern = rng.choice(("A", "G", "C", "AAAG", "AACA", "AAAU"))
                for q, i in enumerate(positions):
                    a[i] = pattern[q % len(pattern)]
            else:
                change_position(a, rng.choice(positions))
        elif mutable_positions[h]:
            change_position(a, rng.choice(mutable_positions[h]))
        elif movable_pairs[h]:
            change_pairs(a, h, strong)

    def transplant(a):
        shapes = [shape for shape, words in motifs.items() if words]
        if not shapes:
            return False
        shape = rng.choice(shapes)
        lo, hi = rng.choice(motif_locations[shape])
        a[lo:hi + 1] = rng.choice(motifs[shape])
        return True

    def offspring(receiver, donor, stall, ensemble=False, immigrant=False):
        if immigrant and rng.random() < 0.25:
            return random_sequence(rng.choice((1, 2)))
        a = list(receiver["seq"])
        weights = helix_weights(receiver, ensemble)

        if not ensemble and rng.random() < 0.47:
            z = rng.random()
            if z < 0.5:
                if receiver["contacts"] and rng.random() < 0.35:
                    hs = rng.choice(receiver["contacts"])
                else:
                    hs = rng.choice(families)
            elif z < 0.83:
                hs = [
                    h for h in range(nh)
                    if donor["tests"][h] <= receiver["tests"][h] + 1e-8
                    and rng.random() < 0.55
                ]
            else:
                hs = [h for h in range(nh) if rng.random() < 0.5]
            for h in hs:
                for i in module_positions[h]:
                    a[i] = donor["seq"][i]

        if motifs and rng.random() < (0.18 if immigrant else 0.075):
            transplant(a)

        z = rng.random()
        count = 1 if z < 0.73 else 2 if z < 0.94 else rng.randint(3, 5)
        if immigrant:
            count = max(count, min(8, max(2, nh // 4)))
        elif stall > 140 and rng.random() < 0.12:
            count = max(count, min(6, max(2, nh // 4)))

        for unused in range(count):
            if receiver["result"].extra and rng.random() < 0.26:
                i, j = rng.choice(receiver["result"].extra)
                if i in locked or (j not in locked and rng.random() < 0.5):
                    i, j = j, i
                change_position(a, i, a[j])
            else:
                h = rng.choices(range(nh), weights=weights, k=1)[0]
                mutate_module(a, h, receiver, count > 2)

        if receiver["contacts"] and rng.random() < 0.08:
            for h in rng.choice(receiver["contacts"]):
                change_pairs(a, h, True)
        return repair(a)

    def ensemble(c):
        if c["pf"] is None:
            data = model.vienna185_partition(
                c["seq"], target=target, pair_probabilities=None
            )
            probability = max(1e-300, data["target_probability"])
            c["pf"] = (
                float(data["ensemble_defect"]),
                -0.6163207755 * math.log(probability),
            )
            c["pd"] = data["position_defect"]
        return c["pf"]

    def pf_value(c, mode):
        defect, cost = ensemble(c)
        r = c["result"]
        if mode == 0:
            return r.gap + 0.12 * r.bp_distance + 0.035 * defect + 0.30 * cost
        if mode == 1:
            return r.gap + 0.32 * r.bp_distance + 0.015 * defect + 0.12 * cost
        return r.gap + 0.04 * r.bp_distance + 0.10 * defect + 0.40 * cost

    oracle_rng = random.Random(0)
    oracle_rng.setstate(rng.getstate())
    oracle_cache = {}
    oracle_calls = 0
    oracle_hits = 0
    oracle_recent = []
    patch_cache = {}

    def feasible_base(i, b):
        if i in locked:
            return locked[i] == b
        v = pair_index[i]
        if v < 0:
            return True
        slot = 0 if pairs[v][0] == i else 1
        return any(w[slot] == b for w in options[v])

    def energetic_patch(centers, depth):
        key = (tuple(sorted(set(centers))), depth)
        if key in patch_cache:
            return patch_cache[key]

        released = set(centers)
        for i in tuple(released):
            if pt[i] >= 0:
                released.add(pt[i])

        def expand_factors(seeds):
            touched = set()
            for i in seeds:
                touched.update(position_factors[i])
            for q in sorted(touched):
                positions = factor_positions[q]
                if len(positions) <= 24:
                    released.update(positions)
                else:
                    for p in positions:
                        if p in released or any(abs(p - i) <= 2 for i in seeds):
                            released.add(p)
                            if pt[p] >= 0:
                                released.add(pt[p])

        def complete_stems():
            vs = {pair_index[i] for i in released if pair_index[i] >= 0}
            for v in tuple(vs):
                hvs = helices[pair_helix[v]]
                if len(hvs) <= 5:
                    vs.update(hvs)
                else:
                    q = hvs.index(v)
                    vs.update(hvs[max(0, q - 1):q + 2])
            for v in vs:
                released.update(pairs[v])
            return vs

        expand_factors(tuple(sorted(released)))
        vs = complete_stems()
        if depth:
            seeds = tuple(sorted(i for v in vs for i in pairs[v]))
            expand_factors(seeds)
            vs = complete_stems()
        for v in sorted(vs):
            for k in group_by_pair[v]:
                released.update(groups[k]["positions"])
        if len(released) > 84 and depth:
            result = energetic_patch(centers, 0)
            patch_cache[key] = result
            return result
        result = tuple(sorted(released))
        patch_cache[key] = result
        return result

    deletion_rivals = []
    for vs in helices:
        if vs and len(vs) <= 5:
            a = list(target)
            for v in vs:
                i, j = pairs[v]
                a[i] = a[j] = "."
            deletion_rivals.append("".join(a))

    def conditional_completion(sequence, forcing, centers, depth, allowance):
        nonlocal oracle_calls, oracle_hits
        for i, b in forcing.items():
            if not feasible_base(i, b):
                return []

        released = set(energetic_patch(centers, depth))
        released.update(forcing)
        for i in tuple(released):
            if pt[i] >= 0:
                released.add(pt[i])
        positions = tuple(sorted(released))
        a = list(sequence)
        for i in positions:
            if i not in locked:
                a[i] = "N"
        for i, b in forcing.items():
            a[i] = b
        for i, b in locked.items():
            a[i] = b

        for v, (i, j) in enumerate(pairs):
            if a[i] != "N" and a[j] != "N":
                if a[i] + a[j] not in options[v]:
                    return []

        free = tuple(i for i in positions if a[i] == "N")
        if not free:
            s = "".join(a)
            return [repair(s)] if s != sequence else []

        boundary = set(positions)
        for i in free:
            for q in position_factors[i]:
                boundary.update(factor_positions[q])
        key = (
            positions,
            tuple((i, a[i]) for i in sorted(boundary)),
        )
        if key in oracle_cache:
            replacements = oracle_cache[key]
            oracle_hits += 1
        else:
            if oracle_calls >= allowance:
                return []
            oracle_calls += 1
            try:
                completions = model.vienna185_min_energy_sequence(
                    target, fixed="".join(a), k=3
                )
            except ValueError:
                completions = []
            replacements = [
                tuple(s[i] for i in positions) for s, unused in completions
            ]
            if len(oracle_cache) >= 4096:
                for old_key in list(oracle_cache)[:512]:
                    del oracle_cache[old_key]
            oracle_cache[key] = replacements

        answer = []
        for word in replacements:
            a = list(sequence)
            for i, b in zip(positions, word):
                a[i] = b
            s = repair(a)
            if s != sequence and s not in seen:
                answer.append(s)
        return answer

    def resynthesis_proposals(receiver, references, limit):
        sequence = receiver["seq"]
        result = receiver["result"]
        jobs = []
        extra = list(result.extra)
        oracle_rng.shuffle(extra)
        extra = extra[:12]

        for i, j in extra:
            cuts = []
            for x, y in ((i, j), (j, i)):
                if x in locked:
                    continue
                bases = [
                    b for b in "ACGU"
                    if b != sequence[x]
                    and b + sequence[y] not in types
                    and feasible_base(x, b)
                ]
                oracle_rng.shuffle(bases)
                for b in bases:
                    forcing = {x: b, y: sequence[y]}
                    cuts.append((forcing, (x,)))
                    jobs.append((forcing, (x,), 0))
                    jobs.append((forcing, (x,), 1))

            if cuts:
                forcing, centers = oracle_rng.choice(cuts)
                nearby = {
                    pair_index[p]
                    for p in energetic_patch(centers, 0)
                    if pair_index[p] >= 0
                }
                nearby = sorted(nearby)
                oracle_rng.shuffle(nearby)
                for v in nearby[:3]:
                    p, q = pairs[v]
                    old = sequence[p] + sequence[q]
                    words = [w for w in options[v] if w != old]
                    words.sort(key=lambda w: (
                        w != old[::-1], types[w] != 0
                    ))
                    for word in words[:2]:
                        f = dict(forcing)
                        consistent = True
                        for pos, b in zip((p, q), word):
                            if pos in f and f[pos] != b:
                                consistent = False
                                break
                            f[pos] = b
                        if consistent:
                            jobs.append((f, centers + (p, q), 0))

            both = []
            for bi in "ACGU":
                if not feasible_base(i, bi):
                    continue
                for bj in "ACGU":
                    if (
                        bi + bj not in types
                        and feasible_base(j, bj)
                        and bi != sequence[i]
                        and bj != sequence[j]
                    ):
                        both.append({i: bi, j: bj})
            oracle_rng.shuffle(both)
            for forcing in both[:2]:
                jobs.append((forcing, (i, j), 0))

        missing = [pair_lookup[tuple(p)] for p in result.missing]
        oracle_rng.shuffle(missing)
        for v in missing[:8]:
            i, j = pairs[v]
            old = sequence[i] + sequence[j]
            words = [w for w in options[v] if w != old]
            oracle_rng.shuffle(words)
            words.sort(key=lambda w: types[w] != 0)
            for word in words[:3]:
                jobs.append(({i: word[0], j: word[1]}, (i, j), 0))
                if len(missing) <= 4:
                    jobs.append(({i: word[0], j: word[1]}, (i, j), 1))

        if not jobs:
            return []

        base_jobs = list(jobs)
        for unused in range(min(10, len(base_jobs))):
            if len(base_jobs) < 2:
                break
            x, y = oracle_rng.sample(base_jobs, 2)
            f = dict(x[0])
            if any(p in f and f[p] != b for p, b in y[0].items()):
                continue
            f.update(y[0])
            centers = tuple(sorted(set(x[1] + y[1])))
            jobs.append((f, centers, 0))

        oracle_rng.shuffle(jobs)
        allowance = min(1200, 24 + (run.folds_used() - fold_origin) // 512)
        start_calls = oracle_calls
        proposals = {}
        attempted = set()
        for forcing, centers, depth in jobs:
            signature = (
                tuple(sorted(forcing.items())),
                tuple(sorted(centers)), depth,
            )
            if signature in attempted:
                continue
            attempted.add(signature)
            answers = conditional_completion(
                sequence, forcing, centers, depth, allowance
            )
            for s in answers:
                if s not in proposals:
                    proposals[s] = model.energy(s)
            if oracle_calls - start_calls >= 12 or len(proposals) >= 36:
                break
            if len(attempted) >= 80:
                break
        if not proposals:
            return []

        for c in [receiver] + references:
            st = c["result"].structure
            if st != target:
                if st in oracle_recent:
                    oracle_recent.remove(st)
                oracle_recent.append(st)
        del oracle_recent[:-16]

        competitors = list(dict.fromkeys(
            [result.structure]
            + [c["result"].structure for c in references]
            + oracle_recent[-8:]
            + deletion_rivals
        ))
        competitors = [st for st in competitors if st != target]
        base_energy = result.target_energy

        def rank(s):
            e = proposals[s]
            differences = []
            positive = 0.0
            for st in competitors:
                other = model.energy(s, st)
                if math.isfinite(other):
                    difference = e - other
                    differences.append(difference)
                    positive += max(0.0, difference)
            margin = max(differences) if differences else -0.5
            changes = sum(x != y for x, y in zip(s, sequence))
            value = (
                max(0.0, margin)
                + 0.065 * positive
                - 0.015 * min(1.0, max(0.0, -margin))
                + 0.003 * changes
                + 0.002 * max(0.0, e - base_energy)
            )
            return value, e, changes

        ordered = sorted(proposals, key=rank)
        keep = min(max(1, limit - 2), len(ordered))
        selected = ordered[:keep]
        tail = ordered[keep:]
        if tail and len(selected) < limit:
            selected.extend(
                oracle_rng.sample(tail, min(limit - len(selected), 2, len(tail)))
            )
        return selected

    linkage = LinkageLane(
        target, model, run, fold_origin, helices, module_positions,
        groups, pairs, pair_helix,
    )
    walkers = [
        champion,
        lex_champion,
        min(population, key=lambda c: (c["result"].bp_distance, c["result"].gap)),
    ]
    walker_age = [0, 0, 0]
    stall = 0
    step = 0
    empty_rounds = 0
    pool = population[:]
    last_resynthesis = -1000
    last_resynthesis_sequence = None

    while run.folds_remaining() > 0:
        if linkage.attempt(population, archive, champion, lex_champion, seen):
            return
        if step % 8 == 0:
            pool = population[:] + [bucket[0] for bucket in archive.values()]
        if step % 64 == 0:
            present = {c["seq"] for c in pool}
            for bucket in archive.values():
                for c in bucket[1:]:
                    if c["seq"] not in present:
                        present.add(c["seq"])
                        pool.append(c)

        polish = step % 12 == 11
        mode = (step // 12) % 3
        focus = None
        if polish:
            run.phase("ensemble neighborhood refinement")
            focus = walkers[mode]
            if (
                merit(focus) > merit(champion) + 7
                or walker_age[mode] > 55
                or rng.random() < 0.12
            ):
                focus = rng.choice((champion, lex_champion, select_parent(pool)))
                walkers[mode] = focus
                walker_age[mode] = 0
            ensemble(focus)
        else:
            run.phase("contextual population")

        seqs, flags, pending = [], [], set()
        near = (
            lex_champion["result"].gap < 0.85
            and lex_champion["result"].bp_distance <= 8
        )
        rebuild_due = (
            (step % 96 == 47 and lex_champion["result"].gap < 3.5)
            or (
                near
                and step - last_resynthesis >= 24
                and lex_champion["seq"] != last_resynthesis_sequence
            )
        )
        if rebuild_due and not polish:
            run.phase("conditional thermodynamic resynthesis")
            receiver = (
                lex_champion if near or oracle_rng.random() < 0.65 else champion
            )
            generated = resynthesis_proposals(
                receiver,
                [champion, lex_champion, walkers[(step // 96) % 3]],
                min(12, batch_size // 2),
            )
            for s in generated:
                if s not in seen and s not in pending:
                    seqs.append(s)
                    flags.append(True)
                    pending.add(s)
            last_resynthesis = step
            last_resynthesis_sequence = receiver["seq"]
            run.phase("contextual population")

        if step % 128 == 127:
            run.phase("regional inverse repair")
            receiver = rng.choice((champion, lex_champion, select_parent(pool)))
            candidates = []
            for size, h, lo, hi in regions:
                if size <= 180:
                    weight = 0.1 + receiver["tests"][h]
                    candidates.append(((lo, hi), weight))
            if candidates:
                region = rng.choices(
                    [x[0] for x in candidates],
                    weights=[x[1] for x in candidates], k=1,
                )[0]
                size = region[1] - region[0] + 1
                s = native_repair(
                    receiver["seq"], region, 0.25 if size < 65 else 0.75
                )
            else:
                s = native_repair(receiver["seq"], seconds=0.6)
            if s not in seen and s not in pending:
                seqs.append(s)
                flags.append(True)
                pending.add(s)
            run.phase(
                "ensemble neighborhood refinement" if polish
                else "contextual population"
            )

        if polish and groups:
            weights = helix_weights(focus, True)
            h = rng.choices(range(nh), weights=weights, k=1)[0]
            gs = module_groups[h]
            if gs:
                k = rng.choice(gs)
                a = list(focus["seq"])
                words, unused1, unused2 = loop_library(k, a)
                selected = list(words[:min(10, len(words))])
                tail = list(words[min(10, len(words)):])
                if tail:
                    selected.extend(rng.sample(tail, min(6, len(tail))))
                rng.shuffle(selected)
                for word in selected:
                    for i, b in zip(groups[k]["positions"], word):
                        a[i] = b
                    s = repair(a)
                    if s not in seen and s not in pending:
                        pending.add(s)
                        seqs.append(s)
                        flags.append(False)
                        if len(seqs) >= batch_size // 2:
                            break

        attempts = 0
        while len(seqs) < batch_size and attempts < batch_size * 30:
            attempts += 1
            immigrant = rng.random() < (0.17 if stall > 130 else 0.055)
            if polish:
                receiver = focus
                immigrant = rng.random() < 0.035
            elif rng.random() < 0.19:
                receiver = rng.choice((champion, lex_champion))
            else:
                receiver = select_parent(pool)
            donor = select_parent(pool)
            s = offspring(receiver, donor, stall, polish, immigrant)
            if s in seen or s in pending:
                continue
            pending.add(s)
            seqs.append(s)
            flags.append(immigrant)

        if not seqs:
            empty_rounds += 1
            stall += 10
            if empty_rounds > 32:
                return
            step += 1
            continue
        empty_rounds = 0
        candidates = submit(seqs)
        if any(c["result"].solved for c in candidates):
            return

        improved = False
        for k, c in enumerate(candidates):
            archive_add(c)
            if merit(c) < merit(champion) - 1e-8:
                champion = c
                improved = True
            if (
                c["result"].gap, c["result"].bp_distance
            ) < (
                lex_champion["result"].gap, lex_champion["result"].bp_distance
            ):
                lex_champion = c

            choices_i = rng.sample(
                range(len(population)), min(14, len(population))
            )
            nearest = min(choices_i, key=lambda j: distance(c, population[j]))
            weight = (0.035, 0.13, 0.35, 0.8)[nearest % 4]
            new_value = objective(c, weight)
            old_value = objective(population[nearest], weight)
            replace = new_value < old_value - 1e-8
            if abs(new_value - old_value) < 1e-8 and rng.random() < 0.58:
                replace = True

            if flags[k] and stall > 80:
                worst = max(choices_i, key=lambda j: merit(population[j]))
                if merit(c) < merit(champion) + 12:
                    nearest, replace = worst, True
            elif (
                not replace and stall > 100
                and new_value < old_value + 0.5
                and rng.random() < 0.025
            ):
                replace = True
            if replace:
                population[nearest] = c

        if polish and candidates:
            weight = (0.12, 0.32, 0.07)[mode]
            ordered = sorted(candidates, key=lambda c: objective(c, weight))
            shortlist = ordered[:3]
            near_candidates = [
                c for c in ordered[3:]
                if objective(c, weight) <= objective(ordered[0], weight) + 1.5
            ]
            if near_candidates:
                shortlist.append(rng.choice(near_candidates))
            best = min(shortlist, key=lambda c: pf_value(c, mode))
            old_value = pf_value(focus, mode)
            new_value = pf_value(best, mode)
            temperature = 0.07 + min(0.45, walker_age[mode] * 0.012)
            accept = new_value <= old_value + 1e-8
            if not accept and new_value - old_value < 3:
                accept = rng.random() < math.exp(
                    -(new_value - old_value) / temperature
                )
            if accept:
                walkers[mode] = best
                population[(mode + 3) % len(population)] = best
            if new_value < old_value - 1e-7:
                walker_age[mode] = 0
            else:
                walker_age[mode] += 1

        stall = 0 if improved else stall + 1
        if step % 32 == 31:
            population[0] = champion
            population[1] = lex_champion
        if step % 512 == 511:
            run.log(
                "niches=%d; loop contexts=%d; reusable shapes=%d; batches=%d; "
                "conditional rebuilds=%d; cached rebuilds=%d; linkage folds=%d"
                % (
                    len(archive), library_count, len(motifs), step + 1,
                    oracle_calls, oracle_hits, linkage.spent,
                )
            )
        step += 1