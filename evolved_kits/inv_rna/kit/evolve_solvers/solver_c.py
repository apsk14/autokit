# APPROACH: Maintain a diverse, rule-balanced population with phenotype-guided block mixing and annealed repair.
# In parallel with this search, extract small closed neighborhoods of folding errors, replacing distant
# subtrees with locked, stable caps. Redesign these reduced structures with RNAinverse, transplant the
# real positions back, repair resource constraints outside the transplant, and judge the complete RNA.
# CHANGES: Added capped-subtree inverse-folding transplants and randomized local restarts to cross
# coordinated sequence barriers without enumerating deletion-energy constraints. Larger judge batches
# improve core utilization; successful transplant neighborhoods become inheritable sequence blocks.

import math
from collections import deque

PAIR_TYPES = ("GC", "CG", "AU", "UA", "GU", "UG")


def design(target, model, run, rng):
    n = len(target)
    pt = list(model.pt)
    pairs = list(model.pairs)
    pair_set = set(pairs)
    locked = dict(model.locked)
    rules = model.rules
    workers = max(1, run.resources().get("fold_workers", 1))

    units = []
    domains = []
    kinds = []
    position_unit = [-1] * n

    for i in range(n):
        if 0 <= pt[i] < i:
            continue
        positions = (i, pt[i]) if pt[i] >= 0 else (i,)
        choices = PAIR_TYPES if len(positions) == 2 else ("A", "C", "G", "U")
        choices = tuple(
            value for value in choices
            if all(p not in locked or locked[p] == value[k]
                   for k, p in enumerate(positions))
        )
        if not choices:
            return
        u = len(units)
        units.append(positions)
        domains.append(choices)
        kinds.append(tuple(
            0 if value in ("GC", "CG") else
            1 if value in ("AU", "UA") else
            2 if len(value) == 2 else -1
            for value in choices
        ))
        for p in positions:
            position_unit[p] = u

    m = len(units)
    mutable = [u for u in range(m) if len(domains[u]) > 1]
    mutable_set = set(mutable)
    pair_units = [u for u in range(m) if len(units[u]) == 2]
    mutable_pairs = [u for u in pair_units if u in mutable_set]
    mutable_pair_set = set(mutable_pairs)

    def decode(values):
        chars = ["A"] * n
        for u, positions in enumerate(units):
            value = domains[u][values[u]]
            for p, b in zip(positions, value):
                chars[p] = b
        return "".join(chars)

    def encode(seq):
        values = []
        for u, positions in enumerate(units):
            value = "".join(seq[p] for p in positions)
            if value in domains[u]:
                values.append(domains[u].index(value))
            else:
                values.append(max(
                    range(len(domains[u])),
                    key=lambda a: sum(
                        domains[u][a][k] == seq[p]
                        for k, p in enumerate(positions)
                    )
                ))
        return tuple(values)

    def counts_of(values):
        counts = [0, 0, 0]
        for u in pair_units:
            counts[kinds[u][values[u]]] += 1
        return counts

    max_gc = len(pairs)
    min_au = 0
    min_gu = 0
    if rules is not None:
        if rules.max_gc_pairs is not None:
            max_gc = rules.max_gc_pairs
        min_au = rules.min_au_pairs or 0
        min_gu = rules.min_gu_pairs or 0
    minimum = (0, min_au, min_gu)

    stems = []
    stem_length = [1] * m
    stem_depth = [0] * m
    stem_of = [-1] * m
    for i, j in pairs:
        if (i - 1, j + 1) in pair_set:
            continue
        stem = []
        while (i, j) in pair_set:
            stem.append(position_unit[i])
            i += 1
            j -= 1
        index = len(stems)
        for k, u in enumerate(stem):
            stem_of[u] = index
            stem_length[u] = len(stem)
            stem_depth[u] = min(k, len(stem) - 1 - k)
        stems.append(tuple(stem))

    loop_groups = []
    groups_of = [[] for _ in range(m)]
    hairpins = []
    for element in model.elements:
        if element["kind"] == "helix":
            continue
        group = set(position_unit[p] for p in element["unpaired"])
        group.update(position_unit[i] for i, j in element["pairs"])
        group = tuple(sorted(u for u in group if u in mutable_set))
        if group:
            index = len(loop_groups)
            loop_groups.append(group)
            for u in group:
                groups_of[u].append(index)
        if element["kind"] == "hairpin":
            hairpins.append(element)

    adjacency = [set() for _ in range(m)]
    for p in range(n - 1):
        a, b = position_unit[p], position_unit[p + 1]
        if a != b:
            adjacency[a].add(b)
            adjacency[b].add(a)

    def neighborhood(centers, radius, limit=100):
        visited = set(centers)
        frontier = set(centers)
        for step in range(radius):
            following = set()
            for u in frontier:
                following.update(adjacency[u])
            following.difference_update(visited)
            if not following:
                break
            if len(visited) + len(following) > limit:
                candidates = sorted(following)
                rng.shuffle(candidates)
                following = set(candidates[:max(0, limit - len(visited))])
            visited.update(following)
            frontier = following
            if len(visited) >= limit:
                break
        return visited

    def pair_shortfall(counts):
        return (max(0, counts[0] - max_gc)
                + max(0, min_au - counts[1])
                + max(0, min_gu - counts[2]))

    def balance(values, protected=(), donor=None, initial=False):
        if rules is None:
            return tuple(values)
        values = list(values)
        counts = counts_of(values)
        protected = set(protected)

        for step in range(len(pairs) + 2):
            before = pair_shortfall(counts)
            if before == 0:
                break
            desired = []
            if counts[1] < min_au:
                desired.append(1)
            if counts[2] < min_gu:
                desired.append(2)
            if not desired and counts[0] > max_gc:
                desired = [1, 2]

            outside = [u for u in mutable_pairs if u not in protected]
            available = outside if outside else list(mutable_pairs)
            rng.shuffle(available)
            available.sort(
                key=lambda u: (
                    2.0 / (stem_length[u] + 0.25)
                    + 0.12 / (stem_depth[u] + 1)
                    + rng.random() * (0.45 if initial else 0.9)
                )
            )

            options = []
            for u in available:
                old_kind = kinds[u][values[u]]
                if old_kind in (1, 2) and counts[old_kind] <= minimum[old_kind]:
                    continue
                choices = list(range(len(domains[u])))
                if donor is not None and donor[u] in choices:
                    choices.remove(donor[u])
                    choices.insert(0, donor[u])
                for a in choices:
                    new_kind = kinds[u][a]
                    if new_kind == old_kind or new_kind not in desired:
                        continue
                    after_counts = list(counts)
                    after_counts[old_kind] -= 1
                    after_counts[new_kind] += 1
                    if pair_shortfall(after_counts) >= before:
                        continue
                    options.append((u, a))
                if len(options) >= (52 if initial else 20):
                    break

            if not options and outside:
                for u in mutable_pairs:
                    old_kind = kinds[u][values[u]]
                    for a, new_kind in enumerate(kinds[u]):
                        if new_kind == old_kind:
                            continue
                        after_counts = list(counts)
                        after_counts[old_kind] -= 1
                        after_counts[new_kind] += 1
                        if pair_shortfall(after_counts) < before:
                            options.append((u, a))
            if not options:
                return None

            best = None
            for u, a in options:
                old = values[u]
                values[u] = a
                energy = model.energy(decode(values))
                values[u] = old
                inheritance = -0.35 if donor is not None and donor[u] == a else 0.0
                fragility = 1.6 / (stem_length[u] + 0.25)
                wobble = 0.12 if kinds[u][a] == 2 else 0.0
                score = (energy + fragility + inheritance + wobble
                         + rng.random() * (0.3 if initial else 0.5))
                if best is None or score < best[0]:
                    best = (score, u, a)
            _, u, a = best
            counts[kinds[u][values[u]]] -= 1
            values[u] = a
            counts[kinds[u][a]] += 1

        if pair_shortfall(counts):
            return None

        seq = decode(values)
        if not rules.max_consecutive or rules.shortfall(seq) == 0:
            return tuple(values)

        for step in range(min(2 * n, 60)):
            before = rules.shortfall(seq)
            if before == 0:
                return tuple(values)
            implicated = set()
            for base, limit in rules.max_consecutive.items():
                start = 0
                while start < n:
                    if seq[start] != base:
                        start += 1
                        continue
                    end = start + 1
                    while end < n and seq[end] == base:
                        end += 1
                    if end - start >= limit:
                        implicated.update(position_unit[p]
                                           for p in range(start, end))
                    start = end
            order = sorted(u for u in implicated if u in mutable_set)
            rng.shuffle(order)
            best = None
            for u in order[:18]:
                old = values[u]
                for a in range(len(domains[u])):
                    if a == old:
                        continue
                    if len(units[u]) == 2 and kinds[u][a] != kinds[u][old]:
                        continue
                    values[u] = a
                    trial = decode(values)
                    shortfall = rules.shortfall(trial)
                    if shortfall < before:
                        item = (shortfall, model.energy(trial), rng.random(),
                                u, a, trial)
                        if best is None or item[:3] < best[:3]:
                            best = item
                values[u] = old
            if best is None:
                break
            _, _, _, u, a, seq = best
            values[u] = a
        return tuple(values)

    def draw(u, old=None, same_kind=False):
        choices = [a for a in range(len(domains[u])) if a != old]
        if same_kind and old is not None and len(units[u]) == 2:
            restricted = [a for a in choices
                          if kinds[u][a] == kinds[u][old]]
            if restricted:
                choices = restricted
        if not choices:
            return 0 if old is None else old
        weights = []
        for a in choices:
            value = domains[u][a]
            if len(value) == 1:
                weights.append(2.8 if value == "A" else 1.0)
            else:
                weights.append((2.6, 1.6, 0.7)[kinds[u][a]])
        return rng.choices(choices, weights=weights, k=1)[0]

    def seed_values(mode):
        values = [draw(u) for u in range(m)]
        for stem in stems:
            orientation = rng.choice(("GC", "CG"))
            for k, u in enumerate(stem):
                if mode % 4 == 1:
                    preferred = orientation if k % 2 == 0 else orientation[::-1]
                elif mode % 4 == 2:
                    preferred = rng.choice(("GC", "CG", "GC", "CG", "AU", "UA"))
                else:
                    preferred = orientation
                if preferred in domains[u]:
                    values[u] = domains[u].index(preferred)
        for element in hairpins:
            positions = list(element["unpaired"])
            if len(positions) == 4:
                motif = rng.choice(("GAAA", "GCAA", "GUAA", "UUCG", "GUGA"))
                for p, b in zip(positions, motif):
                    u = position_unit[p]
                    if b in domains[u]:
                        values[u] = domains[u].index(b)
                if element["pairs"]:
                    u = position_unit[element["pairs"][0][0]]
                    if "CG" in domains[u]:
                        values[u] = domains[u].index("CG")
            elif len(positions) > 4:
                u = position_unit[positions[0]]
                if "G" in domains[u]:
                    values[u] = domains[u].index("G")
        repaired = balance(values, initial=True)
        return tuple(values) if repaired is None else repaired

    seen = set()
    archive = {}

    def metric(record, weight):
        result = record["result"]
        return result.gap + weight * result.bp_distance

    def make_record(result):
        bad = [0.0] * m
        for i, j in result.wrong_pairs:
            for p in (i, j):
                bad[position_unit[p]] += 3.0
                for q in (p - 1, p + 1):
                    if 0 <= q < n:
                        bad[position_unit[q]] += 0.55
        core = [u for u in mutable if bad[u] > 0.0]
        touched = set(g for u in core for g in groups_of[u])
        for g in touched:
            for u in loop_groups[g]:
                bad[u] += 0.3
        return {
            "result": result,
            "values": encode(result.seq),
            "bad": tuple(bad),
        }

    objective_weights = (0.04, 0.12, 0.25, 0.5, 0.9, 1.5)

    def prune_archive():
        if len(archive) <= 280:
            return
        records = list(archive.values())
        chosen = {}
        for weight in objective_weights:
            for record in sorted(records,
                                 key=lambda x: metric(x, weight))[:23]:
                chosen[record["result"].seq] = record

        signatures = set()
        for record in sorted(records, key=lambda x: metric(x, 0.2)):
            result = record["result"]
            signature = (result.missing, result.extra)
            if signature not in signatures:
                signatures.add(signature)
                chosen[result.seq] = record
            if len(chosen) >= 175:
                break

        leftovers = [record for record in records
                     if record["result"].seq not in chosen]
        rng.shuffle(leftovers)
        for record in leftovers[:20]:
            chosen[record["result"].seq] = record
        if run.best is not None:
            seq = run.best.seq
            chosen[seq] = archive.get(seq) or make_record(run.best)
        archive.clear()
        archive.update(chosen)

    def judge(sequences):
        unique = []
        local = set()
        for seq in sequences:
            if seq not in seen and seq not in local:
                local.add(seq)
                unique.append(seq)
        remaining = int(min(len(unique), run.folds_remaining()))
        unique = unique[:max(0, remaining)]
        if not unique:
            return []
        results = ([model.evaluate(unique[0])] if len(unique) == 1
                   else model.evaluate_many(unique))
        records = []
        for result in results:
            seen.add(result.seq)
            record = make_record(result)
            records.append(record)
            archive[result.seq] = record
        prune_archive()
        return records

    def solved(records):
        return any(record["result"].solved for record in records)

    run.phase("gene pool seeding")
    first = judge([decode(seed_values(0))])
    if solved(first) or not mutable or run.folds_remaining() <= 0:
        return

    fixed = ["N"] * n
    for p, b in locked.items():
        fixed[p] = b
    optimized = model.vienna185_min_energy_sequence(
        target, fixed="".join(fixed), k=3
    )
    optimized_values = []
    for seq, energy in optimized:
        values = balance(encode(seq), initial=True)
        if values is not None:
            optimized_values.append(values)
    records = judge([decode(values) for values in optimized_values])
    if solved(records):
        return

    population_size = 12 if n < 90 else 18 if n < 200 else 30
    initial = list(archive.values())
    seeds = []
    for k in range(population_size - len(initial)):
        if optimized_values and k % 3 != 2:
            values = list(rng.choice(optimized_values))
            count = rng.randint(2, max(3, min(14, len(mutable) // 7 + 2)))
            for u in rng.sample(mutable, min(count, len(mutable))):
                values[u] = draw(u, values[u], same_kind=(k % 3 == 0))
            repaired = balance(values, initial=True)
            if repaired is not None:
                seeds.append(decode(repaired))
        else:
            seeds.append(decode(seed_values(k + 1)))
    records = judge(seeds)
    if solved(records):
        return
    initial.extend(records)
    if not initial:
        return

    static_family = []
    static_seen = set()

    def add_static(group):
        group = tuple(sorted(set(u for u in group if u in mutable_set)))
        if 2 <= len(group) <= 64 and group not in static_seen:
            static_seen.add(group)
            static_family.append(group)
            return group
        return None

    for group in loop_groups:
        add_static(group)
        if len(group) > 12:
            for k in range(0, len(group), 6):
                add_static(group[k:k + 10])

    for stem in stems:
        add_static(stem)
        for width in (2, 3, 5):
            for k in range(len(stem) - width + 1):
                add_static(stem[k:k + width])
        for end in (stem[:2], stem[-2:]):
            neighboring = set(end)
            for u in end:
                for p in units[u]:
                    for q in (p - 1, p + 1):
                        if 0 <= q < n:
                            neighboring.add(position_unit[q])
            add_static(neighboring)

    for i, j in pairs:
        if j - i > 90:
            continue
        group = {position_unit[p] for p in range(i, j + 1)}
        if len(group) <= 40:
            add_static(group)

    for u in mutable:
        for p in units[u]:
            for q in (p - 1, p + 1):
                if 0 <= q < n:
                    add_static((u, position_unit[q]))

    family = list(static_family)
    memberships = [[] for _ in range(m)]

    def rebuild_memberships():
        for group_list in memberships:
            group_list.clear()
        for index, group in enumerate(family):
            for u in group:
                memberships[u].append(index)

    rebuild_memberships()

    def install(record, weight):
        return {
            "record": record,
            "weight": weight,
            "stale": 0,
            "age": 0,
            "queue": deque(),
            "hot": [],
            "hot_weights": [],
        }

    initial.sort(key=lambda x: metric(x, 0.2))
    population = []
    for k in range(population_size):
        population.append(install(
            initial[k % len(initial)],
            objective_weights[k % len(objective_weights)]
        ))

    def update_hot(individual):
        bad = individual["record"]["bad"]
        hot = [u for u in mutable if bad[u] > 0]
        if not hot:
            hot = list(mutable)
        individual["hot"] = hot
        individual["hot_weights"] = [0.3 + bad[u] for u in hot]

    for individual in population:
        update_hot(individual)

    def refill_single_queue(individual):
        record = individual["record"]
        bad = record["bad"]
        values = record["values"]
        hot = list(individual["hot"])
        rng.shuffle(hot)
        hot.sort(key=lambda u: -bad[u])
        selected = hot[:52]
        selected_set = set(selected)
        other = [u for u in mutable if u not in selected_set]
        rng.shuffle(other)
        selected.extend(other[:14])
        edits = []
        for u in selected:
            alternatives = [a for a in range(len(domains[u]))
                            if a != values[u]]
            rng.shuffle(alternatives)
            for a in alternatives:
                priority = -bad[u] / (1.0 + rng.random() * 0.7) + rng.random() * 2.0
                edits.append((priority, u, a))
        edits.sort()
        individual["queue"] = deque((u, a) for _, u, a in edits)

    def choose_block(individual):
        if not family:
            return (rng.choice(mutable),)
        if rng.random() < 0.83:
            u = rng.choices(individual["hot"],
                            weights=individual["hot_weights"], k=1)[0]
            if memberships[u]:
                candidates = rng.sample(
                    memberships[u], min(7, len(memberships[u]))
                )
                bad = individual["record"]["bad"]
                weights = [
                    (0.2 + sum(bad[v] for v in family[index]))
                    / (len(family[index]) ** 0.75)
                    for index in candidates
                ]
                return family[rng.choices(candidates, weights=weights, k=1)[0]]
        return rng.choice(family)

    def choose_donor(individual, block):
        values = individual["record"]["values"]
        weight = individual["weight"]
        archive_pool = list(archive.values())
        candidates = []
        for k in range(12):
            if archive_pool and rng.random() < 0.62:
                donor = rng.choice(archive_pool)
            else:
                donor = rng.choice(population)["record"]
            changes = sum(values[u] != donor["values"][u] for u in block)
            if changes:
                candidates.append((donor, changes))
        if not candidates:
            return None
        if rng.random() < 0.22:
            return rng.choice(candidates)[0]
        scale = max(1.0, len(block) ** 0.7)
        return min(
            candidates,
            key=lambda item: (
                sum(item[0]["bad"][u] for u in block) / scale
                + 0.035 * metric(item[0], weight)
                - 0.025 * item[1]
                + rng.random() * 0.65
            )
        )[0]

    def mutate_block(values, block, broad=False):
        values = list(values)
        block = [u for u in block if u in mutable_set]
        if not block:
            block = [rng.choice(mutable)]
        if len(block) > 7:
            block = rng.sample(block, rng.randint(2, 7))
        if broad and len(block) < 3:
            block = list(dict.fromkeys(
                block + rng.sample(mutable, min(3, len(mutable)))
            ))
        reverse = rng.random() < 0.25
        for u in block:
            old = values[u]
            value = domains[u][old]
            if reverse and len(value) == 2 and value[::-1] in domains[u]:
                values[u] = domains[u].index(value[::-1])
            elif rng.random() < 0.85 or len(block) == 1:
                values[u] = draw(u, old, same_kind=(rng.random() < 0.48))
        return values, block

    def offspring_birth(individual):
        weight = individual["weight"]
        ordered = sorted(archive.values(), key=lambda x: metric(x, weight))
        if rng.random() < 0.12:
            return seed_values(rng.randrange(1000000))

        limit = min(24, len(ordered))
        base = ordered[min(limit - 1, int(rng.random() ** 2 * limit))]
        values = list(base["values"])
        inherited = set()

        for k in range(rng.randint(1, 3)):
            block = choose_block(individual)
            donor = choose_donor(individual, block)
            if donor is not None:
                for u in block:
                    values[u] = donor["values"][u]
                    inherited.add(u)

        hot = individual["hot"]
        if hot:
            pivot = rng.choice(hot)
            choices = memberships[pivot]
            block = family[rng.choice(choices)] if choices else (pivot,)
        else:
            block = (rng.choice(mutable),)
        values, changed = mutate_block(values, block, broad=True)
        inherited.update(changed)
        return balance(values, inherited, donor=base["values"])

    def propose(individual, birth=False):
        if birth:
            for attempt in range(18):
                values = offspring_birth(individual)
                if values is not None:
                    seq = decode(values)
                    if seq not in seen:
                        return seq
            return None

        base = individual["record"]["values"]
        for attempt in range(28):
            values = list(base)
            donor = None
            probability = rng.random()
            if probability < 0.47:
                if not individual["queue"]:
                    refill_single_queue(individual)
                if not individual["queue"]:
                    return None
                u, a = individual["queue"].popleft()
                if values[u] == a:
                    continue
                values[u] = a
                changed = (u,)
            elif probability < 0.88:
                block = choose_block(individual)
                donor_record = choose_donor(individual, block)
                if donor_record is None:
                    values, changed = mutate_block(values, block)
                else:
                    donor = donor_record["values"]
                    changed = block
                    for u in block:
                        values[u] = donor[u]
            else:
                values, changed = mutate_block(
                    values, choose_block(individual),
                    broad=(individual["stale"] > 100)
                )

            if tuple(values) == base:
                continue
            repaired = balance(values, changed, donor=donor)
            if repaired is not None and repaired != base:
                seq = decode(repaired)
                if seq not in seen:
                    return seq

        for attempt in range(12):
            values = list(base)
            count = min(len(mutable), rng.randint(3, 9))
            selected = rng.sample(mutable, count)
            for u in selected:
                values[u] = draw(u, values[u])
            repaired = balance(values, selected)
            if repaired is not None:
                seq = decode(repaired)
                if seq not in seen:
                    return seq
        return None

    import numpy as np

    def learn_linkage():
        nonlocal family
        sample = []
        sample_sequences = set()
        for individual in population:
            record = individual["record"]
            seq = record["result"].seq
            if seq not in sample_sequences:
                sample.append(record)
                sample_sequences.add(seq)

        available = list(archive.values())
        rng.shuffle(available)
        for weight in objective_weights:
            for record in sorted(available, key=lambda x: metric(x, weight))[:12]:
                seq = record["result"].seq
                if seq not in sample_sequences:
                    sample.append(record)
                    sample_sequences.add(seq)
        if len(sample) < 8:
            return

        active = list(mutable)
        if len(active) > 320:
            importance = [sum(record["bad"][u] for record in sample) for u in active]
            ranked = sorted(zip(importance, active), reverse=True)
            kept = [u for score, u in ranked[:240]]
            kept_set = set(kept)
            remaining = [u for u in active if u not in kept_set]
            kept.extend(rng.sample(remaining, min(80, len(remaining))))
            active = sorted(kept)

        count = len(active)
        if count < 2:
            return
        sample = sample[:100]
        indicators = np.zeros((count * 6, len(sample)), dtype=np.float32)
        offsets = np.arange(count) * 6
        for column, record in enumerate(sample):
            alleles = np.asarray(
                [record["values"][u] for u in active], dtype=np.int32
            )
            indicators[offsets + alleles, column] = 1.0

        joint = (indicators @ indicators.T) / float(len(sample))
        marginal = indicators.mean(axis=1)
        independent = marginal[:, None] * marginal[None, :]
        information = joint * np.log(
            (joint + 1.0e-9) / (independent + 1.0e-9)
        )
        information = information.reshape(count, 6, count, 6).sum(axis=(1, 3))
        marginals = marginal.reshape(count, 6)
        entropy = -(marginals * np.log(marginals + 1.0e-9)).sum(axis=1)
        information /= np.sqrt(
            (entropy[:, None] + 0.12) * (entropy[None, :] + 0.12)
        )

        active_index = {u: k for k, u in enumerate(active)}
        for group in static_family:
            local = [active_index[u] for u in group if u in active_index]
            if len(local) > 14:
                continue
            bonus = 0.13 / math.sqrt(max(1, len(local) - 1))
            for a in local:
                for b in local:
                    if a != b:
                        information[a, b] += bonus

        a_indices, b_indices = np.triu_indices(count, 1)
        order = np.argsort(-information[a_indices, b_indices])
        parents = list(range(count))
        clusters = {k: (active[k],) for k in range(count)}
        learned = []

        def root(k):
            while parents[k] != k:
                parents[k] = parents[parents[k]]
                k = parents[k]
            return k

        for edge in order:
            a = root(int(a_indices[edge]))
            b = root(int(b_indices[edge]))
            if a == b:
                continue
            merged = tuple(sorted(clusters[a] + clusters[b]))
            if len(clusters[a]) < len(clusters[b]):
                a, b = b, a
            parents[b] = a
            clusters[a] = merged
            clusters.pop(b)
            if len(merged) <= 56:
                learned.append(merged)
            if len(clusters) == 1:
                break

        merged_family = list(static_family)
        known = set(static_seen)
        for group in learned:
            if group not in known:
                known.add(group)
                merged_family.append(group)
        family = merged_family
        rebuild_memberships()

    replicas = []
    repair_anchor = None
    repair_cursor = 0
    repair_temperatures = (0.0, 0.07, 0.18, 0.38, 0.72, 1.15)
    repair_radii = (1, 2, 2, 3, 4, 6)
    repair_weights = (0.12, 0.2, 0.1, 0.25, 0.15, 0.08)

    def repair_score(record, weight):
        if "gc_count" not in record:
            record["gc_count"] = sum(
                kinds[u][record["values"][u]] == 0 for u in pair_units
            )
        return metric(record, weight) + 0.002 * record["gc_count"]

    def repair_centers(record):
        centers = set()
        for i, j in record["result"].wrong_pairs:
            centers.add(position_unit[i])
            centers.add(position_unit[j])
        if not centers:
            centers.update(u for u in mutable if record["bad"][u] > 0)
        if not centers:
            centers.update(mutable)
        return centers

    def reset_replica(index, anchor, enlarge=False):
        radius = repair_radii[index] + (1 if enlarge else 0)
        centers = repair_centers(anchor)
        area = neighborhood(centers, radius, limit=100)
        allowed = sorted(area & mutable_set)
        if not allowed:
            allowed = list(mutable)
        weight = repair_weights[index]
        replica = {
            "record": anchor,
            "anchor": anchor,
            "allowed": allowed,
            "allowed_set": set(allowed),
            "temperature": repair_temperatures[index],
            "weight": weight,
            "radius": radius,
            "queue": deque(),
            "age": 0,
            "stale": 0,
            "best_score": repair_score(anchor, weight),
            "failed": 0,
        }
        if index < len(replicas):
            replicas[index] = replica
        else:
            replicas.append(replica)

    def sync_replicas():
        nonlocal repair_anchor
        close = [
            record for record in archive.values()
            if record["result"].valid
            and record["result"].bp_distance <= 12
            and record["result"].gap <= 4.0
        ]
        if not close:
            return None
        candidate = min(close, key=lambda r: metric(r, 0.15))
        if repair_anchor is None:
            repair_anchor = candidate
            for index in range(len(repair_temperatures)):
                reset_replica(index, candidate)
            run.log("Activated confined neutral-network repair replicas.")
        elif metric(candidate, 0.15) < metric(repair_anchor, 0.15) - 1.0e-7:
            repair_anchor = candidate
            for index, replica in enumerate(replicas):
                weight = replica["weight"]
                too_far = (
                    repair_score(replica["record"], weight)
                    > repair_score(candidate, weight)
                    + 0.5 + 2.0 * replica["temperature"]
                )
                if index < 2 or too_far:
                    reset_replica(index, candidate)
                else:
                    centers = repair_centers(candidate)
                    centers.update(repair_centers(replica["record"]))
                    area = neighborhood(centers, replica["radius"], limit=100)
                    allowed = sorted(area & mutable_set)
                    if allowed:
                        replica["allowed"] = allowed
                        replica["allowed_set"] = set(allowed)
                        replica["anchor"] = candidate
                        replica["queue"].clear()
        return repair_anchor

    def refill_repair_queue(replica):
        record = replica["record"]
        anchor_bad = replica["anchor"]["bad"]
        edits = []
        for u in replica["allowed"]:
            priority = record["bad"][u] + 0.45 * anchor_bad[u]
            for a in range(len(domains[u])):
                if a != record["values"][u]:
                    edits.append((
                        -priority / (0.7 + rng.random())
                        + rng.random() * 1.5, u, a
                    ))
        edits.sort()
        replica["queue"] = deque((u, a) for _, u, a in edits)

    def exchange_pair_types(values, pivot, record, allowed):
        if pivot not in mutable_pair_set:
            candidates = [u for u in allowed if u in mutable_pair_set]
            if not candidates:
                return None
            pivot = rng.choice(candidates)
        old_kind = kinds[pivot][values[pivot]]
        new_kinds = sorted(set(kinds[pivot]) - {old_kind})
        rng.shuffle(new_kinds)
        for new_kind in new_kinds:
            donors = [
                u for u in mutable_pairs
                if u != pivot
                and kinds[u][values[u]] == new_kind
                and old_kind in kinds[u]
            ]
            if not donors:
                continue
            if rng.random() < 0.35:
                local_donors = [u for u in donors if u in allowed]
                if local_donors:
                    donors = local_donors
            if len(donors) > 24:
                donors = rng.sample(donors, 24)
            donor_weights = [
                (0.5 + math.sqrt(stem_length[u]))
                / (0.6 + record["bad"][u])
                for u in donors
            ]
            donor = rng.choices(donors, weights=donor_weights, k=1)[0]
            a_choices = [a for a, kind in enumerate(kinds[pivot])
                         if kind == new_kind]
            b_choices = [a for a, kind in enumerate(kinds[donor])
                         if kind == old_kind]
            values[pivot] = rng.choice(a_choices)
            values[donor] = rng.choice(b_choices)
            return (pivot, donor)
        return None

    def connected_edits(replica, pivot, count):
        allowed_set = replica["allowed_set"]
        selected = [pivot]
        selected_set = {pivot}
        frontier = [pivot]
        while len(selected) < count and frontier:
            u = rng.choice(frontier)
            neighbors = sorted(
                v for v in adjacency[u]
                if v in allowed_set and v not in selected_set
            )
            if not neighbors:
                frontier.remove(u)
                continue
            v = rng.choice(neighbors)
            selected.append(v)
            selected_set.add(v)
            frontier.append(v)
        if len(selected) < count:
            available = [u for u in replica["allowed"] if u not in selected_set]
            if available:
                selected.extend(rng.sample(
                    available, min(count - len(selected), len(available))
                ))
        return selected

    def propose_repair(replica):
        record = replica["record"]
        base = record["values"]
        allowed = replica["allowed"]
        anchor_bad = replica["anchor"]["bad"]
        weights = [
            0.35 + record["bad"][u] + 0.35 * anchor_bad[u]
            for u in allowed
        ]

        for attempt in range(45):
            values = list(base)
            pivot = rng.choices(allowed, weights=weights, k=1)[0]
            probability = rng.random()
            changed = None
            if probability < 0.39:
                if not replica["queue"]:
                    refill_repair_queue(replica)
                if replica["queue"]:
                    u, a = replica["queue"].popleft()
                    if values[u] == a:
                        continue
                    values[u] = a
                    changed = (u,)
            elif probability < 0.61:
                changed = exchange_pair_types(
                    values, pivot, record, replica["allowed_set"]
                )
            elif probability < 0.75:
                area = neighborhood((pivot,), rng.randint(2, 5), limit=40)
                block = sorted(area & replica["allowed_set"])
                changed_list = []
                for u in block:
                    old = domains[u][values[u]]
                    if len(old) == 2 and old[::-1] in domains[u]:
                        values[u] = domains[u].index(old[::-1])
                        changed_list.append(u)
                    elif len(old) == 1 and rng.random() < 0.18:
                        values[u] = draw(u, values[u])
                        changed_list.append(u)
                changed = changed_list
            else:
                count = rng.choice((2, 2, 2, 3, 3, 4, 5, 7))
                block = connected_edits(replica, pivot, min(count, len(allowed)))
                preserve_types = rng.random() < 0.55
                for u in block:
                    values[u] = draw(
                        u, values[u],
                        same_kind=preserve_types and len(units[u]) == 2
                    )
                changed = block

            if not changed or tuple(values) == base:
                continue
            repaired = balance(values, changed)
            if repaired is None or repaired == base:
                continue
            seq = decode(repaired)
            if seq not in seen:
                replica["failed"] = 0
                return seq
        replica["failed"] += 1
        return None

    def update_replica(index, offspring):
        replica = replicas[index]
        weight = replica["weight"]
        old_score = repair_score(replica["record"], weight)
        replica["age"] += len(offspring)
        replica["stale"] += len(offspring)
        offspring.sort(key=lambda r: (repair_score(r, weight), rng.random()))
        winner = offspring[0]
        new_score = repair_score(winner, weight)
        delta = new_score - old_score
        temperature = replica["temperature"]
        accept = delta <= 1.0e-7
        if not accept and temperature > 0:
            accept = rng.random() < math.exp(-delta / temperature)
        if accept:
            replica["record"] = winner
            if new_score < replica["best_score"] - 1.0e-7:
                replica["best_score"] = new_score
                replica["stale"] = 0
            if delta < -1.0e-7:
                replica["queue"].clear()

        if repair_anchor is not None:
            if (replica["age"] >= 2400 + 200 * replica["radius"]
                    or replica["stale"] >= 1600 + 200 * replica["radius"]
                    or replica["failed"] >= 8):
                reset_replica(index, repair_anchor, enlarge=True)

    # Pair-tree bookkeeping is independent of the evolving sequences.
    pair_parent = {}
    pair_children = {i: [] for i, j in pairs}
    enclosing = [-1] * n
    stack = []
    for p, ch in enumerate(target):
        if ch == "(":
            parent = stack[-1] if stack else -1
            pair_parent[p] = parent
            if parent >= 0:
                pair_children[parent].append(p)
            enclosing[p] = p
            stack.append(p)
        elif ch == ")":
            enclosing[p] = stack[-1]
            stack.pop()
        else:
            enclosing[p] = stack[-1] if stack else -1

    pair_neighbors = {}
    for i, j in pairs:
        neighbors = list(pair_children[i])
        if pair_parent[i] >= 0:
            neighbors.append(pair_parent[i])
        pair_neighbors[i] = neighbors

    patch_attempts = {}
    patch_seen = set()
    patch_serial = 0
    last_patch = -10000
    patch_calls = 0
    patch_successes = 0

    def reduced_neighborhood(record, pivot, mode):
        """Keep real loop geometry near an error; cap everything more distant."""
        root = pivot
        ascent = (2, 4, 6, 3, 5, 7)[mode % 6]
        for step in range(ascent):
            parent = pair_parent[root]
            if parent < 0:
                break
            root = parent

        radius = (3, 4, 4, 5, 3, 5)[mode % 6]
        keep = {pivot}
        frontier = {pivot}
        for step in range(radius):
            following = set()
            for a in frontier:
                following.update(pair_neighbors[a])
            following = {
                a for a in following
                if root <= a <= pt[root] and a not in keep
            }
            keep.update(following)
            frontier = following

        # Include paths to nearby errors, rather than truncating a failing motif.
        for a, b in record["result"].missing:
            if root <= a < b <= pt[root]:
                x = a
                path = []
                while x >= 0 and x != root:
                    path.append(x)
                    x = pair_parent[x]
                if x == root and len(path) <= ascent + radius + 1:
                    keep.update(path)

        x = pivot
        while x >= 0:
            keep.add(x)
            if x == root:
                break
            x = pair_parent[x]

        mapping = []
        structure = []
        chars = []
        seq = record["result"].seq

        def real(p, symbol):
            mapping.append(p)
            structure.append(symbol)
            chars.append(seq[p])

        def cap(a):
            real(a, "(")
            # Three immutable pairs and a stable tetraloop isolate the cut.
            cap_seq = "GGCGAAAGCC"
            cap_target = "(((....)))"
            chars.extend(cap_seq)
            structure.extend(cap_target)
            mapping.extend([-1] * len(cap_seq))
            real(pt[a], ")")

        def visit(a):
            real(a, "(")
            b = pt[a]
            p = a + 1
            while p < b:
                q = pt[p]
                if q > p:
                    if p in keep or not pair_children[p]:
                        visit(p)
                    else:
                        cap(p)
                    p = q + 1
                else:
                    real(p, ".")
                    p += 1
            real(b, ")")

        visit(root)
        if len(chars) > min(190, max(100, n)):
            return None

        real_units = {position_unit[p] for p in mapping if p >= 0}
        if not (real_units & mutable_set):
            return None

        signature = (
            tuple(mapping),
            "".join(chars),
            mode % 3,
            mode % 2,
        )
        if signature in patch_seen:
            return None
        patch_seen.add(signature)

        values = list(record["values"])
        local = neighborhood((position_unit[pivot],), 3, limit=36)
        local = sorted(local & real_units & mutable_set)
        if mode % 3:
            # Restart a coupled motif, not the already-correct full sequence.
            for u in local:
                if rng.random() < (0.7 if mode % 3 == 2 else 0.45):
                    old = domains[u][values[u]]
                    if (mode % 3 == 1 and len(old) == 2
                            and old[::-1] in domains[u]):
                        values[u] = domains[u].index(old[::-1])
                    else:
                        values[u] = draw(
                            u, values[u], same_kind=(mode % 3 == 1)
                        )
            full_start = decode(values)
            for k, p in enumerate(mapping):
                if p >= 0:
                    chars[k] = full_start[p]

        lock_positions = []
        unrestricted = mode % 2 == 1
        broad_local = neighborhood((position_unit[pivot],), 5, limit=70)
        for k, p in enumerate(mapping):
            if (p < 0 or p in locked
                    or (not unrestricted and position_unit[p] not in broad_local)):
                lock_positions.append(k)

        return (
            "".join(chars), "".join(structure), mapping,
            tuple(lock_positions), real_units
        )

    def transplant_round():
        nonlocal patch_serial, patch_calls, patch_successes
        candidates = [
            r for r in archive.values()
            if r["result"].valid and r["result"].missing
            and r["result"].bp_distance <= 28
            and r["result"].gap <= 25.0
        ]
        if not candidates:
            return []

        ranked = sorted(candidates, key=lambda r: metric(r, 0.3))
        distance_ranked = sorted(
            candidates,
            key=lambda r: (r["result"].bp_distance, r["result"].gap)
        )
        parents = [ranked[0], distance_ranked[0]]
        if len(ranked) > 1:
            parents.append(ranked[rng.randrange(min(8, len(ranked)))])

        proposals = []
        jobs = 3 if distance_ranked[0]["result"].bp_distance <= 6 else 2
        for job in range(jobs):
            record = parents[(patch_serial + job) % len(parents)]
            missing = list(record["result"].missing)
            rng.shuffle(missing)
            missing.sort(key=lambda pair: (
                patch_attempts.get(pair[0], 0),
                stem_length[position_unit[pair[0]]],
                rng.random()
            ))

            patch = None
            for attempt in range(min(12, max(3, len(missing) * 2))):
                pivot = missing[attempt % len(missing)][0]
                mode = patch_serial + attempt
                patch = reduced_neighborhood(record, pivot, mode)
                if patch is not None:
                    patch_attempts[pivot] = patch_attempts.get(pivot, 0) + 1
                    break
            patch_serial += 1
            if patch is None:
                continue

            start, subtarget, mapping, patch_locks, real_units = patch
            seconds = 0.65 if len(start) <= 90 else 1.2
            answer = model.vienna185_inverse_fold(
                start, subtarget, max_seconds=seconds,
                locked=patch_locks, give_up=False,
                seed=rng.getrandbits(31)
            )
            patch_calls += 1
            patch_seq = answer.get("sequence")
            if not patch_seq or len(patch_seq) != len(mapping):
                continue

            chars = list(record["result"].seq)
            for k, p in enumerate(mapping):
                if p >= 0:
                    chars[p] = patch_seq[k]
            raw_values = encode("".join(chars))
            changed = {
                u for u in real_units
                if raw_values[u] != record["values"][u]
            }
            if not changed:
                continue

            # Keep the redesigned neighborhood intact; pay pair-type costs
            # preferentially in long, remote stems.
            for variant in range(2):
                repaired = balance(
                    raw_values, protected=real_units,
                    donor=record["values"]
                )
                if repaired is None:
                    continue
                seq = decode(repaired)
                if seq not in seen:
                    proposals.append(seq)

            group = add_static(real_units)
            if group is not None:
                family.append(group)
                rebuild_memberships()

        records = judge(proposals)
        for record in records:
            if record["result"].solved:
                return records
            weight = rng.choice((0.12, 0.25, 0.5, 0.9))
            worst = max(
                range(len(population)),
                key=lambda k: (
                    metric(population[k]["record"], weight),
                    population[k]["stale"]
                )
            )
            if metric(record, weight) < metric(population[worst]["record"], weight):
                population[worst] = install(record, weight)
                update_hot(population[worst])
                patch_successes += 1

        if patch_calls and patch_calls % 60 < jobs:
            run.log(
                "Capped-subtree redesign calls: %d; population insertions: %d."
                % (patch_calls, patch_successes)
            )
        return records

    run.phase("linkage mixing and capped-subtree repair")
    last_learning = run.folds_used()
    cursor = 0
    rounds = 0
    empty_rounds = 0
    proposals_per_parent = 4
    parents_per_round = max(1, min(8, workers))
    stale_limit = 170 if n < 120 else 300

    while run.folds_remaining() > 0:
        rounds += 1
        used = run.folds_used()

        if used - last_learning >= max(1000, 40 * population_size):
            learn_linkage()
            last_learning = run.folds_used()

        nearest_distance = min(
            r["result"].bp_distance for r in archive.values()
        )
        patch_interval = 256 if nearest_distance <= 6 else 640
        if used - last_patch >= patch_interval:
            last_patch = used
            patched = transplant_round()
            if solved(patched):
                return
            if run.folds_remaining() <= 0:
                return

        selected = []
        for k in range(parents_per_round):
            index = cursor % len(population)
            cursor += 1
            selected.append(index)

        if rounds % 4 == 0:
            weight = objective_weights[(rounds // 4) % len(objective_weights)]
            best_index = min(
                range(len(population)),
                key=lambda k: metric(population[k]["record"], weight)
            )
            if best_index not in selected:
                selected[-1] = best_index

        anchor = sync_replicas()
        repair_selected = []
        if anchor is not None:
            result = anchor["result"]
            very_close = result.gap <= 0.75 and result.bp_distance <= 6
            slots = 0
            if very_close:
                slots = max(1, parents_per_round // 2)
            elif rounds % 2 == 0:
                slots = 1
            slots = min(slots, max(1, parents_per_round - 1))
            if parents_per_round == 1 and rounds % 2:
                slots = 0
            if slots:
                selected = selected[:-slots]
                for k in range(slots):
                    index = repair_cursor % len(replicas)
                    repair_cursor += 1
                    replica = replicas[index]
                    if replica["failed"] >= 4:
                        reset_replica(index, anchor, enlarge=True)
                    repair_selected.append(index)

        sequences = []
        owners = {}
        births = set()
        local = set()

        for index in selected:
            individual = population[index]
            birth = individual["stale"] >= stale_limit
            if birth:
                births.add(index)
            for k in range(proposals_per_parent):
                seq = propose(individual, birth=birth)
                if seq is not None and seq not in local:
                    local.add(seq)
                    sequences.append(seq)
                    owners[seq] = index

        for index in repair_selected:
            replica = replicas[index]
            for k in range(proposals_per_parent):
                seq = propose_repair(replica)
                if seq is not None and seq not in local:
                    local.add(seq)
                    sequences.append(seq)
                    owners[seq] = -1 - index

        if not sequences:
            empty_rounds += 1
            if empty_rounds > 6:
                fresh = judge([decode(seed_values(rounds))])
                if solved(fresh):
                    return
                if fresh:
                    index = max(
                        range(len(population)),
                        key=lambda k: population[k]["stale"]
                    )
                    population[index] = install(
                        fresh[0], population[index]["weight"]
                    )
                    update_hot(population[index])
                    empty_rounds = 0
            if empty_rounds > 40:
                return
            continue

        records = judge(sequences)
        if solved(records):
            return
        if not records:
            continue
        empty_rounds = 0

        grouped = {}
        for record in records:
            index = owners[record["result"].seq]
            grouped.setdefault(index, []).append(record)

        for index, offspring in grouped.items():
            if index < 0:
                update_replica(-1 - index, offspring)
                continue

            individual = population[index]
            weight = individual["weight"]
            parent = individual["record"]
            old_score = metric(parent, weight)
            individual["age"] += len(offspring)
            individual["stale"] += len(offspring)

            offspring.sort(key=lambda record: (metric(record, weight), rng.random()))
            winner = offspring[0]
            new_score = metric(winner, weight)

            if index in births:
                population[index] = install(winner, weight)
                update_hot(population[index])
                continue

            accept = new_score < old_score - 1.0e-7
            improving = accept
            if not accept and abs(new_score - old_score) < 1.0e-7:
                changed = [
                    u for u in mutable
                    if winner["values"][u] != parent["values"][u]
                ]
                rarity = 0
                for u in changed:
                    old = parent["values"][u]
                    new = winner["values"][u]
                    for other in population:
                        allele = other["record"]["values"][u]
                        rarity += (allele == old) - (allele == new)
                accept = rarity > 0 or rng.random() < 0.32

            if accept:
                individual["record"] = winner
                update_hot(individual)
                if improving:
                    individual["stale"] = 0
                    individual["queue"].clear()

        if rounds % 80 == 0 and archive:
            weight = objective_weights[(rounds // 80) % len(objective_weights)]
            donor = min(archive.values(), key=lambda x: metric(x, weight))
            current = min(
                metric(individual["record"], weight)
                for individual in population
            )
            if metric(donor, weight) < current - 1.0e-7:
                index = max(
                    range(len(population)),
                    key=lambda k: population[k]["stale"]
                )
                population[index] = install(donor, weight)
                update_hot(population[index])