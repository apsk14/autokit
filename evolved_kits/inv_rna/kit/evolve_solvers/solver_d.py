# APPROACH: Parallel defect-directed evolution with rival-energy screening, reversible exact
# stability domains, and bidirectional pairing-quota continuation. Near structural solutions,
# use boundary-locked native inverse walks, then explicitly search rule-restoring substitutions
# throughout the sequence rather than immediately repairing the newly designed motif.
# CHANGES: Add topology-first inverse patches at constrained plateaus and exhaustive one-step
# quota restitution. This separates repairing a fragile motif from finding distant resource
# donors, allowing coordinated changes that immediate stochastic quota repair can undo.

import itertools
import math
import time


PAIR_TYPES = ("GC", "CG", "AU", "UA", "GU", "UG")
PAIR_SET = set(PAIR_TYPES)


def pair_kind(value):
    if value in ("GC", "CG"):
        return "GC"
    if value in ("AU", "UA"):
        return "AU"
    return "GU"


def structure_pairs(structure):
    stack, answer = [], []
    for i, ch in enumerate(structure):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            answer.append((stack.pop(), i))
    return answer


def term_fields(term):
    if isinstance(term, dict):
        return (
            term["kind"], term.get("closing"), term.get("inner"),
            tuple(term["positions"])
        )
    if hasattr(term, "kind"):
        return term.kind, term.closing, term.inner, tuple(term.positions)
    return term[0], term[1], term[2], tuple(term[4])


class State:
    pass


class Reference:
    def __init__(self, structure, target_pairs):
        self.structure = structure
        self.extra = [
            p for p in structure_pairs(structure) if p not in target_pairs
        ]
        self.projections = {0: structure}

    def project(self, seq):
        mask = 0
        for k, (i, j) in enumerate(self.extra):
            if seq[i] + seq[j] not in PAIR_SET:
                mask |= 1 << k
        if mask not in self.projections:
            a = list(self.structure)
            for k, (i, j) in enumerate(self.extra):
                if mask & (1 << k):
                    a[i] = a[j] = "."
            if len(self.projections) > 160:
                self.projections = {0: self.structure}
            self.projections[mask] = "".join(a)
        return self.projections[mask]


class StabilityDomain:
    """Conditional motif assignments satisfying an exact deletion inequality."""

    def __init__(self, pair, target, children, units, domains, position_unit, pt):
        self.pair = pair
        self.units = units
        self.domains = domains
        self.position_unit = position_unit
        self.usable = False
        self.active = False
        self.compilations = 0
        self.tables = {}
        self.order = []
        self.memo = {}
        self.dependencies = set()
        self.boundary = []
        self.core = []
        i, j = pair
        branches = children.get(pair, [])
        if len(branches) > 1:
            return
        core = {position_unit[i]}
        loop_positions = []
        if branches:
            p, q = branches[0]
            core.add(position_unit[p])
            loop_positions.extend(range(i + 1, p))
            loop_positions.extend(range(q + 1, j))
        else:
            loop_positions.extend(range(i + 1, j))
        if len(loop_positions) > 5:
            return
        core.update(position_unit[p] for p in loop_positions)
        size = math.prod(len(domains[u]) for u in core)
        if size > 60000:
            return
        for p in (i - 1, j + 1):
            if 0 <= p < len(target) and pt[p] < 0:
                u = position_unit[p]
                if u not in core and size * len(domains[u]) <= 60000:
                    core.add(u)
                    size *= len(domains[u])
        self.core = sorted(core)
        self.core_set = set(core)
        self.size = size
        a = list(target)
        a[i] = a[j] = "."
        self.deletion = "".join(a)
        self.usable = True

    def value(self, seq, u):
        return "".join(seq[p] for p in self.units[u])

    def pattern(self, seq):
        return tuple(self.value(seq, u) for u in self.core)

    def apply(self, seq, pattern):
        a = list(seq)
        for u, value in zip(self.core, pattern):
            for p, b in zip(self.units[u], value):
                a[p] = b
        return "".join(a)

    def initialize(self, seq, model):
        if self.dependencies:
            return
        old = [term_fields(t) for t in model.loop_energies(seq)]
        new = [term_fields(t) for t in model.loop_energies(seq, self.deletion)]
        old_set, new_set = set(old), set(new)
        changed = [t for t in old if t not in new_set]
        changed.extend(t for t in new if t not in old_set)
        near = set()
        for u in self.core:
            for p in self.units[u]:
                near.update(range(max(0, p - 2), min(len(seq), p + 3)))
        deps = set(self.core)
        for kind, closing, inner, positions in changed:
            for p in positions:
                if kind not in ("external", "multi") or p in near:
                    deps.add(self.position_unit[p])
            if kind not in ("external", "multi"):
                for pair in (closing, inner):
                    if pair is not None:
                        deps.update(self.position_unit[p] for p in pair)
        self.dependencies = deps
        self.boundary = sorted(deps - self.core_set)

    def context(self, seq):
        return tuple(self.value(seq, u) for u in self.boundary)

    def delta(self, seq, model, exact=False):
        key = (self.context(seq), self.pattern(seq))
        if not exact and key in self.memo:
            return self.memo[key]
        value = model.energy(seq) - model.energy(seq, self.deletion)
        if len(self.memo) > 150000:
            self.memo.clear()
        self.memo[key] = value
        return value

    def prepare(self, seq, model, rng):
        self.initialize(seq, model)
        context = self.context(seq)
        if context in self.tables or self.compilations >= 14:
            return False
        self.compilations += 1
        a = list(seq)
        good, closest = [], []
        for pattern in itertools.product(*(self.domains[u] for u in self.core)):
            for u, value in zip(self.core, pattern):
                for p, b in zip(self.units[u], value):
                    a[p] = b
            candidate = "".join(a)
            delta = model.energy(candidate) - model.energy(candidate, self.deletion)
            self.memo[(context, pattern)] = delta
            if delta <= 0.00001:
                counts = [0, 0, 0]
                for u, value in zip(self.core, pattern):
                    if len(self.units[u]) == 2:
                        kind = pair_kind(value)
                        counts[0 if kind == "GC" else 1 if kind == "GU" else 2] += 1
                good.append((pattern, delta, tuple(counts)))
            elif len(closest) < 24:
                closest.append((delta, pattern))
                closest.sort()
            elif delta < closest[-1][0]:
                closest[-1] = (delta, pattern)
                closest.sort()
        good.sort(key=lambda item: item[1])
        bins, inverted = {}, {}
        for k, (pattern, delta, counts) in enumerate(good):
            bins.setdefault(counts, []).append(k)
            for t, value in enumerate(pattern):
                inverted.setdefault((t, value), []).append(k)
        self.tables[context] = (good, bins, inverted, closest)
        self.order.append(context)
        while len(self.order) > 5:
            del self.tables[self.order.pop(0)]
        return True

    def table_for(self, seq):
        key = self.context(seq)
        if key in self.tables:
            return self.tables[key]
        if not self.tables:
            return None
        nearest = min(
            self.order, key=lambda old: sum(a != b for a, b in zip(old, key))
        )
        return self.tables[nearest]

    def sample_records(self, seq, rng, amount=100):
        table = self.table_for(seq)
        if table is None:
            return []
        records, bins, inverted, closest = table
        if not records:
            return []
        if len(records) <= amount:
            return records
        indices = set(rng.sample(range(len(records)), max(8, amount // 2)))
        indices.update(range(min(12, len(records))))
        for group in bins.values():
            indices.add(rng.choice(group))
        for t, value in enumerate(self.pattern(seq)):
            group = inverted.get((t, value), ())
            if group:
                indices.update(rng.sample(list(group), min(5, len(group))))
        return [records[k] for k in indices]

    def replacement(
        self, seq, model, rng, counts, cap, need_gu, need_au, protected=()
    ):
        records = self.sample_records(seq, rng, 110)
        if not records:
            return None
        old = self.pattern(seq)
        old_counts = [0, 0, 0]
        for u, value in zip(self.core, old):
            if len(self.units[u]) == 2:
                kind = pair_kind(value)
                old_counts[0 if kind == "GC" else 1 if kind == "GU" else 2] += 1
        protected = set(protected)
        ranked = []
        for pattern, margin, resources in records:
            cost = 0.0
            for u, x, y in zip(self.core, old, pattern):
                if x != y:
                    cost += 1.3 if len(x) == 2 else 0.55
                    if u in protected:
                        cost += 0.65
            gc = counts["GC"] - old_counts[0] + resources[0]
            gu = counts["GU"] - old_counts[1] + resources[1]
            au = counts["AU"] - old_counts[2] + resources[2]
            cost += 0.85 * (
                max(0, gc - cap) + max(0, need_gu - gu)
                + max(0, need_au - au)
            )
            cost += 0.30 * margin + rng.expovariate(1.0) * 0.70
            ranked.append((cost, pattern))
        ranked.sort()
        for cost, pattern in ranked[:12]:
            candidate = self.apply(seq, pattern)
            if self.delta(candidate, model, exact=True) <= 0.00001:
                return candidate
        return None


def design(target, model, run, rng):
    n = len(target)
    if not n:
        model.evaluate("")
        return
    pt = list(model.pt)
    pairs = list(model.pairs)
    pair_set = set(pairs)
    locked = dict(model.locked)
    rules = model.rules
    resources = run.resources()
    workers = max(1, resources.get("fold_workers", resources.get("n_cores", 1)))
    batch_size = min(40, max(8, workers * 3))

    units, domains = [], []
    position_unit = [-1] * n
    for i, j in pairs:
        domain = [
            v for v in PAIR_TYPES
            if (i not in locked or locked[i] == v[0])
            and (j not in locked or locked[j] == v[1])
        ]
        if not domain:
            return
        u = len(units)
        units.append((i, j))
        domains.append(domain)
        position_unit[i] = position_unit[j] = u
    pair_units = len(units)
    for i in range(n):
        if pt[i] < 0:
            position_unit[i] = len(units)
            units.append((i,))
            domains.append([locked[i]] if i in locked else list("ACGU"))

    mutable = [u for u in range(len(units)) if len(domains[u]) > 1]
    mutable_set = set(mutable)
    mutable_pairs = [u for u in mutable if u < pair_units]
    neighbours = [set() for unused in units]
    for i in range(n - 1):
        u, v = position_unit[i], position_unit[i + 1]
        if u != v:
            neighbours[u].add(v)
            neighbours[v].add(u)

    children, stack = {}, []
    for p, ch in enumerate(target):
        if ch == "(":
            pair = (p, pt[p])
            if stack:
                children.setdefault(stack[-1], []).append(pair)
            children.setdefault(pair, [])
            stack.append(pair)
        elif ch == ")":
            stack.pop()

    helices, loops, hairpins, isolated = [], [], [], []
    vulnerability = [1.0] * pair_units
    for element in model.elements:
        ep = list(element["pairs"])
        up = list(element["unpaired"])
        kind = element["kind"]
        if kind == "helix":
            group = [position_unit[i] for i, j in ep]
            if group:
                helices.append(group)
                if len(group) == 1:
                    isolated.append(ep[0])
                for k, u in enumerate(group):
                    vulnerability[u] = (
                        3.0 / len(group)
                        + (0.65 if k in (0, len(group) - 1) else 0.0)
                    )
        else:
            group = sorted(set(
                position_unit[p] for p in up + [p for pair in ep for p in pair]
            ))
            loops.append((kind, up, group))
            if len(group) <= 18:
                for u in group:
                    neighbours[u].update(v for v in group if v != u)
            if kind == "hairpin" and ep:
                hairpins.append((ep[0][0], ep[0][1], up))
    neighbours = [[v for v in group if v in mutable_set] for group in neighbours]

    final_cap, final_gu, final_au = pair_units, 0, 0
    run_limits = {}
    if rules is not None:
        if rules.max_gc_pairs is not None:
            final_cap = rules.max_gc_pairs
        final_gu = rules.min_gu_pairs or 0
        final_au = rules.min_au_pairs or 0
        run_limits = dict(rules.max_consecutive)
    cap, need_gu, need_au = pair_units, 0, 0
    has_quotas = final_cap < pair_units or final_gu > 0 or final_au > 0
    exploring = False

    stack_table, tetraloops = {}, []
    pair_index = {pair: u for u, pair in enumerate(pairs)}
    outer_neighbour = [pair_index.get((i - 1, j + 1), -1) for i, j in pairs]
    inner_neighbour = [pair_index.get((i + 1, j - 1), -1) for i, j in pairs]
    guards, available_guards = [], {}
    for pair in isolated:
        guard = StabilityDomain(
            pair, target, children, units, domains, position_unit, pt
        )
        if guard.usable:
            available_guards[pair] = guard

    def value_at(a, u):
        return "".join(a[p] for p in units[u])

    def write(a, u, value):
        for p, base in zip(units[u], value):
            a[p] = base

    def counts_of(seq):
        counts = {"GC": 0, "GU": 0, "AU": 0}
        for i, j in pairs:
            counts[pair_kind(seq[i] + seq[j])] += 1
        return counts

    def quota_bad(counts):
        return (
            max(0, counts["GC"] - cap)
            + max(0, need_gu - counts["GU"])
            + max(0, need_au - counts["AU"])
        )

    def final_pair_bad(counts):
        return (
            max(0, counts["GC"] - final_cap)
            + max(0, final_gu - counts["GU"])
            + max(0, final_au - counts["AU"])
        )

    def at_final_level():
        return cap <= final_cap and need_gu >= final_gu and need_au >= final_au

    def run_bad(seq):
        total = 0
        for base, limit in run_limits.items():
            longest = length = 0
            for b in seq:
                length = length + 1 if b == base else 0
                longest = max(longest, length)
            total += max(0, longest - limit + 1)
        return total

    def stack_delta(a, u, new):
        if not stack_table:
            return 0.0
        old = value_at(a, u)
        delta = 0.0
        v = outer_neighbour[u]
        if v >= 0:
            other = value_at(a, v)
            delta += stack_table.get((other, new[::-1]), 0.0)
            delta -= stack_table.get((other, old[::-1]), 0.0)
        v = inner_neighbour[u]
        if v >= 0:
            other = value_at(a, v)[::-1]
            delta += stack_table.get((new, other), 0.0)
            delta -= stack_table.get((old, other), 0.0)
        return delta

    def basic_repair(seq, protected=()):
        a = list(seq)
        for p, b in locked.items():
            a[p] = b
        protected = set(protected)
        counts = counts_of(a)
        if cap < pair_units or need_gu or need_au:
            for unused in range(pair_units + 4):
                bad = quota_bad(counts)
                if not bad:
                    break
                if counts["GU"] < need_gu:
                    desired = ("GU",)
                elif counts["AU"] < need_au:
                    desired = ("AU",)
                else:
                    desired = ("AU", "GU")
                chosen, best = None, float("inf")
                outside = [u for u in mutable_pairs if u not in protected]
                sampled = rng.sample(outside, min(25, len(outside)))
                for candidates in (sampled, outside, mutable_pairs):
                    for u in candidates:
                        old = value_at(a, u)
                        old_kind = pair_kind(old)
                        for new in domains[u]:
                            new_kind = pair_kind(new)
                            if new_kind == old_kind or new_kind not in desired:
                                continue
                            counts[old_kind] -= 1
                            counts[new_kind] += 1
                            better = quota_bad(counts) < bad
                            counts[old_kind] += 1
                            counts[new_kind] -= 1
                            if not better:
                                continue
                            score = stack_delta(a, u, new)
                            if old_kind == "GC":
                                score += 0.55 * vulnerability[u]
                            score += 0.7 if u in protected else 0.0
                            score += rng.random() * 3.0
                            if score < best:
                                best = score
                                chosen = (u, new, old_kind, new_kind)
                    if chosen is not None:
                        break
                if chosen is None:
                    break
                u, new, old_kind, new_kind = chosen
                write(a, u, new)
                counts[old_kind] -= 1
                counts[new_kind] += 1
        if run_limits:
            for unused in range(20):
                old_bad = run_bad(a)
                if not old_bad:
                    break
                offending = set()
                for base, limit in run_limits.items():
                    p = 0
                    while p < n:
                        if a[p] != base:
                            p += 1
                            continue
                        q = p + 1
                        while q < n and a[q] == base:
                            q += 1
                        if q - p >= limit:
                            offending.update(
                                position_unit[k] for k in range(p, q)
                                if position_unit[k] in mutable_set
                            )
                        p = q
                choices = list(offending)
                rng.shuffle(choices)
                choices.sort(key=lambda u: u in protected)
                chosen, best = None, old_bad
                old_quota = quota_bad(counts_of(a))
                for u in choices:
                    old = value_at(a, u)
                    options = list(domains[u])
                    rng.shuffle(options)
                    for new in options:
                        if new == old:
                            continue
                        write(a, u, new)
                        bad = run_bad(a)
                        if bad < best and quota_bad(counts_of(a)) <= old_quota:
                            chosen, best = (u, new), bad
                        write(a, u, old)
                    if chosen is not None:
                        break
                if chosen is None:
                    break
                write(a, chosen[0], chosen[1])
        return "".join(a)

    def repair(seq, protected=(), propagate=True):
        seq = basic_repair(seq, protected)
        if not guards or not propagate:
            return seq
        reserved = set(protected)
        ordering = list(guards)
        rng.shuffle(ordering)
        for guard in ordering:
            if guard.delta(seq, model) <= 0.00001:
                reserved.update(guard.dependencies)
        for unused in range(2):
            changed = False
            for guard in ordering:
                if guard.delta(seq, model) <= 0.00001:
                    continue
                replacement = guard.replacement(
                    seq, model, rng, counts_of(seq), cap, need_gu, need_au,
                    protected
                )
                if replacement is not None:
                    seq = replacement
                    reserved.update(guard.dependencies)
                    seq = basic_repair(seq, reserved)
                    changed = True
            if not changed:
                break
        return seq

    def seed_sequence():
        a = ["A"] * n
        for u, positions in enumerate(units):
            if len(positions) == 2:
                gc = [v for v in domains[u] if pair_kind(v) == "GC"]
                value = rng.choice(gc or domains[u])
            else:
                value = "A" if "A" in domains[u] else domains[u][0]
            write(a, u, value)
        for i, j, up in hairpins:
            if len(up) == 4:
                options = [
                    motif for motif in tetraloops
                    if motif[0] + motif[-1] == a[i] + a[j]
                    and all(
                        p not in locked or locked[p] == b
                        for p, b in zip(range(i, j + 1), motif)
                    )
                ]
                loop = rng.choice(options)[1:-1] if options else "GAAA"
                for p, b in zip(up, loop):
                    if p not in locked:
                        a[p] = b
            elif len(up) >= 5 and up[0] not in locked:
                a[up[0]] = "G"
        return repair("".join(a))

    seen, bank, archive = {}, [], []
    done = False

    def add_reference(structure):
        if not structure or structure == target:
            return
        for k, ref in enumerate(bank):
            if ref.structure == structure:
                bank.insert(0, bank.pop(k))
                return
        bank.insert(0, Reference(structure, pair_set))
        del bank[32:]

    def remember(result):
        nonlocal done
        if not result.valid:
            return None
        state = State()
        state.r = result
        state.seq = result.seq
        state.counts = counts_of(result.seq)
        violations = rules.shortfall(result.seq) if rules is not None else 0
        state.gap = max(0.0, result.gap - violations)
        state.distance = max(0, result.bp_distance - violations)
        state.run_bad = run_bad(result.seq)
        state.robust = None
        state.defect = None
        state.margins = {}
        seen[state.seq] = state
        add_reference(result.structure)
        done = done or result.solved
        return state

    def judge(seqs):
        states, fresh, unique = [], [], set()
        for seq in seqs:
            if seq in unique:
                continue
            unique.add(seq)
            if seq in seen:
                states.append(seen[seq])
            else:
                fresh.append(seq)
        if fresh:
            fresh = fresh[:int(min(len(fresh), run.folds_remaining()))]
            if fresh:
                for result in model.evaluate_many(fresh):
                    state = remember(result)
                    if state is not None:
                        states.append(state)
        return states

    def guard_margin(state, guard):
        if guard.pair not in state.margins:
            state.margins[guard.pair] = guard.delta(state.seq, model, exact=True)
        return state.margins[guard.pair]

    def stability_cost(seq, state=None):
        total = 0.0
        for guard in guards:
            margin = (
                guard_margin(state, guard) if state is not None
                else guard.delta(seq, model)
            )
            total += 8.0 * max(0.0, margin)
            if margin > 0.00001:
                total += 0.65
        return total

    def ordinary_fitness(state):
        return (
            state.gap + 0.12 * state.distance
            + 2.0 * (quota_bad(state.counts) + state.run_bad)
        )

    def fitness(state):
        value = ordinary_fitness(state) + stability_cost(state.seq, state)
        if exploring:
            value += 0.008 * state.r.target_energy
        return value

    def topology_fitness(state):
        return (
            state.gap + 0.65 * state.distance
            + 2.0 * (quota_bad(state.counts) + state.run_bad)
            + stability_cost(state.seq, state)
            + (0.004 * state.r.target_energy if exploring else 0.0)
        )

    def lane_fitness(state, lane):
        return topology_fitness(state) if lane else fitness(state)

    def admissible(state):
        return quota_bad(state.counts) == 0 and state.run_bad == 0

    def is_scaffold(state):
        return state.r.structure == target and admissible(state)

    def compact(states, limit=12):
        ordered = sorted(
            {s.seq: s for s in states}.values(),
            key=lambda s: (
                fitness(s),
                s.robust if s.robust is not None else 1000.0,
                final_pair_bad(s.counts),
            ),
        )
        chosen = []
        separation = max(2, n // 70)
        use_lanes = at_final_level() or exploring
        ordinary_slots = max(3, limit - min(4, limit // 3)) if use_lanes else limit
        for state in ordered:
            if len(chosen) < 3 or all(
                sum(a != b for a, b in zip(state.seq, old.seq)) >= separation
                for old in chosen
            ):
                chosen.append(state)
            if len(chosen) >= ordinary_slots:
                break
        if use_lanes:
            topology_order = sorted(
                ordered,
                key=lambda s: (
                    topology_fitness(s), fitness(s), final_pair_bad(s.counts)
                )
            )
            signatures = {(s.r.missing, s.r.extra) for s in chosen}
            for state in topology_order:
                if state in chosen:
                    continue
                signature = (state.r.missing, state.r.extra)
                if signature not in signatures or len(chosen) < ordinary_slots + 2:
                    chosen.append(state)
                    signatures.add(signature)
                if len(chosen) >= limit:
                    break
            for state in ordered:
                if len(chosen) >= limit:
                    break
                if state not in chosen:
                    chosen.append(state)
        if guards and ordered:
            feasible = [
                s for s in ordered
                if all(guard_margin(s, g) <= 0.00001 for g in guards)
            ]
            if feasible:
                best_feasible = min(feasible, key=ordinary_fitness)
                if best_feasible not in chosen:
                    if len(chosen) >= limit:
                        chosen[-1] = best_feasible
                    else:
                        chosen.append(best_feasible)
        return chosen

    def projected_energy(seq, ref):
        return model.energy(seq, ref.project(seq))

    def references_for(source):
        refs = []
        if source.r.structure != target:
            for ref in bank:
                if ref.structure == source.r.structure:
                    refs.append(ref)
                    break
            if not refs:
                refs.append(Reference(source.r.structure, pair_set))
        scored = []
        for ref in bank:
            if any(ref.structure == old.structure for old in refs):
                continue
            scored.append((projected_energy(source.seq, ref), ref))
        scored.sort(key=lambda entry: entry[0])
        refs.extend(ref for energy, ref in scored[:2])
        if len(scored) > 2 and rng.random() < 0.25:
            refs.append(rng.choice(scored[2:8])[1])
        return refs

    def rank_proposals(proposals, source):
        refs = references_for(source)
        ranked = []
        for seq, (origin, edits) in proposals.items():
            et = seen[seq].r.target_energy if seq in seen else model.energy(seq)
            er = min((projected_energy(seq, ref) for ref in refs), default=et)
            score = (
                max(-4.0, et - er) + 0.018 * et
                + 2.0 * (quota_bad(counts_of(seq)) + run_bad(seq))
                + stability_cost(seq) + 0.008 * edits
            )
            ranked.append((score, seq, origin))
        ranked.sort(key=lambda entry: entry[0])
        return ranked

    def select_batch(ranked, amount):
        selected, chosen, origins = [], set(), {}
        greedy = max(1, amount - max(1, amount // 6))
        for score, seq, origin in ranked:
            if origins.get(origin, 0) >= 3:
                continue
            selected.append(seq)
            chosen.add(seq)
            origins[origin] = origins.get(origin, 0) + 1
            if len(selected) >= greedy:
                break
        remainder = [
            entry for entry in ranked[:max(amount * 4, len(ranked) // 2)]
            if entry[1] not in chosen
        ]
        rng.shuffle(remainder)
        for score, seq, origin in remainder:
            if len(selected) >= amount:
                break
            selected.append(seq)
            chosen.add(seq)
        for score, seq, origin in ranked:
            if len(selected) >= amount:
                break
            if seq not in chosen:
                selected.append(seq)
                chosen.add(seq)
        return selected

    def measure_robustness(state):
        if state.robust is not None:
            return
        answer = model.vienna185_partition(
            state.seq, target=target, pair_probabilities=None
        )
        state.robust = -math.log(
            max(1e-100, answer.get("target_probability", 0.0))
        )
        state.defect = answer.get("position_defect")
        add_reference(answer.get("centroid"))

    def choose_scaffold(states, sample_rivals=False):
        candidates = [s for s in compact(states, 7) if is_scaffold(s)]
        if not candidates:
            return min(states, key=fitness)
        for state in candidates[:3]:
            measure_robustness(state)
        scaffold = min(
            candidates[:3],
            key=lambda s: s.robust + 0.025 * final_pair_bad(s.counts),
        )
        if sample_rivals:
            samples = model.vienna185_sample(
                scaffold.seq, 32, seed=rng.getrandbits(48)
            )
            ordered = sorted(
                set(s for s in samples if s != target),
                key=lambda s: model.energy(scaffold.seq, s)
            )
            for structure in reversed(ordered[:10]):
                add_reference(structure)
        return scaffold

    def hotspots(source):
        weights = {}

        def add(p, weight):
            if 0 <= p < n:
                u = position_unit[p]
                if u in mutable_set:
                    weights[u] = weights.get(u, 0.0) + weight

        for i, j in source.r.missing:
            for p in (i, j):
                add(p, 8.0)
            for p in (i - 1, i + 1, j - 1, j + 1):
                add(p, 3.0)
        for i, j in source.r.extra:
            for p in (i, j):
                add(p, 7.0)
            for p in (i - 1, i + 1, j - 1, j + 1):
                add(p, 2.0)
        if source.defect is not None:
            for p, defect in enumerate(source.defect):
                add(p, 3.0 * defect)
        for guard in guards:
            if guard_margin(source, guard) > 0.00001:
                for u in guard.dependencies:
                    if u in mutable_set:
                        weights[u] = weights.get(u, 0.0) + 5.0
        return weights or {u: 1.0 for u in mutable}

    def propose(source, escaping=False):
        original = list(source.seq)
        weights = hotspots(source)
        hot = list(weights)
        hot_weights = [weights[u] for u in hot]
        priority = sorted(
            hot, key=lambda u: weights[u] + 3.0 * rng.random(), reverse=True
        )
        limit = min(260, max(175, 65 + len(mutable)))
        proposals = {}

        def add(a, origin, edits, protected=(), propagate=True):
            if len(proposals) >= limit:
                return
            seq = repair("".join(a), protected, propagate)
            if seq != source.seq and seq not in seen:
                proposals[seq] = (origin, edits)

        def change(a, u):
            old = value_at(a, u)
            choices = [v for v in domains[u] if v != old]
            if choices:
                write(a, u, rng.choice(choices))

        def choose_hot():
            if rng.random() < 0.83:
                return rng.choices(hot, weights=hot_weights, k=1)[0]
            return rng.choice(mutable)

        for k, guard in enumerate(guards):
            records = guard.sample_records(source.seq, rng, 65)
            rng.shuffle(records)
            for pattern, margin, counts in records[:16]:
                seq = guard.apply(source.seq, pattern)
                add(seq, len(units) + k, len(guard.core), guard.core_set)
        if len(guards) >= 2:
            for attempt in range(10):
                selected = rng.sample(guards, 2)
                seq, protected = source.seq, set()
                for guard in selected:
                    records = guard.sample_records(seq, rng, 25)
                    if records:
                        pattern, margin, counts = rng.choice(records)
                        seq = guard.apply(seq, pattern)
                        protected.update(guard.core_set)
                add(seq, -100 - attempt, len(protected), protected)

        for u in priority[:24]:
            old = value_at(original, u)
            for new in domains[u]:
                if new != old:
                    a = original[:]
                    write(a, u, new)
                    add(a, u, 1, (u,))
            if len(proposals) >= 115:
                break
        for u in priority[:6]:
            if not neighbours[u]:
                continue
            v = rng.choice(neighbours[u])
            du = [x for x in domains[u] if x != value_at(original, u)]
            dv = [x for x in domains[v] if x != value_at(original, v)]
            rng.shuffle(du)
            rng.shuffle(dv)
            for x in du[:3]:
                for y in dv[:3]:
                    a = original[:]
                    write(a, u, x)
                    write(a, v, y)
                    add(a, u, 2, (u, v))
            if len(proposals) >= 165:
                break
        for unused in range(22):
            if not mutable_pairs:
                break
            u = choose_hot()
            if u >= pair_units:
                u = rng.choice(mutable_pairs)
            v = rng.choice(mutable_pairs)
            if u == v:
                continue
            x, y = value_at(original, u), value_at(original, v)
            if pair_kind(x) == pair_kind(y):
                continue
            du = [z for z in domains[u] if pair_kind(z) == pair_kind(y)]
            dv = [z for z in domains[v] if pair_kind(z) == pair_kind(x)]
            if du and dv:
                a = original[:]
                write(a, u, rng.choice(du))
                write(a, v, rng.choice(dv))
                add(a, u, 2, (u, v))
        ranked_helices = sorted(
            helices,
            key=lambda group: sum(weights.get(u, 0) for u in group) + rng.random(),
            reverse=True,
        )
        for group in ranked_helices[:3]:
            a, changed = original[:], []
            for u in group:
                new = value_at(a, u)[::-1]
                if new in domains[u] and new != value_at(a, u):
                    write(a, u, new)
                    changed.append(u)
            if changed:
                add(a, changed[0], len(changed), changed)
        relevant = [
            h for h in hairpins if len(h[2]) == 4
            and any(position_unit[p] in weights for p in h[2] + [h[0], h[1]])
        ]
        rng.shuffle(relevant)
        for i, j, up in relevant[:3]:
            options = list(tetraloops)
            rng.shuffle(options)
            used = 0
            for motif in options:
                if len(motif) != j - i + 1:
                    continue
                u = position_unit[i]
                if motif[0] + motif[-1] not in domains[u]:
                    continue
                if any(
                    p in locked and locked[p] != b
                    for p, b in zip(range(i, j + 1), motif)
                ):
                    continue
                a = original[:]
                a[i:j + 1] = list(motif)
                add(a, u, 4, (u,))
                used += 1
                if used == 3:
                    break
        relevant_loops = [
            entry for entry in loops
            if entry[1] and any(u in weights for u in entry[2])
        ]
        rng.shuffle(relevant_loops)
        for kind, up, group in relevant_loops[:3]:
            positions = [p for p in up if p not in locked]
            if not positions:
                continue
            for mode in range(3):
                a = original[:]
                for p in positions:
                    a[p] = "A"
                if mode:
                    a[positions[0]] = "G"
                if mode == 2 and len(positions) >= 2:
                    a[positions[-1]] = "G" if kind == "interior" else "C"
                add(a, position_unit[positions[0]], len(positions))
        attempts = 0
        while len(proposals) < limit and attempts < 5 * limit:
            attempts += 1
            a = original[:]
            u = choose_hot()
            edited = {u}
            change(a, u)
            roll = rng.random()
            count = (
                1 if roll < 0.33 else 2 if roll < 0.70 else
                3 if roll < 0.89 else rng.randint(4, 7)
            )
            if escaping and rng.random() < 0.4:
                count = rng.randint(3, 8)
            for unused in range(count - 1):
                if neighbours[u] and rng.random() < 0.6:
                    v = rng.choice(neighbours[u])
                else:
                    v = choose_hot()
                if v not in edited:
                    change(a, v)
                    edited.add(v)
            add(
                a, u, len(edited), edited,
                propagate=not (escaping and rng.random() < 0.08)
            )
        return proposals

    def advance_level(scaffold):
        nonlocal cap, need_gu, need_au
        if need_gu < final_gu:
            need_gu = min(final_gu, max(need_gu + 1, scaffold.counts["GU"] + 1))
        elif need_au < final_au:
            need_au = min(final_au, max(need_au + 1, scaffold.counts["AU"] + 1))
        elif cap > final_cap:
            cap = max(final_cap, min(cap - 1, scaffold.counts["GC"] - 1))

    def frontier(parents):
        proposals = {}
        for source in parents[:3]:
            a0 = list(source.seq)
            for u in mutable_pairs:
                old = value_at(a0, u)
                for new in domains[u]:
                    if new == old:
                        continue
                    a = a0[:]
                    write(a, u, new)
                    seq = "".join(a)
                    if quota_bad(counts_of(seq)) == 0 and run_bad(seq) == 0:
                        seq = repair(seq, (u,))
                        proposals[seq] = (u, 1)
            for attempt in range(12):
                seq = repair(source.seq)
                if seq != source.seq:
                    proposals[seq] = (-1 - attempt, 2)
        return proposals

    def relaxed_seeds(anchor, amount, radius):
        weights = hotspots(anchor)
        proposals = []
        for attempt in range(amount * 3):
            a = list(anchor.seq)
            protected = set()
            if guards and attempt % 3 == 0:
                guard = rng.choice(guards)
                records = guard.sample_records(anchor.seq, rng, 55)
                if records:
                    pattern, margin, counts = rng.choice(records)
                    a = list(guard.apply(a, pattern))
                    protected.update(guard.core_set)
            candidates = [
                u for u in mutable_pairs
                if pair_kind(value_at(a, u)) != "GC"
                and any(pair_kind(v) == "GC" for v in domains[u])
            ]
            count = min(len(candidates), rng.randint(1, max(1, radius)))
            for unused in range(count):
                ws = [
                    0.8 + weights.get(u, 0.0) + 0.4 * vulnerability[u]
                    for u in candidates
                ]
                u = rng.choices(candidates, weights=ws, k=1)[0]
                candidates.remove(u)
                gc = [v for v in domains[u] if pair_kind(v) == "GC"]
                write(a, u, rng.choice(gc))
                protected.add(u)
            if attempt % 4 == 1:
                relevant = [
                    group for group in helices
                    if any(weights.get(u, 0.0) > 0 for u in group)
                ]
                if relevant:
                    for u in rng.choice(relevant):
                        new = value_at(a, u)[::-1]
                        if new in domains[u]:
                            write(a, u, new)
                            protected.add(u)
            seq = repair("".join(a), protected)
            if seq not in seen:
                proposals.append(seq)
            if len(set(proposals)) >= amount:
                break
        return proposals

    # Rule restitution deliberately leaves the repaired structural patch untouched
    # unless changing it really is the best way to satisfy the final rules.
    restitution_done = set()

    def final_bad(state):
        return final_pair_bad(state.counts) + state.run_bad

    def restitution_score(state):
        return (
            state.gap + 0.45 * state.distance + 0.8 * final_bad(state),
            state.distance, state.r.target_energy,
        )

    def restore_rules(source):
        initial_bad = final_bad(source)
        if initial_bad == 0 or initial_bad > 5:
            return []
        if source.seq in restitution_done:
            return []
        restitution_done.add(source.seq)
        run.phase("rule restitution")
        front = [source]
        all_states = []
        for depth in range(min(5, initial_bad)):
            layer = []
            for parent in front[:3]:
                old_bad = final_bad(parent)
                if old_bad == 0:
                    continue
                a = list(parent.seq)
                proposals = {}
                candidates = mutable if parent.run_bad else mutable_pairs
                for u in candidates:
                    old = value_at(a, u)
                    old_kind = pair_kind(old) if u < pair_units else None
                    for new in domains[u]:
                        if new == old:
                            continue
                        counts = dict(parent.counts)
                        if u < pair_units:
                            counts[old_kind] -= 1
                            counts[pair_kind(new)] += 1
                        if not parent.run_bad and final_pair_bad(counts) >= old_bad:
                            continue
                        write(a, u, new)
                        seq = "".join(a)
                        bad = final_pair_bad(counts) + run_bad(seq)
                        write(a, u, old)
                        if bad < old_bad:
                            proposals[seq] = (u, 1)
                if not proposals:
                    continue
                ranked = rank_proposals(proposals, parent)
                # A single missing resource has a small enough neighborhood to
                # check completely, including substitutions the surrogate dislikes.
                allowance = len(ranked) if old_bad == 1 else 3 * batch_size
                while ranked and allowance > 0:
                    amount = min(batch_size, allowance, len(ranked))
                    selected = select_batch(ranked, amount)
                    states = judge(selected)
                    layer.extend(states)
                    all_states.extend(states)
                    if done:
                        return all_states
                    allowance -= len(selected)
                    chosen = set(selected)
                    ranked = [item for item in ranked if item[1] not in chosen]
            if not layer:
                break
            incomplete = [s for s in layer if final_bad(s)]
            if not incomplete:
                break
            ordered = sorted(incomplete, key=restitution_score)
            front = []
            signatures = set()
            for state in ordered:
                signature = (state.r.missing, state.r.extra)
                if len(front) < 2 or signature not in signatures:
                    front.append(state)
                    signatures.add(signature)
                if len(front) >= 3:
                    break
        return all_states

    patch_seconds = 0.0
    patch_visits = {}
    patch_round = 0

    def patch_units(source, width):
        core = set()
        for i, j in source.r.missing + source.r.extra:
            for p in (i, j):
                core.add(position_unit[p])
                for q in (p - 1, p + 1):
                    if 0 <= q < n:
                        core.add(position_unit[q])
        if not core:
            core.update(hotspots(source))
        active = set(core)
        # Helices are redesigned as complete, reversible units.
        for group in helices:
            if any(u in core for u in group):
                active.update(group)
        if width >= 1:
            for kind, up, group in loops:
                if any(u in core for u in group):
                    active.update(group)
        if width >= 2:
            expanded = set(active)
            for u in active:
                expanded.update(neighbours[u])
            active = expanded
        if width >= 3:
            active = set(mutable)
        return active & mutable_set

    def inverse_patches(source):
        nonlocal patch_seconds, patch_round
        patch_round += 1
        visit = patch_visits.get(source.seq, 0)
        patch_visits[source.seq] = visit + 1
        additions = []
        start = source
        widths = (0, 1, 2) if visit == 0 else (1, 2, 3)
        for attempt, width in enumerate(widths):
            if patch_seconds >= 110.0:
                break
            run.phase("topology-first inverse patches")
            active = patch_units(start, width)
            if not active:
                continue
            frozen = tuple(
                p for p in range(n)
                if p in locked or position_unit[p] not in active
            )
            allowance = min(
                110.0 - patch_seconds,
                0.7 + 0.0035 * n + (0.6 if width == 3 else 0.0)
            )
            if allowance <= 0.1:
                break
            begin = time.monotonic()
            answer = model.vienna185_inverse_fold(
                start.seq, target, max_seconds=allowance,
                locked=frozen, give_up=False, seed=rng.getrandbits(31)
            )
            patch_seconds += time.monotonic() - begin
            seq = answer.get("sequence")
            if not seq:
                continue
            # Do not quota-repair before the judge sees the structural design.
            raw = judge([seq])
            additions.extend(raw)
            if done:
                return additions
            if not raw:
                continue
            state = raw[0]
            if state.distance <= max(12, source.distance) and final_bad(state) <= 5:
                additions.extend(restore_rules(state))
                if done:
                    return additions
            if state.distance < start.distance or (
                state.distance == start.distance and state.gap < start.gap
            ):
                start = state
            if state.seq != source.seq:
                repaired = judge([repair(state.seq)])
                additions.extend(repaired)
                if done:
                    return additions
        return additions

    run.phase("unconstrained scaffold")
    pool = judge([seed_sequence()])
    if done or not mutable or not pool:
        return

    parameters = model.vienna185_params()
    stack_table = parameters.get("stack", {})
    tetraloops = list(parameters.get("tetraloops", {}).keys())
    fixed = "".join(locked.get(i, "N") for i in range(n))
    minimum = model.vienna185_min_energy_sequence(
        target, fixed=fixed if locked else None, k=1
    )
    pool = compact(pool + judge([repair(seq) for seq, energy in minimum]))
    if done:
        return

    inverse_seconds = 0.0

    def inverse_walk(start, allowance):
        nonlocal inverse_seconds
        begin = time.monotonic()
        answer = model.vienna185_inverse_fold(
            start.seq, target, max_seconds=allowance,
            locked=tuple(locked), give_up=True, seed=rng.getrandbits(31),
        )
        inverse_seconds += time.monotonic() - begin
        sequence = answer.get("sequence")
        return judge([repair(sequence)]) if sequence else []

    if not any(is_scaffold(s) for s in pool):
        pool = compact(
            pool + inverse_walk(
                min(pool, key=fitness), min(6.0, 1.0 + 0.012 * n)
            )
        )
        if done:
            return

    current = min(pool, key=fitness)
    walkers = [current, current]
    best_cost = fitness(current)
    stale = generation = level = 0
    level_start = run.folds_used()
    next_inverse = run.folds_used() + max(200, n)
    domain_seconds = 0.0
    next_domain = run.folds_used() + max(240, n)
    next_patch = run.folds_used() + max(480, n)
    home_pool = []
    excursion_number = 0
    excursion_deadline = thermal_end = 0
    final_start = next_excursion = None

    def domain_search(source, activate=None):
        nonlocal domain_seconds
        guard = activate
        if guard is None:
            candidates = [
                g for g in guards
                if g.context(source.seq) not in g.tables and g.compilations < 14
            ]
            if not candidates:
                return []
            guard = min(candidates, key=lambda g: g.compilations)
        begin = time.monotonic()
        run.phase("exact stability domains")
        guard.prepare(source.seq, model, rng)
        if not guard.active:
            guard.active = True
            guards.append(guard)
            add_reference(guard.deletion)
            run.log(
                "Activated reversible stability domain: %d variables, %d assignments"
                % (len(guard.core), guard.size)
            )
        domain_seconds += time.monotonic() - begin
        proposals = {}
        records = guard.sample_records(source.seq, rng, 180)
        records.sort(key=lambda item: item[1])
        for k, (pattern, margin, resources) in enumerate(records):
            seq = guard.apply(source.seq, pattern)
            for attempt in range(2):
                candidate = repair(seq, guard.core_set)
                if candidate != source.seq and candidate not in seen:
                    proposals[candidate] = (k % 24, len(guard.core))
        for attempt in range(10):
            candidate = repair(source.seq)
            if candidate not in seen:
                proposals[candidate] = (-1 - attempt, len(guard.core))
        if not proposals:
            return []
        ranked = rank_proposals(proposals, source)
        states = []
        for unused in range(2):
            if not ranked:
                break
            selected = select_batch(ranked, batch_size)
            states.extend(judge(selected))
            if done:
                return states
            chosen = set(selected)
            ranked = [entry for entry in ranked if entry[1] not in chosen]
        return states

    while run.folds_remaining() > 0:
        generation += 1
        used = run.folds_used()

        if exploring and (
            used >= excursion_deadline
            or (at_final_level() and used >= thermal_end)
        ):
            reached_final = at_final_level()
            cap, need_gu, need_au = final_cap, final_gu, final_au
            exploring = False
            run.phase("constrained polishing")
            additions = []
            if not reached_final:
                parents = compact(pool, 5)
                proposals = {}
                for k, source in enumerate(parents):
                    for attempt in range(4):
                        seq = repair(source.seq)
                        if seq not in seen:
                            proposals[seq] = (k, 2)
                if proposals:
                    anchor = min(parents, key=fitness)
                    additions = judge(select_batch(
                        rank_proposals(proposals, anchor), batch_size
                    ))
                    if done:
                        return
            pool = compact(pool + home_pool + additions)
            current = min(pool, key=fitness)
            walkers = [current, min(pool, key=topology_fitness)]
            best_cost = fitness(current)
            stale = 0
            final_start = run.folds_used()
            next_excursion = final_start + max(1400, 4 * n)
            level_start = final_start
            home_pool = []
            continue

        # Native distance optimization is most useful after the rule boundary has
        # been reached. Its temporary resource violations are resolved separately.
        if (
            at_final_level() and not exploring and used >= next_patch
            and stale >= 6 and patch_seconds < 110.0
        ):
            anchors = list(pool)
            if run.best is not None and run.best.seq in seen:
                anchors.append(seen[run.best.seq])
            anchors = list({s.seq: s for s in anchors}.values())
            close = [
                s for s in anchors
                if s.distance <= 32 and final_bad(s) <= 2
                and patch_visits.get(s.seq, 0) < 3
            ]
            if close:
                close.sort(key=lambda s: (
                    s.distance + 2.0 * s.gap + 4.0 * final_bad(s),
                    patch_visits.get(s.seq, 0), s.r.target_energy
                ))
                source = close[0]
                if patch_round % 4 == 3 and len(close) > 1:
                    source = close[min(2, len(close) - 1)]
                additions = inverse_patches(source)
                if done:
                    return
                if additions:
                    pool = compact(pool + additions)
                    current = min(pool, key=fitness)
                    walkers = [current, min(pool, key=topology_fitness)]
                    cost = fitness(current)
                    if cost < best_cost - 1e-8:
                        best_cost = cost
                        stale = 0
                run.phase("constrained polishing")
            next_patch = run.folds_used() + max(720, 2 * n)

        if at_final_level() and not exploring:
            if final_start is None:
                final_start = used
                next_excursion = used + max(1600, 4 * n)
            if (
                has_quotas and used >= next_excursion
                and (stale >= 18 or used - final_start >= max(2600, 7 * n))
            ):
                home_pool = compact(pool, 16)
                excursion_number += 1
                close = sorted(home_pool, key=topology_fitness)
                anchor = close[(excursion_number - 1) % min(4, len(close))]
                radius = (2, 4, 1, 6, 3, 8)[(excursion_number - 1) % 6]
                cap = min(pair_units, final_cap + radius)
                need_gu = max(
                    0, final_gu - (
                        1 + excursion_number % 3
                        if excursion_number % 2 == 0 else 0
                    )
                )
                need_au = max(
                    0, final_au - (1 if excursion_number % 3 == 0 else 0)
                )
                if at_final_level():
                    cap, need_gu, need_au = final_cap, final_gu, final_au
                    next_excursion = used + max(1600, 4 * n)
                    home_pool = []
                else:
                    exploring = True
                    run.phase("relaxed quota excursion")
                    run.log(
                        "Quota excursion %d: cap %d, GU floor %d, AU floor %d"
                        % (excursion_number, cap, need_gu, need_au)
                    )
                    additions = judge(relaxed_seeds(anchor, batch_size, radius))
                    if done:
                        return
                    pool = compact([anchor] + additions)
                    current = min(pool, key=fitness)
                    walkers = [current, min(pool, key=topology_fitness)]
                    best_cost = fitness(current)
                    stale = 0
                    level_start = run.folds_used()
                    thermal_end = level_start + max(240, n)
                    excursion_deadline = level_start + max(2400, 7 * n)
                    continue

        scaffolds = [s for s in pool if is_scaffold(s)]
        level_effort = run.folds_used() - level_start

        if available_guards and run.folds_used() >= next_domain:
            source = min(pool, key=fitness)
            obstructing = [
                available_guards[p] for p in source.r.missing
                if p in available_guards and not available_guards[p].active
            ]
            activate = None
            if obstructing and (source.gap < 7.0 or stale >= 14 or scaffolds):
                activate = min(obstructing, key=lambda g: g.size)
            refresh = (
                guards and stale >= 10 and generation % 16 == 0
                and domain_seconds < 360.0
            )
            if (activate is not None or refresh) and domain_seconds < 420.0:
                additions = domain_search(source, activate)
                if done:
                    return
                pool = compact(pool + additions)
                current = min(pool, key=fitness)
                walkers = [current, min(pool, key=topology_fitness)]
                best_cost = fitness(current)
                stale = min(stale, 12)
                next_domain = run.folds_used() + max(200, n // 2)
                run.phase(
                    "relaxed quota excursion" if exploring
                    else "constrained polishing" if at_final_level()
                    else "quota continuation" if level
                    else "unconstrained scaffold"
                )

        if exploring:
            step_effort = max(240, n)
        else:
            step_effort = (
                max(1200, 4 * n) if level == 0 else max(420, int(1.5 * n))
            )
        forced = not at_final_level() and level_effort >= step_effort
        may_tighten = not exploring or run.folds_used() >= thermal_end

        if not at_final_level() and may_tighten and (scaffolds or forced):
            if scaffolds:
                scaffold = choose_scaffold(
                    scaffolds, sample_rivals=(level % 3 == 0 or len(bank) < 4)
                )
                archive.extend(compact(scaffolds, 3))
                del archive[:-180]
                parents = [scaffold] + [
                    s for s in compact(scaffolds, 3) if s.seq != scaffold.seq
                ]
            else:
                scaffold = min(pool, key=fitness)
                parents = compact(pool, 3)
            advance_level(scaffold)
            level += 1
            run.phase(
                "return quota continuation" if exploring
                else "constrained polishing" if at_final_level()
                else "quota continuation"
            )
            if level % 8 == 0:
                run.log(
                    "Continuation level %d: cap %d, GU floor %d, AU floor %d"
                    % (level, cap, need_gu, need_au)
                )
            survivors = [s for s in pool if admissible(s)]
            proposals = frontier(parents)
            if proposals:
                remaining = rank_proposals(proposals, scaffold)
                for unused in range(3):
                    if not remaining or any(is_scaffold(s) for s in survivors):
                        break
                    selected = select_batch(remaining, batch_size)
                    survivors.extend(judge(selected))
                    if done:
                        return
                    chosen = set(selected)
                    remaining = [
                        entry for entry in remaining if entry[1] not in chosen
                    ]
            if not survivors:
                survivors = judge([repair(s.seq) for s in parents])
                if done:
                    return
            if not survivors:
                survivors = judge([seed_sequence()])
                if done or not survivors:
                    return
            pool = compact(survivors)
            current = min(pool, key=fitness)
            walkers = [current, min(pool, key=topology_fitness)]
            best_cost = fitness(current)
            stale = 0
            level_start = run.folds_used()
            if exploring:
                thermal_end = level_start + max(72, min(144, n // 3))
            continue

        if at_final_level() and not exploring:
            run.phase("constrained polishing")

        if (
            level == 0 and not scaffolds
            and run.folds_used() >= next_inverse and inverse_seconds < 16.0
        ):
            allowance = min(5.0, 16.0 - inverse_seconds)
            if allowance > 0.2:
                additions = inverse_walk(min(pool, key=fitness), allowance)
                if done:
                    return
                pool = compact(pool + additions)
                current = min(pool, key=fitness)
                walkers[0] = current
            next_inverse = run.folds_used() + max(600, 2 * n)

        if stale >= 32:
            restart_proposals = {}
            sources = archive[-24:] if archive else pool
            for attempt in range(34):
                source = rng.choice(sources)
                a = list(source.seq)
                if attempt % 3 == 0:
                    for u in rng.sample(
                        mutable, min(len(mutable), rng.randint(2, 7))
                    ):
                        write(a, u, rng.choice(domains[u]))
                seq = repair("".join(a))
                if seq not in seen:
                    restart_proposals[seq] = (attempt, 5)
            if restart_proposals:
                anchor = min(pool, key=fitness)
                additions = judge(select_batch(
                    rank_proposals(restart_proposals, anchor), batch_size
                ))
                if done:
                    return
                pool = compact(pool + additions)
                if additions:
                    current = min(additions, key=fitness)
                    walkers = [current, min(additions, key=topology_fitness)]
            stale = 12

        lane = 0
        if at_final_level() or exploring:
            lane = 1 if rng.random() < 0.34 else 0
            roll = rng.random()
            if roll < 0.43:
                source = min(pool, key=lambda s: lane_fitness(s, lane))
            elif roll < 0.65:
                candidates = sorted(pool, key=lambda s: lane_fitness(s, lane))
                source = rng.choice(candidates[:8])
            else:
                source = walkers[lane]
        else:
            roll = rng.random()
            if roll < 0.42:
                source = min(pool, key=fitness)
            elif roll < 0.60:
                source = rng.choice(pool[:8])
            else:
                source = current
        if source.gap < 2.0 and generation % 55 == 0 and source.defect is None:
            measure_robustness(source)

        proposals = propose(source, escaping=stale >= 10)
        if not proposals:
            for attempt in range(50):
                a = list(source.seq)
                for u in rng.sample(
                    mutable, min(len(mutable), rng.randint(3, 12))
                ):
                    write(a, u, rng.choice(domains[u]))
                seq = repair("".join(a))
                if seq not in seen:
                    proposals[seq] = (attempt, 6)
            if not proposals:
                seq = seed_sequence()
                if seq not in seen:
                    proposals[seq] = (-1, 10)
            if not proposals:
                return

        ranked = rank_proposals(proposals, source)
        selected = select_batch(
            ranked, int(min(batch_size, run.folds_remaining(), len(ranked)))
        )
        states = judge(selected)
        if done:
            return
        if not states:
            continue
        pool = compact(pool + states)
        candidate = min(states, key=lambda s: lane_fitness(s, lane))
        cost = lane_fitness(candidate, lane)
        ordinary_best = min(fitness(s) for s in states)
        if ordinary_best < best_cost - 1e-8:
            best_cost = ordinary_best
            stale = 0
        else:
            stale += 1
        temperature = 0.16 + min(1.5, 0.045 * stale)
        delta = cost - lane_fitness(source, lane)
        if delta <= 0 or rng.random() < math.exp(-min(80.0, delta / temperature)):
            accepted = candidate
        else:
            accepted = source
        if stale > 8 and rng.random() < 0.18:
            alternatives = [
                s for s in states
                if lane_fitness(s, lane)
                <= lane_fitness(accepted, lane) + temperature
            ]
            if alternatives:
                accepted = rng.choice(alternatives)
        walkers[lane] = accepted
        current = accepted