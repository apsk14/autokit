# APPROACH: Annealed canonical search supplies designs and competing folds. Near a correct fold,
# an exact discrete block optimizer factors target and competitor energies into Vienna loop terms.
# CP-SAT jointly chooses paired bases, loop bases, and quota donors, with hard sequence rules;
# new judge folds supply counterexamples for subsequent blocks.
# CHANGES: Added counterexample-guided loop-factor constraint programming for coordinated repairs.
# It can cross multi-mutation barriers without intermediate quota repair or intermediate folds.

import math
import itertools


CANONICAL = ("GC", "CG", "AU", "UA", "GU", "UG")
PAIR_KIND = {
    "GC": "GC", "CG": "GC", "AU": "AU",
    "UA": "AU", "GU": "GU", "UG": "GU",
}
COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G"}


def structure_pairs(structure):
    stack, pairs = [], []
    for i, c in enumerate(structure):
        if c == "(":
            stack.append(i)
        elif c == ")":
            pairs.append((stack.pop(), i))
    return pairs


def loop_fields(term):
    if isinstance(term, dict):
        return (
            term["kind"], term["closing"], term["inner"],
            term["energy"], term["positions"],
        )
    if hasattr(term, "kind"):
        return (
            term.kind, term.closing, term.inner,
            term.energy, term.positions,
        )
    return term


class Rival:
    def __init__(self, structure, clock):
        self.structure = structure
        self.pairs = structure_pairs(structure)
        self.cuts = {}
        self.last = clock
        self.count = 1

    def energy(self, seq, problem):
        bad = tuple(
            k for k, (i, j) in enumerate(self.pairs)
            if seq[i] + seq[j] not in PAIR_KIND
        )
        if not bad:
            structure = self.structure
        else:
            structure = self.cuts.get(bad)
            if structure is None:
                chars = list(self.structure)
                for k in bad:
                    i, j = self.pairs[k]
                    chars[i] = chars[j] = "."
                structure = "".join(chars)
                if len(self.cuts) > 384:
                    self.cuts.clear()
                self.cuts[bad] = structure
        if structure == problem.target:
            return None
        return problem.model.energy(seq, structure)


class LoopBlockOptimizer:
    """Exact local energy tables, hard rules, and counterexample constraints."""

    def __init__(self, problem):
        from ortools.sat.python import cp_model
        self.cp = cp_model
        self.p = problem
        self.schemas = {}
        self.values = {}
        self.calls = 0
        self.workers = max(1, min(8, problem.run.resources()["n_cores"]))

    def schema(self, structure):
        old = self.schemas.get(structure)
        if old is not None:
            return old
        p = self.p
        pairs = structure_pairs(structure)
        pt = [-1] * p.n
        reference = ["A"] * p.n
        for i, j in pairs:
            pt[i], pt[j] = j, i
            reference[i], reference[j] = "G", "C"
        reference = "".join(reference)
        terms = p.model.loop_energies(reference, structure)
        factors = {}
        for index, term in enumerate(terms):
            kind, closing, inner, energy, positions = loop_fields(term)
            positions = tuple(sorted(set(positions)))
            closing = None if closing is None else tuple(closing)
            signature = (
                kind, closing, positions,
                tuple((i, pt[i]) for i in positions),
            )
            position_set = set(positions)
            touching = [
                (i, j) for i, j in pairs
                if i in position_set or j in position_set
            ]
            factors[signature] = {
                "key": signature,
                "structure": structure,
                "index": index,
                "positions": positions,
                "position_set": position_set,
                "touching": touching,
                "reference": reference,
                "units": set(p.owner[i] for i in positions),
            }
        self.schemas[structure] = factors
        return factors

    def factor_value(self, factor, seq, replacements=None):
        p = self.p
        bases = []
        for pos in factor["positions"]:
            unit = p.owner[pos]
            if replacements is not None and unit in replacements:
                value = replacements[unit]
                bases.append(value[0] if p.units[unit][0] == pos else value[1])
            else:
                bases.append(seq[pos])
        bases = "".join(bases)
        key = (factor["key"], bases)
        cached = self.values.get(key)
        if cached is not None:
            return cached

        chars = list(factor["reference"])
        for pos, base in zip(factor["positions"], bases):
            chars[pos] = base
        local = factor["position_set"]
        for i, j in factor["touching"]:
            if chars[i] + chars[j] in PAIR_KIND:
                continue
            if i in local and j in local:
                self.values[key] = 100000
                return 100000
            if i in local:
                chars[j] = COMPLEMENT[chars[i]]
            elif j in local:
                chars[i] = COMPLEMENT[chars[j]]

        terms = p.model.loop_energies("".join(chars), factor["structure"])
        value = int(round(100.0 * loop_fields(terms[factor["index"]])[3]))
        self.values[key] = value
        return value

    def competitors(self, parent):
        p = self.p
        structures = [parent.structure]
        target_pairs = set(p.pairs)
        pool = {}
        for result in p.bank.values():
            if result.structure and result.structure != p.target:
                pool[result.structure] = result
        candidates = []
        for structure, result in pool.items():
            if structure == parent.structure:
                continue
            distance = len(set(structure_pairs(structure)) ^ target_pairs)
            if distance > max(24, parent.bp_distance + 12):
                continue
            energy = p.model.energy(parent.seq, structure)
            candidates.append((
                energy - parent.target_energy,
                distance,
                -p.rivals.get(structure, Rival(structure, 0)).last,
                structure,
            ))
        candidates.sort()
        for _, _, _, structure in candidates:
            structures.append(structure)
            if len(structures) >= 4:
                break
        return [s for s in structures if s and s != p.target]

    def choose_block(self, parent, all_factors):
        p = self.p
        self.calls += 1
        wrong = set()
        weights = {}
        for i, j in parent.wrong_pairs:
            for pos in (i, j):
                wrong.add(p.owner[pos])
                for q in range(max(0, pos - 2), min(p.n, pos + 3)):
                    unit = p.owner[q]
                    weights[unit] = weights.get(unit, 0.0) + (
                        16.0 if q == pos else 4.0
                    )

        target_map = self.schema(p.target)
        current_map = self.schema(parent.structure)
        different = set(target_map) ^ set(current_map)
        for key in different:
            factor = target_map.get(key, current_map.get(key))
            for pos in factor["positions"]:
                unit = p.owner[pos]
                weights[unit] = weights.get(unit, 0.0) + (
                    5.0 if len(p.units[unit]) == 1 else 1.5
                )
        for unit in p.mutable:
            weights[unit] = weights.get(unit, 0.0) + (
                1.3 if unit < p.n_pair_units else 0.12
            )

        def weighted_order(units):
            return sorted(
                units,
                key=lambda u: p.rng.random() ** (
                    1.0 / max(0.1, weights.get(u, 1.0))
                ),
                reverse=True,
            )

        core = weighted_order([u for u in wrong if u in p.mutable_set])
        rest = weighted_order([u for u in p.mutable if u not in wrong])
        if self.calls % 3 == 0:
            core = core[:max(1, len(core) // 2)]
            rest = weighted_order([u for u in p.mutable if u not in core])
        ordered = core + [u for u in rest if u not in core]

        selected = []
        domains = {}
        products = [1] * len(all_factors)
        unit_factors = {}
        for k, factor in enumerate(all_factors):
            for unit in factor["units"]:
                unit_factors.setdefault(unit, []).append(k)

        cap = 4096
        for unit in ordered:
            current = p.value(parent.seq, unit)
            alternatives = [v for v in p.domains[unit] if v != current]
            p.rng.shuffle(alternatives)
            if unit in wrong:
                domain = [current] + alternatives
            elif len(p.units[unit]) == 1:
                domain = [current] + alternatives
            else:
                # Keep category exchanges available even in narrow blocks.
                domain = [current]
                for category in p.rng.sample(["GC", "GU", "AU"], 3):
                    options = [
                        v for v in alternatives if PAIR_KIND[v] == category
                    ]
                    if options:
                        domain.append(options[0])
                reverse = current[::-1]
                if (
                    self.calls % 2 == 0
                    and reverse in p.domains[unit]
                    and reverse not in domain
                ):
                    domain.append(reverse)
                domain = list(dict.fromkeys(domain))
            if len(domain) < 2:
                continue
            affected = unit_factors.get(unit, ())
            feasible = all(products[k] * len(domain) <= cap for k in affected)
            if not feasible:
                if unit in wrong:
                    domain = [current] + alternatives[:2]
                    feasible = all(
                        products[k] * len(domain) <= cap for k in affected
                    )
                if not feasible:
                    continue
            domains[unit] = domain
            selected.append(unit)
            for k in affected:
                products[k] *= len(domain)
            if len(selected) >= 22:
                break
        return selected, domains

    def optimize(self, parent):
        p = self.p
        cp = self.cp
        competitors = self.competitors(parent)
        if not competitors:
            return []
        target_map = self.schema(p.target)
        rival_maps = [self.schema(s) for s in competitors]

        # Shared loop functions cancel before any table is constructed.
        differences = []
        needed = dict(target_map)
        for rival_map in rival_maps:
            positive = [k for k in target_map if k not in rival_map]
            negative = [k for k in rival_map if k not in target_map]
            differences.append((positive, negative))
            for key in negative:
                needed[key] = rival_map[key]
        all_factors = list(needed.values())
        selected, domains = self.choose_block(parent, all_factors)
        if not selected:
            return []

        problem = cp.CpModel()
        variables = {}
        changed = {}
        for unit in selected:
            variables[unit] = problem.NewIntVar(
                0, len(domains[unit]) - 1, "u%d" % unit
            )
            changed[unit] = problem.NewBoolVar("c%d" % unit)
            problem.Add(variables[unit] == 0).OnlyEnforceIf(changed[unit].Not())
            problem.Add(variables[unit] != 0).OnlyEnforceIf(changed[unit])
            problem.AddHint(variables[unit], 0)
        problem.Add(sum(changed.values()) >= 1)
        problem.Add(sum(changed.values()) <= min(
            len(selected), 12 if self.calls % 4 == 0 else 8
        ))

        if p.rules is not None:
            category_vars = {"GC": [], "GU": [], "AU": []}
            fixed_counts = {"GC": 0, "GU": 0, "AU": 0}
            for unit in range(p.n_pair_units):
                if unit not in variables:
                    fixed_counts[PAIR_KIND[p.value(parent.seq, unit)]] += 1
                    continue
                for category in ("GC", "GU", "AU"):
                    indicator = problem.NewBoolVar(
                        "%s%d" % (category, unit)
                    )
                    problem.AddElement(
                        variables[unit],
                        [int(PAIR_KIND[v] == category) for v in domains[unit]],
                        indicator,
                    )
                    category_vars[category].append(indicator)
            if p.max_gc is not None:
                problem.Add(
                    sum(category_vars["GC"]) + fixed_counts["GC"] <= p.max_gc
                )
            for category in ("GU", "AU"):
                problem.Add(
                    sum(category_vars[category]) + fixed_counts[category]
                    >= p.minimum[category]
                )

            base_indicators = {}
            for base, limit in p.rules.max_consecutive.items():
                for start in range(p.n - limit + 1):
                    constants = 0
                    terms = []
                    for pos in range(start, start + limit):
                        unit = p.owner[pos]
                        if unit not in variables:
                            constants += int(parent.seq[pos] == base)
                            continue
                        key = (pos, base)
                        indicator = base_indicators.get(key)
                        if indicator is None:
                            offset = 0 if p.units[unit][0] == pos else 1
                            indicator = problem.NewBoolVar(
                                "b%d%s" % (pos, base)
                            )
                            problem.AddElement(
                                variables[unit],
                                [
                                    int(value[offset] == base)
                                    for value in domains[unit]
                                ],
                                indicator,
                            )
                            base_indicators[key] = indicator
                        terms.append(indicator)
                    if terms or constants >= limit:
                        problem.Add(sum(terms) + constants < limit)

        expressions = {}
        for number, (key, factor) in enumerate(needed.items()):
            scope = [u for u in selected if u in factor["units"]]
            if not scope:
                expressions[key] = self.factor_value(factor, parent.seq)
                continue
            rows = []
            for choices in itertools.product(
                *(range(len(domains[u])) for u in scope)
            ):
                replacements = {
                    u: domains[u][choice]
                    for u, choice in zip(scope, choices)
                }
                value = self.factor_value(factor, parent.seq, replacements)
                rows.append(tuple(choices) + (value,))
            low = min(row[-1] for row in rows)
            high = max(row[-1] for row in rows)
            if low == high:
                expressions[key] = low
            else:
                energy = problem.NewIntVar(low, high, "e%d" % number)
                problem.AddAllowedAssignments(
                    [variables[u] for u in scope] + [energy], rows
                )
                expressions[key] = energy

        worst = problem.NewIntVar(-25, 200000, "margin")
        for positive, negative in differences:
            expression = (
                sum(expressions[key] for key in positive)
                - sum(expressions[key] for key in negative)
            )
            problem.Add(worst >= expression)

        target_energy = sum(expressions[key] for key in target_map)
        problem.Minimize(
            10000 * worst + 30 * sum(changed.values()) + target_energy
        )

        solver = cp.CpSolver()
        solver.parameters.num_search_workers = self.workers
        solver.parameters.random_seed = p.rng.randrange(1, 2147483647)
        solver.parameters.max_time_in_seconds = 0.8
        answers = []
        for repeat in range(3):
            status = solver.Solve(problem)
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                break
            choices = [solver.Value(variables[u]) for u in selected]
            chars = list(parent.seq)
            for unit, choice in zip(selected, choices):
                p.assign(chars, unit, domains[unit][choice])
            seq = "".join(chars)
            if seq not in p.seen and seq not in answers:
                answers.append(seq)
            problem.AddForbiddenAssignments(
                [variables[u] for u in selected], [choices]
            )
            solver.parameters.max_time_in_seconds = 0.35

        if len(self.values) > 250000:
            self.values.clear()
        if len(self.schemas) > 120:
            self.schemas = {
                s: self.schemas[s]
                for s in [p.target] + competitors
                if s in self.schemas
            }
        return answers


class Designer:
    def __init__(self, target, model, run, rng):
        self.target, self.model, self.run, self.rng = target, model, run, rng
        self.n = len(target)
        self.pt = model.pt
        self.pairs = list(model.pairs)
        self.locked = dict(model.locked)
        self.rules = model.rules
        self.units, self.domains = [], []
        self.owner = [-1] * self.n
        self.pair_unit = {}
        for i, j in self.pairs:
            index = len(self.units)
            self.units.append((i, j))
            self.pair_unit[(i, j)] = index
            self.owner[i] = self.owner[j] = index
            self.domains.append(tuple(
                pair for pair in CANONICAL
                if (i not in self.locked or pair[0] == self.locked[i])
                and (j not in self.locked or pair[1] == self.locked[j])
            ))
        self.n_pair_units = len(self.units)
        for i in range(self.n):
            if self.pt[i] < 0:
                index = len(self.units)
                self.units.append((i,))
                self.owner[i] = index
                self.domains.append(
                    (self.locked[i],) if i in self.locked else tuple("ACGU")
                )
        self.mutable = [
            k for k, domain in enumerate(self.domains) if len(domain) > 1
        ]
        self.mutable_set = set(self.mutable)
        self.impossible = any(not domain for domain in self.domains)

        self.helices, self.helix_of = [], {}
        for i, j in self.pairs:
            if i > 0 and self.pt[i - 1] == j + 1:
                continue
            helix = []
            a, b = i, j
            while a < b and self.pt[a] == b:
                helix.append(self.pair_unit[(a, b)])
                a += 1
                b -= 1
            h = len(self.helices)
            self.helices.append(helix)
            for index in helix:
                self.helix_of[index] = h

        self.loops, self.loop_of = [], {}
        for element in model.elements:
            if element["kind"] == "helix":
                continue
            positions = list(element["unpaired"])
            units = set(self.owner[pos] for pos in positions)
            for i, j in element["pairs"]:
                units.add(self.owner[i])
            loop = {
                "kind": element["kind"],
                "positions": positions,
                "units": list(units),
            }
            index = len(self.loops)
            self.loops.append(loop)
            for unit in units:
                self.loop_of.setdefault(unit, []).append(index)

        self.batch_size = max(2, min(8, run.resources()["fold_workers"]))
        self.seen, self.bank, self.rivals = set(), {}, {}
        self.clock = 0
        self.inverse_calls, self.next_inverse = 0, 120
        self.block_optimizer = None
        self.next_block = 0

        if self.rules is None:
            self.minimum = {"GU": 0, "AU": 0}
            self.max_gc = None
        else:
            self.minimum = {
                "GU": self.rules.min_gu_pairs or 0,
                "AU": self.rules.min_au_pairs or 0,
            }
            self.max_gc = self.rules.max_gc_pairs

    def assign(self, chars, index, value):
        for position, base in zip(self.units[index], value):
            chars[position] = base

    def value(self, seq, index):
        return "".join(seq[pos] for pos in self.units[index])

    def random_value(self, index, gc_bias=0.72):
        domain = self.domains[index]
        if len(domain) == 1:
            return domain[0]
        if index < self.n_pair_units:
            weights = []
            for pair in domain:
                kind = PAIR_KIND[pair]
                if kind == "GC":
                    weights.append(gc_bias)
                elif kind == "AU":
                    weights.append((1.0 - gc_bias) * 0.8)
                else:
                    weights.append((1.0 - gc_bias) * 0.2)
            return self.rng.choices(domain, weights=weights, k=1)[0]
        return self.rng.choices(domain, weights=[
            {"A": 12.0, "C": 0.5, "G": 1.0, "U": 1.0}[base]
            for base in domain
        ], k=1)[0]

    def normalize(self, seq):
        chars = list(seq)
        for index, domain in enumerate(self.domains):
            if self.value(chars, index) not in domain:
                self.assign(chars, index, self.random_value(index))
        return self.repair("".join(chars))

    def repair(self, seq):
        if self.rules is None or self.rules.shortfall(seq) == 0:
            return seq
        chars = list(seq)
        labels = [
            PAIR_KIND[self.value(chars, k)]
            for k in range(self.n_pair_units)
        ]
        counts = {kind: labels.count(kind) for kind in ("GC", "GU", "AU")}

        def change_category(wanted, only_gc=False):
            options = []
            for index in range(self.n_pair_units):
                old = labels[index]
                if old == wanted or (only_gc and old != "GC"):
                    continue
                if old in self.minimum and counts[old] <= self.minimum[old]:
                    continue
                current = self.value(chars, index)
                for pair in self.domains[index]:
                    if PAIR_KIND[pair] == wanted:
                        cost = sum(a != b for a, b in zip(current, pair))
                        flexibility = len(set(
                            PAIR_KIND[value] for value in self.domains[index]
                        ))
                        options.append((
                            cost + 0.15 * flexibility + self.rng.random() * 0.5,
                            index, pair,
                        ))
            if not options:
                return False
            _, index, pair = min(options)
            counts[labels[index]] -= 1
            labels[index] = wanted
            counts[wanted] += 1
            self.assign(chars, index, pair)
            return True

        for repeat in range(2):
            for wanted in ("GU", "AU"):
                attempts = 0
                while counts[wanted] < self.minimum[wanted]:
                    if not change_category(wanted):
                        break
                    attempts += 1
                    if attempts > self.n_pair_units:
                        break
            if self.max_gc is not None:
                attempts = 0
                while counts["GC"] > self.max_gc:
                    order = ["AU", "GU"]
                    self.rng.shuffle(order)
                    if not any(change_category(kind, True) for kind in order):
                        break
                    attempts += 1
                    if attempts > self.n_pair_units:
                        break

        seq = "".join(chars)
        limits = self.rules.max_consecutive
        if not limits:
            return seq
        best_seq = seq
        best_shortfall = self.rules.shortfall(seq)
        for step in range(18):
            if best_shortfall == 0:
                return best_seq
            offending = []
            start = 0
            while start < self.n:
                end = start + 1
                while end < self.n and chars[end] == chars[start]:
                    end += 1
                limit = limits.get(chars[start])
                if limit is not None and end - start >= limit:
                    offending.extend(range(start, end))
                start = end
            choices = list(set(
                self.owner[pos] for pos in offending
                if self.owner[pos] in self.mutable_set
            ))
            if not choices:
                break
            self.rng.shuffle(choices)
            trials = []
            for index in choices[:8]:
                original = self.value(chars, index)
                for value in self.domains[index]:
                    if value == original:
                        continue
                    self.assign(chars, index, value)
                    candidate = "".join(chars)
                    trials.append((
                        self.rules.shortfall(candidate),
                        self.rng.random(), candidate,
                    ))
                self.assign(chars, index, original)
            if not trials:
                break
            penalty, _, candidate = min(trials)
            if penalty > self.rules.shortfall("".join(chars)):
                break
            chars = list(candidate)
            if penalty < best_shortfall:
                best_shortfall, best_seq = penalty, candidate
        return best_seq

    def seed(self, variant=0):
        chars = ["A"] * self.n
        bias = (0.85, 0.65, 0.5)[variant % 3]
        for index in range(len(self.units)):
            self.assign(chars, index, self.random_value(index, bias))
        for loop in self.loops:
            positions = sorted(loop["positions"])
            if loop["kind"] != "hairpin":
                continue
            if len(positions) == 4:
                motif = self.rng.choice(
                    ("GAAA", "GAAA", "GAGA", "UUCG", "GCAA")
                )
            elif len(positions) == 3:
                motif = "AAA"
            else:
                motif = "G" + "A" * max(0, len(positions) - 1)
            for pos, base in zip(positions, motif):
                if base in self.domains[self.owner[pos]]:
                    chars[pos] = base
        for pos, base in self.locked.items():
            chars[pos] = base
        return self.repair("".join(chars))

    @staticmethod
    def objective(result, coefficient=0.25):
        return result.gap + coefficient * result.bp_distance

    def remember(self, results):
        for result in results:
            self.seen.add(result.seq)
            self.bank[result.seq] = result
            self.clock += 1
            if result.structure and result.structure != self.target:
                rival = self.rivals.get(result.structure)
                if rival is None:
                    self.rivals[result.structure] = Rival(
                        result.structure, self.clock
                    )
                else:
                    rival.last = self.clock
                    rival.count += 1
        if len(self.rivals) > 40:
            keep = sorted(
                self.rivals.values(),
                key=lambda r: r.last + min(12, r.count) * 3,
                reverse=True,
            )[:30]
            self.rivals = {r.structure: r for r in keep}
        if len(self.bank) > 55:
            values = list(self.bank.values())
            keep = {}
            for coefficient in (0.12, 0.35, 0.9):
                for result in sorted(
                    values, key=lambda r: self.objective(r, coefficient)
                )[:12]:
                    keep[result.seq] = result
            for result in sorted(
                values, key=lambda r: (r.gap, r.bp_distance)
            )[:5]:
                keep[result.seq] = result
            self.bank = keep

    def evaluate(self, seq):
        result = self.model.evaluate(seq)
        self.remember([result])
        return result

    def focus(self, result, broad=False):
        weights = {}

        def add(index, weight):
            if index in self.mutable_set:
                weights[index] = weights.get(index, 0.0) + weight

        for i, j in result.wrong_pairs:
            for pos in (i, j):
                add(self.owner[pos], 5.0)
                for q in (pos - 1, pos + 1):
                    if 0 <= q < self.n:
                        add(self.owner[q], 1.5)
        for index in list(weights):
            if index in self.helix_of:
                for other in self.helices[self.helix_of[index]]:
                    add(other, 0.7)
            for loop_index in self.loop_of.get(index, ()):
                for other in self.loops[loop_index]["units"]:
                    add(other, 0.65)
        for index in self.mutable:
            add(index, 0.8 if broad else 0.10)
        limit = 50 if self.n < 180 else 38
        if broad:
            limit += 15
        ranked = sorted(
            weights,
            key=lambda k: self.rng.random() ** (1.0 / weights[k]),
            reverse=True,
        )
        return ranked[:limit]

    def opponents(self, result):
        current = self.rivals.get(result.structure)
        pool = sorted(
            self.rivals.values(), key=lambda r: r.last, reverse=True
        )[:14]
        frequent = sorted(
            self.rivals.values(), key=lambda r: r.count, reverse=True
        )[:3]
        for rival in frequent:
            if rival not in pool:
                pool.append(rival)
        et = self.model.energy(result.seq)
        ranked = []
        for rival in pool:
            energy = rival.energy(result.seq, self)
            if energy is not None:
                ranked.append((et - energy, rival.last, rival))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = [current] if current is not None else []
        for _, _, rival in ranked:
            if rival not in chosen:
                chosen.append(rival)
            if len(chosen) >= 4:
                break
        return chosen

    def neighborhood(self, result, focus):
        parent = result.seq
        candidates = set()

        def add(chars):
            seq = self.repair("".join(chars))
            if seq != parent and seq not in self.seen:
                candidates.add(seq)

        chars = list(parent)
        for index in focus:
            original = self.value(chars, index)
            for value in self.domains[index]:
                if value != original:
                    self.assign(chars, index, value)
                    add(chars)
            self.assign(chars, index, original)

        if focus:
            for repeat in range(24):
                chars = list(parent)
                count = self.rng.choices(
                    (2, 3, 4, 7), weights=(6, 4, 2, 1), k=1
                )[0]
                for index in self.rng.sample(focus, min(count, len(focus))):
                    alternatives = [
                        value for value in self.domains[index]
                        if value != self.value(chars, index)
                    ]
                    if alternatives:
                        self.assign(chars, index, self.rng.choice(alternatives))
                add(chars)

        relevant_helices = list(set(
            self.helix_of[k] for k in focus if k in self.helix_of
        ))
        self.rng.shuffle(relevant_helices)
        for h in relevant_helices[:7]:
            helix = self.helices[h]
            for mode in range(2):
                chars = list(parent)
                for index in helix:
                    if mode == 0:
                        value = self.value(chars, index)[::-1]
                        if value not in self.domains[index]:
                            continue
                    else:
                        value = self.random_value(index, 0.75)
                    self.assign(chars, index, value)
                add(chars)

        relevant_loops = list(set(
            loop for k in focus for loop in self.loop_of.get(k, ())
        ))
        self.rng.shuffle(relevant_loops)
        for loop_index in relevant_loops[:8]:
            loop = self.loops[loop_index]
            positions = sorted(loop["positions"])
            if not positions:
                continue
            if loop["kind"] == "hairpin" and len(positions) == 4:
                motifs = ["GAAA", "UUCG", "GAGA", "GCAA", "CUUG", "UACG"]
                self.rng.shuffle(motifs)
                motifs = motifs[:3]
            elif len(positions) == 3 and loop["kind"] == "hairpin":
                motifs = ["AAA", "GAA", "UUU"]
            else:
                motifs = [
                    "A" * len(positions),
                    "G" + "A" * max(0, len(positions) - 1),
                ]
            for motif in motifs:
                chars = list(parent)
                for pos, base in zip(positions, motif):
                    if base in self.domains[self.owner[pos]]:
                        chars[pos] = base
                add(chars)

        if len(self.bank) > 1 and self.pairs:
            donors = list(self.bank.values())
            for repeat in range(4):
                donor = self.rng.choice(donors).seq
                i, j = self.rng.choice(self.pairs)
                if j - i < self.n * 0.8:
                    add(list(parent[:i] + donor[i:j + 1] + parent[j + 1:]))
        return list(candidates)

    def ranked_batch(self, parent, focus, candidates):
        rivals = self.opponents(parent)
        cache = {}

        def surrogate(seq):
            cached = cache.get(seq)
            if cached is not None:
                return cached
            et = self.model.energy(seq)
            margin = et
            for rival in rivals:
                energy = rival.energy(seq, self)
                if energy is not None:
                    margin = max(margin, et - energy)
            penalty = self.rules.shortfall(seq) if self.rules is not None else 0
            value = max(-1.0, margin) + 0.012 * et + 1.5 * penalty
            cache[seq] = value
            return value

        ranked = sorted((surrogate(seq), seq) for seq in candidates)
        if not ranked:
            return []
        current, current_value = ranked[0][1], ranked[0][0]
        best_seq, best_value = current, current_value
        for step in range(30):
            chars = list(current)
            count = 2 if self.rng.random() < 0.18 else 1
            for repeat in range(count):
                source = focus if focus and self.rng.random() < 0.85 else self.mutable
                if not source:
                    continue
                index = self.rng.choice(source)
                original = self.value(chars, index)
                alternatives = [
                    value for value in self.domains[index] if value != original
                ]
                if alternatives:
                    self.assign(chars, index, self.rng.choice(alternatives))
            seq = self.repair("".join(chars))
            value = surrogate(seq)
            if value <= current_value or self.rng.random() < math.exp(
                min(0.0, (current_value - value) / 0.12)
            ):
                current, current_value = seq, value
            if seq not in self.seen and value < best_value - 1e-8:
                best_seq, best_value = seq, value
        if best_seq not in self.seen:
            ranked.append((best_value, best_seq))
            ranked = sorted(set(ranked))

        count = min(
            self.batch_size, max(1, self.run.folds_remaining()), len(ranked)
        )
        head = ranked[:min(55, len(ranked))]
        signatures = {
            seq: frozenset(
                self.owner[pos] for pos in range(self.n)
                if seq[pos] != parent.seq[pos]
            )
            for _, seq in head
        }
        selected, selected_set, previous_signatures = [], set(), []
        exploit = count - (1 if count >= 4 else 0)
        for repeat in range(exploit):
            options = []
            for score, seq in head:
                if seq in selected_set:
                    continue
                signature = signatures[seq]
                overlap = 0.0
                for previous in previous_signatures:
                    union = len(signature | previous)
                    if union:
                        overlap = max(
                            overlap, len(signature & previous) / union
                        )
                options.append((score + 0.13 * overlap, score, seq))
            if not options:
                break
            _, _, seq = min(options)
            selected.append(seq)
            selected_set.add(seq)
            previous_signatures.append(signatures[seq])
        while len(selected) < count:
            pool = [
                seq for _, seq in ranked[:min(65, len(ranked))]
                if seq not in selected_set
            ]
            if not pool:
                pool = [seq for _, seq in ranked if seq not in selected_set]
            if not pool:
                break
            seq = self.rng.choice(pool)
            selected.append(seq)
            selected_set.add(seq)
        return selected

    def inverse(self, result, initial=False):
        self.run.phase("bounded inverse walk")
        region = None
        if not initial and self.n > 150 and result.wrong_pairs:
            wrong_positions = [pos for pair in result.wrong_pairs for pos in pair]
            suitable = []
            for i, j in self.pairs:
                if j - i < 10 or j - i > 190:
                    continue
                covered = sum(i <= pos <= j for pos in wrong_positions)
                if covered >= 0.65 * len(wrong_positions):
                    suitable.append((j - i, i, j))
            if suitable:
                _, i, j = min(suitable)
                region = (i, j)
        seconds = 0.65 if self.n <= 120 else 1.1
        if region is not None:
            seconds = 0.65
        answer = self.model.vienna185_inverse_fold(
            result.seq, self.target, max_seconds=seconds, region=region,
            locked=tuple(self.locked),
            seed=self.rng.randrange(1, 2147483647),
        )
        self.inverse_calls += 1
        return self.evaluate(self.normalize(answer["sequence"]))

    def kick(self, result, coefficient, stall):
        self.run.phase("escape and recombination")
        if self.rng.random() < 0.16:
            seq = self.seed(self.rng.randrange(3))
        else:
            values = sorted(
                self.bank.values(),
                key=lambda r: self.objective(r, coefficient),
            )
            base = self.rng.choice(values[:min(9, len(values))])
            chars = list(base.seq)
            focus = self.focus(base, broad=True) or self.mutable
            if focus:
                count = self.rng.randint(2, min(9, len(focus)) + 1)
                for index in self.rng.sample(focus, min(count, len(focus))):
                    choices = [
                        value for value in self.domains[index]
                        if value != self.value(chars, index)
                    ]
                    if choices:
                        self.assign(chars, index, self.rng.choice(choices))
            seq = self.repair("".join(chars))
        if seq in self.seen:
            for repeat in range(16):
                alternative = self.seed(self.rng.randrange(3))
                if alternative not in self.seen:
                    seq = alternative
                    break
        return self.evaluate(seq)

    def exact_blocks(self, walkers):
        eligible = [
            result for result in self.bank.values()
            if result.valid and result.structure != self.target
            and result.gap <= 5.0 and result.bp_distance <= 16
        ]
        if not eligible:
            self.next_block = self.run.folds_used() + 48
            return False
        self.run.phase("exact loop-factor blocks")
        if self.block_optimizer is None:
            self.block_optimizer = LoopBlockOptimizer(self)
        ordered = sorted(
            eligible, key=lambda r: self.objective(r, 0.55)
        )
        if len(ordered) > 1 and self.rng.random() < 0.25:
            parent = self.rng.choice(ordered[:min(4, len(ordered))])
        else:
            parent = ordered[0]
        batch = self.block_optimizer.optimize(parent)
        self.next_block = self.run.folds_used() + 160
        if not batch:
            return False
        batch = batch[:max(1, self.run.folds_remaining())]
        results = self.model.evaluate_many(batch)
        self.remember(results)
        if any(result.solved for result in results):
            return True
        for lane in walkers:
            coefficient = lane["coefficient"]
            best = min(results, key=lambda r: self.objective(r, coefficient))
            value = self.objective(best, coefficient)
            if value < self.objective(lane["current"], coefficient):
                lane["current"] = best
                lane["best"] = min(lane["best"], value)
                lane["stall"] = 0
        return False

    def search(self):
        self.run.phase("canonical seed")
        if self.impossible:
            return
        first = self.evaluate(self.seed())
        if first.solved or not self.mutable:
            return
        if self.n <= 100:
            result = self.inverse(first, initial=True)
            if result.solved:
                return

        self.run.phase("target-energy seed")
        fixed = ["N"] * self.n
        for pos, base in self.locked.items():
            fixed[pos] = base
        for i, j in self.pairs:
            if self.rng.random() < 0.28:
                fixed[i], fixed[j] = first.seq[i], first.seq[j]
        seeds = self.model.vienna185_min_energy_sequence(
            self.target, fixed="".join(fixed), k=1
        )
        if seeds:
            result = self.evaluate(self.normalize(seeds[0][0]))
            if result.solved:
                return
        if self.inverse_calls == 0:
            best = min(self.bank.values(), key=lambda r: self.objective(r, 0.3))
            if self.inverse(best, initial=True).solved:
                return

        walkers = []
        for coefficient in (0.16, 0.4, 0.85):
            current = min(
                self.bank.values(),
                key=lambda r: self.objective(r, coefficient),
            )
            walkers.append({
                "current": current,
                "coefficient": coefficient,
                "best": self.objective(current, coefficient),
                "stall": 0,
            })
        generation, empty_rounds = 0, 0
        while True:
            if self.run.folds_used() >= self.next_block:
                if self.exact_blocks(walkers):
                    return

            lane = walkers[generation % len(walkers)]
            generation += 1
            current = lane["current"]
            coefficient = lane["coefficient"]
            if (
                self.inverse_calls < 5
                and self.run.folds_used() >= self.next_inverse
            ):
                best = min(
                    self.bank.values(),
                    key=lambda r: self.objective(r, coefficient),
                )
                result = self.inverse(best)
                self.next_inverse = (
                    self.run.folds_used() + 140 + 90 * self.inverse_calls
                )
                if result.solved:
                    return
                if self.objective(result, coefficient) < self.objective(
                    current, coefficient
                ):
                    current = result
                    lane["current"] = current

            if lane["stall"] >= 18:
                result = self.kick(current, coefficient, lane["stall"])
                if result.solved:
                    return
                lane["current"] = result
                lane["best"] = self.objective(result, coefficient)
                lane["stall"] = 0
                continue

            self.run.phase("contrastive mutation search")
            focus = self.focus(
                current, broad=(lane["stall"] > 7 or generation % 11 == 0)
            )
            candidates = self.neighborhood(current, focus)
            if not candidates:
                empty_rounds += 1
                result = self.kick(current, coefficient, lane["stall"])
                if result.solved:
                    return
                lane["current"] = result
                lane["stall"] += 3
                if empty_rounds > 25:
                    space = 1
                    for domain in self.domains:
                        space *= len(domain)
                        if space > len(self.seen):
                            break
                    if space <= len(self.seen):
                        return
                continue
            empty_rounds = 0

            batch = self.ranked_batch(current, focus, candidates)
            if not batch:
                lane["stall"] += 3
                continue
            results = self.model.evaluate_many(batch)
            self.remember(results)
            if any(result.solved for result in results):
                return

            ordered = sorted(
                results, key=lambda r: self.objective(r, coefficient)
            )
            candidate = ordered[0]
            candidate_value = self.objective(candidate, coefficient)
            current_value = self.objective(current, coefficient)
            close = [
                result for result in ordered
                if self.objective(result, coefficient) <= candidate_value + 0.12
            ]
            if len(close) > 1 and self.rng.random() < 0.3:
                candidate = self.rng.choice(close)
                candidate_value = self.objective(candidate, coefficient)
            temperature = (
                0.12 + min(1.8, lane["stall"] * 0.11)
                + (0.15 if coefficient > 0.5 else 0.0)
            )
            if candidate_value <= current_value or self.rng.random() < math.exp(
                min(0.0, (current_value - candidate_value) / temperature)
            ):
                lane["current"] = candidate
            if candidate_value < lane["best"] - 1e-7:
                lane["best"] = candidate_value
                lane["stall"] = 0
            else:
                lane["stall"] += 1


def design(target: str, model, run, rng) -> None:
    Designer(target, model, run, rng).search()