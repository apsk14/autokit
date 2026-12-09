"""Evaluator: folds candidates for one puzzle, scores them, and writes LLM-readable reports."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from core import _vienna
from core.candidate import BASES, Candidate, EditError
from core.structure import (CANONICAL, base_pairs, bp_distance, can_pair, elements, pair_diff, pair_table,
                            ranges, stacks)


@dataclass(frozen=True)
class Evaluation:
    """What Evaluator stores on each candidate. Enough to rebuild the report and diffs."""
    structure: str             # MFE structure
    mfe: float                 # kcal/mol
    target_energy: float       # energy of seq folded into the target (>= mfe)
    bp_distance: int           # base pairs differing between MFE and target
    solved: bool               # MFE structure == target
    score: float               # the core metric (see Evaluator)
    # Partition function results, None if Evaluator(ensemble=False)
    target_probability: float | None = None  # Boltzmann probability of the target
    ensemble_defect: float | None = None     # expected # of nt paired differently from target
    diversity: float | None = None           # expected bp distance between ensemble structures
    p_correct: np.ndarray | None = field(default=None, repr=False)  # per position P(as in target)
    # Target pairs whose two bases can't pair (not A-U, G-C or G-U). Such a design can never be
    # solved, and Vienna's energy for the target structure is then meaningless (often below the
    # MFE), so scores that use target_energy treat it as invalid.
    unpairable: int = 0


def _compute(seq, target, ensemble):
    """Everything Evaluation needs except the score. Runs in worker processes."""
    structure, mfe = _vienna.fold(seq)
    pt = pair_table(target)
    out = dict(structure=structure, mfe=mfe, target_energy=_vienna.energy(seq, target),
               bp_distance=bp_distance(structure, target), solved=structure == target,
               unpairable=sum(1 for i, j in enumerate(pt) if i < j and not can_pair(seq[i], seq[j])))
    if ensemble:
        ens = _vienna.partition(seq)
        p_unpaired = 1 - ens.bpp.sum(axis=1)
        p_correct = np.array([p_unpaired[i] if j < 0 else ens.bpp[i, j]
                              for i, j in enumerate(pair_table(target))], dtype=np.float32)
        out.update(target_probability=_vienna.probability(seq, target, ens.energy),
                   ensemble_defect=float(len(seq) - p_correct.sum()),
                   diversity=ens.diversity, p_correct=p_correct)
    return out


def bp_plus_ed_metric(ev):
    """Core metric: bp distance + ensemble defect / n. Lower is better; < 1 means solved.

    ensemble_defect / n is below 1, so it only breaks ties between candidates with the same
    bp distance. Falls back to plain bp distance when Evaluator(ensemble=False).
    """
    if ev.ensemble_defect is None:
        return ev.bp_distance
    return ev.bp_distance + ev.ensemble_defect / len(ev.structure)


bp_plus_ed_metric.description = ("bp distance to the target + ensemble defect / length; "
                                 "lower is better, below 1 = solved")
bp_plus_ed_metric.breakdown = lambda ev: (
    None if ev.ensemble_defect is None else
    f"bp distance {ev.bp_distance} + ensemble defect {ev.ensemble_defect:.1f} / "
    f"{len(ev.structure)} = {ev.ensemble_defect / len(ev.structure):.3f}")


def gap_metric(ev):
    """Energy gap: how far the target structure is above the MFE, in kcal/mol (same energy
    model as the MFE fold). Ties are broken by bp distance (bp * 1e-5 stays below Vienna's
    0.01 kcal resolution). Gap 0 is necessary but not sufficient for solved: another structure
    can tie with the target; solved is always MFE structure == target. A design with an
    unpairable target pair scores 1000 + (number of such pairs): its target energy is
    meaningless, and it must never rank above a valid design."""
    if ev.unpairable:
        return 1000.0 + ev.unpairable + ev.bp_distance * 1e-5
    return round(ev.target_energy - ev.mfe, 2) + ev.bp_distance * 1e-5


gap_metric.description = ("energy gap: how far the target structure is above the MFE, in kcal/mol; "
                          "lower is better; solved only when the MFE structure equals the target")
gap_metric.display = lambda ev: f"{ev.target_energy - ev.mfe:.2f}"
gap_metric.breakdown = lambda ev: (
    f"target energy {ev.target_energy:.2f} - MFE {ev.mfe:.2f} = {ev.target_energy - ev.mfe:.2f}")


def bp_gap_metric(ev):
    """bp distance + gap / (1 + gap): bp distance first, energy gap breaks ties (term < 1).
    An unpairable target pair makes the gap term its maximum."""
    if ev.unpairable:
        return ev.bp_distance + 0.999
    gap = max(ev.target_energy - ev.mfe, 0.0)
    return ev.bp_distance + gap / (1 + gap)


bp_gap_metric.description = ("bp distance to the target + gap / (1 + gap), where gap is how far the "
                             "target structure is above the MFE in kcal/mol; lower is better, 0 = solved")
bp_gap_metric.breakdown = lambda ev: (
    f"bp distance {ev.bp_distance} + gap {max(ev.target_energy - ev.mfe, 0):.2f} / "
    f"(1 + {max(ev.target_energy - ev.mfe, 0):.2f})")

METRICS = {"bp_ed": bp_plus_ed_metric, "gap": gap_metric, "bp_gap": bp_gap_metric}


class Evaluator:
    """Folds and scores candidates for one puzzle.

    ensemble: also run the partition function (~2.5x slower) for P(target), ensemble defect, ...
    metric:   function Evaluation -> float stored as `score`. Default: bp distance + ED / n.
    metric_description: what the score means, shown in reports. Defaults to
              `metric.description` if the function has one. A `metric.breakdown(ev) -> str`
              attribute, if present, prints the score's components under it.
    workers:  processes to fold in parallel (Vienna 1.8.5 is not thread-safe).
    Identical sequences are folded once; n_fold counts unique folds, for budgets.
    """

    def __init__(self, puzzle, ensemble=True, metric=bp_plus_ed_metric, metric_description=None,
                 workers=1):
        self.puzzle = puzzle
        self.target = puzzle.target
        self.ensemble = ensemble
        self.metric = metric
        self.metric_description = metric_description or getattr(metric, "description", None)
        if metric is bp_plus_ed_metric and not ensemble and not metric_description:
            self.metric_description = "bp distance to the target (ensemble off); lower is better, 0 = solved"
        self.workers = workers
        self.elements = elements(self.target)
        self.n_fold = 0
        self._cache = {}
        self._pool = None

    def evaluate(self, candidates):
        """Evaluate a candidate or a list of them in place (skipping evaluated ones). Returns input."""
        batch = [candidates] if isinstance(candidates, Candidate) else list(candidates)
        for c in batch:
            self._check(c)
        todo = list({c.seq for c in batch if not c.evaluated} - self._cache.keys())
        if self.workers > 1 and len(todo) > 1:
            self._pool = self._pool or ProcessPoolExecutor(self.workers)
            n = len(todo)
            results = self._pool.map(_compute, todo, [self.target] * n, [self.ensemble] * n,
                                     chunksize=max(1, n // (4 * self.workers)))
        else:
            results = (_compute(s, self.target, self.ensemble) for s in todo)
        for seq, raw in zip(todo, results):
            ev = Evaluation(score=0.0, **raw)
            self._cache[seq] = replace(ev, score=self.metric(ev))
        self.n_fold += len(todo)
        for c in batch:
            if not c.evaluated:
                c.result = self._cache[c.seq]
        return candidates

    def add_folded(self, seq, raw):
        """Store a fold computed elsewhere (a `_compute` result, e.g. from a worker process) as if
        evaluate() had computed it; counts as a fold."""
        if seq not in self._cache:
            ev = Evaluation(score=0.0, **raw)
            self._cache[seq] = replace(ev, score=self.metric(ev))
            self.n_fold += 1
        return self._cache[seq]

    def lookup(self, seq):
        """The Evaluation of `seq` if it has been folded already, else None."""
        return self._cache.get(seq)

    def _check(self, c):
        if c.puzzle_id != self.puzzle.id:
            raise ValueError(f"candidate is for puzzle {c.puzzle_id}, evaluator is for {self.puzzle.id}")
        if len(c.seq) != len(self.target):
            raise ValueError(f"sequence length {len(c.seq)} != target length {len(self.target)}")
        if set(c.seq) - set(BASES):
            raise ValueError(f"sequence has characters other than {BASES}: {set(c.seq) - set(BASES)}")

    def close(self):
        if self._pool:
            self._pool.shutdown()
            self._pool = None

    @staticmethod
    def _run(run, seq, base=0):
        """'3-67 AC (cannot pair)' or '0-70 .. 6-64, 7 pairs GGGAGGG/CCCCCCC (cannot pair: 3-67 AC)'.
        Positions are shown counted from `base`."""
        bad = [f"{i + base}-{j + base} {seq[i]}{seq[j]}" for i, j in run if not can_pair(seq[i], seq[j])]
        if len(run) == 1:
            (i, j), = run
            return f"{i + base}-{j + base} {seq[i]}{seq[j]}" + (" (cannot pair)" if bad else "")
        (i0, j0), (i1, j1) = run[0], run[-1]
        s = (f"{i0 + base}-{j0 + base} .. {i1 + base}-{j1 + base}, {len(run)} pairs "
             f"{''.join(seq[i] for i, _ in run)}/{''.join(seq[j] for _, j in reversed(run))}")
        return s + (f" (cannot pair: {', '.join(bad)})" if bad else "")

    def report(self, c, all_positions=True, blind=True, base=0, compact=False, positions=None,
               uncertain_below=0.8, target_pairs=False):
        """LLM-friendly text report for an evaluated candidate (evaluates it if needed).

        blind: leave out the puzzle's number and Eterna name, so a model can't look it up.

        base: number positions from 0 or 1 everywhere in the report. compact: show edits as
        <old><position><new> (mutation notation) instead of "<position> <old>-><new>".

        positions: which rows the per-position table lists: "all", "wrong" (paired differently
        from the target), "uncertain" (wrong, or P(correct) below `uncertain_below`, plus their
        target partners) or "none" (no table). Overrides all_positions when given.

        target_pairs: list every target pair with its current bases (and whether they can pair),
        so a model limited to pair edits at paired positions knows which positions those are.

        all_positions: list every position's target and current partner. False lists only
        the positions that are wrong, which saves ~13 tokens per correct position.
        """
        self.evaluate(c)
        ev, seq, target = c.result, c.seq, self.target
        n = len(seq)
        pt_t, pt_c = pair_table(target), pair_table(ev.structure)
        wrong = [i for i in range(n) if pt_t[i] != pt_c[i]]

        name = "Puzzle" if blind else f"Puzzle {self.puzzle.id} ({self.puzzle.name})"
        P = lambda i: i + base
        rng = lambda ps: ranges([P(i) for i in ps])
        run = lambda r: self._run(r, seq, base)
        out = [f"{name}, length {n}. All positions are {base}-indexed.",
               f"Candidate {c.id}, generation {c.generation}"
               + (f", child of candidate {c.parent.id}" if c.parent else ""),
               "Status: SOLVED" if ev.solved else
               f"Status: not solved, {ev.bp_distance} base pair(s) differ from the target",
               f"Score: {getattr(self.metric, 'display', lambda ev: f'{ev.score:g}')(ev)}"
               + (f" ({self.metric_description})" if self.metric_description else ""),
               *([f"  = {b}"] if (b := getattr(self.metric, "breakdown", lambda ev: None)(ev)) else []),
               f"Energy: MFE {ev.mfe:.2f} kcal/mol, target structure {ev.target_energy:.2f} "
               f"(target is {ev.target_energy - ev.mfe:.2f} above MFE)"]
        if ev.target_probability is not None:
            out.append(f"Ensemble: P(target) {ev.target_probability:.3g}, ensemble defect "
                       f"{ev.ensemble_defect:.1f} nt, diversity {ev.diversity:.1f}")

        out += ["", "seq = sequence, tgt = target, mfe = current MFE structure, x = pairing differs"]
        marks = "".join("x" if pt_t[i] != pt_c[i] else "." for i in range(n))
        for start in range(0, n, 50):
            blocks = range(start, min(start + 50, n), 10)
            out.append("      " + " ".join(f"{P(b):<10}" for b in blocks).rstrip())
            for label, s in [("seq", seq), ("tgt", target), ("mfe", ev.structure), ("err", marks)]:
                out.append(f"  {label} " + " ".join(s[b:b + 10] for b in blocks))

        if target_pairs:
            items = [f"{P(i)}-{P(j)} {seq[i]}{seq[j]}" + ("" if can_pair(seq[i], seq[j]) else " (can't pair)")
                     for i, j in sorted(base_pairs(target))]
            out += ["", "Target pairs (current bases; change these positions only with pair edits, "
                        "every other position only with single-base edits):"]
            out += ["  " + ", ".join(items[k:k + 8]) for k in range(0, len(items), 8)] or ["  none"]

        out += ["", "Target elements (ok = matches current MFE):"]
        for e in self.elements:
            if e.kind == "helix":
                formed = sum(pt_c[i] == j for i, j in e.pairs)
                five = [i for i, _ in e.pairs]
                three = sorted(j for _, j in e.pairs)
                status = "ok" if formed == len(e.pairs) else "WRONG"
                out.append(f"  {e.name:<5} helix      {rng(five)} / {rng(three)}: "
                           f"{''.join(seq[i] for i in five)}/{''.join(seq[j] for j in three)}, "
                           f"{formed}/{len(e.pairs)} pairs formed, {status}")
            else:
                bad = [i for i in e.unpaired if pt_c[i] >= 0]
                status = "ok" if not bad else f"WRONG, paired now: {rng(bad)}"
                out.append(f"  {e.name:<5} {e.kind:<10} unpaired {rng(e.unpaired)}: "
                           f"{''.join(seq[i] for i in e.unpaired)}, {status}")

        missing, extra = pair_diff(ev.structure, target)
        out += ["", "Diff vs target (runs of stacked pairs are grouped):"]
        out += [f"  missing {run(r)}" for r in stacks(missing)]
        out += [f"  extra   {run(r)}" for r in stacks(extra)]
        if not missing and not extra:
            out.append("  none")

        if c.parent:
            out += ["", f"Changes vs parent (candidate {c.parent.id}):",
                    "  edits: " + (" ".join(f"{a}{P(i)}{b}" for i, a, b in c.edits) if compact
                                   else ", ".join(f"{P(i)} {a}->{b}" for i, a, b in c.edits))]
            p = c.parent.result
            if p is None:
                out.append("  parent not evaluated")
            else:
                lost, gained = pair_diff(ev.structure, p.structure)
                out.append(f"  score {p.score:g} -> {ev.score:g}, bp distance "
                           f"{p.bp_distance} -> {ev.bp_distance}")
                out.append("  pairs gained: " + ("; ".join(run(r) for r in stacks(gained)) or "none"))
                out.append("  pairs lost:   " + ("; ".join(run(r) for r in stacks(lost)) or "none"))

        def partner(j):
            return "-" if j < 0 else f"{P(j)}({seq[j]})"
        mode = positions or ("all" if all_positions else "wrong")
        p_col = ev.p_correct is not None
        if mode == "none":
            return "\n".join(out)
        if mode == "uncertain":
            pick = set(wrong) | ({i for i in range(n) if ev.p_correct[i] < uncertain_below} if p_col else set())
            pick |= {pt_t[i] for i in pick if pt_t[i] >= 0}
            rows = sorted(pick)
        else:
            rows = range(n) if mode == "all" else wrong
        title = {"all": "All positions", "wrong": "Positions paired differently from target",
                 "uncertain": f"Positions paired differently from target or with P(correct) below "
                              f"{uncertain_below:g}, and their target partners"}[mode]
        out += ["", f"{title} (partner, - = unpaired; x = pairing differs from target):",
                "  pos nt  target   mfe     " + (" P(correct)" if p_col else "") + "  err"]
        for i in rows:
            row = f"  {P(i):<3} {seq[i]}   {partner(pt_t[i]):<8} {partner(pt_c[i]):<8}"
            row += f" {ev.p_correct[i]:>10.2f}" if p_col else ""
            out.append(row + ("    x" if pt_t[i] != pt_c[i] else ""))
        return "\n".join(out)

    # ---- Tools: extra analyses a model can ask for before choosing edits ----------------------
    # Hypothetical sequences are folded without the partition function and kept apart from the
    # search's own evaluations: n_probe counts them, so budgets can include them.

    def probe(self, seqs):
        """MFE-only Evaluations (no ensemble) of hypothetical sequences, cached; counts n_probe."""
        if not hasattr(self, "_probe_cache"):
            self._probe_cache, self.n_probe = {}, 0
        todo = [s for s in dict.fromkeys(seqs) if s not in self._probe_cache]
        for s in todo:
            ev = Evaluation(score=0.0, **_compute(s, self.target, False))
            self._probe_cache[s] = replace(ev, score=self.metric(ev))
        self.n_probe += len(todo)
        return [self._probe_cache[s] for s in seqs]

    def _element_energies(self, seq):
        """Energy of each target element in `seq` folded into the target: helix = its stacking
        terms, loop = its loop term. Returns ({element name: kcal/mol}, all loop terms)."""
        terms = _vienna.loop_energies(seq, self.target)
        by_pair = {(k, p): e for k, p, _, e in terms if p}
        out = {}
        for el in self.elements:
            if el.kind == "helix":
                ps = list(el.pairs)
                out[el.name] = round(sum(by_pair.get(("stack", p), 0) for p in ps[:-1]), 2)
            elif el.kind == "external":
                out[el.name] = next(e for k, _, _, e in terms if k == "external")
            else:
                kind = {"hairpin": "hairpin", "multiloop": "multi"}.get(el.kind, "interior")
                out[el.name] = by_pair.get((kind, el.pairs[0]), 0.0)
        return out, terms

    def _spans(self, structure):
        """Disjoint position intervals [lo, hi] covering every position where `structure` differs
        from the target, each closed under the pairs of both structures (no pair of either
        crosses its ends), so the energy of each structure inside an interval is well defined."""
        pt_t, pt_c = pair_table(self.target), pair_table(structure)
        spans = sorted([i, i] for i in range(len(pt_t)) if pt_t[i] != pt_c[i])
        changed = True
        while changed:
            changed, merged = False, []
            for lo, hi in spans:
                for pt in (pt_t, pt_c):
                    ends = [pt[k] for k in range(lo, hi + 1) if pt[k] >= 0]
                    lo2, hi2 = min([lo] + ends), max([hi] + ends)
                    changed |= (lo2, hi2) != (lo, hi)
                    lo, hi = lo2, hi2
                if merged and lo <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], hi)
                    changed = True
                else:
                    merged.append([lo, hi])
            spans = merged
        return [tuple(s) for s in spans]

    @staticmethod
    def _inside(terms, lo, hi):
        """Sum of the loop terms whose closing pair lies within [lo, hi]."""
        return sum(e for _, p, _, e in terms if p and lo <= p[0] and p[1] <= hi)

    def gap_breakdown(self, c, region=None, base=0, top=5):
        """Where the energy gap comes from. The MFE structure differs from the target in disjoint
        regions; for each, the target's energy inside it minus the MFE structure's energy inside
        it (the region's share of the gap), its costliest target elements and the MFE helices
        that replace the target there. Shares plus the rest (loops enclosing the regions) add up
        to the gap. region=(lo, hi) instead lists every target element overlapping it with its
        energy, and the MFE structure's helices and loops there."""
        self.evaluate(c)
        ev, seq = c.result, c.seq
        P = lambda i: i + base
        el_e, t_terms = self._element_energies(seq)
        m_terms = _vienna.loop_energies(seq, ev.structure)
        gap = ev.target_energy - ev.mfe
        els = {e.name: e for e in self.elements}

        def where(el):
            ps = sorted({k for p in el.pairs for k in p} | set(el.unpaired))
            return ranges([P(k) for k in ps]) if el.kind != "external" else "outside all helices"

        def overlaps(el, lo, hi):
            ps = {k for p in el.pairs for k in p} | set(el.unpaired)
            return el.kind != "external" and any(lo <= k <= hi for k in ps)

        def mfe_helices(lo, hi, only_extra=True):
            target = base_pairs(self.target)
            have = [p for p in base_pairs(ev.structure) if lo <= p[0] and p[1] <= hi]
            runs = stacks([p for p in have if p not in target] if only_extra else have)
            stack_e = {p: e for k, p, _, e in m_terms if k == "stack"}
            rows = []
            for r in runs:
                e = round(sum(stack_e.get(p, 0) for p in r[:-1]), 2)
                rows.append((e, f"{self._run(r, seq, base)}, stacking {e:+.2f}"))
            return [s for _, s in sorted(rows)]

        if region:
            lo, hi = region
            out = [f"Region {P(lo)}-{P(hi)}: target elements overlapping it (energy in the target "
                   f"structure, kcal/mol; status vs current MFE):"]
            pt_c = pair_table(ev.structure)
            for el in self.elements:
                if overlaps(el, lo, hi):
                    ok = (all(pt_c[i] == j for i, j in el.pairs) if el.kind == "helix"
                          else all(pt_c[k] < 0 for k in el.unpaired))
                    out.append(f"  {el.name:<5} {el.kind:<9} {where(el)}: {el_e[el.name]:+.2f}"
                               + ("" if ok else "  (not formed)"))
            out.append(f"Current MFE structure in this region:")
            helices = mfe_helices(lo, hi, only_extra=False)
            out += [f"  helix {h}" for h in helices] or ["  no helices"]
            loops = [(k, p, e) for k, p, _, e in m_terms if p and k != "stack" and lo <= p[0] and p[1] <= hi]
            out += [f"  {k} loop closed by {P(p[0])}-{P(p[1])}: {e:+.2f}" for k, p, e in loops]
            return "\n".join(out)

        spans = self._spans(ev.structure)
        out = [f"Gap breakdown: target energy {ev.target_energy:.2f} - MFE {ev.mfe:.2f} = gap {gap:.2f} kcal/mol."]
        if not spans:
            return "\n".join(out + ["The MFE structure is the target; nothing to break down."])
        out.append(f"The MFE structure differs from the target in {len(spans)} region(s), largest share first:")
        rows = []
        for lo, hi in spans:
            t_in, m_in = self._inside(t_terms, lo, hi), self._inside(m_terms, lo, hi)
            rows.append((t_in - m_in, lo, hi, t_in, m_in))
        shown = 0
        for share, lo, hi, t_in, m_in in sorted(rows, reverse=True):
            shown += share
            out.append(f"- {P(lo)}-{P(hi)} ({hi - lo + 1} nt): share {share:+.2f} "
                       f"(target {t_in:+.2f} there, MFE structure {m_in:+.2f})")
            weak = sorted((el_e[n], n) for n, el in els.items() if overlaps(el, lo, hi)
                          and all(lo <= k <= hi for p in el.pairs for k in p))[::-1][:top]
            if weak:
                out.append("    costliest target elements: " + "; ".join(
                    f"{n} {els[n].kind} {where(els[n])} {e:+.2f}" for e, n in weak))
            pt_c = pair_table(ev.structure)
            unformed = sorted((el_e[el.name], el.name) for el in self.elements if el.kind == "helix"
                              and lo <= el.pairs[0][0] and el.pairs[0][1] <= hi
                              and not all(pt_c[i] == j for i, j in el.pairs))[::-1]
            if unformed:
                more = f" (+{len(unformed) - top} more)" if len(unformed) > top else ""
                out.append("    target helices not formed, weakest first: " + "; ".join(
                    f"{n} {where(els[n])} {e:+.2f}" for e, n in unformed[:top]) + more)
            comp = mfe_helices(lo, hi)
            if comp:
                more = f" (+{len(comp) - top} more)" if len(comp) > top else ""
                out.append("    MFE helices not in the target: " + "; ".join(comp[:top]) + more)
        out.append(f"Rest (loops enclosing these regions, dangles): {gap - shown:+.2f}")
        return "\n".join(out)

    def _legal_single_edits(self, seq, lo, hi):
        """Every single legal edit touching [lo, hi]: a base change at an unpaired target
        position, or a target pair set to another canonical pair. Each as (label, edits)."""
        pt = pair_table(self.target)
        out, done = [], set()
        for k in range(lo, hi + 1):
            j = pt[k]
            if j < 0:
                out += [(("base", k, b), [(k, seq[k], b)]) for b in BASES if b != seq[k]]
            elif (min(k, j), max(k, j)) not in done:
                i, j = min(k, j), max(k, j)
                done.add((i, j))
                for p in sorted(CANONICAL):
                    if p != seq[i] + seq[j]:
                        out.append((("pair", (i, j), p),
                                    [(x, seq[x], b) for x, b in ((i, p[0]), (j, p[1])) if seq[x] != b]))
        return out

    def _edit_label(self, label, seq, base):
        if label[0] == "base":
            _, k, b = label
            return f"base {k + base} {seq[k]}->{b}"
        _, (i, j), p = label
        return f"pair {i + base}-{j + base} {seq[i]}{seq[j]}->{p}"

    def _effect(self, parent_ev, ev, base):
        """'gap 3.10 (-1.20), bp 12 (-3); target pairs +2 (14-30, 15-29) / -0'."""
        b = lambda p: f"{p[0] + base}-{p[1] + base}"
        gap0, gap1 = parent_ev.target_energy - parent_ev.mfe, ev.target_energy - ev.mfe
        t = base_pairs(self.target)
        had, has = base_pairs(parent_ev.structure) & t, base_pairs(ev.structure) & t
        gained, lost = sorted(has - had), sorted(had - has)
        lst = lambda ps: f" ({', '.join(b(p) for p in ps[:3])}{' ...' if len(ps) > 3 else ''})" if ps else ""
        s = (f"gap {gap1:.2f} ({gap1 - gap0:+.2f}), bp {ev.bp_distance} ({ev.bp_distance - parent_ev.bp_distance:+d})"
             f"; target pairs gained {len(gained)}{lst(gained)}, lost {len(lost)}{lst(lost)}")
        return s + (", SOLVED" if ev.solved else "")

    def scan(self, c, lo, hi, base=0, top=12):
        """Fold every single legal edit touching positions lo..hi of `c` (a base change at an
        unpaired target position, or a target pair set to another valid pair) and list the
        best, by change in energy gap."""
        self.evaluate(c)
        seq, ev = c.seq, c.result
        edits = self._legal_single_edits(seq, lo, hi)
        seqs = [c.mutate(e).seq for _, e in edits]
        evs = self.probe(seqs)
        gap = lambda r: r.target_energy - r.mfe
        rows = sorted(zip(edits, evs), key=lambda x: (not x[1].solved, gap(x[1]), x[1].bp_distance))
        better = sum(gap(r) < gap(ev) - 1e-9 for _, r in rows)
        out = [f"Scan of positions {lo + base}-{hi + base}: {len(rows)} single legal edits folded, "
               f"{better} lower the gap (current gap {gap(ev):.2f}, bp {ev.bp_distance}). Best {min(top, len(rows))}:"]
        out += [f"  {self._edit_label(lab, seq, base)}: {self._effect(ev, r, base)}" for (lab, _), r in rows[:top]]
        return "\n".join(out)

    def what_if(self, c, edit_sets, base=0, labels=None):
        """Fold hypothetical children of `c`, each a list of (index, old, new) edits (or an error
        string for an edit set that couldn't be read), and describe each one's effect."""
        self.evaluate(c)
        labels = labels or [f"#{k + 1}" for k in range(len(edit_sets))]
        out, todo = [], []
        for lab, e in zip(labels, edit_sets):
            if isinstance(e, str):
                out.append((lab, f"invalid: {e}"))
                continue
            try:
                child = c.mutate(e).seq
            except EditError as err:
                out.append((lab, "invalid: " + str(err).splitlines()[-1]))
                continue
            bad = [(i, j) for i, j in sorted(base_pairs(self.target)) if not can_pair(child[i], child[j])]
            if bad:
                (i, j), = bad[:1]
                out.append((lab, f"invalid: target pair {i + base}-{j + base} would be {child[i]}-{child[j]}"))
                continue
            out.append((lab, child))
            todo.append(child)
        evs = dict(zip(todo, self.probe(todo)))
        lines = [f"What-if results (current gap {c.result.target_energy - c.result.mfe:.2f}, bp {c.result.bp_distance}):"]
        for lab, x in out:
            lines.append(f"  {lab}: " + (self._effect(c.result, evs[x], base) if x in evs else x))
        return "\n".join(lines)
