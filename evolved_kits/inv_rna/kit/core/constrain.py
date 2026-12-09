"""Constrained variants of Eterna100 puzzles, feasible by construction.

A variant is an Eterna100 target plus Eterna-Hard-style rules (core/validity.py): a cap on G-C
pairs, minimums on G-U and A-U pairs, and locked positions. Rules are placed so that a design
satisfying all of them is known to exist:

  1. witness   a valid design for the plain puzzle (any solver; verified by folding).
  2. locks     chosen positions are fixed to the witness's bases.
  3. frontier  hill-climb on pair types, keeping the MFE exactly the target and the locks fixed,
               to find how few G-C (or how many G-U, A-U) pairs the puzzle allows at all.
  4. rules     each rule is set between the witness's own count and that frontier, at a tier:
               tight sits next to the frontier, loose sits near the witness. A constraint-blind
               design is the witness's kind of answer, so it breaks every tier but the loosest.
  5. joint     when a variant has several rules, a design meeting all of them is searched for the
               same way; if none is found the rules are relaxed a step and the search repeats.
               The design found is the variant's witness and certifies it is feasible.

Witnesses are written to a separate file from the puzzle definitions and are never shown to an
agent, which only ever sees the rules (puzzle.json).
"""
import json
import random
import time
from pathlib import Path

from core import _vienna
from core.structure import base_pairs, pair_diff
from core.validity import Validity

OUT = Path("/path/to/ribovolve/eterna_constrained/v1")
PAIR_TYPES = ["GC", "CG", "AU", "UA", "GU", "UG"]
TIERS = {"tight": 0.1, "medium": 0.35, "loose": 0.6}   # distance from the frontier, as a fraction of the way to the witness


def counts_of(seq, pairs):
    c = {"GC": 0, "GU": 0, "AU": 0}
    for i, j in pairs:
        t = seq[i] + seq[j]
        if t in ("GC", "CG"):
            c["GC"] += 1
        elif t in ("GU", "UG"):
            c["GU"] += 1
        elif t in ("AU", "UA"):
            c["AU"] += 1
    return c


def folds_to(seq, target):
    return _vienna.fold(seq)[0] == target


def climb(seq, target, locked, cost, goal=None, seconds=60.0, patience=1500, seed=0, repair=10, window=6):
    """Lower cost(counts) by pair-type swaps, keeping the MFE equal to `target` and `locked`
    positions (a set) unchanged. Neutral swaps and unpaired mutations are accepted too, which lets
    the walk cross plateaus. Stops at `goal` (if given), after `patience` accepted-or-tried folds
    without improvement, or when `seconds` run out. Returns the best sequence found."""
    rng = random.Random(seed)
    pairs = sorted(base_pairs(target))
    unpaired = [i for i in range(len(target)) if i not in {k for p in pairs for k in p}]
    paired_at = {}
    for i, j in pairs:
        paired_at[i], paired_at[j] = j, i
    seq = list(seq)
    cur = cost(counts_of(seq, pairs))
    best, best_cost, stale, t0 = list(seq), cur, 0, time.time()
    while stale < patience and time.time() - t0 < seconds:
        if goal is not None and best_cost <= goal:
            break
        if unpaired and rng.random() < 0.15:           # neutral shuffle of a loop base
            i = rng.choice(unpaired)
            if i in locked:
                continue
            old, seq[i] = seq[i], rng.choice("ACGU")
            if seq[i] == old or not folds_to("".join(seq), target):
                seq[i] = old
            stale += 1
            continue
        i, j = rng.choice(pairs)
        a, b = rng.choice(PAIR_TYPES)
        if (i in locked and seq[i] != a) or (j in locked and seq[j] != b) or (seq[i], seq[j]) == (a, b):
            continue
        saved = list(seq)
        seq[i], seq[j] = a, b
        new = cost(counts_of(seq, pairs))
        ok = new <= cur and folds_to("".join(seq), target)
        # a weaker pair often needs its neighbourhood re-tuned: try a few local repairs
        tries = 0
        while not ok and new <= cur and tries < repair:
            tries += 1
            k = rng.choice([x for x in range(max(0, min(i, j) - window), min(len(seq), max(i, j) + window + 1))
                            if x not in locked] or [i])
            if k in locked:
                continue
            if k in paired_at:
                m = paired_at[k]
                x, y = rng.choice(PAIR_TYPES)
                lo, hi = (k, m) if k < m else (m, k)
                if (lo in locked and seq[lo] != x) or (hi in locked and seq[hi] != y):
                    continue
                seq[lo], seq[hi] = x, y
            else:
                seq[k] = rng.choice("ACGU")
            new = cost(counts_of(seq, pairs))
            ok = new <= cur and folds_to("".join(seq), target)
        if ok:
            stale = 0 if new < cur else stale + 1
            cur = new
            if cur < best_cost:
                best, best_cost = list(seq), cur
        else:
            seq[:] = saved
            stale += 1
    return "".join(best), best_cost


def pick_locks(seq, target, how, fraction, rng):
    """Positions to lock, as a set, copied from `seq`. 'loops' locks whole runs of unpaired bases,
    'pairs' locks both sides of whole base pairs, 'mixed' does half of each."""
    n = len(target)
    pairs = sorted(base_pairs(target))
    paired = {k for p in pairs for k in p}
    want = round(fraction * n)
    locked = set()

    def runs():
        out, cur = [], []
        for i in range(n):
            if i not in paired:
                cur.append(i)
            elif cur:
                out.append(cur)
                cur = []
        return out + ([cur] if cur else [])

    def add_runs(limit):
        rs = runs()
        rng.shuffle(rs)
        for r in rs:
            if len(locked) >= limit:
                break
            locked.update(r)

    def add_pairs(limit):
        ps = list(pairs)
        rng.shuffle(ps)
        for i, j in ps:
            if len(locked) >= limit:
                break
            locked.update((i, j))

    if how == "loops":
        add_runs(want)
    elif how == "pairs":
        add_pairs(want)
    else:
        add_runs(want // 2)
        add_pairs(want)
    return locked


def build_variant(target, witness, spec, seed=0, seconds=60.0):
    """One variant from a plain witness. spec: {gc, gu, au: tier name or None, locks: (how, fraction)
    or None}. Returns (puzzle fields, certificate sequence, report)."""
    rng = random.Random(seed)
    pairs = sorted(base_pairs(target))
    n_pairs = len(pairs)
    locked = set()
    if spec.get("locks"):
        locked = pick_locks(witness, target, spec["locks"][0], spec["locks"][1], rng)
    base = counts_of(witness, pairs)
    # frontier of each rule under the locks, one at a time
    front, fseq = {}, {}
    for kind in ("gc", "gu", "au"):
        if not spec.get(kind):
            continue
        key = kind.upper()
        cost = (lambda c: c["GC"]) if kind == "gc" else (lambda c, k=key: -c[k])
        s, v = climb(witness, target, locked, cost, seconds=seconds, seed=seed)
        front[key] = v if kind == "gc" else -v
        fseq[key] = s
    # place each rule between the witness's count and its frontier, then make sure all hold at once
    t = {k: TIERS[spec[k.lower()]] for k in front}
    for _ in range(12):
        rules = {}
        for k, f in front.items():
            b = base[k]
            rules[k] = int(round(f + (b - f) * t[k])) if k == "GC" else int(round(f - (f - b) * t[k]))
        def penalty(c, r=rules):
            return (max(0, c["GC"] - r["GC"]) if "GC" in r else 0) \
                + (max(0, r["GU"] - c["GU"]) if "GU" in r else 0) \
                + (max(0, r["AU"] - c["AU"]) if "AU" in r else 0)
        start = fseq[next(iter(fseq))] if fseq else witness
        cert, p = climb(start, target, locked, penalty, goal=0, seconds=seconds, seed=seed + 1)
        if p == 0:
            break
        t = {k: min(1.0, v + 0.1) for k, v in t.items()}   # relax a step
    else:
        raise RuntimeError("no joint design found")
    if not front:
        cert = witness
    fields = dict(
        structure=target, length=len(target), n_pairs=n_pairs,
        max_gc_pairs=rules.get("GC"), min_gu_pairs=rules.get("GU"), min_au_pairs=rules.get("AU"),
        locks="".join("x" if i in locked else "o" for i in range(len(target))),
        begin_sequence="".join(witness[i] if i in locked else "A" for i in range(len(target))),
        locked_positions=sorted(locked))
    report = dict(witness_counts=base, frontier=front, tiers_used=t, rules=rules, n_locked=len(locked))
    v = Validity.from_dict(fields).check(cert)
    if not v.valid:
        raise RuntimeError("certificate invalid: " + "; ".join(m for _, m in v.problems))
    return fields, cert, report


MOTIFS = ["GU", "UG", "GG", "GGU", "UUG", "CC", "GA"]


def repeat_locks(seq, target, fraction, rng):
    """Overwrite whole runs of unpaired bases with a repeating motif and lock them. Low-complexity
    repeats are what tends to pull a design into a competing fold. Returns (seq, locked set)."""
    n = len(target)
    paired = {k for p in base_pairs(target) for k in p}
    runs, cur = [], []
    for i in range(n):
        if i not in paired:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= 4]
    rng.shuffle(runs)
    seq, locked = list(seq), set()
    for r in runs:
        if len(locked) >= fraction * n:
            break
        motif = rng.choice(MOTIFS)
        for k, i in enumerate(r):
            seq[i] = motif[k % len(motif)]
            locked.add(i)
    return "".join(seq), locked


def repair(seq, target, locked, seconds=600.0, seed=0, window=8, temp=0.7, reset=600):
    """Make `seq` fold to `target` again by changing only unlocked positions. Searches on the
    base-pair distance of its MFE fold; moves near the pairs that are wrong are tried most.
    Worse moves are accepted with probability exp(-rise / temp), and after `reset` moves without a
    new best the walk goes back to the best sequence. Returns (best sequence, its distance)."""
    import math
    rng = random.Random(seed)
    pairs = sorted(base_pairs(target))
    paired_at = {}
    for i, j in pairs:
        paired_at[i], paired_at[j] = j, i
    seq = list(seq)

    def state(s):
        mfe = _vienna.fold("".join(s))[0]
        missing, extra = pair_diff(mfe, target)
        return len(missing) + len(extra), [k for pr in list(missing) + list(extra) for k in pr]

    cur, bad = state(seq)
    best, best_d, stale, t0 = list(seq), cur, 0, time.time()
    while best_d > 0 and time.time() - t0 < seconds:
        if stale >= reset:
            seq, (cur, bad), stale = list(best), state(best), 0
        if bad and rng.random() < 0.7:
            k = rng.choice(bad) + rng.randint(-window, window)
            k = min(max(k, 0), len(seq) - 1)
        else:
            k = rng.randrange(len(seq))
        if k in locked:
            continue
        saved = list(seq)
        if k in paired_at:
            m = paired_at[k]
            lo, hi = (k, m) if k < m else (m, k)
            a, b = rng.choice(PAIR_TYPES)
            if (lo in locked and seq[lo] != a) or (hi in locked and seq[hi] != b):
                continue
            seq[lo], seq[hi] = a, b
        else:
            seq[k] = rng.choice("ACGU")
        new, nbad = state(seq)
        if new <= cur or rng.random() < math.exp(-(new - cur) / temp):
            cur, bad = new, nbad
            if cur < best_d:
                best, best_d, stale = list(seq), cur, 0
            else:
                stale += 1
        else:
            seq[:] = saved
            stale += 1
    return "".join(best), best_d
