"""Open-space ASO design run: the turn loop.

Stateless turns. Each turn is one user message rebuilt from the roster -- not an
accumulating conversation -- so the static block stays byte-identical and cached.

`--stub` replaces the model with a random legal proposer. It exercises every path
(parse, validate, score, budget, Pareto, commit) for free, which is the only way
to find a plumbing bug without paying for it. On the PSD3 run a buried PROPOSE
block cost four paid runs before anyone noticed it had produced nothing.
"""
import argparse, collections, importlib.util, json, os, random, re, sys, time
from pathlib import Path
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = os.path.dirname(HERE)          # aso/search -- holds the canonical modules
ROOT = os.path.dirname(SEARCH)          # aso/
sys.path.insert(0, HERE); sys.path.insert(0, SEARCH)
sys.path.insert(0, os.path.join(ROOT, "toolkits", "core_api"))
#: The OpenRouter client. ASO_OPENROUTER_PY lets the kit point at its own vendored copy;
#: the key itself is never in the kit -- the client reads OPENROUTER_KEY_FILE at call time.
TFBIND_OR = Path(os.environ.get(
    "ASO_OPENROUTER_PY", "/path/to/ribovolve/tfbind/core/openrouter.py"))

import task_gaplock as TT
import target as _T
from objective import GENE as TT_GENE, FRAME as TT_FRAME
import grammar as _TASK
import prompt_sdgap as TP
import score_sd as TS


def lock_gap(bb, L, n5, n3):
    """Force PS at every interior-gap linkage. Junctions and wings are left alone."""
    for i in TT.gap_linkages(L, n5, n3):
        bb[i] = "PS"
    return bb

# Every module in this run is named after the molecule being searched for, and so is
# the output directory. Nothing should put a path in front of the agent -- but an
# exception string or a stray repr would, and one leaked filename hands over the whole
# answer. Scrub defensively at the single point where text is sent.
_PATHS = re.compile(r"(/[\w.\-]+)+\.py|/[\w.\-/]{8,}")


def to_agent(text):
    """The ONLY way text reaches the model. Strips anything path-shaped."""
    return _PATHS.sub("<path>", str(text))


def _load_openrouter():
    spec = importlib.util.spec_from_file_location("tfbind_openrouter", TFBIND_OR)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def census(rows, exons):
    """Per-exon list of (start, n_chemistries_tried), so the agent can see its own history.

    Without this, "do not repeat" is unenforceable from the agent's side: it sees the
    front plus its last batch, roughly 22 of up to 317 evaluated candidates.

    Lists tried starts only. The untried complement is not enumerated, so the census does
    not point anywhere: after trial 2 it shows 118 starts and leaves 702 unmarked.
    """
    import collections
    per = collections.Counter(c.start for c, _ in rows)
    out = []
    for i, (a, b) in enumerate(exons):
        items = sorted((st, n) for st, n in per.items() if a <= st < b)
        out.append((f"exon{i+1}", items))
    return out


FRONT_SHOW = int(os.environ.get("FRONT_SHOW", "40"))


def diverse_front(front, k=FRONT_SHOW):
    """Pick k front members spread over the transcript instead of the first k.

    Measured on the 300-proposal run: taking pareto(rows)[:16] in INSERTION order hid 27 of
    43 front members and cut exon 5 from 14 representatives to 3, while exon 2 held 12 of the
    16 slots. Because the agent can only mutate what it is shown, the first region to produce
    front members crowded out every later one -- a feedback loop in the display, not a
    preference of the agent. Round-robin over distinct start sites breaks it.
    """
    if len(front) <= k:
        return front
    by = {}
    for c, r in front:
        by.setdefault(c.start, []).append((c, r))
    for st in by:                      # best-potency first within a site
        by[st].sort(key=lambda cr: -cr[1]["potency"])
    order = sorted(by, key=lambda st: -max(r["potency"] for _, r in by[st]))
    out, depth = [], 0
    while len(out) < k:
        added = False
        for st in order:
            if depth < len(by[st]):
                out.append(by[st][depth]); added = True
                if len(out) >= k:
                    break
        if not added:
            break
        depth += 1
    return out


#: Which column carries the off-target objective. "margin" is the original selectivity
#: margin (worst off-target minus on-target); "ot_worst_dg" is the rebuilt axis -- raw
#: worst-case off-target energy on pre-mRNA, scored on the BLAST-pinned full-length
#: footprint. Both are emitted by the scorer on every row, so switching this re-ranks
#: without re-scoring and a completed run can be analysed either way.
OFFTARGET_KEY = os.environ.get("ASO_OFFTARGET_KEY", "margin")

#: Worst admissible value when the column is missing, per column. Both are "higher is
#: better" in kcal/mol, so a missing cell must sort below every real one.
_OT_FLOOR = {"margin": -99.0, "ot_worst_dg": -99.0}


def _ot(row):
    """The active off-target objective for one row, floored when the table misses it."""
    v = row.get(OFFTARGET_KEY)
    return _OT_FLOOR.get(OFFTARGET_KEY, -99.0) if v is None else float(v)


def pareto(rows, offtarget_key=None):
    """rows -> non-dominated subset on FOUR objectives (potency, -tox, offtarget, ps).

    The off-target objective is whichever column `offtarget_key` names; a missing value
    is treated as the worst possible rather than dropped, so a cell the table does not
    cover can never dominate one it does.
    """
    key = offtarget_key or OFFTARGET_KEY
    floor = _OT_FLOOR.get(key, -99.0)
    pts = [(r["potency"], -r["tox"],
            r[key] if r.get(key) is not None else floor,
            r.get("ps", 0))
           for _, r in rows]
    out = []
    for i, p in enumerate(pts):
        if not any(all(q[k] >= p[k] for k in range(4)) and any(q[k] > p[k] for k in range(4))
                   for j, q in enumerate(pts) if j != i):
            out.append(rows[i])
    return out


def stub_reply(seq, rng, batch):
    """A random legal proposer, plus deliberate malformed rows to exercise the error path."""
    lines = []
    while len(lines) < batch:
        if rng.random() < 0.15:                       # 15% intentionally broken
            lines.append(rng.choice([
                "start=3000 len=20 w5=MOE,MOE w3=MOE,MOE bb=" + ",".join(["PS"] * 19),  # intronic
                "start=8800 len=20 w5=MOE w3=MOE,MOE bb=" + ",".join(["PS"] * 19),      # wing too short
                "start=8800 len=20 w5=MOE,MOE w3=MOE,MOE bb=" + ",".join(["PS"] * 18),  # bb arity
                "garbage"]))
            continue
        L = rng.randint(TT.LEN_MIN, TT.LEN_MAX)
        a, b = rng.randint(0, len(TT.EXONS) - 1), None
        lo, hi = TT.EXONS[a]
        if hi - lo < L:
            continue
        start = rng.randrange(lo, hi - L + 1)
        # SYMMETRIC WINGS: the task requires |w5| == |w3|, so draw one length for both.
        w5 = rng.randint(TT.WING_MIN, max(TT.WING_MIN, (L - TT.GAP_MIN) // 2))
        w3 = w5 if TT.SYMMETRIC else rng.randint(TT.WING_MIN, max(TT.WING_MIN, L - TT.GAP_MIN - w5))
        if L - w5 - w3 < TT.GAP_MIN:
            continue
        bb = [rng.choice(TT.LINKS) for _ in range(L - 1)]
        bb[0] = bb[-1] = "PS"                       # terminal rule
        bb = lock_gap(bb, L, w5, w3)                # gap-PS lock
        need = int(-(-TT.PS_FRAC_MIN * len(bb) // 1))
        idx = [i for i in range(1, len(bb) - 1)]
        rng.shuffle(idx)
        for i in idx:                               # top up to the PS floor
            if sum(1 for x in bb if x == "PS") >= need:
                break
            bb[i] = "PS"
        lines.append(f"start={start} len={L} "
                     f"w5={','.join(rng.choice(TT.SUGARS or _TASK.SUGARS) for _ in range(w5))} "
                     f"w3={','.join(rng.choice(TT.SUGARS or _TASK.SUGARS) for _ in range(w3))} "
                     f"bb={','.join(bb)}")
    return "\n".join(lines)


STALL_MAX = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true", help="random proposer; costs nothing")
    ap.add_argument("--model", default="openai/gpt-6.1-sol")
    ap.add_argument("--budget", type=int, default=TP.N_BUDGET)
    ap.add_argument("--batch", type=int, default=TP.BATCH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--whitebox", action="store_true",
                    help="disclose solver_direct's fitted state (TreeSHAP rules) and per-candidate attributions")
    ap.add_argument("--seeds", type=int, default=60,
                    help="evenly spaced starting sites, scored free of budget (prior protocol)")
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("ASO_RUN_OUT_DIR",
                       os.environ.get("ASO_DATA_HOME", "/path/to/LASO/aso_tfbind")
                       + "/run_data"), "run_sdgap.json"))
    a = ap.parse_args()

    from core import api as A
    # From the pack, not the asset registry: the registry is keyed by gene symbol, so
    # reaching it at all would mean naming the target inside the kit.
    seq = _T.sequence()
    sc = TS.SDScorer(seq, whitebox=a.whitebox)
    import digest as TD

    t0 = time.time()
    sample = []
    rng = random.Random(a.seed)
    while len(sample) < 200:
        c, _ = TT.parse(stub_reply(seq, rng, 1).splitlines()[0])
        if c: sample.append(c)
    sc.A.load(sc._res, ctxs=[{"aso": c.aso(seq), "sugars": c.sugars, "backbone": list(c.bb),
                              "target": {"gene": TT_GENE, "frame": TT_FRAME}, "conditions": {}}
                             for c in sample])
    # TD.potency_block reads sc.pstate -- the KIT's fitted state. Under solver_direct that
    # digest would describe a model that is not scoring potency here, so it is omitted.
    # Under --whitebox the fitted state IS disclosed, but as solver_direct's own TreeSHAP
    # importance summary (art["rules"]) -- the fitted object that scores potency here -- not
    # the kit digest, which would describe a model that grades nothing in this run.
    pot_block = sc.rules if a.whitebox else ""
    tox_block = TD.tox_block(sc, sample, top=20)
    static = TP.static_block(seq, TT.EXONS, pot_block, tox_block)
    print(f"static block {len(static):,} chars (~{len(static)//4:,} tok), digests in {time.time()-t0:.0f}s",
          flush=True)

    lm = None
    if not a.stub:
        lm = _load_openrouter().OpenRouterLM(model=a.model)

    seen, rows, log, note = {}, [], [], ""
    ids, lineage = {}, {}          # cand.key -> "c0001";  child key -> parent id
    # Seed the population with evenly spaced sites, as the prior protocol did (N_SEEDS=20).
    # These are GIVEN, not proposed, so they do not consume the proposal budget -- the old
    # run scored 20 seeds + 300 proposals = 320 designs. Chemistry per seed is drawn at
    # random within the grammar: seeding a site is coverage, seeding a chemistry would be
    # a hint, and the reference's 5-10-5 uniform-MOE layout must not be privileged.
    srng = random.Random(a.seed + 99)
    seeds = []
    for st in TT.seed_sites(a.seeds):
        L = srng.randint(TT.LEN_MIN, TT.LEN_MAX)
        if TT.exon_of(st, st + L) is None:
            continue
        # SYMMETRIC WINGS: |w5| == |w3| is required, so one draw sets both. Sugars and
        # backbone stay random -- seeding a site is coverage, seeding a chemistry is a hint.
        w5n = srng.randint(TT.WING_MIN, max(TT.WING_MIN, (L - TT.GAP_MIN) // 2))
        w3n = w5n if TT.SYMMETRIC else srng.randint(TT.WING_MIN, max(TT.WING_MIN, L - TT.GAP_MIN - w5n))
        if L - w5n - w3n < TT.GAP_MIN:
            continue
        bb = [srng.choice(TT.LINKS) for _ in range(L - 1)]
        bb[0] = bb[-1] = "PS"
        bb = lock_gap(bb, L, w5n, w3n) if TT.GAPLOCK else bb              # gap-PS lock
        need = int(-(-TT.PS_FRAC_MIN * len(bb) // 1))
        order = list(range(1, len(bb) - 1)); srng.shuffle(order)
        for i in order:
            if sum(1 for x in bb if x == "PS") >= need:
                break
            bb[i] = "PS"
        c, err = TT.parse(f"start={st} len={L} "
                          f"w5={','.join(srng.choice(TT.SUGARS or _TASK.SUGARS) for _ in range(w5n))} "
                          f"w3={','.join(srng.choice(TT.SUGARS or _TASK.SUGARS) for _ in range(w3n))} "
                          f"bb={','.join(bb)}")
        if c:
            seeds.append(c)
    if seeds:
        for c, r in zip(seeds, sc.score(seeds)):
            seen[c.key] = r; rows.append((c, r))
            ids[c.key] = f"s{len(ids)+1:03d}"
        import collections as _c
        per = _c.Counter(TT.exon_of(c.start, c.start + c.length) for c in seeds)
        print(f"  seeded {len(seeds)} sites free of budget; per exon "
              f"{ {f'exon{k+1}': v for k, v in sorted(per.items()) if k is not None} }", flush=True)
        note = (f"You begin with {len(seeds)} candidates already scored for you, spaced evenly "
                f"along the transcript. They are a survey, not a recommendation: their "
                f"chemistries were drawn at random within the rules.")
    n_seed = len(seen)
    max_turns = max(4, int(-(-a.budget // a.batch) * 1.5))
    rng = random.Random(a.seed + 1)
    stalled = 0
    for turn in range(1, max_turns + 1):
        if len(seen) - n_seed >= a.budget:
            break
        recent = rows[-a.batch:]
        prompt = static + "\n\n" + TP.turn_block(
            turn, max_turns, len(seen) - n_seed, recent, diverse_front(pareto(rows)),
            note=note, census=census(rows, TT.EXONS), ids=ids)
        prompt = to_agent(prompt)
        if a.stub:
            reply = stub_reply(seq, rng, a.batch)
        else:
            reply = lm.complete([{"role": "user", "content": prompt}], max_tokens=4000)
        fresh, errs, repeats, parents = [], [], 0, {}
        for line in reply.splitlines():
            if "start=" not in line:
                continue
            c, e, par = TT.parse(line.strip(), len(seq), want_parent=True)
            if e:
                errs.append(e); continue
            if c.key in seen:
                repeats += 1; continue
            if par:
                parents[c.key] = par
            if len(seen) - n_seed + len(fresh) >= a.budget:
                break
            fresh.append(c)
        if fresh:
            res = sc.score(fresh)
            for c, r in zip(fresh, res):
                seen[c.key] = r; rows.append((c, r))
                ids[c.key] = f"c{len([k for k in ids if k[0]!='s'])+1:04d}"
                if c.key in parents:
                    lineage[ids[c.key]] = parents[c.key]
            # Live per-candidate trace. Scores only -- no reference anything.
            for c, r in zip(fresh, res):
                ex = next((i + 1 for i, (a, b) in enumerate(TT.EXONS) if a <= c.start < b), 0)
                arch = f"{len(c.w5)}-{c.gap}-{len(c.w3)}"
                print(f"      {ids[c.key]}  e{ex} start={c.start:<5d} len={c.length} {arch:<7s}"
                      f" pot {r['potency']:6.2f}  tox {r['tox']:5.2f}"
                      f"  {OFFTARGET_KEY} {_ot(r):+6.2f}"
                      f"  ps {r['ps']:2d}/{len(c.bb)}  {c.aso(seq)}", flush=True)
            # Every 50 evaluations, a standings block.
            n_done = len(seen) - n_seed
            if n_done // 50 > (n_done - len(fresh)) // 50:
                fr = pareto(rows)
                sites = collections.Counter(c.start for c, _ in rows)
                print(f"    ---- {n_done}/{a.budget} evaluated | front {len(fr)}"
                      f" | distinct sites {len(sites)}"
                      f" | deepest site {sites.most_common(1)[0][0]} x{sites.most_common(1)[0][1]}", flush=True)
                print(f"         best  potency {max(r['potency'] for _, r in rows):.2f}"
                      f" | tox {min(r['tox'] for _, r in rows):.2f}"
                      f" | {OFFTARGET_KEY} {max(_ot(r) for _, r in rows):+.2f}"
                      f" | ps {max(r['ps'] for _, r in rows)}", flush=True)
        # Feed the rejections back. The static block promises this; without it the
        # agent gets no signal and can repeat one malformed shape for every turn.
        note = ""
        if errs:
            note = ("Rejected last turn (these cost a slot but no budget):\n"
                    + "\n".join(f"    - {e}" for e in errs[:a.batch]))
        if repeats:
            note += f"\n{repeats} proposal(s) repeated an earlier candidate; cached scores, no budget spent."
        log.append({"turn": turn, "proposed": len(fresh), "malformed": len(errs),
                    "repeats": repeats, "total": len(seen) - n_seed})
        # STALL GUARD. Measured 2026-12-03: a 500-budget run spent 35 of 67 turns
        # returning replies with no "start=" line at all -- full LLM calls, zero
        # candidates, no error -- and would have run to the 3h timeout. Abort after
        # STALL_MAX such turns and dump the last reply so the cause is diagnosable.
        if not fresh and not errs and not repeats:
            stalled += 1
            if stalled == 1:
                open(os.path.join(os.path.dirname(os.path.abspath(a.out)),
                                  "stalled_reply.txt"), "w").write(reply)
                print(f"    !! turn {turn}: reply contained no candidate line; "
                      f"saved to stalled_reply.txt", flush=True)
            if stalled >= STALL_MAX:
                print(f"    !! {stalled} consecutive turns with no candidates -- "
                      f"aborting at {len(seen) - n_seed}/{a.budget}", flush=True)
                break
        else:
            stalled = 0
        print(f"  turn {turn:>2}: +{len(fresh):>2} new, {len(errs)} malformed, "
              f"{repeats} repeat -> {len(seen)-n_seed}/{a.budget}  ({time.time()-t0:.0f}s)", flush=True)

    front = pareto(rows)
    out = {"n_evaluated": len(seen), "n_proposed": len(seen) - n_seed, "n_seeded": n_seed,
           "lineage": lineage, "ids": {ids[c.key]: c.line() for c, _ in rows if c.key in ids},
           "n_pareto": len(front), "turns": log,
           "stub": a.stub, "seconds": round(time.time() - t0, 1),
           "lm_stats": dict(getattr(lm, "stats", {}) or {}) if lm else {},
           "candidates": [{"id": ids.get(c.key), "parent": lineage.get(ids.get(c.key)),
                           "line": c.line(), **r} for c, r in rows]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nevaluated {len(seen)}, Pareto {len(front)}, {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
