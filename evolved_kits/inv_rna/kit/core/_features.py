"""Facts about a target structure (no sequence, no energies). Private: used by core.api."""
from core.structure import Element, elements, pair_table


def target_features(target, short=3, large_loop=6, min_repeat_pairs=4):
    pt = pair_table(target)
    n = len(target)
    els = elements(target)
    helices = [e for e in els if e.kind == "helix"]
    loops = [e for e in els if e.kind != "helix"]
    if not any(e.kind == "external" for e in loops):  # elements() lists it only when it has unpaired bases
        top, k = [], 0
        while k < n:
            if pt[k] > k:
                top.append((k, pt[k]))
                k = pt[k] + 1
            else:
                k += 1
        loops.insert(0, Element("EXT", "external", tuple(top), ()))
    helix_of = {}  # pair -> helix element
    for h in helices:
        for pr in h.pairs:
            helix_of[pr] = h
    closes = {e.pairs[0]: e for e in loops if e.kind != "external"}  # closing pair -> loop
    branch_of = {}  # pair -> loop it is a branch of
    for e in loops:
        for pr in (e.pairs if e.kind == "external" else e.pairs[1:]):
            branch_of[pr] = e
    # a helix sits between the loop its outer pair is a branch of and the loop its inner pair closes
    hl = lambda h: len(h.pairs)
    outer_loop = lambda h: branch_of.get(h.pairs[0])
    inner_loop = lambda h: closes.get(h.pairs[-1])

    def loop_info(e):
        d = dict(kind=e.kind, closing=None if e.kind == "external" else e.pairs[0],
                 branches=list(e.pairs if e.kind == "external" else e.pairs[1:]), unpaired=list(e.unpaired))
        if e.kind in ("interior", "bulge"):
            (i, j), (p, q) = e.pairs[0], e.pairs[1]
            d["sides"] = (p - i - 1, j - q - 1)
        if e.kind in ("multiloop", "external"):
            d["gaps"] = _gaps(e, n)
        d["bordering_helix_lengths"] = [hl(helix_of[pr]) for pr in ([] if d["closing"] is None else [d["closing"]]) + d["branches"]]
        return d

    hel = [dict(pairs=list(h.pairs), length=hl(h), outer=h.pairs[0], inner=h.pairs[-1],
                outer_loop=getattr(outer_loop(h), "kind", None), inner_loop=getattr(inner_loop(h), "kind", None))
           for h in helices]
    out = dict(length=n, n_pairs=sum(hl(h) for h in helices), helices=hel, loops=[loop_info(e) for e in loops])

    out["isolated_pairs"] = [h.pairs[0] for h in helices if hl(h) == 1]
    out["short_helices"] = [dict(outer=h.pairs[0], length=hl(h)) for h in helices if 2 <= hl(h) <= short]
    near = lambda h, kind: any(getattr(x, "kind", None) == kind for x in (outer_loop(h), inner_loop(h)))
    out["short_helices_at_multiloops"] = [dict(outer=h.pairs[0], length=hl(h)) for h in helices
                                          if hl(h) <= short and near(h, "multiloop")]
    out["short_helices_at_bulges"] = [dict(outer=h.pairs[0], length=hl(h)) for h in helices
                                      if hl(h) <= short and near(h, "bulge")]
    out["bulges"] = []
    for e in loops:
        if e.kind == "bulge":
            (i, j), (p, q) = e.pairs[0], e.pairs[1]
            out["bulges"].append(dict(closing=(i, j), inner=(p, q), size=len(e.unpaired),
                                      side="5'" if p - i - 1 > 0 else "3'"))
    out["large_interior_loops_short_helices"] = []
    for e in loops:
        if e.kind == "interior" and len(e.unpaired) >= large_loop:
            lens = [hl(helix_of[e.pairs[0]]), hl(helix_of[e.pairs[1]])]
            if min(lens) <= short:
                out["large_interior_loops_short_helices"].append(
                    dict(closing=e.pairs[0], inner=e.pairs[1], size=len(e.unpaired), helix_lengths=lens))
    out["multiloops"] = [dict(closing=e.pairs[0], branches=list(e.pairs[1:]), gaps=_gaps(e, n))
                         for e in loops if e.kind == "multiloop"]
    out["multiloops_no_unpaired"] = [m["closing"] for m in out["multiloops"] if not any(m["gaps"])]
    out["zigzags"] = _zigzags(helices, helix_of, closes, short)
    out["repeated_substructures"] = _repeats(target, pt, min_repeat_pairs)
    mirror = target[::-1].translate(str.maketrans("()", ")("))
    out["mirror_symmetric"] = mirror == target
    out["counts"] = dict(
        helices=len(helices), isolated_pairs=len(out["isolated_pairs"]), short_helices=len(out["short_helices"]),
        hairpins=sum(e.kind == "hairpin" for e in loops), bulges=len(out["bulges"]),
        interior_loops=sum(e.kind == "interior" for e in loops), multiloops=len(out["multiloops"]),
        multiloops_no_unpaired=len(out["multiloops_no_unpaired"]), zigzags=len(out["zigzags"]),
        repeated_substructure_groups=len(out["repeated_substructures"]),
        unpaired=target.count("."))
    return out


def _gaps(e, n):
    """Unpaired counts between consecutive helices around a multiloop (starting after the closing
    pair's 5' base) or along the exterior loop (from the 5' end to the 3' end)."""
    if e.kind == "external":
        marks = [-1] + [x for pr in e.pairs for x in pr] + [n]
        return [marks[k + 1] - marks[k] - 1 for k in range(0, len(marks), 2)]
    (i, j), br = e.pairs[0], e.pairs[1:]
    marks = [i] + [x for pr in br for x in pr] + [j]
    return [marks[k + 1] - marks[k] - 1 for k in range(0, len(marks), 2)]


def _zigzags(helices, helix_of, closes, short):
    """Chains of 2+ bulges along one stem, on alternating strands, joined by helices of <= short pairs."""
    def bulge_side(e):
        (i, j), (p, q) = e.pairs[0], e.pairs[1]
        return "5'" if p - i - 1 > 0 else "3'"
    chains, used = [], set()
    for start in [e for e in closes.values() if e.kind == "bulge"]:
        if start.pairs[0] in used:
            continue
        chain, cur = [start], start
        while True:
            h = helix_of[cur.pairs[1]]
            nxt = closes.get(h.pairs[-1])
            if nxt is None or nxt.kind != "bulge" or len(h.pairs) > short or bulge_side(nxt) == bulge_side(cur):
                break
            chain.append(nxt)
            cur = nxt
        # extend backwards is unnecessary: starts are visited outermost first (sorted elements)
        if len(chain) >= 2:
            chains.append([dict(closing=b.pairs[0], side=bulge_side(b), size=len(b.unpaired)) for b in chain])
            used.update(b.pairs[0] for b in chain)
    return chains


def _repeats(target, pt, min_pairs):
    """Groups of identical closed substructures (same dot-bracket from a pair to its partner) with
    at least min_pairs pairs, occurring 2+ times without overlap; groups whose members all lie
    inside members of a larger reported group are left out."""
    by = {}
    for i, j in enumerate(pt):
        if j > i:
            sub = target[i:j + 1]
            if sub.count("(") >= min_pairs:
                by.setdefault(sub, []).append((i, j))
    groups = []
    for sub, occ in sorted(by.items(), key=lambda x: -len(x[0])):
        occ.sort()
        chosen = []
        for o in occ:  # non-overlapping occurrences
            if all(o[0] > c[1] or o[1] < c[0] for c in chosen):
                chosen.append(o)
        if len(chosen) < 2:
            continue
        inside = lambda o: any(g_o[0] <= o[0] and o[1] <= g_o[1] for g in groups for g_o in g["occurrences"])
        if all(inside(o) for o in chosen):
            continue
        groups.append(dict(substructure_length=len(sub), pairs=sub.count("("), occurrences=chosen))
    return groups
