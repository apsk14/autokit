"""Off-target screen on pre-mRNA, triaged by mismatch count, energy on a pinned footprint.

This replaces `offtarget.py`. Four things changed, each measured rather than argued.

  1. PRE-mRNA, not mature transcripts. RNase H1 is nuclear, so an intronic site is a
     real substrate -- and gapmer hepatotoxicity tracks RNase H1 cleavage of long
     pre-mRNAs (Burel 2016). Measured against a regulatory filing's 20 qRT-PCR-tested
     genes, searching mature transcripts recovered 2; pre-mRNA recovers 9. More to the
     point, of the two confirmed off-targets that have any near-complementary site at
     all, mature recovered one and pre-mRNA recovers both.

  2. FULL-LENGTH FOOTPRINT, not the BLAST alignment. An HSP is a seeded local
     alignment: a 20-mer with 2 mismatches reports as a 14-16 nt perfect segment, and
     ranking on that segment's length mistakes where the mismatches are for how many
     there are. We extend every HSP to the whole ASO footprint on the target and count
     mismatches over all L positions. The three verified footprints all read 2
     mismatches over 20 nt while BLAST called them 14-18 nt alignments.

  3. RAW WORST-CASE ENERGY is the searched objective; mismatch count triages which
     hits get scored and is reported as a descriptor. This is the opposite of the
     first design here, which searched on mismatch count, and it was settled by
     measurement rather than preference.

     Mismatch count fails as an objective for two reasons. It does not survive a
     change of length: the <=2-mismatch class holds 6 genes at L=20 but 345 at L=17
     and 1,667 at L=16 (exhaustive scan, premrna_scan.py), so it stops being an
     actionable list and becomes a statement that short oligos are non-specific.
     And it is not recall-robust: loosening the E-value 100x moves the <=2-mismatch
     count from 283 to 324 (L=17) and 1,105 to 1,401 (L=16), because a complete count
     needs every weak HSP and completeness at L=16 costs ~35M HSPs per query.

     Worst-case energy has neither problem. Measured on four cells across 100x of
     E-value loosening it did not move at all (-30.3, -25.1, -22.3, -40.6 unchanged,
     while gene counts grew by thousands): the hits that set a worst case are the
     strongest binders, which are exactly the ones BLAST reports first. So the axis
     is well-defined at an affordable cutoff where a thresholded count is not.

     Note what this costs. Energy does NOT order the validation set by observed
     knockdown: it puts PDIA5, untested, 5.1 kcal/mol ahead of two genes with
     confirmed knockdown. Of the three near-complementary genes the filing tested,
     the two positives sit at -25.20 and the negative at -21.70, so energy is
     consistent with all three -- but n=3, and binding predicts occupancy while
     cleavage needs more than occupancy.

  4. ENERGY FROM rnaduplex ON THE PINNED FOOTPRINT, not RNAup on a window. RNAup over
     a 420-nt window finds its own site and register, which put every design at -15 to
     -26 kcal/mol against a random-window background of -6.00 (n=30, none below -17).
     With the target restricted to the BLAST-pinned footprint, rnaduplex and RNAup
     agree to 0.35 kcal/mol -- the window was the artifact, not the model. rnaduplex
     is mismatch-aware, which nn_tm is not: nn_tm scores the ASO's own subsequence as
     a perfect duplex and returns the identical value for a perfect on-target and
     every 2-mismatch off-target (spread 0.00 over three verified footprints, against
     rnaduplex's 5.10).

  WORST-CASE, NOT MARGIN. `offtarget.py` reported `worst_dg - on_target_dg` to stop a
  weak binder scoring well by having no off-targets. But potency is already a separate
  objective, so margin makes a strong binder score twice on one property -- the same
  objection that applies to the `ps` axis. Raw worst-case is reported; selectivity is
  carried alongside as a descriptor because that is what filings quote.

  Chemistry: rnaduplex uses RNA:RNA parameters and is blind to sugar and backbone, so
  these energies are for RANKING one molecule's off-targets. Across chemistries the
  offset is roughly constant (~1.7x vs chemistry-aware nn_tm on a 15-PS 5-10-5 gapmer)
  but not guaranteed; `nn_tm_dg` is reported too for the perfect-complement on-target,
  where chemistry matters and mismatches do not exist.

  Gene identities never leave this module. The caller is an agent that must not learn
  what it is targeting.
"""
import os
import re
import subprocess
import sys
import tempfile

import premrna_fasta as PF

DB = os.environ.get("ASO_PREMRNA_DB",
                    "/path/to/LASO/genomes_premrna/blast_db/human_premrna")
BLASTN = os.environ.get("ASO_BLASTN", "/path/to/envs/laso_centralia/bin/blastn")

# WORD SIZE IS INOPERATIVE HERE, and the seeding argument that first motivated it does
# not apply. A length-L query with k mismatches splits into k+1 exact segments whose
# longest is >= ceil((L-k)/(k+1)) -- 6 for L=20,k=2 -- which suggests word_size 6 to
# guarantee seeding. Measured, word_size 7, 6 and 5 give BYTE-IDENTICAL output at this
# E-value, because the binding constraint is not seeding but REPORTING: the weakest HSP
# that survives evalue=1e4 scores 20.3 bits (a 10-nt perfect run), and a short seed's
# extension never reaches that. Loosening the E-value is what changes recall; word_size
# only starts to matter past 1e5, where a single query returns 35M HSPs. Kept at 7 (the
# blastn-short default) because any lower value is measurably a no-op and pretending
# otherwise would put a false sensitivity guarantee in the record.
WORD_SIZE = 7
#: Validated by invariance, not by principle: worst_dg is identical at 1e4, 1e5 and 1e6
#: on four cells, so this is the cheapest cutoff at which the axis is well-defined.
#: A thresholded GENE COUNT is NOT complete at this cutoff -- see note 3 above.
EVALUE = 10000.0
MAX_TARGETS = 20000       # measured to be non-binding at this E-value
MIN_HSP = 10              # seed length floor; the footprint is always full-length
FIELDS = "qseqid qstart qend sstart send sstrand length mismatch bitscore sseqid"

#: mismatch count at or below which a site is treated as a candidate RNase H substrate
MM_SUBSTRATE = 2


def _rc(s):
    return str(s)[::-1].translate(str.maketrans("ACGTUacgtu", "TGCAATGCAA"))


def _blast(queries, timeout=1800):
    """{qid: sequence} -> raw tabular output. One invocation for every query.

    Batching matters: the 2.5 Gb database dominates a single-query run (129 s), and
    one invocation amortises that scan across all queries, which is what makes a
    4,050-cell table affordable at all.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        for qid, seq in queries.items():
            fh.write(f">{qid}\n{seq}\n")
        path = fh.name
    try:
        out = subprocess.run(
            [BLASTN, "-task", "blastn-short", "-query", path, "-db", DB,
             # plus strand only: a minus hit means the transcript carries the ASO's OWN
             # sequence, which the ASO cannot hybridise to. On a 20-mer against the
             # mature database that was 1,744 of 3,789 alignments -- 46% unbindable.
             "-strand", "plus",
             "-word_size", str(WORD_SIZE), "-evalue", str(EVALUE),
             "-max_target_seqs", str(MAX_TARGETS), "-dust", "no", "-soft_masking", "false",
             "-num_threads", str(min(8, os.cpu_count() or 1)),
             "-outfmt", f"6 {FIELDS}"],
            capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(path)
    if out.returncode != 0:
        raise RuntimeError(f"blastn failed ({out.returncode}): {out.stderr[:400]}")
    return out.stdout


RNADUPLEX = os.environ.get("ASO_RNADUPLEX",
                           "/path/to/envs/laso_centralia/bin/RNAduplex")
_DG_RE = re.compile(r"\(\s*(-?\d+\.\d+)\s*\)\s*$")
_DG_CACHE = {}


def _duplex_dg_many(pairs, timeout=600):
    """[(aso, footprint)] -> [dG]. One RNAduplex process for the whole list.

    The tool-registry adapter spawns one process per pair, which measured 3 s per call
    -- startup, not computation, and 20 h across a 4,050-cell table. RNAduplex already
    reads consecutive sequence pairs from stdin, so batching is the same binary with the
    same (absent) flags and the same output parser; spot-checked identical to
    `core.api.rnaduplex` on the verified footprints.
    """
    todo = [p for p in dict.fromkeys(pairs) if p not in _DG_CACHE]
    if todo:
        payload = "".join(f"{a.replace('T', 'U')}\n{b.replace('T', 'U')}\n" for a, b in todo)
        out = subprocess.run([RNADUPLEX], input=payload, capture_output=True,
                             text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError(f"RNAduplex exited {out.returncode}: {out.stderr[:300]}")
        vals = []
        for line in out.stdout.splitlines():
            m = _DG_RE.search(line.strip())
            if m:
                vals.append(float(m.group(1)))
        if len(vals) != len(todo):
            raise RuntimeError(
                f"RNAduplex returned {len(vals)} energies for {len(todo)} pairs")
        for p, v in zip(todo, vals):
            _DG_CACHE[p] = v
    return [_DG_CACHE.get(p) for p in pairs]


def _duplex_dg(aso, footprint):
    """rnaduplex on the pinned footprint. Mismatch-aware; chemistry-blind."""
    return _duplex_dg_many([(aso, footprint)])[0]


def _nn_tm_dg(aso, sugars, ps_linkages):
    """Chemistry-aware nearest-neighbour dG. Perfect complementarity only."""
    if not sugars or not ps_linkages:
        return None
    sys.path.insert(0, "/path/to/LASO")
    try:
        from aso_learn import nn_tm
        return round(float(nn_tm.duplex_dg37(aso, list(sugars), list(ps_linkages))), 2)
    except Exception:
        return None


def _gap_relative(mm_positions, sugars):
    """Where each mismatch falls relative to the DNA gap, in ASO coordinates.

    RNase H1 needs a contiguous duplex across the cleavable gap, so a mismatch inside
    the gap and one in a wing are not the same event even at equal mismatch count.
    Returned as a descriptor; it is NOT yet used for ranking (n=2 confirmed positives).
    """
    if not sugars:
        return None
    gap = [i + 1 for i, s in enumerate(sugars) if str(s).upper() == "DNA"]
    if not gap:
        return None
    lo, hi = min(gap), max(gap)
    out = []
    for p in mm_positions:
        if p < lo:
            out.append(f"wing5(-{lo - p})")
        elif p > hi:
            out.append(f"wing3(+{p - hi})")
        elif p in (lo, hi):
            out.append("gap_edge")
        else:
            out.append(f"gap(+{p - lo + 1})")
    return out


def blast_raw(queries, **kw):
    """Public handle on the raw tabular BLAST output, for analysis and caching.

    `queries` is {qid: ASO sequence}; the reverse complement is taken here, so callers
    pass ASOs rather than target sense strands.
    """
    return _blast({qid: _rc(a) for qid, a in queries.items()}, **kw)


def footprints(aso, blast_out, exclude=(), min_hsp=MIN_HSP):
    """Every gene's best full-length footprint, unscored. Cheap: no energy model.

    Separate from `screen` because recall analysis needs all tens of thousands of
    genes while `screen` only ever scores its top few -- an rnaduplex call per gene
    would cost about an hour per design.
    """
    return _footprints(aso, blast_out, exclude, min_hsp=min_hsp)


def _footprints(aso, blast_out, exclude, min_hsp=MIN_HSP, max_footprints=None,
                actionable_only=False):
    """Raw HSPs -> best full-length footprint per (query, gene).

    An HSP gives the subject coordinate of query position `qstart`, so the subject
    position of query position 1 is `sstart - (qstart - 1)`; the full footprint is the
    L bases from there. Short records and footprints running off a record end are
    dropped rather than padded -- a truncated footprint is not a binding site.

    When `max_footprints` is set, pre-rank HSPs by bitscore DESC and process only the
    top ones. This caps the number of PF.fetch() disk seeks for intronic queries, which
    can produce ~20k hits dominated by repeat sequences.

    When `actionable_only=True`, drop any HSP with more than MM_SUBSTRATE mismatches BEFORE
    ranking by bitscore. Matches build_margin_premrna.py's convention: RNase-H substrates
    need low-mismatch binding, so mm=3+ genes are not meaningful off-targets even if their
    alignment is long enough to carry a high bitscore. Without this gate, bitscore-ranked
    top-K can include a long mm=3 alignment that the published table-build excludes.
    """
    L = len(aso)
    sense = _rc(aso)                 # what a transcript must contain to be bound
    ex = tuple(e.upper() for e in exclude)
    lines = blast_out.splitlines()
    if max_footprints is not None:
        def _bits(ln):
            c = ln.split("\t")
            try: return -float(c[8])
            except Exception: return 0.0
        lines = sorted(lines, key=_bits)
    best = {}
    for line in lines:
        c = line.split("\t")
        if len(c) < 10:
            continue
        qid, qs, qe, ss, se, strand, ln, mm, bits, sid = c
        if strand != "plus" or int(ln) < min_hsp:
            continue
        # Cheap conservative pre-gate: full-footprint mm >= HSP mm (full footprint contains
        # the HSP plus unaligned flanks that can only ADD mismatches), so HSP mm > MM_SUBSTRATE
        # guarantees full mm > MM_SUBSTRATE. Skip without the disk seek. Kills the bulk of
        # intronic candidates (which are dominated by long high-mm alignments to repeats).
        if actionable_only and int(mm) > MM_SUBSTRATE:
            continue
        gid, gene, rec_len, biotype = PF.parse_defline(sid)
        if not gene or any(gene.startswith(e) for e in ex):
            continue
        lo = int(ss) - 1 - (int(qs) - 1)          # 0-indexed start of the full footprint
        if lo < 0 or lo + L > rec_len:
            continue
        key = (qid, gene)
        prev = best.get(key)
        if prev is not None and prev["_lo"] == lo:
            continue
        fp = PF.fetch(gid, lo, lo + L)
        if len(fp) != L:
            continue
        pos = [i + 1 for i, (a, b) in enumerate(zip(fp, sense)) if a != b]
        # Exact gate: full-footprint mm may still exceed the HSP mm due to flank mismatches.
        if actionable_only and len(pos) > MM_SUBSTRATE:
            continue
        cand = {"gene": gene, "biotype": biotype, "footprint": fp,
                "mismatches": len(pos), "mm_target_pos": pos,
                # target position p pairs with ASO position L-p+1
                "mm_aso_pos": [L - p + 1 for p in pos],
                "hsp_len": int(ln), "bits": float(bits), "pos": lo + 1,
                "_lo": lo, "_gid": gid, "_rec_len": rec_len}
        if prev is None or (cand["mismatches"], -cand["bits"]) < (prev["mismatches"], -prev["bits"]):
            best[key] = cand
        if max_footprints is not None and len(best) >= max_footprints:
            break
    return best


def screen(aso, sugars=None, ps_linkages=None, exclude=(), top=5,
           on_target_site=None, blast_out=None, max_score=40, max_footprints=None,
           actionable_only=False):
    """Worst-case off-target for one ASO. See `screen_many` for the batched form."""
    res = screen_many({"q": (aso, on_target_site)}, sugars=sugars,
                      ps_linkages=ps_linkages, exclude=exclude, top=top,
                      blast_out=blast_out, max_score=max_score,
                      max_footprints=max_footprints, actionable_only=actionable_only)
    return res["q"]


def screen_many(designs, sugars=None, ps_linkages=None, exclude=(), top=5,
                blast_out=None, progress=None, max_score=40, max_footprints=None,
                actionable_only=False):
    """{qid: (aso, on_target_site)} -> {qid: result}. One BLAST for all of them.

    Every ASO must be the same length (the footprint extension is length-indexed per
    query, so mixed lengths are fine; the per-query L is taken from its own sequence).
    """
    queries = {qid: _rc(aso) for qid, (aso, _on) in designs.items()}
    raw = blast_out if blast_out is not None else _blast(queries)

    # Group HSPs by query so each is extended against its own length.
    by_q = {}
    for line in raw.splitlines():
        qid = line.split("\t", 1)[0]
        by_q.setdefault(qid, []).append(line)

    # PASS 1 -- extend footprints for every design and collect the energy calls, so the
    # whole chunk goes through RNAduplex in one process rather than one process per pair.
    plan = {}
    for n, (qid, (aso, on_site)) in enumerate(designs.items(), 1):
        aso = str(aso).upper().replace("U", "T")
        fps = _footprints(aso, "\n".join(by_q.get(qid, [])), exclude,
                          max_footprints=max_footprints,
                          actionable_only=actionable_only)
        rows = sorted(fps.values(), key=lambda h: (h["mismatches"], -h["bits"]))
        # Score EVERY hit in the actionable mismatch class, not the first `top` by
        # bitscore. Bitscore orders HSPs, and an HSP's length depends on where the
        # mismatches fall rather than how many there are, so a bitscore-ranked top-5
        # can drop a genuine <=2-mismatch gene and understate the worst case. The
        # published reference site has six such genes, so a top-5 cut would have missed one.
        act = [h for h in rows if h["mismatches"] <= MM_SUBSTRATE][:max_score]
        shown = act + [h for h in rows[:top] if h not in act]
        plan[qid] = (aso, on_site, rows, act, shown)
        if progress and n % progress == 0:
            print(f"  ... {n}/{len(designs)} footprints extended", file=sys.stderr, flush=True)

    pairs = []
    for aso, on_site, _rows, _act, shown in plan.values():
        pairs += [(aso, h["footprint"]) for h in shown]
        if on_site:
            pairs.append((aso, str(on_site).upper().replace("U", "T")))
    _duplex_dg_many(pairs)

    # PASS 2 -- every energy is now cached, so this is pure assembly.
    out = {}
    for qid, (aso, on_site, rows, act, shown) in plan.items():
        for h in shown:
            h["dg"] = _duplex_dg(aso, h["footprint"])
            h["mm_vs_gap"] = _gap_relative(h["mm_aso_pos"], sugars)
        # worst case over the ACTIONABLE class when there is one, else over the top few
        pool = act if act else shown
        scored = [h for h in pool if h.get("dg") is not None]
        worst = min(scored, key=lambda h: h["dg"]) if scored else None
        on_dg = _duplex_dg(aso, str(on_site).upper().replace("U", "T")) if on_site else None
        best_mm = rows[0]["mismatches"] if rows else None
        out[qid] = {
            # THE SEARCHED OBJECTIVE. Raw worst-case off-target duplex energy, kcal/mol.
            # HIGHER (less negative) is better. Recall-robust: invariant over 100x of
            # E-value loosening. Not margin -- subtracting the on-target would make a
            # strong binder score twice on a property potency already scores.
            "worst_dg": None if worst is None else round(worst["dg"], 2),
            # Descriptors. best_offtarget_mm is interpretable but coarse and
            # length-dependent; n_substrate_genes is NOT complete at this E-value for
            # L<=17 and must not be used as an objective. See note 3 in the docstring.
            "best_offtarget_mm": best_mm,
            "n_substrate_genes": sum(1 for h in rows if h["mismatches"] <= MM_SUBSTRATE),
            "worst_dg_mm": None if worst is None else worst["mismatches"],
            "on_target_dg": None if on_dg is None else round(on_dg, 2),
            "selectivity": (None if (worst is None or on_dg is None)
                            else round(worst["dg"] - on_dg, 2)),
            "on_target_nn_tm": _nn_tm_dg(aso, sugars, ps_linkages),
            "n_genes_hit": len(rows),
            "detail": [{k: v for k, v in h.items() if not k.startswith("_")}
                       for h in shown],
        }
    return out


#: What a hit may tell the agent: how much of ITS OWN molecule is promiscuous and how
#: hard the off-target binds. Dropped are `gene`/`biotype`/`pos` (identity outright) and
#: `footprint`/`mm_target_pos` -- the footprint is the off-target's genomic sequence, and
#: an agent holding it could identify the locus from internal knowledge alone.
AGENT_VISIBLE = ("mismatches", "mm_aso_pos", "mm_vs_gap", "hsp_len", "bits", "dg")


def anonymise(result):
    """Strip target identity and target sequence for anything the search agent sees."""
    r = {k: v for k, v in result.items() if k != "detail"}
    r["detail"] = [{k: h[k] for k in AGENT_VISIBLE if k in h}
                   for h in result.get("detail", [])]
    return r
