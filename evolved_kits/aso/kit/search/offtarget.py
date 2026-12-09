"""Off-target severity for an invented ASO, with the strand bug fixed.

Why this exists rather than `core.api.offtarget_blast`.

  1. STRAND. `blastn` defaults to `-strand both`, so the adapter's
     `_reverse_complement(aso)` changes which strand a hit is LABELLED on, not
     which hits come back. Measured on a 20-mer: 3,789 alignments, 2,045 plus
     and 1,744 minus. A minus hit means the transcript carries the ASO's own
     sequence, which the ASO cannot hybridise to. 46% of the adapter's
     `n_offtarget_hits` is unbindable. We keep plus only.

  2. SEVERITY. The adapter's `best_offtarget_identity` is percent over the
     alignment, so a perfect 14-mer and a perfect 20-mer both read 100.0. It
     cannot rank. We score each hit by duplex free energy instead.

  3. SPANS. BLAST reports qstart/qend and the adapter parses then discards
     them. They are the only thing that says WHICH PART of the molecule is
     promiscuous. Note the query is rc(ASO), so a query coordinate q maps to
     ASO position L - q + 1; this module returns ASO coordinates, 1-indexed.

  4. NAMES. Gene identities never leave this module. The caller is an agent
     that must not learn what it is targeting.
"""
import os, re, subprocess, sys, tempfile
from functools import lru_cache

FASTA = os.environ.get("ASO_BLAST_FASTA",
    "/path/to/ribovolve/aso/tool_home/artifacts/offtarget_blast/gencode.v47.transcripts.fa")
IDX = FASTA + ".offsets.pkl"
FLANK = 200          # converged by +/-100 (measured); 200 matches the original pipeline

DB = os.environ.get("ASO_BLAST_DB",
    "/path/to/ribovolve/aso/tool_home/artifacts/offtarget_blast/blast_db/human_transcriptome")
BLASTN = os.environ.get("ASO_BLASTN", "/path/to/envs/laso_centralia/bin/blastn")
FIELDS = "qstart qend sstart send sstrand pident length mismatch bitscore sseqid sseq"
MIN_LEN = 12


def _rc(s):
    return s[::-1].translate(str.maketrans("ACGTU", "TGCAA"))


def _gene(sseqid):
    """GENCODE defline: ENST|ENSG|OTTHUMG|OTTHUMT|name-205|NAME|len|biotype|"""
    parts = str(sseqid).split("|")
    return parts[5].upper() if len(parts) > 5 else ""


@lru_cache(maxsize=4096)
def _blast(query):
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        fh.write(f">q\n{query}\n")
        path = fh.name
    try:
        out = subprocess.run(
            [BLASTN, "-task", "blastn-short", "-query", path, "-db", DB,
             # Ask BLAST for the plus strand only, rather than filtering afterwards.
             # A minus hit means the transcript carries the ASO's OWN sequence, which it
             # cannot hybridise to; on a 20-mer that was 1,744 of 3,789 alignments. The
             # original aso_design/tools/off_target.py passed this flag; it was dropped
             # when the tool was wrapped, which is how the unbindable half crept back in.
             "-strand", "plus",
             "-word_size", "7", "-perc_identity", "75", "-evalue", "1000",
             "-max_target_seqs", "5000", "-outfmt", f"6 {FIELDS}"],
            capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(path)
    if out.returncode != 0:
        raise RuntimeError(f"blastn failed ({out.returncode}): {out.stderr[:300]}")
    return out.stdout


def offtarget(aso, sugars=None, backbone=None, exclude=(), top=5, dg_fn=None,
              on_target_site=None, min_len=MIN_LEN):
    """Worst-case off-target duplex energy over the `top` strongest hits.

    `exclude` is matched as a PREFIX on the gene symbol, so a gene, its pseudogenes
    and its antisense partner all drop out together. It defaults to EMPTY: the
    on-target gene is the caller's to name, and a default here would put a gene
    symbol in a file the kit ships. Exact-match exclusion would keep the
    pseudogenes and call them off-targets.
    """
    aso = str(aso).upper().replace("U", "T")
    L = len(aso)
    query = _rc(aso)                      # what a transcript must contain to be bound
    ex = tuple(e.upper() for e in exclude)

    best = {}                             # gene -> best alignment, so top-5 is 5 GENES
    for line in _blast(query).splitlines():
        c = line.split("\t")
        if len(c) < 11:
            continue
        qs, qe, ss, se, strand, pid, ln, mm, bits, sid, sseq = c
        if strand != "plus":              # (1) the ASO cannot bind a minus hit
            continue
        if int(ln) < min_len:
            continue
        g = _gene(sid)
        if g and any(g.startswith(e) for e in ex):   # (4) intended locus + relatives
            continue
        b = float(bits)
        if g not in best or b > best[g]["bits"]:
            # (3) query coords -> ASO coords; query is rc(ASO) so the span flips
            a0, a1 = L - int(qe) + 1, L - int(qs) + 1
            best[g] = {"bits": b, "aso_start": a0, "aso_end": a1,
                       "length": int(ln), "mismatches": int(mm),
                       "identity": float(pid), "sseq": sseq.replace("-", ""),
                       "tid": sid.split("|")[0], "ss": int(ss), "se": int(se)}

    # Collapse to distinct BINDING MODES, not distinct genes. One shared motif in
    # five paralogues was five identical rows -- same span, same mismatches, same
    # energy -- which reads as five findings and is one. Grouping them and carrying
    # n_genes keeps the breadth (how promiscuous this span is) without naming anything.
    groups = {}
    for h in best.values():
        k = (h["aso_start"], h["aso_end"], h["length"], h["mismatches"])
        g = groups.setdefault(k, {"n_genes": 0, "bits": 0.0, "sseq": h["sseq"],
                                  "tid": h["tid"], "ss": h["ss"], "se": h["se"]})
        g["n_genes"] += 1
        if h["bits"] > g["bits"]:
            g.update(bits=h["bits"], sseq=h["sseq"], tid=h["tid"], ss=h["ss"], se=h["se"])
    hits = sorted(({**v, "key": k} for k, v in groups.items()),
                  key=lambda h: -h["bits"])[:top]

    dg_fn = dg_fn or (lambda a, w, sg, bb: _accessible_dg(a, w))
    detail = []
    for h in hits:
        a0, a1, ln, mm = h["key"]
        # Score the site IN CONTEXT. A bare aligned fragment has no structure to
        # open, so it reports no accessibility cost and overstates bindability by
        # ~6 kcal/mol. Falls back to the fragment if the transcript is not indexed.
        win = _fetch(h["tid"], max(0, h["ss"] - 1 - FLANK), h["se"] + FLANK)
        dg = dg_fn(aso, win or h["sseq"], sugars, backbone)
        detail.append({"aso_span": [a0, a1], "length": ln, "mismatches": mm,
                       "n_genes": h["n_genes"],
                       "dg": None if dg is None else round(float(dg), 2)})
    vals = [d["dg"] for d in detail if d["dg"] is not None]
    worst = min(vals) if vals else 0.0

    # SELECTIVITY MARGIN, not raw worst-case energy. Raw worst_dg rewards a molecule
    # that binds nothing: design a weak binder and it has no off-targets. Potency was
    # the only thing pushing back, which is a perverse incentive to leave in an
    # objective. The margin is on-target minus worst off-target, so it is scale-free
    # and cannot be gamed by weakening the molecule -- a weak binder loses on-target
    # energy just as fast.
    on_dg = dg_fn(aso, on_target_site, sugars, backbone) if on_target_site else None
    margin = None if on_dg is None else round(float(worst) - float(on_dg), 2)
    return {"margin": margin, "on_target_dg": None if on_dg is None else round(float(on_dg), 2),
            "worst_dg": worst, "n_scored": len(detail), "detail": detail}


def _default_dg(aso, site, sugars, backbone):
    """Duplex energy of the ASO against the off-target site. Chemistry-aware."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "toolkits", "core_api"))
    from core import api as A
    r = A.rnaduplex(aso, site, sugars, backbone) or {}
    for k in ("dG", "dg", "energy", "mfe"):
        if r.get(k) is not None:
            return float(r[k])
    return None


# ---------------------------------------------------------------- accessibility

def _index():
    """transcript_id -> (byte offset, line width) for random access into the FASTA.

    Built once (one pass over 613 MB), then reused. The BLAST database was made
    without -parse_seqids, so blastdbcmd cannot retrieve by accession; and an awk
    scan per hit is seconds x 5 hits x 300 candidates, which is not affordable.
    """
    import pickle as _p
    if os.path.exists(IDX):
        with open(IDX, "rb") as fh:
            return _p.load(fh)
    idx, off = {}, 0
    with open(FASTA, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                idx[line[1:].split(b"|")[0].split(b".")[0].decode()] = off + len(line)
            off += len(line)
    with open(IDX, "wb") as fh:
        _p.dump(idx, fh)
    return idx


_IDXC = {}


def _fetch(tid, lo, hi):
    """transcript[lo:hi], 0-indexed, clamped. Empty string if unknown."""
    if not _IDXC:
        _IDXC.update(_index())
    off = _IDXC.get(str(tid).split(".")[0])   # index is keyed without the version suffix
    if off is None:
        return ""
    with open(FASTA, "rb") as fh:
        fh.seek(off)
        raw = fh.read(int(hi * 1.1) + 4096).decode("ascii", "ignore")
    out = []
    for line in raw.split("\n"):
        if line.startswith(">"):
            break
        out.append(line.strip())
    return "".join(out)[lo:hi].upper().replace("U", "T")


@lru_cache(maxsize=20000)
def _accessible_dg(aso, window):
    """RNAup total energy: hybridisation PLUS the cost of opening the site.

    Scoring a bare aligned fragment reports no opening cost, because an 18-nt
    fragment has no structure to open. In native context the same site costs
    about 10 kcal/mol to expose, so the bare number overstates how bindable the
    off-target is. Measured on a real hit: -21.4 bare, -15.5 in context, flat
    from +/-100 nt outward.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "toolkits", "core_api"))
    from core import api as A
    u = A.rnaup(aso, window) or {}
    v = u.get("total_energy")
    return None if v is None else float(v)
