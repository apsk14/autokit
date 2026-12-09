"""Batch BLAST off-target precompute over all unique ASOs in ASO Atlas.

For each unique ASO sequence:
  - reverse-complement
  - one big batched blastn invocation against GENCODE v47 transcriptome
  - parse tabular output
  - aggregate per-ASO: n_hits, max_bitscore, sum_bitscore, n_perfect_matches
    + per-hit list of (transcript_id, gene_name, bitscore, pident, length)

The "on-target" gene is NOT filtered at precompute time — we save all hits with
gene-name metadata, and the consumer filters out the row's intended target gene
at use time. This keeps the cache row-independent (one entry per unique ASO).

Usage:
    python -m aso_learn.precompute_offtarget --smoke    # 1k-ASO test
    python -m aso_learn.precompute_offtarget            # full 155k
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from aso_learn.paths import CACHE_DIR

import pandas as pd

OFFTARGET_CACHE = CACHE_DIR / ".offtarget_v1.pkl"
TX2GENE_CACHE   = CACHE_DIR / ".gencode_tx2gene.pkl"
DATA_PKL        = CACHE_DIR / ".exact_seed1_split.pkl"

_BASE           = os.environ.get("LASO_BASE", "/path/to/base")   # set LASO_BASE to a fast local disk
GENCODE_FASTA   = f"{_BASE}/LASO/genomes/gencode.v47.transcripts.fa"
BLAST_DB        = f"{_BASE}/LASO/genomes/blast_db/human_transcriptome"
BLASTN          = os.environ.get("LASO_BLASTN", f"{_BASE}/envs/laso_centralia/bin/blastn")

# BLAST params tuned for short-query off-target finding.
# - task=blastn-short: small word-size + low ungapped extension threshold for 20-mers
# - word_size=7: catches medium-sensitivity matches (default for blastn-short)
# - evalue=10.0: lenient so we don't miss biologically meaningful 14-16 nt matches
# - max_target_seqs: per query, return up to N hits ordered by evalue
# - strand=plus: ASO revcomp matches transcript plus strand = ASO complementary to it
BLAST_OUTFMT = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore"
BLAST_FIELDS = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
                "qstart", "qend", "sstart", "send", "evalue", "bitscore"]


def revcomp(seq: str) -> str:
    comp = str.maketrans("ACGUTacgut", "TGCAAtgcaa")
    return seq.upper().replace("U", "T").translate(comp)[::-1]


def build_tx2gene_map(fasta_path: str = GENCODE_FASTA) -> dict[str, str]:
    """One-time scan of GENCODE FASTA headers to build transcript_id → gene_name.
    GENCODE header format:  >ENST00000456328.2|ENSG00000223972.6|...|DDX11L1-202|DDX11L1|1657|...
    Field 0 = transcript ID, field 5 = gene name (HGNC symbol).
    """
    if TX2GENE_CACHE.exists():
        return pickle.load(open(TX2GENE_CACHE, "rb"))
    print(f"building tx2gene map from {fasta_path} ...", flush=True)
    tx2gene: dict[str, str] = {}
    t0 = time.time()
    with open(fasta_path) as f:
        for line in f:
            if not line.startswith(">"):
                continue
            parts = line[1:].split("|")
            if len(parts) >= 6:
                tx2gene[parts[0]] = parts[5]
    print(f"  parsed {len(tx2gene)} transcripts in {time.time()-t0:.0f}s", flush=True)
    pickle.dump(tx2gene, open(TX2GENE_CACHE, "wb"))
    return tx2gene


def write_query_fasta(asos: list[str], out_path: Path) -> dict[str, str]:
    """Write a multi-FASTA of reverse-complement queries. Returns query_id → aso_seq map."""
    qid_to_aso = {}
    with open(out_path, "w") as fh:
        for i, aso in enumerate(asos):
            qid = f"q{i:07d}"
            qid_to_aso[qid] = aso
            fh.write(f">{qid}\n{revcomp(aso)}\n")
    return qid_to_aso


def run_blastn_batch(query_fasta: Path, out_tsv: Path,
                     word_size: int = 7,
                     evalue: float = 10.0,
                     max_target_seqs: int = 500,
                     num_threads: int = 16) -> tuple[float, int]:
    """Run blastn-short with the batched multi-FASTA query. Returns (elapsed_sec, n_hits)."""
    cmd = [
        BLASTN,
        "-task", "blastn-short",
        "-query", str(query_fasta),
        "-db", BLAST_DB,
        "-out", str(out_tsv),
        "-outfmt", BLAST_OUTFMT,
        "-evalue", str(evalue),
        "-word_size", str(word_size),
        "-max_target_seqs", str(max_target_seqs),
        "-strand", "plus",
        "-num_threads", str(num_threads),
    ]
    t0 = time.time()
    print(f"  cmd: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"blastn failed:\n{r.stderr}")
    elapsed = time.time() - t0
    # Count rows
    n_rows = 0
    with open(out_tsv) as f:
        for _ in f:
            n_rows += 1
    return elapsed, n_rows


def parse_and_aggregate(tsv_path: Path, qid_to_aso: dict[str, str], tx2gene: dict[str, str]) -> dict:
    """Parse blastn tabular output and aggregate per-ASO."""
    by_aso: dict[str, dict] = {}
    # init empty result for every queried ASO (so we can record "no hits" too)
    for aso in qid_to_aso.values():
        by_aso[aso] = {"hits": [], "n_hits": 0, "max_bitscore": 0.0,
                       "sum_bitscore": 0.0, "n_perfect_matches": 0}
    # parse hits
    re_tx = re.compile(r"^(ENST[0-9]+\.[0-9]+)")
    with open(tsv_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(BLAST_FIELDS):
                continue
            row = dict(zip(BLAST_FIELDS, parts))
            qid = row["qseqid"]
            aso = qid_to_aso.get(qid)
            if aso is None:
                continue
            # GENCODE sseqid is pipe-delimited; the transcript_id is its FASTA header,
            # which BLAST stores as e.g. "ENST00000456328.2|ENSG..." — but with default
            # parsing it usually returns just the first field. Be defensive.
            sseqid = row["sseqid"]
            m = re_tx.match(sseqid)
            tx_id = m.group(1) if m else sseqid.split("|")[0]
            gene = tx2gene.get(tx_id, "")
            pident = float(row["pident"])
            length = int(row["length"])
            bits = float(row["bitscore"])
            by_aso[aso]["hits"].append({"tx": tx_id, "gene": gene,
                                        "pident": pident, "length": length, "bitscore": bits})
            by_aso[aso]["n_hits"] += 1
            by_aso[aso]["max_bitscore"] = max(by_aso[aso]["max_bitscore"], bits)
            by_aso[aso]["sum_bitscore"] += bits
            if pident >= 100.0 and length >= 18:
                by_aso[aso]["n_perfect_matches"] += 1
    return by_aso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="run on a 1000-ASO sample to validate runtime + output")
    ap.add_argument("--n-smoke", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--word-size", type=int, default=7)
    ap.add_argument("--evalue", type=float, default=10.0)
    args = ap.parse_args()

    tx2gene = build_tx2gene_map()

    df = pickle.load(open(DATA_PKL, "rb"))
    asos = sorted(df["aso_sequence_5_to_3"].dropna().astype(str).unique())
    print(f"unique ASOs in dataset: {len(asos)}", flush=True)

    if args.smoke:
        asos = asos[: args.n_smoke]
        print(f"SMOKE TEST: {len(asos)} ASOs", flush=True)

    # 1. Write query multi-FASTA
    work = Path("/tmp/offtarget_batch")
    work.mkdir(exist_ok=True)
    qfa  = work / f"{'smoke' if args.smoke else 'all'}.queries.fa"
    out  = work / f"{'smoke' if args.smoke else 'all'}.blast.tsv"
    print(f"writing {len(asos)} reverse-complement queries to {qfa} ...", flush=True)
    qid_to_aso = write_query_fasta(asos, qfa)

    # 2. Run blastn
    print(f"running batched blastn-short (word_size={args.word_size}, evalue={args.evalue}, "
          f"threads={args.threads}) ...", flush=True)
    elapsed, n_rows = run_blastn_batch(qfa, out, word_size=args.word_size,
                                       evalue=args.evalue, num_threads=args.threads)
    print(f"  blastn complete in {elapsed:.1f}s; raw hits: {n_rows}", flush=True)

    # 3. Parse + aggregate
    print(f"parsing + aggregating ...", flush=True)
    by_aso = parse_and_aggregate(out, qid_to_aso, tx2gene)

    # Stats
    n_with_hits = sum(1 for r in by_aso.values() if r["n_hits"] > 0)
    n_with_perfect = sum(1 for r in by_aso.values() if r["n_perfect_matches"] > 0)
    median_hits = sorted(r["n_hits"] for r in by_aso.values())[len(by_aso)//2]
    max_hits = max((r["n_hits"] for r in by_aso.values()), default=0)
    print(f"  {n_with_hits}/{len(by_aso)} ASOs with >=1 hit  ({n_with_hits/len(by_aso):.1%})", flush=True)
    print(f"  {n_with_perfect}/{len(by_aso)} ASOs with >=1 perfect 18-mer+ match  ({n_with_perfect/len(by_aso):.1%})", flush=True)
    print(f"  median n_hits per ASO: {median_hits}; max: {max_hits}", flush=True)

    # 4. Save cache
    cache_path = (work / "smoke_cache.pkl") if args.smoke else OFFTARGET_CACHE
    pickle.dump({"asos": by_aso, "params": vars(args)}, open(cache_path, "wb"))
    print(f"saved {len(by_aso)} entries to {cache_path}", flush=True)


if __name__ == "__main__":
    main()
