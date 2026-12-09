"""Random access into the GENCODE pre-mRNA FASTA (2.52 GB).

The BLAST database was built without -parse_seqids, so `blastdbcmd` cannot retrieve
by accession ("DB contains no accession info"). Streaming the FASTA in Python to find
one record takes >115 s, which is not affordable per hit. So we index byte offsets
once and seek.

The index is built with `grep -b "^>"`, which reports the byte offset of every defline
at C speed; the sequence then starts at offset + len(defline_line). Records are hard
wrapped at a constant width, so base `p` of a record sits at `seq_off + p + p//W`.

Deflines are gene-level, not transcript-level:
    >ENSG00000142168.15|ENSG00000142168.15|-|-|GENE|GENE|9266|protein_coding|
     0                  1                  2 3 4    5    6    7
Gene symbol is field 4 (== 5), length field 6, biotype field 7.

Sequence is soft-masked (lowercase = RepeatMasker), so every fetch upper-cases.
"""
import os
import pickle
import subprocess

FASTA = os.environ.get(
    "ASO_PREMRNA_FASTA", "/path/to/LASO/genomes_premrna/gencode.v47.premrna.fa")
IDX = FASTA + ".offsets.pkl"
WIDTH = 60                      # verified at build time; a mismatch raises


def parse_defline(sseqid):
    """'ENSG...|ENSG...|-|-|GENE|GENE|len|biotype|' -> (gene_id, gene, length, biotype)."""
    p = str(sseqid).split("|")
    return (p[0] if p else "",
            (p[4].upper() if len(p) > 4 else ""),
            (int(p[6]) if len(p) > 6 and p[6].isdigit() else 0),
            (p[7] if len(p) > 7 else ""))


def build(fasta=FASTA, out=IDX, verbose=False):
    """gene_id (version stripped) -> (sequence byte offset, record length)."""
    proc = subprocess.Popen(["grep", "-b", "^>", fasta],
                            stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    idx = {}
    for line in proc.stdout:
        off, _, defline = line.rstrip("\n").partition(":")
        gid, _gene, ln, _bt = parse_defline(defline[1:])
        # +1 for the newline that terminates the defline
        idx[gid.split(".")[0]] = (int(off) + len(defline) + 1, ln)
    proc.wait()
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"grep failed ({proc.returncode}) over {fasta}")
    if not idx:
        raise RuntimeError(f"no deflines found in {fasta}")
    _verify_width(fasta, idx)
    if out:
        with open(out, "wb") as fh:
            pickle.dump(idx, fh, protocol=4)
    if verbose:
        print(f"indexed {len(idx)} records -> {out}")
    return idx


def _verify_width(fasta, idx):
    """A wrong WIDTH silently returns shifted sequence, so check it rather than assume."""
    gid, (off, ln) = next(iter(idx.items()))
    if ln <= WIDTH:
        return
    with open(fasta, "rb") as fh:
        fh.seek(off)
        first = fh.readline()
    w = len(first.rstrip(b"\n"))
    if w != WIDTH:
        raise RuntimeError(f"{fasta} is wrapped at {w}, not WIDTH={WIDTH}")


_CACHE = {}


def index():
    if not _CACHE:
        if os.path.exists(IDX):
            with open(IDX, "rb") as fh:
                _CACHE.update(pickle.load(fh))
        else:
            _CACHE.update(build())
    return _CACHE


_FH = None


def _handle():
    """One long-lived handle. Re-opening per fetch cost 1.2 ms of the 1.3 ms call,
    which is 21 s per design across ~17,500 hits and dominated the screen."""
    global _FH
    if _FH is None or _FH.closed:
        _FH = open(FASTA, "rb")
    return _FH


def fetch(gene_id, lo, hi):
    """Bases [lo, hi) of a record, 0-indexed and clamped. '' if the id is unknown.

    Returns upper-case DNA. Shorter than hi-lo at a record end -- the caller must
    check the length before treating it as a full-length footprint.
    """
    ix = index()
    rec = ix.get(str(gene_id).split(".")[0])
    if rec is None:
        return ""
    off, ln = rec
    lo, hi = max(0, int(lo)), min(int(ln), int(hi))
    if hi <= lo:
        return ""
    need = hi - lo
    start = off + lo + lo // WIDTH
    nbytes = need + need // WIDTH + 4          # slack for the newlines spanned
    fh = _handle()
    fh.seek(start)
    raw = fh.read(nbytes)
    return raw.replace(b"\n", b"")[:need].decode("ascii", "ignore").upper()


def record(gene_id):
    """A whole record as upper-case DNA. For exhaustive scans, not for per-hit use."""
    ix = index()
    rec = ix.get(str(gene_id).split(".")[0])
    return "" if rec is None else fetch(gene_id, 0, rec[1])


if __name__ == "__main__":
    import sys
    build(verbose=True)
    # Spot-check against a hit verified by streaming the FASTA: the known gene's own site.
    ix = index()
    probe = [g for g in ("ENSG00000142168",) if g in ix]
    if probe:
        got = fetch(probe[0], 8964, 8984)
        print(f"probe 8965-8984 = {got}   (expect AGCTGTAGAAATGTATCCTG)")
        if got != "AGCTGTAGAAATGTATCCTG":
            print("INDEX CHECK FAILED", file=sys.stderr)
            sys.exit(1)
    print("ok")
