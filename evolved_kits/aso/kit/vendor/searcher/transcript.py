"""Transcript resource: the target sequence + coordinate/region machinery the searcher navigates.

Holds the VERIFIED pre-mRNA (genomic) and mature (cdna) sequences (fetched from Ensembl and
checked against the dataset: ASO == revcomp(pre_mrna[start:start+len]) for every measured ASO).
Everything is in the dataset's pre-mRNA coordinate system (5'->3', transcript orientation).

The searcher works in pre-mRNA indices: it proposes a start position, and this resource yields the
target site, the ASO (antisense = reverse complement), the local window, and region annotation.
The full 486k sequence lives here, never in the agent's context -- the agent touches it only through
tools (motif search, region features, subsequence) that return small results.
"""
import json
import os

_COMP = {"A": "U", "U": "A", "G": "C", "C": "G", "N": "N"}


def _rna(s):
    return s.upper().replace("T", "U")


def revcomp(s):
    return "".join(_COMP[b] for b in reversed(s.upper()))


class Transcript:
    def __init__(self, pre_mrna, mature_mrna, card):
        self.pre = _rna(pre_mrna)
        self.mature = _rna(mature_mrna)
        self.card = card
        self.gene = card["gene"]
        self.transcript_id = card["transcript_id"]
        self.aso_len = int(card.get("aso_len", 16))
        self.exons = [tuple(e) for e in card["exons_in_pre_mrna"]]
        self.cds_mature = tuple(card["cds_in_mature_mrna"])
        assert len(self.pre) == card["pre_mrna_len"], "pre-mRNA length mismatch vs card"
        assert len(self.mature) == card["mature_mrna_len"], "mature length mismatch vs card"
        self._exon_cum = []
        acc = 0
        for a, b in self.exons:
            self._exon_cum.append(acc)
            acc += (b - a)
        self._splice_sites = sorted({a for a, _ in self.exons} | {b for _, b in self.exons})

    def n_positions(self):
        return len(self.pre) - self.aso_len + 1

    def site(self, pos, length=None):
        length = length or self.aso_len
        return self.pre[pos:pos + length]

    def aso(self, pos, length=None):
        """The antisense oligo targeting this site = reverse complement of the target."""
        return revcomp(self.site(pos, length))

    def window(self, pos, length=None, half=150):
        """316-nt local pre-mRNA window centered on the site (matches the dataset rna_context)."""
        length = length or self.aso_len
        lo, hi = max(0, pos - half), pos + length + half
        return self.pre[lo:hi]

    def _exon_index(self, pos):
        for i, (a, b) in enumerate(self.exons):
            if a <= pos < b:
                return i
        return None

    def is_exonic(self, pos):
        return self._exon_index(pos) is not None

    def mature_pos(self, pos):
        """Mature-mRNA coordinate of a pre-mRNA position (None if intronic)."""
        i = self._exon_index(pos)
        if i is None:
            return None
        a, _ = self.exons[i]
        return self._exon_cum[i] + (pos - a)

    def region(self, pos):
        """'intron' | '5UTR' | 'CDS' | '3UTR' for the site START position."""
        mp = self.mature_pos(pos)
        if mp is None:
            return "intron"
        c0, c1 = self.cds_mature
        if mp < c0:
            return "5UTR"
        if mp < c1:
            return "CDS"
        return "3UTR"

    def dist_to_splice(self, pos):
        return min(abs(pos - s) for s in self._splice_sites)

    # --- mature-mRNA restriction: only allow ASOs that lie ENTIRELY within one exon ---
    def exon_pos_ranges(self, length=None):
        """Pre-mRNA start-position ranges [start, end] (inclusive) where an ASO of `length`
        fits entirely within a single exon (targets the mature mRNA, no intron crossing)."""
        length = length or self.aso_len
        return [(a, b - length) for (a, b) in self.exons if b - a >= length]

    def valid_positions(self, length=None):
        """All pre-mRNA start positions whose ASO of `length` is fully exonic (mature target)."""
        return [p for (a, b) in self.exon_pos_ranges(length) for p in range(a, b + 1)]

    def snap_exonic(self, pos, length=None):
        """Nearest start position whose ASO fits within one exon; None if no exon is long enough."""
        ranges = self.exon_pos_ranges(length)
        if not ranges:
            return None
        cand = [min(max(pos, a), b) for (a, b) in ranges]      # clamp into each exon range
        return min(cand, key=lambda c: abs(c - pos))

    @classmethod
    def load(cls, target_dir):
        import glob
        card = json.load(open(os.path.join(target_dir, "target_card.json")))

        def _read(kind):                                  # gene-agnostic: genomic.txt or *_genomic.txt
            cands = [os.path.join(target_dir, f"{kind}.txt")] + glob.glob(os.path.join(target_dir, f"*_{kind}.txt"))
            for p in cands:
                if os.path.exists(p):
                    return open(p).read().strip()
            raise FileNotFoundError(f"no {kind} sequence in {target_dir}")

        return cls(_read("genomic"), _read("cdna"), card)


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    t = Transcript.load(os.path.join(HERE, "cache", "psd3"))
    print(f"{t.gene} {t.transcript_id}: pre={len(t.pre)} mature={len(t.mature)} positions={t.n_positions()}")
    p = 212381
    print(f"pos {p}: aso={t.aso(p)} region={t.region(p)} exonic={t.is_exonic(p)} "
          f"mature_pos={t.mature_pos(p)} dist_splice={t.dist_to_splice(p)}")
    import numpy as np
    from collections import Counter
    rng = np.random.default_rng(0)
    samp = rng.integers(0, t.n_positions(), 4000)
    print("region mix over 4000 random positions:", dict(Counter(t.region(int(p)) for p in samp)))
