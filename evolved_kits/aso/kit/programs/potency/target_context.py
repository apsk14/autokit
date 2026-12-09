"""Transcript-processing geometry, without gene or transcript identity.

An intronic RNA substrate disappears when it is spliced. Distance to the
nearest splice site loses the direction of processing and the intron's scale;
retain both ends separately. Exon length, edge overlap and terminal-exon
membership distinguish substrates that survive processing. Effects are learned
from within-screen comparisons, rather than assigning a universal sign.
"""
import math
import numpy as np


def site_offset(aso, window, target=None):
    """Find the complementary site even in boundary-truncated RNA windows."""
    s = str(aso).upper().replace('T', 'U')
    w = str(window).upper().replace('T', 'U')
    site = s.translate(str.maketrans('ACGU', 'UGCA'))[::-1]
    expected = max(0, (len(w) - len(s)) // 2)
    t = target if isinstance(target, dict) else {}
    frame = 'pre_mrna' if str(t.get('substrate', '')).lower().startswith('pre') else 'mature_mrna'
    coordinates = t.get('binding_in_' + frame)
    if isinstance(coordinates, (list, tuple)) and coordinates and coordinates[0] is not None:
        try:
            expected = min(150, max(0, int(coordinates[0])))
        except (ValueError, TypeError, OverflowError):
            pass
    if not site:
        return expected
    matches = []
    i = w.find(site)
    while i >= 0:
        matches.append(i)
        i = w.find(site, i + 1)
    return min(matches, key=lambda j: abs(j - expected)) if matches else expected


def processing_features(aso, target):
    names = ('intron_loglength', 'donor_logdistance', 'acceptor_logdistance',
             'intron_fraction', 'exon_loglength', 'exon_edge_logdistance',
             'terminal_exon', 'junction_overlap')
    f = {'processing_' + name: np.nan for name in names}
    t = target if isinstance(target, dict) else {}
    coords = t.get('binding_in_pre_mrna')
    exons = t.get('exons_in_pre_mrna')
    if not isinstance(coords, (list, tuple)) or len(coords) < 2 or not exons:
        return f
    try:
        start, end = map(float, coords[:2])
        if not math.isfinite(start + end) or end <= start:
            return f
        intervals = sorted((float(a), float(b)) for a, b in exons if b > a)
        center = (start + end) / 2
        for i, (left, right) in enumerate(intervals):
            if left <= center < right:
                f['processing_exon_loglength'] = math.log1p(right-left)
                f['processing_exon_edge_logdistance'] = math.log1p(max(0, min(start-left, right-end)))
                f['processing_terminal_exon'] = float(i == len(intervals)-1)
                f['processing_junction_overlap'] = float(start < left or end > right)
                return f
            if i and intervals[i-1][1] <= center < left:
                donor = intervals[i-1][1]
                length = left - donor
                f['processing_intron_loglength'] = math.log1p(length)
                f['processing_donor_logdistance'] = math.log1p(max(0, start-donor))
                f['processing_acceptor_logdistance'] = math.log1p(max(0, left-end))
                f['processing_intron_fraction'] = (center-donor) / max(length, 1)
                f['processing_junction_overlap'] = float(start < donor or end > left)
                return f
    except (ValueError, TypeError, OverflowError):
        pass
    return f
