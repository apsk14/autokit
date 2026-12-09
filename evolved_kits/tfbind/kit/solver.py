"""A hierarchical recognition model for double-stranded DNA.

A binding protein can read a short motif in several registers of an eight-base
window. Shared motif coefficients therefore carry most of the evidence, while
positional contacts are regularized deviations from that common recognition
landscape. Weak, shared three-base contacts also allow intervening, uncontacted
bases: cooperative recognition need not be a contiguous word. A small internal
holdout determines whether the measurements really need strong register-specific
effects. Both strands always share predictions.

A weak sequence-background contrast complements the measured affinities. It
compares short-pattern abundance in the supplied sites with column-shuffled,
strand-balanced controls. This is a sampling correction, not an extra source of
binding measurements. This auxiliary prior assumes the labelled pool is not
representative of the full search distribution; rarity alone is not a physical
law of strong binding. Its empirically validated contribution is deliberately
small and is folded into the recognition coefficients before queries are scored.
The two background classes have equal total loss weight, so repeating a control
sample does not change the inferred recognition landscape. A second, very weak
background correction uses a strand-averaged Markov likelihood. Hierarchical
smoothing backs rare seven-base words off to shorter contexts, distinguishing
cooperative pattern depletion from ordinary base-composition differences. It
shares the same sampling assumption and never replaces affinity supervision.

A weak, smooth geometry model provides a complementary view of recognition:
minor-groove geometry and duplex deformation can generalize across words that
have few exact matches. Its linear, strand-averaged features are heavily shrunk
and blended conservatively with the sequence model, not used as a substitute
for sequence evidence.

Only proper subwords are represented: neither training measurements nor complete
sites are looked up at prediction time. All coefficients are learned in fit.
"""
import itertools
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from core import shape, thermo


def _geometry(x):
    """Sequence-derived geometry and deformation costs, never assay lookups."""
    x = np.asarray(x, dtype=np.uint8)
    return np.column_stack([shape.shape_matrix(x), thermo.thermo_matrix(x)])


def _fit_geometry(seqs, target):
    """Fit a low-variance recognition model in a smooth physical basis.

    Scale using both orientations before averaging. This preserves the relative
    units of positional features even when strand averaging cancels variation.
    All normalization constants come from training, never a scoring batch.
    """
    forward = _geometry(seqs)
    reverse = _geometry(3 - seqs[:, ::-1])
    mean = (forward.mean(axis=0) + reverse.mean(axis=0)) / 2
    variance = ((forward ** 2).mean(axis=0)
                + (reverse ** 2).mean(axis=0)) / 2 - mean ** 2
    scale = np.sqrt(np.maximum(variance, 1e-16))
    design = sparse.csr_matrix(((forward + reverse) / 2 - mean) / scale)
    coef = _ridge(design, design.T.tocsr(), target, penalty=1000.0)
    return mean, scale, coef


def _score_geometry(x, state):
    mean, scale, coef = state
    forward = _geometry(x)
    reverse = _geometry(3 - x[:, ::-1])
    design = sparse.csr_matrix(((forward + reverse) / 2 - mean) / scale)
    return np.asarray(design @ coef).ravel()


def _contact_groups(length, strength=1.0):
    return [(positions, strength * weight)
            for order, weight in ((1, 1.0), (2, 1.0), (3, 0.1))
            for positions in itertools.combinations(range(length), order)]


def _contacts(x, groups):
    """Categorical contact indicators, with the two strands tied together."""
    x = np.asarray(x, dtype=np.int32)
    rc = 3 - x[:, ::-1]
    indices, weights = [], []
    offset = 0
    for positions, weight in groups:
        powers = 4 ** np.arange(len(positions))
        indices.append(offset + x[:, positions] @ powers)
        indices.append(offset + rc[:, positions] @ powers)
        weights.extend((weight / 2, weight / 2))
        offset += 4 ** len(positions)
    indices = np.stack(indices, axis=1)
    data = np.broadcast_to(np.array(weights), indices.shape).copy()
    indptr = np.arange(len(x) + 1, dtype=np.int64) * indices.shape[1]
    result = sparse.csr_matrix((data.ravel(), indices.ravel(), indptr),
                              shape=(len(x), offset))
    result.sum_duplicates()
    return result


def _word_codes(x, order):
    """Encode only supplied, proper subsequences; never enumerate sites."""
    powers = 4 ** np.arange(order)
    return np.stack([x[:, i:i + order] @ powers
                     for i in range(x.shape[1] - order + 1)], axis=1)


def _cooperative_motifs(x, pair_strength=0.0, triple_strength=0.5):
    """Pool a small number of spaced contacts across binding registers.

    A protein can recognize bases separated by uncontacted DNA. Sharing such
    contacts across registers needs far fewer observations than learning an
    unrelated interaction at every absolute position. These weakly weighted
    two/three-base features complement, rather than replace, contiguous motifs.
    Mirror gap patterns are redundant once both strands share coefficients.
    """
    x = np.asarray(x, dtype=np.int32)
    reverse = 3 - x[:, ::-1]
    blocks = []
    for order, strength in ((2, pair_strength), (3, triple_strength)):
        if strength == 0:
            continue
        powers = 4 ** np.arange(order)
        for width in range(order + 1, x.shape[1] + 1):
            for middle in itertools.combinations(range(1, width - 1), order - 2):
                pattern = np.array((0,) + middle + (width - 1,))
                if tuple(pattern) > tuple(width - 1 - pattern[::-1]):
                    continue
                codes = np.column_stack([
                    strand[:, pattern + start] @ powers
                    for strand in (x, reverse)
                    for start in range(x.shape[1] - width + 1)])
                rows = np.broadcast_to(np.arange(len(x))[:, None], codes.shape)
                blocks.append(sparse.csr_matrix(
                    (np.full(codes.size, 0.25 * strength),
                     (rows.ravel(), codes.ravel())),
                    shape=(len(x), 4 ** order)))
    if not blocks:
        return sparse.csr_matrix((len(x), 0))
    return sparse.hstack(blocks, format='csr')


def _motifs(x, vocabularies=None):
    """Contiguous and spaced subwords, with no full-site vocabulary.

    Only contiguous words need learned vocabularies. The small spaced-contact
    basis has a fixed two/three-base alphabet independent of the training sites.
    """
    x = np.asarray(x, dtype=np.int32)
    rc = 3 - x[:, ::-1]
    learned, blocks = [], []
    for order in range(1, x.shape[1]):
        codes = np.concatenate([_word_codes(x, order),
                                _word_codes(rc, order)], axis=1)
        vocabulary = (np.unique(codes) if vocabularies is None
                      else vocabularies[order - 1])
        learned.append(vocabulary)
        if len(vocabulary) == 0:
            blocks.append(sparse.csr_matrix((len(x), 0)))
            continue
        columns = np.searchsorted(vocabulary, codes)
        valid = columns < len(vocabulary)
        valid &= vocabulary[np.minimum(columns, len(vocabulary) - 1)] == codes
        rows = np.broadcast_to(np.arange(len(x))[:, None], codes.shape)
        block = sparse.csr_matrix((np.full(np.count_nonzero(valid), 0.25),
                                   (rows[valid], columns[valid])),
                                  shape=(len(x), len(vocabulary)))
        blocks.append(block)
    # Spaced triples capture cooperative recognition across uncontacted bases.
    # Pair-only ablations did not improve held-out ranks, so these are disabled
    # by default; higher-order spaced patterns overfit the limited measurements.
    blocks.append(_cooperative_motifs(x))
    return sparse.hstack(blocks, format='csr'), learned


def _design(x, groups, vocabularies=None):
    motifs, vocabularies = _motifs(x, vocabularies)
    return sparse.hstack([_contacts(x, groups), motifs], format='csr'), vocabularies


def _dot(a, b):
    # Avoid large BLAS thread teams for small-vector reductions.
    return float(np.sum(a * b))


def _ridge(design, transpose, target, penalty=9.0):
    """Jacobi-preconditioned conjugate gradients for sparse ridge regression."""
    rhs = transpose @ target
    diagonal = np.asarray(design.multiply(design).sum(axis=0)).ravel() + penalty
    coef = np.zeros(design.shape[1])
    residual = rhs.copy()
    direction = residual / diagonal
    product = _dot(residual, direction)
    tolerance = max(_dot(rhs, rhs), 1e-20) * 1e-12
    for _ in range(300):
        image = transpose @ (design @ direction) + penalty * direction
        step = product / max(_dot(direction, image), 1e-30)
        coef += step * direction
        residual -= step * image
        if _dot(residual, residual) <= tolerance:
            break
        preconditioned = residual / diagonal
        updated = _dot(residual, preconditioned)
        direction = preconditioned + (updated / max(product, 1e-30)) * direction
        product = updated
    return coef


def _target(values):
    """Ranks match the objective; measured distances stabilize the noisy tail."""
    ranks = rankdata(values, method='average')
    raw = (values - values.mean()) / max(values.std(), 1e-12)
    ranked = (ranks - ranks.mean()) / max(ranks.std(), 1e-12)
    return 0.5 * (raw + ranked)


def _rank_agreement(prediction, values):
    a, b = rankdata(prediction), rankdata(values)
    a -= a.mean()
    b -= b.mean()
    return _dot(a, b) / max(np.sqrt(_dot(a, a) * _dot(b, b)), 1e-20)


def _contact_strength(seqs, values, contacts, motifs):
    """Prefer a shared motif unless held-out ranks justify positional freedom.

    Hashing is used only to partition the supplied training rows, not to store
    sequence predictions. It makes model selection deterministic and independent
    of training order without introducing an additional random-number source.
    """
    if len(values) < 500:
        return 1.0
    primes = np.array([7, 11, 13, 17, 19, 23, 29, 31], dtype=np.int64)
    forward = np.asarray(seqs, dtype=np.int64) @ primes
    reverse = (3 - np.asarray(seqs, dtype=np.int64)[:, ::-1]) @ primes
    validation = np.minimum(forward, reverse) % 5 == 0
    training = ~validation
    if validation.sum() < 50 or training.sum() < 100:
        return 1.0
    target = _target(values[training])
    agreements = []
    for strength in (0.1, 1.0):
        design = sparse.hstack([contacts * strength, motifs], format='csr')
        train = design[training]
        coef = _ridge(train, train.T.tocsr(), target,
                      penalty=9.0 * training.mean())
        agreements.append(_rank_agreement(design[validation] @ coef,
                                           values[validation]))
    # Small validation gains do not justify ten times larger positional effects
    # (a hundred times weaker coefficient shrinkage in the unscaled basis).
    return 1.0 if agreements[1] > agreements[0] + 0.005 else 0.1


def _shuffle_controls(seqs, rng, copies=1):
    """Destroy inter-base contacts while preserving strand-balanced marginals.

    Controls are rearrangements of supplied bases, not an enumeration of sites,
    and have no invented affinity labels. A second independent shuffle is used
    to calibrate the contrast without using any scoring-batch statistics.
    """
    pool = np.concatenate([seqs, 3 - seqs[:, ::-1]], axis=0)
    return np.stack([rng.permutation(np.tile(pool[:, i], copies))
                     for i in range(seqs.shape[1])], axis=1)


def _background_contrast(design, controls, calibration, groups, vocabularies):
    """Regularized two-sample contrast in exactly the recognition feature space."""
    background, _ = _design(controls, groups, vocabularies)
    n, m = design.shape[0], background.shape[0]
    # Balance the *loss*, not just the sum of the targets. Shrinking control
    # targets while leaving their rows unweighted makes the prior depend on an
    # arbitrary control count, and changes its recognition preferences. Equal
    # total class weight estimates a symmetric sequence-density contrast.
    # These are sample-membership labels, never invented binding measurements.
    balance = np.sqrt(n / m)
    combined = sparse.vstack([design, background * balance], format='csr')
    contrast = np.concatenate([-np.ones(n), np.full(m, balance)])
    coef = _ridge(combined, combined.T.tocsr(), contrast, penalty=3.0)
    reference, _ = _design(calibration, groups, vocabularies)
    scale = float(np.std(reference @ coef))
    if scale < 1e-12:
        return np.zeros_like(coef)
    return coef / scale


def _fit_density(seqs, calibration):
    """A short-memory background model with hierarchical Dirichlet smoothing.

    The contrast classifier is linear in pattern counts. A Markov background
    adds a complementary log-likelihood contrast: a missing long word backs off
    to its shorter context instead of receiving an unstable rarity estimate.
    These are probabilities of *sampling DNA*, not binding measurements. Only
    proper subwords (at most seven bases) are counted; no site is stored.

    The longest proper context is useful here: pooling only shorter words can
    erase depletion specific to a nearly complete recognition motif. Four
    pseudo-observations keep unseen continuations finite without washing that
    evidence back into the lower-order background. This remains a weak sampling
    correction; sequence rarity is not itself a binding measurement.
    """
    pool = np.concatenate([seqs, 3 - seqs[:, ::-1]]).astype(np.int32)
    probabilities = []
    prior_mass = 4.0
    for order in range(1, min(7, seqs.shape[1] - 1) + 1):
        codes = _word_codes(pool, order)
        counts = np.bincount(codes.ravel(), minlength=4 ** order)
        # Codes put the newly read base in the most-significant digit.
        counts = counts.astype(float).reshape(4, -1).T
        if order == 1:
            backoff = np.full((1, 4), 0.25)
        else:
            contexts = np.arange(4 ** (order - 1)) // 4
            backoff = probabilities[-1][contexts]
        probabilities.append((counts + prior_mass * backoff)
                             / (counts.sum(axis=1)[:, None] + prior_mass))
    logs = [np.log(p) for p in probabilities]
    scale = float(np.std(_score_density(calibration, (logs, 1.0))))
    return (logs, scale) if scale > 1e-12 else None


def _score_density(x, state):
    """Strand-averaged negative log density relative to independent bases."""
    logs, scale = state
    x = np.asarray(x, dtype=np.int32)
    contrast = np.zeros(len(x), dtype=np.float64)
    for strand in (x, 3 - x[:, ::-1]):
        likelihood = np.zeros(len(x), dtype=np.float64)
        for position in range(x.shape[1]):
            order = min(position + 1, len(logs))
            word = strand[:, position - order + 1:position + 1]
            context = word[:, :-1] @ (4 ** np.arange(order - 1))
            likelihood += logs[order - 1][context, word[:, -1]]
        independent = logs[0][0, strand].sum(axis=1)
        contrast -= (likelihood - independent) / 2
    return contrast / scale


def fit(seqs, values, rng):
    """Fit recognition preferences exclusively from the supplied measurements."""
    seqs = np.asarray(seqs, dtype=np.int32)
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or np.std(values) < 1e-12:
        return None
    contacts = _contacts(seqs, _contact_groups(seqs.shape[1]))
    controls = None
    # A sequence-distribution contrast is too noisy for small labelled samples.
    if len(values) >= 2000:
        controls = _shuffle_controls(seqs, rng, copies=1)
        # Learn only proper subwords, including words observed in controls but
        # absent from the measured pool. No full-site coefficient is introduced.
        _, vocabularies = _motifs(np.concatenate([seqs, controls], axis=0))
        motifs, _ = _motifs(seqs, vocabularies)
    else:
        motifs, vocabularies = _motifs(seqs)
    strength = _contact_strength(seqs, values, contacts, motifs)
    groups = _contact_groups(seqs.shape[1], strength)
    design = sparse.hstack([contacts * strength, motifs], format='csr')
    target = _target(values)
    coef = _ridge(design, design.T.tocsr(), target)
    density = None
    if controls is not None:
        calibration = _shuffle_controls(seqs, rng)
        correction = _background_contrast(design, controls, calibration,
                                          groups, vocabularies)
        weight = 0.1 * min(1.0, len(values) / 9000.0)
        coef += weight * correction
        density = _fit_density(seqs, calibration)
        if density is not None:
            # Log-density and least-squares contrast have different optimal
            # shrinkage. Do not force their gains to match just because both
            # describe the sampling background. Keep sample-size attenuation.
            density_weight = 0.25 * min(1.0, len(values) / 9000.0)
            # Store the fitted blend scale; scoring never normalizes a batch.
            logs, scale = density
            density = logs, scale / density_weight
    # With very small samples the auxiliary fit is not reliable enough to mix.
    geometry = _fit_geometry(seqs, target) if len(values) >= 2000 else None
    return groups, vocabularies, coef, geometry, density


def score(x, state, rng):
    """A per-sequence score, independent of companions or batch size."""
    if state is None:
        return np.zeros(len(x), dtype=np.float64)
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    groups, vocabularies, coef, geometry, density = state
    design, _ = _design(x, groups, vocabularies)
    prediction = np.asarray(design @ coef, dtype=np.float64)
    if geometry is not None:
        prediction = 0.9 * prediction + 0.1 * _score_geometry(x, geometry)
    if density is not None:
        prediction += _score_density(x, density)
    return prediction
