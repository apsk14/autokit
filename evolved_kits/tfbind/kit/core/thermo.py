"""Nearest-neighbour duplex thermodynamics (SantaLucia unified parameters).

The second admissible primitive family. Where `core.shape` says what geometry a
sequence adopts, this says how tightly the two strands are held together, and
where along the duplex the weak points are.

PROVENANCE AND ADMISSIBILITY. The parameters are the "unified" Watson-Crick
nearest-neighbour set of SantaLucia (PNAS 95:1460-1465, 1998), reconciling
ten-parameter sets from seven laboratories against 108 synthetic oligonucleotide
duplexes measured by UV absorbance melting in 1 M NaCl. No protein of any kind
takes part: this is the physical chemistry of base stacking in bare DNA, and the
numbers are byte-identical whichever transcription factor is under study. That
is the admissibility test we adopted, and it passes for the same reason
`core.shape` does. See `priors/santalucia_PROVENANCE.json`.

CONVENTION. A nearest-neighbour doublet names a stack of two base pairs, so
5'-AC-3'/3'-TG-5' is the same physical stack as 5'-GT-3'/3'-CA-5' read from the
other strand. The 16 dinucleotides therefore collapse to 10 distinct values, and
every quantity here is invariant under reverse complement. Whether the TASK
requires that is a property of the assay, not of this module: one of ours has an
exactly RC-symmetric oracle and the other does not (max |y(s)-y(rc(s))| = 2.37),
so do not infer the landscape's symmetry from this code's.
"""
import numpy as np

ALPHABET = "ACGT"
R = 1.98720425864083e-3          # gas constant, kcal/(mol K)

# dG37 (kcal/mol), dH (kcal/mol), dS (cal/(mol K)) per 5'->3' dinucleotide.
# Ten unique doublets expanded to all sixteen via NN(xy) == NN(revcomp(xy)).
_NN = {
    "AA": (-1.00, -7.9, -22.2), "TT": (-1.00, -7.9, -22.2),
    "AT": (-0.88, -7.2, -20.4),
    "TA": (-0.58, -7.2, -21.3),
    "CA": (-1.45, -8.5, -22.7), "TG": (-1.45, -8.5, -22.7),
    "GT": (-1.44, -8.4, -22.4), "AC": (-1.44, -8.4, -22.4),
    "CT": (-1.28, -7.8, -21.0), "AG": (-1.28, -7.8, -21.0),
    "GA": (-1.30, -8.2, -22.2), "TC": (-1.30, -8.2, -22.2),
    "CG": (-2.17, -10.6, -27.2),
    "GC": (-2.24, -9.8, -24.4),
    "GG": (-1.84, -8.0, -19.9), "CC": (-1.84, -8.0, -19.9),
}
# Helix initiation, by the identity of the terminal base pair.
_INIT_GC = (0.98, 0.1, -2.8)
_INIT_AT = (1.03, 2.3, 4.1)
_SYMMETRY = (0.43, 0.0, -1.4)    # self-complementary duplexes only


def _tables():
    """(16, 3) array indexed by 4*first + second, in dG/dH/dS order."""
    out = np.zeros((16, 3))
    for d, vals in _NN.items():
        i = ALPHABET.index(d[0]) * 4 + ALPHABET.index(d[1])
        out[i] = vals
    return out


_NN_ARRAY = _tables()


def _steps(digits: np.ndarray) -> np.ndarray:
    """(n, L) -> (n, L-1) dinucleotide indices in 0..15."""
    return digits[:, :-1] * 4 + digits[:, 1:]


def stacking_profile(digits: np.ndarray, quantity: str = "dG") -> np.ndarray:
    """Per-base-pair-step nearest-neighbour term. Returns (n, L-1).

    The local stability landscape of the duplex: where it is held together and
    where it is easy to pull apart.
    """
    col = {"dG": 0, "dH": 1, "dS": 2}[quantity]
    return _NN_ARRAY[_steps(digits), col]


def _initiation(digits: np.ndarray) -> np.ndarray:
    """(n, 3) initiation terms for both helix ends, summed."""
    gc = np.array(_INIT_GC)
    at = np.array(_INIT_AT)
    ends = np.stack([digits[:, 0], digits[:, -1]], axis=1)      # (n, 2)
    is_gc = (ends == 1) | (ends == 2)                           # C or G
    return (is_gc[..., None] * gc + (~is_gc)[..., None] * at).sum(axis=1)


def is_self_complementary(digits: np.ndarray) -> np.ndarray:
    """(n,) bool. A self-complementary duplex gets the symmetry correction."""
    return (digits == (3 - digits[:, ::-1])).all(axis=1)


def duplex(digits: np.ndarray) -> dict:
    """Full-duplex dG37 (kcal/mol), dH (kcal/mol) and dS (cal/(mol K)).

    dG = sum(nearest neighbours) + initiation(both ends) + symmetry if
    self-complementary, which is the standard decomposition.
    """
    tot = _NN_ARRAY[_steps(digits)].sum(axis=1) + _initiation(digits)
    sym = is_self_complementary(digits)[:, None] * np.array(_SYMMETRY)
    tot = tot + sym
    return {"dG": tot[:, 0], "dH": tot[:, 1], "dS": tot[:, 2]}


def melting_temp(digits: np.ndarray, strand_conc: float = 1e-4,
                 na_conc: float = 1.0) -> np.ndarray:
    """Tm in Celsius at the given total strand and Na+ concentration.

    Tm = dH / (dS + R ln(CT / x)) with x = 4 for non-self-complementary duplexes
    and x = 1 for self-complementary ones, then the SantaLucia salt correction
    on 1/Tm. Defaults are 100 uM strand in 1 M NaCl, the condition the
    parameters were measured in (so the salt term vanishes).
    """
    d = duplex(digits)
    x = np.where(is_self_complementary(digits), 1.0, 4.0)
    tm = d["dH"] * 1000.0 / (d["dS"] + 1000.0 * R * np.log(strand_conc / x))
    if na_conc != 1.0:
        f_gc = ((digits == 1) | (digits == 2)).mean(axis=1)
        n_bp = digits.shape[1]
        ln_na = np.log(na_conc)
        inv = (1.0 / tm + (4.29 * f_gc - 3.95) * 1e-5 * ln_na
               + 9.40e-6 * ln_na ** 2)
        tm = 1.0 / inv
    return tm - 273.15


def breathing_cost(digits: np.ndarray) -> np.ndarray:
    """Per-position local stability: the stacking free energy each base pair
    takes part in. Returns (n, L).

    Position i participates in the steps (i-1, i) and (i, i+1); terminal
    positions have only one. A less negative value means the duplex opens more
    easily there, which is the quantity a protein that locally distorts DNA
    would care about.
    """
    s = stacking_profile(digits, "dG")
    n, L = digits.shape
    out = np.zeros((n, L))
    out[:, :-1] += s
    out[:, 1:] += s
    out[:, 1:-1] /= 2.0                       # interior positions average two steps
    return out


def thermo_matrix(digits: np.ndarray) -> np.ndarray:
    """Concatenated design matrix: (n, 2L + 1).

    [stacking_profile (L-1) | breathing_cost (L) | duplex dG | Tm]
    """
    d = duplex(digits)
    return np.concatenate([
        stacking_profile(digits),
        breathing_cost(digits),
        d["dG"][:, None],
        melting_temp(digits)[:, None],
    ], axis=1)
