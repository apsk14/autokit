"""Chemistry-aware nearest-neighbor duplex stability for antisense oligos (ASO : target-RNA).

Position-resolved ΔG37 for a modified ASO hybridized to its RNA target, using PUBLISHED nearest-neighbor
parameters. Built for pan-chemistry ASO models (helicase feature-fitting): unlike a single-chemistry Tm,
this differentiates the sugar/backbone per position, which is what makes the feature non-redundant with
plain dinucleotide composition when ASOs span multiple chemistries.

PARAMETER SOURCES (all validated against the cited tables):
  * DNA:RNA hybrid  — Sugimoto et al., Biochemistry 1995, 34, 11211  (== Biopython MeltingTemp.R_DNA_NN1).
                      ΔH/ΔS below reproduce that table exactly; ΔG37 = ΔH - 310.15*ΔS/1000.
  * 2'-O-methyl:RNA — Kierzek et al., Nucleic Acids Res 2006, 34, 3609 (PMC1540717), Table 3.
                      ΔG37 values, 0.1 M NaCl. Verified row-by-row against the published table.

STRAND CONVENTIONS (the two sources differ — do NOT "harmonise" them):
  * Sugimoto's hybrid table is keyed by the RNA strand. Biopython, whose R_DNA_NN1 these values are
    byte-identical to, states it twice: "For RNA/DNA hybridizations seq must be the RNA sequence."
    We look up by ASO doublet, so DNA_RNA_DG37 stores each entry under the REVERSE COMPLEMENT of its
    published key. The hybrid table is NOT revcomp-symmetric (RNA AG = -1.81 vs CT = -0.89 kcal/mol),
    so indexing by the wrong strand silently returns the parameter for a different duplex.
  * Kierzek's table is keyed by the 2'-O-methyl strand — published as m(5'-XY)/r(3'-..) — and that IS
    the ASO. OME_RNA_DG37 is therefore indexed directly, with NO reverse complement.
  * Wang's PS increments are DNA/DNA and revcomp-symmetric, so orientation is moot for PS_DDG.
  * Phosphorothioate — Wang et al., PLoS ONE 2022, 17(5):e0268575 (DNA/DNA, 1 M NaCl, 50 °C).
                      We use the PS backbone INCREMENT ΔΔG_PS = ΔG(PS) - ΔG(PO) per doublet, transferred
                      as an additive backbone term. Tables t01 (PO-PO), t02 (PS-PS), t03 (PS-PO).

IMPORTANT CAVEATS (documented so downstream models don't over-trust this):
  * cEt / LNA have NO public NN parameters (cEt is proprietary). Proxy the constrained-2'-bicyclic wings
    with 2'-OMe here; this UNDER-estimates their affinity boost. Swap in McTigue 2004 LNA increments if
    you have them.
  * Wang PS params are DNA/DNA; we transfer only the PS INCREMENT to the hybrid — an approximation.
  * Temperature/salt bases differ across tables (37 vs 50 °C); ΔG values are used for RANKING, where the
    offset cancels. Do NOT read these as absolute Tm without a consistent salt/temperature correction.

EMPIRICAL NOTE (PSD3, 2187 measured ASOs, all 3-10-3 cEt gapmers): a UNIFORM-chemistry Tm is an exact
linear function of the 16 dinucleotide counts (R^2 = 1.0), so it adds nothing to a model that already has
dinuc features. Position-resolved sugar chemistry (2'-OMe wings vs DNA gap) breaks that (R^2 = 0.88) and
gives partial corr -0.061 with potency; a UNIFORM PS backbone contributes zero incremental signal. So this
feature earns its keep only across MIXED chemistries, not within one fixed-chemistry screen.
"""
from __future__ import annotations

# --- Sugimoto 1995 DNA:RNA hybrid, keyed by the RNA strand 5'-XY-3' (T written for U):
#     (ΔH kcal/mol, ΔS cal/mol/K). See STRAND CONVENTIONS above. ---
_HYBRID_HS = {
    "AA": (-7.8, -21.9), "AC": (-5.9, -12.3), "AG": (-9.1, -23.5), "AT": (-8.3, -23.9),
    "CA": (-9.0, -26.1), "CC": (-9.3, -23.2), "CG": (-16.3, -47.1), "CT": (-7.0, -19.7),
    "GA": (-5.5, -13.5), "GC": (-8.0, -17.1), "GG": (-12.8, -31.9), "GT": (-7.8, -21.6),
    "TA": (-7.8, -23.2), "TC": (-8.6, -22.9), "TG": (-10.4, -28.4), "TT": (-11.5, -36.4),
}
_HYBRID_INIT_HS = (1.9, -3.9)
_T = 310.15
def _dg37(h, s):  # kcal/mol at 37 C
    return h - _T * s / 1000.0
_RC_RNA = str.maketrans("ACGU", "UGCA")


def _rc(s: str) -> str:
    """Reverse complement in the RNA alphabet."""
    return s.translate(_RC_RNA)[::-1]


# _HYBRID_HS is keyed by the RNA (target) strand, but we index by ASO doublet, so re-key every entry
# under the ASO doublet that pairs with it. See STRAND CONVENTIONS in the module docstring.
DNA_RNA_DG37 = {_rc(k.replace("T", "U")): _dg37(*v) for k, v in _HYBRID_HS.items()}
DNA_RNA_INIT = _dg37(*_HYBRID_INIT_HS)

# --- Kierzek 2'-OMe:RNA, 2'-OMe strand 5'-XY-3' : ΔG37 (kcal/mol) ---
OME_RNA_DG37 = {
    "AA": -0.55, "AU": -0.84, "UU": -0.94, "UA": -1.20, "AC": -1.60, "AG": -1.81, "CA": -1.89,
    "UC": -1.90, "UG": -1.94, "GA": -2.06, "CU": -2.17, "GU": -2.17, "CG": -2.35, "CC": -2.78,
    "GG": -2.82, "GC": -3.02,
}
OME_INIT = 3.32
TERM_AU_PENALTY = 0.30  # per terminal A/U (Kierzek)

# --- Wang 2022 (DNA/DNA, 50 C) ΔG50 by doublet; used to derive the PS backbone increment ΔΔG_PS ---
# mapped to all 16 ASO doublets (U == T) via Watson-Crick reverse-complement grouping.
_WANG_POPO = {"AA": -0.83, "UU": -0.83, "CA": -0.95, "UG": -0.95, "GU": -0.94, "AC": -0.94, "CU": -0.94,
              "AG": -0.94, "GA": -0.88, "UC": -0.88, "CG": -1.62, "GC": -1.76, "GG": -1.09, "CC": -1.09,
              "AU": -0.56, "UA": -0.58}
_WANG_PSPS = {"AA": -0.26, "UU": -0.26, "CA": -0.52, "UG": -0.52, "GU": -0.50, "AC": -0.50, "CU": -0.50,
              "AG": -0.50, "GA": -0.57, "UC": -0.57, "CG": -1.06, "GC": -1.04, "GG": -0.85, "CC": -0.85,
              "AU": -0.16, "UA": -0.11}
# PS backbone increment (both strands PS); positive = PS destabilizes vs PO.
PS_DDG = {k: _WANG_PSPS[k] - _WANG_POPO[k] for k in _WANG_PSPS}

_SUGARS = {"DNA", "OME"}   # extendable: add "LNA"/"CET" tables (McTigue) when available


def _clean(seq: str) -> str:
    return seq.upper().replace("T", "U")


def duplex_dg37(aso: str, sugars, ps_linkages) -> float:
    """Position-resolved ΔG37 (kcal/mol) for ASO:RNA.

    aso         : ASO sequence 5'->3' (T or U accepted).
    sugars      : list len(aso) of per-position sugar in {"DNA","OME"} (proxy cEt/LNA with "OME").
    ps_linkages : list len(aso)-1 of bool, True = phosphorothioate linkage i..i+1 (else PO).
    A doublet's stacking table is chosen by its 5' base's sugar; PS increment added per PS linkage.
    """
    s = _clean(aso)
    n = len(s)
    assert len(sugars) == n and len(ps_linkages) == n - 1, "chemistry pattern length mismatch"
    g = OME_INIT if sugars[0] == "OME" else DNA_RNA_INIT
    for i in range(n - 1):
        d = s[i:i + 2]
        tbl = OME_RNA_DG37 if sugars[i] == "OME" else DNA_RNA_DG37
        g += tbl.get(d, 0.0)
        if ps_linkages[i]:
            g += PS_DDG.get(d, 0.0)
    if s[0] in "AU":
        g += TERM_AU_PENALTY
    if s[-1] in "AU":
        g += TERM_AU_PENALTY
    return g


def gapmer_dg37(aso: str, wing5: int = 3, wing3: int = 3, wing_sugar: str = "OME",
                full_ps: bool = True) -> float:
    """Convenience for an N-M-N gapmer: wing5/wing3 modified sugar wings, DNA gap, optional full-PS."""
    n = len(aso)
    sugars = [wing_sugar] * wing5 + ["DNA"] * (n - wing5 - wing3) + [wing_sugar] * wing3
    ps = [full_ps] * (n - 1)
    return duplex_dg37(aso, sugars, ps)


# sugars that are 2'-modified bicyclic/alkyl wings; all proxied by the 2'-OMe:RNA table (see caveats).
_MODIFIED_SUGARS = {"CET", "CE T", "MOE", "LNA", "OME", "2OME", "2'OME", "2'-OME", "BNA", "ENA"}


def dg37_from_ctx(ctx) -> float:
    """Position-resolved ΔG37 straight from a helicase/aso_learn ctx.

    Reads ctx["aso"] (RNA 5'->3') and ctx["aso_chemistry"] = {"sugar": [...], "backbone": [...]}.
    Maps any 2'-modified sugar -> the 2'-OMe table (DNA stays DNA), and PS backbone linkages -> the
    Wang PS increment. Falls back to a plain DNA:RNA duplex when chemistry metadata is absent/mismatched,
    so it never throws on a malformed row. Usable at feature-extraction time on EXISTING data (aso +
    aso_chemistry are already stored), so no pkl regeneration is required to try it in a new model.
    """
    aso = _clean(ctx.get("aso") or "")
    n = len(aso)
    if n < 2:
        return 0.0
    chem = ctx.get("aso_chemistry") or {}
    sugar = chem.get("sugar") or []
    backbone = chem.get("backbone") or []
    sugars = (["OME" if str(s).upper() in _MODIFIED_SUGARS else "DNA" for s in sugar]
              if len(sugar) == n else ["DNA"] * n)
    ps = ([str(backbone[i]).upper() == "PS" for i in range(n - 1)]
          if len(backbone) >= n - 1 else [False] * (n - 1))
    return duplex_dg37(aso, sugars, ps)


def _selftest() -> None:
    """Strand-convention regression test. See STRAND CONVENTIONS in the module docstring.

    The two source tables use DIFFERENT conventions, so a well-meaning "consistency" edit that
    flips both (or neither) will break one of them. These assertions pin both down.
    """
    # Sugimoto is published keyed by the RNA strand; we store under the pairing ASO doublet.
    # RNA 5'-AG-3' has dG37 -1.811 and pairs with ASO doublet CU; RNA 5'-CU-3' has -0.890 and
    # pairs with ASO doublet AG. The table is NOT revcomp-symmetric, so these must NOT be equal.
    assert abs(DNA_RNA_DG37["CU"] - (-1.811)) < 0.002, DNA_RNA_DG37["CU"]
    assert abs(DNA_RNA_DG37["AG"] - (-0.890)) < 0.002, DNA_RNA_DG37["AG"]

    # Primary-source anchor: Sugimoto 1995 p.11214 works an example end-to-end and reports
    # dG37(predicted) = -6.0 kcal/mol for r(CUUACGCU)/d(AGCGTAAG) as the sum
    #   rCU/dAG + rUU/dAA + rUA/dTA + rAC/dGT + rCG/dCG + rGC/dGC + rCU/dAG + initiation.
    # Reproducing it pins BOTH the table values and the RNA-strand keying of _HYBRID_HS.
    _ex = ["CT", "TT", "TA", "AC", "CG", "GC", "CT"]          # RNA-keyed, T written for U
    _tot = sum(_dg37(*_HYBRID_HS[k]) for k in _ex) + DNA_RNA_INIT
    assert abs(_tot - (-6.0)) < 0.05, _tot
    # and the paper's two smallest-magnitude sets, quoted in its text
    assert abs(_dg37(*_HYBRID_HS["TT"]) - (-0.2)) < 0.05    # rUU/dAA
    assert abs(_dg37(*_HYBRID_HS["TA"]) - (-0.6)) < 0.05    # rUA/dTA

    # Kierzek is published keyed by the 2'-O-methyl strand, which IS the ASO -> indexed directly.
    assert abs(OME_RNA_DG37["AA"] - (-0.55)) < 1e-9
    assert abs(OME_RNA_DG37["GC"] - (-3.02)) < 1e-9

    # Wang PS increments are DNA/DNA and revcomp-symmetric, so orientation cannot matter.
    _rcx = lambda x: x.translate(_RC_RNA)[::-1]
    assert all(abs(PS_DDG[k] - PS_DDG[_rcx(k)]) < 1e-9 for k in PS_DDG)
    print("nn_tm self-test: strand conventions OK")


if __name__ == "__main__":
    demo = "GGUAUAUUUGUGGUUG"
    print("Sugimoto DNA:RNA init dG37 =", round(DNA_RNA_INIT, 3))
    print("gapmer (3-10-3 OMe wings, full PS) dG37 =", round(gapmer_dg37(demo), 3))
    print("same, no PS                          =", round(gapmer_dg37(demo, full_ps=False), 3))
    print("uniform DNA:RNA (all DNA, no PS)     =",
          round(duplex_dg37(demo, ["DNA"] * len(demo), [False] * (len(demo) - 1)), 3))
    _selftest()
