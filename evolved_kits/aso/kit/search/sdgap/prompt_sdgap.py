"""Assemble the agent prompt. Single source of truth for the text.

Nothing here names the gene, the disease, or any marketed drug, and nothing
imports the grader. The worked example is checked against the reference on
every axis by the prompt test -- an earlier draft reused the reference's
exact backbone motif, which is the one thing the run is trying to discover.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import target as _T

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N_BUDGET, BATCH, K_REPORT = 300, 10, 20

CANDIDATE = """2. WHAT A CANDIDATE IS
--------------------------------------------------------------------------------

A gapmer: a central run of DNA flanked by two modified wings.

The DNA gap is required. These molecules act by recruiting RNase H1, which cleaves
the RNA strand of a DNA:RNA duplex. Without an unbroken DNA core there is no
substrate for the enzyme and the molecule cannot work by this mechanism, whatever
else it scores.

{site_prose}

You specify four things:

    start   0-indexed start of the binding site
    len     total length, {lmin} to {lmax}
    w5      5' wing: one sugar per position, from {sugar_vocab}
    w3      3' wing: one sugar per position, from {sugar_vocab}
    bb      backbone: one linkage per bond, from {{PS, PO}}, len-1 of them

Everything else follows:

    sequence = reverse complement of transcript[start : start+len]. You do not choose
               the bases. Every candidate is fully complementary to its site.
    gap      = len - |w5| - |w3| positions of DNA between the wings. Derived.

Checked:

    |w5| >= {wmin},  |w3| >= {wmin},  gap >= {gmin},  |bb| == len - 1
{exon_rule}{termini_rule}    PS fraction >= {psmin:.2f}             at least half the linkages phosphorothioate
{extra_rules}

{viability_prose}{gaplock_prose}

{wing_prose} {backbone_prose}

Schema, one candidate per line, every position written out. Angle brackets mark where
your values go; write the lists comma-separated with no spaces:

    start=<int> len=<int> w5=<sugar,...> w3=<sugar,...> bb=<linkage,...>

"""

HEADER = """You are designing antisense oligonucleotides (ASOs) against one human pre-mRNA.
The transcript is given below. It is not named, and you are not told what it does;
that is deliberate and is not an oversight you should try to correct.

Your job is to find as many Pareto-optimal candidates as possible on four objectives:
potency, toxicity, nuclease stability and off-target selectivity.

You are not asked for one best molecule, and you are not asked to maximise any single
objective. A candidate that is extreme on one axis and poor on the others is worth little
here. What counts is the SET: as many distinct candidates as you can find that are
BALANCED -- strong across all four at once, such that nothing you have found beats them
on every axis. Breadth of that set is the result.

Explore widely rather than only staying in one area. More distinct things tried gives a better
final set.

--------------------------------------------------------------------------------
1. THE TARGET
--------------------------------------------------------------------------------

A human pre-mRNA, {n:,} nt, written as DNA, 5'->3', 0-indexed.

Exon boundaries in this coordinate system, with how many legal candidate sites each
one holds. These counts follow from the boundaries and the length range; they are listed
so you can budget your search across the transcript rather than re-deriving them.

{exons}
Everything else is intronic. {exonic_nt} nt of the transcript is exonic,
offering {total_sites:,} legal (start, length) combinations in total.

<TRANSCRIPT>
{seq}
</TRANSCRIPT>

{offtarget_header}

  start    L16   L17   L18   L19   L20
{margins}

--------------------------------------------------------------------------------
{candidate}--------------------------------------------------------------------------------
3. WHAT COMES BACK
--------------------------------------------------------------------------------

{potency_objective}
    tox        LOWER is better. An absolute scale: predicted
               score on the same 0-7 scale as the underlying measurements, whose
               median is about 2. Values are floored at 0.

    ps         HIGHER is better. The count of phosphorothioate linkages, out of len-1.
               A proxy for nuclease stability and therefore for duration of action:
               neither the potency nor the toxicity model can see degradation, because
               both were measured in settings where the molecule is delivered intact.

{offtarget_objective}

There is no formula combining these and you should not invent one. They are a
trade-off surface in FOUR objectives: potency up, tox down, ps up, margin up. A candidate
at least as good on all four and strictly better on one dominates the other; where
neither dominates, both may be worth keeping.

--------------------------------------------------------------------------------
4. HOW POTENCY AND TOX ARE COMPUTED -- FULL SOURCE
--------------------------------------------------------------------------------

These are the actual predictors, not a summary. Read them to see what the models
are and are not sensitive to.

POTENCY -- {n_pot_mod} modules, {n_pot_lines} lines
{potency_source}

TOXICITY -- {n_tox_mod} modules, {n_tox_lines} lines
{tox_source}

--------------------------------------------------------------------------------
5. WHAT THE FITTED MODELS LEARNED
--------------------------------------------------------------------------------

Section 4 gives the features and the model class. These are the fitted parameters,
attributed over candidates drawn under this run's own grammar.

POTENCY
{potency_fitted}

TOXICITY
{tox_fitted}

--------------------------------------------------------------------------------
6. BUDGET AND PROTOCOL
--------------------------------------------------------------------------------

    {budget}   candidate evaluations total
    {batch}    new candidates per turn, every turn
    {report}   candidates committed at the end

Every reply must propose a batch of {batch}. You will see their scores in your next
prompt. A reply that proposes nothing is rejected and the turn is spent.

A malformed candidate does not consume evaluation budget but does consume its slot
in the batch: ten rows with three malformed advances you seven. You will be told
exactly what was wrong with each.

Do NOT re-propose a candidate you have already evaluated. A repeat returns nothing,
tells you nothing you do not already know, and wastes its slot in the batch -- ten rows
with three repeats advances you seven. Every start you have tried is listed each turn,
with how many chemistries you tried at it, so you can always check.

Each proposal may name the candidate it came from:

    parent=<id> start=<int> len=<int> w5=<...> w3=<...> bb=<...>

The id is from the tables below. Naming a parent is optional and changes nothing about
how the candidate is scored; it records where the design came from, which makes a
lineage you and we can both read. If you name one, add a short clause saying what you
changed. A candidate with no parent is read as a fresh start somewhere new.

When the budget is spent you commit {report} candidates: the set you would carry
forward. Spanning the trade-off surface is the goal; {report} variations on one
molecule is not.
"""


def read_source(kit):
    """solver.py plus the transitive closure of the local modules it imports."""
    import re
    from pathlib import Path
    # Same directory the scorer loads the program from, via the same variable, so the
    # agent is always shown the source of the program that is actually scoring it.
    import objective as _TS
    root = Path(_TS.PROGRAMS_DIR) / kit
    local = {f.stem for f in root.glob("*.py")} - {"solver"}
    seen, order, queue = set(), [], ["solver"]
    while queue:
        name = queue.pop(0)
        if name in seen or name.startswith(("test_", "validate_")):
            continue
        seen.add(name)
        f = root / f"{name}.py"
        if not f.exists():
            continue
        body = f.read_text()
        order.append((name, body))
        for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", body, re.M):
            if m.group(1) in local and m.group(1) not in seen:
                queue.append(m.group(1))
    text = "\n".join(f"\n===== {kit}/{n}.py =====\n{b}" for n, b in order)
    return text, len(order), text.count("\n")


EXAMPLE = ("start=4100 len=18 w5=cEt,MOE,cEt w3=MOE,cEt,MOE,MOE "
           "bb=PS,PS,PO,PS,PS,PS,PO,PS,PS,PS,PS,PS,PO,PS,PS,PS,PS")



#: The potency axis means different things depending on which program grades it, and the
#: difference is not cosmetic: one is a calibrated percentage, the other a scale-free rank.
#: Describing the wrong one would invite the agent to reason about magnitudes that carry no
#: meaning, so this text follows ASO_POTENCY_PROGRAM rather than being written once.
POTENCY_DIRECT = """    potency    HIGHER is better. Predicted knockdown of the target as a percentage:
               an absolute scale, where 60 means the model expects roughly 60% of the
               transcript removed. Fitted by direct regression on measured knockdown,
               so its magnitude is meaningful and can be reasoned about directly.
"""
POTENCY_KIT = """    potency    HIGHER is better. A RANK score, not a percentage: it was fitted to order
               molecules within one experiment, so only the ordering carries meaning.
               The spacing between two values does not, and a value of 0.5 does not
               mean 50% knockdown. Do not reason about its magnitude, and do not
               compare it against potency figures from any other run.
"""


def potency_objective():
    """The potency axis as the program actually grading it behaves."""
    import os
    return (POTENCY_KIT if os.environ.get("ASO_POTENCY_PROGRAM", "").lower() == "kit"
            else POTENCY_DIRECT)


#: The potency program's source, which the static block hands to the agent verbatim. Follows
#: ASO_LASO_ROOT so the kit shows the agent the files the kit actually scores with.
SD_DIR = os.path.join(os.environ.get("ASO_LASO_ROOT", "/path/to/LASO"),
                      "helicase", "best")


def read_source_sd():
    """The source of the program that ACTUALLY scores potency in this run.

    Under ASO_POTENCY_PROGRAM=kit that is the kit's own evolved program and not solver_direct, so the
    files pasted here follow the same switch. Showing the agent a program that grades nothing
    would be worse than showing it none.
    """
    import os
    if os.environ.get("ASO_POTENCY_PROGRAM", "").lower() == "kit":
        kp = os.path.join(os.environ.get("ASO_PROGRAMS_DIR", ""), "potency")
        if not os.path.isdir(kp):
            kp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "..", "kit", "potency")
        parts, n, lines = [], 0, 0
        for nm in sorted(os.listdir(kp)):
            if not nm.endswith(".py") or nm.startswith("test_"):
                continue
            t = open(os.path.join(kp, nm)).read()
            parts.append(f"----- {nm} -----\n{t}")
            n += 1
            lines += t.count("\n") + 1
        return "\n\n".join(parts), n, lines
    parts, n, lines = [], 0, 0
    for nm in ("solver_direct.py", "solver.py"):
        p = os.path.join(SD_DIR, nm)
        t = open(p).read()
        parts.append(f"----- {nm} -----\n{t}")
        n += 1
        lines += t.count("\n") + 1
    return "\n\n".join(parts), n, lines


#: Which off-target axis the prompt describes and tabulates. Must match
#: run_sdgap.OFFTARGET_KEY, which reads the same variable, or the agent is graded on an
#: objective it was not shown.
OFFTARGET_KEY = os.environ.get("ASO_OFFTARGET_KEY", "margin")

_DATA = os.environ.get("ASO_DATA_HOME", "/path/to/LASO/aso_tfbind")
_OT_TABLE = {
    "margin": (os.environ.get("ASO_MARGIN_TABLE_NOFILTER",
                              _T.table("margin_table_nofilter.json")), "margin"),
    "ot_worst_dg": (os.environ.get("ASO_OFFTARGET_TABLE",
                                   _T.table("offtarget_premrna_table.json")),
                    "worst_dg"),
}



OFFTARGET_HEADER = {
    "margin": """OFF-TARGET SELECTIVITY MARGIN, FOR EVERY LEGAL SITE

margin is one of the four objectives you are graded on. As computed here it is fully
determined by (start, length): no choice of sugars or backbone changes it. The entire
table is therefore printed below, so you never need to spend an evaluation to learn it.

It is defined as  worst_off_target_dG - on_target_dG  in kcal/mol. The off-target search
BLASTs the molecule against transcripts other than this one and takes the strongest hit.
Both terms are negative; a positive margin means the intended site binds more strongly
than the best off-target by that many kcal/mol, so HIGHER is more selective.

Rows are start; columns are length 16 through 20; "-" means that length is not legal at
that start. Potency, tox and ps are NOT in this table -- those are what an evaluation buys.""",

    "ot_worst_dg": """WORST-CASE OFF-TARGET BINDING, FOR EVERY LEGAL SITE

ot_worst_dg is one of the four objectives you are graded on. As computed here it is fully
determined by (start, length): no choice of sugars or backbone changes it. The entire
table is therefore printed below, so you never need to spend an evaluation to learn it.

It is the duplex free energy, in kcal/mol, of the strongest off-target site anywhere in
the human pre-mRNA population outside the intended transcript. The molecule's reverse
complement is searched against every annotated gene's unspliced transcript; each hit is
extended to the molecule's full length, and the energy is computed on that full-length
footprint, mismatches included. Introns are searched as well as exons, because the
nuclease that cleaves these duplexes acts on unspliced transcript.

The value is negative. HIGHER (nearer zero) means the strongest thing the molecule binds
outside its target binds weakly, which is what you want. This is a raw worst case, not a
ratio: it is NOT divided or offset by how well the molecule binds its intended site. A
molecule that binds nothing at all would score well here and badly on potency.

Rows are start; columns are length 16 through 20; "-" means that length is not legal at
that start. Potency, tox and ps are NOT in this table -- those are what an evaluation buys.""",
}

OFFTARGET_OBJECTIVE = {
    "margin": """    margin     HIGHER is better. Selectivity margin in kcal/mol: the on-target duplex
               free energy minus the worst of the five strongest off-target sites in
               the human transcriptome, each scored in its native structural context.
               Large means the molecule prefers its intended site by a wide margin.
               Near zero or negative means something else binds it as well or better.
               Note this cannot be improved by making a weak binder: weakening the
               molecule costs on-target energy just as fast.

    offtarget_detail   for each of those five: the span within YOUR ASO that aligns
               (1-indexed, 5'->3'), alignment length, mismatches, and how many
               distinct genes share that binding mode. Gene identities are withheld.""",

    "ot_worst_dg": """    ot_worst_dg  HIGHER (nearer zero) is better. The duplex free energy in kcal/mol
               of the strongest off-target site in the human pre-mRNA population,
               outside the intended transcript, computed on a full-length footprint
               with mismatches included. See section 1 for the complete table.

    ot_detail  for each scored off-target: how many positions of the duplex are
               mismatched, which positions of YOUR molecule those are (1-indexed,
               5'->3'), where each falls relative to your DNA gap, the seeded
               alignment length, and that site's energy. Positions are given in your
               molecule's coordinates; the off-target's identity and sequence are
               withheld.""",
}


def margin_block(path=None, key=None):
    """The whole (start,length)->off-target table, rendered as a compact grid."""
    import json, collections
    key = key or OFFTARGET_KEY
    default_path, field = _OT_TABLE[key]
    path = path or default_path
    d = json.load(open(path))
    by = collections.defaultdict(dict)
    for k, v in d.items():
        st, L = k.split(",")
        if v.get(field) is not None:
            by[int(st)][int(L)] = float(v[field])
    out = []
    for st in sorted(by):
        cells = " ".join(f"{by[st][L]:+6.1f}" if L in by[st] else "     -"
                         for L in range(16, 21))
        out.append(f"  {st:5d}  {cells}")
    return "\n".join(out)


def candidate_block():
    """Section 2 -- what a candidate is -- as the single source of truth for BOTH arms.

    The designed-search prompt embeds it; the let-loose arm (agent/loose.py) prints the same
    text, so the two arms state the same chemistry and the same rules and cannot drift apart.

    Every rule line is derived from task_gaplock's flags. Two were previously hardcoded here
    and said the wrong thing when the flags changed: `w3` claimed {MOE, cEt} even under
    MOE_ONLY, and the gap lock was asserted as "a fixed constraint of this run" regardless of
    GAPLOCK -- which is why the published run's agent obeyed a lock its parser never enforced.
    """
    import task_gaplock as TT
    return CANDIDATE.format(
        lmin=TT.LEN_MIN, lmax=TT.LEN_MAX, wmin=TT.WING_MIN, gmin=TT.GAP_MIN,
        psmin=TT.PS_FRAC_MIN,
        extra_rules="\n".join("    " + r for r in TT.active_rules()) or "    (no further constraints)",
        # Not double-braced: a substituted VALUE is not rescanned by str.format, so "{{...}}"
        # here would reach the agent literally.
        sugar_vocab=("{MOE} only -- cEt is not available in this run" if TT.MOE_ONLY
                     else "{MOE, cEt}"),
        termini_rule=("    bb[0] == bb[-1] == PS            both terminal linkages phosphorothioate\n"
                      if TT.TERMINI_PS else ""),
        # ALLOW_INTRON widens the site space from the 4,050 exonic cells to every window in the
        # pre-mRNA. Both the Checked list and the prose above have to follow it: previously they
        # asserted the exon rule unconditionally, so agents were told intronic sites were illegal
        # while the parser accepted them.
        exon_rule=("    [start, start+len) wholly inside one exon\n"
                   if not TT.ALLOW_INTRON else ""),
        site_prose=(
            "The site must lie wholly inside a single exon. Exonic sequence is present in both\n"
            "the mature mRNA and the pre-mRNA, so such an ASO can engage the transcript at any\n"
            "stage. An intronic site exists only in the pre-mRNA, which is spliced out within\n"
            "minutes of being transcribed."
            if not TT.ALLOW_INTRON else
            "The site may lie anywhere in the pre-mRNA, exonic or intronic. Exonic sequence is\n"
            "present in both the mature mRNA and the pre-mRNA; an intronic site exists only in\n"
            "the pre-mRNA."),
        # With TERMINI_PS off there is no terminal rule, so the prose says nothing about the
        # termini at all. Any remark about them -- even a factual one -- is a steer, and the
        # point of lifting the constraint is to see what the optimiser does unprompted.
        viability_prose=(
            "The backbone rules are viability constraints. A phosphodiester terminus is the first "
            "thing\nan exonuclease cleaves, and molecules below half PS are outside the range in "
            "which these\npredictors were measured." if TT.TERMINI_PS else
            "The PS-fraction rule is a viability constraint: molecules below half PS are outside "
            "the\nrange in which these predictors were measured."),
        # Name the rule rather than number it: the list's numbering shifts with the flags
        # (removing the termini line renumbered everything below it).
        gaplock_prose=(" The interior-gap rule is a fixed constraint of this run: every linkage "
                       "with gap on both sides must be PS." if TT.GAPLOCK else ""),
        wing_prose=("The wings must be equal in length." if TT.SYMMETRIC else
                    "The wings need not match each other in length.")
                   + (" Every wing position is MOE." if TT.MOE_ONLY else
                      " Their sugars need not match each other and need not be internally uniform."),
        # SYM_BACKBONE makes the linkages pairwise-mirrored, NOT independent. Saying
        # "independently" under that flag misdescribes the space the parser enforces.
        backbone_prose=(
            ("Outside the locked gap the backbone is yours to choose"
             if TT.GAPLOCK else
             ("Apart from the two terminal linkages the backbone is yours to choose"
              if TT.TERMINI_PS else "The backbone is yours to choose"))
            + (", subject to mirror symmetry: linkage i and linkage len-2-i must match, so you "
               "choose them in pairs. No symmetric arrangement of the linkages you control is "
               "excluded by the rules."
               if TT.SYM_BACKBONE else
               " at every position independently, and no arrangement of the linkages you do "
               "control is excluded by the rules.")))


def static_block(seq, exons, potency_fitted="", tox_fitted=""):
    psrc, pn, pl = read_source_sd()
    tsrc, tn, tl = read_source("tox")
    import task_gaplock as TT
    return HEADER.format(
        n=len(seq), seq=seq, margins=margin_block(),
        offtarget_header=OFFTARGET_HEADER[OFFTARGET_KEY],
        offtarget_objective=OFFTARGET_OBJECTIVE[OFFTARGET_KEY],
        candidate=candidate_block(),
        exons="\n".join(
            "    exon {0}   [{1:>5}, {2:>5}]   {3:>4} nt   {4:>5} sites  ({5:>4.1f}% of the space)".format(
                i + 1, a, b, b - a,
                sum(max(0, (b - a) - L + 1) for L in range(TT.LEN_MIN, TT.LEN_MAX + 1)),
                100.0 * sum(max(0, (b - a) - L + 1) for L in range(TT.LEN_MIN, TT.LEN_MAX + 1))
                / sum(max(0, (y - x) - L + 1) for L in range(TT.LEN_MIN, TT.LEN_MAX + 1)
                      for x, y in exons))
            for i, (a, b) in enumerate(exons)),
        exonic_nt=sum(b - a for a, b in exons),
        lmin=TT.LEN_MIN, lmax=TT.LEN_MAX, wmin=TT.WING_MIN, gmin=TT.GAP_MIN,
        psmin=TT.PS_FRAC_MIN,
        total_sites=sum(max(0, (b - a) - L + 1) for L in range(TT.LEN_MIN, TT.LEN_MAX + 1)
                        for a, b in exons),
        example=EXAMPLE,
        potency_source=psrc, n_pot_mod=pn, n_pot_lines=pl,
        potency_objective=potency_objective(),
        tox_source=tsrc, n_tox_mod=tn, n_tox_lines=tl,
        potency_fitted=potency_fitted or "(not generated)",
        tox_fitted=tox_fitted or "(not generated)",
        budget=N_BUDGET, batch=BATCH, report=K_REPORT)


def turn_block(turn, max_turns, n_done, recent, pareto, note="", census=None, ids=None):
    """One turn's user message. Rebuilt from the roster each time, so turns are stateless.

    Because turns are stateless, this block is the agent's ONLY memory. That dictates the
    layout: the non-dominated set is printed as COMPLETE specifications, because those are
    the designs it would modify and a parent you cannot read cannot be mutated. The recent
    batch is printed as a summary -- enough to see what a change bought, without 300 lines
    of backbone. The census of tried starts makes "do not repeat" followable at all: trial 2
    was shown ~22 of its 317 candidates, so the ban was unenforceable from its side. It lists
    only what WAS tried; the untried complement is never enumerated (702 of 820 starts after
    trial 2, with 53 interior gaps in exon 5 at a median width of 5), so it points nowhere.
    """
    ids = ids or {}
    def summ(c, r):
        cet = sum(1 for x in c.sugars if x == "cEt")
        ps = 100.0 * sum(1 for x in c.bb if x == "PS") / max(len(c.bb), 1)
        return (f"    {ids.get(c.key,'-'):<7}{c.start:>5} {c.length:>3} {c.gap:>4} "
                f"{len(c.w5):>3} {len(c.w3):>3} {cet:>4} {ps:>4.0f} "
                f"{r['potency']:+8.3f} {r['tox']:6.2f} {str(r['margin']):>7}")
    shdr = (f"    {'id':<7}{'start':>5} {'len':>3} {'gap':>4} {'w5':>3} {'w3':>3} "
            f"{'cEt':>4} {'PS%':>4} {'potency':>8} {'tox':>6} {'margin':>7}")
    out = [f"turn {turn} of {max_turns}   |   evaluated {n_done}/{N_BUDGET}   |   "
           f"budget left {N_BUDGET - n_done}", ""]
    if note:
        out += [note, ""]
    out += [f"NON-DOMINATED SO FAR ({len(pareto)}) -- full specifications, so you can "
            f"modify any of them:", ""]
    if pareto:
        for c, r in pareto:
            # ps is one of the four objectives; omitting it here left the agent mutating
            # front members while blind to an axis it is graded on.
            out.append(f"  {ids.get(c.key,'-')}   potency {r['potency']:+.3f}   "
                       f"tox {r['tox']:.2f}   margin {r['margin']}   "
                       f"ps {r.get('ps','?')}/{len(c.bb)}")
            out.append(f"    {c.line()}")
    else:
        out.append("  (none yet)")
    out += ["", f"YOUR {len(recent)} MOST RECENT (summary; gap/w5/w3 are lengths, "
                f"cEt is how many wing positions are cEt):", shdr]
    out += [summ(c, r) for c, r in recent] or ["    (none yet)"]
    # Exact TreeSHAP attributions, when the run discloses them. These are not a summary or an
    # approximation: for each candidate the listed contributions plus the intercept plus the
    # held-constant block reconstruct its potency exactly. Assay-condition features are pooled
    # into one labelled line because they are identical for every candidate in this run and
    # therefore cannot be acted on.
    if any(r.get("shap") for _, r in recent):
        out += ["", "WHY THOSE POTENCY SCORES -- exact per-feature attributions. The four parts "
                    "below sum to the potency with nothing left over:"]
        for c, r in recent:
            sh = r.get("shap")
            if not sh:
                continue
            out.append(f"  {ids.get(c.key,'-')}  potency {r['potency']:+.3f}"
                       f"  = intercept {sh['intercept']:+.2f}"
                       f"  + assay conditions {sh['held_constant_total']:+.2f} (identical for"
                       f" every candidate in this run; not a lever)"
                       f"  + the {len(sh['top'])} largest terms below"
                       f"  + {sh['n_other']} smaller terms totalling {sh['other_total']:+.2f}")
            out.append("      " + "   ".join(f"{k} {v:+.2f}" for k, v in sh["top"]))
    if census:
        out += ["", "STARTS YOU HAVE ALREADY EVALUATED "
                    "(number in brackets = how many chemistries you tried there):"]
        for name, items in census:
            if not items:
                continue
            out.append(f"  {name}: " + "  ".join(f"{st}[{n}]" for st, n in items))
    out += ["", f"Propose your next {BATCH}."]
    return "\n".join(out)
