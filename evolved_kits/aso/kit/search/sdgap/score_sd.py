"""Scorer with POTENCY from solver_direct instead of the kit program, plus a PS objective.

ASO_POTENCY_PROGRAM=kit flips the potency column back to the kit's evolved potency program (see
KIT_POTENCY below). The default is unchanged, so this file still reproduces the published runs.

Why this is not a one-line swap: core.api (the kit's resource loader) and aso_resources
(solver_direct's) write to ONE shared global _STORE. Loading the kit pool evicts
solver_direct's entries, after which every lookup silently returns NaN-feature defaults --
measured, a design's potency fell by nearly half with its resources evicted, with no
error raised anywhere. So the two models are run in strictly separated passes and the
aso_resources store is re-loaded after every kit call. Never interleave them.

Conditions are the MODAL corpus record (dosage_nM None in 98.8% of training rows,
transfection "Other" 94%, cell_line "" 88%) -- the best-supported point in condition space,
not a choice. Note _cond_features gates on isinstance(d,(int,float)), so a STRING dose
silently becomes NaN; None is passed explicitly to mean "unspecified".

This module holds no reference DESIGN. The two numbers quoted above are the measured
evidence for the eviction hazard and nothing else: a potency value does not invert to a
site, a length or a chemistry. The anchor check -- the design itself, paired with its scores
-- lives in verify_sd.py, so that nothing the answer could be reconstructed from sits in the
path the search runs through.
"""
import importlib.util as _ilu, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import objective as TS
import target as _T

#: The LASO tree that supplies solver_direct, the context builder and the thermo/fold
#: primitives. Overridable because the shippable kit vendors those files under its own
#: folder in the SAME layout (searcher/, helicase/, helicase/best/, aso_learn/), so pointing
#: this at the kit's vendor/ directory needs no other change and keeps every vendored file
#: byte-identical to its source.
LASO = os.environ.get("ASO_LASO_ROOT", "/path/to/LASO")
for _p in (LASO + "/searcher", LASO + "/helicase", LASO + "/helicase/best", LASO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from transcript import Transcript
from ctx_builder import build_ctx
import feature_compute as FC
import aso_resources as R

_sp = _ilu.spec_from_file_location("_sd_solver", LASO + "/helicase/best/solver_direct.py")
SD = _ilu.module_from_spec(_sp); _sp.loader.exec_module(SD)

#: Same single root as objective.DATA, and the same reasoning: defaults are the paths
#: the published run read, so an untouched environment reproduces it.
DATA = os.environ.get("ASO_DATA_HOME", "/path/to/LASO/aso_tfbind")
ARTIFACT = os.environ.get("ASO_SD_ARTIFACT", f"{DATA}/run_data/abart_baseline.pkl")
RESCACHE = os.environ.get("ASO_SD_RESOURCES", _T.resources())
#: NOT the same file as objective.MARGIN_TABLE: this is the UNFILTERED margin table (one
#: value for every legal cell), which is why it carries its own environment variable. Giving
#: both the same name would let one override silently redefine the objective.
MARGIN_TABLE = os.environ.get("ASO_MARGIN_TABLE_NOFILTER",
                              _T.table("margin_table_nofilter.json"))
#: The Transcript cache (cdna/genomic/target_card) build_ctx reads to place a site.
TRANSCRIPT_CACHE = os.environ.get("ASO_TRANSCRIPT_CACHE", _T.context_dir())
COND = {"dosage_nM": None, "transfection": "Other", "cell_line": ""}
GENE = TS.GENE


#: Which program grades potency. Unset (the default) = solver_direct, as every run so far.
#: "kit" = the kit's own evolved potency program, whose score super().score() already computed.
KIT_POTENCY = os.environ.get("ASO_POTENCY_PROGRAM", "").lower() == "kit"


class SDScorer(TS.Scorer):
    """Kit tox + table margin + PS count, with solver_direct supplying potency."""

    # Condition features are held constant across every candidate here, so their TreeSHAP
    # contributions carry no ranking information. They are reported separately and labelled,
    # never mixed into the actionable list, so a large constant cannot be mistaken for a lever.
    COND_PREFIX = ("cond_",)

    def __init__(self, seq, margin_table=MARGIN_TABLE, whitebox=False, shap_top=10, **kw):
        super().__init__(seq, margin_table=margin_table, **kw)
        self._t = Transcript.load(TRANSCRIPT_CACHE)
        self._store = pickle.load(open(RESCACHE, "rb")) if os.path.exists(RESCACHE) else {}
        _art = pickle.load(open(ARTIFACT, "rb"))
        self.rules = _art.get("rules", "")
        self.base_const = float(_art.get("base_const", 0.0))
        self.whitebox, self.shap_top = bool(whitebox), int(shap_top)
        self._sd = SD.load_scorer(_art)
        self._ctx = {}
        self._built = 0

    def _ctx_for(self, start, length):
        k = (start, length)
        if k not in self._ctx:
            self._t.aso_len = length
            cx = build_ctx(self._t, start, conditions=dict(COND))
            rk = R.resource_key(cx)
            if rk not in self._store:          # prebuild should cover every legal cell
                self._store[rk] = FC.build_entry(self._t, start, GENE)
                self._built += 1
            self._ctx[k] = cx
        return self._ctx[k]

    def score(self, cands):
        # PASS 1 -- kit tox and the margin lookup. This loads the kit pool into the shared
        # store, so nothing from solver_direct may be read until it is restored below.
        out = super().score(cands)
        for c, r in zip(cands, out):
            self._ctx_for(c.start, c.length)   # ensure resources exist before restoring
        # PASS 2 -- restore solver_direct's store, then take potency from it.
        R.load(self._store)
        for c, r in zip(cands, out):
            cc = dict(self._ctx_for(c.start, c.length))
            cc["conditions"] = dict(COND)
            cc["aso_chemistry"] = {"sugar": list(c.sugars), "backbone": list(c.bb)}
            if not R.has(cc):
                raise RuntimeError(f"solver_direct resources missing for {c.start},{c.length}")
            # ASO_POTENCY_PROGRAM=kit leaves super().score()'s potency in place, which comes
            # from the kit's evolved potency program. The default still overwrites it with solver_direct,
            # so an unset environment reproduces every previous run exactly.
            #
            # The two are NOT interchangeable numbers. solver_direct is MSE-trained on absolute
            # percent knockdown and is blind to the backbone: it returns ONE value for every
            # same-length arrangement at a site. The kit program is rank-trained and scale-free, and
            # does read chemistry. Potency columns from the two modes must never be compared
            # or pooled. (No example values here: a scored design's objective value is ground
            # truth and the leak gate is right to reject it.)
            if not KIT_POTENCY:
                r["potency"] = round(float(self._sd(cc)), 4)
            r["ps"] = int(sum(1 for x in c.bb if x == "PS"))
            if self.whitebox:
                r["shap"] = self._explain(cc)
        return out

    def _explain(self, cc):
        """Exact TreeSHAP attributions for one candidate: contributions sum to the score."""
        ex = self._sd.explain(cc) if hasattr(self._sd, "explain") else None
        if not isinstance(ex, dict):
            return None
        inter = float(ex.get("intercept", 0.0))
        items = [(k, float(v)) for k, v in ex.items() if k != "intercept"]
        held = sum(v for k, v in items if k.startswith(self.COND_PREFIX))
        act = [(k, v) for k, v in items if not k.startswith(self.COND_PREFIX)]
        act.sort(key=lambda kv: -abs(kv[1]))
        top = act[:self.shap_top]
        # Residual over every feature NOT listed, so intercept + conditions + top + other
        # reconstructs the score exactly rather than approximately.
        other = sum(v for k, v in act[self.shap_top:])
        return {"intercept": round(inter, 3),
                "held_constant_total": round(held, 3),
                "other_total": round(other, 3),
                "n_other": len(act) - len(top),
                "top": [(k, round(v, 3)) for k, v in top]}
