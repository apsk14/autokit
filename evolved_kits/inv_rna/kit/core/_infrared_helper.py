"""Run by the infrared environment's Python (3.12), not imported by core: JSON request on stdin,
JSON result on stdout. Used by rnaredprint_sample in core.api."""
import json
import sys

import infrared as ir
import infrared.rna as rna

req = json.load(sys.stdin)
try:
    structures, n = req["structures"], len(req["structures"][0])
    model = ir.Model(n, 4)
    model.add_functions([rna.GCCont(i) for i in range(n)], "gc")
    if req.get("constraints"):
        for i, c in enumerate(req["constraints"].upper().replace("T", "U")):
            if c != "N":
                model.add_constraints([ir.ValueIn(i, rna.iupacvalues(c))])
    for k, t in enumerate(structures):
        bps = rna.parse(t)
        model.add_constraints(rna.BPComp(i, j) for i, j in bps)
        if req["energy_model"] == "stacking":
            model.add_functions([rna.StackEnergy(i, j) for i, j in bps if (i + 1, j - 1) in bps], f"energy{k}")
        else:
            model.add_functions([rna.BPEnergy(i, j, (i - 1, j + 1) not in bps) for i, j in bps], f"energy{k}")
        model.set_feature_weight(-float(req["energy_weights"][k]), f"energy{k}")
    model.set_feature_weight(float(req.get("gc_weight", 0.0)), "gc")
    ir.seed(int(req.get("seed", 0)))
    sampler = ir.Sampler(model)
    out = []
    if req.get("gc_target") is not None:
        sampler.set_target(req["gc_target"] * n, req["gc_tolerance"] * n, "gc")
        it = sampler.targeted_samples()
        draw = lambda: next(it)
    else:
        draw = sampler.sample
    for _ in range(int(req["k"])):
        s = draw()
        out.append(dict(sequence=rna.ass_to_seq(s), gc_content=model.eval_feature(s, "gc") / n,
                        energies=[model.eval_feature(s, f"energy{k}") for k in range(len(structures))]))
    print(json.dumps(dict(ok=True, result=out)))
except Exception as e:
    print(json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}")))
