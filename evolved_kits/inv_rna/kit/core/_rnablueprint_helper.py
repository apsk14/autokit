"""Run by the RNAblueprint environment's Python (3.10), not imported by core: JSON request on stdin,
JSON result on stdout. Used by the rnablueprint_* tools in core.api."""
import json
import sys

import RNAblueprint as rbp

req = json.load(sys.stdin)
try:
    dg = rbp.DependencyGraphMT(req["structures"], req.get("constraints") or "", int(req.get("seed", 0)))
    op = req["op"]
    if op == "count":
        out = dg.number_of_sequences()
    elif op == "sample":
        out = []
        for _ in range(int(req["k"])):
            dg.sample()
            out.append(dg.get_sequence())
    elif op == "resample":
        out = []
        for _ in range(int(req["k"])):
            dg.set_sequence(req["seq"])
            if req.get("end") is None:
                dg.sample(int(req["start"]))
            else:
                dg.sample(int(req["start"]), int(req["end"]))
            out.append(dg.get_sequence())
    else:
        raise ValueError(f"unknown op {op}")
    print(json.dumps(dict(ok=True, result=out)))
except Exception as e:  # invalid input, unsatisfiable constraints, non-bipartite dependency graph
    print(json.dumps(dict(ok=False, error=str(e))))
