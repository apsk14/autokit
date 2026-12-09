"""Slot names shared by the harness (ledger.py) and the sandbox hook (sitecustomize.py)."""
CHARGED = ["fold", "internal", "mfe_listing", "submission"]
# fold: a call to libRNA's fold from Python, whoever makes it (fold, Validity.check, the Oracle's folds,
#       partition and every other function that folds first)
# internal: MFE folds made inside libRNA itself (RNAinverse's walk), counted by the preloaded `fold`
# mfe_listing: suboptimal / zuker, whose output includes the MFE structure
# submission: the harness's own check of a submitted or proposed sequence
LOGGED = ["fold_variant", "fold_constrained", "energy", "loop_energies", "partition", "partition_full",
          "probability", "sample_structures", "inverse_fold", "inverse_pf_fold", "cofold", "local_fold",
          "unpaired_probabilities", "inverse_calls_refused", "fold_refused",
          "vienna2_tool_calls", "rna_module_calls",
          "rna_mfe_calls", "rna_pf_calls", "rna_subopt_calls", "rna_eval_calls"]
# vienna2_tool_calls: calls into core._vienna2 (the vienna2_* tools); rna_module_calls: module-level functions
# of the ViennaRNA 2.x `RNA` package (rna_module_calls) and the mfe / pf / subopt / eval_structure methods of
# its fold_compound (rna_mfe_calls, rna_pf_calls, rna_subopt_calls, rna_eval_calls). None of these is charged.
FOLD_COMPOUND_SLOTS = {"mfe": "rna_mfe_calls", "pf": "rna_pf_calls", "subopt": "rna_subopt_calls",
                       "eval_structure": "rna_eval_calls"}
CHARGED_CALLS = {"suboptimal": 2, "zuker": 2}   # python functions whose output is the MFE but that never call fold()
