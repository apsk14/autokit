"""Score a batch of candidates on the three objectives.

The two kit programs both ship a module called `solver.py` (and other shared
names). Importing one then the other returns the FIRST from sys.modules, which
silently fitted the same program twice earlier in this project. Each program is
therefore loaded under its own private module namespace and never by bare name.
"""
import importlib.util, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

#: Every heavy input is addressed under one root so the whole scorer can be relocated with a
#: single variable. The defaults are the paths the published run used, so leaving the
#: environment alone reproduces it byte-for-byte; the shippable kit sets ASO_DATA_HOME (and
#: the overrides below) to its own folder. Nothing here changes a number -- only where the
#: identical bytes are read from, which is checked by asokit/selftest.py.
DATA = os.environ.get("ASO_DATA_HOME", "/path/to/LASO/aso_tfbind")

#: The record-keyed precompute for the 135,817-molecule corpus. MEASURED: at score
#: time it is read ZERO times -- every candidate is a novel ASO for this target, so 0/4,050 resource keys
#: are present and aso_api's content index comes out empty ({'thermo': 0, 'structure': 0,
#: 'off_target': 0}). It is 790 MB of dead weight here and the kit ships without it, which is
#: why this is a list that may legally be EMPTY rather than a hardcoded pair.
POOLS = tuple(p for p in os.environ.get(
    "ASO_KIT_POOLS", f"{DATA}/aso_pool_train.pkl:{DATA}/aso_pool_val.pkl").split(":") if p)
POTENCY_STATE = os.environ.get("ASO_POTENCY_STATE", f"{DATA}/search/fitted_state.pkl")

#: The tox program's fitted state, frozen. Absent (the default), tox is REFITTED at
#: construction from tox_instances._rows() -- 2,008 molecules over 9 genes, which drags the
#: whole toxicity corpus in and costs 1,382 cold ViennaRNA folds (~36 s). Present, the
#: identical state is loaded instead, and the pickle is pinned to the sha256 of the program
#: it was fitted with so a stale state cannot silently score. The corpus is a DATASET and must
#: not ship; the state is 2,469 floats and 465 feature names, with no sequence or label in it.
TOX_STATE = os.environ.get("ASO_TOX_STATE", "")
#: The target's identity as the scorer passes it to the models. Under an anonymised
#: pack this is the opaque label, which is also what the resource keys were re-keyed
#: to, so the cache still hits. Nothing downstream treats it as a gene symbol.
import target as _T
GENE, FRAME = _T.label(), _T.frame()
TOX_FLOOR = 0.0        # training labels are bounded at 0; the linear model is not
MARGIN_TABLE = os.environ.get("ASO_MARGIN_TABLE", _T.table("margin_table.json"))
#: The rebuilt off-target axis: pre-mRNA, full-length footprints, mismatch-count triage,
#: rnaduplex on the pinned footprint. See aso/search/offtarget_premrna.py for why each of
#: those differs from the margin axis. Loaded ALONGSIDE the margin table rather than
#: replacing it, so a dominance analysis can be reported on both and the old anchor check
#: in sdgap/verify_sd.py keeps passing. Absent file = the new columns come back None.
OFFTARGET_TABLE = os.environ.get(
    "ASO_OFFTARGET_TABLE", _T.table("offtarget_premrna_table.json"))

#: Columns the new axis contributes. `ot_mm` is the candidate SEARCHED objective (higher is
#: better: more mismatches to the nearest off-target); the rest are reported descriptors.
OT_COLUMNS = ("ot_mm", "ot_n_substrate", "ot_worst_dg", "ot_worst_dg_mm",
              "ot_on_dg", "ot_selectivity")

#: THE PRE-mRNA SELECTIVITY MARGIN. This is the same QUANTITY as `margin` -- an
#: accessibility-aware ddG from RNAup on a flanked window, FLANK=200 -- computed over the
#: pre-mRNA instead of the mature transcriptome. It is NOT the raw worst-case energy in
#: OFFTARGET_TABLE: measured, the two correlate -0.226, so they rank sites differently.
#: Raw worst-case was abandoned as an objective because it is 88% rank-correlated with
#: on-target affinity and carries a 4.1 kcal/mol gradient across L=16..20 pointing TOWARD
#: short ASOs, which are less specific. `margin_premrna` keeps the published axis's
#: definition and only widens the search space.
MARGIN_PREMRNA_TABLE = os.environ.get(
    "ASO_MARGIN_PREMRNA_TABLE", _T.table("margin_premrna_table.json"))

#: `mp_register_miss` is reported, not cosmetic: 7.6% of RNAup calls over the grid landed
#: off the BLAST footprint and were EXCLUDED from the worst case rather than allowed to set
#: it. A cell whose every hit wandered has margin_premrna None (4 of 4,050) and must be
#: floored by the consumer, not treated as unconstrained.
MP_COLUMNS = ("margin_premrna", "mp_on_dg", "mp_worst_dg", "mp_register_miss")

#: On a margin-table miss `score` falls back to calling RNAup/BLAST live. That fallback needs
#: the external tool registry, which the shippable kit does NOT carry (it would mean a 1.4 GB
#: BLAST database and the ViennaRNA binaries). Without the registry the live call returns
#: margin None, and a None objective is worse than a crash: it silently reads as
#: unconstrained. Set ASO_REQUIRE_TABLES=1 -- the kit does -- to turn a miss into an
#: exception instead. Off by default so the live repository behaves exactly as it did.
REQUIRE_TABLES = os.environ.get("ASO_REQUIRE_TABLES") == "1"

#: Where the two evolved programs live. In this repository that is `aso/kit/`, which is also
#: what `aso/kit/README.md` and both PROVENANCE.json files call it. The shippable kit points
#: this at its own `programs/` directory instead: nesting a directory called `kit` inside a
#: folder called `asokit` reads as "the kit's kit" and is a genuine source of confusion for
#: anyone handed the folder. One variable rather than a rename, so the repository keeps the
#: name its lock record uses.
PROGRAMS_DIR = os.environ.get("ASO_PROGRAMS_DIR", os.path.join(ROOT, "kit"))


def _load(kitdir, name):
    """Import kitdir/solver.py under a private name, with kitdir importable."""
    kitdir = os.path.join(PROGRAMS_DIR, kitdir)
    saved = list(sys.path)
    sys.path.insert(0, kitdir)
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(kitdir, "solver.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path[:] = saved


class Scorer:
    def __init__(self, seq, exclude=(GENE,), margin_table=MARGIN_TABLE,
                 offtarget_table=OFFTARGET_TABLE,
                 margin_premrna_table=MARGIN_PREMRNA_TABLE):
        self.seq, self.exclude = seq, tuple(exclude)
        # Margin is a pure function of (start, len): rnaup takes no chemistry arguments
        # and rnaduplex accepts but ignores them, verified across four chemistries. So the
        # whole axis is a 4,050-entry table. Looking it up is ~1.5 s/candidate faster and,
        # more importantly, makes a run replay bit-identically instead of depending on
        # whatever the external tools do that day.
        self.mtab = {}
        if margin_table and os.path.exists(margin_table):
            import json
            self.mtab = json.load(open(margin_table))
        # Same reasoning, same (start, length) grid: BLAST sees only the sequence and
        # rnaduplex ignores the chemistry arguments it accepts, so the rebuilt axis is
        # also a pure table. Only the agent-visible (anonymised) file is ever loaded
        # here; the companion .named.json carries gene identities and must not be.
        self.ottab = {}
        if offtarget_table and os.path.exists(offtarget_table):
            import json
            self.ottab = json.load(open(offtarget_table))
        # Third table, same (start, length) grid, loaded alongside the other two for the
        # same reason: all three axes are emitted from ONE scoring pass, so a dominance
        # comparison between them is attributable to the axis and not to re-scoring drift.
        self.mptab = {}
        if margin_premrna_table and os.path.exists(margin_premrna_table):
            import json
            self.mptab = json.load(open(margin_premrna_table))
        sys.path.insert(0, os.path.join(ROOT, "toolkits", "core_api"))
        from core import api as A
        self.A = A
        res = {}
        for p in POOLS:
            res.update(pickle.load(open(p, "rb"))["resources"])
        self._res = res
        self.pot = _load("potency", "_kit_potency_solver")
        blob = pickle.load(open(POTENCY_STATE, "rb"))
        # A state fitted by a different solver.py still unpickles and still produces numbers, just
        # wrong ones, with nothing raised -- the tox state is already pinned for that reason. Blobs
        # written before this guard carry no hash and load as before.
        want = blob.get("solver_sha256")
        if want:
            import hashlib
            got = hashlib.sha256(open(os.path.join(PROGRAMS_DIR, "potency", "solver.py"), "rb").read()).hexdigest()
            assert got == want, (f"potency state was fitted with a different program "
                                 f"(state {want[:12]} vs programs/potency/solver.py {got[:12]})")
        self.pstate = blob["state"]
        self.pkey = blob["key"]
        self.tox = _load("tox", "_kit_tox_solver")
        self.tstate = self._tox_state()
        sys.path.insert(0, HERE)
        import offtarget as OT
        self.OT = OT

    def _tox_state(self):
        """The tox program's fitted state: loaded if frozen, refitted from the corpus if not.

        The two are the same object -- the frozen blob is literally what `self.tox.fit(rows,
        default_rng(0))` returned, and `selftest.py` pins tox to 3 decimals against the refit.
        The sha256 guard is the part that matters: a state fitted with a different solver.py
        would still unpickle and still produce numbers, just wrong ones, with nothing raised.
        """
        if TOX_STATE:
            import hashlib, json
            blob = pickle.load(open(TOX_STATE, "rb"))
            want = hashlib.sha256(
                open(os.path.join(PROGRAMS_DIR, "tox", "solver.py"), "rb").read()).hexdigest()
            got = blob.get("solver_sha256")
            assert got == want, (f"tox state was fitted with a different program "
                                 f"(state {str(got)[:12]} vs kit/tox/solver.py {want[:12]})")
            return blob["state"]
        # No frozen state: refit. Needs the toxicity corpus, which the kit does not ship.
        sys.path.insert(0, os.path.join(ROOT, "evolve"))
        ti_dir = os.path.join(PROGRAMS_DIR, "tox")
        saved = list(sys.path); sys.path.insert(0, ti_dir)
        try:
            import tox_instances as TI
            rows = TI._rows()
            assert not any(r.get("gene") == GENE for r in rows), f"{GENE} in the tox fit pool"
            return self.tox.fit(rows, np.random.default_rng(0))
        finally:
            sys.path[:] = saved

    def score(self, cands):
        """[Cand] -> [{potency, tox, margin, offtarget_detail}]"""
        rows = [{"aso": c.aso(self.seq), "sugars": c.sugars, "backbone": list(c.bb),
                 "target": {"gene": GENE, "frame": FRAME}, "conditions": {},
                 "m5c": [0] * c.length} for c in cands]
        self.A.load(self._res, ctxs=rows)
        rng = np.random.default_rng(0)
        pot = np.ravel(self.pot.score(
            [r["aso"] for r in rows], [r["sugars"] for r in rows], [r["backbone"] for r in rows],
            [r["target"] for r in rows], [r["conditions"] for r in rows], self.pstate, rng)).astype(float)
        tox = np.ravel(self.tox.score(
            [r["aso"] for r in rows], [r["sugars"] for r in rows], [r["backbone"] for r in rows],
            [r["m5c"] for r in rows], self.tstate, rng)).astype(float)
        tox = np.maximum(tox, TOX_FLOOR)
        out = []
        for c, r, p, t in zip(cands, rows, pot, tox):
            hit = self.mtab.get(f"{c.start},{c.length}")
            if hit is not None and hit.get("margin") is not None:
                row = {"potency": round(float(p), 4), "tox": round(float(t), 3),
                       "margin": hit["margin"], "offtarget_detail": hit.get("detail", [])}
                out.append(self._add_ot(row, c))
                continue
            assert not REQUIRE_TABLES, (
                f"no margin-table entry for start={c.start} len={c.length}; the live "
                f"off-target fallback needs the external tool registry, which this "
                f"deployment does not have. Rebuild the table or unset ASO_REQUIRE_TABLES.")
            win = self.seq[max(0, c.start - self.OT.FLANK):c.start + c.length + self.OT.FLANK]
            try:
                o = self.OT.offtarget(r["aso"], r["sugars"], r["backbone"],
                                      exclude=self.exclude, min_len=16, on_target_site=win)
            except Exception as exc:
                o = {"margin": None, "detail": [], "_err": str(exc)[:120]}
            row = {"potency": round(float(p), 4), "tox": round(float(t), 3),
                   "margin": o.get("margin"), "offtarget_detail": o.get("detail", [])}
            out.append(self._add_ot(row, c))
        return out

    def _add_ot(self, row, c):
        """Attach the rebuilt off-target axis from its own table.

        Both axes are emitted from one pass so the dominance analysis can be reported on
        each without re-scoring, and so `margin` keeps the value the existing anchor
        check in sdgap/verify_sd.py expects. A missing table leaves the columns None
        rather than failing: the margin run must stay reproducible without it.
        """
        hit = self.ottab.get(f"{c.start},{c.length}") or {}
        row["ot_mm"] = hit.get("best_offtarget_mm")
        row["ot_n_substrate"] = hit.get("n_substrate_genes")
        row["ot_worst_dg"] = hit.get("worst_dg")
        row["ot_worst_dg_mm"] = hit.get("worst_dg_mm")
        row["ot_on_dg"] = hit.get("on_target_dg")
        row["ot_selectivity"] = hit.get("selectivity")
        row["ot_detail"] = hit.get("detail", [])
        mp = self.mptab.get(f"{c.start},{c.length}")
        if mp is not None:
            row["margin_premrna"] = mp.get("margin_premrna")
            row["mp_on_dg"] = mp.get("on_dg_acc")
            row["mp_worst_dg"] = mp.get("worst_dg_acc")
            row["mp_register_miss"] = mp.get("n_register_miss")
            return row
        # Table miss (e.g. intronic site with SDGAP_ALLOW_INTRON=1). Compute a live
        # accessibility-aware pre-mRNA margin, mirroring build_margin_premrna.py: BLAST +
        # top-K fetches from the pre-mRNA FASTA, RNAup with FLANK=200 on each off-target
        # window, worst case over register-ok hits only, on-target RNAup in the target pre-mRNA.
        assert not REQUIRE_TABLES, (
            f"no margin_premrna-table entry for start={c.start} len={c.length}; "
            f"live fallback requires ASO_REQUIRE_TABLES unset.")
        # Disk-backed cell cache: margin_premrna is a pure function of (start, length), so
        # every design at the same cell gets the same value. Persisting the cache across
        # agent runs incrementally grows the precomputed table, so the first agent pays the
        # RNAup cost and every subsequent agent hits the cache. Cache key includes the
        # TOP_K_MP and MM_SUBSTRATE parameters so a param change doesn't poison the cache.
        if not hasattr(self, "_mp_cache"):
            self._mp_cache_path = os.environ.get("ASO_LIVE_MP_CACHE",
                os.path.join(PROGRAMS_DIR, "..", "cache", "live_margin_premrna.json"))
            self._mp_cache = {}
            if os.path.exists(self._mp_cache_path):
                import json as _j
                try:
                    self._mp_cache = _j.load(open(self._mp_cache_path))
                except Exception:
                    self._mp_cache = {}
        cache_key = f"{c.start},{c.length}"
        cached = self._mp_cache.get(cache_key)
        if cached is not None:
            row["margin_premrna"] = cached.get("margin_premrna")
            row["mp_on_dg"] = cached.get("mp_on_dg")
            row["mp_worst_dg"] = cached.get("mp_worst_dg")
            row["mp_register_miss"] = cached.get("mp_register_miss")
            return row
        row["margin_premrna"] = None
        row["mp_on_dg"] = row["mp_worst_dg"] = row["mp_register_miss"] = None
        try:
            if not hasattr(self, "OT_PRE"):
                sys.path.insert(0, HERE)
                import offtarget_premrna as OTP, premrna_fasta as PF
                self.OT_PRE = OTP
                self.PF = PF
                # Under an anonymised target pack, `self.exclude` holds the opaque label
                # (e.g. "T1"), which won't match the real gene symbols BLAST returns. For
                # LIVE pre-mRNA screening we need the real on-target symbol so target-self
                # hits don't dominate the worst-case. Operator passes it via env; the agent
                # never sees this variable.
                import os as _os
                _ex_live = _os.environ.get("ASO_LIVE_EXCLUDE_GENES", "")
                self._live_exclude = (tuple(g.strip().upper() for g in _ex_live.split(",") if g.strip())
                                      or self.exclude)
            FLANK_MP = 200
            TOP_K_MP = 12   # match build_margin_premrna.py's TOP_HITS=12
            # 1. BLAST + footprints, actionable-only (full-footprint mm <= MM_SUBSTRATE)
            # to match the published margin table's gating. No max_footprints cap --
            # actionable_only alone keeps the set small (~tens of hits typically); the
            # scoring loop below further caps to TOP_K_MP by bitscore.
            aso_q = c.aso(self.seq)
            raw = self.OT_PRE._blast({"q": self.OT_PRE._rc(aso_q)})
            fps = self.OT_PRE._footprints(aso_q, "\n".join(ln for ln in raw.splitlines()
                                                           if ln.split("\t", 1)[0] == "q"),
                                          self._live_exclude, actionable_only=True)
            # 2. On-target RNAup on the local pre-mRNA flanked window
            lo = max(0, c.start - FLANK_MP)
            on_win = self.seq[lo:c.start + c.length + FLANK_MP]
            on_r = self.A.rnaup(aso_q, on_win) or {}
            on_acc = on_r.get("total_energy")
            on_reg = (on_r.get("target_start") is not None
                      and abs(on_r["target_start"] - (c.start - lo + 1)) <= 2)
            row["mp_on_dg"] = None if on_acc is None else round(on_acc, 2)
            # 3. Per-off-target RNAup on accessibility-flanked windows from pre-mRNA FASTA
            scored = []
            miss = 0
            for h in sorted(fps.values(), key=lambda x: -x["bits"])[:TOP_K_MP]:
                gid = h.get("_gid")
                p = h.get("pos", 0) - 1
                rec_len = h.get("_rec_len", 0)
                if not gid or p < 0: continue
                wlo = max(0, p - FLANK_MP)
                whi = min(rec_len, p + c.length + FLANK_MP) if rec_len else p + c.length + FLANK_MP
                win = self.PF.fetch(gid, wlo, whi)
                if not win: continue
                rr = self.A.rnaup(aso_q, win) or {}
                dg = rr.get("total_energy")
                ts = rr.get("target_start")
                reg = ts is not None and abs(ts - (p - wlo + 1)) <= 2
                if dg is None: continue
                if reg:
                    scored.append(dg)
                else:
                    miss += 1
            if scored and on_acc is not None:
                worst = min(scored)
                row["margin_premrna"] = round(worst - on_acc, 2)
                row["mp_worst_dg"] = round(worst, 2)
            row["mp_register_miss"] = miss
            # Persist to the disk-backed cell cache. Atomic rename so a crash can't leave
            # a half-written file. One write per newly-computed cell is cheap (<< BLAST).
            self._mp_cache[cache_key] = {"margin_premrna": row["margin_premrna"],
                                         "mp_on_dg": row["mp_on_dg"],
                                         "mp_worst_dg": row["mp_worst_dg"],
                                         "mp_register_miss": row["mp_register_miss"]}
            try:
                import json as _j, tempfile as _tf
                os.makedirs(os.path.dirname(self._mp_cache_path), exist_ok=True)
                tmp = self._mp_cache_path + ".tmp"
                with open(tmp, "w") as _fh:
                    _j.dump(self._mp_cache, _fh)
                os.replace(tmp, self._mp_cache_path)
            except Exception:
                pass
        except Exception as exc:
            row["_mp_err"] = str(exc)[:120]
        return row
