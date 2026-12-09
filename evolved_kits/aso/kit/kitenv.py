"""Point the kit's code at the kit's own folder. Import and call activate() FIRST.

Every path the scorer reads is an environment variable with the published run's absolute path
as its default, so this file is the whole difference between "runs out of the original
workstation" and "runs out of this folder". `setdefault` throughout: an operator who exports a
variable before launching keeps it, which is how you point the kit at a rebuilt table without
editing anything.

ORDER MATTERS. objective and score_sd read these at MODULE IMPORT time, so activate()
must run before the first `import objective`. run.py does that; if you drive the kit
yourself, do the same.
"""
import os
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
_DONE = []


def activate():
    """Idempotent. Sets the environment and sys.path, and returns the kit root."""
    if _DONE:
        return KIT
    E = os.environ

    # --- where the vendored LASO tree lives. It keeps LASO's own layout (searcher/,
    # helicase/, helicase/best/, aso_learn/) precisely so this one variable is enough and no
    # vendored file needed an edit.
    E.setdefault("ASO_LASO_ROOT", f"{KIT}/vendor")
    E.setdefault("LASO_ROOT", f"{KIT}/vendor")

    # --- fitted state: three models, no corpus.
    E.setdefault("ASO_POTENCY_STATE", f"{KIT}/state/potency_state.pkl")
    E.setdefault("ASO_TOX_STATE", f"{KIT}/state/tox_state.pkl")
    E.setdefault("ASO_SD_ARTIFACT", f"{KIT}/state/sd_artifact.pkl")

    # --- precomputed tables. All four are pure functions of (start, length) -- no choice of
    # sugar or backbone moves them -- which is what makes shipping them instead of a BLAST
    # database and a ViennaRNA install legitimate rather than a shortcut.
    # Deliberately NOT set: ASO_SD_RESOURCES, ASO_MARGIN_TABLE*, ASO_OFFTARGET_TABLE and
    # ASO_TRANSCRIPT_CACHE. Every one of those is target data, and the kit has none. They
    # default, in search/target.py, to files inside whatever pack ASO_TARGET_PACK names, so
    # the operator chooses the target at run time and an unset pack fails loudly instead of
    # quietly scoring against a target baked into the folder.
    # The design grammar the published run used: symmetric wings and MOE-only, NO gap lock.
    # These gate legality only. They are set here rather than changed in the source modules,
    # whose own defaults (lock on, cEt allowed) belong to later work, and an operator export
    # still wins because every line is a setdefault.
    E.setdefault("SDGAP_SYMMETRIC", "1")
    E.setdefault("SDGAP_MOE_ONLY", "1")
    E.setdefault("SDGAP_GAPLOCK", "0")
    E.setdefault("ASO_PROGRAMS_DIR", f"{KIT}/programs")
    # SDGAP_LIVE_MARGINS: when "1", any (start, length) not in the shipped margin tables
    # falls through to live (BLAST + RNAup). The tables themselves stay in use as a
    # precomputed cache -- live and table produce the same value (both use the actionable
    # mm <= MM_SUBSTRATE gate), so using the table for exonic cells doesn't change the
    # answer, just skips redundant work. Only intronic cells (SDGAP_ALLOW_INTRON=1) go live.
    if E.get("SDGAP_LIVE_MARGINS", "0") == "1":
        E.setdefault("ASO_REQUIRE_TABLES", "0")
        # Live margin_premrna needs A.rnaup, which routes through tools.core.suite --
        # not vendored in the shippable kit, but available in the source tree. Point
        # PYTHONPATH at the source toolkits/ when LIVE_MARGINS is on. This ties the
        # kit to a specific workstation and is not ship-safe.
        _toolkits = os.environ.get("ASO_LIVE_TOOLKITS",
                                   "/path/to/ribovolve/aso/toolkits")
        _existing = E.get("PYTHONPATH", "")
        if _toolkits not in _existing.split(":"):
            E["PYTHONPATH"] = f"{_toolkits}:{_existing}" if _existing else _toolkits


    # --- the 790 MB record-keyed corpus precompute. MEASURED to be read zero times when
    # scoring novel designs against this target (0 of 4,050 resource keys present; aso_api's
    # content index comes out empty), so the kit runs with none of it. The scorer already
    # tolerated an empty list; this is the only variable set to a literal empty string.
    E.setdefault("ASO_KIT_POOLS", "")

    # --- a margin-table miss would otherwise fall through to a live RNAup/BLAST call, which
    # needs an external tool registry the kit does not carry; the live call would then return
    # margin None, and a None objective silently reads as unconstrained. Raise instead.
    E.setdefault("ASO_REQUIRE_TABLES", "1")

    # --- scratch and output. LASO_CACHE is what keeps aso_learn/paths.py off /work; the
    # directory is intentionally empty, so every disk-cache tier reports a miss and the
    # primitives are computed in process.
    E.setdefault("LASO_CACHE", f"{KIT}/cache")
    E.setdefault("LASO_TOOLS_HOME", f"{KIT}/cache/tool_home")
    E.setdefault("ASO_RUN_OUT_DIR", f"{KIT}/runs")
    E.setdefault("ASO_TOOLS_PKG", f"{KIT}/toolkits")

    # --- the LLM client. No key travels with the kit: openrouter.py reads a key FILE, and
    # OPENROUTER_KEY_FILE is the operator's to set.
    E.setdefault("ASO_OPENROUTER_PY", f"{KIT}/vendor/openrouter.py")

    os.makedirs(f"{KIT}/cache", exist_ok=True)
    os.makedirs(f"{KIT}/cache/tool_home", exist_ok=True)
    os.makedirs(f"{KIT}/runs", exist_ok=True)

    for p in (f"{KIT}/vendor", f"{KIT}/vendor/helicase/best", f"{KIT}/vendor/helicase",
              f"{KIT}/vendor/searcher", f"{KIT}/search/sdgap", f"{KIT}/search",
              f"{KIT}/toolkits/core_api"):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Live margin calls need tools.core.suite; the kit does not vendor the tool suite
    # (it is >100 files with its own catalog), so under SDGAP_LIVE_MARGINS=1 we borrow
    # it from the source checkout. Not ship-safe; dev-only.
    if os.environ.get("SDGAP_LIVE_MARGINS", "0") == "1":
        _tk = os.environ.get("ASO_LIVE_TOOLKITS",
                             "/path/to/ribovolve/aso/toolkits")
        if _tk not in sys.path and os.path.isdir(_tk):
            sys.path.insert(0, _tk)
    _DONE.append(True)
    return KIT
