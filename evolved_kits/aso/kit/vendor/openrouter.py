"""Minimal OpenRouter client for the search-agent arms.

Separate from core/llm.py (Bedrock) on purpose: the agent arms must run on the
same model the evolution ran on, and keeping the two clients apart means
neither experiment can silently inherit the other's defaults.

Cost: the key is BYOK, so the per-call `cost` field comes back 0 -- but the
spend is NOT invisible. The key carries `include_byok_in_limit: true`, so BYOK
dollars are metered against both the key limit and the workspace budget, and
GET /api/v1/key reports them. `budget()` reads that meter; `complete()` only
counts tokens, which is a proxy, so prefer `budget()` for real spend.

A 401/402/403 means out of credit or a bad key. Retrying it cannot succeed and
is not free: a previous run burned ~$65 re-sending 10k-token prompts into a
hard 403 five times each. Those codes raise BudgetError immediately instead.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

KEY_FILE = Path("/path/to/ribovolve/openrouter.key")
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
KEY_ENDPOINT = "https://openrouter.ai/api/v1/key"
FATAL_HTTP = (401, 402, 403)


class BudgetError(RuntimeError):
    """Out of credit, or the key is rejected. Never retried, never caught by
    the per-turn handler -- it aborts the chain so the run stops at the wall
    instead of spending the next chain's budget discovering the same thing."""


class OpenRouterLM:
    def __init__(self, model="openai/gpt-6.1-sol", timeout=300, retries=4,
                 temperature=None):
        self.model, self.timeout, self.retries = model, timeout, retries
        self.temperature = temperature
        self._key = None
        self._lock = threading.Lock()
        # cached_tokens is the v2 prompt format's whole justification: it is
        # billed at $0.10/M instead of $2.00/M, so the ratio of cached to
        # input tokens IS the saving, measured rather than assumed.
        # `cost` is 0 under BYOK, but usage.cost_details.upstream_inference_cost
        # carries the real dollars for the call -- exact, per call, no extra
        # request. That is the authoritative meter; budget() is the cross-check.
        # reasoning_tokens is tracked because it is most of the latency: a
        # typical agent turn in the 2026-11-10 run spent ~390 of ~530 completion
        # tokens thinking before emitting a ~30-token proposal.
        self.stats = dict(calls=0, input_tokens=0, output_tokens=0,
                          cached_tokens=0, reasoning_tokens=0,
                          upstream_cost_usd=0.0, errors=0)

    def key(self):
        if self._key is None:
            if KEY_FILE.stat().st_mode & 0o077:
                raise SystemExit(f"{KEY_FILE} is group/world readable; chmod 600 it")
            self._key = KEY_FILE.read_text().strip()
        return self._key

    def complete(self, messages, max_tokens=2000) -> str:
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": max_tokens, "usage": {"include": True}}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode()
        last = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(
                ENDPOINT, data=body,
                headers={"Authorization": f"Bearer {self.key()}",
                         "Content-Type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=self.timeout))
            except urllib.error.HTTPError as e:
                if e.code in FATAL_HTTP:
                    with self._lock:
                        self.stats["errors"] += 1
                    raise BudgetError(
                        f"HTTP {e.code} from OpenRouter -- out of credit or bad key. "
                        f"Check `{KEY_ENDPOINT}`; not retrying.") from None
                last = e
                with self._lock:
                    self.stats["errors"] += 1
                time.sleep(min(2 ** attempt * 3, 60))
                continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last = e
                with self._lock:
                    self.stats["errors"] += 1
                time.sleep(min(2 ** attempt * 3, 60))
                continue
            if "choices" not in r:
                last = RuntimeError(str(r)[:400])
                with self._lock:
                    self.stats["errors"] += 1
                time.sleep(min(2 ** attempt * 3, 60))
                continue
            u = r.get("usage") or {}
            with self._lock:
                self.stats["calls"] += 1
                self.stats["input_tokens"] += int(u.get("prompt_tokens") or 0)
                self.stats["output_tokens"] += int(u.get("completion_tokens") or 0)
                det = u.get("prompt_tokens_details") or {}
                self.stats["cached_tokens"] += int(det.get("cached_tokens") or 0)
                cdet = u.get("completion_tokens_details") or {}
                self.stats["reasoning_tokens"] += int(cdet.get("reasoning_tokens") or 0)
                self.stats["upstream_cost_usd"] += float(
                    (u.get("cost_details") or {}).get("upstream_inference_cost") or 0.0)
            return r["choices"][0]["message"]["content"] or ""
        raise RuntimeError(f"OpenRouter failed after {self.retries + 1} tries: {last}")


def budget(key_file: Path = KEY_FILE) -> dict:
    """The key's real spend meter, BYOK included. Returns the binding budget."""
    key = Path(key_file).read_text().strip()
    req = urllib.request.Request(
        KEY_ENDPOINT, headers={"Authorization": f"Bearer {key}"})
    d = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    eff = d.get("effective_budget") or {}
    return {"scope": eff.get("scope"),
            "limit_usd": eff.get("limit_usd"),
            "spend_usd": eff.get("spend_usd"),
            "remaining_usd": eff.get("remaining_usd"),
            "byok_usage": d.get("byok_usage"),
            "all_budgets": d.get("budgets", [])}


def require_budget(min_usd: float, key_file: Path = KEY_FILE) -> dict:
    """Preflight. Refuse to start a run that cannot pay for itself."""
    b = budget(key_file)
    worst = min((x["remaining_usd"] for x in b["all_budgets"]
                 if x.get("remaining_usd") is not None), default=None)
    if worst is not None and worst < min_usd:
        raise SystemExit(
            f"only ${worst:.2f} left on the tightest budget "
            f"({b['scope']}); this run wants ${min_usd:.2f}. Refusing to start.")
    return b
