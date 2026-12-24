"""Shared helpers: paths, LLM instrumentation, statistics."""
import os, sys, json, time, re, hashlib, threading, contextlib
from pathlib import Path
import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(ROOT))
RUNS, RESULTS, FIGS = EVAL_DIR / "runs", EVAL_DIR / "results", EVAL_DIR / "figures"
for _p in (RUNS, RESULTS, FIGS):
    _p.mkdir(exist_ok=True)

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend" / ".env")
except Exception:
    pass


# ----------------------------------------------------------------- io
def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)

def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def read_csv_rows(path):
    """Read a hand-edited CSV robustly: Excel 'CSV UTF-8' (BOM), Google Sheets (plain UTF-8) or old Excel 'CSV' (cp1252)."""
    import csv, io
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    return list(csv.DictReader(io.StringIO(text, newline="")))

def topic_dirs():
    return sorted(d for d in RUNS.iterdir() if d.is_dir() and (d / "state.json").exists())


# ----------------------------------------------------------------- LLM instrumentation
LLM_LOG, _lock, _tls = [], threading.Lock(), threading.local()
_STAGE = {"name": "none"}
_CACHE = {}
_CACHE_PATH = RUNS / "llm_cache.jsonl"

def set_stage(name):
    _STAGE["name"] = name

MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "4"))
_MIN_INTERVAL = float(os.environ.get("LLM_MIN_INTERVAL", "0"))
_thr_lock, _last = threading.Lock(), [0.0]

def _throttle():
    if _MIN_INTERVAL <= 0:
        return
    with _thr_lock:
        wait = _last[0] + _MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()

def _price():
    try:
        return float(os.environ["LLM_PRICE_IN"]), float(os.environ["LLM_PRICE_OUT"])    # USD per 1M tokens, from the live pricing page
    except Exception:
        return None

_LEDGER = RUNS / "spend.json"

def ledger():
    return load_json(_LEDGER, {"usd": 0.0, "calls": 0, "tokens_in": 0, "tokens_out": 0})

def _ledger_add(tin, tout):
    """Persistent running total of estimated spend. Hard-stops the process at LLM_BUDGET_USD."""
    p = _price()
    with _lock:
        d = ledger()
        d["calls"] += 1; d["tokens_in"] += tin; d["tokens_out"] += tout
        if p:
            d["usd"] += (tin * p[0] + tout * p[1]) / 1e6
        save_json(d, _LEDGER)
    budget = float(os.environ.get("LLM_BUDGET_USD", "0") or 0)
    if budget and p and d["usd"] >= budget:
        print(f"\nBUDGET GUARD: estimated spend ${d['usd']:.2f} reached LLM_BUDGET_USD={budget}. Stopping now.\n"
              "Every paid answer is cached; raise the budget (or wait) and re-run the same command to continue for free up to this point.", flush=True)
        os._exit(3)

def _think_cfg():
    """LLM_THINKING=minimal|low|medium|high  -> thinking_level ; LLM_THINKING=0 (or an int) -> thinking_budget.
    Thinking tokens are billed as OUTPUT tokens, so on extraction/summary calls they are usually the biggest cost."""
    v = os.environ.get("LLM_THINKING", "").strip().lower()
    if not v:
        return None
    from google.genai import types
    if v.lstrip("-").isdigit():
        return types.ThinkingConfig(thinking_budget=int(v))
    return types.ThinkingConfig(thinking_level=v.upper())

def instrument(use_cache=True):
    """Wrap ClaudeClient.complete to log latency/size/tokens/mock-fallback for every call.
    A call counts as `mock_fallback` when the client was configured for Gemini but
    returned a mock answer (API error, empty response, ...). That silently corrupts a
    'real' run, so every experiment reports this rate."""
    from backend.clients import claude_client as cc
    if getattr(cc.ClaudeClient, "_instrumented", False):
        return
    if use_cache and _CACHE_PATH.exists():
        for line in open(_CACHE_PATH, encoding="utf-8"):
            try:
                r = json.loads(line); _CACHE[r["k"]] = r["v"]
            except Exception:
                pass
    try:                                   # real token usage + thinking control, injected at the SDK call
        from google.genai import models as gm
        orig_gc = gm.Models.generate_content

        def gc(self, *a, **k):
            tc, cfg = _think_cfg(), k.get("config")
            if tc is not None and cfg is not None:
                cfg.thinking_config = tc
            r = orig_gc(self, *a, **k)
            um = getattr(r, "usage_metadata", None)
            if um:
                tin, tout, tth = um.prompt_token_count or 0, um.candidates_token_count or 0, getattr(um, "thoughts_token_count", 0) or 0
                acc = getattr(_tls, "acc", None)
                if acc is not None:
                    acc[0] += tin; acc[1] += tout; acc[2] += tth
                _ledger_add(tin, tout + tth)
            return r
        gm.Models.generate_content = gc
    except ImportError:
        pass
    if _price() is None:
        print("NOTE: LLM_PRICE_IN / LLM_PRICE_OUT not set -> spend is not computed and LLM_BUDGET_USD cannot protect you.", flush=True)
    orig, orig_mock = cc.ClaudeClient.complete, cc.ClaudeClient._mock_response

    def mock_wrap(self, prompt):
        _tls.mock = True
        return orig_mock(self, prompt)

    def complete(self, prompt, system="You are an AI research assistant.", max_tokens=2000, temperature=0.0):
        model = getattr(cc, "_GEMINI_MODEL", "")
        key = hashlib.sha256(f"{model}|{os.environ.get('LLM_THINKING', '')}|{system}|{temperature}|{max_tokens}|{prompt}".encode()).hexdigest()
        cached, retries = False, 0
        _tls.acc = [0, 0, 0]
        if use_cache and self.provider == "gemini" and key in _CACHE:
            out, cached, _tls.mock = _CACHE[key], True, False
            t0 = time.perf_counter()
        else:
            while True:
                _throttle()                                  # LLM_MIN_INTERVAL seconds between calls (RPM limits)
                t0 = time.perf_counter(); _tls.mock = False
                out = orig(self, prompt, system, max_tokens, temperature)
                # ClaudeClient swallows API errors (429 etc.) and returns mock text. Retry instead of keeping it.
                if _tls.mock and self.provider == "gemini" and retries < MAX_RETRIES:
                    retries += 1; time.sleep(min(120, 15 * 2 ** (retries - 1))); continue
                break
            if use_cache and self.provider == "gemini" and not _tls.mock:
                with _lock:
                    _CACHE[key] = out
                    with open(_CACHE_PATH, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"k": key, "v": out}) + "\n")
        rec = dict(stage=_STAGE["name"], provider=self.provider, model=model,
                   latency_s=time.perf_counter() - t0, prompt_chars=len(prompt) + len(system),
                   resp_chars=len(out or ""), cached=cached,
                   mock_fallback=bool(_tls.mock and self.provider == "gemini"),
                   mock_config=bool(self.provider == "mock"), retries=retries,
                   tokens_in=_tls.acc[0], tokens_out=_tls.acc[1], tokens_think=_tls.acc[2])
        with _lock:
            LLM_LOG.append(rec)
        return out

    cc.ClaudeClient._mock_response, cc.ClaudeClient.complete = mock_wrap, complete
    cc.ClaudeClient._instrumented = True

def require_real_llm(allow_mock=False):
    from backend.clients.claude_client import ClaudeClient
    prov = ClaudeClient().provider
    if prov == "mock" and not allow_mock:
        sys.exit("ERROR: GEMINI_API_KEY not set -> ClaudeClient would run in MOCK mode.\n"
                 "Put the key in backend/.env (or export it) or pass --allow-mock for a smoke test.")
    return prov

@contextlib.contextmanager
def judge_model():
    """Use JUDGE_MODEL (env) for LLM-as-judge calls; avoids self-preference if it differs."""
    from backend.clients import claude_client as cc
    old, old_think = cc._GEMINI_MODEL, os.environ.get("LLM_THINKING")
    cc._GEMINI_MODEL = os.environ.get("JUDGE_MODEL", old)
    if os.environ.get("JUDGE_THINKING"):            # judging benefits from reasoning even if generation runs at 'minimal'
        os.environ["LLM_THINKING"] = os.environ["JUDGE_THINKING"]
    try:
        yield cc._GEMINI_MODEL
    finally:
        cc._GEMINI_MODEL = old
        if old_think is None: os.environ.pop("LLM_THINKING", None)
        else: os.environ["LLM_THINKING"] = old_think

def llm_summary(log):
    by = {}
    for r in log:
        s = by.setdefault(r["stage"], dict(calls=0, latency_s=0.0, prompt_chars=0, resp_chars=0, mock_fallback=0, cached=0,
                                           tokens_in=0, tokens_out=0, tokens_think=0))
        s["calls"] += 1; s["latency_s"] += r["latency_s"]; s["prompt_chars"] += r["prompt_chars"]
        s["resp_chars"] += r["resp_chars"]; s["mock_fallback"] += int(r["mock_fallback"]); s["cached"] += int(r["cached"])
        s["tokens_in"] += r.get("tokens_in", 0); s["tokens_out"] += r.get("tokens_out", 0); s["tokens_think"] += r.get("tokens_think", 0)
    return by


# ----------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))

def cluster_bootstrap(groups, stat, n_boot=1000, seed=0):
    """groups: dict key -> list of rows. Resample *keys* (e.g. papers) with replacement,
    because the 4 fields / 3 variants of one paper are not independent."""
    rng = np.random.default_rng(seed)
    keys = list(groups)
    if not keys:
        return (float("nan"),) * 3
    pt = stat([r for k in keys for r in groups[k]])
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        vals.append(stat([r for i in pick for r in groups[keys[i]]]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return (float(pt), float(lo), float(hi))

def load_graph(d):
    from networkx.readwrite import json_graph
    key = "links" if "links" in d else "edges"
    try:
        return json_graph.node_link_graph(d, directed=True, multigraph=True, edges=key)
    except TypeError:
        return json_graph.node_link_graph(d, directed=True, multigraph=True)
