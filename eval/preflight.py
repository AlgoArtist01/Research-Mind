"""Run this FIRST.  python -m eval.preflight
Checks the things that silently turn a 'real' evaluation into a mock one."""
import os, json, requests
from eval import harness as H

def ok(m): print("  [ OK ]", m)
def bad(m): print("  [FAIL]", m)
def warn(m): print("  [WARN]", m)

def main():
    H.instrument(use_cache=False)
    from backend.clients import claude_client as cc
    print("1. Gemini")
    c = cc.ClaudeClient(); print("   model constant:", cc._GEMINI_MODEL, "| provider:", c.provider)
    if c.provider != "gemini": bad("no GEMINI_API_KEY -> mock mode. Evaluation would NOT be real.")
    else:
        H.LLM_LOG.clear(); out = c.complete("Reply with exactly: OK", max_tokens=2000); r = H.LLM_LOG[-1]
        (bad if r["mock_fallback"] else ok)(f"call returned {out[:30]!r} (mock_fallback={r['mock_fallback']}); if FAIL, check the model id / quota in the logs above")
        H.LLM_LOG.clear()
        out = c.complete('Return ONLY JSON {"method":"a","dataset":"b","key_metric":"c","limitation":"d"} for the paper "Attention is all you need".', max_tokens=2000)
        try: json.loads(out); ok("JSON extraction-style call parses")
        except Exception: warn(f"JSON call did not parse -> truncation/thinking-token budget? got {out[:80]!r}")
        if H.LLM_LOG and H.LLM_LOG[-1]["mock_fallback"]: bad("JSON call fell back to mock")
        print("   Thinking-token test (same prompt, thinking default vs LLM_THINKING):")
        probe = "In two sentences, what is the main contribution of the paper 'Attention Is All You Need'?"
        old = os.environ.pop("LLM_THINKING", None); res = {}
        for label, val in (("default", None), ("minimal", "minimal"), ("budget 0", "0")):
            if val is None: os.environ.pop("LLM_THINKING", None)
            else: os.environ["LLM_THINKING"] = val
            H.LLM_LOG.clear(); c.complete(probe + f" [{label}]", max_tokens=2000); r = H.LLM_LOG[-1]
            res[label] = r
            print(f"     {label:<8} in={r['tokens_in']:>5}  out={r['tokens_out']:>4}  thinking={r['tokens_think']:>5}  " + ("<-- API rejected this setting (fell back to mock)" if r["mock_fallback"] else ""))
        os.environ.pop("LLM_THINKING", None)
        if old: os.environ["LLM_THINKING"] = old
        good = [k for k in ("minimal", "budget 0") if not res[k]["mock_fallback"]]
        (ok if good else warn)("settings the model accepts: " + (", ".join(good) if good else "none -> thinking cannot be reduced; expect higher output cost"))
    print("2. Semantic Scholar")
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY"); (ok if key else warn)("API key " + ("set" if key else "NOT set (expect 429s with 10 topics; get a free key)"))
    for fields in ("title,externalIds,citationCount,citations.paperId", "title,externalIds,references.paperId,references.externalIds"):
        try:
            r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search", params={"query": "attention is all you need", "limit": 3, "fields": fields},
                             headers={"x-api-key": key} if key else {}, timeout=30)
            if r.status_code != 200: warn(f"fields={fields.split(',')[-1]} -> HTTP {r.status_code}"); continue
            d = r.json()["data"]; n = lambda k: sum(len(x.get(k) or []) for x in d)
            ok(f"fields '{fields.split(',')[-1]}' accepted; citations={n('citations')} references={n('references')} in 3 results")
        except Exception as e: bad(f"S2 request failed: {e}")
    print("3. arXiv + PDF")
    try:
        r = requests.get("http://export.arxiv.org/api/query?search_query=all:transformer&max_results=1", timeout=30); (ok if r.status_code == 200 else bad)(f"arXiv HTTP {r.status_code}")
        r = requests.get("https://arxiv.org/pdf/1706.03762.pdf", timeout=30, headers={"User-Agent": "Mozilla/5.0"}); (ok if r.content.startswith(b"%PDF") else bad)("PDF download returns a PDF")
    except Exception as e: bad(f"network: {e}")
    print("4. Embeddings")
    try:
        from backend.data.vector_store import VectorStore
        v = VectorStore(); (bad if v.embeddings_degraded else ok)("embedding model " + ("NOT loaded -> hash vectors; similarity edges are meaningless" if v.embeddings_degraded else "loaded"))
    except Exception as e: bad(f"Chroma: {e}")

if __name__ == "__main__":
    main()
