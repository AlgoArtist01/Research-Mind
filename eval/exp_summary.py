"""E4. Summary faithfulness + attribution-tag correctness, and error propagation from extraction.
  python -m eval.exp_summary judge | analyze
Evidence = what the pipeline itself saw: title+abstract for abstract-only papers, and the same first-12,000-character
full-text window for papers extracted from a PDF. A sentence that repeats an extraction error is unsupported."""
import sys, random, re
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from eval import harness as H
from eval.config import N_SUMMARY_PAPERS, SEED

PROMPT = """Evidence (the text the summariser had access to: title + abstract, or the first part of the full paper text):
<<<
{ev}
>>>
Sentences from an automatically written summary of the paper, each ending with a [Source: X] tag naming the field it claims to draw on:
{sents}
For each numbered sentence return:
 "supported": true if every factual claim is stated or directly entailed by the evidence, else false
 "tag_ok": true if the [Source: X] tag names the kind of information the sentence actually conveys (Method / Dataset / Key Metric / Limitation / Abstract); false if the tag is wrong or missing
Return ONLY a JSON list: [{{"i":1,"supported":true,"tag_ok":true}}, ...]"""

def norm_judged(j):
    """Accept the shapes the judge model actually returns: a list of dicts, {"results": [...]}, or {"1": {...}, "2": {...}}."""
    if isinstance(j, dict):
        lst = next((v for v in j.values() if isinstance(v, list)), None)
        if lst is None:
            lst = [dict(v, i=int(k)) for k, v in j.items() if isinstance(v, dict) and str(k).strip().isdigit()]
        j = lst
    if not isinstance(j, list):
        return None
    out = [x for x in j if isinstance(x, dict) and "supported" in x]
    for n, x in enumerate(out):
        x.setdefault("i", n + 1)
    return out or None


def _truthy(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("true", "yes", "1")

def normalize(j):
    """Accept the judge's answer in any of the shapes models produce: a list of objects, {"results": [...]},
    {"1": {...}, "2": {...}}, or a list that contains stray strings. Returns a clean list or None."""
    if isinstance(j, dict):
        lst = next((j[k] for k in ("results", "sentences", "judgements", "judgments", "items", "data") if isinstance(j.get(k), list)), None)
        if lst is None:
            keyed = [dict(v, i=int(k)) for k, v in j.items() if isinstance(v, dict) and re.fullmatch(r"\d+", str(k))]
            lst = keyed if keyed else ([j] if "supported" in j else [])
        j = lst
    out = []
    for idx, x in enumerate(j if isinstance(j, list) else []):
        if isinstance(x, dict) and "supported" in x:
            try: i = int(x.get("i", idx + 1))
            except Exception: i = idx + 1
            out.append(dict(i=i, supported=_truthy(x["supported"]), tag_ok=_truthy(x.get("tag_ok", True))))
    return out or None

def judge():
    from backend.agents.extraction import _parse_json_from_llm
    from backend.clients.claude_client import ClaudeClient
    H.require_real_llm("--allow-mock" in sys.argv); H.instrument(); cli = ClaudeClient()
    items = []
    for d in H.topic_dirs():
        st = H.load_json(d / "state.json"); P = {p["id"]: p for p in st["papers"]}; R = {r["paper_id"]: r for r in st["extracted_fields"]}
        for s in st["summaries"]:
            if s["paper_id"] in P and not s["summary_text"].startswith("Summary unavailable"):
                r = R.get(s["paper_id"], {})
                items.append(dict(slug=d.name, pid=s["paper_id"], paper=P[s["paper_id"]], status=r.get("verification_status", "unverified"),
                                  abstract_only=r.get("abstract_only", True), sents=[a["sentence"] for a in s["attributions"]]))
    random.Random(SEED).shuffle(items); items = items[:N_SUMMARY_PAPERS]
    from eval.exp_extraction import get_text
    def one(it):
        ev = f"{it['paper']['title']}\n{it['paper']['abstract']}"; kind = "abstract"
        if not it["abstract_only"]:
            t = get_text(it["paper"])
            if t: ev, kind = t[:12000], "fulltext"
        it["evidence_kind"] = kind
        sents = "\n".join(f"{i+1}. {s}" for i, s in enumerate(it["sents"]))
        for attempt in range(3):
            try:
                with H.judge_model():
                    H.set_stage("judge_summary")
                    suffix = "" if attempt == 0 else "\nIMPORTANT: output a bare JSON list of objects, nothing else, no wrapper object." + " " * attempt
                    j = norm_judged(_parse_json_from_llm(cli.complete(PROMPT.format(ev=ev, sents=sents) + suffix, "You are a strict fact-checker.", 3000, 0.0)))
                if j and len(j) >= max(1, len(it["sents"]) - 1):
                    return dict(it, judged=normalize(j))
            except Exception:
                pass
        return dict(it, judged=None)
    with ThreadPoolExecutor(4) as ex: out = list(ex.map(one, items))
    for o in out: o.pop("paper")
    H.save_json(out, H.RUNS / "summary_judge.json")
    print(f"judged {len(out)} summaries ({sum(o['judged'] is None for o in out)} unparseable)")

def analyze():
    data = []
    for d in H.load_json(H.RUNS / "summary_judge.json", []):
        d["judged"] = norm_judged(d["judged"]) if d["judged"] is not None else None
        if d["judged"]: data.append(d)
    print(f"{len(data)} usable judged summaries")
    S = []
    for d in data:
        for i, s in enumerate(d["sents"]):
            j = next((x for x in d["judged"] if x["i"] == i + 1), None)
            if not j: continue
            m = re.search(r"\[Source:\s*([^\]]+)\]", s)
            S.append(dict(pid=d["pid"], supported=j["supported"], tag_ok=j["tag_ok"], tag=(m.group(1).strip() if m else "None"),
                          status=d["status"], abstract_only=d["abstract_only"], evidence=d.get("evidence_kind", "abstract")))
    groups = {}
    for s in S: groups.setdefault(s["pid"], []).append(s)
    f = lambda it: float(np.mean([x["supported"] for x in it])) if it else float("nan")
    res = dict(n_summaries=len(data), n_sentences=len(S), has_tag=float(np.mean([s["tag"] != "None" for s in S])),
               tag_ok=float(np.mean([s["tag_ok"] for s in S])), faithfulness=H.cluster_bootstrap(groups, f, 1000))
    for key in ("tag", "status", "abstract_only", "evidence"):
        res["by_" + key] = {}
        for v in sorted({str(s[key]) for s in S}):
            g = {p: [x for x in xs if str(x[key]) == v] for p, xs in groups.items()}; g = {p: x for p, x in g.items() if x}
            n = sum(len(x) for x in g.values())
            if n >= 5: res["by_" + key][v] = dict(n=n, faithfulness=H.cluster_bootstrap(g, f, 500))
    res["summary_level_fully_faithful"] = float(np.mean([all(x["supported"] for x in xs) for xs in groups.values()]))
    H.save_json(res, H.RESULTS / "summary.json")
    print({k: v for k, v in res.items() if not k.startswith("by_")})

if __name__ == "__main__":
    {"judge": judge, "analyze": analyze}[sys.argv[1]]()
