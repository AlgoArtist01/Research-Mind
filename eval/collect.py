"""Step 1. Run the real pipeline stage-by-stage on every topic and save all artefacts.

  python -m eval.collect                      # all topics in config.py (needs GEMINI_API_KEY)
  python -m eval.collect --limit-topics 2     # cheap trial
  python -m eval.collect --from-state fallback_dataset/results_attention_mechanisms.json --allow-mock   # offline smoke test

Outputs per topic in eval/runs/<slug>/: raw.json, state.json, graph.json, clusters.json, meta.json
"""
import argparse, time, traceback
from eval import harness as H
from eval.config import TOPICS, YEAR_RANGE


def clusters_from_graph(graph_ref):
    if not graph_ref:
        return {}
    links = graph_ref.get("links") or graph_ref.get("edges") or []
    types = {n["id"]: n.get("type") for n in graph_ref["nodes"]}
    cl = {}
    for e in links:
        if e.get("type") == "BELONGS_TO":
            cl.setdefault(e["target"], []).append(e["source"])
    return {k: sorted(set(v)) for k, v in cl.items()}


def run_topic(topic, args, preset_state=None):
    from backend.data.models import PaperMeta
    from backend.agents.planner import run_planner
    from backend.agents.search import run_search
    from backend.agents.extraction import run_extraction
    from backend.agents.synthesis import run_synthesis
    from backend.agents.graph_gap import run_graph_gap
    from backend.clients.arxiv_client import search_arxiv
    from backend.clients.s2_client import search_semantic_scholar

    d = H.RUNS / H.slugify(topic); d.mkdir(parents=True, exist_ok=True)
    H.LLM_LOG.clear()
    state = {"query": topic, "filters": {"year_range": YEAR_RANGE}, "sub_queries": [], "papers": [],
             "extracted_fields": [], "summaries": [], "comparison_table": [], "graph_ref": None,
             "gap_claims": [], "report_draft": {}, "job_id": None,
             "agent_status": {k: "pending" for k in ["planner", "search", "extraction", "synthesis", "graph_gap", "report"]}}
    timings, raw, raw_counts = {}, [], {}

    def timed(name, fn):
        H.set_stage(name); t0 = time.perf_counter()
        out = fn(state); timings[name] = time.perf_counter() - t0
        print(f"   {name:<11} {timings[name]:7.1f}s"); return out

    if preset_state:                       # offline smoke test only
        state["papers"] = [PaperMeta(**p) for p in preset_state["papers"]]
        raw = [dict(p) for p in preset_state["papers"]]
        state["sub_queries"] = preset_state.get("sub_queries", [topic])
        state["agent_status"].update(planner="done", search="done")
    else:
        state = timed("planner", run_planner)
        yf, yt = YEAR_RANGE
        for q in state["sub_queries"]:     # raw results (cache => run_search below costs no extra network)
            for src, fn in (("arxiv", search_arxiv), ("semantic_scholar", search_semantic_scholar)):
                try:
                    r = fn(q, limit=15, year_from=yf, year_to=yt)
                except Exception as e:
                    print("   search error", src, e); r = []
                raw_counts[f"{src}|{q}"] = len(r); raw += r
        if raw_counts and not any(v for k, v in raw_counts.items() if k.startswith("semantic")):
            print("   WARNING: Semantic Scholar returned 0 records for every sub-query (rate limit?). "
                  "Set SEMANTIC_SCHOLAR_API_KEY and re-run; E1 and E5 depend on it.")
        state = timed("search", run_search)

    if args.skip_llm_stages:                 # cheap topic: planner + search + clustering only
        print("   (skipping extraction + synthesis for this topic)")
    else:
        state = timed("extraction", run_extraction)
        state = timed("synthesis", run_synthesis)
    state = timed("graph_gap", run_graph_gap)
    if args.with_report:
        from backend.agents.report import run_report
        state = timed("report", run_report)

    papers = [p.model_dump() for p in state["papers"]]
    H.save_json(raw, d / "raw.json")
    H.save_json(dict(query=topic, sub_queries=state["sub_queries"], papers=papers,
                     extracted_fields=[r.model_dump() for r in state["extracted_fields"]],
                     summaries=[s.model_dump() for s in state["summaries"]],
                     gap_claims=[dict(g.model_dump(), subgraph_snapshot=None) for g in state["gap_claims"]]),
                d / "state.json")
    if state["graph_ref"]:
        H.save_json(state["graph_ref"], d / "graph.json")
    H.save_json(clusters_from_graph(state["graph_ref"]), d / "clusters.json")
    gr = state["graph_ref"] or {}
    links = gr.get("links") or gr.get("edges") or []
    etypes = {}
    for e in links:
        etypes[e.get("type")] = etypes.get(e.get("type"), 0) + 1
    H.save_json(dict(topic=topic, n_raw=len(raw), raw_counts=raw_counts, n_papers=len(papers),
                     n_fulltext_flag=sum(p["full_text_available"] for p in papers),
                     edge_types=etypes, graph_built=bool(state["graph_ref"]), skipped_llm_stages=bool(args.skip_llm_stages),
                     timings=timings, llm=H.llm_summary(H.LLM_LOG), llm_log=H.LLM_LOG), d / "meta.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-topics", type=int, default=None)
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--with-report", action="store_true", help="also run the report agent (adds LLM cost)")
    ap.add_argument("--from-state", help="offline smoke test: reuse papers from a saved results JSON")
    ap.add_argument("--llm-topics", type=int, default=None,
                    help="run extraction+synthesis (the expensive LLM stages) only on the first K topics; the rest get search+gap only")
    ap.add_argument("--no-llm-cache", action="store_true")
    args = ap.parse_args()
    prov = H.require_real_llm(args.allow_mock)
    H.instrument(use_cache=not args.no_llm_cache)
    print(f"LLM provider: {prov}")
    preset = H.load_json(args.from_state) if args.from_state else None
    topics = [preset["query"]] if preset else TOPICS[: args.limit_topics]
    for i, t in enumerate(topics):
        args.skip_llm_stages = args.llm_topics is not None and i >= args.llm_topics
        print(f"== {t}")
        try:
            run_topic(t, args, preset)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
