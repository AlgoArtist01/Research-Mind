# Real evaluation of ResearchMind — step-by-step guide

## 0. Why the current section is not a "real" evaluation
Your current section says no LLM key was available, so it tests only deterministic components on a bundled offline snapshot
(two sources that happened to be disjoint, zero citation edges, hash-vector embeddings). It is honest, but it cannot support claims about
extraction accuracy, summary faithfulness, clustering, or whether the gap detector finds anything real. A real evaluation needs:

| Need | Why |
|---|---|
| Live `GEMINI_API_KEY` | Extraction / summary / clustering quality only exists with a real model |
| Live arXiv + Semantic Scholar (+ S2 API key) | Cross-source merge path, citation data |
| Embedding model downloaded | Otherwise similarity edges are random hash vectors and every gap result is meaningless |
| Human labels on a subset | Without them an LLM judge is unvalidated |

## 1. Run the preflight (10 minutes)
```bash
pip install -r eval/requirements-eval.txt
cp backend/.env.example backend/.env        # put GEMINI_API_KEY and SEMANTIC_SCHOLAR_API_KEY in it
python -m eval.preflight
```
Fix every `[FAIL]` before anything else. Things it catches that otherwise ruin a run silently:
* **Wrong/unavailable model id.** `claude_client.py` hard-codes `gemini-3.6-flash`. If the id is wrong, *every* call silently returns
  mock output (`complete()` catches all exceptions). The harness counts these as `mock_fallback`; the target is 0 %.
* **Truncated JSON.** `max_tokens=2000` can truncate if the model spends tokens on internal reasoning; parse failures then fall to the regex heuristic.
* **S2 429s.** `search_semantic_scholar` returns `[]` on failure, so a rate-limited run looks like "arXiv only".
* **Embeddings degraded.** Then `SIMILAR_TOPIC` edges are noise.

## 2. Fix two things in the code before collecting data
**(a) Citation edges (needed for the gap detector to mean anything).** `models.py` documents `citations` as "IDs of papers cited by this paper",
but `s2_client.py` requests S2's `citations` field (papers that cite *this* one) and keeps S2 `paperId`s, while corpus ids are DOIs / arXiv ids.
Result: zero `CITES` edges, so the pace term is constant. Suggested fix (verify with the preflight's `references` probe; not tested against the live API):
1. request `references.paperId,references.externalIds` (or fetch references for the final corpus with the batch endpoint `POST /paper/batch`, which is less truncated);
2. store each reference as normalised aliases (`doi:<lowercase>`, `arxiv:<id without version>`);
3. in `GraphStore.build_graph`, build an alias→`p.id` map from each corpus paper's `doi` / `arxiv_id` and add `CITES` edges through it.
`python -m eval.exp_gap` prints a warning and reports `n_cites_edges`; if it is still 0 you must say so in the paper.
**If you do not fix it, report the gap detector as "isolation-only" and say why.**

**(b) Nothing else is required.** The harness does not modify your agents; it wraps `ClaudeClient.complete` at run time. (Optional hygiene: add
`job_id` to `PipelineState` — your paper already notes LangGraph drops it — and seed `random` in `graph_gap.py`. The harness measures the unseeded behaviour.)

## 3. Run it
```bash
python -m eval.collect --limit-topics 2     # trial: ~15-30 min, check meta.json -> llm.*.mock_fallback == 0
bash eval/run_all.sh                        # full run; two pauses for human labelling (below)
```
Everything is cached: LLM answers in `eval/runs/llm_cache.jsonl` (re-runs of analysis cost nothing and are reproducible), PDF text in `eval/runs/texts/`.
Re-run `python -m eval.make_report` any time; it regenerates figures and `results/macros.tex`.

## 4. Human labelling (the part a reviewer will check)
1. `eval/results/dedup_audit.csv` — column `same_paper` = `y`/`n` (usually < 100 pairs; 20 min).
2. `eval/results/extraction_human.csv` — column `human_label` ∈ `correct | partial | unsupported | abstain`; the system is hidden from you.
   * *correct*: stated in the text and accurate; *partial*: vague/incomplete but not contradicted; *unsupported*: specifics not in the text (including "reasonable inference" — that is the point of the test);
     *abstain*: says unavailable.
   * Have a second person label the last 40 rows in column `human_label_2(optional)` → inter-annotator kappa. ~1–1.5 h total.
3. Set `JUDGE_MODEL` to a *different* model than the generator if you can (`export JUDGE_MODEL=...`) to limit self-preference bias; report which you used.

## 5. What each result answers (this is how to use "more graphs and comparisons" without padding)
| Figure | Question | Comparison |
|---|---|---|
| `fig_dedup` | Does multi-source retrieval + dedup behave on live data? | raw vs unique; tier ablation |
| `fig_dedup_threshold` | Is τ=0.8 right? | audited precision/recall vs τ |
| `fig_extraction_variants` | How accurate is extraction, and does "infer if not explicit" cause hallucination? | shipped vs strict vs regex vs mock |
| `fig_extraction_mode` | Is full text worth the PDF download? | full-text vs abstract-only |
| `fig_verifier` | Does the "verified" badge predict correctness? | P(unsupported \| status); false assurance |
| `fig_summary` | Are summaries faithful; do extraction errors propagate? | by tag, by upstream status |
| `fig_gap_stability` | Are flagged gaps reproducible? | 50 seeds; percentile sweep |
| `fig_gap_validity` | Do flagged clusters really get less later attention? | detector vs pace-only, isolation-only, smallest, random |
| `fig_system` | Cost, speed, silent-failure rate | per stage, scaling |

The mock-vs-real contrast (variant `mock` in the extraction figures) directly answers "why not evaluate offline".

## 6. Writing it
* Put `\input{eval/eval_preamble.tex}` in your preamble and `\input{eval/evaluation_section.tex}` where the old section was; copy `eval/figures/*.pdf` and `eval/results/macros.tex` next to the paper (keep the `eval/` paths or edit `\graphicspath`).
* Every number comes from a macro; bold **??** = experiment not run yet. Every red `[TODO: …]` is a sentence only you can write after seeing the results — delete them all.
* Move your old offline subsections into "Controlled Component Tests" (shortened). They remain good stress tests.
* Report negative results plainly. "The badge is only weakly informative" or "the detector does not beat the pace-only baseline" is a finding; hiding it is the thing reviewers punish.
* Pin and state: exact model id, judge model, run date, number of topics/papers, years, seeds, S2 key used or not.

## 7. Honest limits of this design (put them in Threats to Validity)
* 10 topics / 60 extraction papers → wide intervals; say so, don't over-interpret small differences.
* Judge and generator may share a model family; mitigated by human validation (kappa) and, ideally, a different judge model.
* Gap validity uses *proxy* outcomes (later papers/citations among retrieved papers) on a retrieval-biased sample; clusters come from one LLM clustering of the whole corpus (mild look-ahead). It supports "lower later attention", not "nobody has worked on this".
* Full-text extraction sees only 12 000 characters (first 4 + last 2 pages).
* Token counts are estimated at 4 characters/token (the client does not expose usage). Fill `PRICE_*` in `config.py` from current published prices for a cost estimate.

## 8. Optional extensions if time allows
* **Baseline comparison:** ask the same LLM for a literature review with no retrieval and measure the fraction of cited papers that actually exist (resolve titles via S2). Strong, cheap, and visually clear.
* **Q&A assistant** (`/qa`): 30 questions with known answers from the corpus; exact/LLM-judged accuracy and refusal rate on unanswerable questions.
* **Report agent:** rubric (coverage, correctness of citations, gap-narrative support) scored by judge + 2 humans.
* **API-level end-to-end test** through FastAPI/LangGraph (after adding `job_id` to the state) to evaluate cancellation and checkpoint resume.
