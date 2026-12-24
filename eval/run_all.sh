#!/usr/bin/env bash
# Full real-LLM evaluation. Run from the repository root:  bash eval/run_all.sh
set -e
python -m eval.preflight                      # read the output; fix every [FAIL] first
python -m eval.collect                        # ~10 topics, real pipeline (use --limit-topics 2 for a trial)
python -m eval.exp_dedup                      # writes results/dedup_audit.csv  -> label it, then re-run this line
python -m eval.exp_extraction run
python -m eval.exp_extraction judge
python -m eval.exp_extraction human           # -> label results/extraction_human.csv, then continue
python -m eval.exp_extraction analyze
python -m eval.exp_summary judge && python -m eval.exp_summary analyze
python -m eval.exp_gap
python -m eval.exp_system
python -m eval.make_report                    # figures/*.pdf + results/macros.tex
