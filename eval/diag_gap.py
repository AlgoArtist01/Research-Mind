"""Diagnostic: why does the hold-out AUC not change with the similarity cutoff?  python -m eval.diag_gap"""
import numpy as np
from eval import exp_gap as E, harness as H
from eval.config import SIM_TAUS, CUTOFF_YEAR

def main():
    topics = [t for t in (E.load_topic(d) for d in H.topic_dirs()) if t]
    print(f"cutoff year {CUTOFF_YEAR}; clusters per topic after restricting to papers <= cutoff (need >=3 papers):")
    for t in topics:
        past = [sum(1 for p in c if t["year_of"][p] <= CUTOFF_YEAR) for c in t["clusters"]]
        fut = [sum(1 for p in c if t["year_of"][p] > CUTOFF_YEAR) for c in t["clusters"]]
        print(f"  {t['name'][:34]:<34} past sizes={past} later papers={fut}")
    for tau in SIM_TAUS:
        rows = [r for t in topics for r in E.cutoff_rows(t, E.at(t["sim"], tau), t["cites"], CUTOFF_YEAR)]
        iso = np.array([r["iso"] for r in rows]); pace = np.array([r["pace"] for r in rows]); sc = np.array([r["score"] for r in rows])
        print(f"tau={tau}: clusters={len(rows)} | iso: zero={np.mean(iso == 0):.0%} distinct={len(set(np.round(iso, 6)))} | "
              f"pace: zero={np.mean(pace == 0):.0%} distinct={len(set(np.round(pace, 6)))} | score distinct={len(set(np.round(sc, 6)))}")
    print("\nIf 'iso zero' is ~100% at every tau the isolation term vanishes after the year restriction, and the score is just -pace.")

if __name__ == "__main__":
    main()
