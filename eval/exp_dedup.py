"""E1. Retrieval + deduplication on LIVE results.
  python -m eval.exp_dedup            # computes tier ablation + writes audit sheet
  (label eval/results/dedup_audit.csv, column `same_paper` = y/n, then re-run)
"""
import re, csv, itertools
import numpy as np
from eval import harness as H

TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]

def words(t): return set(re.findall(r"\w+", (t or "").lower()))
def clean(t): return re.sub(r"[^a-z0-9]", "", (t or "").lower())
def jac(a, b):
    wa, wb = words(a), words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0
def same_id(a, b):
    return bool((a.get("doi") and b.get("doi") and a["doi"].lower() == b["doi"].lower()) or
                (a.get("arxiv_id") and b.get("arxiv_id") and a["arxiv_id"].lower() == b["arxiv_id"].lower()))

def dedup(raw, use_doi=True, use_arxiv=True, use_title=True, tau=0.8):
    """Mirrors backend/agents/search.py::run_search (first-match, same tier order)."""
    kept, merges = [], []
    for r in raw:
        hit = None
        for i, e in enumerate(kept):
            if use_doi and r.get("doi") and e.get("doi") and r["doi"].lower() == e["doi"].lower(): hit = (i, "doi")
            elif use_arxiv and r.get("arxiv_id") and e.get("arxiv_id") and r["arxiv_id"].lower() == e["arxiv_id"].lower(): hit = (i, "arxiv")
            elif use_title and (clean(r["title"]) == clean(e["title"]) or jac(r["title"], e["title"]) >= tau): hit = (i, "title")
            if hit: break
        if hit:
            i, tier = hit
            merges.append(dict(tier=tier, cross=r["source"] != kept[i]["source"]))
            for k in ("doi", "arxiv_id", "pdf_url"):
                kept[i][k] = kept[i].get(k) or r.get(k)
            if kept[i]["source"] != r["source"]: kept[i]["source"] = "merged"
        else:
            kept.append(dict(r))
    return kept, merges

def main():
    per_topic, audit_rows, all_pairs = [], [], []
    for d in H.topic_dirs():
        raw = H.load_json(d / "raw.json", [])
        if not raw: continue
        row = dict(topic=d.name, n_raw=len(raw),
                   n_arxiv=sum(r["source"] == "arxiv" for r in raw),
                   n_s2=sum(r["source"] == "semantic_scholar" for r in raw))
        for name, kw in {"none": dict(use_doi=0, use_arxiv=0, use_title=0), "ids_only": dict(use_title=0),
                         "title_only": dict(use_doi=0, use_arxiv=0), "all_0.8": {}}.items():
            kept, mg = dedup(raw, **{k: bool(v) for k, v in kw.items()})
            row[f"unique_{name}"] = len(kept)
            row[f"cross_merges_{name}"] = sum(m["cross"] for m in mg)
        for tau in TAUS:
            row[f"unique_tau_{tau}"] = len(dedup(raw, tau=tau)[0])
        row["frac_s2_with_arxiv_id"] = float(np.mean([bool(r.get("arxiv_id")) for r in raw if r["source"] == "semantic_scholar"] or [0]))
        row["frac_s2_with_citations_list"] = float(np.mean([bool(r.get("citations")) for r in raw if r["source"] == "semantic_scholar"] or [0]))
        per_topic.append(row)
        # pairwise gold for threshold analysis
        for a, b in itertools.combinations(range(len(raw)), 2):
            ra, rb = raw[a], raw[b]
            ident = same_id(ra, rb); j = jac(ra["title"], rb["title"])
            if ident or j >= 0.5:
                pid = f"{d.name}:{a}-{b}"
                all_pairs.append(dict(pid=pid, ident=ident, jac=j, cross=ra["source"] != rb["source"]))
                if not ident:
                    audit_rows.append(dict(pair_id=pid, title_a=ra["title"], year_a=ra["year"], title_b=rb["title"],
                                           year_b=rb["year"], jaccard=round(j, 3), same_paper=""))
    out = dict(per_topic=per_topic, taus=TAUS)
    lab_path = H.RESULTS / "dedup_audit.csv"
    if audit_rows and not lab_path.exists():
        with open(lab_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0])); w.writeheader(); w.writerows(audit_rows)
        print(f"Wrote {lab_path} ({len(audit_rows)} non-identifier pairs with Jaccard>=0.5): label same_paper = y/n")
    if lab_path.exists():
        lab = {r["pair_id"]: r["same_paper"].strip().lower() for r in H.read_csv_rows(lab_path)}
        bad = [k for k, v in lab.items() if v not in ("y", "n")]
        if bad:
            print(f"Audit labels incomplete: {len(bad)} of {len(lab)} rows are not exactly 'y' or 'n' (first: {bad[:3]}). Threshold analysis skipped.")
        if lab and not bad:
            gold_same = {p["pid"] for p in all_pairs if p["ident"] or lab.get(p["pid"]) == "y"}
            curve = []
            for tau in TAUS:
                pred = {p["pid"] for p in all_pairs if p["ident"] or p["jac"] >= tau}
                tp = len(pred & gold_same)
                title_pred = {p["pid"] for p in all_pairs if p["jac"] >= tau and not p["ident"]}
                curve.append(dict(tau=tau, precision=tp / max(1, len(pred)), recall=tp / max(1, len(gold_same)),
                                  title_tier_pairs=len(title_pred),
                                  title_tier_false=len(title_pred - gold_same)))
            out["audit_curve"] = curve
            out["n_gold_same"] = len(gold_same)
    H.save_json(out, H.RESULTS / "dedup.json")
    for r in per_topic:
        print(r["topic"][:40].ljust(40), f"raw={r['n_raw']} unique(all)={r['unique_all_0.8']} cross-source merges={r['cross_merges_all_0.8']}")

if __name__ == "__main__":
    main()
