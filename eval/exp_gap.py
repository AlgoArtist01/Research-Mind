"""E5. Gap detector on REAL corpora.  python -m eval.exp_gap
 (a) diagnostics: citation / similarity edges, graph density (prints a WARNING when there are 0 citation edges)
 (b) stability of the flagged set across N seeds of the permutation null (the shipped code is unseeded)
 (c) sensitivity to the percentile threshold
 (d) sensitivity to the similarity cutoff used to build the graph (shipped: 0.6)
 (e) temporal hold-out validity vs baselines: do high-score clusters receive LESS later attention?
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from eval import harness as H, gapcore as G
from eval.config import N_NULL_SEEDS, PERCENTILES, CUTOFF_YEAR, SEED, SIM_TAUS

NOW = 2026

def load_topic(d):
    st, cl, gj = H.load_json(d / "state.json"), H.load_json(d / "clusters.json", {}), H.load_json(d / "graph.json")
    if not gj or not cl:
        return None
    Gr = H.load_graph(gj)
    sim = [(u, v, float(dd.get("weight", 1.0))) for u, v, dd in Gr.edges(data=True) if dd.get("type") == "SIMILAR_TOPIC"]
    cites = [(u, v) for u, v, dd in Gr.edges(data=True) if dd.get("type") == "CITES"]
    P = {p["id"]: p for p in st["papers"]}
    labels = list(cl)
    return dict(name=d.name, st=st, sim=sim, cites=cites, P=P, year_of={k: v["year"] for k, v in P.items()},
                labels=labels, clusters=[cl[k] for k in labels])

def at(sim, tau):
    return [(u, v) for u, v, w in sim if w >= tau]

MIN_PAST = 3

def cutoff_rows(t, sim, cites, cutoff):
    """Features from papers <= cutoff; outcomes from papers > cutoff (same clusters).
    Clusters with fewer than MIN_PAST past papers are dropped BEFORE scoring: otherwise the 'min over other clusters'
    isolation term collapses to 0 (tiny/empty clusters have no edges) and the score degenerates to -pace."""
    yo = t["year_of"]
    elig = [i for i, c in enumerate(t["clusters"]) if sum(1 for p in c if yo[p] <= cutoff) >= MIN_PAST]
    if len(elig) < 3:
        return []
    cl = [t["clusters"][i] for i in elig]
    sc, pace, iso, cl_past, _, _ = G.score(cl, sim, cites, yo, NOW, year_cap=cutoff)
    rows = []
    for j, i in enumerate(elig):
        full = t["clusters"][i]; fut = [p for p in full if yo[p] > cutoff]
        futcit = float(np.mean([t["P"][p]["citation_count"] / max(1, NOW - yo[p]) for p in fut])) if fut else 0.0
        rows.append(dict(score=sc[j], pace=pace[j], iso=iso[j], size=len(cl_past[j]), fut=len(fut),
                         futshare=len(fut) / max(1, len(full)), futcit=futcit, topic=t["name"]))
    return rows

def median_cutoff(t):
    return int(np.median([p["year"] for p in t["P"].values()]))

def validity(rows):
    if len(rows) < 8:
        return None, None
    topics = np.array([r["topic"] for r in rows]); col = lambda k: np.array([r[k] for r in rows], float)
    def rk(x):
        x = np.asarray(x, float); out = np.zeros(len(x))
        for t_ in set(topics):
            m = topics == t_; out[m] = x[m].argsort().argsort() / max(1, m.sum() - 1)
        return out
    rng = np.random.default_rng(SEED); val = {}; ut = sorted(set(topics))
    for outcome in ("fut", "futshare", "futcit"):     # fut = later paper COUNT (confounded with cluster size), futshare = size-normalised
        y = rk(col(outcome)); low = (y < 0.5).astype(int)
        methods = dict(detector=col("score"), pace_only=-col("pace"), isolation_only=col("iso"), smallest_cluster=-col("size"))
        for name, s in methods.items():
            r = spearmanr(rk(s), y)[0] if np.ptp(s) > 0 else float("nan")
            auc = roc_auc_score(low, s) if 0 < low.sum() < len(low) and np.ptp(s) > 0 else float("nan")
            bs = []
            for _ in range(500):
                pick = rng.choice(ut, len(ut)); idx = np.concatenate([np.where(topics == t_)[0] for t_ in pick])
                if np.ptp(s[idx]) > 0 and 0 < low[idx].sum() < len(idx):
                    bs.append(roc_auc_score(low[idx], s[idx]))
            val[f"{outcome}|{name}"] = dict(spearman=float(r), auc=float(auc), auc_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None)
        val[f"{outcome}|random"] = dict(auc=0.5)
    val["n_clusters"] = len(rows)
    return val, dict(score=rk(col("score")).tolist(), fut=rk(col("fut")).tolist(), topic=[r["topic"] for r in rows])

def main():
    res = dict(topics={}, cutoff=CUTOFF_YEAR)
    topics = [t for t in (load_topic(d) for d in H.topic_dirs()) if t]
    for t in topics:
        sim, cites, P, yo = at(t["sim"], 0.0), t["cites"], t["P"], t["year_of"]
        clusters, labels, n = t["clusters"], t["labels"], len(t["P"])
        info = dict(n_papers=n, k=len(clusters), sizes=[len(c) for c in clusters], n_sim_edges=len(sim) // 2, n_cites_edges=len(cites),
                    density=(len(sim) / 2) / max(1, n * (n - 1) / 2), pipeline_flagged=[g["topic_label"] for g in t["st"]["gap_claims"]])
        runs = [G.flag(clusters, sim, cites, yo, NOW, seed=s, pct=90) for s in range(N_NULL_SEEDS)]
        freq = np.mean([[i in r["flagged"] for i in range(len(clusters))] for r in runs], axis=0)
        sets = [set(r["flagged"]) for r in runs]
        jac = [len(a & b) / max(1, len(a | b)) if (a | b) else 1.0 for i, a in enumerate(sets) for b in sets[i + 1:]]
        info.update(flag_freq=dict(zip(labels, freq.tolist())), mean_pairwise_jaccard=float(np.mean(jac)),
                    frac_runs_any_flag=float(np.mean([len(s) > 0 for s in sets])), n_flagged_mean=float(np.mean([len(s) for s in sets])),
                    stable_core=[l for l, f in zip(labels, freq) if f >= 0.9], thr_range=[min(r["thr"] for r in runs), max(r["thr"] for r in runs)],
                    max_real_score=float(max(runs[0]["scores"])))
        info["sens"] = {str(p): float(np.mean([len(G.flag(clusters, sim, cites, yo, NOW, seed=s, pct=p)["flagged"]) for s in range(10)])) for p in PERCENTILES}
        res["topics"][t["name"]] = info
        if not cites:
            print("   WARNING: 0 CITES edges -> pace term is constant; flags are driven by isolation alone.")
        print(t["name"][:40].ljust(40), f"papers={n} k={len(clusters)} cites={len(cites)} sim={len(sim)//2} density={info['density']:.0%} flag-any={info['frac_runs_any_flag']:.2f} jaccard={info['mean_pairwise_jaccard']:.2f}")
    # (d) similarity-cutoff sweep, with hold-out validity at each cutoff
    res["sim_sweep"] = {}
    for tau in SIM_TAUS:
        rows, dens, fl = [], [], []
        for t in topics:
            sim = at(t["sim"], tau); n = len(t["P"])
            dens.append((len(sim) / 2) / max(1, n * (n - 1) / 2))
            fl.append(np.mean([len(G.flag(t["clusters"], sim, t["cites"], t["year_of"], NOW, seed=s, pct=90)["flagged"]) for s in range(10)]))
            rows += cutoff_rows(t, sim, t["cites"], CUTOFF_YEAR)
        v, _ = validity(rows)
        res["sim_sweep"][str(tau)] = dict(density=float(np.mean(dens)), flagged_mean=float(np.mean(fl)),
                                          auc=(v or {}).get("fut|detector", {}).get("auc"), auc_ci=(v or {}).get("fut|detector", {}).get("auc_ci"))
        print(f"  sim cutoff {tau}: density={np.mean(dens):.1%} mean flagged/topic={np.mean(fl):.2f} AUC={res['sim_sweep'][str(tau)]['auc']}")
    # (e) validity at the shipped similarity cutoff: primary (fixed cutoff year) and sensitivity (per-topic median-year split)
    for key, fn, label in (("validity", lambda t: CUTOFF_YEAR, f"cutoff {CUTOFF_YEAR}"), ("validity_median", median_cutoff, "median-year split")):
        rows = [r for t in topics for r in cutoff_rows(t, at(t["sim"], SIM_TAUS[0]), t["cites"], fn(t))]
        val, scat = validity(rows)
        print(f"  [{label}] clusters in analysis: {len(rows)}")
        if val:
            res[key] = val
            if key == "validity": res["scatter"] = scat
            for oc in ("fut", "futshare", "futcit"):
                print(f"     AUC [{oc}]:", {k.split("|")[1]: round(v["auc"], 2) for k, v in val.items() if k.startswith(oc + "|") and v.get("auc") == v.get("auc")})
    H.save_json(res, H.RESULTS / "gap.json")

if __name__ == "__main__":
    main()
