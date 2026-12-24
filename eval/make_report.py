"""Step 3. results/*.json -> figures/*.pdf (+png) and results/macros.tex.   python -m eval.make_report
Every number in evaluation_section.tex comes from macros.tex, so nothing is typed by hand."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval import harness as H

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": .3, "grid.linestyle": ":",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"pipeline": "#1f4e79", "strict": "#2e8b57", "heuristic": "#c0762b", "mock": "#9b2d30"}
LBL = {"pipeline": "Pipeline (shipped)", "strict": "Strict extract-only", "heuristic": "Regex heuristic", "mock": "Mock mode"}
W1, W2 = 3.4, 7.1
MAC = {}

def save(fig, name):
    fig.tight_layout(); fig.savefig(H.FIGS / f"{name}.pdf"); fig.savefig(H.FIGS / f"{name}.png", dpi=200); plt.close(fig); print("figure:", name)

def mac(name, val, fmt="{:.1f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (int, float, np.floating)) else str(val)

def short(s, n=22): return s if len(s) <= n else s[: n - 1] + "…"

def fig_dedup(D):
    pt = D["per_topic"]; x = np.arange(len(pt)); fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].bar(x - .27, [r["n_arxiv"] for r in pt], .27, label="arXiv raw", color="#7aa6c2")
    ax[0].bar(x, [r["n_s2"] for r in pt], .27, label="Semantic Scholar raw", color="#c9a66b")
    ax[0].bar(x + .27, [r["unique_all_0.8"] for r in pt], .27, label="Unique after dedup", color="#1f4e79")
    ax[0].set_xticks(x); ax[0].set_xticklabels([short(r["topic"], 14) for r in pt], rotation=60, ha="right"); ax[0].set_ylabel("Records"); ax[0].legend(ncol=1); ax[0].set_title("(a) Records per topic")
    names = [("none", "No dedup"), ("title_only", "Title only"), ("ids_only", "IDs only"), ("all_0.8", "All tiers")]
    m = [np.mean([r[f"unique_{k}"] / r["n_raw"] for r in pt]) for k, _ in names]
    ax[1].bar(range(4), m, color=["#bbb", "#c9a66b", "#7aa6c2", "#1f4e79"]); ax[1].set_xticks(range(4)); ax[1].set_xticklabels([n for _, n in names], rotation=30, ha="right")
    ax[1].set_ylabel("Unique / raw (mean over topics)"); ax[1].set_ylim(0, 1.05); ax[1].set_title("(b) Dedup tier ablation")
    save(fig, "fig_dedup")
    cm = np.mean([r["cross_merges_all_0.8"] for r in pt]); mac("MDedupCrossMerges", cm); mac("MDedupUniqueFrac", m[3], "{:.2f}")
    mac("MSTwoWithArxivId", 100 * np.mean([r["frac_s2_with_arxiv_id"] for r in pt]), "{:.0f}")
    if "audit_curve" in D:
        c = D["audit_curve"]; fig, a = plt.subplots(figsize=(W1, 2.4))
        a.plot([r["tau"] for r in c], [r["precision"] for r in c], "o-", color=COL["pipeline"], label="Precision")
        a.plot([r["tau"] for r in c], [r["recall"] for r in c], "s--", color=COL["heuristic"], label="Recall")
        a.set_xlabel(r"Title-Jaccard threshold $\tau_J$"); a.set_ylabel("Audited pair-level score"); a.set_ylim(0, 1.05); a.legend(loc="lower center")
        a2 = a.twinx(); a2.bar([r["tau"] for r in c], [r["title_tier_false"] for r in c], width=.03, alpha=.3, color="#9b2d30"); a2.set_ylabel("False merges (title tier)", color="#9b2d30"); a2.grid(False)
        save(fig, "fig_dedup_threshold")
        d = next(r for r in c if abs(r["tau"] - .8) < 1e-9); mac("MDedupPrec", 100 * d["precision"], "{:.1f}"); mac("MDedupRec", 100 * d["recall"], "{:.1f}"); mac("MDedupFalse", d["title_tier_false"], "{:d}")

def fig_extraction(E):
    V = E["variants"]; fields = ["method", "dataset", "key_metric", "limitation"]; fl = ["Method", "Dataset", "Key metric", "Limitation"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6)); vs = [v for v in COL if f"{v}|all|method" in V]; w = .8 / max(1, len(vs))
    for k, (met, ttl) in enumerate([("correct", "(a) Correct (higher is better)"), ("unsupported", "(b) Unsupported / hallucinated (lower is better)")]):
        for i, v in enumerate(vs):
            vals = [V[f"{v}|all|{f}"][met] for f in fields]; ci = np.array([V[f"{v}|all|{f}"][met + "_ci"] for f in fields])
            err = np.vstack([np.maximum(0, np.array(vals) - ci[:, 0]), np.maximum(0, ci[:, 1] - np.array(vals))])
            ax[k].bar(np.arange(4) + i * w - .4 + w / 2, vals, w, yerr=err, capsize=1.5, color=COL[v], label=LBL[v], error_kw={"lw": .6})
        ax[k].set_xticks(range(4)); ax[k].set_xticklabels(fl); ax[k].set_ylim(0, 1); ax[k].set_title(ttl)
    ax[0].set_ylabel("Fraction of field values"); ax[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False); save(fig, "fig_extraction_variants")
    for v, nm in (("pipeline", "Pipe"), ("strict", "Strict"), ("heuristic", "Heur"), ("mock", "Mock")):
        s = V.get(f"{v}|all|ALL")
        if s: mac(f"MExt{nm}Correct", 100 * s["correct"]); mac(f"MExt{nm}Unsup", 100 * s["unsupported"]); mac(f"MExt{nm}Cov", 100 * s["coverage"])
    # mode comparison
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for k, met in enumerate(["correct", "unsupported"]):
        for i, v in enumerate(("pipeline", "strict")):
            vals = [V.get(f"{v}|{m}|ALL", {}).get(met, np.nan) for m in ("fulltext", "abstract")]
            ci = np.array([V.get(f"{v}|{m}|ALL", {}).get(met + "_ci", [np.nan, np.nan]) for m in ("fulltext", "abstract")])
            err = np.vstack([np.maximum(0, np.array(vals) - ci[:, 0]), np.maximum(0, ci[:, 1] - np.array(vals))])
            ax[k].bar(np.arange(2) + i * .35 - .175, vals, .35, yerr=err, capsize=2, color=COL[v], label=LBL[v], error_kw={"lw": .6})
        ax[k].set_xticks(range(2)); ax[k].set_xticklabels(["Full text (first 12k chars)", "Abstract only"]); ax[k].set_ylim(0, 1)
        ax[k].set_title(["(a) Correct", "(b) Unsupported"][k]); ax[k].set_ylabel("Fraction")
    ax[0].legend(); save(fig, "fig_extraction_mode")
    # verifier
    Vf = E.get("verifier", {}); fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
    st = ["verified", "unverified", "failed"]; w = .35
    for i, v in enumerate(("pipeline", "strict")):
        if v not in Vf: continue
        vals = [(Vf[v]["unsupported_by_status"][s][0] or 0) for s in st]; ns = [Vf[v]["unsupported_by_status"][s][1] for s in st]
        b = ax[0].bar(np.arange(3) + i * w - w / 2, vals, w, color=COL[v], label=LBL[v])
        for r, n in zip(b, ns): ax[0].text(r.get_x() + r.get_width() / 2, r.get_height() + .01, f"n={n}", ha="center", fontsize=5.5)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(st); ax[0].set_ylabel("P(unsupported | verifier status)"); ax[0].set_title("(a) Does the badge mean anything?"); ax[0].legend()
    for i, v in enumerate(("pipeline", "strict")):
        if v not in Vf: continue
        vals = [Vf[v]["false_assurance"], Vf[v]["flag_precision"], Vf[v]["flag_recall"], Vf[v]["base_rate"]]
        ax[1].bar(np.arange(4) + i * w - w / 2, vals, w, color=COL[v])
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["False\nassurance", "Flag\nprecision", "Flag\nrecall", "Base rate\nunsupported"]); ax[1].set_ylim(0, 1); ax[1].set_title("(b) Verifier as an error detector")
    save(fig, "fig_verifier")
    if "pipeline" in Vf:
        mac("MVerFalseAssur", 100 * Vf["pipeline"]["false_assurance"]); mac("MVerFlagPrec", 100 * Vf["pipeline"]["flag_precision"]); mac("MVerFlagRec", 100 * Vf["pipeline"]["flag_recall"]); mac("MVerBase", 100 * Vf["pipeline"]["base_rate"])
    if "judge_vs_human" in E: mac("MJudgeKappa", E["judge_vs_human"]["kappa"], "{:.2f}"); mac("MJudgeAgree", 100 * E["judge_vs_human"]["agreement"], "{:.0f}"); mac("MJudgeN", E["judge_vs_human"]["n"], "{:d}")
    if "human_vs_human" in E: mac("MHumanKappa", E["human_vs_human"]["kappa"], "{:.2f}")
    mac("MExtNPapers", E["n_papers"], "{:d}"); mac("MExtNAbs", E["n_abstract_only"], "{:d}")

def fig_summary(S):
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
    for a, key, ttl in ((ax[0], "by_tag", "(a) By attribution tag"), (ax[1], "by_status", "(b) By upstream extraction status")):
        items = S.get(key, {})
        if not items: continue
        ks = list(items); v = np.array([items[k]["faithfulness"] for k in ks])
        a.bar(range(len(ks)), v[:, 0], yerr=[np.maximum(0, v[:, 0] - v[:, 1]), np.maximum(0, v[:, 2] - v[:, 0])], capsize=2, color=COL["pipeline"], error_kw={"lw": .6})
        for i, k in enumerate(ks): a.text(i, .02, f"n={items[k]['n']}", ha="center", color="w", fontsize=6)
        a.set_xticks(range(len(ks))); a.set_xticklabels(ks, rotation=25, ha="right"); a.set_ylim(0, 1.05); a.set_ylabel("Sentence-level faithfulness"); a.set_title(ttl)
    save(fig, "fig_summary")
    f = S["faithfulness"]; mac("MSumFaith", 100 * f[0]); mac("MSumFaithLo", 100 * f[1]); mac("MSumFaithHi", 100 * f[2]); mac("MSumTagOk", 100 * S["tag_ok"]); mac("MSumHasTag", 100 * S["has_tag"])
    mac("MSumAllFaithful", 100 * S["summary_level_fully_faithful"]); mac("MSumN", S["n_sentences"], "{:d}")

def fig_gap(Gp):
    T = Gp["topics"]; names = list(T)
    if not names: return
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw={"width_ratios": [1, 1.2]})
    kmax = max(t["k"] for t in T.values()); M = np.full((len(names), kmax), np.nan)
    for i, n in enumerate(names): fr = list(T[n]["flag_freq"].values()); M[i, :len(fr)] = fr
    im = ax[0].imshow(M, vmin=0, vmax=1, cmap="Blues", aspect="auto"); ax[0].grid(False)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels([short(n, 20) for n in names], fontsize=5.5); ax[0].set_xticks(range(kmax)); ax[0].set_xticklabels([f"C{i+1}" for i in range(kmax)])
    ax[0].set_title("(a) P(flagged) per cluster across null seeds"); plt.colorbar(im, ax=ax[0], fraction=.04)
    ps = list(next(iter(T.values()))["sens"]);
    for n in names: ax[1].plot([int(p) for p in ps], [T[n]["sens"][p] for p in ps], "o-", ms=2, lw=.8, alpha=.7)
    ax[1].set_xlabel("Null percentile used as threshold"); ax[1].set_ylabel("Mean # clusters flagged"); ax[1].set_title("(b) Threshold sensitivity (one line per topic)")
    save(fig, "fig_gap_stability")
    mac("MGapJaccard", np.mean([t["mean_pairwise_jaccard"] for t in T.values()]), "{:.2f}"); mac("MGapAnyFlag", 100 * np.mean([t["frac_runs_any_flag"] for t in T.values()]), "{:.0f}")
    mac("MGapCitesEdges", np.median([t["n_cites_edges"] for t in T.values()]), "{:.0f}"); mac("MGapSimEdges", np.median([t["n_sim_edges"] for t in T.values()]), "{:.0f}")
    mac("MGapTopicsNoCites", sum(t["n_cites_edges"] == 0 for t in T.values()), "{:d}"); mac("MGapTopics", len(T), "{:d}")
    mac("MGapNoFlagTopics", sum(t["frac_runs_any_flag"] == 0 for t in T.values()), "{:d}")
    if "sim_sweep" in Gp:
        SS = Gp["sim_sweep"]; taus = sorted(SS, key=float); fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3))
        ax[0].plot([float(t) for t in taus], [100 * SS[t]["density"] for t in taus], "o-", color=COL["pipeline"]); ax[0].set_ylabel("Similarity-graph density (%)"); ax[0].set_title("(a) Edge density")
        ax[1].plot([float(t) for t in taus], [SS[t]["flagged_mean"] for t in taus], "s-", color=COL["heuristic"]); ax[1].set_ylabel("Mean # clusters flagged / topic"); ax[1].set_title("(b) Flags")
        au = [SS[t].get("auc", np.nan) for t in taus]; ci = [SS[t].get("auc_ci") for t in taus]
        err = np.array([[a - c[0], c[1] - a] if c else [0, 0] for a, c in zip(au, ci)]).T
        ax[2].errorbar([float(t) for t in taus], au, yerr=np.maximum(0, err), fmt="o-", color=COL["strict"], capsize=2); ax[2].axhline(.5, ls="--", color="k", lw=.7)
        ax[2].set_ylabel("AUC (later-attention hold-out)"); ax[2].set_ylim(0, 1); ax[2].set_title("(c) Predictive validity")
        for a in ax: a.set_xlabel(r"Similarity cutoff $\tau_s$")
        save(fig, "fig_gap_simsweep")
        mac("MGapDensity", 100 * SS[taus[0]]["density"], "{:.0f}"); mac("MGapDensityHigh", 100 * SS[taus[-1]]["density"], "{:.0f}")
        mac("MGapFlagShipped", SS[taus[0]]["flagged_mean"], "{:.2f}"); mac("MGapFlagHigh", SS[taus[-1]]["flagged_mean"], "{:.2f}")
    for vkey, fname, suf, sub in (("validity", "fig_gap_validity", "", f"cutoff year"), ("validity_median", "fig_gap_validity_median", "Med", "per-topic median-year split")):
        if vkey not in Gp: continue
        V = Gp[vkey]; fig, ax = plt.subplots(1, 3, figsize=(W2, 2.6)); meths = ["detector", "pace_only", "isolation_only", "smallest_cluster", "random"]
        ml = ["Detector", "Pace", "Isolation", "Smallest", "Random"]
        outs = (("fut", "(a) # later papers\n(confounded with size)"), ("futshare", "(b) Share of later papers\n(size-normalised)"), ("futcit", "(c) Later citations / yr"))
        for k, (oc, ttl) in enumerate(outs):
            auc = [V.get(f"{oc}|{m}", {}).get("auc", np.nan) for m in meths]; ci = [V.get(f"{oc}|{m}", {}).get("auc_ci") for m in meths]
            err = np.array([[a - c[0], c[1] - a] if c else [0, 0] for a, c in zip(auc, ci)]).T
            ax[k].bar(range(5), auc, yerr=np.maximum(0, err), capsize=2, color=[COL["pipeline"], "#7aa6c2", "#7aa6c2", "#7aa6c2", "#bbb"], error_kw={"lw": .6})
            ax[k].axhline(.5, ls="--", color="k", lw=.7); ax[k].set_xticks(range(5)); ax[k].set_xticklabels(ml, rotation=40, ha="right"); ax[k].set_ylim(0, 1); ax[k].set_title(ttl, fontsize=7.5)
        ax[0].set_ylabel("AUC (flag -> low later attention)"); fig.suptitle(f"Hold-out: {sub}; n = {V['n_clusters']} clusters", fontsize=8)
        save(fig, fname)
        mac(f"MGapNClusters{suf}", V["n_clusters"], "{:d}")
        for tag, oc in (("Count", "fut"), ("Share", "futshare"), ("Cit", "futcit")):
            d = V.get(f"{oc}|detector", {})
            mac(f"MGapAUC{tag}{suf}", d.get("auc", np.nan), "{:.2f}")
            if d.get("auc_ci"): mac(f"MGapAUC{tag}{suf}Lo", d["auc_ci"][0], "{:.2f}"); mac(f"MGapAUC{tag}{suf}Hi", d["auc_ci"][1], "{:.2f}")
        mac(f"MGapAUCSmallCount{suf}", V.get("fut|smallest_cluster", {}).get("auc", np.nan), "{:.2f}")
        mac(f"MGapAUCSmallShare{suf}", V.get("futshare|smallest_cluster", {}).get("auc", np.nan), "{:.2f}")

def fig_system(Sy):
    R = Sy["rows"]
    if not R: return
    RT = [r for r in R if not r.get("mostly_cached")] or R      # timing panels: exclude topics served from the LLM cache
    stages = ["planner", "search", "extraction", "synthesis", "graph_gap", "report"]; sc = ["#9ecae1", "#6baed6", "#1f4e79", "#2e8b57", "#c0762b", "#999"]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1.5, 1, 1]}); x = np.arange(len(RT)); bot = np.zeros(len(RT))
    for s, c in zip(stages, sc):
        v = np.array([r["timings"].get(s, 0) for r in RT]) / 60; ax[0].bar(x, v, bottom=bot, color=c, label=s); bot += v
    ax[0].set_xticks(x); ax[0].set_xticklabels([short(r["topic"], 12) for r in RT], rotation=60, ha="right", fontsize=5.5); ax[0].set_ylabel("Wall-clock (min)"); ax[0].legend(fontsize=5.5, ncol=2); ax[0].set_title("(a) Latency by stage")
    n = [r["n"] for r in RT]; ax[1].scatter(n, [r["total_s"] / 60 for r in RT], s=12, color=COL["pipeline"])
    if "fit" in Sy: xx = np.linspace(min(n), max(n), 20); ax[1].plot(xx, (Sy["fit"]["slope_s_per_paper"] * xx + Sy["fit"]["intercept"]) / 60, "k--", lw=.7)
    ax[1].set_xlabel("Papers in corpus"); ax[1].set_ylabel("Total (min)"); ax[1].set_title("(b) Scaling")
    xr = np.arange(len(R)); ax[2].bar(xr, [100 * r["fallback_rate"] for r in R], color=COL["mock"]); ax[2].set_xticks(xr); ax[2].set_xticklabels(range(1, len(R) + 1)); ax[2].set_xlabel("Topic #"); ax[2].set_ylabel("LLM calls answered by mock fallback (%)"); ax[2].set_title("(c) Silent fallback rate")
    save(fig, "fig_system")
    mac("MSysMeanMin", np.mean([r["total_s"] for r in RT]) / 60); mac("MSysNTimed", len(RT), "{:d}"); mac("MSysCalls", np.mean([r["calls"] for r in R]), "{:.0f}")
    mac("MSysFallback", 100 * sum(r["mock_fallback"] for r in R) / max(1, sum(r["calls"] for r in R)), "{:.2f}")
    mac("MSysTokIn", np.mean([r["tokens_in_est"] for r in R]) / 1e3, "{:.0f}"); mac("MSysTokOut", np.mean([r["tokens_out_est"] for r in R]) / 1e3, "{:.0f}")
    if "fit" in Sy: mac("MSysSlope", Sy["fit"]["slope_s_per_paper"], "{:.1f}"); mac("MSysRsq", Sy["fit"]["r2"], "{:.2f}")

def main():
    for name, fn in (("dedup", fig_dedup), ("extraction", fig_extraction), ("summary", fig_summary), ("gap", fig_gap), ("system", fig_system)):
        d = H.load_json(H.RESULTS / f"{name}.json")
        if d is None: print(f"skip {name} (no results/{name}.json)"); continue
        try: fn(d)
        except Exception as e: print(f"!! {name}: {type(e).__name__}: {e}")
    import re, pathlib
    tex = pathlib.Path(H.EVAL_DIR / "evaluation_section.tex")
    used = sorted(set(re.findall(r"\\(M[A-Z][A-Za-z]+)", tex.read_text(encoding="utf-8")))) if tex.exists() else []
    with open(H.RESULTS / "macros.tex", "w") as f:
        for k in sorted(set(used) | set(MAC)):          # unresolved numbers render as a bold ?? so they cannot be missed
            f.write(f"\\providecommand{{\\{k}}}{{\\textbf{{??}}}}\n")
            if k in MAC: f.write(f"\\renewcommand{{\\{k}}}{{{MAC[k]}}}\n")
    missing = [k for k in used if k not in MAC]
    if missing: print("macros without a value yet:", ", ".join(missing))
    print(f"wrote {len(MAC)} macros -> results/macros.tex")

if __name__ == "__main__":
    main()
