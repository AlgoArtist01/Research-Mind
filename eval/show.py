"""Compact, readable summary of every result file.   python -m eval.show"""
from eval import harness as H

def pct(x): return "  n/a" if x is None or x != x else f"{100 * x:5.1f}%"
def ci(c): return "" if not c else f" [{100 * c[0]:.0f}-{100 * c[1]:.0f}]"

def main():
    E = H.load_json(H.RESULTS / "extraction.json")
    if E:
        print(f"== EXTRACTION  ({E['n_papers']} papers, {E['n_abstract_only']} abstract-only)")
        jh, hh = E.get("judge_vs_human"), E.get("human_vs_human")
        print("   judge vs human:", f"n={jh['n']} agreement={pct(jh['agreement'])} kappa={jh['kappa']:.2f}" if jh else "NOT AVAILABLE (label the human sheet)")
        print("   human vs human:", f"n={hh['n']} kappa={hh['kappa']:.2f}" if hh else "not done (optional)")
        print(f"   {'system / input / field':<30}{'correct':>16}{'unsupported':>16}{'coverage':>10}{'precision*':>11}")
        for k, s in E["variants"].items():
            v, mode, f = k.split("|")
            if f == "ALL" or mode == "all":
                print(f"   {k:<30}{pct(s['correct']):>9}{ci(s.get('correct_ci')):>7}{pct(s['unsupported']):>9}{ci(s.get('unsupported_ci')):>7}{pct(s['coverage']):>10}{pct(s['precision']):>11}")
        print("   *precision = correct / answered (abstentions excluded)")
        for v, d in E.get("verifier", {}).items():
            u = d["unsupported_by_status"]
            print(f"   verifier[{v}]: P(unsupported | verified)={pct(d['false_assurance'])}  flag precision={pct(d['flag_precision'])} recall={pct(d['flag_recall'])}  base rate={pct(d['base_rate'])}  by status={ {s: (pct(x[0]), x[1]) for s, x in u.items()} }")
    D = H.load_json(H.RESULTS / "dedup.json")
    if D:
        print("\n== DEDUP")
        for r in D["per_topic"]:
            print(f"   {r['topic'][:34]:<34} raw={r['n_raw']:>3} unique={r['unique_all_0.8']:>3} cross-source merges={r['cross_merges_all_0.8']}")
        for c in D.get("audit_curve", []):
            print(f"   tau={c['tau']}: precision={pct(c['precision'])} recall={pct(c['recall'])} title-tier merges={c['title_tier_pairs']} false={c['title_tier_false']}")
    S = H.load_json(H.RESULTS / "summary.json")
    if S:
        f = S["faithfulness"]
        print(f"\n== SUMMARIES  sentences={S['n_sentences']} faithful={pct(f[0])} [{100*f[1]:.0f}-{100*f[2]:.0f}] fully-faithful summaries={pct(S['summary_level_fully_faithful'])} tag ok={pct(S['tag_ok'])}")
    G = H.load_json(H.RESULTS / "gap.json")
    if G:
        print("\n== GAP DETECTOR")
        for k, v in G.get("sim_sweep", {}).items():
            print(f"   sim cutoff {k}: density={pct(v['density'])} flagged/topic={v['flagged_mean']:.2f} AUC={v.get('auc')}")
        for key in ("validity", "validity_median"):
            V = G.get(key)
            if V: print(f"   {key}: n clusters={V['n_clusters']}", {m.split('|')[1] + '/' + m.split('|')[0]: (round(x['auc'], 2), [round(c, 2) for c in x['auc_ci']] if x.get('auc_ci') else None) for m, x in V.items() if m.endswith('detector')})
    Y = H.load_json(H.RESULTS / "system.json")
    if Y:
        print("\n== SYSTEM", "fit:", Y.get("fit"))
    sp = H.ledger()
    print(f"\n== SPEND  ${sp['usd']:.2f} for {sp['calls']} calls ({sp['tokens_in']:,} tokens in, {sp['tokens_out']:,} out)")

if __name__ == "__main__":
    main()
