"""E6. Latency, LLM usage, mock-fallback rate and scaling from collect.py logs.  python -m eval.exp_system"""
import numpy as np
from eval import harness as H
from eval.config import PRICE_IN_PER_M, PRICE_OUT_PER_M

def main():
    rows = []
    for d in H.topic_dirs():
        m = H.load_json(d / "meta.json")
        if not m or m.get("skipped_llm_stages"): continue
        llm = m["llm"]; calls = sum(v["calls"] for v in llm.values())
        fb = sum(v["mock_fallback"] for v in llm.values())
        pin = sum(v.get("tokens_in", 0) for v in llm.values()) or sum(v["prompt_chars"] for v in llm.values()) / 4          # real usage if logged, else ~4 chars/token
        pout = sum(v.get("tokens_out", 0) + v.get("tokens_think", 0) for v in llm.values()) or sum(v["resp_chars"] for v in llm.values()) / 4
        rows.append(dict(topic=d.name, n=m["n_papers"], timings=m["timings"], total_s=sum(m["timings"].values()), calls=calls,
                         mock_fallback=fb, fallback_rate=fb / max(1, calls), mostly_cached=sum(v["cached"] for v in llm.values()) > 0.5 * calls, cached=sum(v["cached"] for v in llm.values()),
                         tokens_in_est=pin, tokens_out_est=pout, per_stage_calls={k: v["calls"] for k, v in llm.items()},
                         per_stage_fallback={k: v["mock_fallback"] for k, v in llm.items()},
                         lat=[r["latency_s"] for r in m["llm_log"] if not r["cached"]],
                         cost=(pin * PRICE_IN_PER_M + pout * PRICE_OUT_PER_M) / 1e6 if PRICE_IN_PER_M and PRICE_OUT_PER_M else None))
    out = dict(rows=rows)
    timed = [r for r in rows if not r["mostly_cached"]]     # cached answers return instantly: their wall-clock is not a measurement
    out["n_timed"] = len(timed)
    if len(timed) >= 3:
        n, t = np.array([r["n"] for r in timed]), np.array([r["total_s"] for r in timed])
        b = np.polyfit(n, t, 1); out["fit"] = dict(slope_s_per_paper=float(b[0]), intercept=float(b[1]), r2=float(np.corrcoef(n, t)[0, 1] ** 2))
    H.save_json(out, H.RESULTS / "system.json")
    for r in rows: print(r["topic"][:38].ljust(38), ("[cached, excluded from timing] " if r["mostly_cached"] else "") + f"n={r['n']} total={r['total_s']:.0f}s calls={r['calls']} mock-fallback={r['mock_fallback']} ({r['fallback_rate']:.1%})")

if __name__ == "__main__":
    main()
