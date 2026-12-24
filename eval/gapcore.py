"""Seedable re-implementation of the gap score in backend/agents/graph_gap.py, parameterised so we can
(a) measure stability, (b) sweep thresholds, (c) restrict to papers <= a cutoff year, (d) run baselines.
Formulas are copied 1:1 from the shipped code (same normalisation, same non-strict >= test)."""
import random
import numpy as np
from eval import harness as H

def inputs_from_graph(G):
    sim = [(u, v) for u, v, d in G.edges(data=True) if d.get("type") == "SIMILAR_TOPIC"]   # both directions, as in pipeline
    cites = [(u, v) for u, v, d in G.edges(data=True) if d.get("type") == "CITES"]         # (citing, cited)
    return sim, cites

def _norm(a):
    a = np.asarray(a, float); mn, mx = a.min(), a.max()
    return np.zeros_like(a) if mx == mn else (a - mn) / (mx - mn)

def raw_features(clusters, sim, cites, year_of, now):
    ids = [set(c) for c in clusters]
    age = [sum(max(1, now - year_of[p]) for p in c if p in year_of) for c in ids]
    pace = np.array([sum(1 for (_, v) in cites if v in c) / max(1, a) for c, a in zip(ids, age)])
    within = [sum(1 for u, v in sim if u in c and v in c) for c in ids]
    def between(a, b): return sum(1 for u, v in sim if (u in a and v in b) or (u in b and v in a))
    iso = []
    for i in range(len(ids)):
        b = [between(ids[i], ids[j]) / (within[i] + within[j] + 1) for j in range(len(ids)) if j != i]
        iso.append(min(b) if b else 0.0)
    return pace, np.array(iso)

def score(clusters, sim, cites, year_of, now, year_cap=None):
    if year_cap is not None:
        clusters = [[p for p in c if year_of[p] <= year_cap] for c in clusters]
        keep = {p for c in clusters for p in c}
        sim = [(u, v) for u, v in sim if u in keep and v in keep]
        cites = [(u, v) for u, v in cites if u in keep and v in keep]
        now = year_cap
    pace, iso = raw_features(clusters, sim, cites, year_of, now)
    return _norm(iso) - _norm(pace), pace, iso, clusters, sim, cites

def flag(clusters, sim, cites, year_of, now, seed=0, pct=90, iters=100, year_cap=None):
    real, pace, iso, cl, sim2, cites2 = score(clusters, sim, cites, year_of, now, year_cap)
    rng = random.Random(seed); allp = [p for c in cl for p in c]; sizes = [len(c) for c in cl]; pooled = []
    for _ in range(iters):
        sh = allp.copy(); rng.shuffle(sh); off = 0; sc = []
        for sz in sizes: sc.append(sh[off:off + sz]); off += sz
        pooled += _norm_scores(sc, sim2, cites2, year_of, now if year_cap is None else year_cap)
    thr = float(np.percentile(pooled, pct))
    return dict(flagged=[i for i, s in enumerate(real) if s >= thr], scores=real.tolist(), pace=pace.tolist(), iso=iso.tolist(), thr=thr, sizes=sizes)

def _norm_scores(cl, sim, cites, year_of, now):
    pace, iso = raw_features(cl, sim, cites, year_of, now)
    return (_norm(iso) - _norm(pace)).tolist()
