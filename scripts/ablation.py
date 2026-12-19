"""Week 6 ablation: rule-based chooser vs. a latency cost model, replayed offline.

The chooser decides from two signals: the planner's selectivity estimate s_hat and
the probe hits h (rows passing the filter among the unfiltered top-m neighbours).
This script replays four decision rules over the measured per-query results of the
fixed strategies, so every rule is compared on exactly the same measurements:

  selectivity   s >= tau -> HNSW iterative, else exact            (chooser_sel)
  probe         h >= 2 or (h >= 1 and s >= tau) -> HNSW iterative (chooser)
  probe+reuse   as probe, but h >= k returns the probe's own hits (chooser_reuse)
  cost model    h >= k -> reuse; else HNSW iterative if
                cost_iter(k * m / (h + 0.5)) < cost_exact(s * N), else exact.
                Both costs are log-log latency fits on the calibration queries
                (qid < 20): exact latency vs. qualifying rows, HNSW iterative
                latency vs. k / local selectivity.

h is computed exactly here (unfiltered top-m by brute force over the embeddings),
which matches the HNSW probe whenever the probe's own recall is high.
Path latencies: exact / HNSW iterative = the measured fixed strategies (+ exact
when HNSW iterative returns < k rows, the fallback); probe overhead = measured
median of chooser - chooser_sel where both took HNSW iterative; reuse = measured
median latency of chooser_reuse's probe_reuse path (if measured), else the probe
overhead.

Usage:  python scripts/ablation.py               (main workload)
        python scripts/ablation.py --tag year
Output: results/ablation{_tag}_<n>.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["corr", "target_sel", "qid"]
FIXED = ["exact", "hnsw_post", "hnsw_iter", "ivf_post", "ivf_iter"]
K, N_CAL, TAU, OK = 10, 20, 0.01, 0.9


def probe_hits(n, wl, ms):
    """Exact unfiltered top-max(ms) per query, then hits for every filter."""
    emb = np.load(ROOT / "data" / f"emb_{n}.npy", mmap_mode="r")
    Q = np.load(ROOT / "data" / f"queries_{n}.npy").astype(np.float32)
    M = max(ms)
    best_s = np.full((len(Q), M), -9, np.float32)
    best_i = np.zeros((len(Q), M), np.int64)
    for a in range(0, len(emb), 50_000):
        E = np.asarray(emb[a:a + 50_000], dtype=np.float32)
        S = (Q @ E.T) / np.linalg.norm(E, axis=1)
        s = np.concatenate([best_s, S], 1)
        i = np.concatenate([best_i, np.broadcast_to(np.arange(a, a + len(E)), S.shape)], 1)
        p = np.argpartition(-s, M, axis=1)[:, :M]
        best_s, best_i = np.take_along_axis(s, p, 1), np.take_along_axis(i, p, 1)
    top = np.take_along_axis(best_i, np.argsort(-best_s, 1), 1)
    meta = pd.read_parquet(ROOT / "data" / f"arxiv_{n}.parquet",
                           columns=["category", "year", "rand_num"])
    cat, yr, rn = (meta[c].to_numpy() for c in ("category", "year", "rand_num"))
    out = []
    for r in wl.itertuples():
        ids = top[r.qid]
        if r.kind == "category":
            ok = np.isin(cat[ids], list(r.values)) & (rn[ids] <= r.hi)
        elif r.kind == "year":
            ok = (yr[ids] >= r.lo) & (yr[ids] <= r.hi) & (rn[ids] <= r.rn_hi)
        else:  # rand_num range
            ok = (rn[ids] >= r.lo) & (rn[ids] <= r.hi)
        out.append({"corr": r.corr, "target_sel": r.target_sel, "qid": r.qid,
                    "s": r.actual_sel, "loc": r.lift * r.actual_sel,
                    **{f"h{m}": int(ok[:m].sum()) for m in ms}})
    return pd.DataFrame(out).set_index(KEY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    ms = [25, 50, 100, 200, 400]

    wl = pd.read_parquet(ROOT / "data" / f"workload{sfx}_{args.n}.parquet")
    res = pd.read_parquet(ROOT / "results" / f"pg{sfx}_{args.n}.parquet")
    pq = (res.groupby(["strategy"] + KEY)
             .agg(lat=("latency_ms", "median"), rec=("recall", "mean"), nret=("n_ret", "mean"))
             .reset_index())
    lat = pq.pivot_table(index=KEY, columns="strategy", values="lat")
    rec = pq.pivot_table(index=KEY, columns="strategy", values="rec")
    nret = pq.pivot_table(index=KEY, columns="strategy", values="nret")
    fixed = [f for f in FIXED if f in lat]
    orc = lat[fixed].where(rec[fixed] >= OK).min(axis=1)
    H = probe_hits(args.n, wl, ms).reindex(lat.index)

    # measured probe overhead and reuse latency
    probe_ms = 2.0
    if {"chooser", "chooser_sel"} <= set(res["strategy"]):
        both = res[res["strategy"].isin(["chooser", "chooser_sel"]) & (res["path"] == "hnsw_iter")]
        m = both.groupby(["strategy"] + KEY)["latency_ms"].median().unstack(0).dropna()
        if len(m):
            probe_ms = float((m["chooser"] - m["chooser_sel"]).median())
    reuse_ms = probe_ms
    rr = res[(res["strategy"] == "chooser_reuse") & (res["path"] == "probe_reuse")]
    if len(rr):
        reuse_ms = float(rr["latency_ms"].median())
    reuse_rec = float(rr["recall"].mean()) if len(rr) else 1.0

    cal = H.index.get_level_values("qid") < N_CAL
    n = args.n
    ex_fit = np.polyfit(np.log(H.loc[cal, "s"] * n), np.log(lat.loc[cal, "exact"]), 1)
    okit = cal & (nret["hnsw_iter"] >= K).to_numpy()
    it_fit = np.polyfit(np.log(K / H.loc[okit, "loc"].clip(lower=1e-6)),
                        np.log(lat.loc[okit, "hnsw_iter"]), 1)

    def replay(rule, m=100, mask=None):
        idx = lat.index if mask is None else lat.index[mask]
        h, s = H.loc[idx, f"h{m}"], H.loc[idx, "s"]
        le, li = lat.loc[idx, "exact"], lat.loc[idx, "hnsw_iter"]
        ri, short = rec.loc[idx, "hnsw_iter"], nret.loc[idx, "hnsw_iter"] < K
        reuse = pd.Series(False, index=idx)
        probe = 0.0 if rule == "selectivity" else probe_ms * m / 100
        if rule == "selectivity":
            use = s >= TAU
        elif rule in ("probe", "probe+reuse"):
            use = (h >= 2) | ((h >= 1) & (s >= TAU))
            reuse = (h >= K) if rule == "probe+reuse" else reuse
        else:
            ci = np.exp(np.polyval(it_fit, np.log(K * m / (h + 0.5))))
            ce = np.exp(np.polyval(ex_fit, np.log(s * n)))
            use, reuse = ci < ce, h >= K
        l = np.where(reuse, reuse_ms * m / 100, np.where(use, probe + li + np.where(short, le, 0), probe + le))
        r = np.where(reuse, reuse_rec, np.where(use & ~short, ri, 1.0))
        rs = pd.Series(r, index=idx)
        return {"rule": rule, "m": m, "recall": rs.mean(),
                "cells>=0.9": f"{(rs.groupby(level=[0, 1]).mean() >= OK).sum()}/{rs.groupby(level=[0, 1]).ngroups}",
                "p50 ms": float(np.median(l)), "p99 ms": float(np.percentile(l, 99)),
                "slowdown": float(np.exp(np.mean(np.log(l / orc.loc[idx].to_numpy())))),
                "reuse share": float(reuse.mean())}

    ev = H.index.get_level_values("qid") >= N_CAL
    t1 = pd.DataFrame([replay(r, mask=ev) for r in ("selectivity", "probe", "probe+reuse", "cost model")])
    t2 = pd.DataFrame([replay(r, m=m, mask=ev) for r in ("probe+reuse", "cost model") for m in ms])
    md = [f"# Chooser ablation, offline replay (n={n}, workload '{args.tag or 'main'}', "
          f"evaluation queries)\n",
          f"Probe overhead (measured, m=100): {probe_ms:.2f} ms; reuse path latency: {reuse_ms:.2f} ms, "
          f"recall {reuse_rec:.3f}.  Exact fit: log lat = {ex_fit[0]:.3f} log rows + {ex_fit[1]:.2f}; "
          f"HNSW iterative fit: log lat = {it_fit[0]:.3f} log(k/local sel) + {it_fit[1]:.2f}\n",
          "## Decision rules (m = 100)\n", t1.to_markdown(index=False, floatfmt=".3g"),
          "\n## Probe size m (probe cost scaled linearly with m)\n", t2.to_markdown(index=False, floatfmt=".3g"),
          "\n## Mean probe hits h100 per cell\n",
          H["h100"].groupby(level=[0, 1]).mean().round(1).unstack(0).to_markdown(), ""]
    out = ROOT / "results" / f"ablation{sfx}_{n}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
