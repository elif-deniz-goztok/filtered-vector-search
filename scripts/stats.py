"""Statistics and the tau-sensitivity figure for the progress report.

Reads the raw measurements written by run_pg.py / run_duckdb.py and reproduces
every number in Sections 4.2-4.4 of the paper that analyze.py does not print:

  * Table 2: mean recall@10 with 95% cluster-bootstrap CIs (resampling queries,
    all 19 cells of a query together), p50/p99 latency, mean rows returned and
    share of (query, filter) pairs that return fewer than k rows, slowdown vs.
    the oracle with bootstrap CIs (also for DuckDB).
  * Paired comparisons of per-query mean recall (Wilcoxon signed-rank test,
    zero differences split; bootstrap CI of the mean difference).
  * Section 4.4 replay of the selectivity-only rule for every tau, on the
    calibration (qid < 20) and evaluation (qid >= 20) queries, and Figure 2.
  * DuckDB plan shapes per cell (which cells use the HNSW index, and how).

Usage:  python scripts/stats.py --n 1000000
        python scripts/stats.py --tag year        (range-filter workload; no tau / DuckDB part)
Output: results/stats_<n>.md, paper/figs/tau.pdf   (with --tag year: results/stats_year_<n>.md)
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
FIXED = ["exact", "hnsw_post", "hnsw_iter", "ivf_post", "ivf_iter"]
ORDER = FIXED + ["pg_default", "chooser_sel", "chooser", "chooser_reuse", "oracle",
                 "duck_exact", "duck_hnsw"]
KEY = ["corr", "target_sel", "qid"]
K = 10
RECALL_OK = 0.9
N_CAL = 20          # queries 0..19 are calibration queries
B = 2000            # bootstrap resamples
rng = np.random.default_rng(0)


def per_query(res):
    return (res.groupby(["strategy"] + KEY)
               .agg(lat=("latency_ms", "median"), recall=("recall", "mean"),
                    n_ret=("n_ret", "mean"))
               .reset_index())


def oracle(pq):
    fx = pq[pq["strategy"].isin(FIXED) & (pq["recall"] >= RECALL_OK)]
    best = fx.loc[fx.groupby(KEY)["lat"].idxmin()].copy()
    best["strategy"] = "oracle"
    return best


def cluster_boot(d, stat, b=B):
    """95% CI of stat(d), resampling whole queries (all cells of a query together)."""
    groups = {q: g for q, g in d.groupby("qid")}
    qids = np.array(sorted(groups))
    out = [stat(pd.concat([groups[q] for q in rng.choice(qids, len(qids))])) for _ in range(b)]
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    parts = [pd.read_parquet(ROOT / f"results/pg{sfx}_{args.n}.parquet")]
    if (ROOT / f"results/duckdb{sfx}_{args.n}.parquet").exists():
        parts.append(pd.read_parquet(ROOT / f"results/duckdb{sfx}_{args.n}.parquet"))
    res = pd.concat(parts)
    pq_all = per_query(res)
    pq_all = pd.concat([pq_all, oracle(pq_all[pq_all["strategy"].isin(FIXED)])], ignore_index=True)
    pq = pq_all[pq_all["qid"] >= N_CAL]
    orc = pq[pq["strategy"] == "oracle"].set_index(KEY)["lat"]

    def slowdown(d):
        r = (d.set_index(KEY)["lat"] / orc).dropna()
        return float(np.exp(np.log(r).mean()))

    out = [f"# Statistics (n={args.n}, workload '{args.tag or 'main'}', "
           f"evaluation queries qid >= {N_CAL}, {res['rep'].nunique()} repetitions)\n"]
    n_cells = pq.groupby(["corr", "target_sel"]).ngroups

    # ---- Table 2 ---------------------------------------------------------
    rows = []
    for s in ORDER:
        d = pq[pq["strategy"] == s]
        if d.empty:
            continue
        cells = d.groupby(["corr", "target_sel"])["recall"].mean()
        rlo, rhi = cluster_boot(d, lambda x: x["recall"].mean())
        slo, shi = cluster_boot(d, slowdown, b=500) if s != "oracle" else (1.0, 1.0)
        # latency spread across repetitions (per query CV, then median)
        rr = res[res["strategy"] == s]
        rr = rr[rr["qid"] >= N_CAL]
        cv = (rr.groupby(KEY)["latency_ms"].agg(lambda x: x.std(ddof=0) / x.mean() if x.mean() else 0)
              .median() if len(rr) else float("nan"))
        rows.append({"strategy": s,
                     "recall": round(d["recall"].mean(), 3),
                     "recall CI": f"[{rlo:.3f}, {rhi:.3f}]",
                     "cells>=0.9": int((cells >= RECALL_OK).sum()),
                     "p50 ms": round(d["lat"].median(), 2),
                     "p99 ms": round(float(np.percentile(d["lat"], 99)), 1),
                     "rows returned": round(d["n_ret"].mean(), 2),
                     "pairs <k rows": f"{(d['n_ret'] < K).mean():.1%}",
                     "pairs 0 rows": f"{(d['n_ret'] == 0).mean():.1%}",
                     "pairs recall<0.5": f"{(d['recall'] < 0.5).mean():.1%}",
                     "slowdown": round(slowdown(d), 2),
                     "slowdown CI": f"[{slo:.2f}, {shi:.2f}]",
                     "latency CV (median)": f"{cv:.1%}"})
    out += ["## Table 2\n", pd.DataFrame(rows).to_markdown(index=False), ""]

    # ---- paired tests --------------------------------------------------------
    def paired(a, b, mask=None, label=""):
        d = pq if mask is None else pq[mask]
        if not {a, b} <= set(d["strategy"]):
            return f"| {a} - {b} {label} | n/a | | | | |"
        pm = d.groupby(["strategy", "qid"])["recall"].mean().unstack(0)
        x = (pm[a] - pm[b]).to_numpy()
        boots = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = wilcoxon(pm[a], pm[b], zero_method="zsplit").pvalue
        return (f"| {a} - {b} {label} | {x.mean():.3f} | [{lo:.3f}, {hi:.3f}] | "
                f"{(x > 0).sum()} | {(x < 0).sum()} | {p:.2g} |")

    neg_hi = (pq["corr"] == "neg") & pq["target_sel"].isin([0.1, 0.3])
    out += ["## Paired per-query recall differences (80 queries; Wilcoxon, zero_method=zsplit)\n",
            "| comparison | mean diff | 95% CI | better | worse | p |", "|---|---|---|---|---|---|",
            paired("chooser", "pg_default"),
            paired("chooser", "chooser_sel"),
            paired("chooser", "chooser_sel", neg_hi, "(neg, s=10%/30%)"),
            paired("chooser_reuse", "pg_default"),
            paired("chooser_reuse", "chooser"),
            paired("oracle", "chooser"),
            paired("oracle", "chooser_reuse"), ""]

    # paired latency: chooser_reuse vs chooser (geo-mean ratio with cluster bootstrap CI)
    if {"chooser", "chooser_reuse"} <= set(pq["strategy"]):
        a = pq[pq["strategy"] == "chooser_reuse"].set_index(KEY)["lat"]
        b = pq[pq["strategy"] == "chooser"].set_index(KEY)["lat"]
        lr = np.log(a / b).dropna().rename("lr").reset_index()
        g = float(np.exp(lr["lr"].mean()))
        lo, hi = cluster_boot(lr, lambda x: float(np.exp(x["lr"].mean())))
        out += [f"## Latency ratio chooser_reuse / chooser (geo-mean): {g:.2f} [{lo:.2f}, {hi:.2f}]", ""]
        rp = res[(res["strategy"] == "chooser_reuse") & (res["qid"] >= N_CAL)]
        if "path" in rp:
            out += ["## chooser_reuse paths (share of measurements) and recall per path\n",
                    rp.groupby("path").agg(share=("recall", lambda x: len(x) / len(rp)),
                                           recall=("recall", "mean"),
                                           p50_ms=("latency_ms", "median")).round(3).to_markdown(), ""]
    if args.tag:
        path = ROOT / f"results/stats{sfx}_{args.n}.md"
        path.write_text("\n".join(out), encoding="utf-8")
        print("\n".join(out))
        print(f"\nwritten: {path}")
        return

    # probe overhead: chooser vs chooser_sel where both pick HNSW iterative
    ov = []
    for t in (0.1, 0.3, 1.0):
        a = pq[(pq["strategy"] == "chooser") & (pq["corr"] == "none") & (pq["target_sel"] == t)].set_index("qid")["lat"]
        if a.empty:
            continue
        b = pq[(pq["strategy"] == "chooser_sel") & (pq["corr"] == "none") & (pq["target_sel"] == t)].set_index("qid")["lat"]
        ov.append(f"s={t:g}: median +{(a - b).median():.2f} ms")
    out += ["## Probe overhead (no correlation, both variants pick HNSW iterative)\n", "; ".join(ov), ""]

    # ---- cell-level facts quoted in Section 4.2 -------------------------------
    def cell(s, c, t, col="recall"):
        d = pq[(pq["strategy"] == s) & (pq["corr"] == c) & (pq["target_sel"] == t)]
        return d[col].mean() if col != "lat" else d["lat"].median()
    sels = {c: sorted(pq[pq["corr"] == c]["target_sel"].unique()) for c in ("none", "pos", "neg")}
    out += ["## Cell values quoted in Section 4.2\n", "| strategy | corr | sel | recall | rows | p50 ms |",
            "|---|---|---|---|---|---|"]
    for s in ("hnsw_post", "hnsw_iter", "pg_default", "duck_hnsw"):
        for c in ("none", "pos", "neg"):
            for t in sels[c]:
                out.append(f"| {s} | {c} | {t:g} | {cell(s, c, t):.3f} | {cell(s, c, t, 'n_ret'):.2f} | "
                           f"{cell(s, c, t, 'lat'):.1f} |")
    out.append("")

    # ---- tau replay (Section 4.4, Figure 2) ----------------------------------
    ex = pq_all[pq_all["strategy"] == "exact"].set_index(KEY)
    hi = pq_all[pq_all["strategy"] == "hnsw_iter"].set_index(KEY)
    orc_all = pq_all[pq_all["strategy"] == "oracle"].set_index(KEY)["lat"]

    def replay(tau, cal):
        q = ex.index.get_level_values("qid")
        idx = ex.index[(q < N_CAL) if cal else (q >= N_CAL)]
        use = idx.get_level_values("target_sel").to_numpy() >= tau
        short = hi.loc[idx, "n_ret"].to_numpy() < K            # fallback to exact
        rec = np.where(use & ~short, hi.loc[idx, "recall"].to_numpy(), 1.0)
        lat = np.where(use, hi.loc[idx, "lat"].to_numpy() + np.where(short, ex.loc[idx, "lat"].to_numpy(), 0),
                       ex.loc[idx, "lat"].to_numpy())
        r = pd.Series(rec, index=idx)
        sd = float(np.exp(np.nanmean(np.log(lat / orc_all.reindex(idx).to_numpy()))))
        cells = int((r.groupby(level=["corr", "target_sel"]).mean() >= RECALL_OK).sum())
        return r.mean(), sd, cells

    taus = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.01]
    rep = {cal: [replay(t, cal) for t in taus] for cal in (True, False)}
    out += ["## Selectivity-only rule replay over tau (true selectivity, incl. fallback)\n",
            "| tau | cal recall | cal slowdown | cal cells | eval recall | eval slowdown | eval cells |",
            "|---|---|---|---|---|---|---|"]
    for i, t in enumerate(taus):
        c, e = rep[True][i], rep[False][i]
        out.append(f"| {t:g} | {c[0]:.3f} | {c[1]:.2f} | {c[2]} | {e[0]:.3f} | {e[1]:.2f} | {e[2]} |")
    full = [(t, e[1]) for t, e in zip(taus, rep[False]) if e[2] == n_cells]
    out += ["", f"Smallest slowdown (evaluation) with all 19 cells >= 0.9: "
                f"{min(s for _, s in full):.2f}x", ""]

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.5), constrained_layout=True)
    x = [t * 100 for t in taus[:-2]]
    meas = pq[pq["strategy"] == "chooser_sel"]
    for j, (ax, ylab) in enumerate(zip(axes, ["mean recall@10", "slowdown vs oracle"])):
        ax.plot(x, [r[j] for r in rep[True][:-2]], "o--", ms=2.5, lw=1, color="#ec4647", label="calibration")
        ax.plot(x, [r[j] for r in rep[False][:-2]], "s-", ms=2.5, lw=1, color="#a01e1f", label="evaluation")
        ax.plot([1], [meas["recall"].mean() if j == 0 else slowdown(meas)], "k*", ms=6, label="measured")
        ax.set_xscale("log"); ax.set_xlabel(r"$\tau$ (%)"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.3, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, fontsize=6, frameon=False)
    (ROOT / "paper/figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "paper/figs/tau.pdf")

    # ---- DuckDB plan shapes --------------------------------------------------
    plans = json.loads((ROOT / f"results/duckdb_plans_{args.n}.json").read_text(encoding="utf-8"))["duck_hnsw"]
    shape = {}
    for cellname, txt in plans.items():
        uses = "Hnsw Index Scan" in txt
        seqs = len(re.findall(r"─ Seq Scan ─", txt))
        shape[cellname] = ("HNSW joined with full seq scan" if uses and seqs else
                           "HNSW only" if uses else "no HNSW (seq scans only)")
    out += ["## DuckDB VSS plan shape per cell\n"]
    for k, v in pd.Series(shape).value_counts().items():
        cells = ", ".join(c for c, s in shape.items() if s == k)
        out.append(f"- {k}: {v} cells ({cells})")
    out.append("")

    path = ROOT / f"results/stats_{args.n}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nwritten: {path}, paper/figs/tau.pdf")


if __name__ == "__main__":
    main()
