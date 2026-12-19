"""Week 5 sensitivity: probe size m, hnsw.ef_search, and the SIFT1M HNSW calibration.

Reads the sweep runs written by run_pg.py on the calibration queries
(run them with reproduce.py --experiments, or by hand):
    python scripts/run_pg.py --q 20 --reps 3 --strategies chooser_reuse --probe-size M --tag mM
    python scripts/run_pg.py --q 20 --reps 3 --strategies hnsw_post hnsw_iter chooser_reuse \
                             --ef-search E --tag efE
and results/baseline_sift1m.json / baseline_sift1m_hnsw.json (reproduce_baseline.py).

Output: results/sensitivity_<n>.md, paper/figs/sens.pdf (+ .png)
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

ROOT = Path(__file__).resolve().parents[1]
KEY = ["corr", "target_sel", "qid"]


def load(prefix, n):
    out = []
    for f in sorted((ROOT / "results").glob(f"pg_{prefix}*_{n}.parquet")):
        m = re.fullmatch(rf"pg_{prefix}(\d+)_{n}\.parquet", f.name)
        if not m:
            continue
        d = pd.read_parquet(f)
        d["param"] = int(m.group(1))
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else None


def summarize(d):
    pq = (d.groupby(["param", "strategy"] + KEY)
           .agg(lat=("latency_ms", "median"), recall=("recall", "mean")).reset_index())
    g = pq.groupby(["param", "strategy"])
    s = g.agg(recall=("recall", "mean"), p50=("lat", "median"),
              p99=("lat", lambda x: np.percentile(x, 99))).reset_index()
    cells = (pq.groupby(["param", "strategy", "corr", "target_sel"])["recall"].mean() >= 0.9)
    s["cells>=0.9"] = s.apply(lambda r: f"{cells.loc[(r.param, r.strategy)].sum()}/"
                                        f"{len(cells.loc[(r.param, r.strategy)])}", axis=1)
    if "path" in d:
        reuse = (d[d["strategy"] == "chooser_reuse"].groupby("param")["path"]
                 .apply(lambda x: (x == "probe_reuse").mean()))
        s["reuse share"] = s.apply(lambda r: reuse.get(r.param, np.nan)
                                   if r.strategy == "chooser_reuse" else np.nan, axis=1)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    args = ap.parse_args()
    md = [f"# Sensitivity (n={args.n}, calibration queries qid < 20)\n"]
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9), constrained_layout=True)

    m = load("m", args.n)
    if m is not None:
        s = summarize(m)
        md += ["## Probe size m (chooser_reuse)\n", s.to_markdown(index=False, floatfmt=".3g"), ""]
        s = s[s["strategy"] == "chooser_reuse"].sort_values("param")
        ax = axes[0]
        ax.plot(s["param"], s["p50"], "o-", color="#6a4ce2", ms=3, label="p50 latency")
        ax.set_xscale("log", base=2); ax.set_xlabel("probe size m"); ax.set_ylabel("p50 latency (ms)")
        ax2 = ax.twinx(); ax2.plot(s["param"], s["recall"], "s--", color="#555555", ms=3, label="recall")
        ax2.set_ylim(0.8, 1.0); ax2.set_ylabel("mean recall@10"); ax2.grid(False)
        ax.set_title("(a) probe size")

    e = load("ef", args.n)
    if e is not None:
        s = summarize(e)
        md += ["## hnsw.ef_search\n", s.to_markdown(index=False, floatfmt=".3g"), ""]
        col = {"hnsw_post": "#f47230", "hnsw_iter": "#00b894", "chooser_reuse": "#6a4ce2"}
        lab = {"hnsw_post": "HNSW post-filter", "hnsw_iter": "HNSW iterative",
               "chooser_reuse": "chooser (+ reuse)"}
        ax = axes[1]
        for st, g in s.groupby("strategy"):
            g = g.sort_values("param")
            ax.plot(g["p50"], g["recall"], "o-", ms=3, color=col.get(st, "k"), label=lab.get(st, st))
            for _, r in g.iterrows():
                ax.annotate(str(r.param), (r.p50, r.recall), fontsize=5, xytext=(2, -6),
                            textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("p50 latency (ms)"); ax.set_ylabel("mean recall@10")
        ax.set_title("(b) ef_search"); ax.legend(fontsize=5, frameon=False, loc="lower right")

    ax = axes[2]
    for name, key, colr, lab in (("baseline_sift1m.json", "probes", "#f2a600", "IVFFlat (probes)"),
                                 ("baseline_sift1m_hnsw.json", "ef_search", "#00b894", "HNSW (ef_search)")):
        p = ROOT / "results" / name
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        runs = pd.DataFrame(b["runs"])
        md += [f"## SIFT1M {b['index']} ({name}); build {b.get('build_seconds')} s, "
               f"{b.get('index_mb')} MB\n", runs.to_markdown(index=False), ""]
        ax.plot(runs["recall"], runs["qps"], "o-", ms=3, color=colr, label=lab)
    pub = ROOT / "results" / "baseline_sift1m.json"
    if pub.exists():
        pb = json.loads(pub.read_text())["published"]
        ax.plot([pb["recall"]], [pb["qps"]], "k*", ms=6, label="ANN-Benchmarks (published)")
    ax.set_yscale("log"); ax.set_xlabel("recall@10"); ax.set_ylabel("queries / s")
    ax.set_title("(c) SIFT1M, unfiltered"); ax.legend(fontsize=5, frameon=False)

    (ROOT / "paper" / "figs").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figs" / f"sens.{ext}", bbox_inches="tight", dpi=200)
    out = ROOT / "results" / f"sensitivity_{args.n}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"written: {out}, paper/figs/sens.pdf")


if __name__ == "__main__":
    main()
