"""run_pg.py sonuclarini analiz eder: oracle'i hesaplar, ozet tablolari ve rapor
figurlerini uretir.

Kullanim:  python scripts/analyze.py              (1M)
           python scripts/analyze.py --n 10000
           python scripts/analyze.py --tag year      (range-filter workload: pg_year_<n>.parquet,
                                                       ciktilar ve figurler "_year" ekiyle)

Girdi:  results/pg_<n>.parquet, varsa results/duckdb_<n>.parquet
Cikti:  results/summary_<n>.csv     (corr, sel, strateji) basina recall, p50, p99,
                                     n_ret, tekrarlar arasi latency CV
        results/headline_<n>.md      chooser vs oracle vs pg_default vs sabit stratejiler,
                                     oracle/chooser yol secimleri, workload dogrulamasi
        results/dataset_stats_<n>.json   veri seti istatistikleri
        results/workload_summary_<n>.csv (corr, sel) basina actual_sel ve lift
        paper/figs/recall.pdf, latency.pdf, chooser.pdf, duckdb.pdf  (+ .png)

DuckDB stratejileri (duck_exact, duck_hnsw) tablolara eklenir ama oracle'a girmez:
oracle PostgreSQL icindeki secimler arasindan hesaplanir.

Degerlendirme kumesi: chooser'in %1 esigi ilk CALIB sorguda (qid < 20) secildi;
butun tablo ve figurler geri kalan sorgular (qid >= 20) uzerinden hesaplanir.

Oracle: her (sorgu, filtre) cifti icin sabit stratejiler arasindan recall >= 0.9
saglayanlarin en hizlisi (exact her zaman saglar). Gercekte bilinemez; chooser'in
ulasabilecegi ust sinir.

Latency: once her sorgu icin tekrarlarin medyani, sonra sorgular uzerinden p50/p99.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIXED = ["exact", "hnsw_post", "hnsw_iter", "ivf_post", "ivf_iter"]
ORDER = FIXED + ["pg_default", "chooser_sel", "chooser", "chooser_reuse", "oracle",
                 "duck_exact", "duck_hnsw"]
LABEL = {"exact": "exact", "hnsw_post": "HNSW post-filter", "hnsw_iter": "HNSW iterative",
         "ivf_post": "IVFFlat post-filter", "ivf_iter": "IVFFlat iterative",
         "pg_default": "PostgreSQL default", "chooser_sel": "chooser (selectivity only)",
         "chooser": "chooser (+ probe)", "chooser_reuse": "chooser (+ probe reuse)",
         "oracle": "oracle",
         "duck_exact": "DuckDB exact", "duck_hnsw": "DuckDB HNSW"}
# Dogrulanmis kategorik palet (validate_palette.js: light modda tum kontroller PASS).
# Kontrast uyarisi nedeniyle her seri ayrica marker sekliyle ayrilir.
COLOR = {"exact": "#257de0", "hnsw_post": "#f47230", "hnsw_iter": "#00b894",
         "ivf_post": "#f2a600", "ivf_iter": "#ee7fac", "pg_default": "#008a17",
         "chooser_sel": "#ec4647", "chooser": "#b9a6f5", "chooser_reuse": "#6a4ce2",
         "oracle": "#555555",
         # DuckDB: PostgreSQL'deki karsiligiyla ayni renk, kesikli cizgi + bos marker
         "duck_exact": "#257de0", "duck_hnsw": "#00b894"}
MARKER = {"exact": "o", "hnsw_post": "s", "hnsw_iter": "^", "ivf_post": "D",
          "ivf_iter": "v", "pg_default": "P", "chooser_sel": "h", "chooser": "p",
          "chooser_reuse": "*",
          "oracle": "X", "duck_exact": "o", "duck_hnsw": "^"}
CORR_TITLE = {"none": "no correlation", "pos": "positive correlation",
              "neg": "negative correlation"}
CORR_TITLE_YEAR = {"pos": "year window near the query", "neg": "year window far from the query"}
RECALL_OK = 0.9


def per_query(res):
    return (res.groupby(["strategy", "corr", "target_sel", "qid"])
               .agg(lat=("latency_ms", "median"),
                    lat_cv=("latency_ms", lambda x: x.std(ddof=0) / x.mean() if x.mean() else 0),
                    recall=("recall", "mean"), n_ret=("n_ret", "mean"),
                    timeout=("timeout", "any"))
               .reset_index())


def add_oracle(pq):
    fx = pq[pq["strategy"].isin(FIXED)].copy()
    fx["ok"] = fx["recall"] >= RECALL_OK
    fx = fx[fx["ok"]]
    best = fx.loc[fx.groupby(["corr", "target_sel", "qid"])["lat"].idxmin()].copy()
    best["oracle_pick"] = best["strategy"]
    best["strategy"] = "oracle"
    return pd.concat([pq, best.drop(columns="ok")], ignore_index=True)


def summarize(pq):
    return (pq.groupby(["corr", "target_sel", "strategy"])
              .agg(recall=("recall", "mean"), p50_ms=("lat", "median"),
                   p99_ms=("lat", lambda x: np.percentile(x, 99)),
                   n_ret=("n_ret", "mean"), lat_cv=("lat_cv", "median"),
                   timeouts=("timeout", "sum"))
              .reset_index())


def headline(pq, summ):
    orc = pq[pq["strategy"] == "oracle"].set_index(["corr", "target_sel", "qid"])["lat"]
    rows = []
    for s in ORDER:
        d = pq[pq["strategy"] == s]
        if d.empty:
            continue
        cells = summ[summ["strategy"] == s]
        ratio = d.set_index(["corr", "target_sel", "qid"])["lat"] / orc
        rows.append({
            "strategy": LABEL[s],
            "mean recall": d["recall"].mean(),
            "cells recall>=0.9": f"{(cells['recall'] >= RECALL_OK).sum()}/{len(cells)}",
            "queries recall<0.5": f"{(d['recall'] < 0.5).mean():.1%}",
            "p50 ms": d["lat"].median(),
            "p99 ms": np.percentile(d["lat"], 99),
            "slowdown vs oracle (geo-mean)": float(np.exp(np.log(ratio.dropna()).mean())),
        })
    return pd.DataFrame(rows)


def plot(summ, figdir, sfx="", titles=None):
    titles = titles or CORR_TITLE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    corrs = [c for c in ["none", "pos", "neg"] if c in summ["corr"].unique()]
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    def pct_axis(ax):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    def panel_fig(metric, strategies, ylabel, fname, logy):
        fig, axes = plt.subplots(1, len(corrs), figsize=(7.0, 2.3), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, corr in zip(axes, corrs):
            d = summ[summ["corr"] == corr]
            for s in strategies:
                ds = d[d["strategy"] == s].sort_values("target_sel")
                if ds.empty:
                    continue
                main = s in ("chooser_reuse", "oracle")
                ax.plot(ds["target_sel"] * 100, ds[metric], color=COLOR[s],
                        marker=MARKER[s], markersize=6 if main else 4.5,
                        linewidth=1.8 if main else 1.2,
                        linestyle="--" if s == "oracle" else "-",
                        markeredgecolor="white", markeredgewidth=0.6,
                        label=LABEL[s], zorder=3 if main else 2)
            pct_axis(ax)
            if logy:
                ax.set_yscale("log")
            ax.set_title(titles[corr], color="#222222")
            ax.set_xlabel("filter selectivity (%)")
        axes[0].set_ylabel(ylabel)
        if metric == "recall":
            axes[0].set_ylim(-0.03, 1.03)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False,
                   bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=1.0)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(figdir / f"{fname}{sfx}.{ext}", bbox_inches="tight", dpi=200)
        plt.close(fig)

    all_s = FIXED + ["pg_default", "chooser_reuse"]  # diger chooser'lar chooser figurunde
    panel_fig("recall", all_s, "recall@10 (mean)", "recall", logy=False)
    panel_fig("p50_ms", all_s, "p50 latency (ms)", "latency", logy=True)

    # Chooser figuru: ust satir recall, alt satir latency; sadece 3 seri
    three = [s for s in ["pg_default", "chooser_sel", "chooser", "chooser_reuse", "oracle"]
             if s in summ["strategy"].unique()]
    fig, axes = plt.subplots(2, len(corrs), figsize=(7.0, 3.6), sharex=True, sharey="row")
    for j, corr in enumerate(corrs):
        d = summ[summ["corr"] == corr]
        for i, (metric, logy) in enumerate([("recall", False), ("p50_ms", True)]):
            ax = axes[i, j]
            for s in three:
                ds = d[d["strategy"] == s].sort_values("target_sel")
                ax.plot(ds["target_sel"] * 100, ds[metric], color=COLOR[s],
                        marker=MARKER[s], markersize=5.5, linewidth=1.6,
                        linestyle="--" if s == "oracle" else "-",
                        markeredgecolor="white", markeredgewidth=0.6, label=LABEL[s])
            pct_axis(ax)
            if logy:
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(titles[corr], color="#222222")
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_xlabel("filter selectivity (%)")
    axes[0, 0].set_ylabel("recall@10 (mean)")
    axes[1, 0].set_ylabel("p50 latency (ms)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"chooser{sfx}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # DuckDB vs PostgreSQL: ayni tur strateji ayni renk; DuckDB kesikli + bos marker
    duck = [s for s in ["exact", "chooser_reuse", "duck_exact", "duck_hnsw", "hnsw_iter"]
            if s in summ["strategy"].unique()]
    if not {"duck_exact", "duck_hnsw"} & set(duck):
        return
    fig, axes = plt.subplots(2, len(corrs), figsize=(7.0, 3.6), sharex=True, sharey="row")
    for j, corr in enumerate(corrs):
        d = summ[summ["corr"] == corr]
        for i, (metric, logy) in enumerate([("recall", False), ("p50_ms", True)]):
            ax = axes[i, j]
            for s in duck:
                ds = d[d["strategy"] == s].sort_values("target_sel")
                is_duck = s.startswith("duck_")
                ax.plot(ds["target_sel"] * 100, ds[metric], color=COLOR[s], marker=MARKER[s],
                        markersize=5.5, linewidth=1.6, linestyle="--" if is_duck else "-",
                        markerfacecolor="white" if is_duck else COLOR[s],
                        markeredgecolor=COLOR[s] if is_duck else "white",
                        markeredgewidth=1.2 if is_duck else 0.6,
                        label=("DuckDB " if is_duck else "PostgreSQL ")
                        + {"exact": "exact", "duck_exact": "exact", "duck_hnsw": "HNSW",
                           "hnsw_iter": "HNSW iterative",
                           "chooser_reuse": "chooser (+ probe reuse)"}[s])
            pct_axis(ax)
            if logy:
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(CORR_TITLE[corr], color="#222222")
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_xlabel("filter selectivity (%)")
    axes[0, 0].set_ylabel("recall@10 (mean)")
    axes[1, 0].set_ylabel("p50 latency (ms)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"duckdb.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def dataset_stats(n):
    """Veri seti istatistiklerini (prepare_data'nin ekrana bastiklari) dosyaya yazar."""
    import json
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = ROOT / "results" / f"dataset_stats_{n}.json"
    if out.exists():
        return json.loads(out.read_text())
    src = ROOT / "data" / f"arxiv_{n}.parquet"
    if not src.exists():
        return None
    t = pq.read_table(src, columns=["category", "year", "text"])
    shares = pd.Series(t.column("category").to_pandas()).value_counts(normalize=True)
    lens = pc.utf8_length(t.column("text"))
    stats = {
        "rows": t.num_rows,
        "categories": int(shares.size),
        "largest_category": [shares.index[0], round(float(shares.iloc[0]), 4)],
        "smallest_category_share": float(shares.iloc[-1]),
        "categories_under_0.1pct": int((shares < 0.001).sum()),
        "year_min": int(pc.min(t.column("year")).as_py()),
        "year_max": int(pc.max(t.column("year")).as_py()),
        "text_chars_mean": round(float(pc.mean(lens).as_py()), 1),
        "text_chars_median": float(np.median(lens.to_numpy())),
    }
    out.write_text(json.dumps(stats, indent=2))
    return stats


def workload_summary(n, sfx=""):
    """gen_workload'un ekrana bastigi dogrulama tablosu (actual_sel, lift)."""
    src = ROOT / "data" / f"workload{sfx}_{n}.parquet"
    if not src.exists():
        return None
    wl = pd.read_parquet(src, columns=["corr", "target_sel", "actual_sel", "lift"])
    ws = (wl.groupby(["corr", "target_sel"])
            .agg(actual_sel=("actual_sel", "median"), lift_mean=("lift", "mean"),
                 lift_median=("lift", "median"), queries=("lift", "size"))
            .round(4))
    ws.to_csv(ROOT / "results" / f"workload_summary{sfx}_{n}.csv")
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--calib", type=int, default=20, help="esik secimi icin kullanilan sorgu sayisi")
    ap.add_argument("--tag", default="", help="'' (ana workload) ya da 'year'")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""

    res = pd.read_parquet(ROOT / "results" / f"pg{sfx}_{args.n}.parquet")
    res = res[res["qid"] >= args.calib]
    print(f"Degerlendirme: {res['qid'].nunique()} sorgu (qid >= {args.calib}), "
          f"{res['rep'].nunique()} tekrar, {res['strategy'].nunique()} strateji")

    pq = add_oracle(per_query(res))
    duck_path = ROOT / "results" / f"duckdb{sfx}_{args.n}.parquet"
    if duck_path.exists():
        dres = pd.read_parquet(duck_path)
        dres = dres[dres["qid"] >= args.calib]
        pq = pd.concat([pq, per_query(dres)], ignore_index=True)
        print(f"DuckDB olcumleri eklendi: {sorted(dres['strategy'].unique())}")
    summ = summarize(pq)
    summ.round(4).to_csv(ROOT / "results" / f"summary{sfx}_{args.n}.csv", index=False)

    head = headline(pq, summ)
    pd.set_option("display.width", 160)
    print("\n=== Ozet (tum filtreler) ===")
    print(head.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    orc = pq[pq["strategy"] == "oracle"]
    picks = pd.crosstab([orc["corr"], orc["target_sel"]], orc["oracle_pick"], normalize="index")
    print("\n=== Oracle'in sectigi strateji (sorgularin orani) ===")
    print(picks.round(2).to_string())

    path_tables = {}
    for name in ("chooser_sel", "chooser", "chooser_reuse"):
        ch = res[res["strategy"] == name]
        if len(ch):
            t = pd.crosstab([ch["corr"], ch["target_sel"]], ch["path"], normalize="index").round(2)
            path_tables[name] = t
            print(f"\n=== {LABEL[name]}: secilen yol ===")
            print(t.to_string())

    cv = summ[summ["strategy"] != "oracle"]["lat_cv"]
    print(f"\nTekrarlar arasi latency CV (medyan): {cv.median():.1%}   (max hucre: {cv.max():.1%})")

    stats = dataset_stats(args.n)
    ws = workload_summary(args.n, sfx)

    md = ROOT / "results" / f"headline{sfx}_{args.n}.md"
    parts = [f"# Headline results (n={args.n}, workload '{args.tag or 'main'}', "
             f"queries qid >= {args.calib})\n",
             head.to_markdown(index=False, floatfmt=".3g"),
             "\n## Oracle picks (share of queries)\n", picks.round(2).to_markdown()]
    for name, t in path_tables.items():
        parts += [f"\n## {LABEL[name]}: chosen path (share of measurements)\n", t.to_markdown()]
    parts += [f"\nLatency CV across repetitions: median {cv.median():.1%}, max cell {cv.max():.1%}\n"]
    if ws is not None:
        parts += ["\n## Workload validation (all queries)\n", ws.to_markdown()]
    if stats is not None:
        parts += ["\n## Dataset\n"] + [f"- {k}: {v}" for k, v in stats.items()]
    md.write_text("\n".join(parts) + "\n", encoding="utf-8")
    if stats is not None:
        print(f"\nVeri seti: {stats}")

    figdir = ROOT / "paper" / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    plot(summ, figdir, sfx, CORR_TITLE_YEAR if args.tag == "year" else CORR_TITLE)
    print(f"\nTablolar: results/ (summary, headline, dataset_stats, workload_summary)"
          f"   Figurler: paper/figs/")


if __name__ == "__main__":
    main()
