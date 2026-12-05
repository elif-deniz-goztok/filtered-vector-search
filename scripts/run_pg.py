"""PostgreSQL + pgvector'de filtreli arama stratejilerini olcer: recall@k, latency,
donen sonuc sayisi. Her strateji icin kullanilan plani da kaydeder.

Kullanim:  docker compose up -d
           python scripts/run_pg.py                      (1M, tum workload, 3 tekrar)
           python scripts/run_pg.py --n 10000 --reps 1   (hizli deneme)
           python scripts/run_pg.py --q 20 --strategies exact hnsw_post

Girdi:  papers tablosu (load_pg.py), data/queries_<n>.npy, data/workload_<n>.parquet
Cikti:  results/pg_<n>.parquet     her satir bir olcum:
          strategy, qid, corr, target_sel, rep, latency_ms, n_ret, recall, timeout
        results/pg_plans_<n>.json  strateji x (corr, sel) icin EXPLAIN plan dugumleri

Stratejiler (hepsi ayni SQL: WHERE <filtre> ORDER BY embedding <=> q LIMIT k):
  exact       Vektor index'leri yok. Filtre B-tree (bitmap) ya da seq scan ile,
              mesafe hesabi + sort ile kesin sonuc. Recall = 1.
  hnsw_post   HNSW index scan, filtre sonradan uygulanir (iterative scan kapali).
  hnsw_iter   HNSW + pgvector 0.8 iterative scan (strict_order).
  ivf_post    IVFFlat index scan (probes=10), filtre sonradan.
  ivf_iter    IVFFlat + iterative scan (relaxed_order).
  pg_default  Hicbir sey zorlanmaz: tum index'ler var, pgvector varsayilanlari
              (ef_search=40, probes=1, iterative kapali). Planner kendi secer.
              Chooser'in yenmesi gereken referans.

Bir stratejinin index'leri bir transaction icinde DROP INDEX ile gizlenir ve
transaction sonunda ROLLBACK edilir; veritabaninda kalici degisiklik olmaz.
Index-scan stratejilerinde enable_seqscan/bitmapscan/sort kapatilarak planner'in
vektor index'ini kullanmasi saglanir; kullanilan plan pg_plans dosyasinda kontrol
edilebilir.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent
PG_DSN = os.environ.get(
    "PG_DSN", "host=localhost port=5432 dbname=vectordb user=dbms password=dbms"
)

FORCE_INDEX = {"enable_seqscan": "off", "enable_bitmapscan": "off", "enable_sort": "off"}
STRATEGIES = {
    "exact": dict(drop=["hnsw", "ivf"], gucs={}),
    "hnsw_post": dict(drop=["ivf"], gucs={**FORCE_INDEX, "hnsw.ef_search": "40",
                                          "hnsw.iterative_scan": "off"}),
    "hnsw_iter": dict(drop=["ivf"], gucs={**FORCE_INDEX, "hnsw.ef_search": "40",
                                          "hnsw.iterative_scan": "strict_order"}),
    "ivf_post": dict(drop=["hnsw"], gucs={**FORCE_INDEX, "ivfflat.probes": "10",
                                          "ivfflat.iterative_scan": "off"}),
    "ivf_iter": dict(drop=["hnsw"], gucs={**FORCE_INDEX, "ivfflat.probes": "10",
                                          "ivfflat.iterative_scan": "relaxed_order"}),
    "pg_default": dict(drop=[], gucs={}),
}


def plan_nodes(plan):
    """EXPLAIN JSON agacindan dugum tipi + kullanilan index adlarini cikarir."""
    out = []

    def walk(p):
        name = p["Node Type"]
        if "Index Name" in p:
            name += f"[{p['Index Name']}]"
        out.append(name)
        for c in p.get("Plans", []):
            walk(c)

    walk(plan[0]["Plan"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--q", type=int, default=None, help="ilk q sorguyu kullan")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=30, help="sorgu basina saniye")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    args = ap.parse_args()

    Q = np.load(ROOT / "data" / f"queries_{args.n}.npy")
    wl = pd.read_parquet(ROOT / "data" / f"workload_{args.n}.parquet")
    if args.q is not None:
        wl = wl[wl["qid"] < args.q]
    wl = wl.reset_index(drop=True)
    gts = [set(g[: args.k]) for g in wl["gt_ids"]]
    gt_den = [min(args.k, len(g)) for g in wl["gt_ids"]]
    print(f"{len(wl)} (sorgu, filtre) cifti x {len(args.strategies)} strateji x {args.reps} tekrar")

    rows, plans = [], {}
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        register_vector(conn)
        cur = conn.cursor()
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        print(f"pgvector {cur.fetchone()[0]}")

        for strat in args.strategies:
            cfg = STRATEGIES[strat]
            print(f"\n== {strat} ==")
            t_strat = time.time()
            with conn.transaction(force_rollback=True):
                for idx in cfg["drop"]:
                    cur.execute(f"DROP INDEX papers_{idx}_idx")
                for k, v in cfg["gucs"].items():
                    cur.execute(f"SET LOCAL {k} = '{v}'")
                cur.execute(f"SET LOCAL statement_timeout = '{args.timeout}s'")

                def sql_for(i):
                    return (f"SELECT id FROM papers WHERE {wl.at[i, 'where_sql']} "
                            f"ORDER BY embedding <=> %s LIMIT {args.k}")

                # Plan kaydi: her (corr, sel) icin ilk sorgunun plani
                for (corr, sel), grp in wl.groupby(["corr", "target_sel"]):
                    i = grp.index[0]
                    cur.execute("EXPLAIN (FORMAT JSON) " + sql_for(i), (Q[wl.at[i, "qid"]],))
                    plans.setdefault(strat, {})[f"{corr}|{sel}"] = plan_nodes(cur.fetchone()[0])

                # Isinma: olcumden once ilk 20 cifti bir kez calistir
                for i in range(min(20, len(wl))):
                    try:
                        with conn.transaction():
                            cur.execute(sql_for(i), (Q[wl.at[i, "qid"]],))
                            cur.fetchall()
                    except psycopg.errors.QueryCanceled:
                        pass

                for rep in range(args.reps):
                    for i in range(len(wl)):
                        q = Q[wl.at[i, "qid"]]
                        timeout = False
                        try:
                            with conn.transaction():  # SAVEPOINT: timeout tum olcumu bozmasin
                                t0 = time.perf_counter()
                                cur.execute(sql_for(i), (q,))
                                ids = [r[0] for r in cur.fetchall()]
                                ms = (time.perf_counter() - t0) * 1000
                        except psycopg.errors.QueryCanceled:
                            ids, ms, timeout = [], args.timeout * 1000.0, True
                        rec = len(gts[i] & set(ids)) / gt_den[i] if gt_den[i] else 1.0
                        rows.append((strat, int(wl.at[i, "qid"]), wl.at[i, "corr"],
                                     float(wl.at[i, "target_sel"]), rep, ms, len(ids),
                                     rec, timeout))
                    print(f"  tekrar {rep+1}/{args.reps} bitti  ({time.time()-t_strat:.0f} sn)")

    res = pd.DataFrame(rows, columns=["strategy", "qid", "corr", "target_sel", "rep",
                                      "latency_ms", "n_ret", "recall", "timeout"])
    out = ROOT / "results" / f"pg_{args.n}.parquet"
    out.parent.mkdir(exist_ok=True)
    res.to_parquet(out, index=False)
    (ROOT / "results" / f"pg_plans_{args.n}.json").write_text(json.dumps(plans, indent=1))

    # Ozet: tekrarlar uzerinden sorgu basina medyan latency, sonra sorgular uzerinden
    per_q = (res.groupby(["strategy", "corr", "target_sel", "qid"])
                .agg(lat=("latency_ms", "median"), recall=("recall", "mean"),
                     n_ret=("n_ret", "mean")).reset_index())
    summ = (per_q.groupby(["corr", "target_sel", "strategy"])
                 .agg(recall=("recall", "mean"), p50=("lat", "median"),
                      p99=("lat", lambda x: np.percentile(x, 99)), n_ret=("n_ret", "mean"))
                 .round(3))
    for corr in summ.index.get_level_values(0).unique():
        print(f"\n--- corr = {corr}:  recall@{args.k} / p50 ms ---")
        t = summ.loc[corr]
        cell = (t["recall"].map("{:.2f}".format) + " / " + t["p50"].map("{:.1f}".format))
        print(cell.unstack("strategy").to_string())
    print(f"\nTimeout: {int(res['timeout'].sum())} olcum")
    print(f"Sonuclar: {out}")


if __name__ == "__main__":
    main()
