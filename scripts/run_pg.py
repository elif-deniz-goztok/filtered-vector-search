"""PostgreSQL + pgvector'de filtreli arama stratejilerini olcer: recall@k, latency,
donen sonuc sayisi. Her strateji icin kullanilan plani da kaydeder.

Kullanim:  docker compose up -d
           python scripts/run_pg.py                      (1M, tum workload, 3 tekrar)
           python scripts/run_pg.py --n 10000 --reps 1   (hizli deneme)
           python scripts/run_pg.py --q 20 --strategies exact hnsw_post
           python scripts/run_pg.py --workload year --reps 5      (range-filter workload)
           python scripts/run_pg.py --q 20 --strategies chooser_reuse --probe-size 50 --tag m50
                                                                   (sensitivity sweep)

Girdi:  papers tablosu (load_pg.py), data/queries_<n>.npy, data/workload_<n>.parquet
        (--workload year: data/workload_year_<n>.parquet)
Cikti:  results/pg_<n>.parquet     her satir bir olcum (--tag X ile results/pg_X_<n>.parquet;
                                   --workload year ise varsayilan tag "year"):
          strategy, qid, corr, target_sel, rep, latency_ms, n_ret, recall, timeout,
          path (sadece chooser: exact / hnsw_iter / fallback_exact),
          ids, dists (donen sonuclar; recall gerekirse olcum tekrarlanmadan
          yeniden hesaplanabilsin diye)
        results/pg_plans_<n>.json  strateji x (corr, sel) icin EXPLAIN plan dugumleri

Recall@k (tie'lara dayanikli, ANN-Benchmarks tanimi): donen bir sonuc, mesafesi
ground truth'taki k. komsunun mesafesinden (+1e-5) buyuk degilse dogru sayilir.
Ayni mesafedeki kopyalar (ayni metin) yuzunden kesin aramanin bile farkli id
dondurmesi boylece hata sayilmaz.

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
  chooser_sel db/chooser.sql'deki filtered_knn(probe=false): planner'in selectivity
              tahmini < %1 ise exact, degilse HNSW + iterative scan; k'dan az sonuc
              donerse exact'e fallback. HNSW ve B-tree index'leri var (IVFFlat gizli).
  chooser     filtered_knn(probe=true): ayrica filtresiz en yakin 100 komsudan
              kacinin filtreyi gectigine bakarak correlation'i tahmin eder.
  chooser_reuse  filtered_knn(probe=true, reuse=true) (v3): probe'da filtreyi gecen
              en az k satir varsa onlari dogrudan dondurur (path = probe_reuse).

--ef-search E: HNSW stratejilerinde (ve chooser'larin HNSW iterative yolunda)
hnsw.ef_search = E (varsayilan 40). --probe-size M: chooser'larin probe boyutu
(varsayilan 100).

Sadece bazi stratejiler calistirilirsa (--strategies), results/pg_<n>.parquet
icindeki diger stratejilerin olcumleri korunur; yalnizca calistirilanlar yenilenir.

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
    "chooser_sel": dict(drop=["ivf"], gucs={}, func=True, probe=False),
    "chooser": dict(drop=["ivf"], gucs={}, func=True, probe=True),
    "chooser_reuse": dict(drop=["ivf"], gucs={}, func=True, probe=True, reuse=True),
}
CHOOSER_THRESHOLD = 0.01  # q<20 denemesindeki exact / hnsw_iter kesisim noktasindan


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
    ap.add_argument("--workload", default="", help="'' (category/rand_num) ya da 'year'")
    ap.add_argument("--tag", default=None, help="cikti dosya etiketi (varsayilan: --workload)")
    ap.add_argument("--ef-search", type=int, default=40)
    ap.add_argument("--probe-size", type=int, default=100)
    args = ap.parse_args()
    tag = args.workload if args.tag is None else args.tag
    sfx = f"{tag}_{args.n}" if tag else f"{args.n}"
    wl_name = f"workload_{args.workload}_{args.n}" if args.workload else f"workload_{args.n}"

    Q = np.load(ROOT / "data" / f"queries_{args.n}.npy")
    wl = pd.read_parquet(ROOT / "data" / f"{wl_name}.parquet")
    if args.q is not None:
        wl = wl[wl["qid"] < args.q]
    wl = wl.reset_index(drop=True)
    gt_den = [min(args.k, len(g)) for g in wl["gt_ids"]]
    # k. komsunun cosine mesafesi (embedding'ler normalize: mesafe = 1 - benzerlik)
    gt_thr = [1.0 - float(s[d - 1]) + 1e-5 if d else 0.0
              for s, d in zip(wl["gt_sims"], gt_den)]
    print(f"{len(wl)} (sorgu, filtre) cifti x {len(args.strategies)} strateji x {args.reps} tekrar")

    rows, plans = [], {}
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        register_vector(conn)
        cur = conn.cursor()
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        print(f"pgvector {cur.fetchone()[0]}")
        cur.execute((ROOT / "db" / "chooser.sql").read_text(encoding="utf-8"))

        for strat in args.strategies:
            cfg = STRATEGIES[strat]
            print(f"\n== {strat} ==")
            t_strat = time.time()
            with conn.transaction(force_rollback=True):
                for idx in cfg["drop"]:
                    cur.execute(f"DROP INDEX IF EXISTS papers_{idx}_idx")
                gucs = dict(cfg["gucs"])
                if strat != "pg_default":  # pg_default: pgvector varsayilanlari
                    gucs["hnsw.ef_search"] = str(args.ef_search)
                for k, v in gucs.items():
                    cur.execute(f"SET LOCAL {k} = '{v}'")
                cur.execute(f"SET LOCAL statement_timeout = '{args.timeout}s'")

                def query_for(i):
                    q, pred = Q[wl.at[i, "qid"]], wl.at[i, "where_sql"]
                    if cfg.get("func"):
                        return ("SELECT id, dist, path FROM filtered_knn(%s, %s, %s, %s, %s, %s, %s)",
                                (pred, q, args.k, CHOOSER_THRESHOLD, cfg["probe"],
                                 args.probe_size, cfg.get("reuse", False)))
                    return (f"SELECT id, (embedding <=> %s)::float8, NULL::text "
                            f"FROM papers WHERE {pred} "
                            f"ORDER BY embedding <=> %s LIMIT {args.k}", (q, q))

                # Plan kaydi: her (corr, sel) icin ilk sorgunun plani
                for (corr, sel), grp in wl.groupby(["corr", "target_sel"]):
                    sql, params = query_for(grp.index[0])
                    cur.execute("EXPLAIN (FORMAT JSON) " + sql, params)
                    plans.setdefault(strat, {})[f"{corr}|{sel}"] = plan_nodes(cur.fetchone()[0])

                # Isinma: olcumden once ilk 20 cifti bir kez calistir
                for i in range(min(20, len(wl))):
                    try:
                        with conn.transaction():
                            cur.execute(*query_for(i))
                            cur.fetchall()
                    except psycopg.errors.QueryCanceled:
                        pass

                for rep in range(args.reps):
                    for i in range(len(wl)):
                        sql, params = query_for(i)
                        timeout = False
                        try:
                            with conn.transaction():  # SAVEPOINT: timeout tum olcumu bozmasin
                                t0 = time.perf_counter()
                                cur.execute(sql, params)
                                res_rows = cur.fetchall()
                                ms = (time.perf_counter() - t0) * 1000
                        except psycopg.errors.QueryCanceled:
                            res_rows, ms, timeout = [], args.timeout * 1000.0, True
                        if gt_den[i]:
                            good = sum(1 for r in res_rows if r[1] <= gt_thr[i])
                            rec = min(good, gt_den[i]) / gt_den[i]
                        else:
                            rec = 1.0
                        path = res_rows[0][2] if res_rows else None
                        rows.append((strat, int(wl.at[i, "qid"]), wl.at[i, "corr"],
                                     float(wl.at[i, "target_sel"]), rep, ms, len(res_rows),
                                     rec, timeout, path,
                                     [int(r[0]) for r in res_rows],
                                     [float(r[1]) for r in res_rows]))
                    print(f"  tekrar {rep+1}/{args.reps} bitti  ({time.time()-t_strat:.0f} sn)")

    res = pd.DataFrame(rows, columns=["strategy", "qid", "corr", "target_sel", "rep",
                                      "latency_ms", "n_ret", "recall", "timeout", "path",
                                      "ids", "dists"])
    res["ef_search"] = args.ef_search
    res["probe_size"] = args.probe_size
    out = ROOT / "results" / f"pg_{sfx}.parquet"
    plans_path = ROOT / "results" / f"pg_plans_{sfx}.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists():  # calistirilmayan stratejilerin onceki olcumlerini koru
        old = pd.read_parquet(out)
        res = pd.concat([old[~old["strategy"].isin(args.strategies)], res], ignore_index=True)
    if plans_path.exists():
        plans = {**json.loads(plans_path.read_text()), **plans}
    res.to_parquet(out, index=False)
    plans_path.write_text(json.dumps(plans, indent=1))
    res = res[res["strategy"].isin(args.strategies)]  # ozet sadece bu calistirma icin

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
    for name in ("chooser_sel", "chooser", "chooser_reuse"):
        ch = res[res["strategy"] == name]
        if len(ch):
            print(f"\n--- {name}: secilen yol (olcumlerin orani) ---")
            print(pd.crosstab([ch["corr"], ch["target_sel"]], ch["path"], normalize="index")
                    .round(2).to_string())
    print(f"\nTimeout: {int(res['timeout'].sum())} olcum")
    print(f"Sonuclar: {out}")


if __name__ == "__main__":
    main()
