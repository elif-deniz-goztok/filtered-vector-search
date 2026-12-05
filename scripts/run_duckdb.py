"""DuckDB + VSS'te filtreli arama stratejilerini olcer (PostgreSQL ile ayni workload
ve ground truth). PostgreSQL'i bu sirada durdurun: docker compose stop

Kullanim:  python scripts/run_duckdb.py                     (1M, 3 tekrar)
           python scripts/run_duckdb.py --n 10000 --reps 1  (hizli deneme)

Girdi:  data/arxiv_<n>.parquet, data/emb_<n>.npy, data/queries_<n>.npy,
        data/workload_<n>.parquet
Cikti:  data/vec_<n>.duckdb              DuckDB veritabani (ilk calistirmada yuklenir)
        results/duckdb_<n>.parquet       olcumler (run_pg.py ile ayni kolonlar)
        results/duckdb_build_<n>.json    yukleme ve HNSW build suresi, ayarlar
        results/duckdb_plans_<n>.json    strateji x (corr, sel) icin EXPLAIN ciktisi

Stratejiler (ayni SQL: WHERE <filtre> ORDER BY array_cosine_distance LIMIT k):
  duck_exact  HNSW index yokken: filtre + mesafe hesabi + top-k. Kesin sonuc.
  duck_hnsw   HNSW index (VSS, metric=cosine, varsayilan parametreler) kurulduktan
              sonra ayni sorgu; DuckDB'nin planner'i ne secerse. Index'in filtreli
              sorguda kullanilip kullanilmadigi duckdb_plans dosyasinda gorulur.

Recall, run_pg.py ile ayni tie'a dayanikli tanimla hesaplanir.
DuckDB varsayilan olarak tum CPU cekirdeklerini kullanir; PostgreSQL sorgu basina
tek cekirdek (+ paralel worker) kullanir. Kullanilan thread sayisi build dosyasina yazilir.
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent


def load(con, n, dim, info):
    meta = pq.read_table(ROOT / "data" / f"arxiv_{n}.parquet",
                         columns=["id", "category", "year", "rand_cat", "rand_num"])
    emb = np.load(ROOT / "data" / f"emb_{n}.npy", mmap_mode="r")
    print("  embedding'ler Arrow'a aliniyor...")
    flat = pa.array(np.ascontiguousarray(emb).reshape(-1), type=pa.float32())
    vec = pa.FixedSizeListArray.from_arrays(flat, dim)
    # rand_num DOUBLE olarak saklanir: float32 deger double'a birebir cevrilir, boylece
    # workload'daki "rand_num <= x" karsilastirmalari PostgreSQL'dekiyle ayni satirlari secer.
    tbl = pa.table({
        "id": meta.column("id"), "category": meta.column("category"),
        "year": meta.column("year"), "rand_cat": meta.column("rand_cat"),
        "rand_num": meta.column("rand_num").cast(pa.float64()), "embedding": vec,
    })
    del flat, vec
    t0 = time.time()
    con.register("src", tbl)
    con.execute(f"CREATE TABLE papers AS SELECT id, category, year, rand_cat, rand_num, "
                f"embedding::FLOAT[{dim}] AS embedding FROM src").fetchall()
    con.unregister("src")
    info["load_seconds"] = round(time.time() - t0, 1)
    print(f"  yukleme: {info['load_seconds']} sn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--q", type=int, default=None, help="ilk q sorguyu kullan")
    ap.add_argument("--skip-hnsw", action="store_true", help="sadece duck_exact")
    args = ap.parse_args()

    Q = np.load(ROOT / "data" / f"queries_{args.n}.npy")
    dim = Q.shape[1]
    wl = pd.read_parquet(ROOT / "data" / f"workload_{args.n}.parquet")
    if args.q is not None:
        wl = wl[wl["qid"] < args.q]
    wl = wl.reset_index(drop=True)
    gt_den = [min(args.k, len(g)) for g in wl["gt_ids"]]
    gt_thr = [1.0 - float(s[d - 1]) + 1e-5 if d else 0.0
              for s, d in zip(wl["gt_sims"], gt_den)]

    db = ROOT / "data" / f"vec_{args.n}.duckdb"
    con = duckdb.connect(str(db))
    if not args.skip_hnsw:
        con.execute("INSTALL vss; LOAD vss;").fetchall()
        con.execute("SET hnsw_enable_experimental_persistence = true").fetchall()
    info = {"n": args.n, "dim": dim, "duckdb": duckdb.__version__,
            "threads": con.execute("SELECT current_setting('threads')").fetchall()[0][0],
            "memory_limit": con.execute("SELECT current_setting('memory_limit')").fetchall()[0][0]}
    info["vss"] = con.execute("SELECT extension_version FROM duckdb_extensions() "
                              "WHERE extension_name = 'vss' AND loaded").fetchall()
    info["vss"] = info["vss"][0][0] if info["vss"] else None
    print(f"DuckDB {info['duckdb']}, vss {info['vss']}, threads {info['threads']}, "
          f"memory_limit {info['memory_limit']}")

    have = con.execute("SELECT count(*) FROM information_schema.tables "
                       "WHERE table_name = 'papers'").fetchall()[0][0]
    if not have:
        print("1/3 Veri DuckDB'ye yukleniyor (ilk calistirma)...")
        load(con, args.n, dim, info)
    else:
        print("1/3 Tablo zaten var, yukleme atlandi.")
    if not args.skip_hnsw:
        con.execute("DROP INDEX IF EXISTS papers_hnsw_idx").fetchall()

    def sql_for(i):
        return (f"SELECT id, array_cosine_distance(embedding, $q::FLOAT[{dim}]) AS d "
                f"FROM papers WHERE {wl.at[i, 'where_sql']} "
                f"ORDER BY array_cosine_distance(embedding, $q::FLOAT[{dim}]) LIMIT {args.k}")

    rows, plans = [], {}

    def measure(strat):
        print(f"\n== {strat} ==")
        for (corr, sel), grp in wl.groupby(["corr", "target_sel"]):
            i = grp.index[0]
            p = con.execute("EXPLAIN " + sql_for(i), {"q": Q[wl.at[i, "qid"]].tolist()}).fetchall()
            plans.setdefault(strat, {})[f"{corr}|{sel}"] = p[0][1]
        for i in range(min(20, len(wl))):  # isinma
            con.execute(sql_for(i), {"q": Q[wl.at[i, "qid"]].tolist()}).fetchall()
        t_s = time.time()
        for rep in range(args.reps):
            for i in range(len(wl)):
                q = Q[wl.at[i, "qid"]].tolist()
                t0 = time.perf_counter()
                res = con.execute(sql_for(i), {"q": q}).fetchall()
                ms = (time.perf_counter() - t0) * 1000
                good = sum(1 for r in res if r[1] <= gt_thr[i])
                rec = min(good, gt_den[i]) / gt_den[i] if gt_den[i] else 1.0
                rows.append((strat, int(wl.at[i, "qid"]), wl.at[i, "corr"],
                             float(wl.at[i, "target_sel"]), rep, ms, len(res), rec, False,
                             None, [int(r[0]) for r in res], [float(r[1]) for r in res]))
            print(f"  tekrar {rep+1}/{args.reps} bitti  ({time.time()-t_s:.0f} sn)")

    print("2/3 Index yokken olcum (duck_exact)...")
    measure("duck_exact")

    if not args.skip_hnsw:
        print("\n3/3 HNSW index kuruluyor (metric = cosine)...")
        t0 = time.time()
        con.execute("CREATE INDEX papers_hnsw_idx ON papers USING HNSW (embedding) "
                    "WITH (metric = 'cosine')").fetchall()
        info["hnsw_build_seconds"] = round(time.time() - t0, 1)
        print(f"  HNSW build: {info['hnsw_build_seconds']} sn")
        measure("duck_hnsw")

    res = pd.DataFrame(rows, columns=["strategy", "qid", "corr", "target_sel", "rep",
                                      "latency_ms", "n_ret", "recall", "timeout", "path",
                                      "ids", "dists"])
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_parquet(ROOT / "results" / f"duckdb_{args.n}.parquet", index=False)
    (ROOT / "results" / f"duckdb_build_{args.n}.json").write_text(json.dumps(info, indent=2))
    (ROOT / "results" / f"duckdb_plans_{args.n}.json").write_text(json.dumps(plans, indent=1))

    per_q = (res.groupby(["strategy", "corr", "target_sel", "qid"])
                .agg(lat=("latency_ms", "median"), recall=("recall", "mean"),
                     n_ret=("n_ret", "mean")).reset_index())
    summ = (per_q.groupby(["corr", "target_sel", "strategy"])
                 .agg(recall=("recall", "mean"), p50=("lat", "median"), n_ret=("n_ret", "mean")))
    for corr in summ.index.get_level_values(0).unique():
        print(f"\n--- corr = {corr}:  recall@{args.k} / p50 ms / donen sonuc ---")
        t = summ.loc[corr]
        cell = (t["recall"].map("{:.2f}".format) + " / " + t["p50"].map("{:.1f}".format)
                + " / " + t["n_ret"].map("{:.1f}".format))
        print(cell.unstack("strategy").to_string())
    uses = {k: ("hnsw index scan" in v.lower()) for k, v in plans.get("duck_hnsw", {}).items()}
    print(f"\nHNSW index'in kullanildigi filtre hucreleri: {sum(uses.values())}/{len(uses)}")
    print(f"Sonuclar: results/duckdb_{args.n}.parquet, duckdb_build_{args.n}.json, "
          f"duckdb_plans_{args.n}.json")


if __name__ == "__main__":
    main()
