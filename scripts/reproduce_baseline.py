"""Baseline reproduction (Section 4.1): pgvector IVFFlat on SIFT1M, ANN-Benchmarks setup.

Reproduces the published ANN-Benchmarks [2] result for pgvector on
sift-128-euclidean (k = 10). The pgvector curve on
https://ann-benchmarks.com/sift-128-euclidean_10_euclidean.html is IVFFlat; its
highest-recall point is PGVector(lists=4000, probes=100): recall 0.98926, 19.44 QPS.
We build IVFFlat with lists = 4000 and sweep probes in {1, 2, 5, 10, 20, 50, 100}.
Recall is ANN-Benchmarks' "knn" recall: a returned point counts if its distance
is <= the distance of the true 10th neighbor + 1e-3.

Steps:
  1. download sift-128-euclidean.hdf5 (~500 MB) from ann-benchmarks.com into data/raw/
  2. load the 1,000,000 train vectors into table sift (vector(128)) with COPY BINARY
  3. build the IVFFlat index (vector_l2_ops, lists=4000) and time it
  4. for every probes value, run the 10,000 test queries one by one, compute recall@10
     and single-client QPS
  5. write results/baseline_sift1m.json and paper/baseline_values.tex

Week 5 extension (--hnsw): the same SIFT1M table with an HNSW index at the
parameters of our main experiments (m = 16, ef_construction = 64) and an
ef_search sweep. ANN-Benchmarks does not publish a pgvector HNSW curve, so this
is a calibration of our HNSW setting, not a reproduction. Writes
results/baseline_sift1m_hnsw.json.

Usage (PostgreSQL from docker-compose.yml must be running):
    pip install h5py
    python scripts/reproduce_baseline.py
    python scripts/reproduce_baseline.py --hnsw --skip-load     (table already loaded)
(defaults: --lists 4000 --published-probes 100 --published-recall 0.98926)
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[1]
URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"
DSN = "host=localhost port=5432 dbname=vectordb user=dbms password=dbms"
PROBES_GRID = [1, 2, 5, 10, 20, 50, 100]
K = 10
EPS = 1e-3


def download(path):
    """ann-benchmarks.com answers 403 to Python's default User-Agent, so send a browser one.
    If the download still fails, save the file from a browser into data/raw/ and rerun."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    for url in (URL.replace("http://", "https://"), URL):
        print(f"downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / 2**20:.0f} / {total / 2**20:.0f} MB", end="")
            print()
            tmp.replace(path)
            return
        except Exception as e:          # try the next URL
            print(f"  failed: {e}")
    raise SystemExit(f"Download failed. Open {URL} in a browser, save it as {path} and rerun.")


def ab_recall(ret_dists, true_dists):
    """ANN-Benchmarks knn recall for one query."""
    thr = true_dists[K - 1] + EPS
    return sum(d <= thr for d in ret_dists[:K]) / K


EF_GRID = [10, 20, 40, 80, 120, 200, 400, 800]


def hnsw_sweep(con, test, gt_dist, info):
    """HNSW (m=16, ef_construction=64, as in load_pg.py) on SIFT1M, ef_search sweep."""
    info.update(index="hnsw", m=16, ef_construction=64)
    con.execute("SET maintenance_work_mem = '3GB'")
    con.execute("DROP INDEX IF EXISTS sift_ivf")
    con.execute("DROP INDEX IF EXISTS sift_hnsw")
    print("building HNSW (m=16, ef_construction=64) ...")
    t0 = time.time()
    con.execute("CREATE INDEX sift_hnsw ON sift USING hnsw (embedding vector_l2_ops) "
                "WITH (m = 16, ef_construction = 64)")
    info["build_seconds"] = round(time.time() - t0, 1)
    print(f"  build: {info['build_seconds']} s")
    con.execute("VACUUM ANALYZE sift")
    info["index_mb"] = round(con.execute(
        "SELECT pg_relation_size('sift_hnsw')").fetchone()[0] / 2**20, 1)
    con.execute("SET enable_seqscan = off")
    sql = f"SELECT embedding <-> %s AS d FROM sift ORDER BY embedding <-> %s LIMIT {K}"
    runs = []
    for ef in EF_GRID:
        con.execute(f"SET hnsw.ef_search = {ef}")
        for q in test[:100]:
            con.execute(sql, (q, q)).fetchall()
        rec, t0 = [], time.perf_counter()
        for q, gd in zip(test, gt_dist):
            d = [r[0] for r in con.execute(sql, (q, q)).fetchall()]
            rec.append(ab_recall(d, gd))
        el = time.perf_counter() - t0
        runs.append({"ef_search": ef, "recall": round(float(np.mean(rec)), 4),
                     "qps": round(len(test) / el, 1)})
        print(runs[-1], flush=True)
    info["runs"] = runs
    con.execute("DROP INDEX sift_hnsw")      # free 0.5 GB; the table stays for reruns
    (ROOT / "results/baseline_sift1m_hnsw.json").write_text(json.dumps(info, indent=2))
    print("written: results/baseline_sift1m_hnsw.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", type=int, default=4000)
    ap.add_argument("--queries", type=int, default=10_000)
    ap.add_argument("--published-recall", type=float, default=0.98926,
                    help="ANN-Benchmarks pgvector recall at --published-probes")
    ap.add_argument("--published-qps", type=float, default=19.44)
    ap.add_argument("--published-probes", type=int, default=100)
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--hnsw", action="store_true", help="HNSW ef_search sweep instead of IVFFlat")
    args = ap.parse_args()

    h5 = ROOT / "data/raw/sift-128-euclidean.hdf5"
    download(h5)
    with h5py.File(h5, "r") as f:
        train = np.asarray(f["train"], dtype=np.float32)
        test = np.asarray(f["test"], dtype=np.float32)[: args.queries]
        gt_dist = np.asarray(f["distances"])[: args.queries]
    print(f"train {train.shape}, test {test.shape}")

    info = {"dataset": "sift-128-euclidean", "n": len(train), "queries": len(test),
            "index": "ivfflat", "lists": args.lists, "k": K}
    with psycopg.connect(DSN, autocommit=True) as con:
        con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(con)
        info["pgvector"] = con.execute(
            "SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        info["postgres"] = con.execute("SHOW server_version").fetchone()[0]
        have = con.execute("SELECT to_regclass('sift') IS NOT NULL").fetchone()[0]
        if args.skip_load and not have:
            print("table sift not found: loading it despite --skip-load")
        if not args.skip_load or not have:
            con.execute("DROP TABLE IF EXISTS sift")
            con.execute("CREATE TABLE sift (id int PRIMARY KEY, embedding vector(128))")
            t0 = time.time()
            with con.cursor().copy("COPY sift (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int4", "vector"])
                for i, v in enumerate(train):
                    cp.write_row((i, v))
            info["load_seconds"] = round(time.time() - t0, 1)
        if args.hnsw:
            return hnsw_sweep(con, test, gt_dist, info)
        # IVFFlat with 4000 lists needs ~3.2 GB for k-means: give it 4 GB, single process
        con.execute("SET maintenance_work_mem = '4GB'")
        con.execute("SET max_parallel_maintenance_workers = 0")
        con.execute("DROP INDEX IF EXISTS sift_ivf")
        print(f"building IVFFlat (lists={args.lists}) ...")
        t0 = time.time()
        con.execute(f"CREATE INDEX sift_ivf ON sift USING ivfflat (embedding vector_l2_ops) "
                    f"WITH (lists = {args.lists})")
        info["build_seconds"] = round(time.time() - t0, 1)
        print(f"  build: {info['build_seconds']} s")
        con.execute("VACUUM ANALYZE sift")
        info["index_mb"] = round(con.execute(
            "SELECT pg_relation_size('sift_ivf')").fetchone()[0] / 2**20, 1)

        con.execute("SET enable_seqscan = off")     # force the index, as ANN-Benchmarks does
        sql = f"SELECT embedding <-> %s AS d FROM sift ORDER BY embedding <-> %s LIMIT {K}"
        runs = []
        for pr in PROBES_GRID:
            con.execute(f"SET ivfflat.probes = {pr}")
            for q in test[:100]:                       # warm-up
                con.execute(sql, (q, q)).fetchall()
            rec, t0 = [], time.perf_counter()
            for q, gd in zip(test, gt_dist):
                d = [r[0] for r in con.execute(sql, (q, q)).fetchall()]
                rec.append(ab_recall(d, gd))
            el = time.perf_counter() - t0
            runs.append({"probes": pr, "recall": round(float(np.mean(rec)), 4),
                         "qps": round(len(test) / el, 1)})
            print(runs[-1], flush=True)
    info["runs"] = runs

    ours = next(r for r in runs if r["probes"] == args.published_probes)
    dev = (ours["recall"] - args.published_recall) / args.published_recall
    info["published"] = {"probes": args.published_probes, "recall": args.published_recall,
                         "qps": args.published_qps, "measured": ours["recall"],
                         "deviation_pct": round(100 * dev, 2)}
    print(f"\nrecall@10 at probes={args.published_probes}: published {args.published_recall:.4f}, "
          f"measured {ours['recall']:.4f}, deviation {100 * dev:+.2f}%")

    (ROOT / "results/baseline_sift1m.json").write_text(json.dumps(info, indent=2))
    pub = info["published"]
    tex = [
        "% generated by scripts/reproduce_baseline.py -- do not edit by hand",
        f"\\newcommand{{\\blProbes}}{{{args.published_probes}}}",
        f"\\newcommand{{\\blLists}}{{{args.lists}}}",
        f"\\newcommand{{\\blRecall}}{{{ours['recall']:.4f}}}",
        f"\\newcommand{{\\blQps}}{{{ours['qps']:,.0f}}}",
        f"\\newcommand{{\\blPublished}}{{{pub['recall']:.4f}}}",
        "\\newcommand{\\blDev}{" + f"{pub['deviation_pct']:+.2f}".replace("-", "$-$") + "\\%}",
        f"\\newcommand{{\\blBuild}}{{{info.get('build_seconds', float('nan')):.0f}}}",
        f"\\newcommand{{\\blIndexMB}}{{{info['index_mb']:,.0f}}}",
        "\\newcommand{\\blRecallRange}{" + f"{runs[0]['recall']:.3f}--{runs[-1]['recall']:.3f}" + "}",
        "\\newcommand{\\blVerdict}{" + (
            "within the 10\\% target" if abs(pub["deviation_pct"]) <= 10 else
            "outside the 10\\% target; see the explanation below") + "}",
        "\\newcommand{\\blDone}{1}",
    ]
    (ROOT / "paper/baseline_values.tex").write_text("\n".join(tex) + "\n")
    print("written: results/baseline_sift1m.json, paper/baseline_values.tex")


if __name__ == "__main__":
    main()
