"""Live demo (Week 8): PostgreSQL's default plan vs. filtered_knn on the same query.

    python scripts/demo.py                       three prepared cases from the workload
    python scripts/demo.py --text "graph neural networks for drug discovery" \
                           --where "category = 'cs.LG' AND year >= 2023"
                                                 your own question and filter (needs the
                                                 embedding model; first call loads it)

For every case the same SQL top-10 query is answered three ways:
  PostgreSQL default   SELECT ... WHERE <filter> ORDER BY embedding <=> q LIMIT 10
                       with all indexes and pgvector defaults (what an application gets)
  filtered_knn         db/chooser.sql with probe reuse (our chooser), and the path it took
  exact                the true answer (vector indexes hidden), for recall
and the demo prints rows returned, recall@10, latency and the top titles.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[1]
PG_DSN = os.environ.get("PG_DSN", "host=localhost port=5432 dbname=vectordb user=dbms password=dbms")
N = 1_000_000
CASES = [("pos", 0.01, "filter that matches the query's topic (1%)"),
         ("neg", 0.03, "filter far from the query's topic (3%)"),
         ("none", 0.3, "filter unrelated to the topic (30%)")]


def titles(ids):
    t = pd.read_parquet(ROOT / "data" / f"arxiv_{N}.parquet", columns=["id", "text"],
                        filters=[("id", "in", [int(i) for i in ids])])
    t = t.set_index("id")["text"].str.split(". ", regex=False).str[0].str.slice(0, 90)
    return [t.get(int(i), "?") for i in ids]


def run(cur, sql, params, setup=()):
    with cur.connection.transaction(force_rollback=True):
        for s in setup:
            cur.execute(s)
        cur.execute(sql, params)          # warm
        cur.fetchall()
        t0 = time.perf_counter()
        cur.execute(sql, params)
        rows = cur.fetchall()
        return rows, (time.perf_counter() - t0) * 1000


def show(cur, q, pred, label):
    k = 10
    plain = f"SELECT id, (embedding <=> %s)::float8, NULL FROM papers WHERE {pred} ORDER BY embedding <=> %s LIMIT {k}"
    exact, t_ex = run(cur, plain, (q, q), ["DROP INDEX papers_hnsw_idx", "DROP INDEX papers_ivf_idx"])
    thr = exact[-1][1] + 1e-5 if exact else 0
    dflt, t_d = run(cur, plain, (q, q))
    ch, t_c = run(cur, "SELECT id, dist, path FROM filtered_knn(%s, %s, %s, 0.01, true, 100, true)",
                  (pred, q, k), ["DROP INDEX IF EXISTS papers_ivf_idx"])

    def rec(rows):
        return min(sum(r[1] <= thr for r in rows), len(exact)) / max(len(exact), 1)

    print(f"\n=== {label}\n    WHERE {pred[:110]}{'...' if len(pred) > 110 else ''}")
    print(f"    {'plan':<22}{'rows':>5}{'recall@10':>11}{'ms':>9}   path")
    print(f"    {'PostgreSQL default':<22}{len(dflt):>5}{rec(dflt):>11.2f}{t_d:>9.1f}")
    print(f"    {'filtered_knn':<22}{len(ch):>5}{rec(ch):>11.2f}{t_c:>9.1f}   {ch[0][2] if ch else '-'}")
    print(f"    {'exact (ground truth)':<22}{len(exact):>5}{1.0:>11.2f}{t_ex:>9.1f}")
    print("    top 3 (filtered_knn): " + " | ".join(titles([r[0] for r in ch[:3]])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--where", default=None)
    ap.add_argument("--qid", type=int, default=42)
    ap.add_argument("--n", type=int, default=N)
    args = ap.parse_args()
    globals()["N"] = args.n
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        register_vector(conn)
        cur = conn.cursor()
        cur.execute((ROOT / "db" / "chooser.sql").read_text(encoding="utf-8"))
        if args.text:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            q = m.encode([args.text], normalize_embeddings=True)[0].astype(np.float32)
            show(cur, q, args.where or "TRUE", f'"{args.text}"')
            return
        Q = np.load(ROOT / "data" / f"queries_{N}.npy")
        wl = pd.read_parquet(ROOT / "data" / f"workload_{N}.parquet")
        for corr, sel, label in CASES:
            r = wl[(wl["qid"] == args.qid) & (wl["corr"] == corr) & (wl["target_sel"] == sel)].iloc[0]
            show(cur, Q[args.qid], r["where_sql"], f"query {args.qid}: {label}")


if __name__ == "__main__":
    main()
