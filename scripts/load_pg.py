"""Veriyi PostgreSQL'e yukler ve index'leri kurar; build time ve index size'i olcer.

Kullanim:  docker compose up -d
           python scripts/load_pg.py                 (1M kayit)
           python scripts/load_pg.py --n 10000       (hizli deneme)
           python scripts/load_pg.py --skip-ivf      (IVFFlat'i atla)

Girdi:  data/arxiv_<n>.parquet, data/emb_<n>.npy
Cikti:  papers tablosu + index'ler, results/index_build_<n>.json

Index'ler:
  B-tree:   category, year, rand_cat, rand_num   (pre-filter / exact scan icin)
  HNSW:     m=16, ef_construction=64 (pgvector varsayilanlari), vector_cosine_ops
  IVFFlat:  lists = n/1000 (pgvector onerisi, <=1M satir icin), vector_cosine_ops
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import psycopg
import pyarrow.parquet as pq
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent
PG_DSN = os.environ.get(
    "PG_DSN", "host=localhost port=5432 dbname=vectordb user=dbms password=dbms"
)


def timed(cur, label, sql, results):
    print(f"  {label} ...", end="", flush=True)
    t0 = time.time()
    cur.execute(sql)
    sec = time.time() - t0
    results[label] = {"seconds": round(sec, 1)}
    print(f" {sec:.1f} sn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--skip-ivf", action="store_true")
    args = ap.parse_args()

    meta = pq.read_table(
        ROOT / "data" / f"arxiv_{args.n}.parquet",
        columns=["id", "arxiv_id", "category", "year", "rand_cat", "rand_num"],
    ).to_pydict()
    emb = np.load(ROOT / "data" / f"emb_{args.n}.npy", mmap_mode="r")
    n, dim = emb.shape
    assert n == len(meta["id"]), "parquet ve embedding satir sayilari farkli"

    res = {"n": n, "dim": dim}
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        # Cursor, olusturuldugu andaki tip kayitlarini kopyalar: vector tipini
        # gorebilmesi icin register_vector'dan SONRA yeni cursor acilmali.
        cur = conn.cursor()
        cur.execute("SHOW maintenance_work_mem")
        res["maintenance_work_mem"] = cur.fetchone()[0]

        print("1/3 Tablo olusturuluyor ve veri yukleniyor (COPY BINARY)...")
        cur.execute("DROP TABLE IF EXISTS papers")
        cur.execute(
            f"""CREATE TABLE papers (
                id        integer PRIMARY KEY,
                arxiv_id  text NOT NULL,
                category  text NOT NULL,
                year      smallint NOT NULL,
                rand_cat  smallint NOT NULL,
                rand_num  real NOT NULL,
                embedding vector({dim}) NOT NULL)"""
        )
        t0 = time.time()
        with cur.copy(
            "COPY papers (id, arxiv_id, category, year, rand_cat, rand_num, embedding) "
            "FROM STDIN WITH (FORMAT BINARY)"
        ) as cp:
            cp.set_types(["int4", "text", "text", "int2", "int2", "float4", "vector"])
            for i in range(n):
                cp.write_row(
                    (
                        meta["id"][i], meta["arxiv_id"][i], meta["category"][i],
                        meta["year"][i], meta["rand_cat"][i], meta["rand_num"][i],
                        emb[i],
                    )
                )
                if (i + 1) % 100_000 == 0:
                    print(f"    {i+1:,}/{n:,}")
        res["load"] = {"seconds": round(time.time() - t0, 1)}
        cur.execute("ANALYZE papers")
        print(f"    yukleme: {res['load']['seconds']} sn")

        print("2/3 B-tree index'ler...")
        for col in ["category", "year", "rand_cat", "rand_num"]:
            timed(cur, f"btree_{col}", f"CREATE INDEX papers_{col}_idx ON papers ({col})", res)

        print("3/3 Vektor index'leri (HNSW birkac dakika surebilir)...")
        timed(
            cur, "hnsw",
            "CREATE INDEX papers_hnsw_idx ON papers USING hnsw (embedding vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)",
            res,
        )
        if not args.skip_ivf:
            lists = max(1, n // 1000)
            res["ivfflat_lists"] = lists
            timed(
                cur, "ivfflat",
                f"CREATE INDEX papers_ivf_idx ON papers USING ivfflat (embedding vector_cosine_ops) "
                f"WITH (lists = {lists})",
                res,
            )
        cur.execute("ANALYZE papers")

        cur.execute(
            """SELECT c.relname, pg_relation_size(c.oid)
               FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid
               WHERE i.indrelid = 'papers'::regclass"""
        )
        sizes = {name: size for name, size in cur.fetchall()}
        cur.execute("SELECT pg_relation_size('papers'), pg_total_relation_size('papers')")
        heap, total = cur.fetchone()

    res["sizes_mb"] = {k: round(v / 2**20, 1) for k, v in sizes.items()}
    res["sizes_mb"]["heap"] = round(heap / 2**20, 1)
    res["sizes_mb"]["total"] = round(total / 2**20, 1)

    out = ROOT / "results" / f"index_build_{n}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print("\nBoyutlar (MB):")
    for k, v in res["sizes_mb"].items():
        print(f"  {k:<22} {v:>10,.1f}")
    print(f"\nSonuclar: {out}")


if __name__ == "__main__":
    main()
