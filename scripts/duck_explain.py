"""Week 6: why is DuckDB VSS slow on filtered queries? EXPLAIN ANALYZE per cell.

For every (corr, sel) cell, the first --q evaluation queries (qid >= 20) are run
once with DuckDB's JSON profiler on. For each run we record the total latency, the
plan shape and the time and output cardinality of every operator. As a control,
the same query vector is also run WITHOUT the filter (pure top-k), which DuckDB
answers from the HNSW index alone: the gap between the two shows how much of the
filtered latency comes from the index and how much from the rest of the plan.

Usage:  (stop PostgreSQL first: docker compose stop)
        python scripts/duck_explain.py                 (1M, 3 queries per cell)
        python scripts/duck_explain.py --n 10000 --q 2
Input:  data/vec_<n>.duckdb with the HNSW index built by run_duckdb.py
Output: results/duckdb_explain_<n>.json   raw operator profiles
        results/duckdb_explain_<n>.md     per-cell summary used in the paper
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
N_CAL = 20


def nodes(tree):
    """Flatten a DuckDB JSON profile into (name, seconds, cardinality, extra) rows.
    The JSON layout differs between DuckDB versions, so every dict in the tree that
    carries an operator name is taken as a node, whatever the exact key spellings."""
    out = []

    def pick(d, words, kind):
        for k, v in d.items():
            kl = k.lower()
            if any(w in kl for w in words) and isinstance(v, kind) and not isinstance(v, bool):
                return v
        return None

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
            return
        if not isinstance(x, dict):
            return
        name = pick(x, ("operator_name", "operator_type", "name"), str)
        if name is None and isinstance(x.get("type"), str):      # DuckDB 2.x
            name = x["type"]
        if name and ("children" in {k.lower() for k in x} or pick(x, ("timing",), (int, float)) is not None):
            extra = pick(x, ("extra_info",), (str, dict))
            out.append({"op": name.strip(),
                        "sec": float(pick(x, ("operator_timing", "timing"), (int, float)) or 0),
                        "rows": int(pick(x, ("operator_cardinality", "cardinality", "intermediate_rows"),
                                         (int, float)) or 0),
                        "scanned": int(x.get("rows_scanned", 0) or 0),
                        "extra": extra if isinstance(extra, str) else json.dumps(extra)[:300]})
        for v in x.values():
            if isinstance(v, (list, dict)):
                walk(v)

    walk(tree)
    return out


def shape(ops):
    names = " ".join(o["op"].upper() + " " + o["extra"].upper() for o in ops)
    hnsw = "HNSW" in names
    scans = sum(1 for o in ops if "SEQ_SCAN" in o["op"].upper().replace(" ", "_")
                or o["op"].upper().strip() == "TABLE_SCAN")
    if hnsw and scans:
        return "HNSW + full scan join"
    if hnsw:
        return "HNSW only"
    return "scan + top-k (no HNSW)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--q", type=int, default=3, help="evaluation queries per cell")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workload", default="", help="'' or 'year'")
    args = ap.parse_args()

    Q = np.load(ROOT / "data" / f"queries_{args.n}.npy")
    dim = Q.shape[1]
    wl_name = f"workload_{args.workload}_{args.n}" if args.workload else f"workload_{args.n}"
    wl = pd.read_parquet(ROOT / "data" / f"{wl_name}.parquet")
    if (wl["qid"] >= N_CAL).any():          # small test workloads only have calibration queries
        wl = wl[wl["qid"] >= N_CAL]
    wl = (wl.sort_values("qid").groupby(["corr", "target_sel"]).head(args.q)
            .sort_values(["corr", "target_sel", "qid"]).reset_index(drop=True))

    con = duckdb.connect(str(ROOT / "data" / f"vec_{args.n}.duckdb"))
    try:
        con.execute("LOAD vss")
        con.execute("SET hnsw_enable_experimental_persistence = true")
    except duckdb.Error as e:
        print(f"warning: vss not loaded ({e}); only plans without HNSW will appear")
    idx = con.execute("SELECT index_name FROM duckdb_indexes() WHERE table_name = 'papers'").fetchall()
    print(f"DuckDB {duckdb.__version__}; indexes on papers: {[i[0] for i in idx]}")

    prof = Path(tempfile.gettempdir()) / "duck_profile.json"

    def profiled(sql, q):
        con.execute("SET enable_profiling = 'json'")
        con.execute(f"SET profiling_output = '{prof.as_posix()}'")
        t0 = time.perf_counter()
        con.execute(sql, {"q": q}).fetchall()
        ms = (time.perf_counter() - t0) * 1000
        con.execute("SET enable_profiling = 'no_output'")
        con.execute("PRAGMA disable_profiling")
        raw_json = json.loads(prof.read_text(encoding="utf-8"))
        sample = ROOT / "results" / "duckdb_profile_sample.json"
        if not sample.exists():                  # keep one raw profile for inspection
            sample.write_text(json.dumps(raw_json, indent=1), encoding="utf-8")
        return ms, nodes(raw_json)

    dist = f"array_cosine_distance(embedding, $q::FLOAT[{dim}])"
    rows, raw = [], []
    for r in wl.itertuples():
        q = Q[r.qid].tolist()
        filt = f"SELECT id, {dist} AS d FROM papers WHERE {r.where_sql} ORDER BY {dist} LIMIT {args.k}"
        nof = f"SELECT id, {dist} AS d FROM papers ORDER BY {dist} LIMIT {args.k}"
        profiled(filt, q)                       # warm-up
        profiled(nof, q)
        ms, ops = profiled(filt, q)
        ms0, ops0 = profiled(nof, q)
        tot = sum(o["sec"] for o in ops) or 1e-9
        top = sorted(ops, key=lambda o: -o["sec"])[:3]
        rows.append({"corr": r.corr, "sel": r.target_sel, "qid": r.qid, "ms": ms,
                     "ms_nofilter": ms0, "shape": shape(ops), "shape_nofilter": shape(ops0),
                     "top_ops": "; ".join(f"{o['op']} {o['sec'] / tot:.0%} ({o['rows']:,} rows)"
                                          for o in top),
                     "max_rows": max((o["rows"] for o in ops), default=0),
                     "rows_scanned": sum(o.get("scanned", 0) for o in ops),
                     "hnsw_share": sum(o["sec"] for o in ops if "HNSW" in (o["op"] + o["extra"]).upper()) / tot})
        raw.append({"corr": r.corr, "sel": r.target_sel, "qid": int(r.qid), "ops": ops, "ops_nofilter": ops0})
        print(f"{r.corr:>4} {r.target_sel:<6g} q{r.qid}: {ms:8.1f} ms  (no filter {ms0:6.1f} ms)  "
              f"{rows[-1]['shape']}")

    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    sfx = f"{args.workload}_{args.n}" if args.workload else f"{args.n}"
    (ROOT / "results" / f"duckdb_explain_{sfx}.json").write_text(json.dumps(raw, indent=1))
    cell = (df.groupby(["corr", "sel"])
              .agg(ms=("ms", "median"), ms_nofilter=("ms_nofilter", "median"),
                   shape=("shape", lambda x: x.mode().iat[0]),
                   rows_scanned=("rows_scanned", "median"), hnsw_time=("hnsw_share", "median"),
                   top_ops=("top_ops", "first"))
              .reset_index())
    cell["sel"] = (cell["sel"] * 100).map("{:g}%".format)
    md = [f"# DuckDB VSS EXPLAIN ANALYZE (n={args.n}, {args.q} evaluation queries per cell)\n",
          f"Unfiltered top-{args.k} (same vectors): median {df['ms_nofilter'].median():.1f} ms, "
          f"plan: {df['shape_nofilter'].mode().iat[0]}\n",
          cell.to_markdown(index=False, floatfmt=".1f"), "",
          "Plan shapes over all profiled queries: "
          + ", ".join(f"{k}: {v}" for k, v in df["shape"].value_counts().items()), ""]
    (ROOT / "results" / f"duckdb_explain_{sfx}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
