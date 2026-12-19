"""One command for every table and figure in the paper.

    python scripts/reproduce.py                  regenerate all tables and figures from the
                                                 measurements in results/ (about 2 minutes)
    python scripts/reproduce.py --experiments    rerun the Week 5-8 measurements first
                                                 (needs docker compose up -d; about 2.5 hours)
    python scripts/reproduce.py --experiments --only pg_year sweep_m
    python scripts/reproduce.py --from-scratch   whole pipeline: download, embed, load,
                                                 workloads, all measurements (a day; needs a GPU
                                                 for embedding and ~40 GB of disk)
    python scripts/reproduce.py --list           show the stages

Every stage is an ordinary script call, printed before it runs, so any single
step can also be repeated by hand. The paper is compiled at the end if latexmk is
installed (paper/main.pdf).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable]

SCRATCH = [  # data and index construction (Weeks 1-4)
    ("prepare", [PY + ["scripts/prepare_data.py"]]),
    ("embed", [PY + ["scripts/embed.py"]]),
    ("load_pg", [PY + ["scripts/load_pg.py"]]),
    ("workload", [PY + ["scripts/gen_workload.py"]]),
    ("workload_year", [PY + ["scripts/gen_workload.py", "--filter", "year"]]),
    ("baseline_ivf", [PY + ["scripts/reproduce_baseline.py"]]),
    ("duckdb", [["docker", "compose", "stop"], PY + ["scripts/run_duckdb.py", "--reps", "5"],
                ["docker", "compose", "start"]]),
]
EXPERIMENTS = [  # Weeks 5-8
    ("pg_main", [PY + ["scripts/run_pg.py", "--reps", "5"]]),
    ("pg_year", [PY + ["scripts/run_pg.py", "--workload", "year", "--reps", "5"]]),
    ("sweep_m", [PY + ["scripts/run_pg.py", "--q", "20", "--reps", "3", "--strategies",
                       "chooser_reuse", "--probe-size", str(m), "--tag", f"m{m}"]
                 for m in (25, 50, 100, 200)]),
    ("sweep_ef", [PY + ["scripts/run_pg.py", "--q", "20", "--reps", "3", "--strategies",
                        "hnsw_post", "hnsw_iter", "chooser_reuse", "--ef-search", str(e),
                        "--tag", f"ef{e}"] for e in (40, 100, 200, 400)]),
    ("baseline_hnsw", [PY + ["scripts/reproduce_baseline.py", "--hnsw", "--skip-load"]]),
    ("duckdb_explain", [["docker", "compose", "stop"], PY + ["scripts/duck_explain.py"],
                        ["docker", "compose", "start"]]),
]
FIGURES = [
    ("analyze", [PY + ["scripts/analyze.py"]]),
    ("analyze_year", [PY + ["scripts/analyze.py", "--tag", "year"]]),
    ("stats", [PY + ["scripts/stats.py"]]),
    ("stats_year", [PY + ["scripts/stats.py", "--tag", "year"]]),
    ("ablation", [PY + ["scripts/ablation.py"]]),
    ("ablation_year", [PY + ["scripts/ablation.py", "--tag", "year"]]),
    ("sensitivity", [PY + ["scripts/sensitivity.py"]]),
]
NEEDS = {  # figure stages are skipped (with a note) when their inputs are missing
    "analyze_year": "results/pg_year_1000000.parquet",
    "stats_year": "results/pg_year_1000000.parquet",
    "ablation_year": "results/pg_year_1000000.parquet",
}


def run(stages, only):
    for name, cmds in stages:
        if only and name not in only:
            continue
        need = NEEDS.get(name)
        if need and not (ROOT / need).exists():
            print(f"\n## {name}: skipped, {need} not found")
            continue
        print(f"\n## {name}")
        t0 = time.time()
        for cmd in cmds:
            print("   $ " + " ".join(c if c != sys.executable else "python" for c in cmd), flush=True)
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode:
                sys.exit(f"stage {name} failed (exit {r.returncode}); fix it and rerun with "
                         f"--only {name} (later stages: --only ...)")
        print(f"   ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", action="store_true")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-paper", action="store_true")
    args = ap.parse_args()
    if args.list:
        for title, st in (("from scratch", SCRATCH), ("experiments", EXPERIMENTS), ("figures", FIGURES)):
            print(f"{title}: " + ", ".join(n for n, _ in st))
        return
    if args.from_scratch:
        run(SCRATCH, args.only)
    if args.experiments or args.from_scratch:
        run(EXPERIMENTS, args.only)
    run(FIGURES, args.only if not (args.experiments or args.from_scratch) else None)
    if not args.no_paper and shutil.which("latexmk"):
        print("\n## paper")
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet", "main.tex"],
                       cwd=ROOT / "paper")
        print("   paper/main.pdf")
    elif not args.no_paper:
        print("\n(latexmk not found: compile paper/main.tex with your LaTeX setup or Overleaf)")


if __name__ == "__main__":
    main()
