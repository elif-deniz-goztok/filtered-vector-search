# Filtered Vector Search Inside Relational Engines: Where Hybrid Queries Break

CMP461 DBMS araştırma projesi (P8). PostgreSQL + pgvector ve DuckDB + VSS üzerinde filtreli vektör aramasını filter selectivity ve filter–vector correlation'a göre ölçüyor. Yeni bir index gerektirmeyen, planner'ın selectivity estimate'ini ve küçük bir HNSW probe'unu kullanan bir access path chooser (`filtered_knn`) öneriyor.

**Ana sonuç (1M arXiv abstract'ı, 80 evaluation query × 19 cell):** PostgreSQL'in default planı ortalama recall@10 = 0.40 veriyor. `filtered_knn`, probe sonuçlarını yeniden kullandığında oracle seviyesindeki recall'a ulaşıyor. Güncel sayılar `results/headline_1000000.md` ve `results/stats_1000000.md` dosyalarında.

## Tek komutla yeniden üretim

```bash
python scripts/reproduce.py                 # results/ içindeki ölçümlerden tüm tablo ve figürler (~2 dk)
python scripts/reproduce.py --experiments   # önce Week 5–8 ölçümlerini yeniden koşar (~2.5 saat)
python scripts/reproduce.py --from-scratch  # indirme, embedding, yükleme, workload'lar ve tüm ölçümler
python scripts/reproduce.py --list          # aşamalar
```

Her aşama sıradan bir script çağrısıdır ve çalışmadan önce ekrana yazdırılır. Tek bir adımı elle tekrarlamak için o komutu kopyalaman yeterli. `latexmk` kuruluysa paper en sonda derlenir (`paper/main.pdf`).

## Kurulum

Gerekenler: Docker Desktop (WSL2 backend), Python 3.10+, embedding için GPU (yalnızca `--from-scratch`).

```bash
docker compose up -d                  # PostgreSQL 17 + pgvector 0.8.0
python -m venv .venv
.venv\Scripts\activate                # Windows  (Linux/WSL: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/check_env.py           # versiyonlar -> results/env_versions.txt
```

## Canlı demo

```bash
python scripts/demo.py                # hazır 3 vaka: default plan vs filtered_knn vs exact
python scripts/demo.py --text "graph neural networks for drug discovery" --where "category = 'cs.LG' AND year >= 2023"
```

## Script'ler

| Script | Ne yapar | Çıktı |
| --- | --- | --- |
| `prepare_data.py`, `embed.py` | 1M arXiv abstract'ı, `all-MiniLM-L6-v2` embedding'leri | `data/arxiv_*.parquet`, `data/emb_*.npy` |
| `load_pg.py` | PostgreSQL'e yükleme, B-tree / HNSW / IVFFlat index'leri | `results/index_build_*.json` |
| `gen_workload.py` | category + `rand_num` workload'u (19 cell); `--filter year` ile numeric range workload'u (12 cell) | `data/workload*_*.parquet` |
| `run_pg.py` | Sabit stratejiler, PostgreSQL default plan, chooser varyantları; `--workload`, `--ef-search`, `--probe-size`, `--tag` | `results/pg*_*.parquet` |
| `run_duckdb.py`, `duck_explain.py` | DuckDB exact / VSS HNSW ölçümleri, operator düzeyinde `EXPLAIN ANALYZE` | `results/duckdb*` |
| `reproduce_baseline.py` | ANN-Benchmarks pgvector SIFT1M reproduction (IVFFlat); `--hnsw` ile HNSW `ef_search` sweep'i | `results/baseline_sift1m*.json` |
| `analyze.py`, `stats.py` | Oracle, özet tablolar, bootstrap CI'lar, Wilcoxon testleri, figürler | `results/headline*`, `results/stats*`, `paper/figs/` |
| `ablation.py` | Decision rule'ların offline replay'i (selectivity, probe, probe reuse, latency cost model) | `results/ablation*` |
| `sensitivity.py` | Probe size `m`, `ef_search`, SIFT1M eğrileri | `results/sensitivity_*.md`, `paper/figs/sens.pdf` |
| `demo.py` | Canlı demo | — |

`db/chooser.sql`: `filtered_knn(pred, q, k, sel_threshold, probe, probe_size, reuse)`. Yeni index gerektirmez; `papers` tablosundaki HNSW ve B-tree index'leriyle çalışır.

## Klasör yapısı

```
db/          chooser.sql (filtered_knn), PostgreSQL init
scripts/     veri, deney, analiz, demo
data/        veri seti, workload'lar (git'te değil; --from-scratch üretir)
results/     ölçümler (parquet) ve özetler (md/json)
paper/       ACM sigconf kaynakları: main.tex (final), main_v3.tex (Week 4 progress report)
```
