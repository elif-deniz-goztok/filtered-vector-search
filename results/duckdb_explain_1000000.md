# DuckDB VSS EXPLAIN ANALYZE (n=1000000, 3 evaluation queries per cell)

Unfiltered top-10 (same vectors): median 6.7 ms, plan: HNSW + full scan join

| corr   | sel   |     ms |   ms_nofilter | shape                  |   rows_scanned |   hnsw_time | top_ops                                                                             |
|:-------|:------|-------:|--------------:|:-----------------------|---------------:|------------:|:------------------------------------------------------------------------------------|
| neg    | 0.1%  |  798.1 |           7.4 | scan + top-k (no HNSW) |      1737280.0 |         0.0 | TABLE_SCAN 99% (816,086 rows); FILTER 1% (1,000 rows); PROJECTION 0% (1,000 rows)   |
| neg    | 0.3%  |  763.7 |           6.8 | scan + top-k (no HNSW) |      1507904.0 |         0.0 | TABLE_SCAN 99% (637,000 rows); FILTER 1% (3,000 rows); PROJECTION 0% (3,000 rows)   |
| neg    | 1%    |  697.8 |           7.2 | scan + top-k (no HNSW) |      1721472.0 |         0.0 | TABLE_SCAN 98% (728,862 rows); FILTER 2% (10,001 rows); PROJECTION 0% (10,001 rows) |
| neg    | 3%    | 2341.2 |           6.8 | HNSW + full scan join  |            0.0 |         0.5 | TABLE_SCAN 44% (10 rows); HASH_JOIN 41% (10 rows); RESULT_COLLECTOR 6% (0 rows)     |
| neg    | 10%   | 1408.1 |           6.9 | HNSW + full scan join  |            0.0 |         0.4 | HASH_JOIN 52% (10 rows); TABLE_SCAN 38% (10 rows); PROJECTION 5% (10 rows)          |
| neg    | 30%   | 1282.6 |           6.8 | HNSW + full scan join  |            0.0 |         0.3 | HASH_JOIN 58% (10 rows); TABLE_SCAN 34% (10 rows); PROJECTION 4% (10 rows)          |
| none   | 0.1%  |  249.6 |           6.6 | HNSW + full scan join  |       705088.0 |         0.0 | TABLE_SCAN 69% (10 rows); ORDER_BY 15% (10 rows); HASH_JOIN 8% (10 rows)            |
| none   | 0.3%  |  114.7 |           6.7 | HNSW + full scan join  |       721472.0 |         0.0 | TABLE_SCAN 59% (10 rows); ORDER_BY 21% (10 rows); HASH_JOIN 10% (10 rows)           |
| none   | 1%    |   66.3 |           6.7 | HNSW + full scan join  |       737280.0 |         0.0 | TABLE_SCAN 68% (10 rows); ORDER_BY 20% (10 rows); HASH_JOIN 5% (10 rows)            |
| none   | 3%    |   59.9 |           6.2 | HNSW + full scan join  |       614400.0 |         0.1 | TABLE_SCAN 66% (10 rows); ORDER_BY 18% (10 rows); HASH_JOIN 7% (10 rows)            |
| none   | 10%   |  126.9 |           6.5 | HNSW + full scan join  |       721472.0 |         0.0 | TABLE_SCAN 66% (10 rows); ORDER_BY 23% (10 rows); HASH_JOIN 6% (10 rows)            |
| none   | 30%   |  355.6 |           6.7 | HNSW + full scan join  |       524288.0 |         0.1 | TABLE_SCAN 69% (10 rows); ORDER_BY 14% (10 rows); HASH_JOIN 7% (10 rows)            |
| none   | 100%  |    7.5 |           6.3 | HNSW + full scan join  |       614976.0 |         0.0 | TABLE_SCAN 61% (10 rows); ORDER_BY 23% (10 rows); HASH_JOIN 8% (10 rows)            |
| pos    | 0.1%  |   39.5 |           6.7 | HNSW + full scan join  |       705088.0 |         0.0 | TABLE_SCAN 68% (10 rows); ORDER_BY 15% (10 rows); HASH_JOIN 8% (10 rows)            |
| pos    | 0.3%  |   31.3 |           6.5 | HNSW + full scan join  |       753664.0 |         0.0 | TABLE_SCAN 64% (10 rows); ORDER_BY 16% (10 rows); HASH_JOIN 9% (10 rows)            |
| pos    | 1%    |   35.1 |           6.5 | HNSW + full scan join  |       753664.0 |         0.0 | TABLE_SCAN 98% (617,725 rows); FILTER 1% (10,000 rows); PROJECTION 1% (10,000 rows) |
| pos    | 3%    |   47.3 |           6.5 | HNSW + full scan join  |       721472.0 |         0.0 | TABLE_SCAN 96% (787,672 rows); FILTER 3% (30,000 rows); PROJECTION 1% (30,000 rows) |
| pos    | 10%   |  919.1 |           6.5 | HNSW + full scan join  |            0.0 |         0.5 | HASH_JOIN 50% (10 rows); TABLE_SCAN 39% (10 rows); PROJECTION 4% (10 rows)          |
| pos    | 30%   |  929.6 |           6.7 | HNSW + full scan join  |            0.0 |         0.4 | HASH_JOIN 57% (10 rows); TABLE_SCAN 34% (10 rows); PROJECTION 4% (10 rows)          |

Plan shapes over all profiled queries: HNSW + full scan join: 49, scan + top-k (no HNSW): 8
