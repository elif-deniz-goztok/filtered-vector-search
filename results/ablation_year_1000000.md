# Chooser ablation, offline replay (n=1000000, workload 'year', evaluation queries)

Probe overhead (measured, m=100): 2.37 ms; reuse path latency: 4.88 ms, recall 0.973.  Exact fit: log lat = 0.730 log rows + -3.08; HNSW iterative fit: log lat = 0.299 log(k/local sel) + 0.48

## Decision rules (m = 100)

| rule        |   m |   recall | cells>=0.9   |   p50 ms |   p99 ms |   slowdown |   reuse share |
|:------------|----:|---------:|:-------------|---------:|---------:|-----------:|--------------:|
| selectivity | 100 |    0.931 | 8/12         |     7.56 |     94.7 |      0.854 |         0     |
| probe       | 100 |    0.949 | 11/12        |     9.98 |    311   |      1.25  |         0     |
| probe+reuse | 100 |    0.961 | 11/12        |     9.98 |    311   |      1.23  |         0.273 |
| cost model  | 100 |    0.926 | 8/12         |    12.1  |     97.1 |      1.38  |         0.273 |

## Probe size m (probe cost scaled linearly with m)

| rule        |   m |   recall | cells>=0.9   |   p50 ms |   p99 ms |   slowdown |   reuse share |
|:------------|----:|---------:|:-------------|---------:|---------:|-----------:|--------------:|
| probe+reuse |  25 |    0.967 | 12/12        |     8.53 |    356   |       1.2  |        0.0906 |
| probe+reuse |  50 |    0.963 | 12/12        |     8.91 |    351   |       1.15 |        0.18   |
| probe+reuse | 100 |    0.961 | 11/12        |     9.98 |    311   |       1.23 |        0.273  |
| probe+reuse | 200 |    0.964 | 12/12        |    12.3  |    303   |       1.63 |        0.355  |
| probe+reuse | 400 |    0.963 | 12/12        |    19.5  |    159   |       2.52 |        0.453  |
| cost model  |  25 |    0.916 | 7/12         |    10.4  |     95.3 |       1.05 |        0.0906 |
| cost model  |  50 |    0.921 | 8/12         |    11    |     95.9 |       1.15 |        0.18   |
| cost model  | 100 |    0.926 | 8/12         |    12.1  |     97.1 |       1.38 |        0.273  |
| cost model  | 200 |    0.946 | 11/12        |    12.3  |     99.5 |       1.65 |        0.355  |
| cost model  | 400 |    0.953 | 11/12        |    19.5  |    104   |       2.47 |        0.453  |

## Mean probe hits h100 per cell

|   target_sel |   neg |   pos |
|-------------:|------:|------:|
|        0.001 |   0.1 |   0.1 |
|        0.003 |   0.3 |   0.4 |
|        0.01  |   0.9 |   1.3 |
|        0.03  |   3.1 |   4.1 |
|        0.1   |  11.5 |  13.4 |
|        0.3   |  36.8 |  38.2 |
