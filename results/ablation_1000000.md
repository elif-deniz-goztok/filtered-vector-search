# Chooser ablation, offline replay (n=1000000, workload 'main', evaluation queries)

Probe overhead (measured, m=100): 2.14 ms; reuse path latency: 3.48 ms, recall 0.988.  Exact fit: log lat = 0.633 log rows + -2.19; HNSW iterative fit: log lat = 0.297 log(k/local sel) + 0.11

## Decision rules (m = 100)

| rule        |   m |   recall | cells>=0.9   |   p50 ms |   p99 ms |   slowdown |   reuse share |
|:------------|----:|---------:|:-------------|---------:|---------:|-----------:|--------------:|
| selectivity | 100 |    0.936 | 17/19        |     6.41 |      350 |       1.1  |         0     |
| probe       | 100 |    0.966 | 19/19        |     7.56 |      311 |       1.5  |         0     |
| probe+reuse | 100 |    0.98  | 19/19        |     7.53 |      311 |       1.38 |         0.378 |
| cost model  | 100 |    0.937 | 17/19        |     8.24 |      352 |       1.52 |         0.378 |

## Probe size m (probe cost scaled linearly with m)

| rule        |   m |   recall | cells>=0.9   |   p50 ms |   p99 ms |   slowdown |   reuse share |
|:------------|----:|---------:|:-------------|---------:|---------:|-----------:|--------------:|
| probe+reuse |  25 |    0.979 | 19/19        |     6.02 |      310 |      0.983 |         0.237 |
| probe+reuse |  50 |    0.98  | 19/19        |     6.49 |      310 |      1.09  |         0.311 |
| probe+reuse | 100 |    0.98  | 19/19        |     7.53 |      311 |      1.38  |         0.378 |
| probe+reuse | 200 |    0.98  | 19/19        |     9.6  |      313 |      1.91  |         0.43  |
| probe+reuse | 400 |    0.979 | 19/19        |    13.9  |      317 |      2.9   |         0.483 |
| cost model  |  25 |    0.917 | 16/19        |    10.8  |      351 |      1.32  |         0.237 |
| cost model  |  50 |    0.922 | 16/19        |    11.3  |      351 |      1.54  |         0.311 |
| cost model  | 100 |    0.937 | 17/19        |     8.24 |      352 |      1.52  |         0.378 |
| cost model  | 200 |    0.942 | 17/19        |     9.8  |      354 |      2.08  |         0.43  |
| cost model  | 400 |    0.945 | 17/19        |    13.9  |      359 |      3.05  |         0.483 |

## Mean probe hits h100 per cell

|   target_sel |   neg |   none |   pos |
|-------------:|------:|-------:|------:|
|        0.001 |   0   |    0.1 |   5.8 |
|        0.003 |   0   |    0.3 |  15.4 |
|        0.01  |   0   |    1   |  35.3 |
|        0.03  |   0   |    2.9 |  59.2 |
|        0.1   |   0   |    9.9 |  84.8 |
|        0.3   |   0.1 |   29.4 |  95.5 |
|        1     | nan   |  100   | nan   |
