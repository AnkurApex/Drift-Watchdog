# Load Test Results (`POST /predict`)

Locust load benchmarks comparing all three `PREDICTION_LOGGING_MODE` configurations on the FastAPI serving container (`drift-watchdog-api`, single Uvicorn worker, `OMP_NUM_THREADS=1`).

## Machine & Stack Specs

- **CPU:** 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz (6 cores / 12 logical processors)
- **Host RAM:** 7.73 GB
- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`)
- **Docker Desktop Engine:** 12 CPUs allocated, 3.69 GiB (`3,960,684,544` bytes) RAM
- **Database:** PostgreSQL 16 (`postgres:16-alpine`) via SQLAlchemy `QueuePool` (`pool_size=10`, `max_overflow=20`)

## Methodology

- **Load generator:** Locust `2.48.0` ([`benchmarks/locustfile.py`](../benchmarks/locustfile.py), orchestrated by [`benchmarks/run_load_test.py`](../benchmarks/run_load_test.py))
- **Traffic profile:** 10 concurrent `HttpUser`s, spawn rate `5 users/s`, `30s` run duration per mode after a `20`-request warmup (`monitor` stopped during the benchmark to avoid background drift-job contention)
- **Payloads:** Sampled sequentially from the held-out `stream_pool.csv` 22-feature schema with a fresh UUID `request_id` on every request so `sync` and `background` perform real PostgreSQL `INSERT` writes rather than `ON CONFLICT DO NOTHING` no-ops

## Results Summary

| `PREDICTION_LOGGING_MODE` | Requests | Failures | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sync` (inline DB write) | 3,050 | 0 (0.00%) | 105.93 | 92.5 | 89 | 140 | 200 |
| `background` (`BackgroundTasks`) | 2,928 | 0 (0.00%) | 101.68 | 96.4 | 93 | 140 | 190 |
| `off` (inference only) | 3,468 | 0 (0.00%) | 119.79 | 81.6 | 79 | 120 | 160 |

## Observations

1. **Zero failures across all modes:** All `9,446` benchmark requests succeeded (`0.00%` error rate).
2. **DB logging overhead (`~14–18%` RPS cost):** Disabling PostgreSQL writes (`off`) raises throughput from `~102–106 req/s` to `119.79 req/s` and lowers median latency from `89–93 ms` to `79 ms` (`p99` drops from `190–200 ms` to `160 ms`).
3. **`sync` vs `background` on a single worker:** Under sustained `10`-user saturation against a single Uvicorn process sharing CPU with PostgreSQL, FastAPI `BackgroundTasks` still consumes the same worker's threadpool and DB pool right after flushing the response, yielding nearly identical sustained throughput (`101.7` vs `105.9 req/s`) and slightly tighter `p99` (`190 ms` vs `200 ms`). Its main advantage over `sync` is isolating individual request tail latency from transient DB stalls rather than increasing sustained single-process throughput.

## Raw Locust CSV Artifacts

- `sync`: [`sync_stats.csv`](load_test/sync_stats.csv), [`sync_stats_history.csv`](load_test/sync_stats_history.csv)
- `background`: [`background_stats.csv`](load_test/background_stats.csv), [`background_stats_history.csv`](load_test/background_stats_history.csv)
- `off`: [`off_stats.csv`](load_test/off_stats.csv), [`off_stats_history.csv`](load_test/off_stats_history.csv)

