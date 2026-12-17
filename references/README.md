# Verified Technical References (`./references/`)

This directory stores verified documentation, dependency inventories, and technical references for **Drift Watchdog**.

## Contents

- [`stack_inventory.md`](stack_inventory.md) — Verified package versions (`requirements.txt`), CI/CD gates (`.github/workflows/ci.yml`), and environment/tooling audit.
- Existing project studies in [`../docs/`](../docs/):
  - [`../docs/threshold_study.md`](../docs/threshold_study.md) — Phase 5 offline threshold tuning across 480 stable windows and 11 shift scenarios.
  - [`../docs/load_test.md`](../docs/load_test.md) — Phase 10 latency benchmarks across `background`, `sync`, and `off` logging modes.
