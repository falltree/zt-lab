# zt-lab — ACOS (Alpha Civilization Operating System)

个人小型量化平台 · A personal quantitative research platform for China A-shares:
point-in-time-correct data infrastructure, a Tongdaxin-exact factor engine,
and a training pipeline with strict replay governance.
Built over ~3 months of iterative development.

> **Status:** development paused. The code is published as-is, as a reference
> for the architecture and engineering approach.

## What it does

- **Data layer (`datahub.py`)** — layered market-data pipeline for A-share
  daily and intraday bars: incremental updates, full rebuilds with resume,
  snapshot create/restore, consistency checks and repair. Everything is
  point-in-time disciplined: a factor value for date *T* is computed only
  from data available at *T*.
- **Factor engine** — 33 technical factors (two custom: a multi-window
  money-flow accumulation family and a dual-oscillator momentum family with
  slope-angle derivatives) computed with **Tongdaxin-exact function
  semantics**: recursive `SMA`/`EMA` seeding, `AVEDEV`, `HHV`/`LLV` rolling
  windows and trading-day warmup (250 bars + buffer) are reimplemented
  faithfully rather than approximated with generic rolling functions.
  Kernels are Numba-JIT compiled and computed fully in parallel.
- **Training layer (`trainhub.py`)** — model training and evaluation
  orchestration with replay/audit support: every experiment can be re-run
  against the exact data snapshot it originally used.
- **Console** — a Streamlit UI for data status, factor inspection and
  training results.

## Design principles

1. **No lookahead, ever.** Point-in-time assertions and leakage checks are
   part of the pipeline, not an afterthought.
2. **Reproducibility.** Data snapshots, configuration and code versions are
   recorded per run; any historical result can be replayed bit-for-bit.
3. **Vendor-exact semantics.** If a factor is defined by a Tongdaxin formula,
   it is computed the way Tongdaxin computes it — including the quirks.
4. **Performance on modest hardware.** Polars-based vectorised computation,
   Numba kernels for recursive functions, process-level parallelism sized
   for a single Ryzen laptop.

## Tech stack

Python · Polars · Numba · LightGBM · Streamlit · Parquet

## Layout

| Path | Contents |
|---|---|
| `datahub.py` | Data pipeline: update / rebuild / snapshot / check / repair |
| `trainhub.py` | Training & evaluation orchestration |
| `alpha_engine_v3/` | Current factor engine |
| `core/`, `engines/` | Shared research infrastructure |
| `trainer/`, `scheduler/` | Training jobs and scheduling |
| `web/`, `.streamlit/` | Console UI |
| `tests/` | Test suite |

## License

Personal research project; no license granted for commercial use.
