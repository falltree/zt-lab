"""export_direction_training — 按月导出 LightGBM 方向预测训练集

与 replay() 同源 (load_cs_min60_close + add_pattern_features), 但跳过 classify:
  每月: 加载上榜池 symbols → 特征列 → 补前视 ret_10d (扩展窗口跨月) → 写年内 chunk.
输出 (PathGuard):
  storage/cache/direction_train/year={y}/data.parquet
  列: [date, symbol, ret_10d, dir_label] + 当月存在的特征列 (Float32, null→0)
标签: ret_10d>TH→2(up) / <-TH→0(down) / 否则1(flat); 仅保留 ret_10d 非空行.

用法:
  cd /home/falltree/zt-lab && python3 sandbox/experiments/export_direction_training.py [start_yyyymm] [end_yyyymm]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
from collections import defaultdict
from datetime import date, timedelta

import polars as pl

from core.path_guard import PathGuard
from sandbox.experiments import pattern_advisor as pa
from sandbox.experiments.direction_model import canonical_feature_cols, TH

EXPORT_ROOT = PathGuard.get_cache_path() / "direction_train"


def main():
    import sys as _s
    args = _s.argv[1:]
    s_arg = args[0] if len(args) > 0 else "2022-01-01"
    e_arg = args[1] if len(args) > 1 else "2026-08-31"
    def _norm(x):
        x = x.replace("-", "")
        return date(int(x[:4]), int(x[4:6]), int(x[6:8]))
    S, E = _norm(s_arg), _norm(e_arg)

    # 特征列契约 (一次计算, 与训练/推理共用)
    canonical = canonical_feature_cols()
    print(f"canonical feature cols: {len(canonical)}")

    # 交易日按月分组 (复用 replay 逻辑)
    cs_files = pa._list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), pa.CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            for d in pl.read_parquet(f, columns=["date"])["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(d for d in all_dates if d >= S and d <= E)
    if not all_dates:
        print("无交易日"); return
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    universe = pa.build_listed_universe(S, E)
    if universe is None or universe.is_empty():
        print("无上榜池"); return
    if universe["date"].dtype != pl.Date:
        universe = universe.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("date"))

    by_year = {}
    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]
        month_universe = universe.filter((pl.col("date") >= chunk_start) & (pl.col("date") <= chunk_end))
        if month_universe.is_empty():
            continue
        syms = month_universe["symbol"].unique().to_list()
        df = pa.load_cs_min60_close(chunk_start, chunk_end, pa.WARMUP_DAYS, symbols=syms)
        if df.is_empty():
            continue
        df = pa.add_pattern_features(df)
        # 前视 ret_10d: 扩展 ~15 自然日窗口跨月补标签
        ext_end = min(chunk_end + timedelta(days=25), date(2026, 12, 31))
        df = pa._add_forward_returns(df, chunk_start, ext_end)
        df = df.filter((pl.col("date") >= chunk_start) & (pl.col("date") <= chunk_end))
        df = df.filter(pl.col("ret_10d").is_not_null())
        if df.is_empty():
            del df, month_universe; gc.collect(); continue
        df = df.with_columns(
            pl.when(pl.col("ret_10d") > TH).then(pl.lit(2))
            .when(pl.col("ret_10d") < -TH).then(pl.lit(0))
            .otherwise(pl.lit(1)).cast(pl.Int32).alias("dir_label")
        )
        feat_cols = [c for c in canonical if c in df.columns]
        keep = ["date", "symbol", "ret_10d", "dir_label"] + feat_cols
        out = df.select(keep)
        out = out.with_columns(
            [pl.col(c).cast(pl.Float32, strict=False).fill_null(0.0).alias(c) for c in out.columns
             if c not in ("date", "symbol", "ret_10d", "dir_label")]
        )
        by_year.setdefault(yr, []).append(out)
        print(f"[{yr}-{mo:02d}] {df.height:,} labeled rows (features={len(feat_cols)})", flush=True)
        del df, out, month_universe; gc.collect()

    for yr, chunks in sorted(by_year.items()):
        if not chunks:
            continue
        merged = pl.concat(chunks, how="diagonal_relaxed")
        PathGuard.ensure_dir(EXPORT_ROOT / f"year={yr}")
        p = EXPORT_ROOT / f"year={yr}" / "data.parquet"
        PathGuard.write_parquet(merged, p)
        print(f"✓ 写出 year={yr}: {merged.height:,} rows x {merged.width} cols -> {p}", flush=True)
        del merged, chunks; gc.collect()

    print("导出完成.")


if __name__ == "__main__":
    main()