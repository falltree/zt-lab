"""阶段01: 轨迹特征计算 (V2 输入) — 震荡段

对每个训练段独立计算:
  1. 因子轨迹: TrajectoryEngine.compute() → slope/curv/vol/pos (窗口 3/5/10d)
  2. 股价轨迹: close 的 slope/curv/vol/pos (窗口 3/5d)
  3. 前向收益: fwd_ret_{2,3,4,5}d

关键差异 vs bear/10:
  - 按段加载 (load_cs_for_segment), 不按年
  - FWD_HORIZONS = [2, 3, 4, 5] (新增 T+5)
  - 训练段 10 个, 合并为统一 parquet

输出: range_traj_features_train.parquet
  [date, code, trj_*(~460), trj_price_*(8), fwd_ret_{2,3,4,5}d]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

PRICE_WINDOWS = [3, 5]
FWD_HORIZONS = [2, 3, 4, 5]
WARMUP_DAYS = 60


def load_segments(split: str = "train") -> list:
    """加载段定义, 返回 [(seg_id, start, end, n_days), ...]"""
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    seg_df = seg_df.filter(pl.col("split") == split)
    segs = []
    for row in seg_df.iter_rows(named=True):
        seg_id = row["seg_id"]
        start = date.fromisoformat(row["start"])
        end = date.fromisoformat(row["end"])
        segs.append((seg_id, start, end, row["n_days"]))
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_cs_for_segment(seg_start: date, seg_end: date, close_df: pl.DataFrame,
                        warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载段CS数据 + 前warmup_days天预热, join close"""
    warmup_start = seg_start - timedelta(days=warmup_days)

    files = []
    cur_y, cur_m = warmup_start.year, warmup_start.month
    while (cur_y, cur_m) <= (seg_end.year, seg_end.month):
        f = CS_DAILY_DIR / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1

    if not files:
        return pl.DataFrame()

    cols = ["symbol", "date"] + FACTOR_COLS
    cs = pl.read_parquet(files, columns=cols)
    cs = cs.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end)
    )
    cs = cs.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    return cs


def compute_price_trajectories(cs_df: pl.DataFrame) -> pl.DataFrame:
    """股价轨迹 (复用 bear/10 公式)"""
    df = cs_df.sort(["symbol", "date"])
    exprs = []
    feature_names = []

    for window in PRICE_WINDOWS:
        col = pl.col("close")

        slope = (col - col.shift(window).over("symbol")) / window
        name = f"trj_price_slope_{window}d"
        feature_names.append(name)
        exprs.append(slope.cast(pl.Float32).alias(name))

        slope_prev = (col.shift(1) - col.shift(window + 1).over("symbol")) / window
        curvature = (slope - slope_prev) * 10
        name = f"trj_price_curv_{window}d"
        feature_names.append(name)
        exprs.append(curvature.cast(pl.Float32).alias(name))

        vol = col.rolling_std(window).over("symbol")
        name = f"trj_price_vol_{window}d"
        feature_names.append(name)
        exprs.append(vol.cast(pl.Float32).alias(name))

        n_min = col.rolling_min(window).over("symbol")
        n_max = col.rolling_max(window).over("symbol")
        position = (col - n_min) / (n_max - n_min + 1e-8)
        name = f"trj_price_pos_{window}d"
        feature_names.append(name)
        exprs.append(position.cast(pl.Float32).alias(name))

    result = df.with_columns(exprs)
    result = result.select(["date", "symbol"] + feature_names)
    result = result.rename({"symbol": "code"})
    return result


def compute_forward_returns(cs_df: pl.DataFrame) -> pl.DataFrame:
    """前向收益 T+2/T+3/T+4/T+5"""
    df = cs_df.sort(["symbol", "date"])
    exprs = []
    for n in FWD_HORIZONS:
        exprs.append(
            (pl.col("close").shift(-n).over("symbol") / pl.col("close") - 1).alias(f"fwd_ret_{n}d")
        )
    return df.with_columns(exprs).select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in FWD_HORIZONS]
    )


def process_segment(seg_id: str, seg_start: date, seg_end: date,
                    close_df: pl.DataFrame) -> pl.DataFrame:
    """处理单个段: CS → 因子轨迹 + 股价轨迹 + 前向收益"""
    print(f"\n  === {seg_id} ({seg_start} ~ {seg_end}) ===")
    print(f"  加载 CS (含 {WARMUP_DAYS}d 预热)...")
    cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
    if cs_df.is_empty():
        print(f"  无CS数据")
        return pl.DataFrame()
    print(f"  CS(含预热): {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    cs_df = cs_df.sort(["symbol", "date"])

    print(f"  计算因子轨迹 (TrajectoryEngine)...")
    factor_traj = TrajectoryEngine.compute(cs_df)
    print(f"    因子轨迹: {len(factor_traj)} 行, {len(factor_traj.columns)-2} 特征")

    print(f"  计算股价轨迹...")
    price_traj = compute_price_trajectories(cs_df)
    print(f"    股价轨迹: {len(price_traj)} 行, {len(price_traj.columns)-2} 特征")

    print(f"  计算前向收益 T+{FWD_HORIZONS}...")
    fwd_ret = compute_forward_returns(cs_df)
    print(f"    前向收益: {len(fwd_ret)} 行")

    print(f"  合并...")
    result = factor_traj.join(price_traj, on=["date", "code"], how="left")
    result = result.join(
        fwd_ret.rename({"symbol": "code"}),
        on=["date", "code"], how="left",
    )

    # 过滤到段内日期 (轨迹已含预热信息)
    result = result.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    # 保留有完整 T+5 的行
    result = result.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  段内最终: {len(result)} 行, {len(result.columns)} 列")

    del cs_df, factor_traj, price_traj, fwd_ret
    gc.collect()
    return result


def main():
    print("=" * 70)
    print(" 阶段01: 轨迹特征计算 (震荡训练段, V2 输入)")
    print("=" * 70)

    train_segs = load_segments("train")
    print(f"训练段: {len(train_segs)} 个")
    for seg_id, s, e, n in train_segs:
        print(f"  {seg_id}: {s} ~ {e} ({n}天)")

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    parts = []
    for seg_id, seg_start, seg_end, n_days in train_segs:
        df = process_segment(seg_id, seg_start, seg_end, close_df)
        if not df.is_empty():
            parts.append(df)
        gc.collect()

    if not parts:
        print("无数据!")
        return

    result = pl.concat(parts, how="diagonal_relaxed")
    del parts
    gc.collect()

    trj_cols = [c for c in result.columns if c.startswith("trj_")]
    price_cols = [c for c in trj_cols if c.startswith("trj_price_")]
    factor_cols = [c for c in trj_cols if not c.startswith("trj_price_")]
    fwd_cols = [c for c in result.columns if c.startswith("fwd_ret_")]

    print(f"\n{'='*70}")
    print(f" 轨迹特征汇总")
    print(f"{'='*70}")
    print(f"  总行数: {len(result):,}")
    print(f"  总列数: {len(result.columns)}")
    print(f"  因子轨迹特征: {len(factor_cols)}")
    print(f"  股价轨迹特征: {len(price_cols)}")
    print(f"  前向收益列: {len(fwd_cols)} ({fwd_cols})")
    print(f"  日期范围: {result['date'].min()} ~ {result['date'].max()}")
    print(f"  股票数: {result['code'].n_unique()}")

    output_path = RANGE_DIR / "range_traj_features_train.parquet"
    result.write_parquet(str(output_path))
    print(f"\n已保存: {output_path}")


if __name__ == "__main__":
    main()
