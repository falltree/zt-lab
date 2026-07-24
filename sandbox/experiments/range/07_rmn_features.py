"""阶段07: RMN 特征工程 — 震荡市场专属物种

完全独立的特征计算, 不依赖 ComboEventEngine / TrajectoryEngine / bear 模块.

数据源:
  - storage/raw/daily/  OHLCV (open, high, low, close, volume)
  - storage/cs/daily/    33 CS 因子

6 族 22 个候选事件原始特征:
  Family 1 Range Position (4):  rp_20d, rp_60d, rp_120d, bb(CS)
  Family 2 Mean Reversion (4):  z_20d, z_60d, rsi1(CS), cci(CS)
  Family 3 Range Stability (3): adx(CS), range_narrow_60d, range_compress_20d
  Family 4 False Breakout (3):  fb_down_20d, fb_down_60d, fb_up_20d
  Family 5 Volume-Price (4):    vol_ratio_5d, vol_ratio_35d, mavol5_ratio, vol_spike_low
  Family 6 CS Rank (4):         cs_pct_rp_20d, cs_pct_z_20d, cs_pct_rsi1, cs_pct_band_width

前向收益: fwd_ret_{2,3,4,5}d (用 raw close 自算)

输出:
  range_rmn_features_train.parquet  (8 训练段)
  range_rmn_features_oos.parquet    (4 OOS 段)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import multiprocessing as mp
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from engines.cs.cs_ranker import CSRanker

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

WARMUP_DAYS = 200
N_WORKERS = 4
FWD_HORIZONS = [2, 3, 4, 5]


def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "n_days": row["n_days"],
            "split": row["split"],
        })
    return segs


def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_ohlcv(seg_start: date, seg_end: date, warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    warmup_start = seg_start - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, seg_end, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end)
    )
    return df


def load_cs(seg_start: date, seg_end: date, warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    warmup_start = seg_start - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, seg_end, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date"] + FACTOR_COLS)
    df = df.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end)
    )
    return df


def compute_rmn_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 6 族 22 个候选事件原始特征 (全部 polars 表达式, .over('symbol'))"""
    df = df.sort(["symbol", "date"])

    exprs = []

    # === Family 1: Range Position (3 new + bb from CS) ===
    for w in [20, 60, 120]:
        rolling_min = pl.col("close").rolling_min(w).over("symbol")
        rolling_max = pl.col("close").rolling_max(w).over("symbol")
        rp = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
        exprs.append(rp.cast(pl.Float32).alias(f"rp_{w}d"))

    # === Family 2: Mean Reversion (2 new + rsi1, cci from CS) ===
    for w in [20, 60]:
        mean = pl.col("close").rolling_mean(w).over("symbol")
        std = pl.col("close").rolling_std(w).over("symbol")
        z = (pl.col("close") - mean) / (std + 1e-8)
        exprs.append(z.cast(pl.Float32).alias(f"z_{w}d"))

    # === Family 3: Range Stability (2 new + adx from CS) ===
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    exprs.append((pl.col("band_width") / (bw_mean_60 + 1e-8)).cast(pl.Float32).alias("range_narrow_60d"))

    std_20 = pl.col("close").rolling_std(20).over("symbol")
    std_60 = pl.col("close").rolling_std(60).over("symbol")
    exprs.append((std_20 / (std_60 + 1e-8)).cast(pl.Float32).alias("range_compress_20d"))

    # === Family 4: False Breakout (3 new, booleans) ===
    # 修复: rolling_min(w) 包含当日, 不能直接比较. 用 shift(1) 取前一日窗口 (排除当日).
    # fb_down_w: 当日 low 跌破前一日 w 日低点, 但 close 收回前一日 w 日低点之上
    # fb_up_20d: 当日 high 突破前一日 20 日高点, 但 close 跌回前一日 20 日高点之下
    for w in [20, 60]:
        low_min_prev = pl.col("low").rolling_min(w).over("symbol").shift(1)
        broke_down_today = pl.col("low") < low_min_prev
        recovered = pl.col("close") > low_min_prev
        exprs.append((broke_down_today & recovered).cast(pl.Float32).alias(f"fb_down_{w}d"))

    high_max_prev = pl.col("high").rolling_max(20).over("symbol").shift(1)
    broke_up_today = pl.col("high") > high_max_prev
    fell_back = pl.col("close") < high_max_prev
    exprs.append((broke_up_today & fell_back).cast(pl.Float32).alias("fb_up_20d"))

    # === Family 5: Volume-Price (3 continuous + 1 boolean) ===
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("vol_ratio_5d"))
    exprs.append((pl.col("vol") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("vol_ratio_35d"))
    exprs.append((pl.col("mavol5") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("mavol5_ratio"))

    df = df.with_columns(exprs)

    # vol_spike_low: needs rp_20d (computed above)
    df = df.with_columns(
        ((pl.col("vol_ratio_5d") > 2.0) & (pl.col("rp_20d") < 0.3))
        .cast(pl.Float32).alias("vol_spike_low")
    )

    # === Family 6: Cross-Sectional Rank (4 percent ranks) ===
    df = CSRanker.rank(
        df,
        ["rp_20d", "z_20d", "rsi1", "band_width"],
        method="percent",
    )
    df = df.rename({
        "rp_20d_pct": "cs_pct_rp_20d",
        "z_20d_pct": "cs_pct_z_20d",
        "rsi1_pct": "cs_pct_rsi1",
        "band_width_pct": "cs_pct_band_width",
    })

    return df


def compute_fwd_returns(df: pl.DataFrame) -> pl.DataFrame:
    """计算 fwd_ret_{2,3,4,5}d (用 raw close 自算, 不依赖 close_matrix)"""
    df = df.sort(["symbol", "date"])
    exprs = []
    for n in FWD_HORIZONS:
        future_close = pl.col("close").shift(-n).over("symbol")
        fwd = (future_close - pl.col("close")) / (pl.col("close") + 1e-8)
        exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}d"))
    return df.with_columns(exprs)


def process_segment(seg: dict) -> pl.DataFrame:
    """单个段的处理函数 (用于并行 worker)"""
    seg_id = seg["seg_id"]
    seg_start = seg["start"]
    seg_end = seg["end"]
    split = seg["split"]

    print(f"[{seg_id}] 加载 OHLCV + CS ({seg_start} ~ {seg_end})...")
    ohlcv = load_ohlcv(seg_start, seg_end)
    if ohlcv.is_empty():
        print(f"[{seg_id}] 无 OHLCV 数据, 跳过")
        return pl.DataFrame()

    cs = load_cs(seg_start, seg_end)
    if cs.is_empty():
        print(f"[{seg_id}] 无 CS 数据, 跳过")
        return pl.DataFrame()

    print(f"[{seg_id}] OHLCV={len(ohlcv)} CS={len(cs)} rows (含预热)")

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    if df.is_empty():
        print(f"[{seg_id}] join 后为空")
        return pl.DataFrame()

    print(f"[{seg_id}] 计算特征...")
    df = compute_rmn_features(df)
    df = compute_fwd_returns(df)

    df = df.with_columns([
        pl.lit(seg_id).alias("seg_id"),
        pl.lit(split).alias("split"),
    ])

    df = df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )

    print(f"[{seg_id}] 完成: {len(df)} rows, {df['symbol'].n_unique()} symbols, {df['date'].n_unique()} days")
    return df


def main():
    print("=" * 70)
    print(" 阶段07: RMN 特征工程 (6 族 22 事件)")
    print("=" * 70)

    segs = load_segments()
    print(f"段数: {len(segs)}")

    ctx = mp.get_context("spawn")
    with ctx.Pool(N_WORKERS) as pool:
        results = pool.map(process_segment, segs)

    train_parts = []
    oos_parts = []
    for df in results:
        if df.is_empty():
            continue
        split = df["split"][0]
        if split == "train":
            train_parts.append(df)
        else:
            oos_parts.append(df)

    print(f"\n训练段: {len(train_parts)} 个")
    print(f"OOS 段: {len(oos_parts)} 个")

    if train_parts:
        train_df = pl.concat(train_parts, how="diagonal_relaxed")
        train_path = RANGE_DIR / "range_rmn_features_train.parquet"
        train_df.write_parquet(str(train_path))
        print(f"\n训练特征已保存: {train_path}")
        print(f"  行数: {len(train_df)}, 列数: {len(train_df.columns)}")
        print(f"  段: {train_df['seg_id'].unique().to_list()}")
        print(f"  symbols: {train_df['symbol'].n_unique()}")
        del train_df
        gc.collect()

    if oos_parts:
        oos_df = pl.concat(oos_parts, how="diagonal_relaxed")
        oos_path = RANGE_DIR / "range_rmn_features_oos.parquet"
        oos_df.write_parquet(str(oos_path))
        print(f"\nOOS 特征已保存: {oos_path}")
        print(f"  行数: {len(oos_df)}, 列数: {len(oos_df.columns)}")
        print(f"  段: {oos_df['seg_id'].unique().to_list()}")
        print(f"  symbols: {oos_df['symbol'].n_unique()}")
        del oos_df
        gc.collect()

    print("\n" + "=" * 70)
    print(" 阶段07完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
