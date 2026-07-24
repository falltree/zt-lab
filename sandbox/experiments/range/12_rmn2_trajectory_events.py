"""阶段12: RMN v2 轨迹事件生成 — 7 种通用模板自动扫描 33 因子轨迹

不人工定义事件, 用通用模板自动生成 ~346 个候选事件:
  L2 类 (突破/交叉/极端, 142 个):
    - Breakout (66): 因子穿越 120d 滚动 p90/p10 分位
    - Cross (10): 5 对因子金叉/死叉
    - Extreme (66): 因子处于 120d p90/p10 极端区

  L3 类 (临界型, 204 个, 用 L3_ 前缀享受 ComboEventEngine boost):
    - Deceleration (66): 低位 + 仍在下降 + 但减速 (看涨临界)
                       / 高位 + 仍在上升 + 但减速 (看跌临界)
    - Acceleration (66): 低位 + 加速上升 (看涨启动)
                       / 高位 + 加速下降 (看跌启动)
    - Reversal (66): 一阶导符号改变 (从跌转涨 / 从涨转跌)
    - 震荡专属 (6): 区间压缩/漂移/量价同步/BB挤压/价格背离

关键设计:
  - 一阶导 delta = factor.diff().over("symbol")
  - 二阶导 accel = delta - delta.shift(1)
  - 滚动分位用 mean ± z*std 近似 (比 rolling_quantile 快 10x)
  - 所有事件输出为长表 [date, code, event_name, intensity]

输出:
  range_rmn2_events_train.parquet
  range_rmn2_events_oos.parquet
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

CROSS_PAIRS = [
    ("pdi", "mdi"),
    ("qd", "sd"),
    ("k", "d"),
    ("dif", "dea"),
    ("mavol5", "mavol35"),
]

WARMUP_DAYS = 200
N_WORKERS = 4
ROLL_WINDOW = 120

# 滚动分位近似系数 (z-score → percentile)
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282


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


def load_ohlcv(seg_start: date, seg_end: date) -> pl.DataFrame:
    warmup_start = seg_start - timedelta(days=WARMUP_DAYS)
    files = _list_parquet_files(warmup_start, seg_end, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end))
    return df


def load_cs(seg_start: date, seg_end: date) -> pl.DataFrame:
    warmup_start = seg_start - timedelta(days=WARMUP_DAYS)
    files = _list_parquet_files(warmup_start, seg_end, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date"] + FACTOR_COLS)
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end))
    return df


def compute_trajectory_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算轨迹特征: delta, accel, rolling p10/p30/p70/p90, rp_20d"""
    df = df.sort(["symbol", "date"])

    exprs = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)

        # 滚动均值和标准差 (用于分位近似)
        roll_mean = col.rolling_mean(ROLL_WINDOW).over("symbol")
        roll_std = col.rolling_std(ROLL_WINDOW).over("symbol")

        exprs.append(roll_mean.alias(f"_rm_{factor}"))
        exprs.append(roll_std.alias(f"_rs_{factor}"))

        # 分位近似
        exprs.append((roll_mean + Z_P90 * roll_std).alias(f"_p90_{factor}"))
        exprs.append((roll_mean + Z_P70 * roll_std).alias(f"_p70_{factor}"))
        exprs.append((roll_mean + Z_P30 * roll_std).alias(f"_p30_{factor}"))
        exprs.append((roll_mean + Z_P10 * roll_std).alias(f"_p10_{factor}"))

        # 一阶导
        delta = col.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{factor}"))

        # 二阶导
        delta_prev = delta.shift(1).over("symbol")
        accel = delta - delta_prev
        exprs.append(accel.alias(f"_accel_{factor}"))

    # Range position (20d) — 用于震荡专属事件
    rolling_min = pl.col("close").rolling_min(20).over("symbol")
    rolling_max = pl.col("close").rolling_max(20).over("symbol")
    rp_20d = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
    exprs.append(rp_20d.cast(pl.Float32).alias("_rp_20d"))

    # band_width 5d slope — 用于震荡专属事件
    bw_prev = pl.col("band_width").shift(5).over("symbol")
    bw_slope_5d = (pl.col("band_width") - bw_prev) / 5
    exprs.append(bw_slope_5d.cast(pl.Float32).alias("_bw_slope_5d"))

    # vol/mavol5 ratio — 用于震荡专属事件
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("_vol_ratio"))

    df = df.with_columns(exprs)
    return df


def generate_l2_breakout_events(df: pl.DataFrame) -> pl.DataFrame:
    """L2 Breakout: 因子穿越 120d 滚动 p90/p10 分位 (66 events)"""
    fragments = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        prev_col = col.shift(1).over("symbol")
        prev_p90 = p90.shift(1).over("symbol")
        prev_p10 = p10.shift(1).over("symbol")

        # brk_{factor}_p90_up: 前日 < p90 AND 当日 >= p90
        up_active = (prev_col < prev_p90) & (col >= p90) & p90.is_not_null()
        fragments.append(
            df.filter(up_active).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"brk_{factor}_p90_up").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

        # brk_{factor}_p10_dn: 前日 > p10 AND 当日 <= p10
        dn_active = (prev_col > prev_p10) & (col <= p10) & p10.is_not_null()
        fragments.append(
            df.filter(dn_active).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"brk_{factor}_p10_dn").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l2_cross_events(df: pl.DataFrame) -> pl.DataFrame:
    """L2 Cross: 因子 A 上穿/下穿因子 B (10 events)"""
    fragments = []

    for a, b in CROSS_PAIRS:
        if a not in df.columns or b not in df.columns:
            continue
        col_a = pl.col(a)
        col_b = pl.col(b)
        prev_a = col_a.shift(1).over("symbol")
        prev_b = col_b.shift(1).over("symbol")

        # golden cross: 前日 A < B AND 当日 A >= B
        golden = (prev_a < prev_b) & (col_a >= col_b)
        fragments.append(
            df.filter(golden).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"cross_{a}_{b}_golden").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

        # death cross: 前日 A >= B AND 当日 A < B
        death = (prev_a >= prev_b) & (col_a < col_b)
        fragments.append(
            df.filter(death).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"cross_{a}_{b}_death").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l2_extreme_events(df: pl.DataFrame) -> pl.DataFrame:
    """L2 Extreme: 因子处于 120d p90/p10 极端区 (66 events)"""
    fragments = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")

        high_active = (col >= p90) & p90.is_not_null()
        fragments.append(
            df.filter(high_active).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"ext_{factor}_high").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

        low_active = (col <= p10) & p10.is_not_null()
        fragments.append(
            df.filter(low_active).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"ext_{factor}_low").alias("event_name"),
                pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l3_deceleration_events(df: pl.DataFrame) -> pl.DataFrame:
    """L3 Deceleration: 低位+仍在下降+但减速(看涨) / 高位+仍在上升+但减速(看跌) (66 events)"""
    fragments = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")

        # bull deceleration: 低位 + 仍在下降(delta<0) + 但减速(accel>0)
        bull = (col < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
        fragments.append(
            df.filter(bull).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_decel_{factor}_bull").alias("event_name"),
                pl.col(f"_accel_{factor}").cast(pl.Float32).alias("intensity"),
            ])
        )

        # bear deceleration: 高位 + 仍在上升(delta>0) + 但减速(accel<0)
        bear = (col > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
        fragments.append(
            df.filter(bear).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_decel_{factor}_bear").alias("event_name"),
                (-pl.col(f"_accel_{factor}")).cast(pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l3_acceleration_events(df: pl.DataFrame) -> pl.DataFrame:
    """L3 Acceleration: 低位+加速上升(看涨) / 高位+加速下降(看跌) (66 events)"""
    fragments = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")

        # bull acceleration: 低位 + 上升(delta>0) + 加速(accel>0)
        bull = (col < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
        fragments.append(
            df.filter(bull).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_accel_{factor}_bull").alias("event_name"),
                pl.col(f"_accel_{factor}").cast(pl.Float32).alias("intensity"),
            ])
        )

        # bear acceleration: 高位 + 下降(delta<0) + 加速(accel<0)
        bear = (col > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
        fragments.append(
            df.filter(bear).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_accel_{factor}_bear").alias("event_name"),
                (-pl.col(f"_accel_{factor}")).cast(pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l3_reversal_events(df: pl.DataFrame) -> pl.DataFrame:
    """L3 Reversal: 一阶导符号改变 (66 events)"""
    fragments = []

    for factor in FACTOR_COLS:
        delta = pl.col(f"_delta_{factor}")
        delta_prev = delta.shift(1).over("symbol")

        # bull reversal: 前日 delta<0, 今日 delta>0
        bull = (delta_prev < 0) & (delta > 0)
        fragments.append(
            df.filter(bull).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_rev_{factor}_bull").alias("event_name"),
                pl.col(f"_delta_{factor}").cast(pl.Float32).alias("intensity"),
            ])
        )

        # bear reversal: 前日 delta>0, 今日 delta<0
        bear = (delta_prev > 0) & (delta < 0)
        fragments.append(
            df.filter(bear).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit(f"L3_rev_{factor}_bear").alias("event_name"),
                (-pl.col(f"_delta_{factor}")).cast(pl.Float32).alias("intensity"),
            ])
        )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_l3_range_specific_events(df: pl.DataFrame) -> pl.DataFrame:
    """L3 震荡专属临界信号 (6 events)"""
    fragments = []

    # 1. L3_range_compress: band_width 在 60d 15% 分位 AND 5d 收缩率 < 0
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    bw_p15 = bw_mean_60 + Z_P10 * pl.col("band_width").rolling_std(60).over("symbol") * 0.7
    compress = (pl.col("band_width") < bw_p15) & (pl.col("_bw_slope_5d") < 0)
    fragments.append(
        df.filter(compress).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_compress").alias("event_name"),
            (-pl.col("_bw_slope_5d")).cast(pl.Float32).alias("intensity"),
        ])
    )

    # 2. L3_range_drift_up: rp_20d 连续 3 日上升 AND rp_20d < 0.7
    rp = pl.col("_rp_20d")
    rp_prev1 = rp.shift(1).over("symbol")
    rp_prev2 = rp.shift(2).over("symbol")
    drift_up = (rp > rp_prev1) & (rp_prev1 > rp_prev2) & (rp < 0.7)
    fragments.append(
        df.filter(drift_up).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_drift_up").alias("event_name"),
            pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
        ])
    )

    # 3. L3_range_drift_dn: rp_20d 连续 3 日下降 AND rp_20d > 0.3
    drift_dn = (rp < rp_prev1) & (rp_prev1 < rp_prev2) & (rp > 0.3)
    fragments.append(
        df.filter(drift_dn).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_drift_dn").alias("event_name"),
            pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
        ])
    )

    # 4. L3_range_vol_sync: vol/mavol5 从 <0.8 变为 >1.0 AND rp_20d < 0.3
    vr = pl.col("_vol_ratio")
    vr_prev = vr.shift(1).over("symbol")
    vol_sync = (vr_prev < 0.8) & (vr > 1.0) & (rp < 0.3)
    fragments.append(
        df.filter(vol_sync).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_vol_sync").alias("event_name"),
            pl.col("_vol_ratio").cast(pl.Float32).alias("intensity"),
        ])
    )

    # 5. L3_range_bb_squeeze: bb < 0.15 AND band_width 5d 收缩 AND adx < 20
    squeeze = (pl.col("bb") < 0.15) & (pl.col("_bw_slope_5d") < 0) & (pl.col("adx") < 20)
    fragments.append(
        df.filter(squeeze).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_bb_squeeze").alias("event_name"),
            pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
        ])
    )

    # 6. L3_range_price_div: close 创 20 日新低 AND rsi1 > rsi1.shift(3) (价格新低但RSI抬升)
    low_20 = pl.col("close").rolling_min(20).over("symbol")
    rsi_now = pl.col("rsi1")
    rsi_prev3 = pl.col("rsi1").shift(3).over("symbol")
    price_div = (pl.col("close") <= low_20) & (rsi_now > rsi_prev3)
    fragments.append(
        df.filter(price_div).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("L3_range_price_div").alias("event_name"),
            (rsi_now - rsi_prev3).cast(pl.Float32).alias("intensity"),
        ])
    )

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def process_segment(seg: dict) -> pl.DataFrame:
    """单个段: 加载数据 → 计算轨迹 → 生成事件 → 返回长表"""
    seg_id = seg["seg_id"]
    seg_start = seg["start"]
    seg_end = seg["end"]
    split = seg["split"]

    print(f"[{seg_id}] 加载 OHLCV + CS ({seg_start} ~ {seg_end})...")
    ohlcv = load_ohlcv(seg_start, seg_end)
    if ohlcv.is_empty():
        print(f"[{seg_id}] 无 OHLCV, 跳过")
        return pl.DataFrame()

    cs = load_cs(seg_start, seg_end)
    if cs.is_empty():
        print(f"[{seg_id}] 无 CS, 跳过")
        return pl.DataFrame()

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    print(f"[{seg_id}] 计算轨迹特征 (delta/accel/rolling分位)...")
    df = compute_trajectory_features(df)

    print(f"[{seg_id}] 生成事件...")
    generators = [
        ("L2_Breakout", generate_l2_breakout_events),
        ("L2_Cross", generate_l2_cross_events),
        ("L2_Extreme", generate_l2_extreme_events),
        ("L3_Deceleration", generate_l3_deceleration_events),
        ("L3_Acceleration", generate_l3_acceleration_events),
        ("L3_Reversal", generate_l3_reversal_events),
        ("L3_RangeSpecific", generate_l3_range_specific_events),
    ]

    parts = []
    for name, gen in generators:
        ev_df = gen(df)
        if not ev_df.is_empty():
            parts.append(ev_df)
            print(f"  {name}: {len(ev_df)} rows")
        else:
            print(f"  {name}: 0 rows (空!)")

    del df
    gc.collect()

    if not parts:
        return pl.DataFrame()

    events = pl.concat(parts, how="diagonal_relaxed")
    events = events.with_columns([
        pl.lit(seg_id).alias("seg_id"),
        pl.lit(split).alias("split"),
    ])

    # 过滤到段内日期
    events = events.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )

    print(f"[{seg_id}] 完成: {len(events)} events, {events['event_name'].n_unique()} 种")
    return events


def main():
    print("=" * 70)
    print(" 阶段12: RMN v2 轨迹事件生成 (7 模板, ~346 事件)")
    print("=" * 70)

    segs = load_segments()
    print(f"段数: {len(segs)} (train={sum(1 for s in segs if s['split']=='train')}, "
          f"oos={sum(1 for s in segs if s['split']=='oos')})")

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

    schema = {
        "date": pl.Date,
        "code": pl.Utf8,
        "event_name": pl.Utf8,
        "intensity": pl.Float32,
        "seg_id": pl.Utf8,
        "split": pl.Utf8,
    }

    if train_parts:
        train_df = pl.concat(train_parts, how="diagonal_relaxed")
        train_path = RANGE_DIR / "range_rmn2_events_train.parquet"
        train_df.write_parquet(str(train_path))
        print(f"\n训练事件已保存: {train_path}")
        print(f"  行数: {len(train_df):,}")
        print(f"  事件种类: {train_df['event_name'].n_unique()}")
        print(f"  段: {train_df['seg_id'].unique().to_list()}")

        l3_count = train_df.filter(pl.col("event_name").str.starts_with("L3_"))["event_name"].n_unique()
        l2_count = train_df["event_name"].n_unique() - l3_count
        print(f"  L2 事件: {l2_count} 种, L3 事件: {l3_count} 种")

        print(f"\n  每模板事件行数:")
        for prefix, label in [
            ("brk_", "L2_Breakout"),
            ("cross_", "L2_Cross"),
            ("ext_", "L2_Extreme"),
            ("L3_decel_", "L3_Deceleration"),
            ("L3_accel_", "L3_Acceleration"),
            ("L3_rev_", "L3_Reversal"),
            ("L3_range_", "L3_RangeSpecific"),
        ]:
            n = train_df.filter(pl.col("event_name").str.starts_with(prefix)).height
            print(f"    {label:<20} {n:>10,} rows")
        del train_df
        gc.collect()

    if oos_parts:
        oos_df = pl.concat(oos_parts, how="diagonal_relaxed")
        oos_path = RANGE_DIR / "range_rmn2_events_oos.parquet"
        oos_df.write_parquet(str(oos_path))
        print(f"\nOOS 事件已保存: {oos_path}")
        print(f"  行数: {len(oos_df):,}")
        print(f"  事件种类: {oos_df['event_name'].n_unique()}")
        print(f"  段: {oos_df['seg_id'].unique().to_list()}")
        del oos_df
        gc.collect()

    print("\n" + "=" * 70)
    print(" 阶段12完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
