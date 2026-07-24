"""分析 7-6 时 33 因子状态在逆势上涨股 vs 大幅下跌股的区分性

目标:
  - 对每只股票, 在 7-6 日计算所有因子的状态
  - 对比上涨股 vs 下跌股的状态命中率
  - 找出上涨股命中率显著高于下跌股的状态 (区分性信号)
  - 找出上涨股有但下跌股基本没有的特征

因子状态定义:
  extreme_low:   因子 <= rolling p10 (Z=-1.282)
  extreme_high:  因子 >= rolling p90 (Z=+1.282)
  break_up_p30:  因子上穿 p30 (prev < p30, curr >= p30)
  break_dn_p70:  因子下穿 p70 (prev > p70, curr <= p70)
  trend_up:      因子日diff > 0
  trend_dn:      因子日diff < 0

价格特征:
  bear_align:    close < ma20 < ma60
  bull_align:    close > ma5 > ma20 > ma60
  rp_5d:         close / close.shift(5) - 1
  rp_20d:        close / close.shift(20) - 1
  volume_dryup:  volume < volume.rolling_mean(20) * 0.5
  volume_surge:  volume > volume.rolling_mean(20) * 2.0
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_cs_and_ohlcv(start_date, end_date, warmup_days=200):
    warmup_start = start_date - timedelta(days=warmup_days)
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    return df


def add_features(df):
    """计算 rolling 分位 + 价格特征"""
    exprs = []
    for factor in ALL_FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_p30_{factor}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_p70_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{factor}"),
        ])
    df = df.with_columns(exprs)

    # 价格特征
    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        pl.col("volume").rolling_mean(20).over("symbol").alias("_vol_ma20"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])
    # bear_align / bull_align
    df = df.with_columns(
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align")
    )
    df = df.with_columns(
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align")
    )
    # 量能特征
    df = df.with_columns(
        ((pl.col("volume") < pl.col("_vol_ma20") * 0.5) & pl.col("_vol_ma20").is_not_null()).alias("_vol_dryup")
    )
    df = df.with_columns(
        ((pl.col("volume") > pl.col("_vol_ma20") * 2.0) & pl.col("_vol_ma20").is_not_null()).alias("_vol_surge")
    )
    # 收盘相对最高/最低 (突破/反转)
    df = df.with_columns([
        pl.col("close").rolling_max(20).over("symbol").alias("_high_20"),
        pl.col("close").rolling_min(20).over("symbol").alias("_low_20"),
    ])
    df = df.with_columns(
        ((pl.col("close") >= pl.col("_high_20") * 0.97) & pl.col("_high_20").is_not_null()).alias("_near_high_20")
    )
    df = df.with_columns(
        ((pl.col("close") <= pl.col("_low_20") * 1.03) & pl.col("_low_20").is_not_null()).alias("_near_low_20")
    )
    return df


def compute_factor_states(df):
    """计算每个因子的6种状态"""
    state_cols = []
    for factor in ALL_FACTORS:
        val = pl.col(f"d_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        p90 = pl.col(f"_p90_{factor}")
        delta = pl.col(f"_delta_{factor}")
        prev = val.shift(1).over("symbol")
        not_null = val.is_not_null()

        df = df.with_columns([
            ((val <= p10) & not_null & p10.is_not_null()).alias(f"_el_{factor}"),
            ((val >= p90) & not_null & p90.is_not_null()).alias(f"_eh_{factor}"),
            ((prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()).alias(f"_bup_{factor}"),
            ((prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()).alias(f"_bdn_{factor}"),
            ((delta > 0) & delta.is_not_null()).alias(f"_tup_{factor}"),
            ((delta < 0) & delta.is_not_null()).alias(f"_tdn_{factor}"),
        ])
        state_cols.extend([
            (factor, "extreme_low", f"_el_{factor}"),
            (factor, "extreme_high", f"_eh_{factor}"),
            (factor, "break_up_p30", f"_bup_{factor}"),
            (factor, "break_dn_p70", f"_bdn_{factor}"),
            (factor, "trend_up", f"_tup_{factor}"),
            (factor, "trend_dn", f"_tdn_{factor}"),
        ])
    return df, state_cols


def main():
    print("=" * 80)
    print(" 任务3: 7-6 时 33 因子状态在逆势上涨 vs 大幅下跌股的区分性分析")
    print("=" * 80)

    # 加载上涨/下跌股票池
    up_stocks = pl.read_parquet(str(OUTPUT_DIR / "up_stocks_0706_0717.parquet"))
    down_stocks = pl.read_parquet(str(OUTPUT_DIR / "down_stocks_0706_0717.parquet"))
    print(f"\n  逆势上涨股: {len(up_stocks)}, 大幅下跌股: {len(down_stocks)}")

    target_date = date(2026, 7, 6)
    print(f"\n  加载 CS 因子 + OHLCV (target={target_date}, 含 warmup)...")
    df = load_cs_and_ohlcv(target_date, target_date, warmup_days=200)
    print(f"  原始行数: {len(df):,}")

    df = add_features(df)
    df, state_cols = compute_factor_states(df)
    print(f"  特征计算完成, 列数: {len(df.columns)}")

    # 过滤到目标日期
    df_target = df.filter(pl.col("date") == target_date)
    print(f"  目标日期行数: {len(df_target):,}")

    # 合并标签
    up_symbols = set(up_stocks["symbol"].to_list())
    down_symbols = set(down_stocks["symbol"].to_list())
    df_target = df_target.with_columns(
        pl.when(pl.col("symbol").is_in(list(up_symbols))).then(pl.lit("up"))
        .when(pl.col("symbol").is_in(list(down_symbols))).then(pl.lit("down"))
        .otherwise(pl.lit("flat")).alias("label")
    )
    n_up = df_target.filter(pl.col("label") == "up").height
    n_down = df_target.filter(pl.col("label") == "down").height
    n_flat = df_target.filter(pl.col("label") == "flat").height
    print(f"  标签分布: up={n_up}, down={n_down}, flat={n_flat}")

    # === 分析每个因子状态的区分性 ===
    print(f"\n  {'='*100}")
    print(f"  因子状态区分性分析")
    print(f"  {'='*100}")
    print(f"  {'factor':<14} {'state':<14} {'up_rate':>10} {'down_rate':>10} {'diff':>10} {'up_n':>6} {'dn_n':>6} {'signal':>10}")
    print(f"  {'-'*14} {'-'*14} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6} {'-'*10}")

    results = []
    for factor, state, col in state_cols:
        up_df = df_target.filter(pl.col("label") == "up")
        dn_df = df_target.filter(pl.col("label") == "down")
        up_rate = up_df[col].sum() / len(up_df) if len(up_df) > 0 else 0
        dn_rate = dn_df[col].sum() / len(dn_df) if len(dn_df) > 0 else 0
        diff = up_rate - dn_rate
        up_n = int(up_df[col].sum())
        dn_n = int(dn_df[col].sum())

        # 强信号: up_rate - dn_rate > 0.15 (上涨股比下跌股多15%以上)
        signal = ""
        if diff > 0.20 and up_rate > 0.25:
            signal = "STRONG_UP"
        elif diff > 0.10 and up_rate > 0.15:
            signal = "UP"
        elif diff < -0.20 and dn_rate > 0.50:
            signal = "STRONG_DN"
        elif diff < -0.10 and dn_rate > 0.30:
            signal = "DN"

        if abs(diff) > 0.05:  # 只显示有意义的差异
            results.append({
                "factor": factor,
                "state": state,
                "col": col,
                "up_rate": up_rate,
                "down_rate": dn_rate,
                "diff": diff,
                "up_n": up_n,
                "dn_n": dn_n,
                "signal": signal,
            })
            print(f"  {factor:<14} {state:<14} {up_rate:>9.1%} {dn_rate:>9.1%} {diff:>+9.1%} {up_n:>6} {dn_n:>6} {signal:>10}")

    # 价格特征区分性
    print(f"\n  {'='*100}")
    print(f"  价格特征区分性")
    print(f"  {'='*100}")
    price_features = [
        ("bear_align", "_bear_align"),
        ("bull_align", "_bull_align"),
        ("vol_dryup", "_vol_dryup"),
        ("vol_surge", "_vol_surge"),
        ("near_high_20", "_near_high_20"),
        ("near_low_20", "_near_low_20"),
    ]
    print(f"  {'feature':<16} {'up_rate':>10} {'down_rate':>10} {'diff':>10} {'up_n':>6} {'dn_n':>6} {'signal':>10}")
    print(f"  {'-'*16} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6} {'-'*10}")
    for name, col in price_features:
        up_df = df_target.filter(pl.col("label") == "up")
        dn_df = df_target.filter(pl.col("label") == "down")
        up_rate = up_df[col].sum() / len(up_df) if len(up_df) > 0 else 0
        dn_rate = dn_df[col].sum() / len(dn_df) if len(dn_df) > 0 else 0
        diff = up_rate - dn_rate
        up_n = int(up_df[col].sum())
        dn_n = int(dn_df[col].sum())
        signal = ""
        if diff > 0.20 and up_rate > 0.25:
            signal = "STRONG_UP"
        elif diff > 0.10 and up_rate > 0.15:
            signal = "UP"
        elif diff < -0.20 and dn_rate > 0.50:
            signal = "STRONG_DN"
        elif diff < -0.10 and dn_rate > 0.30:
            signal = "DN"
        print(f"  {name:<16} {up_rate:>9.1%} {dn_rate:>9.1%} {diff:>+9.1%} {up_n:>6} {dn_n:>6} {signal:>10}")
        results.append({
            "factor": name, "state": "price", "col": col,
            "up_rate": up_rate, "down_rate": dn_rate, "diff": diff,
            "up_n": up_n, "dn_n": dn_n, "signal": signal,
        })

    # 连续特征(rp_5d, rp_20d, rp_60d)的分布对比
    print(f"\n  {'='*100}")
    print(f"  连续特征分布对比 (up vs down)")
    print(f"  {'='*100}")
    cont_features = ["_rp_5d", "_rp_20d", "_rp_60d"]
    print(f"  {'feature':<12} {'up_mean':>10} {'dn_mean':>10} {'diff':>10} {'up_med':>10} {'dn_med':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for col in cont_features:
        up_df = df_target.filter(pl.col("label") == "up")
        dn_df = df_target.filter(pl.col("label") == "down")
        up_mean = up_df[col].mean()
        dn_mean = dn_df[col].mean()
        up_med = up_df[col].median()
        dn_med = dn_df[col].median()
        print(f"  {col:<12} {up_mean:>+9.2%} {dn_mean:>+9.2%} {up_mean-dn_mean:>+9.2%} {up_med:>+9.2%} {dn_med:>+9.2%}")

    # 保存结果
    results_df = pl.DataFrame(results).sort("diff", descending=True)
    results_df.write_parquet(str(OUTPUT_DIR / "factor_discrimination_0706.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'factor_discrimination_0706.parquet'}")

    # === 显示 STRONG_UP 和 UP 信号 (这些是上涨股有但下跌股少有的特征) ===
    print(f"\n  {'='*100}")
    print(f"  关键正向信号 (上涨股命中率显著高于下跌股)")
    print(f"  {'='*100}")
    strong_up = results_df.filter(pl.col("signal") == "STRONG_UP")
    up_signals = results_df.filter(pl.col("signal") == "UP")
    print(f"\n  STRONG_UP 信号 (diff > 20%, up_rate > 25%):")
    if len(strong_up) > 0:
        for row in strong_up.iter_rows(named=True):
            print(f"    {row['factor']:<14} {row['state']:<14} up={row['up_rate']:.1%} dn={row['down_rate']:.1%} diff={row['diff']:+.1%}")
    else:
        print(f"    (无)")
    print(f"\n  UP 信号 (diff > 10%, up_rate > 15%):")
    if len(up_signals) > 0:
        for row in up_signals.iter_rows(named=True):
            print(f"    {row['factor']:<14} {row['state']:<14} up={row['up_rate']:.1%} dn={row['down_rate']:.1%} diff={row['diff']:+.1%}")
    else:
        print(f"    (无)")

    print(f"\n  {'='*100}")
    print(f"  关键负向信号 (下跌股命中率显著高于上涨股 — 这些是排除信号)")
    print(f"  {'='*100}")
    strong_dn = results_df.filter(pl.col("signal") == "STRONG_DN")
    dn_signals = results_df.filter(pl.col("signal") == "DN")
    print(f"\n  STRONG_DN 信号 (diff < -20%, dn_rate > 50%):")
    if len(strong_dn) > 0:
        for row in strong_dn.iter_rows(named=True):
            print(f"    {row['factor']:<14} {row['state']:<14} up={row['up_rate']:.1%} dn={row['down_rate']:.1%} diff={row['diff']:+.1%}")
    else:
        print(f"    (无)")
    print(f"\n  DN 信号 (diff < -10%, dn_rate > 30%):")
    if len(dn_signals) > 0:
        for row in dn_signals.iter_rows(named=True):
            print(f"    {row['factor']:<14} {row['state']:<14} up={row['up_rate']:.1%} dn={row['down_rate']:.1%} diff={row['diff']:+.1%}")
    else:
        print(f"    (无)")


if __name__ == "__main__":
    main()
