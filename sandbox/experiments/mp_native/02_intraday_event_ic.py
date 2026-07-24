"""MP-Native Phase 2: 日内事件发现 + IC 分析

对 Phase 1 生成的 35 个日内特征做分位数离散化, 定义 6 种状态,
计算 T+1/T+3/T+5 rank IC + 月度 stability + support, 筛选高 IC 日内事件。

核心逻辑 (复用 range/55_mp_state_discovery.py 的 IC 计算框架):
  1. 对每个日内特征计算 120 日 rolling 分位 (Z-score 估算)
  2. 定义 6 种状态: extreme_low/high, break_up_p30, break_down_p70, trend_up/dn
  3. 对每个 (feature, state) 生成 boolean mask
  4. 计算每日 rank IC (Spearman), 聚合为 fused IC + 月度 stability
  5. 筛选 |fused_ic|>0.003, stability>0.45, support>=30

输入: sandbox/experiments/mp_native/intraday_features_pilot.parquet
输出: sandbox/experiments/mp_native/intraday_event_ic.parquet

用法:
  python3 sandbox/experiments/mp_native/02_intraday_event_ic.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# IC 计算参数 (复用 range/55 的常量)
IC_PERIODS = [1, 3, 5]
FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5

# 分位数 Z 常量 (与 range_v11 一致)
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282
ROLL_WINDOW = 120  # 120 日 rolling 窗口

STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30",
               "break_down_p70", "trend_up", "trend_dn"]

PILOT_FACTORS = ["rsi1", "macd", "k", "vol", "cci"]
FEATURE_SUFFIXES = ["intraday_mom", "morning_mom", "afternoon_mom", "lunch_shift",
                    "intraday_cv", "intraday_slope", "close_position"]


def load_close_prices(start_date: date, end_date: date) -> pl.DataFrame:
    """从日线 CS 加载收盘价, 计算 T+1/T+3/T+5 前向收益 + 截面排名"""
    months = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1

    frames = []
    for y, m in months:
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if not f.exists():
            continue
        df = pl.read_parquet(str(f), columns=["symbol", "date", "close"])
        frames.append(df)

    closes = pl.concat(frames, how="diagonal_relaxed")
    closes = closes.sort(["symbol", "date"])

    # 前向收益
    for n in IC_PERIODS:
        closes = closes.with_columns(
            (pl.col("close").shift(-n).over("symbol") / pl.col("close") - 1.0)
            .cast(pl.Float32).alias(f"fwd_ret_{n}d")
        )

    # 截面排名 (按日分组)
    for n in IC_PERIODS:
        closes = closes.with_columns(
            pl.col(f"fwd_ret_{n}d").rank(method="average").over("date")
            .cast(pl.Float32).alias(f"_rr_{n}d")
        )

    return closes


def add_feature_quantiles(df: pl.DataFrame, feature: str) -> pl.DataFrame:
    """为单个日内特征添加 rolling 分位列 (Z-score 估算)"""
    c = pl.col(feature)
    rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW).over("symbol")
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{feature}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_p30_{feature}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_p70_{feature}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{feature}"),
        c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{feature}"),
    ]
    return df.with_columns(exprs)


def drop_feature_quantiles(df: pl.DataFrame, feature: str) -> pl.DataFrame:
    """删除单个特征的分位列"""
    cols = [f"_p10_{feature}", f"_p30_{feature}", f"_p70_{feature}",
            f"_p90_{feature}", f"_delta_{feature}"]
    return df.drop([c for c in cols if c in df.columns])


def make_state_mask(feature: str, state: str) -> pl.Expr:
    """生成日内特征的状态掩码表达式 (需先 add_feature_quantiles)"""
    val = pl.col(feature)
    p10 = pl.col(f"_p10_{feature}")
    p30 = pl.col(f"_p30_{feature}")
    p70 = pl.col(f"_p70_{feature}")
    p90 = pl.col(f"_p90_{feature}")
    delta = pl.col(f"_delta_{feature}")
    prev_val = val.shift(1).over("symbol")
    not_null = val.is_not_null()

    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev_val < p30) & (val >= p30) & not_null & p30.is_not_null() & prev_val.is_not_null()
    elif state == "break_down_p70":
        return (prev_val > p70) & (val <= p70) & not_null & p70.is_not_null() & prev_val.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()
    else:
        raise ValueError(f"Unknown state: {state}")


def compute_ic_from_mask(df: pl.DataFrame, mask: pl.Expr) -> dict:
    """从布尔掩码计算 IC (复用 range/55 的 rank IC 计算逻辑)

    使用预计算的截面排名 _rr_{n}d, left-join 方法加速
    """
    ev = df.filter(mask).select(["date", pl.col("symbol").alias("code")]).unique()
    n_total = len(ev)
    if n_total < MIN_SAMPLE_COUNT:
        return None

    ev = ev.with_columns(pl.lit(1, dtype=pl.Int8).alias("_ev_active"))

    base = df.select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ).rename({"symbol": "code"})

    joined = base.join(ev, on=["date", "code"], how="left")
    joined = joined.with_columns(pl.col("_ev_active").fill_null(0))
    joined = joined.with_columns(
        pl.col("_ev_active").rank(method="average").over("date").alias("_ra")
    )

    period_ics = {}
    monthly_data = {}

    for n in IC_PERIODS:
        ret_col = f"fwd_ret_{n}d"
        rr_col = f"_rr_{n}d"

        daily = joined.filter(pl.col(ret_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col("_ev_active").sum().alias("na"),
            (pl.col("_ra") * pl.col(rr_col)).mean().alias("ear"),
            pl.col("_ra").mean().alias("ea"),
            pl.col(rr_col).mean().alias("er"),
            (pl.col("_ra") ** 2).mean().alias("ea2"),
            (pl.col(rr_col) ** 2).mean().alias("er2"),
        ])

        daily = daily.with_columns([
            (pl.col("ea2") - pl.col("ea") ** 2).alias("va"),
            (pl.col("er2") - pl.col("er") ** 2).alias("vr"),
        ])

        daily = daily.filter(
            (pl.col("na") >= MIN_ACTIVE_PER_DAY)
            & (pl.col("n") >= 10)
            & (pl.col("va") > 1e-8)
            & (pl.col("vr") > 1e-8)
        )

        if daily.is_empty():
            period_ics[n] = 0.0
            monthly_data[n] = []
            continue

        daily = daily.with_columns(
            ((pl.col("ear") - pl.col("ea") * pl.col("er")) /
             (pl.col("va").sqrt() * pl.col("vr").sqrt())).alias("dic")
        )

        period_ics[n] = float(daily["dic"].mean())

        monthly = daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym")
        ).group_by("ym").agg(pl.col("dic").mean().alias("mic"))
        monthly_data[n] = monthly["mic"].to_list()

    fused = (
        FUSION_WEIGHTS["t1"] * period_ics[1]
        + FUSION_WEIGHTS["t3"] * period_ics[3]
        + FUSION_WEIGHTS["t5"] * period_ics[5]
    )

    t3_monthly = monthly_data.get(3, [])
    stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0
    monthly_mean = sum(t3_monthly) / len(t3_monthly) if t3_monthly else 0.0

    return {
        "fused_ic": float(fused),
        "ic_t1": float(period_ics[1]),
        "ic_t3": float(period_ics[3]),
        "ic_t5": float(period_ics[5]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": int(n_total),
        "n_months": len(t3_monthly),
    }


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 2: 日内事件发现 + IC 分析")
    print(f"{'='*70}")

    # 1. 加载日内特征
    features_path = OUTPUT_DIR / "intraday_features_pilot.parquet"
    print(f"\n[1/4] 加载日内特征: {features_path}")
    features = pl.read_parquet(str(features_path))
    print(f"  {len(features)} 行, {len(features.columns)} 列")
    print(f"  日期范围: {features['date'].min()} ~ {features['date'].max()}")

    feature_cols = [c for c in features.columns if c not in ["date", "symbol"]]
    print(f"  特征数: {len(feature_cols)}")

    # 2. 加载收盘价 + 前向收益
    start_date = features["date"].min()
    end_date = features["date"].max()
    print(f"\n[2/4] 加载收盘价 + 前向收益 ({start_date} ~ {end_date})...")
    closes = load_close_prices(start_date, end_date)
    print(f"  收盘价: {len(closes)} 行")

    # 3. join 特征 + 收益
    df = features.join(closes.select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ), on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df)} 行")

    # 4. 逐特征计算分位 + IC
    print(f"\n[3/4] 计算每个 (特征, 状态) 的 IC...")
    print(f"  候选事件数: {len(feature_cols)} × {len(STATE_TYPES)} = {len(feature_cols)*len(STATE_TYPES)}")

    results = []
    t_ic_start = time.time()

    for fi, feature in enumerate(feature_cols):
        # 添加分位列
        df = add_feature_quantiles(df, feature)

        for state in STATE_TYPES:
            mask = make_state_mask(feature, state)
            ic_data = compute_ic_from_mask(df, mask)
            if ic_data is not None:
                ic_data["feature"] = feature
                ic_data["state"] = state
                ic_data["event_name"] = f"INTRA_{feature}_{state}"
                results.append(ic_data)

        # 删除分位列
        df = drop_feature_quantiles(df, feature)

        if (fi + 1) % 7 == 0 or fi == len(feature_cols) - 1:
            elapsed = time.time() - t_ic_start
            eta = elapsed / (fi + 1) * (len(feature_cols) - fi - 1)
            print(f"  [{fi+1}/{len(feature_cols)}] {feature}: 累计 {len(results)} 个事件 ({elapsed:.1f}s, ETA {eta:.1f}s)")

    print(f"\n  总计 {len(results)} 个有效事件 (含低 IC)")

    # 5. 筛选高 IC 事件
    print(f"\n[4/4] 筛选高 IC 事件 (|fused_ic|>0.003, stability>0.45, support>=30)...")
    ic_df = pl.DataFrame(results)
    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > 0.003)
        & (pl.col("stability") > 0.45)
        & (pl.col("support") >= MIN_SAMPLE_COUNT)
    ).sort("fused_ic", descending=True)

    print(f"  筛选后: {len(screened)} 个高 IC 事件")

    # 保存
    ic_output = OUTPUT_DIR / "intraday_event_ic.parquet"
    ic_df.write_parquet(str(ic_output))
    print(f"\n  全量 IC 保存: {ic_output} ({len(ic_df)} 行)")

    screened_output = OUTPUT_DIR / "intraday_event_screened.parquet"
    screened.write_parquet(str(screened_output))
    print(f"  筛选事件保存: {screened_output} ({len(screened)} 行)")

    # 打印 top 20 事件
    print(f"\n{'='*90}")
    print(f" Top 20 日内事件 (按 |fused_ic| 排序)")
    print(f"{'='*90}")
    print(f"  {'事件名':<45} {'fused_ic':>10} {'ic_t1':>8} {'ic_t3':>8} {'ic_t5':>8} {'stab':>6} {'support':>8}")
    print(f"  {'-'*45} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*8}")
    for r in screened.head(20).iter_rows(named=True):
        print(f"  {r['event_name']:<45} {r['fused_ic']:>10.4f} {r['ic_t1']:>8.4f} {r['ic_t3']:>8.4f} "
              f"{r['ic_t5']:>8.4f} {r['stability']:>6.2f} {r['support']:>8}")

    # 按 feature 维度统计
    print(f"\n{'='*60}")
    print(f" 按特征维度统计 (筛选后事件数)")
    print(f"{'='*60}")
    feat_stats = screened.group_by("feature").agg(
        pl.len().alias("n_events"),
        pl.col("fused_ic").mean().alias("avg_ic"),
        pl.col("fused_ic").max().alias("max_ic"),
        pl.col("stability").mean().alias("avg_stab"),
    ).sort("avg_ic", descending=True)
    print(feat_stats)

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
