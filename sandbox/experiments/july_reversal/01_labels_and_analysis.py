"""2026年7月逆势上涨物种研究

目标:
  1. 找出7月逆势上涨股票 (7月最高价 / 6月底收盘价 - 1 > 15%)
  2. 找出7月大幅下跌股票 (7月最低价 / 6月底收盘价 - 1 < -15%) 作为负样本
  3. 分析上涨股 vs 下跌股在7月初(6-30~7-03)的因子状态分布差异
  4. 识别区分性事件 (上涨股命中率显著高于下跌股)
  5. 输出分析报告, 指导物种设计

输出:
  - sandbox/experiments/july_reversal/labels.parquet  (股票标签: up/down/flat + 涨跌幅)
  - sandbox/experiments/july_reversal/factor_states.parquet (7月初因子状态)
  - sandbox/experiments/july_reversal/event_discrimination.parquet (事件区分性分析)
  - sandbox/experiments/july_reversal/analysis_report.txt (分析报告)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict
from itertools import combinations

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

# 33 CS 因子
ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 试点因子 (聚焦高频因子, 减少计算量)
PILOT_FACTORS = ["rsi1", "macd", "k", "cci", "vol", "dif", "adx", "band_width"]

# 状态类型
STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# Rolling 分位参数
ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 标签阈值
UP_THRESHOLD = 0.15      # 7月最高价 / 6月底收盘 - 1 > 15%
DOWN_THRESHOLD = -0.15   # 7月最低价 / 6月底收盘 - 1 < -15%

# 信号分析窗口: 6月最后3个交易日 + 7月前3个交易日
SIGNAL_DATES = [
    date(2026, 6, 26), date(2026, 6, 27), date(2026, 6, 30),
    date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3),
]


def load_raw_period(start: date, end: date) -> pl.DataFrame:
    """加载日线 OHLCV"""
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    return df


def load_cs_period(start: date, end: date, warmup_days: int = 200) -> pl.DataFrame:
    """加载 CS 因子 (含 warmup)"""
    warmup_start = start - timedelta(days=warmup_days)
    files = []
    y, m = warmup_start.year, warmup_start.month
    while (y, m) <= (end.year, end.month):
        f = CS_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date"] + PILOT_FACTORS)
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end))
    df = df.rename({f: f"d_{f}" for f in PILOT_FACTORS})
    return df


def generate_labels() -> pl.DataFrame:
    """生成7月涨跌标签

    up:   7月最高价 / 6月底收盘 - 1 > 15%
    down: 7月最低价 / 6月底收盘 - 1 < -15%
    flat: 其他
    """
    print("=" * 70)
    print(" Task 1: 生成7月涨跌标签")
    print("=" * 70)

    # 加载6-7月数据
    raw = load_raw_period(date(2026, 6, 1), date(2026, 7, 17))
    print(f"  加载 {len(raw):,} 行日线数据")

    # 6月底收盘价 (6月最后一个交易日)
    jun = raw.filter(pl.col("date") <= date(2026, 6, 30))
    jun_last = (
        jun.sort(["symbol", "date"])
        .group_by("symbol")
        .agg([
            pl.col("date").last().alias("jun_last_date"),
            pl.col("close").last().alias("jun_close"),
        ])
    )

    # 7月最高/最低/最新收盘
    jul = raw.filter(pl.col("date") >= date(2026, 7, 1))
    jul_stats = (
        jul.group_by("symbol")
        .agg([
            pl.col("high").max().alias("jul_max_high"),
            pl.col("low").min().alias("jul_min_low"),
            pl.col("close").last().alias("jul_last_close"),
            pl.col("date").last().alias("jul_last_date"),
            pl.len().alias("jul_n_days"),
        ])
    )

    # 合并
    labels = jun_last.join(jul_stats, on="symbol", how="inner")
    labels = labels.with_columns([
        (pl.col("jul_max_high") / pl.col("jun_close") - 1.0).alias("max_return"),
        (pl.col("jul_min_low") / pl.col("jun_close") - 1.0).alias("min_return"),
        (pl.col("jul_last_close") / pl.col("jun_close") - 1.0).alias("last_return"),
    ])

    # 标签
    labels = labels.with_columns(
        pl.when(pl.col("max_return") > UP_THRESHOLD)
        .then(pl.lit("up"))
        .when(pl.col("min_return") < DOWN_THRESHOLD)
        .then(pl.lit("down"))
        .otherwise(pl.lit("flat"))
        .alias("label")
    )

    # 统计
    n_up = labels.filter(pl.col("label") == "up").height
    n_down = labels.filter(pl.col("label") == "down").height
    n_flat = labels.filter(pl.col("label") == "flat").height
    total = labels.height

    print(f"\n  标签分布 (总数 {total:,}):")
    print(f"    up   (7月最高涨幅>15%): {n_up:,} ({n_up/total*100:.1f}%)")
    print(f"    down (7月最低跌幅>15%): {n_down:,} ({n_down/total*100:.1f}%)")
    print(f"    flat:                    {n_flat:,} ({n_flat/total*100:.1f}%)")

    # up 股票的涨跌幅分布
    up_df = labels.filter(pl.col("label") == "up")
    if len(up_df) > 0:
        print(f"\n  up 股票 max_return 分布:")
        print(f"    中位数: {up_df['max_return'].median():.2%}")
        print(f"    均值:   {up_df['max_return'].mean():.2%}")
        print(f"    25%:    {up_df['max_return'].quantile(0.25):.2%}")
        print(f"    75%:    {up_df['max_return'].quantile(0.75):.2%}")

    # down 股票的涨跌幅分布
    down_df = labels.filter(pl.col("label") == "down")
    if len(down_df) > 0:
        print(f"\n  down 股票 min_return 分布:")
        print(f"    中位数: {down_df['min_return'].median():.2%}")
        print(f"    均值:   {down_df['min_return'].mean():.2%}")

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels.write_parquet(str(OUTPUT_DIR / "labels.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'labels.parquet'}")

    return labels


def add_rolling_quantiles(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """添加 rolling 分位列 (120日窗口)"""
    exprs = []
    for factor in factors:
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
    return df.with_columns(exprs)


def compute_state_mask(df: pl.DataFrame, factor: str, state: str) -> pl.Expr:
    """计算因子状态掩码"""
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_p10_{factor}")
    p30 = pl.col(f"_p30_{factor}")
    p70 = pl.col(f"_p70_{factor}")
    p90 = pl.col(f"_p90_{factor}")
    delta = pl.col(f"_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()


def analyze_factor_states(labels: pl.DataFrame) -> pl.DataFrame:
    """分析上涨/下跌股票的因子状态分布

    在信号分析窗口(6-26~7-03)内, 统计每个因子状态在 up/down 股票中的命中率
    """
    print("\n" + "=" * 70)
    print(" Task 2: 因子状态区分性分析")
    print("=" * 70)

    # 加载 CS 因子 (含 warmup, 从2025年10月开始确保120日 rolling 有效)
    cs_start = date(2025, 10, 1)
    cs_end = date(2026, 7, 3)
    print(f"  加载 CS 因子 ({cs_start} ~ {cs_end}, 含 warmup)...")
    cs = load_cs_period(cs_start, cs_end, warmup_days=0)  # warmup 已在日期范围中
    print(f"  CS 因子: {len(cs):,} 行, {cs['date'].n_unique()} 天")

    # 加载收盘价 (含 warmup, 同范围) 用于 join 和价格特征
    raw = load_raw_period(cs_start, cs_end)
    ohlcv = raw.select(["symbol", "date", "close", "volume", "high", "low"])

    # join
    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df):,} 行, {df['date'].n_unique()} 天")

    # 计算价格相对强度特征 (在 rolling 分位之前, 因为这些是独立特征)
    print(f"  计算价格相对强度特征...")
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).alias("rp_60d"),
        # 均线
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        # 量比
        (pl.col("volume") / pl.col("volume").rolling_mean(5).over("symbol")).alias("vol_ratio_5d"),
    ])
    # 均线排列: close > ma5 > ma20 > ma60 (多头排列)
    df = df.with_columns(
        ((pl.col("close") > pl.col("ma5")) & (pl.col("ma5") > pl.col("ma20"))
         & (pl.col("ma20") > pl.col("ma60"))).alias("bull_align")
    )

    # 添加 rolling 分位
    print(f"  计算 rolling 分位 (120日窗口)...")
    df = add_rolling_quantiles(df, PILOT_FACTORS)

    # 计算所有因子状态掩码
    print(f"  计算因子状态掩码 ({len(PILOT_FACTORS)}因子 × {len(STATE_TYPES)}状态 = {len(PILOT_FACTORS)*len(STATE_TYPES)})...")
    state_cols = []
    for factor in PILOT_FACTORS:
        for state in STATE_TYPES:
            col_name = f"_s_{factor}_{state}"
            df = df.with_columns(
                compute_state_mask(df, factor, state).cast(pl.Boolean).alias(col_name)
            )
            state_cols.append((factor, state, col_name))

    # 添加价格特征的状态掩码
    # rp_20d 的分位 (用 rolling_mean/std 近似 p30/p70)
    df = df.with_columns([
        (pl.col("rp_20d").rolling_mean(ROLL_WINDOW).over("symbol")
         + 0.524 * pl.col("rp_20d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp20_p70"),
        (pl.col("rp_20d").rolling_mean(ROLL_WINDOW).over("symbol")
         - 0.524 * pl.col("rp_20d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp20_p30"),
        (pl.col("rp_60d").rolling_mean(ROLL_WINDOW).over("symbol")
         + 0.524 * pl.col("rp_60d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp60_p70"),
    ])
    price_state_cols = []
    # rp_20d 强势 (top 30%)
    df = df.with_columns(
        (pl.col("rp_20d") >= pl.col("_rp20_p70")).cast(pl.Boolean).alias("_s_rp20_strong")
    )
    price_state_cols.append(("rp20", "strong", "_s_rp20_strong"))
    # rp_20d 弱势 (bottom 30%)
    df = df.with_columns(
        (pl.col("rp_20d") <= pl.col("_rp20_p30")).cast(pl.Boolean).alias("_s_rp20_weak")
    )
    price_state_cols.append(("rp20", "weak", "_s_rp20_weak"))
    # rp_60d 强势
    df = df.with_columns(
        (pl.col("rp_60d") >= pl.col("_rp60_p70")).cast(pl.Boolean).alias("_s_rp60_strong")
    )
    price_state_cols.append(("rp60", "strong", "_s_rp60_strong"))
    # 多头排列
    price_state_cols.append(("bull", "align", "bull_align"))
    # 放量 (vol_ratio > 2)
    df = df.with_columns(
        (pl.col("vol_ratio_5d") > 2.0).cast(pl.Boolean).alias("_s_vol_spike")
    )
    price_state_cols.append(("vol", "spike", "_s_vol_spike"))

    all_state_cols = state_cols + price_state_cols

    # 仅保留信号分析窗口内的日期
    df_signal = df.filter(pl.col("date").is_in(SIGNAL_DATES))
    print(f"  信号窗口数据: {len(df_signal):,} 行, {df_signal['date'].n_unique()} 天")

    # 对每只股票, 在信号窗口内任一日触发即算命中
    all_col_names = [c[2] for c in all_state_cols]
    hit_by_symbol = df_signal.group_by("symbol").agg([
        pl.col(col).any().alias(col) for col in all_col_names
    ])

    # join 标签
    hit_labeled = hit_by_symbol.join(
        labels.select(["symbol", "label", "max_return", "min_return"]),
        on="symbol", how="inner"
    )

    # 统计每个状态在 up/down/flat 中的命中率
    up_mask = hit_labeled.filter(pl.col("label") == "up")
    down_mask = hit_labeled.filter(pl.col("label") == "down")
    flat_mask = hit_labeled.filter(pl.col("label") == "flat")
    n_up = len(up_mask)
    n_down = len(down_mask)
    n_flat = len(flat_mask)

    print(f"\n  样本: up={n_up}, down={n_down}, flat={n_flat}")

    results = []
    for factor, state, col in all_state_cols:
        hit_up = up_mask.filter(pl.col(col)).height
        hit_down = down_mask.filter(pl.col(col)).height
        hit_flat = flat_mask.filter(pl.col(col)).height

        rate_up = hit_up / n_up if n_up > 0 else 0
        rate_down = hit_down / n_down if n_down > 0 else 0
        rate_flat = hit_flat / n_flat if n_flat > 0 else 0

        discrimination = rate_up - rate_down
        total_hit = hit_up + hit_down
        enrichment = hit_up / total_hit if total_hit > 0 else 0
        base_rate = n_up / (n_up + n_down) if (n_up + n_down) > 0 else 0
        lift = enrichment / base_rate if base_rate > 0 else 0

        event_name = f"{factor}_{state}" if factor in ("rp20","rp60","bull","vol") else f"D_{factor}_{state}"
        results.append({
            "factor": factor,
            "state": state,
            "event": event_name,
            "hit_up": hit_up,
            "hit_down": hit_down,
            "hit_flat": hit_flat,
            "rate_up": rate_up,
            "rate_down": rate_down,
            "rate_flat": rate_flat,
            "discrimination": discrimination,
            "enrichment": enrichment,
            "lift": lift,
            "n_up": n_up,
            "n_down": n_down,
        })

    discrim_df = pl.DataFrame(results)
    discrim_df = discrim_df.sort("discrimination", descending=True)

    # 打印 top 25 区分性事件
    print(f"\n  Top 25 区分性事件 (discrimination = rate_up - rate_down):")
    print(f"  {'事件':<30} {'up命中':>8} {'down命中':>10} {'up率':>8} {'down率':>8} {'区分度':>8} {'lift':>6}")
    print(f"  {'─'*30} {'─'*8} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")
    for row in discrim_df.head(25).iter_rows(named=True):
        print(f"  {row['event']:<30} {row['hit_up']:>8} {row['hit_down']:>10} "
              f"{row['rate_up']:>8.1%} {row['rate_down']:>8.1%} "
              f"{row['discrimination']:>+8.1%} {row['lift']:>6.2f}")

    print(f"\n  Bottom 15 (下跌股命中远高于上涨股):")
    print(f"  {'事件':<30} {'up命中':>8} {'down命中':>10} {'up率':>8} {'down率':>8} {'区分度':>8} {'lift':>6}")
    print(f"  {'─'*30} {'─'*8} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")
    for row in discrim_df.tail(15).iter_rows(named=True):
        print(f"  {row['event']:<30} {row['hit_up']:>8} {row['hit_down']:>10} "
              f"{row['rate_up']:>8.1%} {row['rate_down']:>8.1%} "
              f"{row['discrimination']:>+8.1%} {row['lift']:>6.2f}")

    # 保存
    discrim_df.write_parquet(str(OUTPUT_DIR / "event_discrimination.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'event_discrimination.parquet'}")

    # 保存因子状态 (用于后续物种设计)
    hit_by_symbol.write_parquet(str(OUTPUT_DIR / "factor_states.parquet"))
    print(f"  保存: {OUTPUT_DIR / 'factor_states.parquet'}")

    return discrim_df


def analyze_combo_events(labels: pl.DataFrame) -> pl.DataFrame:
    """分析双因子状态组合事件的区分性"""
    print("\n" + "=" * 70)
    print(" Task 2b: 双因子状态组合分析")
    print("=" * 70)

    # 加载已保存的因子状态
    hit_by_symbol = pl.read_parquet(str(OUTPUT_DIR / "factor_states.parquet"))
    hit_labeled = hit_by_symbol.join(
        labels.select(["symbol", "label", "max_return", "min_return"]),
        on="symbol", how="inner"
    )

    up_mask = hit_labeled.filter(pl.col("label") == "up")
    down_mask = hit_labeled.filter(pl.col("label") == "down")
    n_up = len(up_mask)
    n_down = len(down_mask)
    base_rate = n_up / (n_up + n_down) if (n_up + n_down) > 0 else 0

    # 单事件 top 20 (区分度最高的)
    state_cols = []
    for factor in PILOT_FACTORS:
        for state in STATE_TYPES:
            state_cols.append((factor, state, f"_s_{factor}_{state}"))

    # 筛选 top 单事件 (discrimination > 0.05 且 up命中数 > 30)
    single_results = []
    for factor, state, col in state_cols:
        hit_up = up_mask.filter(pl.col(col)).height
        hit_down = down_mask.filter(pl.col(col)).height
        rate_up = hit_up / n_up if n_up > 0 else 0
        rate_down = hit_down / n_down if n_down > 0 else 0
        discrimination = rate_up - rate_down
        total_hit = hit_up + hit_down
        enrichment = hit_up / total_hit if total_hit > 0 else 0
        lift = enrichment / base_rate if base_rate > 0 else 0
        single_results.append({
            "col": col, "event": f"D_{factor}_{state}",
            "hit_up": hit_up, "hit_down": hit_down,
            "discrimination": discrimination, "lift": lift,
        })

    single_df = pl.DataFrame(single_results).sort("discrimination", descending=True)
    # 选取 up-偏好的 top 事件 (discrimination > 0.03, hit_up >= 20)
    up_events = single_df.filter(
        (pl.col("discrimination") > 0.03) & (pl.col("hit_up") >= 20)
    ).head(15)
    # down-偏好的 top 事件 (discrimination < -0.03, hit_down >= 20) — 作为排除信号
    down_events = single_df.filter(
        (pl.col("discrimination") < -0.03) & (pl.col("hit_down") >= 20)
    ).head(15)

    print(f"\n  up-偏好单事件 (top {len(up_events)}):")
    for row in up_events.iter_rows(named=True):
        print(f"    {row['event']:<30} up={row['hit_up']:>4} down={row['hit_down']:>4} "
              f"区分度={row['discrimination']:>+6.1%} lift={row['lift']:.2f}")

    print(f"\n  down-偏好单事件 (top {len(down_events)}, 作为排除信号):")
    for row in down_events.iter_rows(named=True):
        print(f"    {row['event']:<30} up={row['hit_up']:>4} down={row['hit_down']:>4} "
              f"区分度={row['discrimination']:>+6.1%} lift={row['lift']:.2f}")

    # 双事件组合 (仅对 up-偏好事件两两组合)
    up_cols = up_events["col"].to_list()
    combo_results = []
    for c1, c2 in combinations(up_cols, 2):
        hit_up = up_mask.filter(pl.col(c1) & pl.col(c2)).height
        hit_down = down_mask.filter(pl.col(c1) & pl.col(c2)).height
        if hit_up + hit_down < 10:
            continue
        rate_up = hit_up / n_up if n_up > 0 else 0
        rate_down = hit_down / n_down if n_down > 0 else 0
        discrimination = rate_up - rate_down
        total_hit = hit_up + hit_down
        enrichment = hit_up / total_hit if total_hit > 0 else 0
        lift = enrichment / base_rate if base_rate > 0 else 0

        ev1 = up_events.filter(pl.col("col") == c1)["event"][0]
        ev2 = up_events.filter(pl.col("col") == c2)["event"][0]

        combo_results.append({
            "event1": ev1, "event2": ev2,
            "combo": f"{ev1} + {ev2}",
            "hit_up": hit_up, "hit_down": hit_down,
            "rate_up": rate_up, "rate_down": rate_down,
            "discrimination": discrimination,
            "enrichment": enrichment,
            "lift": lift,
        })

    if combo_results:
        combo_df = pl.DataFrame(combo_results).sort("enrichment", descending=True)
        print(f"\n  Top 20 双事件组合 (按 enrichment 排序):")
        print(f"  {'组合':<60} {'up':>5} {'down':>5} {'富集':>6} {'lift':>6}")
        print(f"  {'─'*60} {'─'*5} {'─'*5} {'─'*6} {'─'*6}")
        for row in combo_df.head(20).iter_rows(named=True):
            print(f"  {row['combo']:<60} {row['hit_up']:>5} {row['hit_down']:>5} "
                  f"{row['enrichment']:>6.1%} {row['lift']:>6.2f}")

        combo_df.write_parquet(str(OUTPUT_DIR / "combo_discrimination.parquet"))
        print(f"\n  保存: {OUTPUT_DIR / 'combo_discrimination.parquet'}")
        return combo_df

    return pl.DataFrame()


def write_report(labels: pl.DataFrame, discrim_df: pl.DataFrame, combo_df: pl.DataFrame):
    """输出分析报告"""
    print("\n" + "=" * 70)
    print(" Task 3: 分析报告")
    print("=" * 70)

    n_up = labels.filter(pl.col("label") == "up").height
    n_down = labels.filter(pl.col("label") == "down").height
    n_flat = labels.filter(pl.col("label") == "flat").height

    report_lines = [
        "2026年7月逆势上涨物种分析报告",
        "=" * 70,
        "",
        "## 1. 标签分布",
        f"  总股票数: {labels.height:,}",
        f"  up   (7月最高涨幅>15%): {n_up:,} ({n_up/labels.height*100:.1f}%)",
        f"  down (7月最低跌幅>15%): {n_down:,} ({n_down/labels.height*100:.1f}%)",
        f"  flat:                    {n_flat:,} ({n_flat/labels.height*100:.1f}%)",
        "",
        "## 2. 信号窗口",
        f"  {SIGNAL_DATES[0]} ~ {SIGNAL_DATES[-1]} (6月最后3交易日 + 7月前3交易日)",
        f"  因子: {PILOT_FACTORS}",
        f"  状态: {STATE_TYPES}",
        f"  Rolling: {ROLL_WINDOW}日窗口, p10/p30/p70/p90",
        "",
        "## 3. Top 10 up-偏好单事件",
    ]

    for row in discrim_df.head(10).iter_rows(named=True):
        report_lines.append(
            f"  {row['event']:<30} up={row['rate_up']:.1%} down={row['rate_down']:.1%} "
            f"区分度={row['discrimination']:+.1%} lift={row['lift']:.2f}"
        )

    if len(combo_df) > 0:
        report_lines.extend(["", "## 4. Top 10 双事件组合"])
        for row in combo_df.head(10).iter_rows(named=True):
            report_lines.append(
                f"  {row['combo']:<60} up={row['hit_up']} down={row['hit_down']} "
                f"富集={row['enrichment']:.1%} lift={row['lift']:.2f}"
            )

    report = "\n".join(report_lines)
    report_path = OUTPUT_DIR / "analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  报告保存: {report_path}")
    print("\n" + report)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: 标签
    labels = generate_labels()

    # Task 2: 单事件区分性
    discrim_df = analyze_factor_states(labels)

    # Task 2b: 双事件组合
    combo_df = analyze_combo_events(labels)

    # 报告
    write_report(labels, discrim_df, combo_df)


if __name__ == "__main__":
    main()
