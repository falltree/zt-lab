"""重新分析: 真正逆势上涨股票的因子状态特征 + 信号后实际表现

诊断发现:
- 之前用 break_up_p30 + extreme_high 作为核心信号是错误的
- 这些信号在下跌市中是"反弹尾声"信号, 不是"反转买点"信号
- 60只选股中 70% 后续大跌, 只有 6.7% 大涨

重新分析策略:
1. 不再用"是否命中信号"作为标签, 改用"信号后5日/10日实际收益"
2. 对每个因子状态, 计算信号触发后5日/10日/17日的实际收益分布
3. 找出"信号后真正上涨"的状态组合 (高期望收益)
4. 排除"信号后继续下跌"的状态 (负期望收益)

核心转变:
- 旧: 命中率区分 (up命中多 = 好信号) → 错误, 因为可能反弹尾声
- 新: 信号后实际收益 (信号后涨 = 好信号) → 正确, 直接优化目标
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict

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

# 重点分析因子 (放宽到 10 个, 包含更多类型)
PILOT_FACTORS = ["rsi1", "rsi2", "macd", "k", "d", "j", "cci", "dif", "dea", "adx", "band_width", "vol"]

# Rolling 分位参数
ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 状态类型
STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# 分析窗口: 7月前3个交易日 + 6月最后2个交易日
SIGNAL_DATES = [
    date(2026, 6, 26), date(2026, 6, 27), date(2026, 6, 30),
    date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3),
]


def load_raw_period(start, end):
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


def load_cs_period(start, end):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = CS_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date"] + PILOT_FACTORS)
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    df = df.rename({f: f"d_{f}" for f in PILOT_FACTORS})
    return df


def add_rolling_quantiles(df, factors):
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


def compute_state_mask(factor, state):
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


def main():
    print("=" * 70)
    print(" 重新分析: 信号触发后实际收益分析")
    print("=" * 70)

    # 加载6-25 ~ 7-17 数据 (用于计算7月初信号 + 后续收益)
    cs_start = date(2025, 10, 1)  # warmup
    cs_end = date(2026, 7, 17)
    print(f"  加载 CS 因子 ({cs_start} ~ {cs_end})...")
    cs = load_cs_period(cs_start, cs_end)
    print(f"  CS 因子: {len(cs):,} 行, {cs['date'].n_unique()} 天")

    raw_start = date(2025, 10, 1)
    raw = load_raw_period(raw_start, cs_end)
    ohlcv = raw.select(["symbol", "date", "close", "volume", "high", "low"])

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df):,} 行, {df['date'].n_unique()} 天")

    # 计算价格特征
    print(f"  计算价格相对强度特征...")
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).alias("rp_60d"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        (pl.col("volume") / pl.col("volume").rolling_mean(5).over("symbol")).alias("vol_ratio_5d"),
    ])
    df = df.with_columns(
        ((pl.col("close") > pl.col("ma5")) & (pl.col("ma5") > pl.col("ma20"))
         & (pl.col("ma20") > pl.col("ma60"))).alias("bull_align")
    )
    # 熊市排列: close < ma5 < ma20
    df = df.with_columns(
        ((pl.col("close") < pl.col("ma20")) & (pl.col("ma20") < pl.col("ma60"))).alias("bear_align")
    )

    # Rolling 分位
    print(f"  计算 rolling 分位 ({ROLL_WINDOW}日)...")
    df = add_rolling_quantiles(df, PILOT_FACTORS)

    # 计算所有因子状态掩码
    print(f"  计算因子状态掩码 ({len(PILOT_FACTORS)}因子 × {len(STATE_TYPES)}状态)...")
    state_cols = []
    for factor in PILOT_FACTORS:
        for state in STATE_TYPES:
            col_name = f"_s_{factor}_{state}"
            df = df.with_columns(
                compute_state_mask(factor, state).cast(pl.Boolean).alias(col_name)
            )
            state_cols.append((factor, state, col_name))

    # 添加价格状态
    # rp_20d 强势/弱势
    df = df.with_columns([
        (pl.col("rp_20d").rolling_mean(ROLL_WINDOW).over("symbol")
         + 0.524 * pl.col("rp_20d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp20_p70"),
        (pl.col("rp_20d").rolling_mean(ROLL_WINDOW).over("symbol")
         - 0.524 * pl.col("rp_20d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp20_p30"),
        (pl.col("rp_60d").rolling_mean(ROLL_WINDOW).over("symbol")
         - 1.282 * pl.col("rp_60d").rolling_std(ROLL_WINDOW).over("symbol")).alias("_rp60_p10"),
    ])
    price_state_cols = []
    df = df.with_columns(
        (pl.col("rp_20d") >= pl.col("_rp20_p70")).cast(pl.Boolean).alias("_s_rp20_strong")
    )
    price_state_cols.append(("rp20", "strong", "_s_rp20_strong"))
    df = df.with_columns(
        (pl.col("rp_20d") <= pl.col("_rp20_p30")).cast(pl.Boolean).alias("_s_rp20_weak")
    )
    price_state_cols.append(("rp20", "weak", "_s_rp20_weak"))
    # rp_60d 极度超跌 (p10以下)
    df = df.with_columns(
        (pl.col("rp_60d") <= pl.col("_rp60_p10")).cast(pl.Boolean).alias("_s_rp60_oversold")
    )
    price_state_cols.append(("rp60", "oversold", "_s_rp60_oversold"))
    # 多头/空头排列
    price_state_cols.append(("bull", "align", "bull_align"))
    price_state_cols.append(("bear", "align", "bear_align"))
    # 放量
    df = df.with_columns(
        (pl.col("vol_ratio_5d") > 2.0).cast(pl.Boolean).alias("_s_vol_spike")
    )
    price_state_cols.append(("vol", "spike", "_s_vol_spike"))

    all_state_cols = state_cols + price_state_cols

    # === 关键: 计算信号触发后5日/10日的实际收益 ===
    # 7月17日为最后数据日, 信号窗口 6-26~7-03, 10日前向对 6-26 是 7-10, 对 7-03 是 7-17
    print(f"\n  计算信号后实际收益 (5d/10d forward returns)...")

    # 对每只股票按日期排序, 计算 forward return
    df = df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1.0).alias("fwd_ret_5d"),
        (pl.col("close").shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_ret_10d"),
        # 信号后10日内最大涨幅/最大跌幅
        (pl.col("high").rolling_max(10).shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_max_10d"),
        (pl.col("low").rolling_min(10).shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_min_10d"),
    ])

    # 仅保留信号分析窗口内的日期
    df_signal = df.filter(pl.col("date").is_in(SIGNAL_DATES))
    # 过滤掉没有后续收益的
    df_signal = df_signal.filter(pl.col("fwd_ret_10d").is_not_null())
    print(f"  信号窗口数据 (有10日后续): {len(df_signal):,} 行, {df_signal['date'].n_unique()} 天")

    # === 对每个状态, 计算信号触发后的平均收益 ===
    print("\n" + "=" * 70)
    print(" 各因子状态触发后实际收益分布 (按 fwd_ret_10d 排序)")
    print("=" * 70)

    results = []
    for factor, state, col in all_state_cols:
        hit = df_signal.filter(pl.col(col))
        if hit.height < 30:  # 样本太少跳过
            continue

        n = hit.height
        avg_5d = hit["fwd_ret_5d"].mean()
        avg_10d = hit["fwd_ret_10d"].mean()
        avg_max_10d = hit["fwd_max_10d"].mean()
        avg_min_10d = hit["fwd_min_10d"].mean()
        # 胜率: 10日最大涨幅 > 10%
        n_big_up = hit.filter(pl.col("fwd_max_10d") > 0.10).height
        n_big_down = hit.filter(pl.col("fwd_min_10d") < -0.10).height
        win_rate = n_big_up / n if n > 0 else 0
        loss_rate = n_big_down / n if n > 0 else 0
        # 期望收益
        expectancy = avg_10d

        results.append({
            "factor": factor,
            "state": state,
            "n": n,
            "avg_5d": avg_5d,
            "avg_10d": avg_10d,
            "avg_max_10d": avg_max_10d,
            "avg_min_10d": avg_min_10d,
            "win_rate": win_rate,
            "loss_rate": loss_rate,
            "expectancy": expectancy,
        })

    results_df = pl.DataFrame(results).sort("avg_10d", descending=True)
    print(f"\n  Top 25 状态 (按10日平均收益降序):")
    print(f"  {'factor':<10} {'state':<18} {'n':>6} {'5d':>8} {'10d':>8} {'max10':>8} {'min10':>8} {'win':>6} {'loss':>6}")
    for r in results_df.head(25).iter_rows(named=True):
        print(f"  {r['factor']:<10} {r['state']:<18} {r['n']:>6} "
              f"{r['avg_5d']*100:>+7.2f}% {r['avg_10d']*100:>+7.2f}% "
              f"{r['avg_max_10d']*100:>+7.2f}% {r['avg_min_10d']*100:>+7.2f}% "
              f"{r['win_rate']*100:>5.1f}% {r['loss_rate']*100:>5.1f}%")

    print(f"\n  Bottom 25 状态 (按10日平均收益升序, 这些是危险信号):")
    print(f"  {'factor':<10} {'state':<18} {'n':>6} {'5d':>8} {'10d':>8} {'max10':>8} {'min10':>8} {'win':>6} {'loss':>6}")
    for r in results_df.tail(25).iter_rows(named=True):
        print(f"  {r['factor']:<10} {r['state']:<18} {r['n']:>6} "
              f"{r['avg_5d']*100:>+7.2f}% {r['avg_10d']*100:>+7.2f}% "
              f"{r['avg_max_10d']*100:>+7.2f}% {r['avg_min_10d']*100:>+7.2f}% "
              f"{r['win_rate']*100:>5.1f}% {r['loss_rate']*100:>5.1f}%")

    # 保存
    results_df.write_parquet(str(OUTPUT_DIR / "signal_forward_returns.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'signal_forward_returns.parquet'}")

    # === 分析: 真正大涨股票的因子状态分布 ===
    print("\n" + "=" * 70)
    print(" 真正大涨股 (10日最大涨幅>10%) 的因子状态命中率")
    print("=" * 70)

    big_up = df_signal.filter(pl.col("fwd_max_10d") > 0.10)
    big_down = df_signal.filter(pl.col("fwd_min_10d") < -0.10)
    n_big_up = big_up.height
    n_big_down = big_down.height
    n_total = df_signal.height
    print(f"  样本: big_up={n_big_up} ({n_big_up/n_total*100:.1f}%), "
          f"big_down={n_big_down} ({n_big_down/n_total*100:.1f}%), "
          f"total={n_total}")

    print(f"\n  {'factor':<10} {'state':<18} {'up命中':>10} {'down命中':>12} {'区分度':>8} {'信号后10d':>10} {'信号后max':>10}")
    print(f"  {'-'*10} {'-'*18} {'-'*10} {'-'*12} {'-'*8} {'-'*10} {'-'*10}")
    sorted_results = []
    for factor, state, col in all_state_cols:
        hit_up = big_up.filter(pl.col(col)).height
        hit_down = big_down.filter(pl.col(col)).height
        rate_up = hit_up / n_big_up if n_big_up > 0 else 0
        rate_down = hit_down / n_big_down if n_big_down > 0 else 0
        discrimination = rate_up - rate_down

        # 信号触发后的平均收益
        hit_all = df_signal.filter(pl.col(col))
        if hit_all.height < 30:
            continue
        avg_ret_10d = hit_all["fwd_ret_10d"].mean()
        avg_max_10d = hit_all["fwd_max_10d"].mean()

        sorted_results.append({
            "factor": factor,
            "state": state,
            "hit_up": hit_up,
            "hit_down": hit_down,
            "rate_up": rate_up,
            "rate_down": rate_down,
            "discrimination": discrimination,
            "n_total": hit_all.height,
            "avg_ret_10d": avg_ret_10d,
            "avg_max_10d": avg_max_10d,
        })

    sorted_df = pl.DataFrame(sorted_results).sort("avg_ret_10d", descending=True)
    for r in sorted_df.head(25).iter_rows(named=True):
        print(f"  {r['factor']:<10} {r['state']:<18} "
              f"{r['hit_up']:>4}/{n_big_up}={r['rate_up']*100:>5.1f}% "
              f"{r['hit_down']:>4}/{n_big_down}={r['rate_down']*100:>5.1f}% "
              f"{r['discrimination']*100:>+7.1f}% "
              f"{r['avg_ret_10d']*100:>+8.2f}% "
              f"{r['avg_max_10d']*100:>+8.2f}%")

    sorted_df.write_parquet(str(OUTPUT_DIR / "signal_discrimination_v2.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'signal_discrimination_v2.parquet'}")


if __name__ == "__main__":
    main()
