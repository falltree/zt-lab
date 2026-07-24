"""51号: 长期趋势特征的分时段效果分析

50号发现 (全样本 2022-2026, 反直觉):
  - 长期下跌股票反弹成功率反而更高 (close<<MA60: 真反弹率69.13%)
  - 长期上涨股票反弹成功率反而更低 (close>MA60: 真反弹率17.53%)
  - V3生产 (pre_ret_20d<=-10%) 全样本最优: 真反弹率35.46%, mean5d=+6.17%

但用户观察 V3 近期表现差, 可能是 2026年6-7月出现反转.

本脚本: 分时段分析长期趋势特征的效果
  1. 按年分析 (2022/2023/2024/2025/2026)
  2. 聚焦 2026年6-7月 vs 其他时期
  3. 对比 V3生产 (pre_ret_20d<=-10%) vs V3基础 + 长期趋势向上 (close>MA60, MA60上行)
  4. 寻找近期最优的过滤策略
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "51_long_term_trend_by_period.txt"

WARMUP_DAYS = 450


def list_parquet_files(start, end, base_dir):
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


def load_raw_close(start_date, end_date, warmup_days=WARMUP_DAYS):
    warmup_start = start_date - timedelta(days=warmup_days)
    files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    df = df.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )
    df = df.sort(["symbol", "date"])
    return df


def add_features(df):
    # 基础过滤
    for n in [1, 3, 5, 10, 20]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )
    df = df.with_columns(
        pl.col("close").pct_change().over("symbol").cast(pl.Float32).alias("daily_ret")
    )
    # 长期回报
    for n in [60, 120, 250]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )
    # 均线
    for n in [5, 20, 60, 120, 250]:
        df = df.with_columns(
            pl.col("close").rolling_mean(n).over("symbol").cast(pl.Float32).alias(f"ma{n}")
        )
    # close/MA 比值
    for n in [20, 60, 120, 250]:
        df = df.with_columns(
            pl.when(pl.col(f"ma{n}") > 0)
            .then(pl.col("close") / pl.col(f"ma{n}"))
            .otherwise(1.0)
            .cast(pl.Float32).alias(f"close_over_ma{n}")
        )
    # MA 斜率
    for n in [20, 60, 120]:
        df = df.with_columns(
            pl.when(pl.col(f"ma{n}").shift(5).over("symbol") > 0)
            .then(pl.col(f"ma{n}") / pl.col(f"ma{n}").shift(5).over("symbol") - 1.0)
            .otherwise(0.0)
            .cast(pl.Float32).alias(f"ma{n}_slope5")
        )
    # 二值特征
    df = df.with_columns(
        (pl.col("close") > pl.col("ma60")).cast(pl.Int8).alias("above_ma60"),
        (pl.col("close") > pl.col("ma120")).cast(pl.Int8).alias("above_ma120"),
        (pl.col("close") > pl.col("ma250")).cast(pl.Int8).alias("above_ma250"),
    )
    df = df.with_columns(
        (
            (pl.col("ma5") > pl.col("ma20")) &
            (pl.col("ma20") > pl.col("ma60")) &
            (pl.col("ma60") > pl.col("ma120"))
        ).cast(pl.Int8).alias("bullish_alignment")
    )
    df = df.with_columns(
        (
            (pl.col("ma5") > pl.col("ma20")) &
            (pl.col("ma20") > pl.col("ma60"))
        ).cast(pl.Int8).alias("bullish_alignment_short")
    )

    # label
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )
    return df


def apply_base_filter(df):
    """应用基础过滤"""
    return df.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("daily_ret") > 0.03) &
        pl.col("fwd_ret_5d").is_not_null()
    )


def compute_stats(df, label=""):
    """计算一组样本的统计指标"""
    if len(df) == 0:
        return {"label": label, "n": 0}
    n = len(df)
    true_n = len(df.filter(pl.col("fwd_ret_5d") >= 0.08))
    fake_n = len(df.filter(pl.col("fwd_ret_5d") <= -0.05))
    mean_ret = float(df["fwd_ret_5d"].mean())
    win_rate = len(df.filter(pl.col("fwd_ret_5d") > 0)) / n
    big_up = len(df.filter(pl.col("fwd_ret_5d") >= 0.08)) / n
    big_dn = len(df.filter(pl.col("fwd_ret_5d") <= -0.05)) / n
    return {
        "label": label,
        "n": n,
        "true_rate": true_n / n,
        "fake_rate": fake_n / n,
        "mean_ret": mean_ret,
        "win_rate": win_rate,
        "big_up": big_up,
        "big_dn": big_dn,
    }


def format_stats(s):
    if s["n"] == 0:
        return f"{s['label']:<55} {0:>8} {'N/A':>10} {'N/A':>10} {'N/A':>12} {'N/A':>10}"
    return (f"{s['label']:<55} {s['n']:>8} {s['true_rate']:>10.4f} {s['fake_rate']:>10.4f} "
            f"{s['mean_ret']:>+12.4f} {s['win_rate']:>10.4f}")


def main():
    print("=" * 100)
    print("51号: 长期趋势特征的分时段效果分析")
    print("=" * 100)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    print(f"\n分析范围: {start_date} ~ {end_date}")
    print(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")

    # 按月分块加载
    cs_files = list_parquet_files(start_date, end_date, RAW_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df_d = pl.read_parquet(f, columns=["date"])
            for d in df_d["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted([d for d in all_dates if start_date <= d <= end_date])
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    all_samples = []
    chunk_num = 0
    total_chunks = len(month_to_dates)

    for (y, m), target_dates in sorted(month_to_dates.items()):
        chunk_num += 1
        m_start = target_dates[0]
        m_end = target_dates[-1]
        if chunk_num % 6 == 0:
            print(f"  [{chunk_num}/{total_chunks}] {y}-{m:02d}")

        df = load_raw_close(m_start, m_end)
        if df.is_empty():
            continue
        df = add_features(df)
        target_set = set(target_dates)
        df = df.filter(pl.col("date").is_in(list(target_set)))
        df = apply_base_filter(df)
        if not df.is_empty():
            all_samples.append(df)
        del df
        gc.collect()

    if not all_samples:
        print("\n无样本.")
        return

    samples = pl.concat(all_samples, how="diagonal_relaxed")
    del all_samples
    gc.collect()

    print(f"\n总样本数: {len(samples)}")

    # 添加时段标记
    samples = samples.with_columns(
        pl.col("date").dt.year().alias("year")
    )
    samples = samples.with_columns(
        pl.when(
            (pl.col("date") >= date(2026, 6, 1)) & (pl.col("date") <= date(2026, 7, 17))
        ).then(pl.lit("2026_6_7"))
        .when(pl.col("year") == 2026).then(pl.lit("2026_other"))
        .when(pl.col("year") == 2025).then(pl.lit("2025"))
        .when(pl.col("year") == 2024).then(pl.lit("2024"))
        .when(pl.col("year") == 2023).then(pl.lit("2023"))
        .when(pl.col("year") == 2022).then(pl.lit("2022"))
        .otherwise(pl.lit("other"))
        .alias("period")
    )

    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append("51号: 长期趋势特征的分时段效果分析")
    report_lines.append("=" * 100)
    report_lines.append(f"分析范围: {start_date} ~ {end_date}")
    report_lines.append(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    report_lines.append(f"总样本: {len(samples)}")
    report_lines.append("")

    # ===== 一、按年统计 V3生产 (pre_ret_20d<=-10%) vs 替代方案 =====
    report_lines.append("=" * 100)
    report_lines.append("一、按年统计: V3生产 (pre_ret_20d<=-10%) vs 长期趋势替代方案")
    report_lines.append("=" * 100)
    report_lines.append("")

    periods = ["2022", "2023", "2024", "2025", "2026_other", "2026_6_7"]

    # 各方案的过滤条件
    schemes = [
        ("V3基础 (无长期过滤)", pl.lit(True)),
        ("V3生产 (pre_ret_20d<=-10%)", pl.col("pre_ret_20d") <= -0.10),
        ("替代1: close>MA60", pl.col("above_ma60") == 1),
        ("替代2: close>MA120", pl.col("above_ma120") == 1),
        ("替代3: MA60上行", pl.col("ma60_slope5") > 0),
        ("替代4: MA120上行", pl.col("ma120_slope5") > 0),
        ("替代5: pre_ret_60d>-15%", pl.col("pre_ret_60d") > -0.15),
        ("替代6: pre_ret_120d>-15%", pl.col("pre_ret_120d") > -0.15),
        ("替代7: 多头排列_short", pl.col("bullish_alignment_short") == 1),
        ("组合A: pre_ret_20d<=-10% AND MA60上行", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("ma60_slope5") > 0)),
        ("组合B: pre_ret_20d<=-10% AND MA120上行", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("ma120_slope5") > 0)),
        ("组合C: pre_ret_20d<=-10% AND close>MA250", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("above_ma250") == 1)),
    ]

    for period in periods:
        period_df = samples.filter(pl.col("period") == period)
        if len(period_df) == 0:
            continue
        report_lines.append(f"--- {period} (n={len(period_df)}) ---")
        report_lines.append(f"{'方案':<55} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win_rate':>10}")
        report_lines.append("-" * 100)
        for name, cond in schemes:
            grp = period_df.filter(cond)
            s = compute_stats(grp, name)
            report_lines.append(format_stats(s))
        report_lines.append("")

    # ===== 二、2026年6-7月详细分析: 长期趋势分组 =====
    report_lines.append("=" * 100)
    report_lines.append("二、2026年6-7月详细分析: 长期趋势分组 (重点观察是否反转)")
    report_lines.append("=" * 100)

    df_2026_67 = samples.filter(pl.col("period") == "2026_6_7")
    report_lines.append(f"\n2026年6-7月样本数: {len(df_2026_67)}")

    # 2.1 close vs MA60 分组
    report_lines.append("")
    report_lines.append("2.1 2026年6-7月 按 close vs MA60 分组:")
    report_lines.append(f"{'关系':<40} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win':>10}")
    report_lines.append("-" * 100)
    ma60_groups = [
        ("close << MA60 (ratio<=0.8)", pl.col("close_over_ma60") <= 0.80),
        ("close < MA60 (0.8<ratio<=0.95)", (pl.col("close_over_ma60") > 0.80) & (pl.col("close_over_ma60") <= 0.95)),
        ("close ≈ MA60 (0.95<ratio<=1.05)", (pl.col("close_over_ma60") > 0.95) & (pl.col("close_over_ma60") <= 1.05)),
        ("close > MA60 (1.05<ratio<=1.20)", (pl.col("close_over_ma60") > 1.05) & (pl.col("close_over_ma60") <= 1.20)),
        ("close >> MA60 (ratio>1.20)", pl.col("close_over_ma60") > 1.20),
    ]
    for label, cond in ma60_groups:
        s = compute_stats(df_2026_67.filter(cond), label)
        report_lines.append(format_stats(s))

    # 2.2 MA60 斜率分组
    report_lines.append("")
    report_lines.append("2.2 2026年6-7月 按 MA60 斜率分组:")
    report_lines.append(f"{'关系':<40} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win':>10}")
    report_lines.append("-" * 100)
    slope_groups = [
        ("MA60 大幅下行 (slope<=-2%)", pl.col("ma60_slope5") <= -0.02),
        ("MA60 小幅下行 (-2%<slope<=0)", (pl.col("ma60_slope5") > -0.02) & (pl.col("ma60_slope5") <= 0)),
        ("MA60 小幅上行 (0<slope<=2%)", (pl.col("ma60_slope5") > 0) & (pl.col("ma60_slope5") <= 0.02)),
        ("MA60 大幅上行 (slope>2%)", pl.col("ma60_slope5") > 0.02),
    ]
    for label, cond in slope_groups:
        s = compute_stats(df_2026_67.filter(cond), label)
        report_lines.append(format_stats(s))

    # 2.3 pre_ret_60d 分组
    report_lines.append("")
    report_lines.append("2.3 2026年6-7月 按 pre_ret_60d 分组:")
    report_lines.append(f"{'区间':<40} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win':>10}")
    report_lines.append("-" * 100)
    bins_60d = [
        ("pre_ret_60d <= -30%", pl.col("pre_ret_60d") <= -0.30),
        ("-30% < pre_ret_60d <= -15%", (pl.col("pre_ret_60d") > -0.30) & (pl.col("pre_ret_60d") <= -0.15)),
        ("-15% < pre_ret_60d <= -5%", (pl.col("pre_ret_60d") > -0.15) & (pl.col("pre_ret_60d") <= -0.05)),
        ("-5% < pre_ret_60d <= 5%", (pl.col("pre_ret_60d") > -0.05) & (pl.col("pre_ret_60d") <= 0.05)),
        ("5% < pre_ret_60d <= 20%", (pl.col("pre_ret_60d") > 0.05) & (pl.col("pre_ret_60d") <= 0.20)),
        ("20% < pre_ret_60d <= 50%", (pl.col("pre_ret_60d") > 0.20) & (pl.col("pre_ret_60d") <= 0.50)),
        ("pre_ret_60d > 50%", pl.col("pre_ret_60d") > 0.50),
    ]
    for label, cond in bins_60d:
        s = compute_stats(df_2026_67.filter(cond), label)
        report_lines.append(format_stats(s))

    # 2.4 pre_ret_120d 分组
    report_lines.append("")
    report_lines.append("2.4 2026年6-7月 按 pre_ret_120d 分组:")
    report_lines.append(f"{'区间':<40} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win':>10}")
    report_lines.append("-" * 100)
    bins_120d = [
        ("pre_ret_120d <= -40%", pl.col("pre_ret_120d") <= -0.40),
        ("-40% < pre_ret_120d <= -20%", (pl.col("pre_ret_120d") > -0.40) & (pl.col("pre_ret_120d") <= -0.20)),
        ("-20% < pre_ret_120d <= -5%", (pl.col("pre_ret_120d") > -0.20) & (pl.col("pre_ret_120d") <= -0.05)),
        ("-5% < pre_ret_120d <= 10%", (pl.col("pre_ret_120d") > -0.05) & (pl.col("pre_ret_120d") <= 0.10)),
        ("10% < pre_ret_120d <= 30%", (pl.col("pre_ret_120d") > 0.10) & (pl.col("pre_ret_120d") <= 0.30)),
        ("30% < pre_ret_120d <= 60%", (pl.col("pre_ret_120d") > 0.30) & (pl.col("pre_ret_120d") <= 0.60)),
        ("pre_ret_120d > 60%", pl.col("pre_ret_120d") > 0.60),
    ]
    for label, cond in bins_120d:
        s = compute_stats(df_2026_67.filter(cond), label)
        report_lines.append(format_stats(s))

    # 2.5 多头排列
    report_lines.append("")
    report_lines.append("2.5 2026年6-7月 多头排列 vs 非多头排列:")
    report_lines.append(f"{'类型':<40} {'n':>8} {'真反弹率':>10} {'假反弹率':>10} {'mean5d':>12} {'win':>10}")
    report_lines.append("-" * 100)
    align_groups = [
        ("多头排列 (MA5>MA20>MA60>MA120)", pl.col("bullish_alignment") == 1),
        ("非多头排列", pl.col("bullish_alignment") == 0),
        ("短多头 (MA5>MA20>MA60)", pl.col("bullish_alignment_short") == 1),
        ("短非多头", pl.col("bullish_alignment_short") == 0),
        ("close > MA60", pl.col("above_ma60") == 1),
        ("close <= MA60", pl.col("above_ma60") == 0),
        ("close > MA120", pl.col("above_ma120") == 1),
        ("close <= MA120", pl.col("above_ma120") == 0),
        ("close > MA250", pl.col("above_ma250") == 1),
        ("close <= MA250", pl.col("above_ma250") == 0),
    ]
    for label, cond in align_groups:
        s = compute_stats(df_2026_67.filter(cond), label)
        report_lines.append(format_stats(s))

    # ===== 三、关键对比: V3生产 vs 长期趋势向上 在 2026年6-7月 vs 其他年份 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("三、关键对比: V3生产 vs 长期趋势向上 (各年份)")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append("目的: 验证用户观察 — 2026年6-7月长期下跌股票反弹失败, 长期上涨股票反弹更好")
    report_lines.append("")

    key_schemes = [
        ("V3基础 (无过滤)", pl.lit(True)),
        ("V3生产 (pre_ret_20d<=-10%)", pl.col("pre_ret_20d") <= -0.10),
        ("V3基础 + close>MA60", pl.col("above_ma60") == 1),
        ("V3基础 + close>MA120", pl.col("above_ma120") == 1),
        ("V3基础 + MA60上行", pl.col("ma60_slope5") > 0),
        ("V3基础 + pre_ret_60d>0 (60日上涨)", pl.col("pre_ret_60d") > 0),
        ("V3基础 + pre_ret_120d>0 (120日上涨)", pl.col("pre_ret_120d") > 0),
        ("V3基础 + pre_ret_250d>0 (250日上涨)", pl.col("pre_ret_250d") > 0),
        ("V3基础 + 多头排列_short", pl.col("bullish_alignment_short") == 1),
    ]

    header = f"{'年份':<10}"
    for name, _ in key_schemes:
        header += f" | {name[:25]:<25}"
    report_lines.append(header)
    report_lines.append("-" * (10 + len(key_schemes) * 28))

    for period in periods:
        period_df = samples.filter(pl.col("period") == period)
        if len(period_df) == 0:
            continue
        line = f"{period:<10}"
        for name, cond in key_schemes:
            grp = period_df.filter(cond)
            s = compute_stats(grp, name)
            if s["n"] == 0:
                line += f" | {'n=0':<25}"
            else:
                line += f" | n={s['n']:>4} m={s['mean_ret']*100:+5.2f}%"
        report_lines.append(line)

    # ===== 四、关键发现总结 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("四、关键发现总结")
    report_lines.append("=" * 100)

    # 计算各年份 V3生产 vs close>MA60 的对比
    report_lines.append("")
    report_lines.append("4.1 各年份 V3生产 (pre_ret_20d<=-10%) vs close>MA60 对比:")
    report_lines.append(f"{'年份':<12} {'V3生产 n':>10} {'V3生产 mean':>14} {'close>MA60 n':>14} {'close>MA60 mean':>18} {'差异':>10}")
    report_lines.append("-" * 100)
    for period in periods:
        period_df = samples.filter(pl.col("period") == period)
        if len(period_df) == 0:
            continue
        v3_prod = period_df.filter(pl.col("pre_ret_20d") <= -0.10)
        close_ma60 = period_df.filter(pl.col("above_ma60") == 1)
        v3_s = compute_stats(v3_prod, "V3生产")
        cm_s = compute_stats(close_ma60, "close>MA60")
        if v3_s["n"] == 0 or cm_s["n"] == 0:
            report_lines.append(f"{period:<12} {v3_s['n']:>10} {'N/A':>14} {cm_s['n']:>14} {'N/A':>18} {'N/A':>10}")
        else:
            diff = v3_s["mean_ret"] - cm_s["mean_ret"]
            winner = "V3生产优" if diff > 0 else "close>MA60优"
            report_lines.append(
                f"{period:<12} {v3_s['n']:>10} {v3_s['mean_ret']:>+14.4f} {cm_s['n']:>14} {cm_s['mean_ret']:>+18.4f} {diff:>+10.4f} ({winner})"
            )

    report_lines.append("")
    report_lines.append("4.2 各年份 V3生产 (pre_ret_20d<=-10%) vs 多头排列对比:")
    report_lines.append(f"{'年份':<12} {'V3生产 n':>10} {'V3生产 mean':>14} {'多头排列 n':>14} {'多头排列 mean':>18} {'差异':>10}")
    report_lines.append("-" * 100)
    for period in periods:
        period_df = samples.filter(pl.col("period") == period)
        if len(period_df) == 0:
            continue
        v3_prod = period_df.filter(pl.col("pre_ret_20d") <= -0.10)
        bull = period_df.filter(pl.col("bullish_alignment_short") == 1)
        v3_s = compute_stats(v3_prod, "V3生产")
        b_s = compute_stats(bull, "多头排列")
        if v3_s["n"] == 0 or b_s["n"] == 0:
            report_lines.append(f"{period:<12} {v3_s['n']:>10} {'N/A':>14} {b_s['n']:>14} {'N/A':>18} {'N/A':>10}")
        else:
            diff = v3_s["mean_ret"] - b_s["mean_ret"]
            winner = "V3生产优" if diff > 0 else "多头排列优"
            report_lines.append(
                f"{period:<12} {v3_s['n']:>10} {v3_s['mean_ret']:>+14.4f} {b_s['n']:>14} {b_s['mean_ret']:>+18.4f} {diff:>+10.4f} ({winner})"
            )

    report_text = "\n".join(report_lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"\n报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
