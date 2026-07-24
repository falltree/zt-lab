"""50号: 长期趋势维度对真假反弹差异的影响研究

用户观察: V3 选中很多"长期向下趋势"的股票, 假反弹概率高.
         长期趋势向上时, 短期回调后反弹成功率更高.

研究维度:
  1. 长期回报: pre_ret_60d / pre_ret_120d / pre_ret_250d
     → 判断"长期趋势方向"
  2. 均线关系: close vs MA20/60/120/250 (close在均线上方=中期向上)
  3. 均线斜率: MA20/60/120 是否向上 (斜率>0)
  4. 多头排列: MA5 > MA20 > MA60 > MA120
  5. MA60 状态: close/MA60 比值, close/MA120 比值

分析方法:
  - 基础过滤 (pre_ret_5d<=-5% AND daily_ret>3%) 后,
    真反弹 (T+5d>=8%) vs 假反弹 (T+5d<=-5%) 在长期趋势特征上的差异
  - diff_std 排序 (|mean_diff|/pooled_std)
  - IC 排序 (特征 vs T+5d 收益)
  - 分组统计: 按长期趋势分组, 计算每组真反弹率/平均收益

输出: 50_long_term_trend_analysis.txt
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
REPORT_PATH = OUTPUT_DIR / "50_long_term_trend_analysis.txt"

WARMUP_DAYS = 450  # 至少覆盖 MA250 + 缓冲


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
    """加载日线 raw close + volume (含 warmup)"""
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
    """添加长期趋势特征 + 基础过滤特征 + label"""
    # ===== 基础过滤特征 =====
    for n in [1, 3, 5, 10, 20]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )
    df = df.with_columns(
        pl.col("close").pct_change().over("symbol").cast(pl.Float32).alias("daily_ret")
    )

    # ===== 长期回报 (新增) =====
    for n in [60, 120, 250]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )

    # ===== 均线 =====
    for n in [5, 20, 60, 120, 250]:
        df = df.with_columns(
            pl.col("close").rolling_mean(n).over("symbol").cast(pl.Float32).alias(f"ma{n}")
        )

    # ===== close/MA 比值 (距离均线的相对位置) =====
    for n in [20, 60, 120, 250]:
        df = df.with_columns(
            pl.when(pl.col(f"ma{n}") > 0)
            .then(pl.col("close") / pl.col(f"ma{n}"))
            .otherwise(1.0)
            .cast(pl.Float32).alias(f"close_over_ma{n}")
        )

    # ===== 均线斜率 (MA_prev vs MA_curr) =====
    for n in [20, 60, 120, 250]:
        # 5日前MA / 当前MA - 1 (斜率近似)
        df = df.with_columns(
            pl.when(pl.col(f"ma{n}").shift(5).over("symbol") > 0)
            .then(pl.col(f"ma{n}") / pl.col(f"ma{n}").shift(5).over("symbol") - 1.0)
            .otherwise(0.0)
            .cast(pl.Float32).alias(f"ma{n}_slope5")
        )

    # ===== 均线多头排列 (1=多头, 0=非多头) =====
    df = df.with_columns(
        (
            (pl.col("ma5") > pl.col("ma20")) &
            (pl.col("ma20") > pl.col("ma60")) &
            (pl.col("ma60") > pl.col("ma120"))
        ).cast(pl.Int8).alias("bullish_alignment")
    )

    # 简化多头排列 (MA5>MA20>MA60)
    df = df.with_columns(
        (
            (pl.col("ma5") > pl.col("ma20")) &
            (pl.col("ma20") > pl.col("ma60"))
        ).cast(pl.Int8).alias("bullish_alignment_short")
    )

    # ===== close 在 MA60/120 上方 =====
    df = df.with_columns(
        (pl.col("close") > pl.col("ma60")).cast(pl.Int8).alias("above_ma60"),
        (pl.col("close") > pl.col("ma120")).cast(pl.Int8).alias("above_ma120"),
        (pl.col("close") > pl.col("ma250")).cast(pl.Int8).alias("above_ma250"),
    )

    # ===== 未来5日收益 (label) =====
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )

    # ===== 量能特征 =====
    df = df.with_columns(
        pl.col("volume").rolling_mean(5).over("symbol").cast(pl.Float32).alias("_vol_ma5")
    )
    df = df.with_columns(
        pl.when(pl.col("_vol_ma5") > 0)
        .then(pl.col("volume") / pl.col("_vol_ma5"))
        .otherwise(1.0)
        .cast(pl.Float32).alias("vol_ratio")
    )
    df = df.drop("_vol_ma5")

    return df


def analyze_chunk(df_chunk):
    """分析一个chunk: 应用基础过滤, 返回样本"""
    df = df_chunk.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("daily_ret") > 0.03) &
        pl.col("fwd_ret_5d").is_not_null()
    )

    if df.is_empty():
        return df

    # 分类
    df = df.with_columns(
        pl.when(pl.col("fwd_ret_5d") >= 0.08).then(pl.lit("true"))
        .when(pl.col("fwd_ret_5d") <= -0.05).then(pl.lit("fake"))
        .otherwise(pl.lit("neutral"))
        .alias("rebound_type")
    )

    return df


def main():
    print("=" * 80)
    print("50号: 长期趋势维度对真假反弹差异的影响研究")
    print("=" * 80)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    print(f"\n分析范围: {start_date} ~ {end_date}")
    print(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    print(f"真反弹: T+5d >= 8%, 假反弹: T+5d <= -5%")
    print(f"\n研究维度: 长期回报 + 均线关系 + 均线斜率 + 多头排列")

    # 按月分块处理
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
        print(f"  [{chunk_num}/{total_chunks}] {y}-{m:02d} ({m_start} ~ {m_end})")

        # 加载当前月 + warmup
        df = load_raw_close(m_start, m_end)
        if df.is_empty():
            continue
        df = add_features(df)

        # 过滤到目标日期
        target_set = set(target_dates)
        df = df.filter(pl.col("date").is_in(list(target_set)))

        # 应用基础过滤
        df = analyze_chunk(df)
        if not df.is_empty():
            all_samples.append(df)

        del df
        gc.collect()

    if not all_samples:
        print("\n无样本, 退出.")
        return

    samples = pl.concat(all_samples, how="diagonal_relaxed")
    del all_samples
    gc.collect()

    print(f"\n总样本数: {len(samples)}")
    type_counts = samples.group_by("rebound_type").agg(pl.len().alias("n")).sort("n", descending=True)
    print(f"分类统计:")
    for row in type_counts.iter_rows(named=True):
        print(f"  {row['rebound_type']}: {row['n']}")

    true_df = samples.filter(pl.col("rebound_type") == "true")
    fake_df = samples.filter(pl.col("rebound_type") == "fake")
    neutral_df = samples.filter(pl.col("rebound_type") == "neutral")

    # ===== 特征列表 =====
    trend_features = [
        # 长期回报
        "pre_ret_60d", "pre_ret_120d", "pre_ret_250d",
        # 短期回报 (参考)
        "pre_ret_1d", "pre_ret_3d", "pre_ret_5d", "pre_ret_10d", "pre_ret_20d",
        # close/MA 比值
        "close_over_ma20", "close_over_ma60", "close_over_ma120", "close_over_ma250",
        # MA 斜率
        "ma20_slope5", "ma60_slope5", "ma120_slope5", "ma250_slope5",
        # 量能
        "vol_ratio", "daily_ret",
    ]

    binary_features = [
        "above_ma60", "above_ma120", "above_ma250",
        "bullish_alignment", "bullish_alignment_short",
    ]

    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append("50号: 长期趋势维度对真假反弹差异的影响研究")
    report_lines.append("=" * 100)
    report_lines.append(f"分析范围: {start_date} ~ {end_date}")
    report_lines.append(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    report_lines.append(f"真反弹: T+5d >= 8%, 假反弹: T+5d <= -5%")
    report_lines.append("")
    report_lines.append(f"总样本: {len(samples)}")
    for row in type_counts.iter_rows(named=True):
        report_lines.append(f"  {row['rebound_type']}: {row['n']} ({row['n']/len(samples)*100:.2f}%)")
    report_lines.append("")

    # ===== 一、连续特征: diff_std + IC =====
    report_lines.append("=" * 100)
    report_lines.append("一、连续特征: 真假反弹均值差异 + diff_std + IC")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append(f"{'特征':<25} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>12} {'diff_std':>10} {'IC':>10}")
    report_lines.append("-" * 100)

    feature_stats = []
    for f in trend_features:
        if f not in samples.columns:
            continue
        true_vals = true_df[f].drop_nulls()
        fake_vals = fake_df[f].drop_nulls()
        if len(true_vals) < 10 or len(fake_vals) < 10:
            continue

        t_mean = float(true_vals.mean())
        f_mean = float(fake_vals.mean())
        diff = t_mean - f_mean
        # pooled std
        t_std = float(true_vals.std()) if len(true_vals) > 1 else 0.0
        f_std = float(fake_vals.std()) if len(fake_vals) > 1 else 0.0
        pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std + f_std) > 0 else 1e-6
        diff_std = abs(diff) / pooled_std if pooled_std > 1e-6 else 0.0

        # IC (Spearman rank correlation vs fwd_ret_5d)
        all_vals = samples[f].drop_nulls()
        all_labels = samples.filter(pl.col(f).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 30:
            ic = float(np.corrcoef(
                all_vals.rank().to_numpy(),
                all_labels.rank().to_numpy()
            )[0, 1])
        else:
            ic = 0.0

        feature_stats.append((f, t_mean, f_mean, diff, diff_std, ic))
        report_lines.append(
            f"{f:<25} {t_mean:>12.4f} {f_mean:>12.4f} {diff:>+12.4f} {diff_std:>10.4f} {ic:>+10.4f}"
        )

    # 按 diff_std 排序
    report_lines.append("")
    report_lines.append("Top 10 特征 (按 diff_std 排序):")
    sorted_stats = sorted(feature_stats, key=lambda x: x[4], reverse=True)
    for i, (f, t, fk, d, ds, ic) in enumerate(sorted_stats[:10], 1):
        direction = "真>假" if d > 0 else "假>真"
        report_lines.append(f"  {i:>2}. {f:<25} diff_std={ds:.4f} IC={ic:+.4f} ({direction})")

    report_lines.append("")
    report_lines.append("Top 10 特征 (按 |IC| 排序):")
    sorted_ic = sorted(feature_stats, key=lambda x: abs(x[5]), reverse=True)
    for i, (f, t, fk, d, ds, ic) in enumerate(sorted_ic[:10], 1):
        direction = "正IC(高→真)" if ic > 0 else "负IC(低→真)"
        report_lines.append(f"  {i:>2}. {f:<25} IC={ic:+.4f} diff_std={ds:.4f} ({direction})")

    # ===== 二、二值特征: 真反弹占比差异 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("二、二值特征 (close在均线上方 / 多头排列): 真假反弹占比差异")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append(f"{'特征':<30} {'真反弹占比':>12} {'假反弹占比':>12} {'diff':>10} {'IC':>10}")
    report_lines.append("-" * 100)

    for f in binary_features:
        if f not in samples.columns:
            continue
        true_rate = float(true_df[f].mean()) if len(true_df) > 0 else 0.0
        fake_rate = float(fake_df[f].mean()) if len(fake_df) > 0 else 0.0
        diff = true_rate - fake_rate

        all_vals = samples[f].drop_nulls().cast(pl.Float32)
        all_labels = samples.filter(pl.col(f).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 30:
            ic = float(np.corrcoef(
                all_vals.rank().to_numpy(),
                all_labels.rank().to_numpy()
            )[0, 1])
        else:
            ic = 0.0

        report_lines.append(
            f"{f:<30} {true_rate:>12.4f} {fake_rate:>12.4f} {diff:>+10.4f} {ic:>+10.4f}"
        )

    # ===== 三、长期趋势分组统计 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("三、长期趋势分组统计: 每组的真反弹率/平均5日收益/样本数")
    report_lines.append("=" * 100)

    # 按 pre_ret_60d 分组
    report_lines.append("")
    report_lines.append("3.1 按 pre_ret_60d 分组 (近60日回报):")
    report_lines.append(f"{'区间':<25} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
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
        grp = samples.filter(cond)
        if len(grp) == 0:
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<25} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # 按 pre_ret_120d 分组
    report_lines.append("")
    report_lines.append("3.2 按 pre_ret_120d 分组 (近120日回报):")
    report_lines.append(f"{'区间':<25} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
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
        grp = samples.filter(cond)
        if len(grp) == 0:
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<25} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # 按 close vs MA60 分组
    report_lines.append("")
    report_lines.append("3.3 按 close vs MA60 关系分组:")
    report_lines.append(f"{'关系':<30} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
    report_lines.append("-" * 100)
    ma60_groups = [
        ("close << MA60 (close/MA60 <= 0.8)", pl.col("close_over_ma60") <= 0.80),
        ("close < MA60 (0.8 < ratio <= 0.95)", (pl.col("close_over_ma60") > 0.80) & (pl.col("close_over_ma60") <= 0.95)),
        ("close ≈ MA60 (0.95 < ratio <= 1.05)", (pl.col("close_over_ma60") > 0.95) & (pl.col("close_over_ma60") <= 1.05)),
        ("close > MA60 (1.05 < ratio <= 1.20)", (pl.col("close_over_ma60") > 1.05) & (pl.col("close_over_ma60") <= 1.20)),
        ("close >> MA60 (ratio > 1.20)", pl.col("close_over_ma60") > 1.20),
    ]
    for label, cond in ma60_groups:
        grp = samples.filter(cond)
        if len(grp) == 0:
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<30} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # 按 MA60 斜率分组
    report_lines.append("")
    report_lines.append("3.4 按 MA60 斜率分组 (5日前MA60 vs 当前MA60):")
    report_lines.append(f"{'关系':<35} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
    report_lines.append("-" * 100)
    slope_groups = [
        ("MA60 大幅下行 (slope <= -2%)", pl.col("ma60_slope5") <= -0.02),
        ("MA60 小幅下行 (-2% < slope <= 0)", (pl.col("ma60_slope5") > -0.02) & (pl.col("ma60_slope5") <= 0)),
        ("MA60 小幅上行 (0 < slope <= 2%)", (pl.col("ma60_slope5") > 0) & (pl.col("ma60_slope5") <= 0.02)),
        ("MA60 大幅上行 (slope > 2%)", pl.col("ma60_slope5") > 0.02),
    ]
    for label, cond in slope_groups:
        grp = samples.filter(cond)
        if len(grp) == 0:
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<35} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # 多头排列 vs 非多头排列
    report_lines.append("")
    report_lines.append("3.5 多头排列 vs 非多头排列:")
    report_lines.append(f"{'类型':<35} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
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
        grp = samples.filter(cond)
        if len(grp) == 0:
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<35} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # ===== 四、组合条件统计 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("四、组合条件统计 (V3过滤 vs V3+长期趋势过滤)")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append(f"{'条件':<55} {'样本数':>10} {'真反弹率':>10} {'假反弹率':>10} {'平均5d收益':>12} {'win_rate':>10}")
    report_lines.append("-" * 100)

    combos = [
        ("V3基础 (pre_ret_5d<=-5% AND daily_ret>3%)", pl.lit(True)),
        ("V3 + pre_ret_20d<=-10% (当前V3生产)", pl.col("pre_ret_20d") <= -0.10),
        ("V3 + pre_ret_60d > -15% (近60日跌幅<15%)", pl.col("pre_ret_60d") > -0.15),
        ("V3 + pre_ret_60d > 0% (近60日上涨)", pl.col("pre_ret_60d") > 0),
        ("V3 + pre_ret_120d > -10% (近120日跌幅<10%)", pl.col("pre_ret_120d") > -0.10),
        ("V3 + pre_ret_120d > 10% (近120日上涨>10%)", pl.col("pre_ret_120d") > 0.10),
        ("V3 + close > MA60", pl.col("above_ma60") == 1),
        ("V3 + close > MA120", pl.col("above_ma120") == 1),
        ("V3 + close > MA250", pl.col("above_ma250") == 1),
        ("V3 + MA60_slope5 > 0 (MA60上行)", pl.col("ma60_slope5") > 0),
        ("V3 + MA120_slope5 > 0 (MA120上行)", pl.col("ma120_slope5") > 0),
        ("V3 + 多头排列_short (MA5>MA20>MA60)", pl.col("bullish_alignment_short") == 1),
        ("V3 + 多头排列 (MA5>MA20>MA60>MA120)", pl.col("bullish_alignment") == 1),
        # V3生产 + 长期趋势向上组合
        ("V3生产 + close > MA60", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("above_ma60") == 1)),
        ("V3生产 + close > MA120", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("above_ma120") == 1)),
        ("V3生产 + MA60_slope5 > 0", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("ma60_slope5") > 0)),
        # 替代方案: 只用长期趋势向上过滤, 替换 pre_ret_20d<=-10%
        ("V3 + (close>MA60 AND MA60_slope>0)", (pl.col("above_ma60") == 1) & (pl.col("ma60_slope5") > 0)),
        ("V3 + (close>MA120 AND MA120_slope>0)", (pl.col("above_ma120") == 1) & (pl.col("ma120_slope5") > 0)),
        ("V3 + pre_ret_60d > -10%", pl.col("pre_ret_60d") > -0.10),
        # 注意: V3的pre_ret_20d<=-10% 与 close>MA60 可能互斥 (回撤20%很难在MA60上方)
        ("V3 + pre_ret_20d<=-10% AND close>MA60 (互斥?)", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("above_ma60") == 1)),
        ("V3 + pre_ret_20d<=-10% AND close>MA250 (互斥?)", (pl.col("pre_ret_20d") <= -0.10) & (pl.col("above_ma250") == 1)),
    ]
    for label, cond in combos:
        grp = samples.filter(cond)
        if len(grp) == 0:
            report_lines.append(f"{label:<55} {0:>10} {'N/A':>10} {'N/A':>10} {'N/A':>12} {'N/A':>10}")
            continue
        n = len(grp)
        true_rate = len(grp.filter(pl.col("rebound_type") == "true")) / n
        fake_rate = len(grp.filter(pl.col("rebound_type") == "fake")) / n
        mean_ret = float(grp["fwd_ret_5d"].mean())
        win_rate = len(grp.filter(pl.col("fwd_ret_5d") > 0)) / n
        report_lines.append(
            f"{label:<55} {n:>10} {true_rate:>10.4f} {fake_rate:>10.4f} {mean_ret:>+12.4f} {win_rate:>10.4f}"
        )

    # ===== 五、关键发现总结 =====
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("五、关键发现总结")
    report_lines.append("=" * 100)

    # 关键对比: V3基础 vs V3+长期趋势
    v3_base = samples
    v3_close_ma60 = samples.filter(pl.col("above_ma60") == 1)
    v3_close_ma120 = samples.filter(pl.col("above_ma120") == 1)
    v3_ma60_up = samples.filter(pl.col("ma60_slope5") > 0)
    v3_pre60d_neg10 = samples.filter(pl.col("pre_ret_60d") > -0.10)
    v3_pre120d_pos10 = samples.filter(pl.col("pre_ret_120d") > 0.10)

    def _summary(df, name):
        if len(df) == 0:
            return f"  {name}: 0样本"
        n = len(df)
        t_rate = len(df.filter(pl.col("rebound_type") == "true")) / n
        f_rate = len(df.filter(pl.col("rebound_type") == "fake")) / n
        m = float(df["fwd_ret_5d"].mean())
        w = len(df.filter(pl.col("fwd_ret_5d") > 0)) / n
        return f"  {name}: n={n}, 真反弹率={t_rate:.4f}, 假反弹率={f_rate:.4f}, mean5d={m:+.4f}, win={w:.4f}"

    report_lines.append("")
    report_lines.append("5.1 长期趋势过滤效果对比 (在基础过滤之上):")
    report_lines.append(_summary(v3_base, "V3基础 (无长期趋势过滤)              "))
    report_lines.append(_summary(v3_close_ma60, "V3基础 + close > MA60                "))
    report_lines.append(_summary(v3_close_ma120, "V3基础 + close > MA120               "))
    report_lines.append(_summary(v3_ma60_up, "V3基础 + MA60 斜率向上              "))
    report_lines.append(_summary(v3_pre60d_neg10, "V3基础 + pre_ret_60d > -10%           "))
    report_lines.append(_summary(v3_pre120d_pos10, "V3基础 + pre_ret_120d > 10% (120日上涨)"))

    # 关键对比: V3生产 (pre_ret_20d<=-10%) vs 替代方案
    v3_prod = samples.filter(pl.col("pre_ret_20d") <= -0.10)
    report_lines.append("")
    report_lines.append("5.2 V3生产过滤 vs 长期趋势替代方案:")
    report_lines.append(_summary(v3_prod, "V3生产 (pre_ret_20d <= -10%)           "))
    report_lines.append(_summary(v3_pre60d_neg10, "替代: pre_ret_60d > -10%               "))
    report_lines.append(_summary(v3_close_ma60, "替代: close > MA60                     "))
    report_lines.append(_summary(v3_close_ma120, "替代: close > MA120                    "))
    report_lines.append(_summary(v3_pre120d_pos10, "替代: pre_ret_120d > 10%               "))

    report_text = "\n".join(report_lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"\n报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
