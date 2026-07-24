"""47号: 真假反弹因子状态变化趋势差异研究

核心目标:
  基础过滤 (pre_ret_5d<=-5% AND daily_ret>3%) 命中后,
  真反弹 (T+5d>=8%) vs 假反弹 (T+5d<=-5%) 在因子状态变化趋势上的差异.

研究维度:
  1. 回撤特征: pre_ret_1d/3d/5d/10d/20d (不同窗口回撤深度)
  2. 反弹强度: daily_ret, daily_ret/|pre_ret_5d| (反弹力度比)
  3. 量能特征: vol_ratio(当日量/5日均量), vol_change_3d
  4. 日线33因子 T日值 + T-1→T变化 + T-3→T变化
  5. 60min EOD 4因子 T日值 + T-1→T变化
  6. 因子6状态分布 (T日) + 状态变化 (T-1→T)

输出:
  - diff_std 排名 (真 vs 假, |mean_diff|/pooled_std)
  - IC 排名 (特征 vs T+5d 收益)
  - 因子状态分布对比
  - 关键发现总结
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path
from datetime import date, timedelta, time as dtime
from collections import defaultdict

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# 全部33个日线因子
ALL_DAILY_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 60min EOD 因子 (vtype V2 使用的4个 + 额外几个有潜力的)
MIN60_FACTORS = ["rsi1", "vol", "cci", "macd", "k", "qd", "dif"]

# 状态 Z 值
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

ROLL_WINDOW_D = 120
ROLL_WINDOW_M = 20

WARMUP_DAYS = 400

OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "47_true_vs_fake_rebound.txt"
PARQUET_PATH = OUTPUT_DIR / "47_features.parquet"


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


def load_chunk(start_date, end_date, warmup_days=WARMUP_DAYS):
    """加载一个chunk: 日线CS(33因子) + 60min EOD + raw close/volume"""
    warmup_start = start_date - timedelta(days=warmup_days)

    # 日线CS
    cs_files = list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    daily_cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_DAILY_FACTORS)
    daily_cs = daily_cs.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    # 60min EOD
    m60_files = list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    m60_dfs = []
    for f in m60_files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + MIN60_FACTORS)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({f: f"m_{f}" for f in MIN60_FACTORS})
            m60_dfs.append(m60)
        except Exception:
            continue
    if not m60_dfs:
        return pl.DataFrame()
    min60_eod = pl.concat(m60_dfs, how="diagonal_relaxed")
    min60_eod = min60_eod.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    # raw close + volume
    raw_files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    # Join
    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    df = df.sort(["symbol", "date"])

    del daily_cs, min60_eod, raw
    gc.collect()
    return df


def add_features(df):
    """添加所有特征列"""

    # ===== 1. 回撤特征 =====
    for n in [1, 3, 5, 10, 20]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )

    # ===== 2. 反弹强度 =====
    df = df.with_columns(
        pl.col("close").pct_change().over("symbol").cast(pl.Float32).alias("daily_ret")
    )
    # 反弹力度比 = daily_ret / |pre_ret_5d| (当日反弹占前期跌幅的比例)
    df = df.with_columns(
        pl.when(pl.col("pre_ret_5d").abs() > 1e-8)
        .then(pl.col("daily_ret") / (-pl.col("pre_ret_5d")))
        .otherwise(0.0)
        .cast(pl.Float32).alias("rebound_ratio")
    )

    # ===== 3. 量能特征 =====
    # vol_ratio = 当日量 / 5日均量
    df = df.with_columns(
        pl.col("volume").rolling_mean(5).over("symbol").cast(pl.Float32).alias("_vol_ma5")
    )
    df = df.with_columns(
        pl.when(pl.col("_vol_ma5") > 0)
        .then(pl.col("volume") / pl.col("_vol_ma5"))
        .otherwise(1.0)
        .cast(pl.Float32).alias("vol_ratio")
    )
    # vol_change_3d = 当日量 / 3日前量
    df = df.with_columns(
        pl.when(pl.col("volume").shift(3).over("symbol") > 0)
        .then(pl.col("volume") / pl.col("volume").shift(3).over("symbol"))
        .otherwise(1.0)
        .cast(pl.Float32).alias("vol_change_3d")
    )
    df = df.drop("_vol_ma5")

    # ===== 4. 日线因子 T-1→T 变化, T-3→T 变化 =====
    for f in ALL_DAILY_FACTORS:
        c = pl.col(f)
        df = df.with_columns(c.shift(1).over("symbol").cast(pl.Float32).alias(f"_d_prev1_{f}"))
        df = df.with_columns(c.shift(3).over("symbol").cast(pl.Float32).alias(f"_d_prev3_{f}"))
        # T-1→T 变化
        df = df.with_columns(
            (c - pl.col(f"_d_prev1_{f}")).cast(pl.Float32).alias(f"d_delta1_{f}")
        )
        # T-3→T 变化
        df = df.with_columns(
            (c - pl.col(f"_d_prev3_{f}")).cast(pl.Float32).alias(f"d_delta3_{f}")
        )

    # ===== 5. 60min 因子 T-1→T 变化 =====
    for f in MIN60_FACTORS:
        c = pl.col(f"m_{f}")
        df = df.with_columns(c.shift(1).over("symbol").cast(pl.Float32).alias(f"_m_prev1_{f}"))
        df = df.with_columns(
            (c - pl.col(f"_m_prev1_{f}")).cast(pl.Float32).alias(f"m_delta1_{f}")
        )

    # ===== 6. 日线因子 rolling 分位 + 6状态 =====
    for f in ALL_DAILY_FACTORS:
        c = pl.col(f)
        rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{f}"),
        ])

    # 60min 因子 rolling 分位
    for f in MIN60_FACTORS:
        c = pl.col(f"m_{f}")
        rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{f}"),
        ])

    return df


def compute_factor_states(df):
    """计算日线+60min因子的6状态 (返回状态字符串列)"""
    # 日线因子状态
    for f in ALL_DAILY_FACTORS:
        val = pl.col(f)
        p10 = pl.col(f"_d_p10_{f}")
        p30 = pl.col(f"_d_p30_{f}")
        p70 = pl.col(f"_d_p70_{f}")
        p90 = pl.col(f"_d_p90_{f}")
        prev1 = pl.col(f"_d_prev1_{f}")
        state = (
            pl.when(val.is_null() | p10.is_null()).then(None)
            .when(val <= p10).then(pl.lit("extreme_low"))
            .when(val >= p90).then(pl.lit("extreme_high"))
            .when((prev1 < p30) & (val >= p30)).then(pl.lit("break_up_p30"))
            .when((prev1 >= p70) & (val < p70)).then(pl.lit("break_down_p70"))
            .when(val > prev1).then(pl.lit("trend_up"))
            .otherwise(pl.lit("trend_dn"))
        )
        df = df.with_columns(state.alias(f"d_state_{f}"))

    # 60min 因子状态
    for f in MIN60_FACTORS:
        val = pl.col(f"m_{f}")
        p10 = pl.col(f"_m_p10_{f}")
        p30 = pl.col(f"_m_p30_{f}")
        p70 = pl.col(f"_m_p70_{f}")
        p90 = pl.col(f"_m_p90_{f}")
        prev1 = pl.col(f"_m_prev1_{f}")
        state = (
            pl.when(val.is_null() | p10.is_null()).then(None)
            .when(val <= p10).then(pl.lit("extreme_low"))
            .when(val >= p90).then(pl.lit("extreme_high"))
            .when((prev1 < p30) & (val >= p30)).then(pl.lit("break_up_p30"))
            .when((prev1 >= p70) & (val < p70)).then(pl.lit("break_down_p70"))
            .when(val > prev1).then(pl.lit("trend_up"))
            .otherwise(pl.lit("trend_dn"))
        )
        df = df.with_columns(state.alias(f"m_state_{f}"))

    return df


def main():
    print("=" * 80)
    print("47号: 真假反弹因子状态变化趋势差异研究")
    print("=" * 80)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    print(f"\n分析范围: {start_date} ~ {end_date}")
    print(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    print(f"真反弹: T+5d >= 8%, 假反弹: T+5d <= -5%")

    # 按月分块处理
    month_to_dates = defaultdict(list)
    # 先扫描所有交易日
    cs_files = list_parquet_files(start_date, end_date, CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df_d = pl.read_parquet(f, columns=["date"])
            for d in df_d["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted([d for d in all_dates if start_date <= d <= end_date])
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    all_features = []
    chunk_num = 0
    total_chunks = len(month_to_dates)

    for (yr, mo), dates in sorted(month_to_dates.items()):
        chunk_num += 1
        chunk_start = dates[0]
        chunk_end = dates[-1]
        if chunk_num % 6 == 0:
            print(f"  [{chunk_num}/{total_chunks}] {yr}-{mo:02d}...")

        try:
            df = load_chunk(chunk_start, chunk_end)
            if df.is_empty():
                continue

            df = add_features(df)

            # 计算T+5d收益 (需要往后5天的close)
            df = df.with_columns(
                ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
                .cast(pl.Float32).alias("fwd_ret_5d")
            )

            # 基础过滤
            filtered = df.filter(
                (pl.col("pre_ret_5d") <= -0.05) &
                (pl.col("daily_ret") > 0.03) &
                (pl.col("fwd_ret_5d").is_not_null())
            )

            if not filtered.is_empty():
                all_features.append(filtered)

            del df
            gc.collect()
        except Exception as e:
            print(f"    ERROR {yr}-{mo}: {e}")
            continue

    if not all_features:
        print("无数据!")
        return

    # 合并
    print(f"\n合并所有chunk...")
    features = pl.concat(all_features, how="diagonal_relaxed")
    print(f"基础过滤命中: {len(features):,} 行")

    # 释放中间变量
    del all_features
    gc.collect()

    # 划分真假反弹
    true_rebound = features.filter(pl.col("fwd_ret_5d") >= 0.08)
    fake_rebound = features.filter(pl.col("fwd_ret_5d") <= -0.05)
    neutral = features.filter((pl.col("fwd_ret_5d") > -0.05) & (pl.col("fwd_ret_5d") < 0.08))

    print(f"\n样本划分:")
    print(f"  真反弹 (T+5d>=8%):  {len(true_rebound):,} ({len(true_rebound)/len(features)*100:.1f}%)")
    print(f"  假反弹 (T+5d<=-5%): {len(fake_rebound):,} ({len(fake_rebound)/len(features)*100:.1f}%)")
    print(f"  中性:               {len(neutral):,} ({len(neutral)/len(features)*100:.1f}%)")
    print(f"  T+5d mean:          {features['fwd_ret_5d'].mean()*100:.2f}%")

    # ===== 分析1: 回撤/反弹/量能特征 diff_std =====
    print(f"\n{'='*80}")
    print("一、回撤/反弹/量能特征 diff_std (真 vs 假)")
    print(f"{'='*80}")

    basic_features = [
        "pre_ret_1d", "pre_ret_3d", "pre_ret_5d", "pre_ret_10d", "pre_ret_20d",
        "daily_ret", "rebound_ratio", "vol_ratio", "vol_change_3d",
    ]

    lines = []
    lines.append("=" * 100)
    lines.append(" 47号: 真假反弹因子状态变化趋势差异研究")
    lines.append("=" * 100)
    lines.append(f"分析范围: {start_date} ~ {end_date}")
    lines.append(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    lines.append(f"真反弹 (T+5d>=8%):  {len(true_rebound):,} ({len(true_rebound)/len(features)*100:.1f}%)")
    lines.append(f"假反弹 (T+5d<=-5%): {len(fake_rebound):,} ({len(fake_rebound)/len(features)*100:.1f}%)")
    lines.append(f"中性:               {len(neutral):,} ({len(neutral)/len(features)*100:.1f}%)")
    lines.append(f"T+5d mean:          {features['fwd_ret_5d'].mean()*100:.2f}%")
    lines.append("")

    lines.append("=" * 100)
    lines.append("一、回撤/反弹/量能特征 diff_std (真 vs 假)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'feature':<20} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>10} {'pooled_std':>12} {'diff_std':>10} {'IC':>10}")
    lines.append("  " + "-" * 90)

    results = []
    for feat in basic_features:
        t_vals = true_rebound[feat].drop_nulls()
        f_vals = fake_rebound[feat].drop_nulls()
        if len(t_vals) == 0 or len(f_vals) == 0:
            continue
        t_mean = t_vals.mean()
        f_mean = f_vals.mean()
        diff = t_mean - f_mean
        t_std = t_vals.std()
        f_std = f_vals.std()
        pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std and f_std) else 1e-8
        diff_std = abs(diff) / pooled_std if pooled_std > 1e-8 else 0

        # IC (全样本, 特征 vs fwd_ret_5d)
        all_vals = features[feat].drop_nulls()
        all_fwd = features.filter(pl.col(feat).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 10 and all_vals.std() > 1e-8:
            ic = float(np.corrcoef(all_vals.to_numpy(), all_fwd.to_numpy())[0, 1])
        else:
            ic = 0.0

        results.append((feat, t_mean, f_mean, diff, pooled_std, diff_std, ic))

    results.sort(key=lambda x: x[5], reverse=True)
    for feat, t_m, f_m, diff, pstd, dstd, ic in results:
        lines.append(f"  {feat:<20} {t_m:>11.4f} {f_m:>11.4f} {diff:>9.4f} {pstd:>11.4f} {dstd:>9.3f} {ic:>9.4f}")

    lines.append("")

    # ===== 分析2: 日线因子 T日值 diff_std =====
    print(f"\n{'='*80}")
    print("二、日线因子 T日值 diff_std (真 vs 假) — Top 20")
    print(f"{'='*80}")

    lines.append("=" * 100)
    lines.append("二、日线因子 T日值 diff_std (真 vs 假) — Top 20")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'factor':<15} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>10} {'diff_std':>10} {'IC':>10}")
    lines.append("  " + "-" * 75)

    d_results = []
    for f in ALL_DAILY_FACTORS:
        t_vals = true_rebound[f].drop_nulls()
        f_vals = fake_rebound[f].drop_nulls()
        if len(t_vals) == 0 or len(f_vals) == 0:
            continue
        t_mean = t_vals.mean()
        f_mean = f_vals.mean()
        diff = t_mean - f_mean
        t_std = t_vals.std()
        f_std = f_vals.std()
        pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std and f_std) else 1e-8
        diff_std = abs(diff) / pooled_std if pooled_std > 1e-8 else 0

        all_vals = features[f].drop_nulls()
        all_fwd = features.filter(pl.col(f).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 10 and all_vals.std() > 1e-8:
            ic = float(np.corrcoef(all_vals.to_numpy(), all_fwd.to_numpy())[0, 1])
        else:
            ic = 0.0

        d_results.append((f, t_mean, f_mean, diff, diff_std, ic))

    d_results.sort(key=lambda x: x[4], reverse=True)
    for f, t_m, f_m, diff, dstd, ic in d_results[:20]:
        direction = "偏高" if diff > 0 else "偏低"
        lines.append(f"  {f:<15} {t_m:>11.4f} {f_m:>11.4f} {diff:>9.4f} {dstd:>9.3f} {ic:>9.4f}  {direction}")

    lines.append("")

    # ===== 分析3: 日线因子 T-1→T 变化 diff_std =====
    print(f"\n{'='*80}")
    print("三、日线因子 T-1→T 变化 diff_std (真 vs 假) — Top 20")
    print(f"{'='*80}")

    lines.append("=" * 100)
    lines.append("三、日线因子 T-1→T 变化 (d_delta1) diff_std — Top 20")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'factor':<15} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>10} {'diff_std':>10} {'IC':>10}")
    lines.append("  " + "-" * 75)

    d1_results = []
    for f in ALL_DAILY_FACTORS:
        col = f"d_delta1_{f}"
        t_vals = true_rebound[col].drop_nulls()
        f_vals = fake_rebound[col].drop_nulls()
        if len(t_vals) == 0 or len(f_vals) == 0:
            continue
        t_mean = t_vals.mean()
        f_mean = f_vals.mean()
        diff = t_mean - f_mean
        t_std = t_vals.std()
        f_std = f_vals.std()
        pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std and f_std) else 1e-8
        diff_std = abs(diff) / pooled_std if pooled_std > 1e-8 else 0

        all_vals = features[col].drop_nulls()
        all_fwd = features.filter(pl.col(col).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 10 and all_vals.std() > 1e-8:
            ic = float(np.corrcoef(all_vals.to_numpy(), all_fwd.to_numpy())[0, 1])
        else:
            ic = 0.0

        d1_results.append((f, t_mean, f_mean, diff, diff_std, ic))

    d1_results.sort(key=lambda x: x[4], reverse=True)
    for f, t_m, f_m, diff, dstd, ic in d1_results[:20]:
        direction = "偏高" if diff > 0 else "偏低"
        lines.append(f"  d_delta1_{f:<10} {t_m:>11.4f} {f_m:>11.4f} {diff:>9.4f} {dstd:>9.3f} {ic:>9.4f}  {direction}")

    lines.append("")

    # ===== 分析4: 日线因子 T-3→T 变化 diff_std =====
    print(f"\n{'='*80}")
    print("四、日线因子 T-3→T 变化 diff_std (真 vs 假) — Top 20")
    print(f"{'='*80}")

    lines.append("=" * 100)
    lines.append("四、日线因子 T-3→T 变化 (d_delta3) diff_std — Top 20")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'factor':<15} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>10} {'diff_std':>10} {'IC':>10}")
    lines.append("  " + "-" * 75)

    d3_results = []
    for f in ALL_DAILY_FACTORS:
        col = f"d_delta3_{f}"
        t_vals = true_rebound[col].drop_nulls()
        f_vals = fake_rebound[col].drop_nulls()
        if len(t_vals) == 0 or len(f_vals) == 0:
            continue
        t_mean = t_vals.mean()
        f_mean = f_vals.mean()
        diff = t_mean - f_mean
        t_std = t_vals.std()
        f_std = f_vals.std()
        pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std and f_std) else 1e-8
        diff_std = abs(diff) / pooled_std if pooled_std > 1e-8 else 0

        all_vals = features[col].drop_nulls()
        all_fwd = features.filter(pl.col(col).is_not_null())["fwd_ret_5d"]
        if len(all_vals) > 10 and all_vals.std() > 1e-8:
            ic = float(np.corrcoef(all_vals.to_numpy(), all_fwd.to_numpy())[0, 1])
        else:
            ic = 0.0

        d3_results.append((f, t_mean, f_mean, diff, diff_std, ic))

    d3_results.sort(key=lambda x: x[4], reverse=True)
    for f, t_m, f_m, diff, dstd, ic in d3_results[:20]:
        direction = "偏高" if diff > 0 else "偏低"
        lines.append(f"  d_delta3_{f:<10} {t_m:>11.4f} {f_m:>11.4f} {diff:>9.4f} {dstd:>9.3f} {ic:>9.4f}  {direction}")

    lines.append("")

    # ===== 分析5: 60min EOD 因子 T日值 + T-1→T 变化 =====
    print(f"\n{'='*80}")
    print("五、60min EOD 因子 T日值 + T-1→T 变化 diff_std")
    print(f"{'='*80}")

    lines.append("=" * 100)
    lines.append("五、60min EOD 因子 T日值 + T-1→T 变化 diff_std")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'feature':<20} {'真反弹mean':>12} {'假反弹mean':>12} {'diff':>10} {'diff_std':>10} {'IC':>10}")
    lines.append("  " + "-" * 80)

    m_results = []
    for f in MIN60_FACTORS:
        for prefix, label in [("m_", "T值"), ("m_delta1_", "T-1→T")]:
            col = f"{prefix}{f}"
            t_vals = true_rebound[col].drop_nulls()
            f_vals = fake_rebound[col].drop_nulls()
            if len(t_vals) == 0 or len(f_vals) == 0:
                continue
            t_mean = t_vals.mean()
            f_mean = f_vals.mean()
            diff = t_mean - f_mean
            t_std = t_vals.std()
            f_std = f_vals.std()
            pooled_std = np.sqrt((t_std**2 + f_std**2) / 2) if (t_std and f_std) else 1e-8
            diff_std = abs(diff) / pooled_std if pooled_std > 1e-8 else 0

            all_vals = features[col].drop_nulls()
            all_fwd = features.filter(pl.col(col).is_not_null())["fwd_ret_5d"]
            if len(all_vals) > 10 and all_vals.std() > 1e-8:
                ic = float(np.corrcoef(all_vals.to_numpy(), all_fwd.to_numpy())[0, 1])
            else:
                ic = 0.0

            m_results.append((f"{label}_{f}", t_mean, f_mean, diff, diff_std, ic))

    m_results.sort(key=lambda x: x[4], reverse=True)
    for feat, t_m, f_m, diff, dstd, ic in m_results:
        direction = "偏高" if diff > 0 else "偏低"
        lines.append(f"  {feat:<20} {t_m:>11.4f} {f_m:>11.4f} {diff:>9.4f} {dstd:>9.3f} {ic:>9.4f}  {direction}")

    lines.append("")

    # ===== 分析6: 因子6状态分布 (T日) — 真假反弹在各状态的占比差异 =====
    print(f"\n{'='*80}")
    print("六、因子6状态分布 (T日) — 真假反弹占比差异 Top 20")
    print(f"{'='*80}")

    # 计算因子状态
    features = compute_factor_states(features)
    true_rebound = features.filter(pl.col("fwd_ret_5d") >= 0.08)
    fake_rebound = features.filter(pl.col("fwd_ret_5d") <= -0.05)

    lines.append("=" * 100)
    lines.append("六、因子6状态分布 (T日) — 真假反弹占比差异 Top 20")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'factor_state':<30} {'真反弹占比':>10} {'假反弹占比':>10} {'diff':>10}")
    lines.append("  " + "-" * 65)

    state_results = []
    states = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

    for f in ALL_DAILY_FACTORS:
        col = f"d_state_{f}"
        t_total = len(true_rebound)
        f_total = len(fake_rebound)
        if t_total == 0 or f_total == 0:
            continue
        for s in states:
            t_ratio = (true_rebound[col] == s).sum() / t_total
            f_ratio = (fake_rebound[col] == s).sum() / f_total
            diff = t_ratio - f_ratio
            state_results.append((f"d_{f}_{s}", t_ratio, f_ratio, diff))

    for f in MIN60_FACTORS:
        col = f"m_state_{f}"
        t_total = len(true_rebound)
        f_total = len(fake_rebound)
        if t_total == 0 or f_total == 0:
            continue
        for s in states:
            t_ratio = (true_rebound[col] == s).sum() / t_total
            f_ratio = (fake_rebound[col] == s).sum() / f_total
            diff = t_ratio - f_ratio
            state_results.append((f"m_{f}_{s}", t_ratio, f_ratio, diff))

    state_results.sort(key=lambda x: abs(x[3]), reverse=True)
    for feat, t_r, f_r, diff in state_results[:30]:
        marker = "→真" if diff > 0 else "→假"
        lines.append(f"  {feat:<30} {t_r*100:>9.2f}% {f_r*100:>9.2f}% {diff*100:>9.2f}%  {marker}")

    lines.append("")

    # ===== 分析7: Top IC 特征总排名 (所有特征的IC排名) =====
    print(f"\n{'='*80}")
    print("七、Top IC 特征总排名 (所有特征 vs T+5d)")
    print(f"{'='*80}")

    lines.append("=" * 100)
    lines.append("七、Top IC 特征总排名 (所有特征 vs T+5d, IC绝对值排序)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'feature':<25} {'IC':>10}")
    lines.append("  " + "-" * 40)

    # 收集所有IC
    all_ics = []
    for feat, _, _, _, _, _, ic in results:
        all_ics.append((feat, ic))
    for f, _, _, _, _, ic in d_results:
        all_ics.append((f"d_T_{f}", ic))
    for f, _, _, _, _, ic in d1_results:
        all_ics.append((f"d_delta1_{f}", ic))
    for f, _, _, _, _, ic in d3_results:
        all_ics.append((f"d_delta3_{f}", ic))
    for feat, _, _, _, _, ic in m_results:
        all_ics.append((feat, ic))

    all_ics.sort(key=lambda x: abs(x[1]), reverse=True)
    for feat, ic in all_ics[:30]:
        direction = "正" if ic > 0 else "负"
        lines.append(f"  {feat:<25} {ic:>9.4f}  {direction}")

    lines.append("")

    # ===== 总结 =====
    lines.append("=" * 100)
    lines.append("八、关键发现总结")
    lines.append("=" * 100)
    lines.append("")

    # 基础特征关键发现
    lines.append("1. 回撤/反弹/量能特征 (diff_std Top 5):")
    for feat, t_m, f_m, diff, _, dstd, ic in results[:5]:
        direction = "真反弹更高" if diff > 0 else "真反弹更低"
        lines.append(f"   {feat}: diff_std={dstd:.3f}, IC={ic:.4f} ({direction})")

    lines.append("")
    lines.append("2. 日线因子T日值 (diff_std Top 5):")
    for f, t_m, f_m, diff, dstd, ic in d_results[:5]:
        direction = "真反弹偏高" if diff > 0 else "真反弹偏低"
        lines.append(f"   {f}: diff_std={dstd:.3f}, IC={ic:.4f} ({direction})")

    lines.append("")
    lines.append("3. 日线因子 T-1→T 变化 (diff_std Top 5):")
    for f, t_m, f_m, diff, dstd, ic in d1_results[:5]:
        direction = "真反弹变化更大" if diff > 0 else "真反弹变化更小"
        lines.append(f"   d_delta1_{f}: diff_std={dstd:.3f}, IC={ic:.4f} ({direction})")

    lines.append("")
    lines.append("4. 日线因子 T-3→T 变化 (diff_std Top 5):")
    for f, t_m, f_m, diff, dstd, ic in d3_results[:5]:
        direction = "真反弹变化更大" if diff > 0 else "真反弹变化更小"
        lines.append(f"   d_delta3_{f}: diff_std={dstd:.3f}, IC={ic:.4f} ({direction})")

    lines.append("")
    lines.append("5. 60min EOD 因子 (diff_std Top 5):")
    for feat, t_m, f_m, diff, dstd, ic in m_results[:5]:
        direction = "真反弹偏高" if diff > 0 else "真反弹偏低"
        lines.append(f"   {feat}: diff_std={dstd:.3f}, IC={ic:.4f} ({direction})")

    lines.append("")
    lines.append("6. 因子状态分布差异 Top 10 (|占比diff|):")
    for feat, t_r, f_r, diff in state_results[:10]:
        marker = "→真反弹" if diff > 0 else "→假反弹"
        lines.append(f"   {feat}: 真反弹{t_r*100:.1f}% vs 假反弹{f_r*100:.1f}% (diff {diff*100:+.1f}%) {marker}")

    lines.append("")
    lines.append("7. Top IC 特征 Top 10:")
    for feat, ic in all_ics[:10]:
        direction = "正" if ic > 0 else "负"
        lines.append(f"   {feat}: IC={ic:.4f} ({direction})")

    lines.append("")

    # 写报告
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")
    print(f"\n核心发现:")
    print(f"  基础过滤命中: {len(features):,} 行")
    print(f"  真反弹: {len(true_rebound):,} ({len(true_rebound)/len(features)*100:.1f}%)")
    print(f"  假反弹: {len(fake_rebound):,} ({len(fake_rebound)/len(features)*100:.1f}%)")
    print(f"\n  Top 3 基础特征 diff_std:")
    for feat, t_m, f_m, diff, _, dstd, ic in results[:3]:
        print(f"    {feat}: diff_std={dstd:.3f}, IC={ic:.4f}")
    print(f"\n  Top 3 因子T日值 diff_std:")
    for f, t_m, f_m, diff, dstd, ic in d_results[:3]:
        print(f"    {f}: diff_std={dstd:.3f}, IC={ic:.4f}")
    print(f"\n  Top 3 因子T-1→T变化 diff_std:")
    for f, t_m, f_m, diff, dstd, ic in d1_results[:3]:
        print(f"    d_delta1_{f}: diff_std={dstd:.3f}, IC={ic:.4f}")


if __name__ == "__main__":
    main()
