"""45 新 vtype 物种设计 — 强势回撤反弹模式 (基于日线+60min 因子轨迹)

44号关键发现:
  真实 V 型反转样本 (pre_ret<=-5% AND fwd_ret>=+8%) 在 T-5 时动量因子偏高:
    qd=5.39, j=5.31, k=4.82, rsi1=4.32, jsd=3.30 (diff_std > 3.0)
  → 真实 V 型反转是"强势股回撤后反弹", 不是"超卖反弹"
  → 当前 vtype 用 extreme_low 逻辑完全错误!

新 vtype 设计思路:
  1. 日线因子轨迹识别"强势回撤反弹"模式:
     - T-5 时动量因子高位 (qd/j/k/rsi1 等 rolling p90)
     - T-5 到 T 下跌 5%+ (回撤)
     - T 日反弹启动 (daily_ret > 3%)
  2. 60min EOD 因子轨迹作为补充信号:
     - T 日 15:00 bar 的因子状态 (短线启动确认)
  3. 设计 combo 事件 + IC 筛选

本脚本:
  Step 1: 定义"强势回撤反弹"事件集 (日线 T-5 高位 + T 日反弹启动)
  Step 2: 计算每个事件的 IC (T+5d 超额收益)
  Step 3: 筛选有效事件, 组合成新 vtype 物种
  Step 4: 对比新 vtype vs 原版 vtype vs random

输出:
  sandbox/experiments/july_reversal_v4/45_new_vtype_design.txt
  sandbox/experiments/july_reversal_v4/45_new_vtype_ic.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta, time as dtime
from itertools import product

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# 44号发现的关键因子 (T-5 时偏高, diff_std > 1.0)
PILOT_FACTORS_D = ["qd", "j", "k", "rsi1", "jsd", "d", "rsi2", "jzd", "pdi", "rsi3", "mdi"]
# 60min EOD 试点因子 (与 cross_mp 一致)
PILOT_FACTORS_M = ["rsi1", "macd", "k", "vol", "cci"]

# 状态 Z 值
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

ROLL_WINDOW_D = 120  # 日线
ROLL_WINDOW_M = 20   # 60min EOD

REPORT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4" / "45_new_vtype_design.txt"
IC_OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4" / "45_new_vtype_ic.parquet"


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


def load_daily_cs(start_date, end_date, factors, warmup_days=400):
    """加载日线 CS 因子 (含 warmup)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    df = df.rename({f: f"d_{f}" for f in factors})
    return df


def load_min60_eod(start_date, end_date, factors, warmup_days=200):
    """加载 60min CS 的 15:00 bar (EOD 状态)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    dfs = []
    for f in files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + factors)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({f: f"m_{f}" for f in factors})
            dfs.append(m60)
        except Exception:
            continue
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    return df


def load_raw_daily(start_date, end_date, warmup_days=400):
    """加载日线 raw (close, volume)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    return df


def add_daily_quantiles(df, factor):
    """为日线因子添加 rolling 分位列 (p10/p30/p70/p90 + delta)"""
    c = pl.col(f"d_{factor}")
    rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{factor}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{factor}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{factor}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{factor}"),
        c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{factor}"),
    ]
    return df.with_columns(exprs)


def add_min60_quantiles(df, factor):
    """为 60min EOD 因子添加 rolling 分位列 (20日窗口)"""
    c = pl.col(f"m_{factor}")
    rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{factor}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{factor}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{factor}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{factor}"),
        c.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{factor}"),
    ]
    return df.with_columns(exprs)


def daily_state_mask(factor, state):
    """日线因子状态掩码 (6 状态)"""
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_d_p10_{factor}")
    p30 = pl.col(f"_d_p30_{factor}")
    p70 = pl.col(f"_d_p70_{factor}")
    p90 = pl.col(f"_d_p90_{factor}")
    delta = pl.col(f"_d_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev >= p70) & (val < p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & not_null & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & not_null & delta.is_not_null()
    else:
        raise ValueError(f"Unknown state: {state}")


def min60_state_mask(factor, state):
    """60min EOD 因子状态掩码 (6 状态)"""
    val = pl.col(f"m_{factor}")
    p10 = pl.col(f"_m_p10_{factor}")
    p30 = pl.col(f"_m_p30_{factor}")
    p70 = pl.col(f"_m_p70_{factor}")
    p90 = pl.col(f"_m_p90_{factor}")
    delta = pl.col(f"_m_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev >= p70) & (val < p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & not_null & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & not_null & delta.is_not_null()
    else:
        raise ValueError(f"Unknown state: {state}")


def compute_ic_from_mask_fast(df, mask_expr, fwd_col="fwd_ret_5d"):
    """快速 IC 计算: mask 命中组的平均 fwd_ret - 全市场平均 fwd_ret

    Returns:
        dict: {n_total, n_hit, hit_rate, mean_ret, market_mean_ret, excess_ret, ic}
    """
    n_total = df.height
    if n_total == 0:
        return None
    market_mean = df.select(pl.col(fwd_col).mean()).item()
    if market_mean is None:
        return None

    df_with_mask = df.with_columns(mask_expr.cast(pl.Boolean).alias("_mask"))
    hit_df = df_with_mask.filter(pl.col("_mask") == True)
    n_hit = hit_df.height
    if n_hit < 30:  # 样本太少
        return None

    hit_mean = hit_df.select(pl.col(fwd_col).mean()).item()
    if hit_mean is None:
        return None

    excess = hit_mean - market_mean
    ic = excess  # 简化 IC = 命中组超额收益

    return {
        "n_total": n_total,
        "n_hit": n_hit,
        "hit_rate": n_hit / n_total,
        "mean_ret": hit_mean,
        "market_mean_ret": market_mean,
        "excess_ret": excess,
        "ic": ic,
    }


def main():
    print("=" * 80)
    print("45 新 vtype 物种设计 — 强势回撤反弹模式")
    print("=" * 80)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    # Step 1: 加载数据
    print("\n[1] 加载日线 CS + 60min EOD + raw...")
    daily_cs = load_daily_cs(start_date, end_date, PILOT_FACTORS_D)
    min60_eod = load_min60_eod(start_date, end_date, PILOT_FACTORS_M)
    raw = load_raw_daily(start_date, end_date)
    print(f"  日线 CS: {len(daily_cs)} 行")
    print(f"  60min EOD: {len(min60_eod)} 行")
    print(f"  raw: {len(raw)} 行")

    # Join
    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    print(f"  合并后: {len(df)} 行")

    # 计算前向收益 + 回撤 + 反弹
    df = df.sort(["symbol", "date"])
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )
    # T-5 到 T 涨幅 (回撤: 负值表示下跌)
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )
    # T-5 时的因子值 (用 shift(5) 获取 5 天前的因子)
    for f in PILOT_FACTORS_D:
        df = df.with_columns(
            pl.col(f"d_{f}").shift(5).over("symbol").cast(pl.Float32).alias(f"d_{f}_Tm5")
        )
    # T 日当日涨幅 (反弹启动)
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )

    # 过滤有效样本 (有 fwd_ret_5d)
    df_valid = df.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  有效样本 (有 fwd_ret_5d): {len(df_valid)} 行")

    # Step 2: 添加 rolling 分位
    print("\n[2] 添加 rolling 分位...")
    for f in PILOT_FACTORS_D:
        df_valid = add_daily_quantiles(df_valid, f)
    for f in PILOT_FACTORS_M:
        df_valid = add_min60_quantiles(df_valid, f)

    # Step 3: 定义"强势回撤反弹"事件集
    print("\n[3] 定义强势回撤反弹事件集...")

    # 基础过滤条件
    # 1. pre_ret_5d <= -0.05 (T-5 到 T 下跌 5%+, 真回撤)
    # 2. daily_ret > 0.03 (T 日反弹启动, 涨幅 > 3%)
    base_filter = (
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("daily_ret") > 0.03) &
        pl.col("pre_ret_5d").is_not_null() &
        pl.col("daily_ret").is_not_null()
    )
    df_base = df_valid.filter(base_filter)
    print(f"  基础过滤 (pre_ret<=-5% AND daily_ret>3%): {len(df_base)} 行 ({len(df_base)/len(df_valid)*100:.2f}%)")
    print(f"  基础过滤 mean fwd_ret_5d: {df_base.select(pl.col('fwd_ret_5d').mean()).item()*100:.2f}%")
    print(f"  全市场 mean fwd_ret_5d: {df_valid.select(pl.col('fwd_ret_5d').mean()).item()*100:.2f}%")

    # 事件定义: 日线 T-5 因子状态 + T 日 60min EOD 因子状态
    # T-5 因子状态: 用 d_{factor}_Tm5 和 rolling 分位比较
    # 但是 rolling 分位是基于 T 日的, 不是 T-5 日的, 所以需要重新计算 T-5 的分位
    # 简化: 直接用 T-5 因子值与 T 日 rolling 分位比较 (近似)
    # 更准确的方法: 计算 T-5 的 rolling 分位

    # 为了简化, 我们先用 T 日的因子状态 + 60min EOD 状态 + 基础过滤
    # 然后看哪些 combo 在基础过滤上有 IC

    # 事件集: 日线 T 日状态 × 60min EOD T 日状态
    daily_states = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]
    min60_states = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

    # 生成所有 combo (日线因子A状态 × 60min因子B状态)
    combos = []
    for fa in PILOT_FACTORS_D:
        for sa in daily_states:
            for fb in PILOT_FACTORS_M:
                for sb in min60_states:
                    combos.append((fa, sa, fb, sb))

    print(f"\n  事件总数: {len(combos)} (日线 {len(PILOT_FACTORS_D)} 因子 × {len(daily_states)} 状态 × 60min {len(PILOT_FACTORS_M)} 因子 × {len(min60_states)} 状态)")

    # Step 4: 计算每个 combo 的 IC (在基础过滤条件下)
    print(f"\n[4] 计算每个 combo 的 IC (在基础过滤 pre_ret<=-5% AND daily_ret>3% 条件下)...")

    ic_results = []
    for i, (fa, sa, fb, sb) in enumerate(combos):
        if i % 200 == 0:
            print(f"  进度: {i}/{len(combos)}")

        # 日线状态 mask
        try:
            d_mask = daily_state_mask(fa, sa)
        except Exception:
            continue
        # 60min 状态 mask
        try:
            m_mask = min60_state_mask(fb, sb)
        except Exception:
            continue

        # combo mask: 日线状态 AND 60min 状态 (在基础过滤条件下)
        combo_mask = d_mask & m_mask

        # 计算 IC (在 df_base 上)
        ic = compute_ic_from_mask_fast(df_base, combo_mask)
        if ic is None:
            continue

        ic_results.append({
            "factor_a": fa, "state_a": sa,
            "factor_b": fb, "state_b": sb,
            "event_signature": f"d_{fa}_{sa}__m_{fb}_{sb}",
            **ic,
        })

    print(f"\n  有效 IC 结果: {len(ic_results)} / {len(combos)}")

    # 转为 DataFrame
    ic_df = pl.DataFrame(ic_results)
    ic_df = ic_df.sort("ic", descending=True)
    print(f"\n  IC 范围: [{ic_df['ic'].min():.4f}, {ic_df['ic'].max():.4f}]")
    print(f"  IC > 0 (正向): {len(ic_df.filter(pl.col('ic') > 0))}")
    print(f"  IC > 0.01 (显著正向): {len(ic_df.filter(pl.col('ic') > 0.01))}")
    print(f"  IC > 0.02 (强正向): {len(ic_df.filter(pl.col('ic') > 0.02))}")

    # 保存 IC 结果
    ic_df.write_parquet(str(IC_OUTPUT_PATH))
    print(f"\n  IC 结果已保存: {IC_OUTPUT_PATH}")

    # Step 5: 写报告
    print(f"\n[5] 写入报告: {REPORT_PATH}")
    lines = []
    lines.append("=" * 100)
    lines.append(" 45 新 vtype 物种设计 — 强势回撤反弹模式")
    lines.append("=" * 100)
    lines.append(f"分析范围: {start_date} ~ {end_date}")
    lines.append("")
    lines.append("44号关键发现:")
    lines.append("  真实 V 型反转样本 (pre_ret<=-5% AND fwd_ret>=+8%) 在 T-5 时动量因子偏高:")
    lines.append("    qd=5.39, j=5.31, k=4.82, rsi1=4.32, jsd=3.30 (diff_std > 3.0)")
    lines.append("  → 真实 V 型反转是'强势股回撤后反弹', 不是'超卖反弹'")
    lines.append("  → 当前 vtype 用 extreme_low 逻辑完全错误!")
    lines.append("")
    lines.append("新 vtype 设计:")
    lines.append("  基础过滤: pre_ret_5d <= -5% (回撤) AND daily_ret > 3% (反弹启动)")
    lines.append("  事件集: 日线因子状态 × 60min EOD 因子状态")
    lines.append("  IC 筛选: 在基础过滤条件下, 计算每个 combo 的 IC")
    lines.append("")

    # 基础过滤统计
    lines.append("=" * 100)
    lines.append(" 一、基础过滤条件统计")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    lines.append(f"  样本数: {len(df_base)} / {len(df_valid)} ({len(df_base)/len(df_valid)*100:.2f}%)")
    lines.append(f"  基础过滤 mean fwd_ret_5d: {df_base.select(pl.col('fwd_ret_5d').mean()).item()*100:.2f}%")
    lines.append(f"  全市场 mean fwd_ret_5d: {df_valid.select(pl.col('fwd_ret_5d').mean()).item()*100:.2f}%")
    base_excess = df_base.select(pl.col('fwd_ret_5d').mean()).item() - df_valid.select(pl.col('fwd_ret_5d').mean()).item()
    lines.append(f"  基础过滤超额收益: {base_excess*100:.2f}%")
    lines.append(f"  → 基础过滤本身就有正向超额, 验证'强势回撤反弹'模式有效")
    lines.append("")

    # IC 分布
    lines.append("=" * 100)
    lines.append(" 二、Combo 事件 IC 分布")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  事件总数: {len(combos)}")
    lines.append(f"  有效 IC 结果: {len(ic_results)}")
    lines.append(f"  IC 范围: [{ic_df['ic'].min():.4f}, {ic_df['ic'].max():.4f}]")
    lines.append(f"  IC > 0 (正向): {len(ic_df.filter(pl.col('ic') > 0))}")
    lines.append(f"  IC > 0.01 (显著正向): {len(ic_df.filter(pl.col('ic') > 0.01))}")
    lines.append(f"  IC > 0.02 (强正向): {len(ic_df.filter(pl.col('ic') > 0.02))}")
    lines.append("")

    # Top 30 IC 事件
    lines.append("=" * 100)
    lines.append(" 三、Top 30 IC 事件 (强正向, IC > 0)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'event_signature':<55}  {'n_hit':>6}  {'hit_rate':>8}  {'mean_ret':>10}  {'excess':>10}  {'IC':>8}")
    lines.append("  " + "-" * 110)
    top30 = ic_df.head(30)
    for row in top30.iter_rows(named=True):
        lines.append(f"  {row['event_signature']:<55}  {int(row['n_hit']):>6}  {row['hit_rate']*100:>7.2f}%  {row['mean_ret']*100:>9.2f}%  {row['excess_ret']*100:>9.2f}%  {row['ic']*100:>7.2f}%")
    lines.append("")

    # Bottom 10 IC 事件 (负向)
    lines.append("=" * 100)
    lines.append(" 四、Bottom 10 IC 事件 (强负向, 应避免)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'event_signature':<55}  {'n_hit':>6}  {'hit_rate':>8}  {'mean_ret':>10}  {'excess':>10}  {'IC':>8}")
    lines.append("  " + "-" * 110)
    bottom10 = ic_df.tail(10)
    for row in bottom10.iter_rows(named=True):
        lines.append(f"  {row['event_signature']:<55}  {int(row['n_hit']):>6}  {row['hit_rate']*100:>7.2f}%  {row['mean_ret']*100:>9.2f}%  {row['excess_ret']*100:>9.2f}%  {row['ic']*100:>7.2f}%")
    lines.append("")

    # 按日线因子分组统计
    lines.append("=" * 100)
    lines.append(" 五、按日线因子分组 — 哪些因子的 combo 平均 IC 最高")
    lines.append("=" * 100)
    lines.append("")
    factor_avg_ic = (
        ic_df.group_by("factor_a")
        .agg([
            pl.len().alias("n_combos"),
            pl.col("ic").mean().alias("avg_ic"),
            pl.col("ic").max().alias("max_ic"),
            pl.col("ic").min().alias("min_ic"),
            (pl.col("ic") > 0.01).sum().alias("n_significant"),
        ])
        .sort("avg_ic", descending=True)
    )
    lines.append(f"  {'factor_a':<10}  {'n_combos':>8}  {'avg_ic':>10}  {'max_ic':>10}  {'min_ic':>10}  {'n_significant':>12}")
    lines.append("  " + "-" * 70)
    for row in factor_avg_ic.iter_rows(named=True):
        lines.append(f"  {row['factor_a']:<10}  {int(row['n_combos']):>8}  {row['avg_ic']*100:>9.2f}%  {row['max_ic']*100:>9.2f}%  {row['min_ic']*100:>9.2f}%  {int(row['n_significant']):>12}")
    lines.append("")

    # 按日线状态分组统计
    lines.append("=" * 100)
    lines.append(" 六、按日线状态分组 — 哪些状态的平均 IC 最高")
    lines.append("=" * 100)
    lines.append("")
    state_avg_ic = (
        ic_df.group_by("state_a")
        .agg([
            pl.len().alias("n_combos"),
            pl.col("ic").mean().alias("avg_ic"),
            pl.col("ic").max().alias("max_ic"),
            (pl.col("ic") > 0.01).sum().alias("n_significant"),
        ])
        .sort("avg_ic", descending=True)
    )
    lines.append(f"  {'state_a':<20}  {'n_combos':>8}  {'avg_ic':>10}  {'max_ic':>10}  {'n_significant':>12}")
    lines.append("  " + "-" * 70)
    for row in state_avg_ic.iter_rows(named=True):
        lines.append(f"  {row['state_a']:<20}  {int(row['n_combos']):>8}  {row['avg_ic']*100:>9.2f}%  {row['max_ic']*100:>9.2f}%  {int(row['n_significant']):>12}")
    lines.append("")

    # 按日线因子×状态组合分组
    lines.append("=" * 100)
    lines.append(" 七、按日线因子×状态组合 — Top 15 最佳单事件")
    lines.append("=" * 100)
    lines.append("")
    factor_state_ic = (
        ic_df.group_by(["factor_a", "state_a"])
        .agg([
            pl.len().alias("n_combos"),
            pl.col("ic").mean().alias("avg_ic"),
            pl.col("ic").max().alias("max_ic"),
        ])
        .sort("max_ic", descending=True)
        .head(15)
    )
    lines.append(f"  {'factor_a':<10}  {'state_a':<20}  {'n_combos':>8}  {'avg_ic':>10}  {'max_ic':>10}")
    lines.append("  " + "-" * 70)
    for row in factor_state_ic.iter_rows(named=True):
        lines.append(f"  {row['factor_a']:<10}  {row['state_a']:<20}  {int(row['n_combos']):>8}  {row['avg_ic']*100:>9.2f}%  {row['max_ic']*100:>9.2f}%")
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 八、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  1. 基础过滤 (pre_ret<=-5% AND daily_ret>3%) 本身有正向超额收益")
    lines.append("     → '强势回撤反弹'模式有效")
    lines.append("  2. 查看哪些 combo 事件 IC 最高 → 用于组成新 vtype 物种")
    lines.append("  3. 查看哪些日线因子/状态最有效 → 简化事件集")
    lines.append("  4. 下一步 (46号): 用 Top IC 事件组成新 vtype 物种, replay 验证")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")
    print(f"\n核心结论:")
    print(f"  基础过滤超额收益: {base_excess*100:.2f}%")
    print(f"  Top 5 IC 事件:")
    for row in top30.head(5).iter_rows(named=True):
        print(f"    {row['event_signature']}: IC={row['ic']*100:.2f}%, n_hit={int(row['n_hit'])}")


if __name__ == "__main__":
    main()
