"""V5 SMX 特征规律系统验证 — 严格的数据驱动分析

质疑:
  smx_flat_bonus = max(0, 0.5 - abs(smx_slope_5)) * 2 这个奖励公式是直接设定的,
  没有基于实际数据验证。需要系统探索 SMX 特征与未来收益的真实关系。

任务:
  1. 加载 V5 候选池 (V4-l + close_vs_smx>=-1 过滤后) 在多个下跌期的所有候选
  2. 计算每个候选的 SMX 特征 + 未来10日收益
  3. 按多个维度分桶分析 SMX 特征与收益的关系:
     a) smx_slope_5 方向性 (>0 vs <0)
     b) abs(smx_slope_5) 平稳度分桶
     c) close_vs_smx 偏离度分桶
     d) smx_slope_5 vs smx_slope_10 趋势变化
     e) smx_slope_3 vs smx_slope_5 短期变化
  4. 验证当前 smx_flat_bonus 公式是否合理
  5. 探索最优的 SMX 评分公式 (基于数据, 非拍脑袋)

输出:
  - 各维度的分桶统计表
  - 当前 smx_flat_bonus 公式的有效性验证
  - 候选评分公式对比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"


# ============== 通达信 SMX 公式实现 ==============

def sma_tdx_np(x: np.ndarray, n: int, m: int = 1) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and np.isnan(x[first_valid]):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    alpha = m / n
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]):
            y[i] = y[i-1]
        else:
            y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def ema_tdx_np(x: np.ndarray, n: int) -> np.ndarray:
    if n < 1:
        n = 1
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and np.isnan(x[first_valid]):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    alpha = 2.0 / (n + 1)
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]):
            y[i] = y[i-1]
        else:
            y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def ema_tdx_dynamic_np(x: np.ndarray, n_arr: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_arr = np.asarray(n_arr, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and (np.isnan(x[first_valid]) or np.isnan(n_arr[first_valid])):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]) or np.isnan(n_arr[i]):
            y[i] = y[i-1]
            continue
        n = max(1, int(abs(n_arr[i])))
        alpha = 2.0 / (n + 1)
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def compute_smx(close, high, low, open_):
    close = np.asarray(close, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    open_ = np.asarray(open_, dtype=np.float64)

    avg_price = (close * 3 + high + low + open_) / 6.0

    sa1 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        sa1[i] = close[i-4:i+1].mean()

    junj = np.where(np.isnan(sa1), close, np.where(close > sa1, low, high))

    ed1 = np.full_like(close, np.nan)
    for i in range(2, len(close)):
        ed1[i] = -2 * junj[i-2] + junj[i-1] + 2 * junj[i]

    ed1_filled = np.where(np.isnan(ed1), 0.0, ed1)
    sma_inner = sma_tdx_np(ed1_filled, 3, 1)
    jf1 = sma_tdx_np(sma_inner, 3, 1)

    ma_jf1_5 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        ma_jf1_5[i] = jf1[i-4:i+1].mean()

    pct = (jf1 - ma_jf1_5) / np.where(ma_jf1_5 == 0, np.nan, ma_jf1_5) * 100
    xam1 = np.floor(pct / 5)
    xam1 = np.where(np.isnan(xam1), 0.0, xam1)

    n_ema_arr = np.abs(5 - xam1)
    ema_out = ema_tdx_dynamic_np(avg_price, n_ema_arr)
    sma1 = sma_tdx_np(ema_out, 3, 1)
    smx = sma_tdx_np(sma1, 3, 1)
    return smx


# ============== 工具函数 ==============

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
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files, columns=["symbol", "date", "lb"])
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({"lb": "d_lb"})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    return df


def add_features(df):
    """V4-l 特征 + SMX 生命线"""
    c = pl.col("d_lb")
    rm = c.rolling_mean(120).over("symbol")
    rs = c.rolling_std(120).over("symbol")
    df = df.with_columns([
        (rm + (-1.282) * rs).cast(pl.Float32).alias("_p10_lb"),
    ])

    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])
    df = df.with_columns(
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align")
    )
    df = df.with_columns(
        ((pl.col("d_lb") <= pl.col("_p10_lb"))
         & pl.col("d_lb").is_not_null() & pl.col("_p10_lb").is_not_null()).alias("_lb_el")
    )
    return df


def add_smx(df):
    """计算 SMX 生命线 + 角度特征"""
    print(f"  计算 SMX 生命线...")
    df = df.sort(["symbol", "date"])

    symbols = df["symbol"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    opens = df["open"].to_numpy()

    smx_arr = np.full(len(closes), np.nan, dtype=np.float64)

    sym_change = np.where(symbols[:-1] != symbols[1:])[0] + 1
    sym_starts = np.concatenate([[0], sym_change])
    sym_ends = np.concatenate([sym_change, [len(symbols)]])

    for s, e in zip(sym_starts, sym_ends):
        smx = compute_smx(closes[s:e], highs[s:e], lows[s:e], opens[s:e])
        smx_arr[s:e] = smx

    df = df.with_columns(pl.Series("smx", smx_arr, dtype=pl.Float64))

    df = df.with_columns([
        ((pl.col("smx") / pl.col("smx").shift(5).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_5"),
        ((pl.col("smx") / pl.col("smx").shift(3).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_3"),
        ((pl.col("smx") / pl.col("smx").shift(10).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_10"),
        ((pl.col("close") / pl.col("smx") - 1.0) * 100.0).cast(pl.Float32).alias("_close_vs_smx"),
    ])
    return df


def get_future_returns_for_period(raw_df, target_dates, holding_days=10):
    """批量计算多个目标日期的未来收益 (一次性扫描 raw_df)"""
    if not target_dates:
        return {}
    max_target = max(target_dates)
    end_cutoff = max_target + timedelta(days=holding_days * 2 + 5)

    future = raw_df.filter(pl.col("date") <= end_cutoff)
    if future.is_empty():
        return {}

    result = {}
    for target_dt in target_dates:
        future_for_dt = future.filter((pl.col("date") > target_dt)
                                       & (pl.col("date") <= target_dt + timedelta(days=holding_days * 2)))
        if future_for_dt.is_empty():
            continue
        target_close = raw_df.filter(pl.col("date") == target_dt).select(["symbol", "close"]).rename({"close": "pick_close"})
        future_for_dt = future_for_dt.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)
        joined = future_for_dt.join(target_close, on="symbol", how="inner")
        if joined.is_empty():
            continue
        joined = joined.with_columns([
            (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max_ret"),
            (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min_ret"),
            (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last_ret"),
        ])
        stats = joined.group_by("symbol").agg([
            pl.col("row_max_ret").max().alias("max_ret"),
            pl.col("row_min_ret").min().alias("min_ret"),
            pl.col("row_last_ret").last().alias("last_ret"),
            pl.col("date").count().alias("n_days"),
        ]).filter(pl.col("n_days") >= holding_days // 2)
        if not stats.is_empty():
            result[target_dt] = stats.select(["symbol", "max_ret", "min_ret", "last_ret"])
    return result


# ============== 分桶分析工具 ==============

def bucket_analyze(df, bucket_col, bucket_edges, label):
    """按 bucket_col 分桶分析收益 (使用 when/then 避免 cut 的 labels 问题)"""
    print(f"\n  --- {label} ---")
    print(f"  {'bucket':<25} {'n':>6} {'avg_last':>10} {'avg_min':>10} {'up_rate':>9} {'big_dn':>9}")
    print(f"  {'-'*25} {'-'*6} {'-'*10} {'-'*10} {'-'*9} {'-'*9}")

    edges = bucket_edges
    # 构建 when/then 链分桶
    labels = []
    for i in range(len(edges) - 1):
        if i == 0:
            labels.append(f"<{edges[1]}")
        elif i == len(edges) - 2:
            labels.append(f">={edges[-2]}")
        else:
            labels.append(f"[{edges[i]},{edges[i+1]})")

    # 用 when/then 链
    when_chain = None
    for i in range(len(edges) - 1):
        if i == 0:
            cond = pl.col(bucket_col) < edges[1]
        elif i == len(edges) - 2:
            cond = pl.col(bucket_col) >= edges[-2]
        else:
            cond = (pl.col(bucket_col) >= edges[i]) & (pl.col(bucket_col) < edges[i+1])
        if when_chain is None:
            when_chain = pl.when(cond).then(pl.lit(labels[i]))
        else:
            when_chain = when_chain.when(cond).then(pl.lit(labels[i]))
    when_chain = when_chain.otherwise(pl.lit("other")).alias("_bucket")

    df = df.with_columns(when_chain)

    rows = []
    for label_name in labels:
        sub = df.filter(pl.col("_bucket") == label_name)
        n = len(sub)
        if n == 0:
            print(f"  {label_name:<25} {n:>6} {'':>10}")
            continue
        avg_last = float(sub["last_ret"].mean())
        avg_min = float(sub["min_ret"].mean())
        up_rate = sub.filter(pl.col("last_ret") > 0.05).height / n
        big_dn_rate = sub.filter(pl.col("min_ret") < -0.15).height / n
        print(f"  {label_name:<25} {n:>6} {avg_last:>+9.2%} {avg_min:>+9.2%} {up_rate:>8.1%} {big_dn_rate:>8.1%}")
        rows.append({
            "bucket": label_name, "n": n, "avg_last": avg_last, "avg_min": avg_min,
            "up_rate": up_rate, "big_dn_rate": big_dn_rate,
        })
    return rows


def main():
    print("=" * 120)
    print(" V5 SMX 特征规律系统验证 (数据驱动, 非拍脑袋)")
    print("=" * 120)

    # 测试多个下跌期
    test_periods = [
        ("2022-01", date(2022, 1, 10), date(2022, 2, 11)),
        ("2022-04", date(2022, 4, 6), date(2022, 5, 6)),
        ("2023-05~06", date(2023, 5, 9), date(2023, 6, 9)),
        ("2023-10", date(2023, 10, 10), date(2023, 11, 10)),
        ("2024-01", date(2024, 1, 5), date(2024, 2, 5)),
        ("2024-04~05", date(2024, 4, 8), date(2024, 5, 8)),
        ("2024-06~07", date(2024, 6, 12), date(2024, 7, 12)),
        ("2024-09", date(2024, 9, 25), date(2024, 10, 25)),
        ("2025-03~04", date(2025, 3, 10), date(2025, 4, 10)),
        ("2026-07", date(2026, 7, 1), date(2026, 7, 17)),
    ]

    # 收集所有期的候选 + 未来收益
    all_candidates = []

    for period_name, start_d, end_d in test_periods:
        print(f"\n{'='*100}")
        print(f"  下跌期: {period_name}  ({start_d} ~ {end_d})")
        print(f"{'='*100}")

        df = load_cs_and_ohlcv(start_d, end_d, warmup_days=200)
        if df.is_empty():
            continue
        df = add_features(df)
        df = add_smx(df)

        # V5 候选池 = V4-l + close_vs_smx >= -1
        v5_filter = (pl.col("_bear_align")
                     & (pl.col("_rp_60d") <= -0.05)
                     & (pl.col("_rp_5d") >= 0)
                     & pl.col("_lb_el")
                     & (pl.col("_close_vs_smx") >= -1))

        df_v5 = df.filter(v5_filter)
        if df_v5.is_empty():
            print(f"  V5 候选池为空")
            continue

        # 加载未来收益
        future_end = end_d + timedelta(days=30)
        raw_future = pl.read_parquet(
            _list_parquet_files(start_d, future_end, RAW_DAILY_DIR),
            columns=["symbol", "date", "high", "low", "close"]
        )

        target_dates = sorted(df_v5["date"].unique().to_list())
        label_stats_dict = get_future_returns_for_period(raw_future, target_dates, holding_days=10)

        # 合并候选 + 未来收益
        period_candidates = []
        for target_dt, label_stats in label_stats_dict.items():
            day_cands = df_v5.filter(pl.col("date") == target_dt)
            joined = day_cands.join(label_stats, on="symbol", how="inner")
            if not joined.is_empty():
                period_candidates.append(joined)

        if not period_candidates:
            continue

        period_df = pl.concat(period_candidates, how="diagonal_relaxed")
        period_df = period_df.with_columns(pl.lit(period_name).alias("period"))
        all_candidates.append(period_df)
        print(f"  V5 候选+未来收益: {len(period_df)} 行 ({period_df['date'].n_unique()} 天)")

    if not all_candidates:
        print("\n  ✗ 无候选数据")
        return

    # 合并所有期
    df_all = pl.concat(all_candidates, how="diagonal_relaxed")
    print(f"\n  跨期总候选: {len(df_all)} 行, {df_all['date'].n_unique()} 天, {df_all['period'].n_unique()} 期")

    # 添加衍生特征
    df_all = df_all.with_columns([
        pl.col("_smx_slope_5").abs().alias("_abs_smx_slope_5"),
        pl.col("_smx_slope_3").abs().alias("_abs_smx_slope_3"),
        pl.col("_smx_slope_10").abs().alias("_abs_smx_slope_10"),
        (pl.col("_smx_slope_5") - pl.col("_smx_slope_10")).alias("_slope5_minus_slope10"),
        pl.col("_smx_slope_5").sign().alias("_smx_slope_5_sign"),
    ])

    # ============================================================
    # 1. SMX 角度方向性分析 (slope_5 > 0 向上 vs < 0 向下)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  1. SMX 角度方向性分析 (smx_slope_5 > 0 向上 vs < 0 向下)")
    print(f"{'='*120}")
    print(f"  {'方向':<15} {'n':>6} {'avg_last':>10} {'avg_min':>10} {'up_rate':>9} {'big_dn':>9}")
    print(f"  {'-'*15} {'-'*6} {'-'*10} {'-'*10} {'-'*9} {'-'*9}")
    for name, expr in [
        ("slope_5 < -1", pl.col("_smx_slope_5") < -1),
        ("slope_5 [-1,-0.5)", (pl.col("_smx_slope_5") >= -1) & (pl.col("_smx_slope_5") < -0.5)),
        ("slope_5 [-0.5,0)", (pl.col("_smx_slope_5") >= -0.5) & (pl.col("_smx_slope_5") < 0)),
        ("slope_5 [0,0.5)", (pl.col("_smx_slope_5") >= 0) & (pl.col("_smx_slope_5") < 0.5)),
        ("slope_5 [0.5,1)", (pl.col("_smx_slope_5") >= 0.5) & (pl.col("_smx_slope_5") < 1)),
        ("slope_5 >= 1", pl.col("_smx_slope_5") >= 1),
    ]:
        sub = df_all.filter(expr)
        n = len(sub)
        if n == 0:
            continue
        avg_last = float(sub["last_ret"].mean())
        avg_min = float(sub["min_ret"].mean())
        up_rate = sub.filter(pl.col("last_ret") > 0.05).height / n
        big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
        print(f"  {name:<15} {n:>6} {avg_last:>+9.2%} {avg_min:>+9.2%} {up_rate:>8.1%} {big_dn:>8.1%}")

    # ============================================================
    # 2. abs(smx_slope_5) 平稳度分桶 (验证"越平稳越好")
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  2. abs(smx_slope_5) 平稳度分桶 (验证用户观察: 越平稳收益越好)")
    print(f"{'='*120}")
    bucket_analyze(df_all, "_abs_smx_slope_5", [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 100.0],
                   "abs(smx_slope_5) 平稳度分桶")

    # ============================================================
    # 3. close_vs_smx 偏离度分桶
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  3. close_vs_smx 偏离度分桶 (close 相对 SMX 的位置)")
    print(f"{'='*120}")
    bucket_analyze(df_all, "_close_vs_smx", [-100.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 100.0],
                   "close_vs_smx 偏离度分桶")

    # ============================================================
    # 4. smx_slope_5 vs smx_slope_10 趋势变化
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  4. SMX 短期 vs 长期趋势变化 (slope_5 - slope_10)")
    print(f"     正值: 短期比长期更向上 (加速向上/触底反弹)")
    print(f"     负值: 短期比长期更向下 (加速下跌)")
    print(f"{'='*120}")
    bucket_analyze(df_all, "_slope5_minus_slope10", [-100.0, -1.0, -0.3, 0.0, 0.3, 1.0, 100.0],
                   "slope_5 - slope_10 趋势变化")

    # ============================================================
    # 5. abs(smx_slope_3) 短期平稳度
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  5. abs(smx_slope_3) 短期(3日)平稳度分桶")
    print(f"{'='*120}")
    bucket_analyze(df_all, "_abs_smx_slope_3", [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 100.0],
                   "abs(smx_slope_3) 短期平稳度")

    # ============================================================
    # 6. abs(smx_slope_10) 长期平稳度
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  6. abs(smx_slope_10) 长期(10日)平稳度分桶")
    print(f"{'='*120}")
    bucket_analyze(df_all, "_abs_smx_slope_10", [0.0, 0.3, 0.5, 1.0, 2.0, 4.0, 100.0],
                   "abs(smx_slope_10) 长期平稳度")

    # ============================================================
    # 7. 验证当前 smx_flat_bonus 公式 = max(0, 0.5 - abs(slope_5)) * 2
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  7. 验证当前 smx_flat_bonus 公式 = max(0, 0.5 - abs(slope_5)) * 2")
    print(f"     按分桶验证: bonus 越大, 收益是否真的越好?")
    print(f"{'='*120}")
    df_all = df_all.with_columns(
        pl.when(pl.col("_abs_smx_slope_5") <= 0.5)
        .then((0.5 - pl.col("_abs_smx_slope_5")) * 2.0)
        .otherwise(0.0).alias("_smx_flat_bonus")
    )
    bucket_analyze(df_all, "_smx_flat_bonus", [-0.01, 0.0, 0.2, 0.5, 0.8, 1.01],
                   "smx_flat_bonus 当前公式分桶")

    # ============================================================
    # 8. 对比 7月单独表现 (最重要)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  8. 7月单独表现 (2026-07, 最关键验证期)")
    print(f"{'='*120}")
    df_july = df_all.filter(pl.col("period") == "2026-07")
    print(f"  7月候选: {len(df_july)} 行")
    if len(df_july) > 0:
        print(f"\n  --- 7月 abs(smx_slope_5) 分桶 ---")
        bucket_analyze(df_july, "_abs_smx_slope_5", [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 100.0],
                       "7月 abs(smx_slope_5) 分桶")
        print(f"\n  --- 7月 smx_slope_5 方向性 ---")
        print(f"  {'方向':<15} {'n':>6} {'avg_last':>10} {'avg_min':>10} {'up_rate':>9} {'big_dn':>9}")
        print(f"  {'-'*15} {'-'*6} {'-'*10} {'-'*10} {'-'*9} {'-'*9}")
        for name, expr in [
            ("slope_5 < 0 (向下)", pl.col("_smx_slope_5") < 0),
            ("slope_5 >= 0 (向上)", pl.col("_smx_slope_5") >= 0),
            ("slope_5 [-0.5,0.5)", pl.col("_smx_slope_5").abs() < 0.5),
        ]:
            sub = df_july.filter(expr)
            n = len(sub)
            if n == 0:
                continue
            avg_last = float(sub["last_ret"].mean())
            avg_min = float(sub["min_ret"].mean())
            up_rate = sub.filter(pl.col("last_ret") > 0.05).height / n
            big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
            print(f"  {name:<15} {n:>6} {avg_last:>+9.2%} {avg_min:>+9.2%} {up_rate:>8.1%} {big_dn:>8.1%}")

    # ============================================================
    # 9. 候选评分公式对比 (基于上面的分桶发现)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  9. 候选评分公式对比 (top20 表现)")
    print(f"{'='*120}")

    # 基础分: -rp_60d + rp_5d
    df_all = df_all.with_columns(
        (-pl.col("_rp_60d") + pl.col("_rp_5d")).cast(pl.Float32).alias("_base_score")
    )

    # 候选评分公式
    score_formulas = [
        ("V4 base: -rp_60d+rp_5d",
         pl.col("_base_score")),
        ("V5 current: base + max(0,0.5-abs(s5))*2",
         pl.col("_base_score") + pl.when(pl.col("_abs_smx_slope_5") <= 0.5).then((0.5 - pl.col("_abs_smx_slope_5")) * 2.0).otherwise(0.0)),
        ("V5a: base - abs(s5) (线性惩罚)",
         pl.col("_base_score") - pl.col("_abs_smx_slope_5")),
        ("V5b: base - 2*abs(s5) (强线性惩罚)",
         pl.col("_base_score") - 2 * pl.col("_abs_smx_slope_5")),
        ("V5c: base + max(0, 1-abs(s5)) (宽奖励)",
         pl.col("_base_score") + pl.when(pl.col("_abs_smx_slope_5") <= 1.0).then(1.0 - pl.col("_abs_smx_slope_5")).otherwise(0.0)),
        ("V5d: base + max(0, 0.3-abs(s5))*3 (窄奖励强)",
         pl.col("_base_score") + pl.when(pl.col("_abs_smx_slope_5") <= 0.3).then((0.3 - pl.col("_abs_smx_slope_5")) * 3.0).otherwise(0.0)),
        ("V5e: base + max(0, 1-abs(s5))*0.5 (宽奖励弱)",
         pl.col("_base_score") + pl.when(pl.col("_abs_smx_slope_5") <= 1.0).then((1.0 - pl.col("_abs_smx_slope_5")) * 0.5).otherwise(0.0)),
        ("V5f: base + max(0, 0.5-abs(s5))*2 + max(0, 0.5-abs(s10))*1 (双周期)",
         pl.col("_base_score")
         + pl.when(pl.col("_abs_smx_slope_5") <= 0.5).then((0.5 - pl.col("_abs_smx_slope_5")) * 2.0).otherwise(0.0)
         + pl.when(pl.col("_abs_smx_slope_10") <= 0.5).then((0.5 - pl.col("_abs_smx_slope_10")) * 1.0).otherwise(0.0)),
        ("V5g: base - max(0, abs(s5)-0.3)*3 (仅惩罚大角度)",
         pl.col("_base_score") - pl.when(pl.col("_abs_smx_slope_5") > 0.3).then((pl.col("_abs_smx_slope_5") - 0.3) * 3.0).otherwise(0.0)),
    ]

    print(f"\n  {'公式':<55} {'n_days':>7} {'n_total':>8} {'avg_last':>10} {'big_dn':>9} {'up_rate':>9}")
    print(f"  {'-'*55} {'-'*7} {'-'*8} {'-'*10} {'-'*9} {'-'*9}")

    for name, score_expr in score_formulas:
        df_scored = df_all.with_columns(score_expr.cast(pl.Float32).alias("_test_score"))
        # 模拟 top20: 每日选 top20
        df_top20 = df_scored.sort(["date", "_test_score"], descending=[False, True])
        df_top20 = df_top20.group_by("date", maintain_order=True).head(20)

        n_total = len(df_top20)
        n_days = df_top20["date"].n_unique()
        if n_total == 0:
            continue
        avg_last = float(df_top20["last_ret"].mean())
        big_dn = df_top20.filter(pl.col("min_ret") < -0.15).height / n_total
        up_rate = df_top20.filter(pl.col("last_ret") > 0.05).height / n_total
        print(f"  {name:<55} {n_days:>7} {n_total:>8} {avg_last:>+9.2%} {big_dn:>8.1%} {up_rate:>8.1%}")

    # ============================================================
    # 10. 7月单独 top20 表现对比
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  10. 7月单独 top20 表现对比 (最关键)")
    print(f"{'='*120}")
    df_july_all = df_all.filter(pl.col("period") == "2026-07")
    print(f"  7月候选池: {len(df_july_all)} 行, {df_july_all['date'].n_unique()} 天")

    print(f"\n  {'公式':<55} {'n_total':>8} {'avg_last':>10} {'big_dn':>9} {'up_rate':>9}")
    print(f"  {'-'*55} {'-'*8} {'-'*10} {'-'*9} {'-'*9}")

    for name, score_expr in score_formulas:
        df_scored = df_july_all.with_columns(score_expr.cast(pl.Float32).alias("_test_score"))
        df_top20 = df_scored.sort(["date", "_test_score"], descending=[False, True])
        df_top20 = df_top20.group_by("date", maintain_order=True).head(20)

        n_total = len(df_top20)
        if n_total == 0:
            continue
        avg_last = float(df_top20["last_ret"].mean())
        big_dn = df_top20.filter(pl.col("min_ret") < -0.15).height / n_total
        up_rate = df_top20.filter(pl.col("last_ret") > 0.05).height / n_total
        print(f"  {name:<55} {n_total:>8} {avg_last:>+9.2%} {big_dn:>8.1%} {up_rate:>8.1%}")

    # ============================================================
    # 总结
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  总结: SMX 特征规律是否有效?")
    print(f"{'='*120}")
    print(f"  1. 查看 section 2 (abs(smx_slope_5) 分桶): 如果 avg_last 随平稳度单调递增, 则规律有效")
    print(f"  2. 查看 section 7 (smx_flat_bonus 分桶): 如果 avg_last 随 bonus 单调递增, 则当前公式合理")
    print(f"  3. 查看 section 9 (跨期 top20): 哪个评分公式 avg_last 最高 + big_dn 最低")
    print(f"  4. 查看 section 10 (7月 top20): 7月单独表现, 哪个公式最优")


if __name__ == "__main__":
    main()
