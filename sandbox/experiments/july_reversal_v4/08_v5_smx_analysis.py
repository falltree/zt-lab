"""V5 物种设计 - SMX生命线角度分析

任务:
  1. 实现通达信SMX生命线公式
  2. 计算SMX生命线的角度(斜率/变化率)
  3. 分析在V4-l硬过滤下, 不同SMX角度对应的avg_last差异
  4. 验证用户观察: "生命线越横越平, 股价从底部上涨概率越大"
  5. 找出最优的SMX角度过滤条件

通达信公式:
  日均价:=(C*3+H+L+O)/6;
  SA1:=MA(C,5);
  JUNJ:=IF(C>SA1,L,H);
  ED1:=(-2*REF(JUNJ,2)+REF(JUNJ,1)+2*JUNJ);
  JF1:=SMA(SMA(ED1,3,1),3,1);
  XAM1:=FLOOR(((JF1-MA(JF1,5))/MA(JF1,5)*100)/5);
  生命线:SMA(SMA((EMA(日均价,ABS(5- XAM1))),3,1),3,1);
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


# ============== 通达信公式实现 ==============

def sma_tdx_np(x: np.ndarray, n: int, m: int = 1) -> np.ndarray:
    """通达信SMA: Y = (M*X + (N-M)*Y_prev) / N, 递推实现"""
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    # 找第一个有效值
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
    """通达信EMA: Y = (2*X + (N-1)*Y_prev) / (N+1)"""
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
    """动态周期EMA: 每个bar的周期由n_arr给出"""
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
    """计算生命线SMX
    输入: 1D numpy数组 (单只股票的时间序列)
    输出: SMX生命线
    """
    close = np.asarray(close, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    open_ = np.asarray(open_, dtype=np.float64)

    # 1. 日均价
    avg_price = (close * 3 + high + low + open_) / 6.0

    # 2. SA1 = MA(C, 5)
    sa1 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        sa1[i] = close[i-4:i+1].mean()

    # 3. JUNJ = IF(C > SA1, L, H)
    # 处理初始无效值: 当sa1无效时, 用close作为默认
    junj = np.where(np.isnan(sa1), close, np.where(close > sa1, low, high))

    # 4. ED1 = -2*REF(JUNJ,2) + REF(JUNJ,1) + 2*JUNJ
    ed1 = np.full_like(close, np.nan)
    for i in range(2, len(close)):
        ed1[i] = -2 * junj[i-2] + junj[i-1] + 2 * junj[i]

    # 5. JF1 = SMA(SMA(ED1, 3, 1), 3, 1)
    # 将NaN填充为0避免递推出问题, 但保留mask
    ed1_filled = np.where(np.isnan(ed1), 0.0, ed1)
    sma_inner = sma_tdx_np(ed1_filled, 3, 1)
    jf1 = sma_tdx_np(sma_inner, 3, 1)

    # 6. XAM1 = FLOOR(((JF1 - MA(JF1, 5)) / MA(JF1, 5) * 100) / 5)
    ma_jf1_5 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        ma_jf1_5[i] = jf1[i-4:i+1].mean()

    pct = (jf1 - ma_jf1_5) / np.where(ma_jf1_5 == 0, np.nan, ma_jf1_5) * 100
    xam1 = np.floor(pct / 5)
    # 处理NaN: 用0填充
    xam1 = np.where(np.isnan(xam1), 0.0, xam1)

    # 7. 生命线 = SMA(SMA(EMA(日均价, ABS(5 - XAM1)), 3, 1), 3, 1)
    # 动态EMA周期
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
    """添加 V4-l 所需特征 + SMX生命线"""
    # Rolling 分位 (仅 lb)
    c = pl.col("d_lb")
    rm = c.rolling_mean(120).over("symbol")
    rs = c.rolling_std(120).over("symbol")
    df = df.with_columns([
        (rm + (-1.282) * rs).cast(pl.Float32).alias("_p10_lb"),
    ])

    # 均线 + rp + bear_align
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
    """按symbol分组计算SMX生命线 + 角度"""
    # 转为pandas-like处理 (用 polars group_by + map_elements)
    # 实际上用 polars 的 map_elements 在 groups 内处理

    # 转换为list of arrays 按 symbol 分组
    print(f"  计算 SMX 生命线...")
    # 用 polars 的 group_by + map
    # 先 sort by date within symbol
    df = df.sort(["symbol", "date"])

    # 按 symbol 分组, 计算 SMX
    smx_list = []
    smx_slope_5_list = []
    smx_slope_3_list = []
    smx_angle_5_list = []  # 5日角度(百分比变化)
    smx_above_close_list = []  # 0/1: SMX > close (生命线在股价之上)

    # 转为 numpy 加速
    symbols = df["symbol"].to_numpy()
    dates = df["date"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    opens = df["open"].to_numpy()

    smx_arr = np.full(len(closes), np.nan, dtype=np.float64)

    # 找每个symbol的边界
    sym_change = np.where(symbols[:-1] != symbols[1:])[0] + 1
    sym_starts = np.concatenate([[0], sym_change])
    sym_ends = np.concatenate([sym_change, [len(symbols)]])

    for s, e in zip(sym_starts, sym_ends):
        smx = compute_smx(closes[s:e], highs[s:e], lows[s:e], opens[s:e])
        smx_arr[s:e] = smx

    df = df.with_columns(pl.Series("smx", smx_arr, dtype=pl.Float64))

    # 计算SMX角度/斜率
    df = df.with_columns([
        # 5日SMX角度: (smx - smx_5days_ago) / smx_5days_ago * 100
        ((pl.col("smx") / pl.col("smx").shift(5).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_5"),
        # 3日SMX角度
        ((pl.col("smx") / pl.col("smx").shift(3).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_3"),
        # 10日SMX角度
        ((pl.col("smx") / pl.col("smx").shift(10).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_10"),
        # close vs smx
        ((pl.col("close") / pl.col("smx") - 1.0) * 100.0).cast(pl.Float32).alias("_close_vs_smx"),
    ])
    return df


def get_future_returns(raw_df, target_date, holding_days=10):
    end_date = target_date + timedelta(days=holding_days * 2)
    future = raw_df.filter((pl.col("date") > target_date) & (pl.col("date") <= end_date))
    if future.is_empty():
        return None
    future = future.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)
    target_close = raw_df.filter(pl.col("date") == target_date).select(["symbol", "close"]).rename({"close": "pick_close"})
    joined = future.join(target_close, on="symbol", how="inner")
    if joined.is_empty():
        return None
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
    return stats.select(["symbol", "max_ret", "min_ret", "last_ret"])


def evaluate_filter(df_target, label_stats, filter_expr):
    filtered = df_target.filter(filter_expr)
    n_total = len(filtered)
    if n_total == 0 or label_stats is None:
        return None
    joined = filtered.join(label_stats, on="symbol", how="inner")
    if joined.is_empty():
        return None
    n_total = len(joined)
    n_up = joined.filter(pl.col("last_ret") > 0.05).height
    n_dn = joined.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = joined.filter(pl.col("min_ret") < -0.15).height
    return {
        "n_total": int(n_total),
        "n_up": int(n_up),
        "n_dn": int(n_dn),
        "n_big_dn": int(n_big_dn),
        "precision": n_up / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "dn_rate": n_dn / n_total if n_total > 0 else 0,
        "avg_last": float(joined["last_ret"].mean()),
        "avg_min": float(joined["min_ret"].mean()),
    }


def main():
    print("=" * 80)
    print(" V5 物种设计 - SMX生命线角度分析")
    print("=" * 80)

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

    # 跨期汇总
    all_combo_results = defaultdict(lambda: {"n_total": 0, "n_up": 0, "n_dn": 0, "n_big_dn": 0,
                                              "sum_last": 0.0, "sum_min": 0.0, "n_days": 0})

    for period_name, start_d, end_d in test_periods:
        print(f"\n{'='*100}")
        print(f"  下跌期: {period_name}  ({start_d} ~ {end_d})")
        print(f"{'='*100}")

        df = load_cs_and_ohlcv(start_d, end_d, warmup_days=200)
        if df.is_empty():
            continue
        df = add_features(df)
        df = add_smx(df)

        # 加载未来收益
        future_end = end_d + timedelta(days=30)
        raw_future = pl.read_parquet(
            _list_parquet_files(start_d, future_end, RAW_DAILY_DIR),
            columns=["symbol", "date", "high", "low", "close"]
        )

        all_dates = sorted(df["date"].unique().to_list())
        label_stats_dict = {}
        for target_dt in all_dates:
            label_stats = get_future_returns(raw_future, target_dt, holding_days=10)
            if label_stats is not None and not label_stats.is_empty():
                label_stats_dict[target_dt] = label_stats

        # === 1. V4-l baseline (无SMX过滤) ===
        v4l_filter = (pl.col("_bear_align")
                      & (pl.col("_rp_60d") <= -0.05)
                      & (pl.col("_rp_5d") >= 0)
                      & pl.col("_lb_el"))

        # === 2. V4-l + 不同SMX角度过滤 ===
        combos = [
            ("V4-l baseline", v4l_filter),
            ("V4-l + smx_slope_5 >= -0.5", v4l_filter & (pl.col("_smx_slope_5") >= -0.5)),
            ("V4-l + smx_slope_5 >= -0.3", v4l_filter & (pl.col("_smx_slope_5") >= -0.3)),
            ("V4-l + smx_slope_5 >= -0.2", v4l_filter & (pl.col("_smx_slope_5") >= -0.2)),
            ("V4-l + smx_slope_5 >= 0", v4l_filter & (pl.col("_smx_slope_5") >= 0)),
            ("V4-l + smx_slope_3 >= -0.3", v4l_filter & (pl.col("_smx_slope_3") >= -0.3)),
            ("V4-l + smx_slope_3 >= 0", v4l_filter & (pl.col("_smx_slope_3") >= 0)),
            ("V4-l + smx_slope_10 >= -1.0", v4l_filter & (pl.col("_smx_slope_10") >= -1.0)),
            ("V4-l + smx_slope_10 >= -0.5", v4l_filter & (pl.col("_smx_slope_10") >= -0.5)),
            # 角度变化率过滤: smx_slope_5 > smx_slope_10 (短期比长期更平稳/向上)
            ("V4-l + smx_slope_5 > smx_slope_10", v4l_filter & (pl.col("_smx_slope_5") > pl.col("_smx_slope_10"))),
            # 角度绝对值小 (近水平)
            ("V4-l + abs(smx_slope_5) <= 0.3", v4l_filter & (pl.col("_smx_slope_5").abs() <= 0.3)),
            ("V4-l + abs(smx_slope_5) <= 0.5", v4l_filter & (pl.col("_smx_slope_5").abs() <= 0.5)),
            # V4-l + close 接近 smx (即将突破)
            ("V4-l + close_vs_smx >= -3", v4l_filter & (pl.col("_close_vs_smx") >= -3)),
            ("V4-l + close_vs_smx >= -1", v4l_filter & (pl.col("_close_vs_smx") >= -1)),
            # V4-l + 角度平稳 + close接近smx
            ("V4-l + smx_slope_5>=-0.3 + close_vs_smx>=-2",
             v4l_filter & (pl.col("_smx_slope_5") >= -0.3) & (pl.col("_close_vs_smx") >= -2)),
            ("V4-l + abs(smx_slope_5)<=0.3 + close_vs_smx>=-2",
             v4l_filter & (pl.col("_smx_slope_5").abs() <= 0.3) & (pl.col("_close_vs_smx") >= -2)),
        ]

        print(f"\n  {'combo':<60} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
        print(f"  {'-'*60} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

        period_combo_results = defaultdict(lambda: {"n_total": 0, "n_up": 0, "n_dn": 0, "n_big_dn": 0,
                                                     "sum_last": 0.0, "sum_min": 0.0, "n_days": 0})
        for name, expr in combos:
            for target_dt in all_dates:
                df_target = df.filter(pl.col("date") == target_dt)
                label_stats = label_stats_dict.get(target_dt)
                r = evaluate_filter(df_target, label_stats, expr)
                if r is None:
                    continue
                s = period_combo_results[name]
                s["n_total"] += r["n_total"]
                s["n_up"] += r["n_up"]
                s["n_dn"] += r["n_dn"]
                s["n_big_dn"] += r["n_big_dn"]
                s["sum_last"] += r["avg_last"] * r["n_total"]
                s["sum_min"] += r["avg_min"] * r["n_total"]
                s["n_days"] += 1

                # 跨期汇总
                a = all_combo_results[name]
                a["n_total"] += r["n_total"]
                a["n_up"] += r["n_up"]
                a["n_dn"] += r["n_dn"]
                a["n_big_dn"] += r["n_big_dn"]
                a["sum_last"] += r["avg_last"] * r["n_total"]
                a["sum_min"] += r["avg_min"] * r["n_total"]
                a["n_days"] += 1

            s = period_combo_results[name]
            if s["n_total"] == 0:
                continue
            precision = s["n_up"] / s["n_total"]
            dn_rate = s["n_dn"] / s["n_total"]
            big_dn_rate = s["n_big_dn"] / s["n_total"]
            avg_last = s["sum_last"] / s["n_total"]
            avg_min = s["sum_min"] / s["n_total"]
            print(f"  {name:<60} {s['n_days']:>6} {s['n_total']:>7} {precision:>9.1%} {dn_rate:>8.1%} {big_dn_rate:>7.1%} {avg_last:>+9.2%} {avg_min:>+9.2%}")

    # ========== 跨期汇总 ==========
    print(f"\n\n{'='*120}")
    print(f"  跨期汇总 (按avg_last降序)")
    print(f"{'='*120}")
    print(f"  {'combo':<60} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
    print(f"  {'-'*60} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

    summary_rows = []
    for name, s in all_combo_results.items():
        if s["n_total"] == 0:
            continue
        precision = s["n_up"] / s["n_total"]
        dn_rate = s["n_dn"] / s["n_total"]
        big_dn_rate = s["n_big_dn"] / s["n_total"]
        avg_last = s["sum_last"] / s["n_total"]
        avg_min = s["sum_min"] / s["n_total"]
        summary_rows.append({
            "combo": name,
            "n_days": s["n_days"],
            "n_total": s["n_total"],
            "precision": precision,
            "dn_rate": dn_rate,
            "big_dn_rate": big_dn_rate,
            "avg_last": avg_last,
            "avg_min": avg_min,
        })

    summary_rows.sort(key=lambda x: x["avg_last"], reverse=True)
    for r in summary_rows:
        print(f"  {r['combo']:<60} {r['n_days']:>6} {r['n_total']:>7} {r['precision']:>9.1%} {r['dn_rate']:>8.1%} {r['big_dn_rate']:>7.1%} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%}")


if __name__ == "__main__":
    main()
