"""V6 因子共振探索 — 在V5g候选池上分析33因子事件与SMX的共振

任务:
  1. 加载V5g候选池 (V4-l + close_vs_smx>=-1 + SMX过滤)
  2. 对每个候选计算33个因子的6种状态 + 关键事件 (金叉/突破均线/极值反弹)
  3. 分析每个因子事件在V5g候选池内的收益差异 (vs V5g baseline)
  4. 找出与SMX共振最强的Top因子事件 (avg_last显著提升)
  5. 测试2-3个事件组合的共振效果

因子事件定义:
  状态类:
    extreme_low:  因子 <= rolling p10 (历史极低)
    extreme_high: 因子 >= rolling p90 (历史极高)
    trend_up:     因子日diff > 0 (上升)
    trend_dn:     因子日diff < 0 (下降)
  突破类:
    break_up_p30: 因子上穿 p30 (从超跌区反弹)
    break_dn_p70: 因子下穿 p70 (从超涨区回落)
    break_zero:   因子上穿0轴 (DIF/MACD/CCI等关键零位突破)
  金叉类 (仅适用于成对因子):
    kdj_gold:     K上穿D (KDJ金叉)
    macd_gold:    DIF上穿DEA (MACD金叉)
  关键位置:
    cci_rebound:  CCI从<-100反弹到>=-100
    rsi_rebound:  RSI从<30反弹到>=30

样本: 跨10个下跌期 + 7月 (与10脚本一致, 24,090候选)
未来收益: 10日 last_ret / min_ret / max_ret

输出:
  - 每个因子事件的样本量, avg_last, big_dn_rate, vs baseline差异
  - Top 20 共振事件 (avg_last提升最大)
  - 组合共振测试 (Top 2/3 事件组合)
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

def sma_tdx_np(x, n, m=1):
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan)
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


def ema_tdx_np(x, n):
    if n < 1:
        n = 1
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan)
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


def ema_tdx_dynamic_np(x, n_arr):
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_arr = np.asarray(n_arr, dtype=np.float64)
    y = np.full_like(x, np.nan)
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


def add_smx(df):
    print(f"  计算 SMX 生命线...")
    df = df.sort(["symbol", "date"])
    symbols = df["symbol"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    opens = df["open"].to_numpy()
    smx_arr = np.full(len(closes), np.nan)
    sym_change = np.where(symbols[:-1] != symbols[1:])[0] + 1
    sym_starts = np.concatenate([[0], sym_change])
    sym_ends = np.concatenate([sym_change, [len(symbols)]])
    for s, e in zip(sym_starts, sym_ends):
        smx = compute_smx(closes[s:e], highs[s:e], lows[s:e], opens[s:e])
        smx_arr[s:e] = smx
    df = df.with_columns(pl.Series("smx", smx_arr, dtype=pl.Float64))
    df = df.with_columns([
        ((pl.col("smx") / pl.col("smx").shift(5).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_5"),
        ((pl.col("close") / pl.col("smx") - 1.0) * 100.0).cast(pl.Float32).alias("_close_vs_smx"),
    ])
    return df


# ============== 因子列表 ==============

ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 零轴类因子 (可突破0轴)
ZERO_AXIS_FACTORS = ["dif", "dea", "macd", "cci", "j", "adtm"]

# 成对因子 (可金叉)
PAIR_FACTORS = {
    "kdj_gold": ("k", "d"),     # K上穿D
    "macd_gold": ("dif", "dea"), # DIF上穿DEA
    "dxqr_gold": ("qd", "sd"),   # QD上穿SD
    "zlcc_gold": ("zl6", "zl12"), # ZL6上穿ZL12
    "vol_gold": ("mavol5", "mavol35"), # 短期均量上穿长期均量
}

# CCI/RSI 关键阈值事件
THRESHOLD_EVENTS = {
    "cci_rebound_100": ("cci", -100, "up"),   # CCI从<-100反弹到>=-100
    "cci_rebound_0": ("cci", 0, "up"),         # CCI上穿0
    "rsi1_rebound_30": ("rsi1", 30, "up"),     # RSI1从<30反弹到>=30
    "rsi1_rebound_50": ("rsi1", 50, "up"),     # RSI1上穿50
    "j_rebound_0": ("j", 0, "up"),             # J从<0反弹到>=0
    "macd_rebound_0": ("macd", 0, "up"),       # MACD上穿0
    "dif_rebound_0": ("dif", 0, "up"),         # DIF上穿0
}

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282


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
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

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
    # Rolling 分位 (仅 lb)
    c = pl.col("d_lb")
    rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW).over("symbol")
    df = df.with_columns([
        (rm + Z_P10 * rs).cast(pl.Float32).alias("_p10_lb"),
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


def add_factor_states(df):
    """计算33个因子的6种状态 + 关键事件"""
    print(f"  计算33个因子状态 + 事件...")

    # Rolling 分位 (33个因子)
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

    # 因子状态 (extreme_low, extreme_high, break_up_p30, break_dn_p70, trend_up, trend_dn)
    state_exprs = []
    for factor in ALL_FACTORS:
        val = pl.col(f"d_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        p90 = pl.col(f"_p90_{factor}")
        delta = pl.col(f"_delta_{factor}")
        prev = val.shift(1).over("symbol")
        not_null = val.is_not_null()

        state_exprs.extend([
            ((val <= p10) & not_null & p10.is_not_null()).alias(f"_el_{factor}"),
            ((val >= p90) & not_null & p90.is_not_null()).alias(f"_eh_{factor}"),
            ((prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()).alias(f"_bup_{factor}"),
            ((prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()).alias(f"_bdn_{factor}"),
            ((delta > 0) & delta.is_not_null()).alias(f"_tup_{factor}"),
            ((delta < 0) & delta.is_not_null()).alias(f"_tdn_{factor}"),
        ])
    df = df.with_columns(state_exprs)

    # 零轴突破事件
    zero_exprs = []
    for factor in ZERO_AXIS_FACTORS:
        val = pl.col(f"d_{factor}")
        prev = val.shift(1).over("symbol")
        zero_exprs.append(
            ((prev < 0) & (val >= 0) & val.is_not_null() & prev.is_not_null()).alias(f"_brk0_{factor}")
        )
    df = df.with_columns(zero_exprs)

    # 金叉事件
    pair_exprs = []
    for pair_name, (f_fast, f_slow) in PAIR_FACTORS.items():
        fast = pl.col(f"d_{f_fast}")
        slow = pl.col(f"d_{f_slow}")
        fast_prev = fast.shift(1).over("symbol")
        slow_prev = slow.shift(1).over("symbol")
        pair_exprs.append(
            ((fast_prev <= slow_prev) & (fast > slow) & fast.is_not_null() & slow.is_not_null()
             & fast_prev.is_not_null() & slow_prev.is_not_null()).alias(f"_gold_{pair_name}")
        )
    df = df.with_columns(pair_exprs)

    # 阈值反弹事件
    thr_exprs = []
    for event_name, (factor, threshold, direction) in THRESHOLD_EVENTS.items():
        val = pl.col(f"d_{factor}")
        prev = val.shift(1).over("symbol")
        thr_exprs.append(
            ((prev < threshold) & (val >= threshold) & val.is_not_null() & prev.is_not_null()).alias(f"_thr_{event_name}")
        )
    df = df.with_columns(thr_exprs)

    # 量价特征
    df = df.with_columns([
        pl.col("volume").rolling_mean(20).over("symbol").alias("_vol_ma20"),
    ])
    df = df.with_columns([
        ((pl.col("volume") < pl.col("_vol_ma20") * 0.5) & pl.col("_vol_ma20").is_not_null()).alias("_vol_dryup"),
        ((pl.col("volume") > pl.col("_vol_ma20") * 2.0) & pl.col("_vol_ma20").is_not_null()).alias("_vol_surge"),
    ])

    return df


def get_future_returns_for_period(raw_df, target_dates, holding_days=10):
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


def main():
    print("=" * 120)
    print(" V6 因子共振探索 — 在V5g候选池上分析33因子事件与SMX的共振")
    print("=" * 120)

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
        df = add_factor_states(df)

        # V5g 候选池 = V4-l + close_vs_smx>=-1
        v5g_filter = (pl.col("_bear_align")
                     & (pl.col("_rp_60d") <= -0.05)
                     & (pl.col("_rp_5d") >= 0)
                     & pl.col("_lb_el")
                     & (pl.col("_close_vs_smx") >= -1))

        df_v5g = df.filter(v5g_filter)
        if df_v5g.is_empty():
            print(f"  V5g 候选池为空")
            continue

        # 加载未来收益
        future_end = end_d + timedelta(days=30)
        raw_future = pl.read_parquet(
            _list_parquet_files(start_d, future_end, RAW_DAILY_DIR),
            columns=["symbol", "date", "high", "low", "close"]
        )

        target_dates = sorted(df_v5g["date"].unique().to_list())
        label_stats_dict = get_future_returns_for_period(raw_future, target_dates, holding_days=10)

        period_candidates = []
        for target_dt, label_stats in label_stats_dict.items():
            day_cands = df_v5g.filter(pl.col("date") == target_dt)
            joined = day_cands.join(label_stats, on="symbol", how="inner")
            if not joined.is_empty():
                period_candidates.append(joined)

        if not period_candidates:
            continue

        period_df = pl.concat(period_candidates, how="diagonal_relaxed")
        period_df = period_df.with_columns(pl.lit(period_name).alias("period"))
        all_candidates.append(period_df)
        print(f"  V5g 候选+未来收益: {len(period_df)} 行 ({period_df['date'].n_unique()} 天)")

    if not all_candidates:
        print("\n  ✗ 无候选数据")
        return

    df_all = pl.concat(all_candidates, how="diagonal_relaxed")
    print(f"\n  跨期总候选: {len(df_all)} 行, {df_all['date'].n_unique()} 天, {df_all['period'].n_unique()} 期")

    # 收集所有事件列名
    event_cols = []
    for factor in ALL_FACTORS:
        event_cols.append((f"{factor}_extreme_low", f"_el_{factor}"))
        event_cols.append((f"{factor}_extreme_high", f"_eh_{factor}"))
        event_cols.append((f"{factor}_break_up_p30", f"_bup_{factor}"))
        event_cols.append((f"{factor}_break_dn_p70", f"_bdn_{factor}"))
        event_cols.append((f"{factor}_trend_up", f"_tup_{factor}"))
        event_cols.append((f"{factor}_trend_dn", f"_tdn_{factor}"))
    for factor in ZERO_AXIS_FACTORS:
        event_cols.append((f"{factor}_break_zero", f"_brk0_{factor}"))
    for pair_name in PAIR_FACTORS:
        event_cols.append((f"{pair_name}_golden_cross", f"_gold_{pair_name}"))
    for event_name in THRESHOLD_EVENTS:
        event_cols.append((f"{event_name}", f"_thr_{event_name}"))
    event_cols.append(("vol_dryup", "_vol_dryup"))
    event_cols.append(("vol_surge", "_vol_surge"))

    # ============================================================
    # 1. V5g Baseline 表现
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  1. V5g Baseline (无事件过滤) - 跨期所有候选")
    print(f"{'='*120}")
    base_n = len(df_all)
    base_avg_last = float(df_all["last_ret"].mean())
    base_avg_min = float(df_all["min_ret"].mean())
    base_up = df_all.filter(pl.col("last_ret") > 0.05).height / base_n
    base_big_dn = df_all.filter(pl.col("min_ret") < -0.15).height / base_n
    print(f"  样本: {base_n}")
    print(f"  avg_last: {base_avg_last:+.2%}, avg_min: {base_avg_min:+.2%}")
    print(f"  up_rate(>5%): {base_up:.1%}, big_dn(<-15%): {base_big_dn:.1%}")

    # ============================================================
    # 2. 单事件共振分析 (V5g + event vs V5g baseline)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  2. 单事件共振分析 (V5g + event vs V5g baseline)")
    print(f"{'='*120}")
    print(f"  {'event':<35} {'n':>6} {'avg_last':>10} {'big_dn':>9} {'up_rate':>9} {'Δ_last':>10} {'Δ_big_dn':>10} {'signal':>10}")
    print(f"  {'-'*35} {'-'*6} {'-'*10} {'-'*9} {'-'*9} {'-'*10} {'-'*10} {'-'*10}")

    event_results = []
    for event_name, col in event_cols:
        if col not in df_all.columns:
            continue
        sub = df_all.filter(pl.col(col))
        n = len(sub)
        if n < 30:  # 至少30个样本
            continue
        avg_last = float(sub["last_ret"].mean())
        avg_min = float(sub["min_ret"].mean())
        up = sub.filter(pl.col("last_ret") > 0.05).height / n
        big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
        delta_last = avg_last - base_avg_last
        delta_big_dn = big_dn - base_big_dn

        # 信号判定
        signal = ""
        if delta_last > 0.02 and delta_big_dn < -0.02:
            signal = "★STRONG"
        elif delta_last > 0.01:
            signal = "UP"
        elif delta_last < -0.02:
            signal = "DN"

        event_results.append({
            "event": event_name,
            "col": col,
            "n": n,
            "avg_last": avg_last,
            "avg_min": avg_min,
            "up_rate": up,
            "big_dn": big_dn,
            "delta_last": delta_last,
            "delta_big_dn": delta_big_dn,
            "signal": signal,
        })
        if abs(delta_last) > 0.005 or signal:
            print(f"  {event_name:<35} {n:>6} {avg_last:>+9.2%} {big_dn:>8.1%} {up:>8.1%} {delta_last:>+9.2%} {delta_big_dn:>+9.1%} {signal:>10}")

    # ============================================================
    # 3. Top 20 共振事件 (avg_last提升最大)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  3. Top 20 共振事件 (avg_last提升最大, n>=50)")
    print(f"{'='*120}")
    sorted_events = sorted([e for e in event_results if e["n"] >= 50],
                          key=lambda x: x["delta_last"], reverse=True)
    print(f"  {'rank':>4} {'event':<35} {'n':>6} {'avg_last':>10} {'big_dn':>9} {'Δ_last':>10} {'Δ_big_dn':>10}")
    print(f"  {'-'*4} {'-'*35} {'-'*6} {'-'*10} {'-'*9} {'-'*10} {'-'*10}")
    for i, e in enumerate(sorted_events[:20]):
        print(f"  {i+1:>4} {e['event']:<35} {e['n']:>6} {e['avg_last']:>+9.2%} {e['big_dn']:>8.1%} "
              f"{e['delta_last']:>+9.2%} {e['delta_big_dn']:>+9.1%}")

    # ============================================================
    # 4. 7月单独分析 Top 20 共振事件
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  4. 7月单独 Top 20 共振事件 (7月候选 + 事件, n>=10)")
    print(f"{'='*120}")
    df_july = df_all.filter(pl.col("period") == "2026-07")
    july_base_n = len(df_july)
    july_base_avg_last = float(df_july["last_ret"].mean()) if july_base_n > 0 else 0
    july_base_big_dn = df_july.filter(pl.col("min_ret") < -0.15).height / july_base_n if july_base_n > 0 else 0
    print(f"  7月 V5g baseline: n={july_base_n}, avg_last={july_base_avg_last:+.2%}, big_dn={july_base_big_dn:.1%}")

    july_event_results = []
    for event_name, col in event_cols:
        if col not in df_july.columns:
            continue
        sub = df_july.filter(pl.col(col))
        n = len(sub)
        if n < 10:
            continue
        avg_last = float(sub["last_ret"].mean())
        big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
        up = sub.filter(pl.col("last_ret") > 0.05).height / n
        delta_last = avg_last - july_base_avg_last
        delta_big_dn = big_dn - july_base_big_dn
        july_event_results.append({
            "event": event_name, "col": col, "n": n,
            "avg_last": avg_last, "big_dn": big_dn, "up_rate": up,
            "delta_last": delta_last, "delta_big_dn": delta_big_dn,
        })

    july_sorted = sorted(july_event_results, key=lambda x: x["delta_last"], reverse=True)
    print(f"\n  {'rank':>4} {'event':<35} {'n':>6} {'avg_last':>10} {'big_dn':>9} {'Δ_last':>10} {'Δ_big_dn':>10}")
    print(f"  {'-'*4} {'-'*35} {'-'*6} {'-'*10} {'-'*9} {'-'*10} {'-'*10}")
    for i, e in enumerate(july_sorted[:20]):
        print(f"  {i+1:>4} {e['event']:<35} {e['n']:>6} {e['avg_last']:>+9.2%} {e['big_dn']:>8.1%} "
              f"{e['delta_last']:>+9.2%} {e['delta_big_dn']:>+9.1%}")

    # ============================================================
    # 5. 组合共振测试 (Top 3 事件两两组合)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  5. 组合共振测试 (Top 5 跨期事件两两组合)")
    print(f"{'='*120}")
    top5_events = sorted_events[:5]
    print(f"  Top 5 跨期事件: {[e['event'] for e in top5_events]}")
    print(f"\n  {'combo':<70} {'n':>6} {'avg_last':>10} {'big_dn':>9} {'Δ_last':>10}")
    print(f"  {'-'*70} {'-'*6} {'-'*10} {'-'*9} {'-'*10}")
    print(f"  {'V5g baseline':<70} {base_n:>6} {base_avg_last:>+9.2%} {base_big_dn:>8.1%} {0:>+9.2%}")
    for i in range(len(top5_events)):
        for j in range(i+1, len(top5_events)):
            e1 = top5_events[i]
            e2 = top5_events[j]
            sub = df_all.filter(pl.col(e1["col"]) & pl.col(e2["col"]))
            n = len(sub)
            if n < 20:
                continue
            avg_last = float(sub["last_ret"].mean())
            big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
            delta_last = avg_last - base_avg_last
            combo_name = f"{e1['event']} + {e2['event']}"
            print(f"  {combo_name:<70} {n:>6} {avg_last:>+9.2%} {big_dn:>8.1%} {delta_last:>+9.2%}")

    # ============================================================
    # 6. 7月组合共振测试
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  6. 7月组合共振测试 (Top 5 七月事件两两组合)")
    print(f"{'='*120}")
    july_top5 = july_sorted[:5]
    print(f"  Top 5 7月事件: {[e['event'] for e in july_top5]}")
    print(f"\n  {'combo':<70} {'n':>4} {'avg_last':>10} {'big_dn':>9} {'Δ_last':>10}")
    print(f"  {'-'*70} {'-'*4} {'-'*10} {'-'*9} {'-'*10}")
    print(f"  {'V5g baseline (7月)':<70} {july_base_n:>4} {july_base_avg_last:>+9.2%} {july_base_big_dn:>8.1%} {0:>+9.2%}")
    for i in range(len(july_top5)):
        for j in range(i+1, len(july_top5)):
            e1 = july_top5[i]
            e2 = july_top5[j]
            sub = df_july.filter(pl.col(e1["col"]) & pl.col(e2["col"]))
            n = len(sub)
            if n < 5:
                continue
            avg_last = float(sub["last_ret"].mean())
            big_dn = sub.filter(pl.col("min_ret") < -0.15).height / n
            delta_last = avg_last - july_base_avg_last
            combo_name = f"{e1['event']} + {e2['event']}"
            print(f"  {combo_name:<70} {n:>4} {avg_last:>+9.2%} {big_dn:>8.1%} {delta_last:>+9.2%}")

    # ============================================================
    # 7. 总结 + V6 设计建议
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  7. 总结 + V6 设计建议")
    print(f"{'='*120}")
    print(f"""
  分析样本:
    跨期: {len(df_all)} 候选 (10个下跌期 + 7月), baseline avg_last={base_avg_last:+.2%}, big_dn={base_big_dn:.1%}
    7月: {july_base_n} 候选, baseline avg_last={july_base_avg_last:+.2%}, big_dn={july_base_big_dn:.1%}

  跨期 Top 5 共振事件 (avg_last提升最大):""")
    for i, e in enumerate(sorted_events[:5]):
        print(f"    {i+1}. {e['event']}: n={e['n']}, avg_last={e['avg_last']:+.2%}, Δ={e['delta_last']:+.2%}, big_dn={e['big_dn']:.1%}")

    print(f"\n  7月 Top 5 共振事件:")
    for i, e in enumerate(july_sorted[:5]):
        print(f"    {i+1}. {e['event']}: n={e['n']}, avg_last={e['avg_last']:+.2%}, Δ={e['delta_last']:+.2%}, big_dn={e['big_dn']:.1%}")

    print(f"""
  V6 设计建议:
    - 选取跨期+7月都有效的共振事件 (跨期 Δ_last>0 且 7月 Δ_last>0)
    - 将这些事件作为额外过滤条件 或 评分加权
    - 测试 V6 = V5g + Top共振事件过滤 的实际 top20 表现
""")


if __name__ == "__main__":
    main()
