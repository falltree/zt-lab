"""V6 物种设计 — V5g + 因子共振加权 (基于12脚本发现)

核心发现 (来自 12_v6_factor_resonance_explore.py, 24,090候选×跨期+7月):
  跨期+7月双Top共振事件 (跨期 Δ_last>0 AND 7月 Δ_last>0):

  跨期 Top 共振事件 (n>=50):
    1. j_break_zero:      n=67,    Δ=+3.18%, big_dn=13.4% (样本太少)
    2. rsi1_extreme_high: n=363,   Δ=+2.80%, big_dn=8.5%
    3. mdi_extreme_low:   n=235,   Δ=+2.63%, big_dn=3.4% ★双Top10
    4. ub_break_dn_p70:   n=118,   Δ=+2.26%, big_dn=5.9%
    5. rsi1_rebound_30:   n=1187,  Δ=+1.86%, big_dn=13.3%
    6. cci_rebound_100:   n=1550,  Δ=+1.73%, big_dn=17.8% (big_dn太高)
    7. qd_break_up_p30:   n=1877,  Δ=+1.44%, big_dn=15.1% (big_dn太高)
    8. band_width_extreme_low: n=543, Δ=+1.43%, big_dn=10.9%
    9. zl6_extreme_low:   n=5425,  Δ=+1.32%, big_dn=8.2% ★样本大
   10. adx_break_up_p30:  n=195,   Δ=+1.14%, big_dn=7.7%
   11. zl3_break_up_p30:  n=895,   Δ=+1.11%, big_dn=6.8% ★big_dn较低
   12. cci_break_up_p30:  n=2479,  Δ=+1.04%, big_dn=15.4%
   13. vol_break_up_p30:  n=3026,  Δ=+0.96%, big_dn=8.0%
   14. qd_extreme_high:   n=2196,  Δ=+0.92%, big_dn=5.1% ★big_dn较低, 双Top20
   15. macd_break_zero:   n=5051,  Δ=+0.89%, big_dn=8.0%

  7月 Top 共振事件 (n>=10):
    1. d_extreme_high:    n=94,   Δ=+4.77%, big_dn=0.0% (7月)
    2. k_extreme_high:    n=285,  Δ=+4.10%, big_dn=0.4%
    3. jzd_trend_dn:      n=519,  Δ=+3.28%, big_dn=1.0% ★样本大
    4. jqd_extreme_low:   n=134,  Δ=+3.23%, big_dn=1.5%
    5. mdi_extreme_low:   n=12,   Δ=+3.20%, big_dn=0.0% ★跨期+7月双Top
    6. mavol5_break_dn_p70: n=42, Δ=+2.90%, big_dn=2.4%
    7. macd_extreme_high: n=349,  Δ=+2.78%, big_dn=0.3%
    8. jsd_break_dn_p70:  n=60,   Δ=+2.75%, big_dn=0.0%
    9. zd_break_up_p30:   n=160,  Δ=+2.65%, big_dn=0.6%
   10. zl1_extreme_high:  n=69,   Δ=+2.47%, big_dn=1.4%
   11. pdi_extreme_low:   n=85,   Δ=+2.35%, big_dn=3.5%
   12. mavol5_extreme_low: n=62,  Δ=+2.29%, big_dn=0.0%
   13. j_extreme_high:    n=823,  Δ=+1.97%, big_dn=2.2% ★样本大
   14. qd_extreme_high:   n=313,  Δ=+1.59%, big_dn=1.0% ★跨期+7月双Top
   15. zl12_break_up_p30: n=56,   Δ=+1.45%, big_dn=7.1%

V6 设计策略:
  策略A: V6a = V5g + 共振硬过滤 (至少1个共振事件触发)
  策略B: V6b = V5g + 共振加权 (评分公式加入共振bonus)
  策略C: V6c = V5g + 数据驱动权重 (权重 = Δ_last * scale)

精选共振事件 (跨期+7月双Top, big_dn较低):
  强共振 (跨期Top10 + 7月Top10):
    - mdi_extreme_low:   跨期Δ+2.63% / 7月Δ+3.20% (双Top10, big_dn都<5%)
  中共振 (跨期Top20 + 7月Top20, 样本大):
    - qd_extreme_high:   跨期Δ+0.92% / 7月Δ+1.59% (双Top20, big_dn都<6%)
    - zl6_extreme_low:   跨期Δ+1.32% / 7月 (查无, 但跨期样本5425大)
    - rsi1_extreme_high: 跨期Δ+2.80% / 7月 (查无, 但跨期样本363大)
    - j_extreme_high:    7月Δ+1.97% (样本823, 7月最强)
    - jzd_trend_dn:      7月Δ+3.28% (样本519, 7月最强)
    - macd_extreme_high: 7月Δ+2.78% (样本349)
    - pdi_extreme_low:   跨期Δ+0.62% / 7月Δ+2.35%
    - k_extreme_high:    7月Δ+4.10% (样本285)
    - d_extreme_high:    7月Δ+4.77% (样本94, 7月最强)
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


# ============== SMX 公式 ==============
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


# ============== 配置 ==============
ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# V5g 配置
RP_60D_MAX = -0.05
RP_5D_MIN = 0.0
CLOSE_VS_SMX_MIN = -1.0
SMX_PENALTY_THRESHOLD = 0.3
SMX_PENALTY_COEF = 3.0

# V6 共振事件配置 (来自12脚本发现)
# 权重基于 Δ_last 跨期+7月综合 (数据驱动)
RESONANCE_EVENTS = [
    # (event_name, col_name, weight)
    # 强共振: 跨期+7月双Top10
    ("mdi_extreme_low",   "_el_mdi",     1.0),   # 跨期Δ+2.63% / 7月Δ+3.20%, big_dn 3.4%/0.0%

    # 中共振: 跨期Top20 + 7月Top20 (双Top)
    ("qd_extreme_high",   "_eh_qd",      0.5),   # 跨期Δ+0.92% / 7月Δ+1.59%, big_dn 5.1%/1.0%
    ("pdi_extreme_low",   "_el_pdi",     0.5),   # 跨期Δ+0.62% / 7月Δ+2.35%

    # 7月强共振 (样本大, 7月效应强)
    ("jzd_trend_dn",      "_tdn_jzd",    0.5),   # 7月Δ+3.28%, n=519
    ("j_extreme_high",    "_eh_j",       0.5),   # 7月Δ+1.97%, n=823
    ("macd_extreme_high", "_eh_macd",    0.5),   # 7月Δ+2.78%, n=349
    ("k_extreme_high",    "_eh_k",       0.4),   # 7月Δ+4.10%, n=285
    ("d_extreme_high",    "_eh_d",       0.4),   # 7月Δ+4.77%, n=94

    # 跨期强共振 (样本大)
    ("rsi1_extreme_high", "_eh_rsi1",    0.5),   # 跨期Δ+2.80%, n=363
    ("zl6_extreme_low",   "_el_zl6",     0.4),   # 跨期Δ+1.32%, n=5425
    ("zl3_break_up_p30",  "_bup_zl3",    0.4),   # 跨期Δ+1.11%, n=895, big_dn 6.8%
    ("macd_break_zero",   "_brk0_macd",  0.3),   # 跨期Δ+0.89%, n=5051
    ("vol_break_up_p30",  "_bup_vol",    0.3),   # 跨期Δ+0.96%, n=3026
]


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
    """V4-l + 33因子状态 + 共振事件"""
    # V4-l: rolling p10_lb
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

    # 33因子 rolling 分位 (用于共振事件)
    exprs = []
    needed_factors = set()
    for _, col, _ in RESONANCE_EVENTS:
        # 解析列名 _el_xxx / _eh_xxx / _bup_xxx / _tdn_xxx / _brk0_xxx
        parts = col.split("_")
        if len(parts) >= 3:
            needed_factors.add(parts[2])
    for factor in needed_factors:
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

    # 共振事件计算
    event_exprs = []
    for event_name, col, weight in RESONANCE_EVENTS:
        # 解析事件类型
        if col.startswith("_el_"):
            factor = col[4:]
            val = pl.col(f"d_{factor}")
            p10 = pl.col(f"_p10_{factor}")
            event_expr = ((val <= p10) & val.is_not_null() & p10.is_not_null())
        elif col.startswith("_eh_"):
            factor = col[4:]
            val = pl.col(f"d_{factor}")
            p90 = pl.col(f"_p90_{factor}")
            event_expr = ((val >= p90) & val.is_not_null() & p90.is_not_null())
        elif col.startswith("_bup_"):
            factor = col[5:]
            val = pl.col(f"d_{factor}")
            p30 = pl.col(f"_p30_{factor}")
            prev = val.shift(1).over("symbol")
            event_expr = ((prev < p30) & (val >= p30) & val.is_not_null() & p30.is_not_null() & prev.is_not_null())
        elif col.startswith("_bdn_"):
            factor = col[5:]
            val = pl.col(f"d_{factor}")
            p70 = pl.col(f"_p70_{factor}")
            prev = val.shift(1).over("symbol")
            event_expr = ((prev > p70) & (val <= p70) & val.is_not_null() & p70.is_not_null() & prev.is_not_null())
        elif col.startswith("_tup_"):
            factor = col[5:]
            delta = pl.col(f"_delta_{factor}")
            event_expr = ((delta > 0) & delta.is_not_null())
        elif col.startswith("_tdn_"):
            factor = col[5:]
            delta = pl.col(f"_delta_{factor}")
            event_expr = ((delta < 0) & delta.is_not_null())
        elif col.startswith("_brk0_"):
            factor = col[6:]
            val = pl.col(f"d_{factor}")
            prev = val.shift(1).over("symbol")
            event_expr = ((prev < 0) & (val >= 0) & val.is_not_null() & prev.is_not_null())
        else:
            continue
        event_exprs.append(event_expr.alias(col))

    df = df.with_columns(event_exprs)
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
    print(" V6 物种设计 — V5g + 因子共振加权 (基于12脚本发现)")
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
        print(f"\n  下跌期: {period_name}")
        df = load_cs_and_ohlcv(start_d, end_d, warmup_days=200)
        if df.is_empty():
            continue
        df = add_features(df)
        df = add_smx(df)

        # V5g 候选池
        v5g_filter = (pl.col("_bear_align")
                     & (pl.col("_rp_60d") <= RP_60D_MAX)
                     & (pl.col("_rp_5d") >= RP_5D_MIN)
                     & pl.col("_lb_el")
                     & (pl.col("_close_vs_smx") >= CLOSE_VS_SMX_MIN))

        df_v5g = df.filter(v5g_filter)
        if df_v5g.is_empty():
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
        print(f"    V5g 候选+未来收益: {len(period_df)} 行")

    if not all_candidates:
        print("\n  ✗ 无候选数据")
        return

    df_all = pl.concat(all_candidates, how="diagonal_relaxed")
    print(f"\n  跨期总候选: {len(df_all)} 行, {df_all['date'].n_unique()} 天")

    # ============================================================
    # 1. V5g Baseline 表现
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  1. V5g Baseline (V5g score, 无共振)")
    print(f"{'='*120}")
    # V5g score = -rp_60d + rp_5d - max(0, abs(s5)-0.3)*3
    df_all = df_all.with_columns(
        (-pl.col("_rp_60d") + pl.col("_rp_5d")).cast(pl.Float32).alias("_base_score")
    )
    smx_penalty = (
        pl.when(pl.col("_smx_slope_5").abs() > SMX_PENALTY_THRESHOLD)
        .then((pl.col("_smx_slope_5").abs() - SMX_PENALTY_THRESHOLD) * SMX_PENALTY_COEF)
        .otherwise(0.0)
    ).cast(pl.Float32)
    df_all = df_all.with_columns(
        (pl.col("_base_score") - smx_penalty).cast(pl.Float32).alias("_v5g_score")
    )

    # V5g top20
    v5g_top20 = df_all.sort(["date", "_v5g_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_total = len(v5g_top20)
    v5g_avg_last = float(v5g_top20["last_ret"].mean())
    v5g_big_dn = v5g_top20.filter(pl.col("min_ret") < -0.15).height / n_total
    v5g_up = v5g_top20.filter(pl.col("last_ret") > 0.05).height / n_total
    print(f"  V5g top20 (跨期): n={n_total}, avg_last={v5g_avg_last:+.2%}, big_dn={v5g_big_dn:.1%}, up={v5g_up:.1%}")

    # 7月 V5g top20
    df_july = df_all.filter(pl.col("period") == "2026-07")
    v5g_july_top20 = df_july.sort(["date", "_v5g_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_july = len(v5g_july_top20)
    v5g_july_avg_last = float(v5g_july_top20["last_ret"].mean()) if n_july > 0 else 0
    v5g_july_big_dn = v5g_july_top20.filter(pl.col("min_ret") < -0.15).height / n_july if n_july > 0 else 0
    v5g_july_up = v5g_july_top20.filter(pl.col("last_ret") > 0.05).height / n_july if n_july > 0 else 0
    print(f"  V5g top20 (7月):  n={n_july}, avg_last={v5g_july_avg_last:+.2%}, big_dn={v5g_july_big_dn:.1%}, up={v5g_july_up:.1%}")

    # ============================================================
    # 2. 共振事件触发率统计
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  2. 共振事件触发率 (V5g候选池)")
    print(f"{'='*120}")
    print(f"  {'event':<25} {'weight':>8} {'n':>8} {'trig_rate':>10} {'avg_last':>10} {'Δ_last':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    base_avg = float(df_all["last_ret"].mean())
    for event_name, col, weight in RESONANCE_EVENTS:
        if col not in df_all.columns:
            continue
        sub = df_all.filter(pl.col(col))
        n = len(sub)
        if n == 0:
            continue
        trig_rate = n / len(df_all)
        avg_last = float(sub["last_ret"].mean())
        delta = avg_last - base_avg
        print(f"  {event_name:<25} {weight:>8.2f} {n:>8} {trig_rate:>9.1%} {avg_last:>+9.2%} {delta:>+9.2%}")

    # ============================================================
    # 3. V6a: V5g + 共振硬过滤 (至少1个共振事件触发)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  3. V6a: V5g + 共振硬过滤 (至少1个共振事件触发)")
    print(f"{'='*120}")
    any_event = pl.lit(False)
    for event_name, col, weight in RESONANCE_EVENTS:
        if col in df_all.columns:
            any_event = any_event | pl.col(col)
    df_v6a = df_all.filter(any_event)
    print(f"  V6a 候选: {len(df_v6a)} 行 (vs V5g {len(df_all)} 行)")

    # V6a top20 (使用 V5g score 在 V6a 候选池内选 top20)
    v6a_top20 = df_v6a.sort(["date", "_v5g_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_total_a = len(v6a_top20)
    if n_total_a > 0:
        v6a_avg_last = float(v6a_top20["last_ret"].mean())
        v6a_big_dn = v6a_top20.filter(pl.col("min_ret") < -0.15).height / n_total_a
        v6a_up = v6a_top20.filter(pl.col("last_ret") > 0.05).height / n_total_a
        print(f"  V6a top20 (跨期): n={n_total_a} ({v6a_top20['date'].n_unique()}天), avg_last={v6a_avg_last:+.2%}, big_dn={v6a_big_dn:.1%}, up={v6a_up:.1%}")

    # 7月 V6a top20
    df_v6a_july = df_v6a.filter(pl.col("period") == "2026-07")
    v6a_july_top20 = df_v6a_july.sort(["date", "_v5g_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_july_a = len(v6a_july_top20)
    if n_july_a > 0:
        v6a_july_avg_last = float(v6a_july_top20["last_ret"].mean())
        v6a_july_big_dn = v6a_july_top20.filter(pl.col("min_ret") < -0.15).height / n_july_a
        v6a_july_up = v6a_july_top20.filter(pl.col("last_ret") > 0.05).height / n_july_a
        print(f"  V6a top20 (7月):  n={n_july_a}, avg_last={v6a_july_avg_last:+.2%}, big_dn={v6a_july_big_dn:.1%}, up={v6a_july_up:.1%}")

    # ============================================================
    # 4. V6b: V5g + 共振加权 (评分公式 = V5g score + Σ共振bonus)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  4. V6b: V5g + 共振加权 (score = V5g_score + Σ weight * event)")
    print(f"{'='*120}")
    resonance_score = pl.lit(0.0)
    for event_name, col, weight in RESONANCE_EVENTS:
        if col in df_all.columns:
            resonance_score = resonance_score + pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(pl.lit(0.0))
    df_all = df_all.with_columns(
        (pl.col("_v5g_score") + resonance_score).cast(pl.Float32).alias("_v6b_score")
    )

    # V6b top20
    v6b_top20 = df_all.sort(["date", "_v6b_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_total_b = len(v6b_top20)
    v6b_avg_last = float(v6b_top20["last_ret"].mean())
    v6b_big_dn = v6b_top20.filter(pl.col("min_ret") < -0.15).height / n_total_b
    v6b_up = v6b_top20.filter(pl.col("last_ret") > 0.05).height / n_total_b
    print(f"  V6b top20 (跨期): n={n_total_b}, avg_last={v6b_avg_last:+.2%}, big_dn={v6b_big_dn:.1%}, up={v6b_up:.1%}")

    # 7月 V6b top20 (重新过滤以包含 _v6b_score 列)
    df_july_v6b = df_all.filter(pl.col("period") == "2026-07")
    v6b_july_top20 = df_july_v6b.sort(["date", "_v6b_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_july_b = len(v6b_july_top20)
    v6b_july_avg_last = float(v6b_july_top20["last_ret"].mean()) if n_july_b > 0 else 0
    v6b_july_big_dn = v6b_july_top20.filter(pl.col("min_ret") < -0.15).height / n_july_b if n_july_b > 0 else 0
    v6b_july_up = v6b_july_top20.filter(pl.col("last_ret") > 0.05).height / n_july_b if n_july_b > 0 else 0
    print(f"  V6b top20 (7月):  n={n_july_b}, avg_last={v6b_july_avg_last:+.2%}, big_dn={v6b_july_big_dn:.1%}, up={v6b_july_up:.1%}")

    # ============================================================
    # 5. V6c: V5g + 强共振加权 (仅mdi_extreme_low + rsi1_extreme_high + jzd_trend_dn)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  5. V6c: V5g + 强共振加权 (仅top3强共振事件)")
    print(f"{'='*120}")
    STRONG_EVENTS = [
        ("mdi_extreme_low", "_el_mdi", 1.5),
        ("rsi1_extreme_high", "_eh_rsi1", 1.0),
        ("jzd_trend_dn", "_tdn_jzd", 0.8),
    ]
    strong_score = pl.lit(0.0)
    for event_name, col, weight in STRONG_EVENTS:
        if col in df_all.columns:
            strong_score = strong_score + pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(pl.lit(0.0))
    df_all = df_all.with_columns(
        (pl.col("_v5g_score") + strong_score).cast(pl.Float32).alias("_v6c_score")
    )

    v6c_top20 = df_all.sort(["date", "_v6c_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_total_c = len(v6c_top20)
    v6c_avg_last = float(v6c_top20["last_ret"].mean())
    v6c_big_dn = v6c_top20.filter(pl.col("min_ret") < -0.15).height / n_total_c
    v6c_up = v6c_top20.filter(pl.col("last_ret") > 0.05).height / n_total_c
    print(f"  V6c top20 (跨期): n={n_total_c}, avg_last={v6c_avg_last:+.2%}, big_dn={v6c_big_dn:.1%}, up={v6c_up:.1%}")

    df_july_v6c = df_all.filter(pl.col("period") == "2026-07")
    v6c_july_top20 = df_july_v6c.sort(["date", "_v6c_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_july_c = len(v6c_july_top20)
    v6c_july_avg_last = float(v6c_july_top20["last_ret"].mean()) if n_july_c > 0 else 0
    v6c_july_big_dn = v6c_july_top20.filter(pl.col("min_ret") < -0.15).height / n_july_c if n_july_c > 0 else 0
    v6c_july_up = v6c_july_top20.filter(pl.col("last_ret") > 0.05).height / n_july_c if n_july_c > 0 else 0
    print(f"  V6c top20 (7月):  n={n_july_c}, avg_last={v6c_july_avg_last:+.2%}, big_dn={v6c_july_big_dn:.1%}, up={v6c_july_up:.1%}")

    # ============================================================
    # 6. V6d: V5g + 共振加权 + 共振硬过滤 (组合)
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  6. V6d: V5g + 共振加权 + 至少1个强共振事件 (组合)")
    print(f"{'='*120}")
    strong_any = pl.lit(False)
    for event_name, col, weight in STRONG_EVENTS:
        if col in df_all.columns:
            strong_any = strong_any | pl.col(col)
    df_v6d = df_all.filter(strong_any)
    print(f"  V6d 候选: {len(df_v6d)} 行 (vs V5g {len(df_all)} 行)")

    v6d_top20 = df_v6d.sort(["date", "_v6b_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_total_d = len(v6d_top20)
    if n_total_d > 0:
        v6d_avg_last = float(v6d_top20["last_ret"].mean())
        v6d_big_dn = v6d_top20.filter(pl.col("min_ret") < -0.15).height / n_total_d
        v6d_up = v6d_top20.filter(pl.col("last_ret") > 0.05).height / n_total_d
        print(f"  V6d top20 (跨期): n={n_total_d} ({v6d_top20['date'].n_unique()}天), avg_last={v6d_avg_last:+.2%}, big_dn={v6d_big_dn:.1%}, up={v6d_up:.1%}")

    df_v6d_july = df_v6d.filter(pl.col("period") == "2026-07")
    v6d_july_top20 = df_v6d_july.sort(["date", "_v6b_score"], descending=[False, True]).group_by("date", maintain_order=True).head(20)
    n_july_d = len(v6d_july_top20)
    if n_july_d > 0:
        v6d_july_avg_last = float(v6d_july_top20["last_ret"].mean())
        v6d_july_big_dn = v6d_july_top20.filter(pl.col("min_ret") < -0.15).height / n_july_d
        v6d_july_up = v6d_july_top20.filter(pl.col("last_ret") > 0.05).height / n_july_d
        print(f"  V6d top20 (7月):  n={n_july_d}, avg_last={v6d_july_avg_last:+.2%}, big_dn={v6d_july_big_dn:.1%}, up={v6d_july_up:.1%}")

    # ============================================================
    # 7. 策略对比汇总
    # ============================================================
    print(f"\n\n{'='*120}")
    print(f"  7. 策略对比汇总")
    print(f"{'='*120}")
    print(f"\n  跨期 top20 表现:")
    print(f"  {'策略':<35} {'n':>6} {'avg_last':>10} {'big_dn':>10} {'up_rate':>10} {'ΔvsV5g':>10}")
    print(f"  {'-'*35} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'V5g baseline':<35} {n_total:>6} {v5g_avg_last:>+9.2%} {v5g_big_dn:>9.1%} {v5g_up:>9.1%} {0:>+9.2%}")
    if n_total_a > 0:
        print(f"  {'V6a 硬过滤':<35} {n_total_a:>6} {v6a_avg_last:>+9.2%} {v6a_big_dn:>9.1%} {v6a_up:>9.1%} {v6a_avg_last-v5g_avg_last:>+9.2%}")
    print(f"  {'V6b 共振加权':<35} {n_total_b:>6} {v6b_avg_last:>+9.2%} {v6b_big_dn:>9.1%} {v6b_up:>9.1%} {v6b_avg_last-v5g_avg_last:>+9.2%}")
    print(f"  {'V6c 强共振加权':<35} {n_total_c:>6} {v6c_avg_last:>+9.2%} {v6c_big_dn:>9.1%} {v6c_up:>9.1%} {v6c_avg_last-v5g_avg_last:>+9.2%}")
    if n_total_d > 0:
        print(f"  {'V6d 强共振加权+硬过滤':<35} {n_total_d:>6} {v6d_avg_last:>+9.2%} {v6d_big_dn:>9.1%} {v6d_up:>9.1%} {v6d_avg_last-v5g_avg_last:>+9.2%}")

    print(f"\n  7月 top20 表现:")
    print(f"  {'策略':<35} {'n':>6} {'avg_last':>10} {'big_dn':>10} {'up_rate':>10} {'ΔvsV5g':>10}")
    print(f"  {'-'*35} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'V5g baseline':<35} {n_july:>6} {v5g_july_avg_last:>+9.2%} {v5g_july_big_dn:>9.1%} {v5g_july_up:>9.1%} {0:>+9.2%}")
    if n_july_a > 0:
        print(f"  {'V6a 硬过滤':<35} {n_july_a:>6} {v6a_july_avg_last:>+9.2%} {v6a_july_big_dn:>9.1%} {v6a_july_up:>9.1%} {v6a_july_avg_last-v5g_july_avg_last:>+9.2%}")
    print(f"  {'V6b 共振加权':<35} {n_july_b:>6} {v6b_july_avg_last:>+9.2%} {v6b_july_big_dn:>9.1%} {v6b_july_up:>9.1%} {v6b_july_avg_last-v5g_july_avg_last:>+9.2%}")
    print(f"  {'V6c 强共振加权':<35} {n_july_c:>6} {v6c_july_avg_last:>+9.2%} {v6c_july_big_dn:>9.1%} {v6c_july_up:>9.1%} {v6c_july_avg_last-v5g_july_avg_last:>+9.2%}")
    if n_july_d > 0:
        print(f"  {'V6d 强共振加权+硬过滤':<35} {n_july_d:>6} {v6d_july_avg_last:>+9.2%} {v6d_july_big_dn:>9.1%} {v6d_july_up:>9.1%} {v6d_july_avg_last-v5g_july_avg_last:>+9.2%}")

    print(f"\n  最优策略选择:")
    print(f"    跨期 avg_last 最高 + big_dn 最低 = 生产版本")
    print(f"    7月 avg_last 最高 + big_dn 最低 = 生产版本 (7月是关键验证期)")


if __name__ == "__main__":
    main()
