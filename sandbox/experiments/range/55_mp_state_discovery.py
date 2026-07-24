"""阶段55: 日线+60分钟 多周期因子状态事件 数据驱动发现

背景:
  Script 54 仅测试 6 个预定义模板 × 10 因子 = 60 事件, 局限于用户举例的模板。
  用户要求: 从 33 因子 × 日线+60min 的因子轨迹中数据驱动发现有效状态事件和组合事件,
  不局限于预定义模板, 寻找哪些因子状态改变或哪几个因子同时出现某些状态改变时,
  股价也跟随上涨。

方法 (全面数据驱动, 不局限于预定义模板):
  Phase A: 加载 2022-2026 全量数据 (日线CS + 60minCS + OHLCV)
           预计算前向收益的截面排名 (加速IC计算)

  Phase B: 单因子状态事件 (33因子 × 2周期 × 6状态 = 396 事件)
    6 状态类型:
      - extreme_low:    因子 <= p10 (超卖极端)
      - extreme_high:   因子 >= p90 (超买极端)
      - break_up_p30:   前日 < p30 且 当日 >= p30 (从低位回升)
      - break_down_p70: 前日 > p70 且 当日 <= p70 (从高位回落)
      - trend_up:       delta > 0 (上升)
      - trend_dn:       delta < 0 (下降)

  Phase C: 跨周期同因子组合 (33因子 × 6模式 = 198 组合)
    6 跨周期模式:
      - dbl_bot:     日线extreme_low AND m60 extreme_low (双底共振)
      - dbl_top:     日线extreme_high AND m60 extreme_high (双顶共振)
      - d_low_m_rev: 日线extreme_low AND m60 trend_up (日线超卖+60min恢复)
      - d_high_m_dec:日线extreme_high AND m60 trend_dn (日线超买+60min减速)
      - dbl_brk_up:  日线break_up_p30 AND m60 break_up_p30 (双周期回升)
      - dbl_brk_dn:  日线break_down_p70 AND m60 break_down_p70 (双周期回落)

  Phase D: 跨因子组合 (Top15 因子, 按Phase B最佳IC选取)
    4 组合模式:
      - both_low:     X extreme_low AND Y extreme_low
      - both_recover: X break_up_p30 AND Y break_up_p30
      - both_high:    X extreme_high AND Y extreme_high
      - both_decline: X break_down_p70 AND Y break_down_p70
    同期: C(15,2) × 4 模式 × 2 周期 = 840 组合
    跨期: 15×14 × 4 模式 = 840 组合 (排除同因子)

  Phase E: 筛选 (IC > 0.003, stability >= 0.5, support >= 30) + 排序 + 报告

内存优化:
  按因子分批处理, 每次只为一个因子计算分位列 (10列), 处理完即丢弃。
  Phase D 预计算 Top15 因子的 flag 列 (Int8), 然后用 AND 操作生成组合。
  峰值内存: ~3GB (基础数据2GB + 单因子分位0.2GB 或 180 flag列1GB)

输出:
  range_mp55_single_ic.parquet       — 单因子事件IC (396)
  range_mp55_cross_period_ic.parquet — 跨周期组合IC (198)
  range_mp55_cross_factor_ic.parquet — 跨因子组合IC (~1680)
  range_mp55_screened.parquet        — 筛选后事件 (供集成)
  range_mp55_report.txt              — 报告
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, time as dtime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# IC 计算常量
IC_PERIODS = [2, 3, 4, 5]
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5

# 轨迹计算常量
ROLL_WINDOW_D = 120  # 日线滚动窗口
ROLL_WINDOW_M = 20   # m60滚动窗口 (15:00 bar按日频)
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 33 CS 因子
FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 6 状态类型
STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# 6 跨周期模式 (daily_state, m60_state)
CROSS_PERIOD_PATTERNS = {
    "dbl_bot":      ("extreme_low",    "extreme_low"),
    "dbl_top":      ("extreme_high",   "extreme_high"),
    "d_low_m_rev":  ("extreme_low",    "trend_up"),
    "d_high_m_dec": ("extreme_high",   "trend_dn"),
    "dbl_brk_up":   ("break_up_p30",   "break_up_p30"),
    "dbl_brk_dn":   ("break_down_p70", "break_down_p70"),
}

# 4 跨因子模式
CROSS_FACTOR_PATTERNS = ["both_low", "both_recover", "both_high", "both_decline"]
PATTERN_TO_STATES = {
    "both_low":     ("extreme_low",    "extreme_low"),
    "both_recover": ("break_up_p30",   "break_up_p30"),
    "both_high":    ("extreme_high",   "extreme_high"),
    "both_decline": ("break_down_p70", "break_down_p70"),
}

TOP_N_FACTORS = 15


# ============== Phase A: 数据加载 ==============

def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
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


def load_data(start_date: date, end_date: date, warmup_days: int = 200) -> pl.DataFrame:
    """加载日线CS + 60minCS + OHLCV, 计算前向收益"""
    warmup_start = start_date - timedelta(days=warmup_days)

    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + FACTOR_COLS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    # 60min CS (15:00 bar)
    m60_files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    m60_dfs = []
    for f in m60_files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + FACTOR_COLS)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({fc: f"m60_{fc}" for fc in FACTOR_COLS})
            m60_dfs.append(m60)
        except Exception:
            continue

    if m60_dfs:
        m60_all = pl.concat(m60_dfs, how="diagonal_relaxed")
        m60_all = m60_all.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
        df = df.join(m60_all, on=["symbol", "date"], how="left")
        del m60_all
    del m60_dfs
    gc.collect()

    # 前向收益
    df = df.sort(["symbol", "date"])
    fwd_exprs = []
    for n in IC_PERIODS:
        future_close = pl.col("close").shift(-n).over("symbol")
        fwd = (future_close - pl.col("close")) / (pl.col("close") + 1e-8)
        fwd_exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}d"))
    df = df.with_columns(fwd_exprs)

    # 过滤到目标日期范围
    df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))

    # 预计算收益截面排名
    rank_exprs = []
    for n in IC_PERIODS:
        rank_exprs.append(
            pl.col(f"fwd_ret_{n}d").rank(method="average").over("date").alias(f"_rr_{n}d")
        )
    df = df.with_columns(rank_exprs)

    return df


# ============== 单因子分位 + 状态掩码 ==============

def add_factor_quantiles(df: pl.DataFrame, factor: str) -> pl.DataFrame:
    """为单个因子添加日线+m60的滚动分位列 (临时, 用后需删除)"""
    exprs = []

    # 日线: 120日滚动分位
    c = pl.col(factor)
    rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
    exprs.append((rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{factor}"))
    exprs.append((rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{factor}"))
    exprs.append((rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{factor}"))
    exprs.append((rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{factor}"))
    exprs.append(c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{factor}"))

    # m60: 20日滚动分位
    c = pl.col(f"m60_{factor}")
    rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
    exprs.append((rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{factor}"))
    exprs.append((rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{factor}"))
    exprs.append((rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{factor}"))
    exprs.append((rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{factor}"))
    exprs.append(c.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{factor}"))

    return df.with_columns(exprs)


def drop_factor_quantiles(df: pl.DataFrame, factor: str) -> pl.DataFrame:
    """删除单个因子的分位列"""
    cols_to_drop = [
        f"_d_p10_{factor}", f"_d_p30_{factor}", f"_d_p70_{factor}", f"_d_p90_{factor}",
        f"_d_delta_{factor}",
        f"_m_p10_{factor}", f"_m_p30_{factor}", f"_m_p70_{factor}", f"_m_p90_{factor}",
        f"_m_delta_{factor}",
    ]
    return df.drop([c for c in cols_to_drop if c in df.columns])


def state_mask(factor: str, period: str, state: str) -> pl.Expr:
    """生成单因子状态掩码表达式 (需先 add_factor_quantiles)"""
    if period == "daily":
        val = pl.col(factor)
        p10 = pl.col(f"_d_p10_{factor}")
        p30 = pl.col(f"_d_p30_{factor}")
        p70 = pl.col(f"_d_p70_{factor}")
        p90 = pl.col(f"_d_p90_{factor}")
        delta = pl.col(f"_d_delta_{factor}")
    else:
        val = pl.col(f"m60_{factor}")
        p10 = pl.col(f"_m_p10_{factor}")
        p30 = pl.col(f"_m_p30_{factor}")
        p70 = pl.col(f"_m_p70_{factor}")
        p90 = pl.col(f"_m_p90_{factor}")
        delta = pl.col(f"_m_delta_{factor}")

    prev_val = val.shift(1).over("symbol")
    not_null = val.is_not_null()

    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev_val < p30) & (val >= p30) & not_null & p30.is_not_null() & prev_val.is_not_null()
    elif state == "break_down_p70":
        return (prev_val > p70) & (val <= p70) & not_null & p70.is_not_null() & prev_val.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()
    else:
        raise ValueError(f"Unknown state: {state}")


# ============== IC 计算 ==============

def compute_ic_from_mask(df: pl.DataFrame, mask: pl.Expr) -> dict:
    """从布尔掩码计算IC (使用预计算的收益排名, left-join方法)"""
    # 事件活跃集
    ev = df.filter(mask).select(["date", pl.col("symbol").alias("code")]).unique()
    n_total = len(ev)
    if n_total < MIN_SAMPLE_COUNT:
        return None

    ev = ev.with_columns(pl.lit(1, dtype=pl.Int8).alias("_ev_active"))

    # 全截面 + 预计算排名
    base = df.select(
        ["date", "symbol"]
        + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ).rename({"symbol": "code"})

    joined = base.join(ev, on=["date", "code"], how="left")
    joined = joined.with_columns(pl.col("_ev_active").fill_null(0))

    # 事件标记的截面排名
    joined = joined.with_columns(
        pl.col("_ev_active").rank(method="average").over("date").alias("_ra")
    )

    period_ics = {}
    monthly_data = {}

    for n in IC_PERIODS:
        ret_col = f"fwd_ret_{n}d"
        rr_col = f"_rr_{n}d"

        daily = joined.filter(pl.col(ret_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col("_ev_active").sum().alias("na"),
            (pl.col("_ra") * pl.col(rr_col)).mean().alias("ear"),
            pl.col("_ra").mean().alias("ea"),
            pl.col(rr_col).mean().alias("er"),
            (pl.col("_ra") ** 2).mean().alias("ea2"),
            (pl.col(rr_col) ** 2).mean().alias("er2"),
        ])

        daily = daily.with_columns([
            (pl.col("ea2") - pl.col("ea") ** 2).alias("va"),
            (pl.col("er2") - pl.col("er") ** 2).alias("vr"),
        ])

        daily = daily.filter(
            (pl.col("na") >= MIN_ACTIVE_PER_DAY)
            & (pl.col("n") >= 10)
            & (pl.col("va") > 1e-8)
            & (pl.col("vr") > 1e-8)
        )

        if daily.is_empty():
            period_ics[n] = 0.0
            monthly_data[n] = []
            continue

        daily = daily.with_columns(
            ((pl.col("ear") - pl.col("ea") * pl.col("er")) /
             (pl.col("va").sqrt() * pl.col("vr").sqrt())).alias("dic")
        )

        period_ics[n] = float(daily["dic"].mean())

        monthly = daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym")
        ).group_by("ym").agg(pl.col("dic").mean().alias("mic"))
        monthly_data[n] = monthly["mic"].to_list()

    fused = (
        FUSION_WEIGHTS["t2"] * period_ics[2]
        + FUSION_WEIGHTS["t3"] * period_ics[3]
        + FUSION_WEIGHTS["t4"] * period_ics[4]
        + FUSION_WEIGHTS["t5"] * period_ics[5]
    )

    t3_monthly = monthly_data.get(3, [])
    stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0
    monthly_mean = sum(t3_monthly) / len(t3_monthly) if t3_monthly else 0.0

    return {
        "fused_ic": float(fused),
        "ic_t2": float(period_ics[2]),
        "ic_t3": float(period_ics[3]),
        "ic_t4": float(period_ics[4]),
        "ic_t5": float(period_ics[5]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": int(n_total),
    }


# ============== Phase B+C: 单因子事件 + 跨周期组合 (按因子分批) ==============

def run_phase_bc(df: pl.DataFrame) -> tuple:
    """Phase B + C 合并: 按因子分批处理, 避免同时加载所有分位列

    Returns:
        (single_ic_df, cross_period_ic_df)
    """
    print("\n" + "=" * 60)
    print("Phase B+C: 单因子事件 + 跨周期组合 (按因子分批)")
    print("=" * 60)

    single_results = []
    cross_period_results = []
    total = len(FACTOR_COLS)
    t0 = time.time()

    for idx, factor in enumerate(FACTOR_COLS):
        # 为当前因子添加分位列
        df = add_factor_quantiles(df, factor)

        # Phase B: 12 单因子事件 (6 状态 × 2 周期)
        for period in ["daily", "m60"]:
            for state in STATE_TYPES:
                ev_name = f"MP_{period[0]}_{factor}_{state}"
                mask = state_mask(factor, period, state)
                ic_data = compute_ic_from_mask(df, mask)
                if ic_data is not None:
                    ic_data["event_name"] = ev_name
                    ic_data["category"] = "single"
                    ic_data["factor"] = factor
                    ic_data["period"] = period
                    ic_data["state"] = state
                    single_results.append(ic_data)

        # Phase C: 6 跨周期组合
        for pattern_name, (d_state, m_state) in CROSS_PERIOD_PATTERNS.items():
            ev_name = f"MP_{factor}_{pattern_name}"
            d_mask = state_mask(factor, "daily", d_state)
            m_mask = state_mask(factor, "m60", m_state)
            mask = d_mask & m_mask
            ic_data = compute_ic_from_mask(df, mask)
            if ic_data is not None:
                ic_data["event_name"] = ev_name
                ic_data["category"] = "cross_period"
                ic_data["factor"] = factor
                ic_data["period"] = "cross"
                ic_data["state"] = pattern_name
                cross_period_results.append(ic_data)

        # 删除当前因子的分位列 (释放内存)
        df = drop_factor_quantiles(df, factor)
        gc.collect()

        elapsed = time.time() - t0
        eta = elapsed / (idx + 1) * (total - idx - 1)
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"  [{idx+1}/{total}] {factor} 完成, 已用 {elapsed:.0f}s, 预计剩余 {eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\n  Phase B+C 完成: 单因子 {len(single_results)}, 跨周期 {len(cross_period_results)}, 耗时 {elapsed:.0f}s")

    single_df = pl.DataFrame(single_results) if single_results else pl.DataFrame()
    cross_period_df = pl.DataFrame(cross_period_results) if cross_period_results else pl.DataFrame()
    return single_df, cross_period_df


# ============== Phase D: 跨因子组合 ==============

def select_top_factors(single_ic: pl.DataFrame, n: int = TOP_N_FACTORS) -> list:
    """按单因子事件最佳IC选取Top N因子"""
    if single_ic.is_empty():
        return FACTOR_COLS[:n]
    best = (
        single_ic
        .with_columns(pl.col("fused_ic").abs().alias("abs_ic"))
        .sort("abs_ic", descending=True)
        .unique(subset=["factor"], keep="first")
        .head(n)
    )
    top_factors = best["factor"].to_list()
    print(f"  Top {n} 因子: {top_factors}")
    return top_factors


def precompute_flags(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """为指定因子预计算 flag 列 (Int8), 然后删除分位列和原始因子列

    flag 列名: _flag_{factor}_{period}_{state}
    """
    print("  预计算 flag 列...")
    t0 = time.time()

    for factor in factors:
        df = add_factor_quantiles(df, factor)

        flag_exprs = []
        for period in ["daily", "m60"]:
            for state in STATE_TYPES:
                mask = state_mask(factor, period, state)
                col_name = f"_flag_{factor}_{period}_{state}"
                flag_exprs.append(mask.cast(pl.Int8).alias(col_name))

        df = df.with_columns(flag_exprs)
        df = drop_factor_quantiles(df, factor)

    # 删除原始因子值列 (不再需要)
    cols_to_drop = [f for f in FACTOR_COLS if f in df.columns]
    cols_to_drop += [f"m60_{f}" for f in FACTOR_COLS if f"m60_{f}" in df.columns]
    if cols_to_drop:
        df = df.drop(cols_to_drop)

    gc.collect()
    print(f"  flag 预计算完成: {len(df.columns)} 列, 耗时 {time.time()-t0:.0f}s")
    return df


def compute_ic_from_flag(df: pl.DataFrame, flag_col: str) -> dict:
    """从预计算的 flag 列计算 IC"""
    n_active = int(df[flag_col].sum())
    if n_active < MIN_SAMPLE_COUNT:
        return None

    # rank of flag per date
    df_work = df.with_columns(
        pl.col(flag_col).rank(method="average").over("date").alias("_ra")
    )

    period_ics = {}
    monthly_data = {}

    for n in IC_PERIODS:
        ret_col = f"fwd_ret_{n}d"
        rr_col = f"_rr_{n}d"

        daily = df_work.filter(pl.col(ret_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col(flag_col).sum().alias("na"),
            (pl.col("_ra") * pl.col(rr_col)).mean().alias("ear"),
            pl.col("_ra").mean().alias("ea"),
            pl.col(rr_col).mean().alias("er"),
            (pl.col("_ra") ** 2).mean().alias("ea2"),
            (pl.col(rr_col) ** 2).mean().alias("er2"),
        ])

        daily = daily.with_columns([
            (pl.col("ea2") - pl.col("ea") ** 2).alias("va"),
            (pl.col("er2") - pl.col("er") ** 2).alias("vr"),
        ])

        daily = daily.filter(
            (pl.col("na") >= MIN_ACTIVE_PER_DAY)
            & (pl.col("n") >= 10)
            & (pl.col("va") > 1e-8)
            & (pl.col("vr") > 1e-8)
        )

        if daily.is_empty():
            period_ics[n] = 0.0
            monthly_data[n] = []
            continue

        daily = daily.with_columns(
            ((pl.col("ear") - pl.col("ea") * pl.col("er")) /
             (pl.col("va").sqrt() * pl.col("vr").sqrt())).alias("dic")
        )

        period_ics[n] = float(daily["dic"].mean())

        monthly = daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym")
        ).group_by("ym").agg(pl.col("dic").mean().alias("mic"))
        monthly_data[n] = monthly["mic"].to_list()

    fused = (
        FUSION_WEIGHTS["t2"] * period_ics[2]
        + FUSION_WEIGHTS["t3"] * period_ics[3]
        + FUSION_WEIGHTS["t4"] * period_ics[4]
        + FUSION_WEIGHTS["t5"] * period_ics[5]
    )

    t3_monthly = monthly_data.get(3, [])
    stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0
    monthly_mean = sum(t3_monthly) / len(t3_monthly) if t3_monthly else 0.0

    return {
        "fused_ic": float(fused),
        "ic_t2": float(period_ics[2]),
        "ic_t3": float(period_ics[3]),
        "ic_t4": float(period_ics[4]),
        "ic_t5": float(period_ics[5]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": int(n_active),
    }


def run_phase_d(df: pl.DataFrame, top_factors: list) -> pl.DataFrame:
    """Phase D: 跨因子组合 (使用预计算 flag 列)"""
    print("\n" + "=" * 60)
    print(f"Phase D: 跨因子组合 (Top{len(top_factors)} × 4模式 × 同期+跨期)")
    print("=" * 60)

    # 预计算 flag 列
    df = precompute_flags(df, top_factors)

    results = []
    t0 = time.time()

    same_period_count = len(top_factors) * (len(top_factors) - 1) // 2 * len(CROSS_FACTOR_PATTERNS) * 2
    cross_period_count = len(top_factors) * (len(top_factors) - 1) * len(CROSS_FACTOR_PATTERNS)
    total = same_period_count + cross_period_count
    done = 0

    for pattern_name in CROSS_FACTOR_PATTERNS:
        s1, s2 = PATTERN_TO_STATES[pattern_name]

        # 同期跨因子
        for i, fx in enumerate(top_factors):
            for fy in top_factors[i + 1:]:
                for period in ["daily", "m60"]:
                    ev_name = f"MP_{fx}_{fy}_{period[0]}_{pattern_name}"
                    flag_x = f"_flag_{fx}_{period}_{s1}"
                    flag_y = f"_flag_{fy}_{period}_{s2}"

                    # 创建临时组合 flag
                    tmp_col = "_combo_tmp"
                    df = df.with_columns(
                        ((pl.col(flag_x) == 1) & (pl.col(flag_y) == 1)).cast(pl.Int8).alias(tmp_col)
                    )
                    ic_data = compute_ic_from_flag(df, tmp_col)
                    df = df.drop(tmp_col)

                    if ic_data is not None:
                        ic_data["event_name"] = ev_name
                        ic_data["category"] = "cross_factor_same_period"
                        ic_data["factor"] = f"{fx}+{fy}"
                        ic_data["period"] = period
                        ic_data["state"] = pattern_name
                        results.append(ic_data)

                    done += 1
                    if done % 100 == 0:
                        elapsed = time.time() - t0
                        eta = elapsed / done * (total - done)
                        print(f"  [{done}/{total}] 已用 {elapsed:.0f}s, 预计剩余 {eta:.0f}s")

        # 跨期跨因子: daily_X_s1 AND m60_Y_s2
        for fx in top_factors:
            for fy in top_factors:
                if fx == fy:
                    continue
                ev_name = f"MP_{fx}_{fy}_dm_{pattern_name}"
                flag_x = f"_flag_{fx}_daily_{s1}"
                flag_y = f"_flag_{fy}_m60_{s2}"

                tmp_col = "_combo_tmp"
                df = df.with_columns(
                    ((pl.col(flag_x) == 1) & (pl.col(flag_y) == 1)).cast(pl.Int8).alias(tmp_col)
                )
                ic_data = compute_ic_from_flag(df, tmp_col)
                df = df.drop(tmp_col)

                if ic_data is not None:
                    ic_data["event_name"] = ev_name
                    ic_data["category"] = "cross_factor_cross_period"
                    ic_data["factor"] = f"{fx}+{fy}"
                    ic_data["period"] = "cross"
                    ic_data["state"] = pattern_name
                    results.append(ic_data)

                done += 1
                if done % 100 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / done * (total - done)
                    print(f"  [{done}/{total}] 已用 {elapsed:.0f}s, 预计剩余 {eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\n  Phase D 完成: {len(results)}/{total} 有效事件, 耗时 {elapsed:.0f}s")

    if not results:
        return pl.DataFrame()
    return pl.DataFrame(results)


# ============== Phase E: 筛选 + 报告 ==============

def screen_events(all_ic: pl.DataFrame) -> pl.DataFrame:
    """筛选有效事件: IC > 0.003, stability >= 0.5, support >= 30"""
    return all_ic.filter(
        (pl.col("fused_ic") > 0.003)
        & (pl.col("stability") >= 0.5)
        & (pl.col("support") >= 30)
    ).sort("fused_ic", descending=True)


def generate_report(single_ic, cross_period_ic, cross_factor_ic, screened) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("多周期因子状态事件 数据驱动发现报告 (Script 55)")
    lines.append("=" * 70)
    lines.append("")

    lines.append("【总览】")
    lines.append(f"  Phase B 单因子事件: {len(single_ic)} 有效 (候选 {len(FACTOR_COLS)*2*len(STATE_TYPES)})")
    lines.append(f"  Phase C 跨周期组合: {len(cross_period_ic)} 有效 (候选 {len(FACTOR_COLS)*len(CROSS_PERIOD_PATTERNS)})")
    cf_total = TOP_N_FACTORS * (TOP_N_FACTORS-1)//2 * len(CROSS_FACTOR_PATTERNS) * 2 + TOP_N_FACTORS*(TOP_N_FACTORS-1)*len(CROSS_FACTOR_PATTERNS)
    lines.append(f"  Phase D 跨因子组合: {len(cross_factor_ic)} 有效 (候选 {cf_total})")
    lines.append(f"  筛选后 (IC>0.003, stab>=0.5, supp>=30): {len(screened)} 事件")
    lines.append("")

    if not screened.is_empty():
        lines.append("【筛选后事件按类别分布】")
        cat_counts = screened.group_by("category").agg(
            pl.len().alias("n"),
            pl.col("fused_ic").mean().alias("avg_ic"),
            pl.col("fused_ic").max().alias("best_ic"),
        ).sort("n", descending=True)
        for row in cat_counts.iter_rows(named=True):
            lines.append(f"  {row['category']}: {row['n']}事件, 均IC={row['avg_ic']:.4f}, 最佳={row['best_ic']:.4f}")
        lines.append("")

        lines.append("【Top 30 有效事件】")
        lines.append(f"{'event_name':<48} {'IC':>8} {'stab':>6} {'supp':>7} {'category'}")
        lines.append("-" * 105)
        for row in screened.head(30).iter_rows(named=True):
            lines.append(f"{row['event_name']:<48} {row['fused_ic']:>8.4f} {row['stability']:>6.2f} {row['support']:>7} {row['category']}")
        lines.append("")

    # 各状态类型分析
    if not single_ic.is_empty():
        lines.append("【单因子事件 — 各状态类型IC分布】")
        for state in STATE_TYPES:
            sub = single_ic.filter(pl.col("state") == state)
            if sub.is_empty():
                continue
            pos = sub.filter(pl.col("fused_ic") > 0.003)
            lines.append(f"  {state}: {len(sub)}事件, IC>0.003: {len(pos)}, 范围[{sub['fused_ic'].min():.4f}, {sub['fused_ic'].max():.4f}], 均值{sub['fused_ic'].mean():.4f}")
            for r in sub.sort("fused_ic", descending=True).head(3).iter_rows(named=True):
                lines.append(f"    Top: {r['event_name']} IC={r['fused_ic']:.4f} stab={r['stability']:.2f}")
        lines.append("")

    # 跨周期模式分析
    if not cross_period_ic.is_empty():
        lines.append("【跨周期组合 — 各模式IC分布】")
        for pattern in CROSS_PERIOD_PATTERNS:
            sub = cross_period_ic.filter(pl.col("state") == pattern)
            if sub.is_empty():
                continue
            pos = sub.filter(pl.col("fused_ic") > 0.003)
            lines.append(f"  {pattern}: {len(sub)}事件, IC>0.003: {len(pos)}, 范围[{sub['fused_ic'].min():.4f}, {sub['fused_ic'].max():.4f}], 均值{sub['fused_ic'].mean():.4f}")
            for r in sub.sort("fused_ic", descending=True).head(3).iter_rows(named=True):
                lines.append(f"    Top: {r['event_name']} IC={r['fused_ic']:.4f} stab={r['stability']:.2f}")
        lines.append("")

    # 跨因子模式分析
    if not cross_factor_ic.is_empty():
        lines.append("【跨因子组合 — 各模式IC分布】")
        for pattern in CROSS_FACTOR_PATTERNS:
            sub = cross_factor_ic.filter(pl.col("state") == pattern)
            if sub.is_empty():
                continue
            pos = sub.filter(pl.col("fused_ic") > 0.003)
            lines.append(f"  {pattern}: {len(sub)}事件, IC>0.003: {len(pos)}, 范围[{sub['fused_ic'].min():.4f}, {sub['fused_ic'].max():.4f}], 均值{sub['fused_ic'].mean():.4f}")
            for r in sub.sort("fused_ic", descending=True).head(3).iter_rows(named=True):
                lines.append(f"    Top: {r['event_name']} IC={r['fused_ic']:.4f} stab={r['stability']:.2f}")
        lines.append("")

    # 与 Script 54 对比
    lines.append("【与Script 54 (现有12个MP事件) 对比】")
    s54_names = set([
        f"MP_{f}_d_low_m_rev" for f in FACTOR_COLS
    ] + [f"MP_{f}_dbl_bot" for f in FACTOR_COLS])
    if not screened.is_empty():
        overlap = screened.filter(pl.col("event_name").is_in(list(s54_names)))
        new_events = screened.filter(~pl.col("event_name").is_in(list(s54_names)))
        lines.append(f"  与Script 54重叠: {len(overlap)} 事件")
        lines.append(f"  新发现有效事件: {len(new_events)} 事件")
        if len(new_events) > 0:
            lines.append(f"  新发现 Top 15:")
            for r in new_events.head(15).iter_rows(named=True):
                lines.append(f"    {r['event_name']} IC={r['fused_ic']:.4f} stab={r['stability']:.2f} [{r['category']}]")
    lines.append("")

    return "\n".join(lines)


# ============== 主函数 ==============

def main():
    print("=" * 70)
    print("Script 55: 多周期因子状态事件 数据驱动发现")
    print("=" * 70)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 3)

    # Phase A: 数据加载
    print(f"\nPhase A: 加载数据 ({start_date} ~ {end_date})...")
    t0 = time.time()
    df = load_data(start_date, end_date, warmup_days=200)
    print(f"  数据: {len(df)} 行, {df['date'].n_unique()} 天, {len(df.columns)} 列, 耗时 {time.time()-t0:.0f}s")
    gc.collect()

    # Phase B+C: 单因子 + 跨周期 (按因子分批)
    single_ic, cross_period_ic = run_phase_bc(df)

    if not single_ic.is_empty():
        single_ic.write_parquet(str(RANGE_DIR / "range_mp55_single_ic.parquet"))
        print(f"  保存: range_mp55_single_ic.parquet ({len(single_ic)} 行)")
    if not cross_period_ic.is_empty():
        cross_period_ic.write_parquet(str(RANGE_DIR / "range_mp55_cross_period_ic.parquet"))
        print(f"  保存: range_mp55_cross_period_ic.parquet ({len(cross_period_ic)} 行)")

    # Phase D: 跨因子组合
    print("\n" + "=" * 60)
    print("Phase D: 跨因子组合")
    print("=" * 60)
    top_factors = select_top_factors(single_ic, TOP_N_FACTORS)
    cross_factor_ic = run_phase_d(df, top_factors)

    if not cross_factor_ic.is_empty():
        cross_factor_ic.write_parquet(str(RANGE_DIR / "range_mp55_cross_factor_ic.parquet"))
        print(f"  保存: range_mp55_cross_factor_ic.parquet ({len(cross_factor_ic)} 行)")

    # Phase E: 筛选 + 报告
    print("\n" + "=" * 60)
    print("Phase E: 筛选 + 报告")
    print("=" * 60)

    all_ic_parts = [d for d in [single_ic, cross_period_ic, cross_factor_ic] if not d.is_empty()]
    if not all_ic_parts:
        print("  无有效事件!")
        return

    all_ic = pl.concat(all_ic_parts, how="diagonal_relaxed")
    screened = screen_events(all_ic)
    screened.write_parquet(str(RANGE_DIR / "range_mp55_screened.parquet"))
    print(f"  筛选后: {len(screened)} 事件 (已保存 range_mp55_screened.parquet)")

    report = generate_report(single_ic, cross_period_ic, cross_factor_ic, screened)
    report_path = str(RANGE_DIR / "range_mp55_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  报告: range_mp55_report.txt")
    print("\n" + report)


if __name__ == "__main__":
    main()
