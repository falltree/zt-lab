"""阶段54: 日线+60分钟 多周期因子轨迹事件探索

背景:
  Range V1.1 目前仅使用日线因子事件 (100 技术事件 + 18 结构事件), 完全未利用 60 分钟数据。
  日线+60分钟多周期因子轨迹比单日线因子有更多真实信息:
  - 日线qd/sd底部 + 60min qd/sd底部 → 真反弹概率更高 (共振)
  - 日线sd高位 + 60min qd回落到50附近后反弹 → 日线新一轮上涨 (领先信号)
  - 日线+60min同向加速 → 强动量确认

方法:
  Phase A: 加载 2022-2026 日线CS + 60minCS(15:00 bar) + 日线OHLCV(前向收益)
           计算 m60 因子轨迹 (delta/accel/rolling quantiles, 20日窗口)
  Phase B: 设计 6 模板 × 10 关键因子 = 60 候选多周期事件
    1. MP_bot_align_{f}:    日线f在p10 AND m60f在p10 → 双底共振 (强反转)
    2. MP_top_align_{f}:    日线f在p90 AND m60f在p90 → 双顶共振 (强看跌)
    3. MP_dLow_m60Rev_{f}:  日线f在p30 AND m60f上升 → 日线超卖但60min恢复 (早期反转)
    4. MP_dHigh_m60Decel_{f}: 日线f在p70 AND m60f减速 → 日线超买+60min减速 (顶部临近)
    5. MP_mom_align_{f}:    日线f上升 AND m60f上升 → 双周期动量 (强动量确认)
    6. MP_dHigh_m60Rec_{f}: 日线f在p70 AND m60f从p30下回升到p50+ → 日线强+60min恢复 (新一轮上涨)
  Phase C: 计算每段×每事件 IC (4周期: t2/t3/t4/t5, t3dom融合)
           同时计算月度IC (2022-2026全部月份, ~50月) 评估稳定性
  Phase D: 筛选 (fused IC > 0.005, stability >= 0.3, support >= 30)
  Phase E: 与现有100技术事件IC对比, 评估增量价值

输出:
  range_mp_events.parquet          — 多周期事件 (全部)
  range_mp_ic_matrix.parquet       — 多周期事件 IC 矩阵
  range_mp_screened.parquet        — 筛选后事件
  range_mp_events_report.txt       — 报告

注: 60min数据仅覆盖2022-2026, 因此多周期事件仅适用于2022+日期。
    日线轨迹需要20日warmup, m60轨迹也需要20日warmup, 加载从2021-12开始。
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# IC 计算常量 (与 Script 33/50 一致)
IC_PERIODS = [2, 3, 4, 5]
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5
MIN_VALID_DAYS = 10
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

# 轨迹计算常量 (与 Script 12 一致)
ROLL_WINDOW = 120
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

# 多周期事件关键因子 (10个, 用户重点提到 qd/sd)
MP_KEY_FACTORS = ["qd", "sd", "k", "d", "j", "rsi1", "cci", "dif", "macd", "adx"]

# m60 轨迹窗口 (用日线等价的20日, 因为m60取15:00 bar后是日频)
M60_ROLL_WINDOW = 20


# ============== 数据加载 ==============

def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "split": row["split"],
        })
    return segs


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


def load_daily_cs(start: date, end: date, warmup_days: int = 30) -> pl.DataFrame:
    """加载日线CS数据 (33因子)"""
    warmup_start = start - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date"] + FACTOR_COLS)
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end))
    return df


def load_min60_eod(start: date, end: date, warmup_days: int = 30) -> pl.DataFrame:
    """加载60min CS数据, 仅提取15:00 bar (end-of-day intraday state)

    返回: symbol, date, m60_{factor} for each of 33 factors
    """
    warmup_start = start - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end, CS_MIN60_DIR)
    if not files:
        return pl.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pl.read_parquet(f, columns=["symbol", "datetime"] + FACTOR_COLS)
            # 仅保留 15:00 bar
            df = df.filter(pl.col("datetime").dt.time() == time(15, 0))
            if df.is_empty():
                continue
            # 提取 date
            df = df.with_columns(pl.col("datetime").dt.date().alias("date"))
            df = df.drop("datetime")
            # 重命名因子列为 m60_ 前缀
            rename_map = {f: f"m60_{f}" for f in FACTOR_COLS}
            df = df.rename(rename_map)
            dfs.append(df)
        except Exception as e:
            print(f"  警告: 读取 {f} 失败: {e}")

    if not dfs:
        return pl.DataFrame()

    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end))
    return df


def load_daily_ohlcv(start: date, end: date, warmup_days: int = 30) -> pl.DataFrame:
    """加载日线OHLCV (用于计算前向收益)"""
    warmup_start = start - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "close"])
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end))
    return df


def compute_fwd_returns(df: pl.DataFrame) -> pl.DataFrame:
    """计算 fwd_ret_{2,3,4,5}d"""
    df = df.sort(["symbol", "date"])
    exprs = []
    for n in IC_PERIODS:
        future_close = pl.col("close").shift(-n).over("symbol")
        fwd = (future_close - pl.col("close")) / (pl.col("close") + 1e-8)
        exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}d"))
    return df.with_columns(exprs)


# ============== 轨迹特征计算 ==============

def compute_daily_trajectory(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """计算日线因子轨迹 (delta/accel/rolling quantiles, 120日窗口)

    与 Script 12 一致的方法论
    """
    df = df.sort(["symbol", "date"])
    exprs = []
    for col in factors:
        c = pl.col(col)
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        # rolling quantiles (mean ± z*std)
        exprs.append((rm + Z_P10 * rs).alias(f"_d_p10_{col}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_d_p30_{col}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_d_p70_{col}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_d_p90_{col}"))
        # delta / accel
        delta = c.diff().over("symbol")
        exprs.append(delta.alias(f"_d_delta_{col}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_d_accel_{col}"))

    return df.with_columns(exprs)


def compute_m60_trajectory(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """计算m60因子轨迹 (delta/accel/rolling quantiles, 20日窗口)

    m60因子是15:00 bar的值, 按日频计算轨迹
    """
    df = df.sort(["symbol", "date"])
    exprs = []
    for col in factors:
        m60_col = f"m60_{col}"
        c = pl.col(m60_col)
        rm = c.rolling_mean(M60_ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(M60_ROLL_WINDOW).over("symbol")
        # rolling quantiles
        exprs.append((rm + Z_P10 * rs).alias(f"_m_p10_{col}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_m_p30_{col}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_m_p70_{col}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_m_p90_{col}"))
        # delta (m60 当日 vs 前一日)
        delta = c.diff().over("symbol")
        exprs.append(delta.alias(f"_m_delta_{col}"))
        # accel
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_m_accel_{col}"))
        # prev value (前一日的m60值)
        exprs.append(c.shift(1).over("symbol").alias(f"_m_prev_{col}"))

    return df.with_columns(exprs)


# ============== 多周期事件生成 ==============

def _make_event_df(df: pl.DataFrame, mask: pl.Expr, event_name: str) -> pl.DataFrame:
    """从 df + mask 生成事件长表行"""
    return df.filter(mask).select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.lit(event_name).alias("event_name"),
    ])


def generate_mp_events(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """生成 6 模板 × N 因子 的多周期事件

    模板:
      1. MP_bot_align_{f}:    日线f <= d_p10 AND m60f <= m_p10 → 双底共振
      2. MP_top_align_{f}:    日线f >= d_p90 AND m60f >= m_p90 → 双顶共振
      3. MP_dLow_m60Rev_{f}:  日线f <= d_p30 AND m60f delta > 0 → 日线超卖+60min恢复
      4. MP_dHigh_m60Decel_{f}: 日线f >= d_p70 AND m60f accel < 0 → 日线超买+60min减速
      5. MP_mom_align_{f}:    日线f delta > 0 AND m60f delta > 0 → 双周期动量
      6. MP_dHigh_m60Rec_{f}: 日线f >= d_p70 AND m60f_prev < m_p30 AND m60f >= m_p50 → 日线强+60min恢复
    """
    fragments = []

    for col in factors:
        d = pl.col(col)
        m = pl.col(f"m60_{col}")
        d_p10 = pl.col(f"_d_p10_{col}")
        d_p30 = pl.col(f"_d_p30_{col}")
        d_p70 = pl.col(f"_d_p70_{col}")
        d_p90 = pl.col(f"_d_p90_{col}")
        m_p10 = pl.col(f"_m_p10_{col}")
        m_p30 = pl.col(f"_m_p30_{col}")
        m_p70 = pl.col(f"_m_p70_{col}")
        m_p90 = pl.col(f"_m_p90_{col}")
        d_delta = pl.col(f"_d_delta_{col}")
        m_delta = pl.col(f"_m_delta_{col}")
        m_accel = pl.col(f"_m_accel_{col}")
        m_prev = pl.col(f"_m_prev_{col}")

        not_null = d.is_not_null() & m.is_not_null()

        # Template 1: 双底共振
        mask = (d <= d_p10) & (m <= m_p10) & not_null & d_p10.is_not_null() & m_p10.is_not_null()
        fragments.append(_make_event_df(df, mask, f"MP_bot_align_{col}"))

        # Template 2: 双顶共振
        mask = (d >= d_p90) & (m >= m_p90) & not_null & d_p90.is_not_null() & m_p90.is_not_null()
        fragments.append(_make_event_df(df, mask, f"MP_top_align_{col}"))

        # Template 3: 日线超卖 + 60min恢复
        mask = (d <= d_p30) & (m_delta > 0) & not_null & d_p30.is_not_null()
        fragments.append(_make_event_df(df, mask, f"MP_dLow_m60Rev_{col}"))

        # Template 4: 日线超买 + 60min减速
        mask = (d >= d_p70) & (m_accel < 0) & not_null & d_p70.is_not_null()
        fragments.append(_make_event_df(df, mask, f"MP_dHigh_m60Decel_{col}"))

        # Template 5: 双周期动量 (同向上升)
        mask = (d_delta > 0) & (m_delta > 0) & not_null
        fragments.append(_make_event_df(df, mask, f"MP_mom_align_{col}"))

        # Template 6: 日线强 + 60min从底部恢复
        # 日线f在p70以上, 但m60f前一天在p30以下, 当天回升到p70以上
        mask = (d >= d_p70) & (m_prev < m_p30) & (m >= m_p70) & not_null & d_p70.is_not_null() & m_p30.is_not_null() & m_p70.is_not_null()
        fragments.append(_make_event_df(df, mask, f"MP_dHigh_m60Rec_{col}"))

    parts = [p for p in fragments if not p.is_empty()]
    if not parts:
        return pl.DataFrame()
    events = pl.concat(parts, how="diagonal_relaxed")
    return events.unique(subset=["date", "code", "event_name"])


# ============== IC 计算 ==============

def compute_ic_for_event(events_df: pl.DataFrame, feats_df: pl.DataFrame,
                          event_name: str, ret_col: str) -> tuple:
    """计算单事件单周期的 rank IC (向量化)

    方法论 (修正版 — 全截面 left-join):
      1. 过滤该事件的行 → (date, code) 事件标记
      2. 从全截面前向收益 left-join 事件标记, fill_null(0)
      3. 按日计算 cross-sectional rank IC (0/1 vs return), 取平均

    修正: 旧版用 inner-join 导致 _ev_active 全为1, var_a=0, IC恒为0。
          新版从全截面出发, 未触发事件的股票 _ev_active=0, 才有截面变化。

    Returns:
      (ic_value, n_active, n_days)
    """
    ev = events_df.filter(pl.col("event_name") == event_name)
    if ev.is_empty():
        return 0.0, 0, 0

    # 事件标记: (date, code) → 1
    ev_flag = ev.select(["date", "code"]).unique()
    ev_flag = ev_flag.with_columns(pl.lit(1, dtype=pl.Int8).alias("_ev_active"))

    # 全截面股票 + 前向收益
    rets = feats_df.select(["date", "symbol", ret_col]).rename({"symbol": "code"})
    rets = rets.filter(pl.col(ret_col).is_not_null())

    # Left join: 全截面, 事件触发=1, 未触发=0
    joined = rets.join(ev_flag, on=["date", "code"], how="left")
    joined = joined.with_columns(pl.col("_ev_active").fill_null(0))

    n_active = int(joined["_ev_active"].sum())
    if n_active < MIN_SAMPLE_COUNT:
        return 0.0, n_active, 0

    # 向量化: 按日计算 rank, 然后按日计算 Spearman 相关
    joined = joined.with_columns([
        pl.col("_ev_active").rank(method="average").over("date").alias("_rank_act"),
        pl.col(ret_col).rank(method="average").over("date").alias("_rank_ret"),
    ])

    # 按日聚合: 用 E[x^2]-E[x]^2 计算 var, cov = E[ar]-E[a]E[r]
    daily = joined.group_by("date").agg([
        pl.len().alias("n"),
        pl.col("_ev_active").sum().alias("n_active"),
        (pl.col("_rank_act") * pl.col("_rank_ret")).mean().alias("ear"),
        pl.col("_rank_act").mean().alias("ea"),
        pl.col("_rank_ret").mean().alias("er"),
        (pl.col("_rank_act") ** 2).mean().alias("ea2"),
        (pl.col("_rank_ret") ** 2).mean().alias("er2"),
    ])

    # var_a = E[a^2] - E[a]^2, var_r = E[r^2] - E[r]^2
    daily = daily.with_columns([
        (pl.col("ea2") - pl.col("ea") ** 2).alias("var_a"),
        (pl.col("er2") - pl.col("er") ** 2).alias("var_r"),
    ])

    # 过滤: 至少 MIN_ACTIVE_PER_DAY 个活跃事件, 至少10只股票
    daily = daily.filter(
        (pl.col("n_active") >= MIN_ACTIVE_PER_DAY)
        & (pl.col("n") >= 10)
        & (pl.col("var_a") > 1e-8)
        & (pl.col("var_r") > 1e-8)
    )

    if daily.is_empty():
        return 0.0, n_active, 0

    # daily IC = cov / sqrt(var_a * var_r)
    daily = daily.with_columns(
        ((pl.col("ear") - pl.col("ea") * pl.col("er"))
         / (pl.col("var_a") * pl.col("var_r")).sqrt()).alias("daily_ic")
    )

    n_days = len(daily)
    if n_days < MIN_VALID_DAYS:
        return 0.0, n_active, n_days

    ic = float(daily["daily_ic"].mean())
    return ic, n_active, n_days


def compute_daily_ic_for_event(events_df: pl.DataFrame, feats_df: pl.DataFrame,
                                event_name: str, ret_col: str) -> pl.DataFrame:
    """计算单事件单周期的每日 rank IC (向量化, 返回完整每日IC表)

    修正版: 全截面 left-join, 未触发事件股票 _ev_active=0
    (旧版 inner-join 导致 _ev_active 全为1, var_a=0, IC恒为0)

    Returns:
        DataFrame [date, daily_ic, n_active, n] 或空 DataFrame
    """
    ev = events_df.filter(pl.col("event_name") == event_name)
    if ev.is_empty():
        return pl.DataFrame()

    # 事件标记: (date, code) → 1
    ev_flag = ev.select(["date", "code"]).unique()
    ev_flag = ev_flag.with_columns(pl.lit(1, dtype=pl.Int8).alias("_ev_active"))

    # 全截面股票 + 前向收益
    rets = feats_df.select(["date", "symbol", ret_col]).rename({"symbol": "code"})
    rets = rets.filter(pl.col(ret_col).is_not_null())

    # Left join: 全截面, 事件触发=1, 未触发=0
    joined = rets.join(ev_flag, on=["date", "code"], how="left")
    joined = joined.with_columns(pl.col("_ev_active").fill_null(0))

    if int(joined["_ev_active"].sum()) == 0:
        return pl.DataFrame()

    # 按日计算 cross-sectional rank
    joined = joined.with_columns([
        pl.col("_ev_active").rank(method="average").over("date").alias("_rank_act"),
        pl.col(ret_col).rank(method="average").over("date").alias("_rank_ret"),
    ])

    daily = joined.group_by("date").agg([
        pl.len().alias("n"),
        pl.col("_ev_active").sum().alias("n_active"),
        (pl.col("_rank_act") * pl.col("_rank_ret")).mean().alias("ear"),
        pl.col("_rank_act").mean().alias("ea"),
        pl.col("_rank_ret").mean().alias("er"),
        (pl.col("_rank_act") ** 2).mean().alias("ea2"),
        (pl.col("_rank_ret") ** 2).mean().alias("er2"),
    ])

    daily = daily.with_columns([
        (pl.col("ea2") - pl.col("ea") ** 2).alias("var_a"),
        (pl.col("er2") - pl.col("er") ** 2).alias("var_r"),
    ])

    daily = daily.filter(
        (pl.col("n_active") >= MIN_ACTIVE_PER_DAY)
        & (pl.col("n") >= 10)
        & (pl.col("var_a") > 1e-8)
        & (pl.col("var_r") > 1e-8)
    )

    if daily.is_empty():
        return pl.DataFrame()

    daily = daily.with_columns(
        ((pl.col("ear") - pl.col("ea") * pl.col("er"))
         / (pl.col("var_a") * pl.col("var_r")).sqrt()).alias("daily_ic")
    )

    return daily.select(["date", "daily_ic", "n_active", "n"])


def compute_fused_ic(ic_dict: dict) -> float:
    """t3dom 融合: 0.2*t2 + 0.5*t3 + 0.2*t4 + 0.1*t5"""
    return sum(FUSION_WEIGHTS[f"t{n}"] * ic_dict[f"ic_t{n}"] for n in IC_PERIODS)


def compute_mp_ic_matrix(events_df: pl.DataFrame, feats_df: pl.DataFrame,
                          segs: list) -> pl.DataFrame:
    """计算多周期事件的 IC 矩阵 (per-segment + monthly)

    优化: 对每个 (event, period) 只计算一次每日IC, 然后派生 segment IC 和 monthly IC
    总计算量: 60事件 × 4周期 = 240 次 (旧版 12000+ 次)

    Returns:
        DataFrame: event_name, seg_mean_ic, mean_ic_t2..t5, monthly_mean_ic,
                   monthly_stability, seg_stability, avg_n_active, ...
    """
    event_names = sorted(events_df["event_name"].unique().to_list())
    n_events = len(event_names)
    print(f"  事件数: {n_events}")

    # === 预计算: 每个 (event, period) 的每日 IC ===
    print("  预计算每日 IC (event × period)...")
    daily_ic_cache = {}  # (event_name, period) -> DataFrame[date, daily_ic, n_active, n]
    for i, ev_name in enumerate(event_names):
        for n in IC_PERIODS:
            daily_df = compute_daily_ic_for_event(
                events_df, feats_df, ev_name, f"fwd_ret_{n}d"
            )
            daily_ic_cache[(ev_name, n)] = daily_df
        if (i + 1) % 10 == 0 or (i + 1) == n_events:
            print(f"    {i+1}/{n_events} 事件完成")

    # === Per-segment IC (从每日IC派生) ===
    print("  计算 segment IC...")
    seg_results = []
    for seg in segs:
        seg_id = seg["seg_id"]
        seg_start = seg["start"]
        seg_end = seg["end"]

        for ev_name in event_names:
            ic_dict = {}
            n_active_t3 = 0
            n_days_t3 = 0
            for n in IC_PERIODS:
                daily_df = daily_ic_cache[(ev_name, n)]
                if daily_df.is_empty():
                    ic_dict[f"ic_t{n}"] = 0.0
                    continue
                seg_daily = daily_df.filter(
                    (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
                )
                if seg_daily.is_empty() or len(seg_daily) < MIN_VALID_DAYS:
                    ic_dict[f"ic_t{n}"] = 0.0
                    continue
                ic_dict[f"ic_t{n}"] = float(seg_daily["daily_ic"].mean())
                if n == 3:
                    n_active_t3 = int(seg_daily["n_active"].mean())
                    n_days_t3 = len(seg_daily)

            fused = compute_fused_ic(ic_dict)
            seg_results.append({
                "event_name": ev_name,
                "seg_id": seg_id,
                "split": seg["split"],
                "ic_t2": ic_dict.get("ic_t2", 0.0),
                "ic_t3": ic_dict.get("ic_t3", 0.0),
                "ic_t4": ic_dict.get("ic_t4", 0.0),
                "ic_t5": ic_dict.get("ic_t5", 0.0),
                "fused_ic": fused,
                "n_active": n_active_t3,
                "n_days": n_days_t3,
            })

    if not seg_results:
        return pl.DataFrame()

    # === Monthly IC (从每日IC派生) ===
    print("  计算 monthly IC...")
    monthly_stats = {}
    for ev_name in event_names:
        # 收集4个周期的每日IC, concat为长表后pivot为宽表
        period_dfs = []
        for n in IC_PERIODS:
            daily_df = daily_ic_cache[(ev_name, n)]
            if not daily_df.is_empty():
                df = daily_df.select(["date", "daily_ic"]).with_columns(
                    pl.lit(n).alias("period")
                )
                period_dfs.append(df)

        if not period_dfs:
            monthly_stats[ev_name] = {
                "monthly_mean_ic": 0.0,
                "monthly_std_ic": 0.0,
                "monthly_stability": 0.0,
                "n_months": 0,
            }
            continue

        # concat 长表 → pivot 宽表 (避免 outer join 的 date_right 冲突)
        long_df = pl.concat(period_dfs, how="diagonal_relaxed")
        merged = long_df.pivot(on="period", index="date", values="daily_ic")
        # 重命名列: pivot后列名为字符串 "2","3","4","5" → ic_t2, ic_t3, ...
        rename_map = {str(n): f"ic_t{n}" for n in IC_PERIODS if str(n) in merged.columns}
        merged = merged.rename(rename_map)

        # 缺失周期的日期填0
        for n in IC_PERIODS:
            col = f"ic_t{n}"
            if col in merged.columns:
                merged = merged.with_columns(pl.col(col).fill_null(0.0))
            else:
                merged = merged.with_columns(pl.lit(0.0).alias(col))

        # 每日融合 IC (线性融合, 与聚合等价)
        fused_expr = sum(FUSION_WEIGHTS[f"t{n}"] * pl.col(f"ic_t{n}") for n in IC_PERIODS)
        merged = merged.with_columns(fused_expr.alias("fused_daily_ic"))

        # 按年月聚合
        merged = merged.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])
        monthly = merged.group_by(["year", "month"]).agg(
            pl.col("fused_daily_ic").mean().alias("monthly_fused_ic")
        )

        ics = monthly["monthly_fused_ic"].to_numpy()
        monthly_stats[ev_name] = {
            "monthly_mean_ic": float(np.mean(ics)),
            "monthly_std_ic": float(np.std(ics)),
            "monthly_stability": float((ics > 0).mean()),  # 正IC月份占比
            "n_months": len(ics),
        }

    # === 聚合 segment IC ===
    ic_df = pl.DataFrame(seg_results)
    agg_df = ic_df.group_by("event_name").agg([
        pl.col("fused_ic").mean().alias("seg_mean_ic"),
        pl.col("fused_ic").std().alias("seg_std_ic"),
        pl.col("ic_t2").mean().alias("mean_ic_t2"),
        pl.col("ic_t3").mean().alias("mean_ic_t3"),
        pl.col("ic_t4").mean().alias("mean_ic_t4"),
        pl.col("ic_t5").mean().alias("mean_ic_t5"),
        pl.col("fused_ic").mean().alias("mean_fused_ic"),
        pl.col("n_active").mean().alias("avg_n_active"),
        pl.col("n_days").mean().alias("avg_n_days"),
        pl.len().alias("n_segs"),
        (pl.col("fused_ic") > 0).sum().alias("n_pos_segs"),
    ])
    agg_df = agg_df.with_columns(
        (pl.col("n_pos_segs") / pl.col("n_segs")).alias("seg_stability")
    )

    # Join monthly 统计
    monthly_rows = []
    for ev_name, stats in monthly_stats.items():
        row = {"event_name": ev_name}
        row.update(stats)
        monthly_rows.append(row)
    monthly_df = pl.DataFrame(monthly_rows)

    final = agg_df.join(monthly_df, on="event_name", how="left")
    return final.sort("monthly_mean_ic", descending=True)


# ============== 筛选 ==============

def screen_events(ic_matrix: pl.DataFrame,
                   min_ic: float = 0.005,
                   min_stability: float = 0.3,
                   min_support: float = 30.0) -> pl.DataFrame:
    """筛选有效事件

    条件 (与 Script 50 一致):
      - monthly_mean_ic > min_ic (月度平均IC)
      - monthly_stability >= min_stability (正IC月份占比)
      - avg_n_active >= min_support (平均日活事件数)
    """
    screened = ic_matrix.filter(
        (pl.col("monthly_mean_ic") > min_ic)
        & (pl.col("monthly_stability") >= min_stability)
        & (pl.col("avg_n_active") >= min_support)
    )
    return screened.sort("monthly_mean_ic", descending=True)


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段54: 日线+60分钟 多周期因子轨迹事件探索")
    print("=" * 70)

    # 数据范围: 2022-01-01 ~ 2026-07-02 (60min数据覆盖范围)
    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 2)
    warmup_days = 40  # 自然日, 用于m60轨迹20日窗口warmup

    # === Phase A: 加载数据 ===
    print("\nPhase A: 加载数据...")

    print("  加载日线CS (33因子)...")
    daily_cs = load_daily_cs(start_date, end_date, warmup_days)
    print(f"    {len(daily_cs):,} 行, {daily_cs['symbol'].n_unique()} symbols")

    print("  加载60min CS (15:00 bar)...")
    m60_eod = load_min60_eod(start_date, end_date, warmup_days)
    print(f"    {len(m60_eod):,} 行, {m60_eod['symbol'].n_unique()} symbols")

    print("  加载日线OHLCV (前向收益)...")
    ohlcv = load_daily_ohlcv(start_date, end_date, warmup_days)
    ohlcv = compute_fwd_returns(ohlcv)
    print(f"    {len(ohlcv):,} 行")

    # Join: daily_cs + m60_eod + ohlcv
    print("  Join daily + m60 + ohlcv...")
    df = daily_cs.join(m60_eod, on=["symbol", "date"], how="inner")
    df = df.join(ohlcv.select(["symbol", "date", "close", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"]),
                 on=["symbol", "date"], how="inner")
    print(f"    Join后: {len(df):,} 行, {df['symbol'].n_unique()} symbols, {df['date'].n_unique()} 天")
    print(f"    日期范围: {df['date'].min()} ~ {df['date'].max()}")

    del daily_cs, m60_eod, ohlcv
    gc.collect()

    # 过滤到目标日期范围 (去掉warmup)
    df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    print(f"    过滤后: {len(df):,} 行, {df['date'].n_unique()} 天")

    # === Phase B: 计算轨迹特征 ===
    print("\nPhase B: 计算因子轨迹...")

    print("  计算日线轨迹 (120日窗口)...")
    df = compute_daily_trajectory(df, MP_KEY_FACTORS)

    print("  计算m60轨迹 (20日窗口)...")
    df = compute_m60_trajectory(df, MP_KEY_FACTORS)

    # === Phase C: 生成多周期事件 ===
    print("\nPhase C: 生成多周期事件...")
    events = generate_mp_events(df, MP_KEY_FACTORS)
    print(f"  事件总数: {len(events):,}")
    print(f"  唯一事件: {events['event_name'].n_unique()}")
    print(f"  日期范围: {events['date'].min()} ~ {events['date'].max()}")

    # 保存事件
    events.write_parquet(str(RANGE_DIR / "range_mp_events.parquet"))
    print(f"  已保存: range_mp_events.parquet")

    # 事件统计 (按模板)
    print("\n  事件统计 (按模板):")
    events = events.with_columns(
        pl.col("event_name").str.split_exact("_", 2).struct.field("field_1").alias("template"),
        pl.col("event_name").str.split_exact("_", 2).struct.field("field_2").alias("factor"),
    )
    # 更准确的模板提取
    events = events.with_columns(
        pl.when(pl.col("event_name").str.starts_with("MP_bot_align"))
        .then(pl.lit("bot_align"))
        .when(pl.col("event_name").str.starts_with("MP_top_align"))
        .then(pl.lit("top_align"))
        .when(pl.col("event_name").str.starts_with("MP_dLow_m60Rev"))
        .then(pl.lit("dLow_m60Rev"))
        .when(pl.col("event_name").str.starts_with("MP_dHigh_m60Decel"))
        .then(pl.lit("dHigh_m60Decel"))
        .when(pl.col("event_name").str.starts_with("MP_mom_align"))
        .then(pl.lit("mom_align"))
        .when(pl.col("event_name").str.starts_with("MP_dHigh_m60Rec"))
        .then(pl.lit("dHigh_m60Rec"))
        .otherwise(pl.lit("other"))
        .alias("template")
    )

    template_stats = events.group_by("template").agg([
        pl.len().alias("n_rows"),
        pl.col("event_name").n_unique().alias("n_events"),
        pl.col("date").n_unique().alias("n_days"),
    ]).sort("n_rows", descending=True)
    print(template_stats)

    # 准备 IC 计算用的特征数据 (date, symbol, fwd_ret_*)
    feats_for_ic = df.select([
        "date", "symbol", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"
    ]).filter(
        pl.col("fwd_ret_5d").is_not_null()  # 至少有5日前向收益
    )

    # 事件数据 (去掉template列)
    events_for_ic = events.select(["date", "code", "event_name"]).unique()

    del df
    gc.collect()

    # === Phase D: 计算 IC ===
    print("\nPhase D: 计算 IC 矩阵 (per-segment + monthly)...")
    segs = load_segments()
    # 仅保留2022+的段 (有60min数据)
    segs_2022 = [s for s in segs if s["start"] >= date(2022, 1, 1)]
    print(f"  2022+段数: {len(segs_2022)}")
    for s in segs_2022:
        print(f"    {s['seg_id']}: {s['start']} ~ {s['end']} ({s['split']})")

    ic_matrix = compute_mp_ic_matrix(events_for_ic, feats_for_ic, segs_2022)

    if ic_matrix.is_empty():
        print("  ✗ IC矩阵为空")
        return

    ic_matrix.write_parquet(str(RANGE_DIR / "range_mp_ic_matrix.parquet"))
    print(f"\n  IC矩阵已保存: range_mp_ic_matrix.parquet ({len(ic_matrix)} 事件)")

    # === Phase E: 筛选 ===
    print("\nPhase E: 筛选有效事件...")
    print(f"  筛选条件: monthly_mean_ic > 0.005, monthly_stability >= 0.3, avg_n_active >= 30")

    screened = screen_events(ic_matrix)
    screened.write_parquet(str(RANGE_DIR / "range_mp_screened.parquet"))

    print(f"\n  筛选结果: {len(screened)} / {len(ic_matrix)} 事件通过")

    if len(screened) > 0:
        print("\n  Top 20 多周期事件 (按月度平均IC排序):")
        print(screened.select([
            "event_name", "monthly_mean_ic", "monthly_stability",
            "seg_mean_ic", "seg_stability", "avg_n_active", "n_months"
        ]).head(20))

    # === 报告 ===
    print("\n" + "=" * 70)
    print(" 阶段54完成")
    print("=" * 70)

    # 写报告
    report_path = RANGE_DIR / "range_mp_events_report.txt"
    with open(report_path, "w") as f:
        f.write("阶段54: 日线+60分钟 多周期因子轨迹事件探索\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"数据范围: {start_date} ~ {end_date}\n")
        f.write(f"关键因子: {MP_KEY_FACTORS}\n")
        f.write(f"事件模板: 6 (bot_align, top_align, dLow_m60Rev, dHigh_m60Decel, mom_align, dHigh_m60Rec)\n")
        f.write(f"候选事件: {len(MP_KEY_FACTORS) * 6}\n\n")

        f.write("模板统计:\n")
        f.write(str(template_stats) + "\n\n")

        f.write(f"IC矩阵: {len(ic_matrix)} 事件\n")
        f.write(f"筛选通过: {len(screened)} 事件\n\n")

        if len(screened) > 0:
            f.write("筛选通过的事件:\n")
            f.write(str(screened.select([
                "event_name", "monthly_mean_ic", "monthly_stability",
                "seg_mean_ic", "seg_stability", "avg_n_active", "n_months"
            ])) + "\n")

    print(f"  报告: {report_path}")


if __name__ == "__main__":
    main()
