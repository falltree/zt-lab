"""
Vanguard (先锋) 物种 v3 — 双桶混合策略 (Bucket Hybrid)

核心思想：将 20 只选股分为两个"桶"，分别优化覆盖率和提前预测率
        - Bucket A: 纯 Hunter 排名前 N 只 → 与 v2 当天高度重合，保证覆盖率
        - Bucket B: 从 Hunter rank 中段选 rising stars → v2 未来 1-3 天才会选中，保证提前预测

设计要点：
1. Bucket A (12只) — 纯 Hunter 排名，几乎等同 v2 当天 top12
   - 覆盖率贡献高（v2 今天选了，明天大概率还在）
   - 提前预测贡献低（v2 今天已选）
2. Bucket B (8只) — 从 Hunter rank ≥ 0.65 的候选中，按动量+事件重排
   - 排除 Bucket A 的股票
   - 排名正在上升 → v2 未来 1-3 天大概率选中
   - 提前预测贡献高

与 v2/v2.1 的关键差异：
- v2 用当前 Hunter 因子排名 → 只选已经强势的股票 → 信号滞后
- Vanguard 双桶策略 → 12 只保覆盖 + 8 只保提前 → 兼顾覆盖率和提前预测率
- Vanguard 加载 90 天 CS 数据，可计算排名动量和 Transition/Cross/Breakout 事件
"""
import gc
from datetime import date as date_type, timedelta
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from trainer.genome.enhanced_event_engine import EnhancedEventEngine


# ============================================================
# v2 Hunter 因子权重（与 v2 完全相同）
# ============================================================
HUNTER_WEIGHTS = {
    "ub": 2.5, "bb": 2.0, "band_width": 1.0,
    "dif": 0.5, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 2.5, "cci": 3.0, "adx": 1.0,
}

# ============================================================
# Vanguard 评分权重配置
# ============================================================

# 1. 量价孕育事件 — 量在价先（第三轮 IC 分析优化版）
GESTATION_EVENTS = {
    "mavol5_x_mavol35_golden": 3.0,
    "vol_x_mavol5_golden": 2.5,
    "mavol5_RISING": 2.0,
    "vol_NORMAL_to_SURGE": 2.0,
    "vol_DRY_to_NORMAL": 1.5,
    "mavol5_NEUTRAL": 0.8,
    "mavol35_NEUTRAL": 0.5,
    "vol_NORMAL": 0.3,
    "mavol35_FALLING": -1.0,
    "mavol5_FALLING": -1.0,
    "vol_DRY": -1.5,
    "vol_DECLINE": -1.0,
    # 第三轮 IC 分析: vol_CLIMAX 反向 (T+5 ret=-0.0237, T+10 ret=-0.0401, p=0.000)
    "vol_CLIMAX": -2.0,
    # 第三轮 IC 分析: vol_SURGE_to_CLIMAX 反向 (T+10 ret=-0.0494, p=0.014)
    "vol_SURGE_to_CLIMAX": -2.0,
    # 第三轮 IC 分析: mavol35_FALLING_to_NEUTRAL 反向 (T+5 ret=-0.0257, T+10 ret=-0.0413, p=0.001)
    "mavol35_FALLING_to_NEUTRAL": -2.0,
    # 第三轮 IC 分析: mavol5_NEUTRAL_to_RISING 反向 (T+10 ret=-0.0217)
    "mavol5_NEUTRAL_to_RISING": -1.0,
}

# 2. 形态准备事件 — 布林收窄+KDJ回升+突破
SETUP_EVENTS = {
    "band_width_SQUEEZE_to_EXPANDING": 3.0,
    "band_width_SQUEEZE": 2.5,
    "bb_BELOW_to_NEUTRAL": 1.5,
    "bb_NEUTRAL_to_ABOVE": 2.0,
    "bb_NEUTRAL": 1.0,
    "band_width_NORMALIZING": 0.8,
    "bb_ABOVE": 0.3,
    "k_OVERSOLD_to_NEUTRAL": 1.5,
    "d_OVERSOLD_to_NEUTRAL": 1.0,
    "j_EXTREME_LOW_to_NEUTRAL": 2.0,
    "k_x_d_golden": 2.0,
    "band_width_WIDE": -0.5,
    "band_width_EXPANDING": -0.3,
}

# 3. 状态转变事件 — 因子从弱转强（第三轮 IC 分析优化版）
TRANSITION_EVENTS = {
    "dif_NEGATIVE_to_NEUTRAL": 2.0,
    "macd_NEGATIVE_to_NEUTRAL": 1.5,
    "dif_x_dea_golden": 3.0,
    "adtm_BEARISH_to_RECOVERING": 1.5,
    "adtm_RECOVERING_to_BULLISH": 2.0,
    "adtm_brk_0_up": 1.5,
    "adtm_brk_0.5_up": 2.0,
    "rsi1_OVERSOLD_to_BOUNCE": 2.0,
    "rsi1_BOUNCE_to_NEUTRAL": 1.5,
    "rsi2_OVERSOLD_to_BOUNCE": 1.0,
    "rsi3_OVERSOLD_to_BOUNCE": 1.0,
    "cci_OVERSOLD_to_NEUTRAL": 1.5,
    "cci_NEUTRAL_to_OVERBOUGHT": 2.0,
    "cci_brk_-100_up": 1.5,
    "cci_brk_0_up": 1.5,
    "cci_brk_100_up": 2.0,
    "pdi_WEAKENING_to_TRENDING": 1.5,
    "pdi_x_mdi_golden": 2.0,
    "adx_WEAK_to_MODERATE": 1.5,
    "adx_MODERATE_to_STRONG": 2.0,
    "qd_x_sd_golden": 1.5,
    "qd_FALLING_to_NEUTRAL": 0.8,
    "sd_FALLING_to_NEUTRAL": 0.8,
    "jqd_WEAK_to_NEUTRAL": 0.8,
    "d_NEUTRAL_to_OVERBOUGHT": 1.0,
    "d_OVERSOLD_to_NEUTRAL": 1.0,
    # === 第三轮 反向过滤事件 (T+5/T+10 显著为负) ===
    # dea_brk_0_up: T+5 ret=-0.0167, T+10 ret=-0.0237, p=0.010
    "dea_brk_0_up": -2.0,
    # j_brk_100_down: T+10 ret=-0.0308
    "j_brk_100_down": -1.5,
    # j_EXTREME_HIGH_to_NEUTRAL: T+10 ret=-0.0308
    "j_EXTREME_HIGH_to_NEUTRAL": -1.5,
    # jqd_WEAK_to_NEUTRAL 反向 (虽然上面为正，但IC分析显示反向，调整)
    # mavol5_FALLING_to_NEUTRAL: T+10 ret=-0.0205, p=0.016
    "mavol5_FALLING_to_NEUTRAL": -1.0,
}

# 4. 突破事件 — 价格/指标突破关键位
BREAKOUT_EVENTS = {
    "bb_brk_0.8_up": 2.5,
    "bb_brk_0.5_up": 1.5,
    "cci_brk_100_up": 2.0,
    "adtm_brk_0.5_up": 2.0,
    "adtm_brk_0_up": 1.5,
    "d_brk_20_up": 1.0,
    "k_brk_20_up": 1.0,
    "j_brk_0_up": 1.0,
}

# ============================================================
# 双桶混合策略配置 (Bucket Hybrid)
# ============================================================

# Bucket A: 纯 Hunter 排名（保覆盖率）
BUCKET_A_SIZE = 0          # Bucket A 选股数量（0=纯 Bucket B）
# Bucket A score = hunter_rank（直接使用，无需加权）

# Bucket B: 动量+事件选股（保提前预测率）
BUCKET_B_SIZE = 20         # Bucket B 选股数量
BUCKET_B_POOL_SIZE = 100   # Bucket B 候选池大小

# Bucket B 评分权重 — 预测 rank + 因子广度 双主信号（最佳配置）
W_B_PREDICTED = 0.40       # 预测 T+1/T+2/T+3 Hunter rank（主信号）
W_B_TOP20 = 0.05           # 预测 top20 二值指标（辅助）
W_B_BREADTH = 0.20         # 因子广度（多因子共振 — 主信号）
W_B_LEADING = 0.20         # 领先事件（催化剂）
W_B_MOMENTUM_3D = 0.10     # 3日排名动量
W_B_HUNTER = 0.05          # Hunter rank

# 领先事件内部权重
W_GESTATION = 0.30     # 量价孕育
W_SETUP = 0.25         # 形态准备
W_TRANSITION = 0.30    # 状态转变
W_BREAKOUT = 0.15      # 突破事件

# 排名动量回看天数（交易日）
MOMENTUM_LOOKBACK_SHORT = 3   # 短期动量
MOMENTUM_LOOKBACK_LONG = 5    # 中期动量

SPECIES_ID = "SP_VANGUARD"
SPECIES_NAME = "先锋排名动量"
SOURCE = "vanguard"


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/vanguard.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.
    """
    global BUCKET_B_SIZE, BUCKET_B_POOL_SIZE
    global W_B_PREDICTED, W_B_BREADTH, W_B_LEADING
    global MOMENTUM_LOOKBACK_SHORT, MOMENTUM_LOOKBACK_LONG

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("vanguard")
        BUCKET_B_SIZE = params.get("bucket_b_size", BUCKET_B_SIZE)
        BUCKET_B_POOL_SIZE = params.get("bucket_b_pool_size", BUCKET_B_POOL_SIZE)
        W_B_PREDICTED = params.get("w_b_predicted", W_B_PREDICTED)
        W_B_BREADTH = params.get("w_b_breadth", W_B_BREADTH)
        W_B_LEADING = params.get("w_b_leading", W_B_LEADING)
        MOMENTUM_LOOKBACK_SHORT = params.get("momentum_lookback_short", MOMENTUM_LOOKBACK_SHORT)
        MOMENTUM_LOOKBACK_LONG = params.get("momentum_lookback_long", MOMENTUM_LOOKBACK_LONG)
        return params
    except Exception:
        return {
            "bucket_b_size": BUCKET_B_SIZE, "bucket_b_pool_size": BUCKET_B_POOL_SIZE,
            "w_b_predicted": W_B_PREDICTED, "w_b_breadth": W_B_BREADTH,
            "w_b_leading": W_B_LEADING,
            "momentum_lookback_short": MOMENTUM_LOOKBACK_SHORT,
            "momentum_lookback_long": MOMENTUM_LOOKBACK_LONG,
        }


# 模块加载时同步一次参数
load_params()


# ============================================================
# 数据加载
# ============================================================

def load_cs_with_events(date_key: str, lookback_days: int = 90) -> Optional[pl.DataFrame]:
    """加载 90 天 CS 数据 + 事件，返回完整的多日 DataFrame

    返回完整的多日 CS+事件数据，用于：
    1. 提取当天数据做 Hunter 排名
    2. 提取历史数据做排名动量计算（3日和5日）
    3. Transition/Cross/Breakout 事件需要 shift(1) 才能正确计算

    Args:
        date_key: 8位日期字符串，如 "20260626"
        lookback_days: 回看天数（自然日）

    Returns:
        cs_df: 90天 CS + 事件列的 DataFrame，或 None
    """
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    start_date = target_dt - timedelta(days=lookback_days)

    # 加载 CS 数据（按月份分区文件筛选）
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
            if p.startswith("month="):
                month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f)))
            except Exception:
                pass
    if not dfs:
        return None
    cs_df = pl.concat(dfs, how="diagonal_relaxed")
    del dfs
    gc.collect()
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= target_dt))

    if cs_df.is_empty():
        return None

    # 计算事件（需要多天CS数据才能让shift(1)生效）
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )

    # 合并事件到 CS
    cs_df = cs_df.join(event_wide, on=["symbol", "date"], how="left")

    return cs_df


# ============================================================
# Hunter 排名计算（与 v2 完全相同）
# ============================================================

def _compute_hunter_score_expr(cs_df: pl.DataFrame) -> pl.Expr:
    """计算 v2 的 Hunter 因子加权排名评分

    与 v2 完全相同的算法：
    score = sum(rank/len * |w|) / sum(|w|)
    """
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_df.columns}
    if not avail:
        return pl.lit(0.0)
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
        else:
            rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    return pl.sum_horizontal(rank_exprs) / sum(w_list)


def _compute_hunter_rank_for_day(cs_day: pl.DataFrame) -> pl.DataFrame:
    """计算单日的 Hunter 排名

    Returns:
        DataFrame: [symbol, hunter_rank]
        hunter_rank: 0~1, 1=最强（与 v2 的 avg_rank 完全相同）
    """
    if cs_day.is_empty():
        return pl.DataFrame()
    # hunter_score 已经是 0~1 的加权百分位排名（1=最强），直接作为 hunter_rank
    scored = cs_day.select([
        pl.col("symbol"),
        _compute_hunter_score_expr(cs_day).alias("hunter_rank"),
    ])
    return scored


# ============================================================
# 领先事件评分
# ============================================================

def _compute_weighted_event_score(cs_df: pl.DataFrame, event_weights: dict) -> pl.Expr:
    """计算事件加权得分: sum(event * weight) / sum(|weight|)"""
    available = {e: w for e, w in event_weights.items() if e in cs_df.columns}
    if not available:
        return pl.lit(0.0)
    score = pl.lit(0.0)
    for ev, w in available.items():
        score = score + pl.col(ev).fill_null(0.0) * w
    total_w = sum(abs(w) for w in available.values())
    return score / total_w


def _compute_leading_event_score(cs_df: pl.DataFrame) -> pl.Expr:
    """计算增强领先事件综合得分 (量价孕育 + 形态准备 + 状态转变 + 突破)"""
    gestation = _compute_weighted_event_score(cs_df, GESTATION_EVENTS)
    setup = _compute_weighted_event_score(cs_df, SETUP_EVENTS)
    transition = _compute_weighted_event_score(cs_df, TRANSITION_EVENTS)
    breakout = _compute_weighted_event_score(cs_df, BREAKOUT_EVENTS)
    return (gestation * W_GESTATION + setup * W_SETUP
            + transition * W_TRANSITION + breakout * W_BREAKOUT)


# ============================================================
# 排名动量计算
# ============================================================

def _compute_rank_momentum(hunter_today: pl.DataFrame, cs_df: pl.DataFrame,
                           target_dt: date_type, lookback: int) -> pl.DataFrame:
    """计算排名动量

    Args:
        hunter_today: 当天 Hunter 排名 [symbol, hunter_rank]
        cs_df: 多日 CS 数据
        target_dt: 目标日期
        lookback: 回看天数（交易日）

    Returns:
        DataFrame: [symbol, rank_momentum_Nd]
        rank_momentum: 0~1, 1=改善最大
    """
    all_dates = sorted(cs_df["date"].unique().to_list(), reverse=True)
    col_name = f"rank_momentum_{lookback}d"

    if len(all_dates) <= lookback:
        # 无足够历史数据，动量设为 0.5（中性）
        return hunter_today.select(["symbol"]).with_columns(
            pl.lit(0.5).alias(col_name)
        )

    past_date = all_dates[lookback]
    cs_past = cs_df.filter(pl.col("date") == past_date)
    if cs_past.is_empty():
        return hunter_today.select(["symbol"]).with_columns(
            pl.lit(0.5).alias(col_name)
        )

    hunter_past = _compute_hunter_rank_for_day(cs_past)
    merged = hunter_today.join(
        hunter_past.rename({"hunter_rank": "hunter_rank_past"}),
        on="symbol",
        how="left",
    )
    # 动量 = 当天排名 - 过去排名 (正数 = 排名上升)
    merged = merged.with_columns(
        (pl.col("hunter_rank") - pl.col("hunter_rank_past").fill_null(0.0)).alias("momentum_raw")
    )
    # 归一化到 0~1 (使用 rank，1=改善最大)
    merged = merged.with_columns(
        (pl.col("momentum_raw").rank(method="average").cast(pl.Float64) / pl.len()).alias(col_name)
    )
    return merged.select(["symbol", col_name])


# ============================================================
# 因子广度计算 — 多因子共振信号
# ============================================================

def _compute_factor_breadth(cs_df: pl.DataFrame, target_dt: date_type) -> pl.DataFrame:
    """计算因子广度 — 多少个 Hunter 因子同时改善（1 日广度）

    核心思想：当多个因子在当日同时上涨时，股票更可能出现突破性上涨。
    1 日广度捕获即时因子动量，对 T+1/T+2 突破预测最有效。
    线性外推只看加权 rank，无法捕获"多因子共振"信号。

    广度 = (改善的因子数 + 0.5 * 持平的因子数) / 总因子数
    高广度 = 多因子共振 → 突破概率高

    Returns:
        DataFrame: [symbol, factor_breadth]
        factor_breadth: 0~1, 1=全部因子改善
    """
    all_dates = sorted(cs_df["date"].unique().to_list(), reverse=True)
    col_name = "factor_breadth"

    if len(all_dates) < 2:
        return cs_df.filter(pl.col("date") == target_dt).select("symbol").with_columns(
            pl.lit(0.5).alias(col_name)
        )

    today_date = all_dates[0]
    yesterday_date = all_dates[1]

    cs_today = cs_df.filter(pl.col("date") == today_date)
    cs_yesterday = cs_df.filter(pl.col("date") == yesterday_date)

    if cs_today.is_empty() or cs_yesterday.is_empty():
        return cs_today.select("symbol").with_columns(pl.lit(0.5).alias(col_name))

    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_today.columns}
    if not avail:
        return cs_today.select("symbol").with_columns(pl.lit(0.5).alias(col_name))

    # 合并今天和昨天的因子值
    today_factors = cs_today.select(["symbol"] + list(avail.keys()))
    yesterday_factors = cs_yesterday.select(["symbol"] + list(avail.keys())).rename(
        {f: f"{f}_y" for f in avail.keys()}
    )
    merged = today_factors.join(yesterday_factors, on="symbol", how="left")

    # 计算每个因子是否改善 (today > yesterday)，权重大的因子改善贡献更大
    improve_exprs = []
    total_weight = sum(abs(w) for w in avail.values())
    for f, w in avail.items():
        abs_w = abs(w)
        # 改善 = 1, 持平 = 0.5, 下降 = 0，按因子权重加权
        improve = (
            (pl.col(f) > pl.col(f"{f}_y").fill_null(pl.col(f))).cast(pl.Float32) * abs_w
            + (pl.col(f) == pl.col(f"{f}_y").fill_null(pl.col(f))).cast(pl.Float32) * 0.5 * abs_w
        )
        improve_exprs.append(improve)

    merged = merged.with_columns(
        (pl.sum_horizontal(improve_exprs) / total_weight).alias(col_name)
    )

    return merged.select(["symbol", col_name])


# ============================================================
# 因子外推预测 — v2 T+1/T+2/T+3 选股模拟器
# ============================================================

def _compute_predicted_hunter_rank(cs_df: pl.DataFrame, target_dt: date_type,
                                    lookahead: int = 1) -> pl.DataFrame:
    """预测 T+lookahead 的 Hunter rank — 使用 1 日斜率外推（保留原始激进度）

    核心思想：v2 的 top20 基于 Hunter rank（因子加权排名）。
    如果能预测 T+1 的因子值，就能预测 T+1 的 Hunter rank，从而预测 v2 T+1 的选股。

    预测方法（线性外推）: factor_t+n = factor_today + n * (factor_today - factor_yesterday)
    T+2/T+3 用 1 日斜率更激进，能捕获短期突破

    Args:
        cs_df: 多日 CS 数据（含因子列）
        target_dt: 目标日期 (T+0)
        lookahead: 前看天数 (1=T+1, 2=T+2, 3=T+3)

    Returns:
        DataFrame: [symbol, predicted_hunter_rank_tN]
        predicted_hunter_rank_tN: 0~1, 1=最强
    """

    all_dates = sorted(cs_df["date"].unique().to_list(), reverse=True)
    col_name = f"predicted_hunter_rank_t{lookahead}"

    if len(all_dates) < 2:
        # 无足够历史数据，返回当天 Hunter rank
        cs_today = cs_df.filter(pl.col("date") == target_dt)
        return _compute_hunter_rank_for_day(cs_today).rename(
            {"hunter_rank": col_name}
        )

    today_date = all_dates[0]
    yesterday_date = all_dates[1]

    cs_today = cs_df.filter(pl.col("date") == today_date)
    cs_yesterday = cs_df.filter(pl.col("date") == yesterday_date)

    if cs_today.is_empty() or cs_yesterday.is_empty():
        return _compute_hunter_rank_for_day(cs_today).rename(
            {"hunter_rank": col_name}
        )

    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_today.columns}
    if not avail:
        return cs_today.select("symbol").with_columns(pl.lit(0.5).alias(col_name))

    # 合并今天和昨天的因子值
    today_factors = cs_today.select(["symbol"] + list(avail.keys()))
    yesterday_factors = cs_yesterday.select(["symbol"] + list(avail.keys())).rename(
        {f: f"{f}_y" for f in avail.keys()}
    )
    merged = today_factors.join(yesterday_factors, on="symbol", how="left")

    # 线性外推: factor_t+n = factor_today + n * (factor_today - factor_yesterday)
    for f in avail.keys():
        merged = merged.with_columns(
            (
                pl.col(f) + lookahead * (pl.col(f) - pl.col(f"{f}_y").fill_null(pl.col(f)))
            ).alias(f"{f}_pred")
        )

    # 计算预测因子值的 Hunter rank（与 v2 完全相同的算法）
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append(
                (1.0 - pl.col(f"{f}_pred").rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
            )
        else:
            rank_exprs.append(
                pl.col(f"{f}_pred").rank(method="average").cast(pl.Float64) / pl.len() * abs_w
            )

    merged = merged.with_columns(
        (pl.sum_horizontal(rank_exprs) / sum(w_list)).alias(col_name)
    )

    return merged.select(["symbol", col_name])


def _compute_max_predicted_rank(cs_df: pl.DataFrame, target_dt: date_type,
                                 max_lookahead: int = 3) -> pl.DataFrame:
    """计算 T+1/T+2/T+3 预测 Hunter rank 的最大值 + 预测 top20 指标

    新增: predicted_top20_score — 预测进入 v2 top20 的二值指标
    - T+1 进入 top20: 1.0 (最确定)
    - T+2 进入 top20: 0.7
    - T+3 进入 top20: 0.4
    - 从未进入: 0.0
    越早进入 top20, 分数越高（预测越确定）

    Returns:
        DataFrame: [symbol, max_predicted_rank, predicted_top20_score,
                    predicted_hunter_rank_t1, predicted_hunter_rank_t2, predicted_hunter_rank_t3]
    """
    cs_today = cs_df.filter(pl.col("date") == target_dt)
    if cs_today.is_empty():
        return pl.DataFrame()

    result = cs_today.select("symbol")

    for n in range(1, max_lookahead + 1):
        pred = _compute_predicted_hunter_rank(cs_df, target_dt, lookahead=n)
        result = result.join(pred, on="symbol", how="left")

    # 取最大值
    pred_cols = [f"predicted_hunter_rank_t{n}" for n in range(1, max_lookahead + 1)]
    result = result.with_columns(
        pl.max_horizontal(pred_cols).alias("max_predicted_rank")
    )

    # 计算预测 top20 二值指标 — 对每个 T+N, 预测 rank 最高的 20 只股票
    # 越早进入 top20, 分数越高（更确定），但 T+2/T+3 权重也保持较高（捕获远期突破）
    top20_score_exprs = []
    for n in range(1, max_lookahead + 1):
        col = f"predicted_hunter_rank_t{n}"
        # 使用 rank 找出 top20（descending=True: rank 1 = 最高）
        weight = {1: 1.0, 2: 0.85, 3: 0.70}.get(n, 0.70)
        top20_indicator = (
            pl.col(col).rank(method="ordinal", descending=True) <= 20
        ).cast(pl.Float32) * weight
        top20_score_exprs.append(top20_indicator)

    result = result.with_columns(
        pl.max_horizontal(top20_score_exprs).alias("predicted_top20_score")
    )

    # 填充 null
    result = result.with_columns(
        pl.col("max_predicted_rank").fill_null(0.0),
        pl.col("predicted_top20_score").fill_null(0.0),
    )
    for c in pred_cols:
        result = result.with_columns(pl.col(c).fill_null(0.0))

    return result


# ============================================================
# Vanguard 评分 — 双桶混合策略
# ============================================================

def compute_vanguard_score(cs_df: pl.DataFrame, date_key: str) -> Optional[pl.DataFrame]:
    """计算 Vanguard 评分 — 双桶混合策略 (v2 T+1 模拟器版)

    Bucket A (BUCKET_A_SIZE 只): 纯 Hunter 排名前 N
        - 与 v2 当天 top-N 高度重合 → 高覆盖率
        - v2 当天已选 → 无提前预测贡献
        - score = hunter_rank (范围 ~0.85-1.0)

    Bucket B (BUCKET_B_SIZE 只): 从 Hunter 排名 13~(12+POOL_SIZE) 的 near-miss 池中
        按「预测 T+1/T+2/T+3 Hunter rank」+ 领先事件 选股
        - 因子外推预测 v2 未来选股 → 直接预测提前预测
        - score = 加权得分 (范围 0-0.5，确保低于 Bucket A)

    Returns:
        DataFrame: [symbol, score, hunter_rank, rank_momentum_3d, rank_momentum_5d,
                    leading_events, max_predicted_rank, bucket]
        按 score 降序排列，共 BUCKET_A_SIZE + BUCKET_B_SIZE 只
    """
    if cs_df is None or cs_df.is_empty():
        return None

    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # 当天数据
    cs_today = cs_df.filter(pl.col("date") == target_dt)
    if cs_today.is_empty():
        return None

    # 1. 计算当天 Hunter 排名（全部股票）
    hunter_today = _compute_hunter_rank_for_day(cs_today)
    if hunter_today.is_empty():
        return None

    # 2. 计算双周期排名动量（全部股票）— 作为辅助信号
    momentum_3d = _compute_rank_momentum(hunter_today, cs_df, target_dt, MOMENTUM_LOOKBACK_SHORT)
    momentum_5d = _compute_rank_momentum(hunter_today, cs_df, target_dt, MOMENTUM_LOOKBACK_LONG)

    # 3. 计算领先事件得分（全部股票）
    leading_expr = _compute_leading_event_score(cs_today)
    leading_df = cs_today.select([
        pl.col("symbol"),
        leading_expr.alias("leading_events"),
    ])

    # 3b. 计算 T+1/T+2/T+3 预测 Hunter rank + 预测 top20 指标（主信号）— v2 选股模拟器
    predicted_ranks = _compute_max_predicted_rank(cs_df, target_dt, max_lookahead=3)

    # 3c. 计算因子广度（多因子共振信号）— T+2/T+3 突破预测
    factor_breadth = _compute_factor_breadth(cs_df, target_dt)

    # 4. 合并所有得分
    scored = hunter_today.join(momentum_3d, on="symbol", how="left")
    scored = scored.join(momentum_5d, on="symbol", how="left")
    scored = scored.join(leading_df, on="symbol", how="left")
    scored = scored.join(predicted_ranks, on="symbol", how="left")
    scored = scored.join(factor_breadth, on="symbol", how="left")
    scored = scored.with_columns(
        pl.col("rank_momentum_3d").fill_null(0.5),
        pl.col("rank_momentum_5d").fill_null(0.5),
        pl.col("leading_events").fill_null(0.0),
        pl.col("max_predicted_rank").fill_null(0.0),
        pl.col("predicted_top20_score").fill_null(0.0),
        pl.col("factor_breadth").fill_null(0.5),
    )

    # 5. Bucket A: 纯 Hunter 排名前 BUCKET_A_SIZE
    bucket_a = scored.sort("hunter_rank", descending=True).head(BUCKET_A_SIZE)
    bucket_a_symbols = bucket_a["symbol"].to_list()

    # Bucket A 的 score = hunter_rank (高分区，确保 rank 1-12)
    bucket_a = bucket_a.with_columns(
        pl.col("hunter_rank").alias("score"),
        pl.lit("A").alias("bucket"),
    )

    # 6. Bucket B: 从 Hunter 排名 13~(12+POOL_SIZE) 中选 (精确的 near-miss 池)
    bucket_b_pool = scored.sort("hunter_rank", descending=True).slice(
        BUCKET_A_SIZE, BUCKET_B_POOL_SIZE
    )
    # 排除 Bucket A 的股票（slice 已从 BUCKET_A_SIZE 开始，理论上不含 A，但保险起见过滤）
    bucket_b_candidates = bucket_b_pool.filter(
        ~pl.col("symbol").is_in(bucket_a_symbols)
    )

    if bucket_b_candidates.height >= BUCKET_B_SIZE:
        # Bucket B 评分: 预测 rank + 因子广度 + 领先事件 + 动量
        # max_predicted_rank: T+1/T+2/T+3 中最高的预测 rank (连续信号)
        # predicted_top20_score: 预测进入 v2 top20 的二值指标
        # factor_breadth: 多因子共振 (T+2/T+3 突破信号)
        bucket_b_candidates = bucket_b_candidates.with_columns(
            (
                pl.col("max_predicted_rank") * W_B_PREDICTED
                + pl.col("predicted_top20_score") * W_B_TOP20
                + pl.col("factor_breadth") * W_B_BREADTH
                + pl.col("leading_events") * W_B_LEADING
                + pl.col("rank_momentum_3d") * W_B_MOMENTUM_3D
                + pl.col("hunter_rank") * W_B_HUNTER
            ).alias("bucket_b_raw")
        )
        bucket_b = bucket_b_candidates.sort("bucket_b_raw", descending=True).head(BUCKET_B_SIZE)
    else:
        # 候选不足，直接使用全部候选
        bucket_b = bucket_b_candidates.with_columns(
            (
                pl.col("max_predicted_rank") * W_B_PREDICTED
                + pl.col("predicted_top20_score") * W_B_TOP20
                + pl.col("factor_breadth") * W_B_BREADTH
                + pl.col("leading_events") * W_B_LEADING
                + pl.col("rank_momentum_3d") * W_B_MOMENTUM_3D
                + pl.col("hunter_rank") * W_B_HUNTER
            ).alias("bucket_b_raw")
        )

    # Bucket B 的 score 缩放到 0-0.5 (确保低于 Bucket A 的 0.65-1.0)
    if bucket_b.height > 0:
        b_max = bucket_b["bucket_b_raw"].max()
        b_min = bucket_b["bucket_b_raw"].min()
        if b_max > b_min:
            bucket_b = bucket_b.with_columns(
                ((pl.col("bucket_b_raw") - b_min) / (b_max - b_min) * 0.45).alias("score")
            )
        else:
            bucket_b = bucket_b.with_columns(pl.lit(0.25).alias("score"))
        bucket_b = bucket_b.with_columns(pl.lit("B").alias("bucket"))
        bucket_b = bucket_b.drop("bucket_b_raw")

    # 7. 合并两个桶 (Bucket A 在前，Bucket B 在后)
    bucket_a = bucket_a.drop("bucket_b_raw") if "bucket_b_raw" in bucket_a.columns else bucket_a
    final = pl.concat([bucket_a, bucket_b], how="diagonal_relaxed")

    return final.sort("score", descending=True)


# ============================================================
# 预测入口
# ============================================================

def predict_vanguard(date_key: str, n: int = 20) -> Optional[pl.DataFrame]:
    """Vanguard 单日预测

    Args:
        date_key: 8位日期字符串
        n: 返回前N只（0=全部 = BUCKET_A_SIZE + BUCKET_B_SIZE）

    Returns:
        DataFrame: [symbol, name, score, rank, species_id, source,
                    hunter_rank, rank_momentum_3d, rank_momentum_5d, leading_events, bucket]
    """
    # 同步自动进化参数
    load_params()

    from engines.universe.symbol_name_map import SymbolNameMap
    from trainer.civilization.civilization_runtime import CivilizationRuntime

    # 加载多日 CS + 事件数据
    cs_df = load_cs_with_events(date_key)
    if cs_df is None:
        return None

    # 提取当天数据做 Universe 过滤
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    cs_today = cs_df.filter(pl.col("date") == target_dt)
    cs_today = CivilizationRuntime._filter_by_universe(cs_today, date_key)
    if cs_today.is_empty():
        return None

    # 排除垃圾股 (<3元) — 从 raw daily 加载 close 并过滤
    raw_daily_path = PathGuard.get_raw_path("daily", target_dt.year, target_dt.month)
    raw_file = raw_daily_path / "data.parquet"
    if raw_file.exists():
        close_lookup = pl.read_parquet(str(raw_file), columns=["symbol", "date", "close"])
        close_lookup = close_lookup.filter(pl.col("date") == target_dt).select(["symbol", "close"])
        cs_today = cs_today.join(close_lookup, on="symbol", how="left").filter(pl.col("close") > 3).drop("close")
    if cs_today.is_empty():
        return None

    # 用过滤后的 universe 重新过滤多日 CS 数据
    valid_symbols = set(cs_today["symbol"].to_list())
    cs_df_filtered = cs_df.filter(pl.col("symbol").is_in(valid_symbols))

    # 评分
    scored = compute_vanguard_score(cs_df_filtered, date_key)
    if scored is None or scored.is_empty():
        return None

    # 添加名称
    name_map = SymbolNameMap.get_name_map()
    scored = scored.with_columns(
        pl.col("symbol").map_elements(
            lambda s: name_map.get(s, ""), return_dtype=pl.Utf8
        ).alias("name")
    )

    # 添加 rank (基于 score 降序，Bucket A 在前，Bucket B 在后)
    scored = scored.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).alias("rank")
    )

    # 添加物种标识
    scored = scored.with_columns(
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    )

    # 选取列
    col_order = [
        "symbol", "name", "score", "rank", "species_id", "source",
        "hunter_rank", "rank_momentum_3d", "rank_momentum_5d", "leading_events",
        "max_predicted_rank", "predicted_top20_score", "factor_breadth", "bucket",
    ]
    avail_cols = [c for c in col_order if c in scored.columns]
    scored = scored.select(avail_cols)

    if n > 0:
        scored = scored.head(n)

    return scored
