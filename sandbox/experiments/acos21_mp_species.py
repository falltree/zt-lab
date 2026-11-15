"""ACOS 2.1 多周期增强版物种 — 日线+60min 多周期事件增强

在 ACOS 2.1 原 4 物种融合框架（HUNTER/BREAKOUT/REVERSAL/CITIZEN）基础上，
引入 Range V1.1 的多周期事件（日线+60min 因子轨迹状态事件）增强评分：

  - REVERSAL 物种：用 216 个反转类多周期事件（extreme_low/trend_dn 主导）加权增强
  - CITIZEN 物种：用 6 个量价类多周期事件（vol/mavol5/mavol35/lb）加权增强
  - HUNTER/BREAKOUT：保持原评分（多周期趋势/突破事件在震荡市 IC 为负，不增强）

市场环境动态权重保持原 v21-predict 逻辑：
  strong   → HUNTER 50% / BREAKOUT 25% / CITIZEN 15% / REVERSAL 10%
  neutral  → HUNTER 45% / CITIZEN 20% / BREAKOUT 15% / REVERSAL 20%
  weak     → HUNTER 30% / REVERSAL 30% / CITIZEN 25% / BREAKOUT 15%

多周期事件加权分融合方式：
  enhanced_score = original_norm × (1 - MP_WEIGHT) + mp_norm × MP_WEIGHT
  其中 MP_WEIGHT = 0.3（多周期事件贡献 30%）

输入数据：
  - CS 日线（33 因子）+ raw OHLCV（含 200 天 warmup）
  - CS min60（15:00 bar 作为日内 EOD 状态，仅 2022+ 可用）

输出格式（与 v21-predict 一致）：
  date, symbol, name, score, rank, regime, species_id, species_name,
  contributing_species, consecutive_days, total_days, is_new
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import polars as pl

# 复用 Range V1.1 的数据加载和事件生成
from sandbox.experiments.range_v11_species import (
    load_cs_and_ohlcv,
    compute_structural_features,
    compute_trajectory_features,
    compute_m60_trajectory,
    generate_mp_events,
    load_mp_events_meta,
    load_mp_ic_map,
    WARMUP_DAYS,
    FACTOR_COLS,
)
from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet"

SPECIES_ID = "CIV_ACOS21_MP"  # 文明 ID (ACOS 2.1-MP 文明)
SOURCE = "acos21_mp"

# ============== ACOS 2.1 物种配置（第三轮 IC 分析优化版，与 v21 同步）==============

HUNTER_WEIGHTS = {
    "ub": 1.5, "bb": 1.5, "band_width": 1.0,
    "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    # 第三轮 IC 分析新增: adtm/zl6 反向因子
    "adtm": -1.0, "zl6": -0.8,
}
BREAKOUT_EVENTS = {
    # === 正向事件 ===
    "bb_brk_0.5_up": 3.0, "bb_brk_0.8_up": 4.0,
    "rsi1_brk_70_up": 2.5, "k_brk_80_up": 2.5,
    "cci_brk_100_up": 2.5, "macd_brk_0_up": 2.0,
    "mavol5_x_mavol35_golden": 2.5, "vol_x_mavol5_golden": 2.0,
    "band_width_EXPANDING": 2.0, "band_width_SQUEEZE_to_EXPANDING": 3.0,
    "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
    "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
    # 第三轮新增正向组合事件
    "zl1_brk_0_up": 3.0, "j_EXTREME_HIGH": 1.5,
    "adx_MODERATE": 1.5, "adx_WEAK_to_MODERATE": 2.5,
    "rsi2_brk_50_up": 1.5, "j_brk_100_up": 2.0,
    "band_width_SQUEEZE": 2.0, "band_width_EXTREME": 1.5,
    "dif_brk_0_up": 2.0, "zl12_brk_0_up": 2.0,
    "adtm_BULLISH": 1.5, "adtm_RECOVERING": 1.0,
    "zl3_POSITIVE": 1.0, "zl6_POSITIVE": 1.0, "zl12_POSITIVE": 1.0,
    "k_NEUTRAL_to_OVERBOUGHT": 1.5, "bb_NEUTRAL_to_ABOVE": 1.0,
    "j_NEUTRAL_to_EXTREME_HIGH": 2.0, "adx_WEAK": 1.0,
    # === 第三轮反向过滤事件（负权重）===
    "adx_MODERATE_to_STRONG": -3.0, "adx_STRONG": -2.0,
    "j_brk_100_down": -2.0, "j_EXTREME_HIGH_to_NEUTRAL": -2.0,
    "mavol5_NEUTRAL": -2.0, "mavol35_NEUTRAL": -1.5,
    "adtm_EXHAUSTING": -1.5, "jzd_STRONG": -1.5,
    "rsi2_brk_80_up": -1.5, "rsi2_OVERBOUGHT_to_COLLAPSE": -1.5,
    "adtm_brk_0_up": -1.5, "adtm_RECOVERING_to_BULLISH": -1.5,
    "rsi2_BOUNCE_to_NEUTRAL": -1.5, "rsi2_NEUTRAL": -1.0,
    "rsi1_NEUTRAL": -1.0, "d_OVERBOUGHT": -1.0, "d_brk_80_up": -1.0,
    "d_NEUTRAL_to_OVERBOUGHT": -1.0,
    "band_width_EXPANDING_to_WIDE": -1.5, "band_width_NORMALIZING": -1.0,
    "k_x_d_golden": -1.0, "qd_x_sd_golden": -1.0,
    "jqd_NEUTRAL_to_STRONG": -1.0, "j_NEUTRAL": -1.0,
    "bb_NEUTRAL": -1.0, "rsi3_NEUTRAL": -0.5,
    "pdi_WEAKENING": -0.5, "adtm_brk_-0.5_up": -1.0,
    "adtm_BEARISH_to_RECOVERING": -1.0, "adtm_BEARISH": -0.5,
}
REVERSAL_EVENTS = {
    # === 移除已用但实际反向的事件（cci_OVERSOLD_to_NEUTRAL/rsi1_brk_20_up/k_brk_20_up/dif_NEGATIVE/dea_NEGATIVE）===
    "rsi1_brk_30_up": 2.0, "rsi2_brk_20_up": 2.0,
    "cci_brk_-100_up": 2.5, "cci_brk_0_up": 1.5,
    "bb_BELOW": 1.5,
    "bb_BELOW_to_NEUTRAL": 2.0, "dif_NEGATIVE_to_NEUTRAL": 1.5,
    "macd_NEGATIVE_to_NEUTRAL": 1.5,
    "d_OVERSOLD_to_NEUTRAL": 1.5,
    "mavol5_RISING": 1.0, "vol_x_mavol5_golden": 1.5,
    # 第三轮新增
    "mavol35_RISING": 1.5, "d_NEUTRAL": 1.5,
}
CITIZEN_WEIGHTS = {
    "vol": 1.5, "mavol5": 1.4, "mavol35": 1.2,
    "dif": 1.2, "macd": 1.2, "rsi1": 1.0, "k": 1.1, "cci": 1.0,
    "qd": 1.5, "sd": 1.3, "zd": 1.3,
    # 第三轮 IC 分析新增因子
    "jzd": 1.0, "zl12": -0.8,
    "d": 1.0, "rsi3": -0.8, "jqd": -0.8, "mdi": -0.8,
    "zl2": -0.6, "dea": -0.6,
}
MARKET_SPECIES_WEIGHTS = {
    "strong":   {"SP_HUNTER": 0.50, "SP_BREAKOUT": 0.25, "SP_CITIZEN": 0.15, "SP_REVERSAL": 0.10},
    "neutral":  {"SP_HUNTER": 0.45, "SP_CITIZEN": 0.20, "SP_BREAKOUT": 0.15, "SP_REVERSAL": 0.20},
    "weak":     {"SP_HUNTER": 0.30, "SP_REVERSAL": 0.30, "SP_CITIZEN": 0.25, "SP_BREAKOUT": 0.15},
}
SPECIES_NAMES = {
    "SP_HUNTER": "猎手因子", "SP_BREAKOUT": "突破先锋",
    "SP_REVERSAL": "反转猎手", "SP_CITIZEN": "量价公民",
}

# 多周期事件融合权重（mp_score 在物种评分中的占比）
MP_WEIGHT = 0.3

# 可调参数 (自动进化)
TOP_N_V2 = 20
HUNTER_STRONG_W = 0.50
REVERSAL_WEAK_W = 0.30

# ============== DXQR/ZLCC 状态信号配置 ==============
# 基于复盘分析: 2022-2026 ACOS21MP 选股的上涨组(>5%) vs 下跌组(<0%) 因子状态差异
# 信号加分值相对于 [0,1] 归一化的 fusion_score

# 日线信号 (前5日方向对比)
DXQR_ZLCC_LOOKBACK = 5

# 强正信号 (T+5 上涨率 > 35%, Δ基准 > +5%)
SIGNAL_STRONG_QD80_JQDUP_ZLFLIP = 0.12   # qd[80,100)+jqd↑+zl_d翻转 → 35.03%
SIGNAL_STRONG_SD50_QD90_JQDUP_ZLFLIP = 0.12  # sd[50,80)+qd<=90+jqd↑+zl_d翻转 → 32.91%

# 中等正信号 (T+5 上涨率 30~35%, Δ基准 +2~5%)
SIGNAL_MED_QD80_JQDUP = 0.06             # qd[80,100)+jqd↑ → 33.48%
SIGNAL_MED_QD80_JQDUP_ZLALLUP = 0.07     # qd[80,100)+jqd↑+zl_d全↑ → 32.48%
SIGNAL_MED_ZLFLIP = 0.05                 # zl_d排列翻转(单独) → 中等正信号

# 60分钟叠加正信号 (日线好状态 + 60分钟好状态)
SIGNAL_M60_OVERLAY_STRONG = 0.08         # 日线好+M:zl穿0/全↑ → +1.5~2%
SIGNAL_M60_OVERLAY_MED = 0.04            # 日线好+M:zl翻转 → 弱正信号

# 过滤信号 (T+5 上涨率 < 28%, Δ基准 < -1.5%)
SIGNAL_FILTER_ZL_DOWN = -0.06            # zl_d上升个数<=1 → 28.54%
SIGNAL_FILTER_M60_OVERHEAT = -0.05       # 60min qd&jqd↑(日内过热) → 25.80%


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/v2.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.
    """
    global MP_WEIGHT, TOP_N_V2, HUNTER_STRONG_W, REVERSAL_WEAK_W

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("v2")
        MP_WEIGHT = params.get("mp_weight", MP_WEIGHT)
        TOP_N_V2 = params.get("top_n", TOP_N_V2)
        HUNTER_STRONG_W = params.get("hunter_strong_w", HUNTER_STRONG_W)
        REVERSAL_WEAK_W = params.get("reversal_weak_w", REVERSAL_WEAK_W)
        # 更新 MARKET_SPECIES_WEIGHTS
        MARKET_SPECIES_WEIGHTS["strong"]["SP_HUNTER"] = HUNTER_STRONG_W
        MARKET_SPECIES_WEIGHTS["weak"]["SP_REVERSAL"] = REVERSAL_WEAK_W
        return params
    except Exception:
        return {
            "mp_weight": MP_WEIGHT, "top_n": TOP_N_V2,
            "hunter_strong_w": HUNTER_STRONG_W, "reversal_weak_w": REVERSAL_WEAK_W,
        }


# 模块加载时同步一次参数
load_params()

# ============== 多周期事件按物种语义分类 ==============

# 物种语义 → 相关因子集
HUNTER_MP_FACTORS = {"dif", "dea", "macd", "j", "cci", "adx", "pdi"}
BREAKOUT_MP_FACTORS = {"bb", "ub", "band_width", "k", "d"}
REVERSAL_MP_FACTORS = {"rsi1", "rsi2", "rsi3", "cci", "mdi", "adtm", "lb", "ub", "bb",
                       "mavol35", "mavol5", "dea", "pdi", "zd", "sd", "qd", "jsd", "jzd",
                       "jqd", "zl1", "zl2", "zl3", "zl6", "macd", "d", "j", "vol", "mb", "k", "adx"}
CITIZEN_MP_FACTORS = {"vol", "mavol5", "mavol35", "lb"}

# 状态 → 物种语义映射
HUNTER_MP_STATES = {"extreme_high", "trend_up", "break_up_p30"}
BREAKOUT_MP_STATES = {"break_up_p30", "extreme_high"}
REVERSAL_MP_STATES = {"extreme_low", "trend_dn", "trend_up", "extreme_high", "break_down_p70",
                      "break_up_p30", "dbl_bot", "d_low_m_rev", "dbl_brk_up", "dbl_brk_dn",
                      "dbl_top", "d_high_m_dec", "both_low", "both_recover", "both_high", "both_decline"}
CITIZEN_MP_STATES = {"extreme_low", "extreme_high", "trend_up", "trend_dn"}


def _classify_mp_event_to_species(factor: str, state: str, category: str) -> set:
    """将多周期事件按 ACOS 2.1 物种语义分类

    返回物种 ID 集合（可能多归属）
    """
    if not factor or not state:
        return set()

    # 解析组合事件的因子（cross_factor 类用 + 连接）
    factors = {f.strip() for f in factor.replace("|", "+").split("+") if f.strip()}
    # 解析组合事件的状态（cross_period 类用 + 或 | 连接）
    states = {s.strip() for s in state.replace("|", "+").split("+") if s.strip()}

    species_set = set()

    # REVERSAL: 反转因子 + 反转状态（最宽松，因为 Range V1.1 事件 97% 是反转类）
    if any(f in REVERSAL_MP_FACTORS for f in factors) and any(s in REVERSAL_MP_STATES for s in states):
        species_set.add("SP_REVERSAL")

    # CITIZEN: 量价因子 + 任意状态
    if any(f in CITIZEN_MP_FACTORS for f in factors) and any(s in CITIZEN_MP_STATES for s in states):
        species_set.add("SP_CITIZEN")

    # HUNTER: 动量因子 + 趋势状态
    if any(f in HUNTER_MP_FACTORS for f in factors) and any(s in HUNTER_MP_STATES for s in states):
        species_set.add("SP_HUNTER")

    # BREAKOUT: 突破因子 + 突破状态
    if any(f in BREAKOUT_MP_FACTORS for f in factors) and any(s in BREAKOUT_MP_STATES for s in states):
        species_set.add("SP_BREAKOUT")

    return species_set


def build_species_mp_ic_map() -> dict:
    """构建物种 → {event_name: ic} 映射

    基于 Range V1.1 的筛选事件元数据 + IC 映射，按物种语义分类
    """
    meta_df = load_mp_events_meta()
    ic_map = load_mp_ic_map()

    if meta_df.is_empty():
        return {}

    species_mp_map = {
        "SP_HUNTER": {},
        "SP_BREAKOUT": {},
        "SP_REVERSAL": {},
        "SP_CITIZEN": {},
    }

    for row in meta_df.iter_rows(named=True):
        event_name = row.get("event_name")
        factor = row.get("factor") or ""
        state = row.get("state") or ""
        category = row.get("category") or ""
        fused_ic = ic_map.get(event_name, 0.0)

        if fused_ic <= 0:
            continue  # 只保留正 IC 事件

        species_set = _classify_mp_event_to_species(factor, state, category)
        for sid in species_set:
            species_mp_map[sid][event_name] = fused_ic

    return species_mp_map


# ============== 评分函数（复制自 trainhub._predict_v21_single） ==============

def _score_factor_rank(data: pl.DataFrame, weights: dict):
    """因子加权百分位排名"""
    avail = {f: w for f, w in weights.items() if f in data.columns}
    if not avail:
        return None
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


def _score_event(data: pl.DataFrame, event_weights: dict, score_name: str):
    """事件加权评分"""
    avail = {ev: w for ev, w in event_weights.items() if ev in data.columns}
    if not avail:
        return None
    score_exprs = [(pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}") for ev, w in avail.items()]
    scored = data.with_columns(score_exprs)
    sc_cols = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias(score_name))
    return scored.select("symbol", pl.col(score_name))


def _compute_mp_score(mp_events_today: pl.DataFrame, species_mp_ic: dict) -> Optional[pl.DataFrame]:
    """计算多周期事件加权分

    mp_events_today: 当日触发的多周期事件 (date, code, event_name)
    species_mp_ic: {event_name: ic} 该物种的多周期事件 IC 映射

    返回: DataFrame(symbol, mp_score)
    """
    if not species_mp_ic or mp_events_today.is_empty():
        return None

    # 兼容 code/symbol 两种列名
    sym_col = "symbol" if "symbol" in mp_events_today.columns else "code"

    # 只保留该物种的多周期事件
    event_names = list(species_mp_ic.keys())
    triggered = mp_events_today.filter(pl.col("event_name").is_in(event_names))
    if triggered.is_empty():
        return None

    # 加权分 = Σ(event_ic) for each triggered event
    ic_lookup = species_mp_ic
    triggered = triggered.with_columns(
        pl.col("event_name").map_elements(
            lambda e: ic_lookup.get(e, 0.0), return_dtype=pl.Float64
        ).alias("ic")
    )
    score = triggered.group_by(sym_col).agg(pl.col("ic").sum().alias("mp_score"))
    score = score.rename({sym_col: "symbol"})
    return score


def _normalize_score(merged: pl.DataFrame, col: str, norm_col: str) -> pl.DataFrame:
    """min-max 归一化到 [0, 1]"""
    if col not in merged.columns:
        return merged.with_columns(pl.lit(0.5).alias(norm_col))
    min_v = merged.select(pl.col(col).min()).item() or 0
    max_v = merged.select(pl.col(col).max()).item() or 1
    if max_v > min_v:
        return merged.with_columns(((pl.col(col) - min_v) / (max_v - min_v)).alias(norm_col))
    return merged.with_columns(pl.lit(0.5).alias(norm_col))


# ============== DXQR/ZLCC 状态信号加分 ==============

_DXQR_SIGNAL_FACTORS = ["qd", "sd", "jqd", "jsd"]
_ZLCC_SIGNAL_FACTORS = ["zl1", "zl2", "zl3", "zl6", "zl12"]


def compute_dxqr_zlcc_signals(df: pl.DataFrame, target_dt: date) -> pl.DataFrame:
    """计算 DXQR/ZLCC 状态信号加分

    基于 2022-2026 复盘分析发现的上涨组 vs 下跌组因子状态差异:
      - 强正信号: qd[80,100)+jqd↑+zl_d排列翻转 → T+5 上涨率 35%
      - 中等正信号: qd[80,100)+jqd↑ → 33.48%
      - 过滤信号: zl_d上升个数<=1 → 28.54%
      - 60分钟叠加: 日线好+M:zl穿0/全↑ → 额外+1.5~2%

    Args:
        df: 含 warmup 历史的 CS+OHLCV+m60 DataFrame
        target_dt: 目标日期

    Returns:
        DataFrame [symbol, dxqr_zlcc_boost, signal_type]
        boost 值范围 [-0.11, +0.20], 叠加到 fusion_score
    """
    if df.is_empty():
        return pl.DataFrame({"symbol": [], "dxqr_zlcc_boost": [], "signal_type": []})

    # 确保按 symbol+date 排序
    df_sorted = df.sort(["symbol", "date"])

    # === 1. 计算日线 DXQR 前N日方向 ===
    lookback = DXQR_ZLCC_LOOKBACK
    for f in _DXQR_SIGNAL_FACTORS + _ZLCC_SIGNAL_FACTORS:
        if f in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(f).shift(lookback).over("symbol").alias(f"_prev_{f}")
            )

    # 过滤到目标日
    day_data = df_sorted.filter(pl.col("date") == target_dt)
    if day_data.is_empty():
        return pl.DataFrame({"symbol": [], "dxqr_zlcc_boost": [], "signal_type": []})

    # DXQR 方向 (阈值 0.5)
    for f in _DXQR_SIGNAL_FACTORS:
        if f"_prev_{f}" in day_data.columns:
            diff = pl.col(f) - pl.col(f"_prev_{f}")
            day_data = day_data.with_columns(
                pl.when(diff > 0.5).then(1)
                .when(diff < -0.5).then(-1)
                .otherwise(0)
                .alias(f"{f}_d_dir")
            )
        else:
            day_data = day_data.with_columns(pl.lit(0).alias(f"{f}_d_dir"))

    # ZLCC 方向 (阈值 0.02)
    for f in _ZLCC_SIGNAL_FACTORS:
        if f"_prev_{f}" in day_data.columns:
            diff = pl.col(f) - pl.col(f"_prev_{f}")
            day_data = day_data.with_columns(
                pl.when(diff > 0.02).then(1)
                .when(diff < -0.02).then(-1)
                .otherwise(0)
                .alias(f"{f}_d_dir")
            )
        else:
            day_data = day_data.with_columns(pl.lit(0).alias(f"{f}_d_dir"))

    # === 2. ZLCC 排列状态 ===
    # 排列翻转 (前日非多头, 今日多头: zl1>zl2>zl3)
    has_prev_zl = all(f"_prev_{f}" in day_data.columns for f in ["zl1", "zl2", "zl3"])
    if has_prev_zl:
        day_data = day_data.with_columns(
            (
                ((pl.col("_prev_zl1") <= pl.col("_prev_zl2")) |
                 (pl.col("_prev_zl2") <= pl.col("_prev_zl3"))) &
                (pl.col("zl1") > pl.col("zl2")) &
                (pl.col("zl2") > pl.col("zl3"))
            ).alias("zl_d_align_flip_bull")
        )
    else:
        day_data = day_data.with_columns(pl.lit(False).alias("zl_d_align_flip_bull"))

    # ZLCC 上升个数
    zl_dir_cols = [f"{f}_d_dir" for f in _ZLCC_SIGNAL_FACTORS]
    day_data = day_data.with_columns(
        pl.sum_horizontal([pl.col(c) > 0 for c in zl_dir_cols]).alias("zl_d_up_count")
    )
    day_data = day_data.with_columns(
        (pl.col("zl_d_up_count") == 5).alias("zl_d_all_up")
    )

    # === 3. 60分钟 ZLCC 状态 (m60_ 前缀, EOD 15:00 bar) ===
    m60_zl_cols = [f"m60_{f}" for f in _ZLCC_SIGNAL_FACTORS]
    has_m60 = all(c in day_data.columns for c in m60_zl_cols)

    if has_m60:
        # 60分钟 ZLCC 多头排列 (zl1>zl2>zl3)
        day_data = day_data.with_columns(
            ((pl.col("m60_zl1") > pl.col("m60_zl2")) &
             (pl.col("m60_zl2") > pl.col("m60_zl3"))).alias("zl_m60_bullish_align")
        )
        # 60分钟 zl 穿0: 前日 m60_zl < 0, 今日 m60_zl >= 0
        # 需要前日 m60 值
        # 由于 df_sorted 已 shift, 用 _prev_m60_zl1 等不可用 (m60_ 前缀未 shift)
        # 简化: 只看今日 m60_zl 是否接近0或为正 (弱信号)
        day_data = day_data.with_columns(
            ((pl.col("m60_zl1") >= 0) & (pl.col("m60_zl1") < 0.1)).alias("zl_m60_near_zero_up")
        )
        # 60分钟 qd/jqd 方向 (m60_qd vs m60_qd 前日)
        # 简化: 用 m60_qd > 0 且 m60_jqd > 0 作为日内强势
        if "m60_qd" in day_data.columns and "m60_jqd" in day_data.columns:
            day_data = day_data.with_columns(
                ((pl.col("m60_qd") > 80) & (pl.col("m60_jqd") > 80)).alias("m60_qd_jqd_overheat")
            )
        else:
            day_data = day_data.with_columns(pl.lit(False).alias("m60_qd_jqd_overheat"))
    else:
        day_data = day_data.with_columns(
            pl.lit(False).alias("zl_m60_bullish_align"),
            pl.lit(False).alias("zl_m60_near_zero_up"),
            pl.lit(False).alias("m60_qd_jqd_overheat"),
        )

    # === 4. 计算综合加分 ===
    # 从强到弱依次判断, 取第一个匹配的信号
    boost_expr = (
        pl.when(
            # 强正信号1: qd[80,100) + jqd↑ + zl_d翻转
            (pl.col("qd") >= 80) & (pl.col("qd") < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_STRONG_QD80_JQDUP_ZLFLIP))
        .when(
            # 强正信号2: sd[50,80) + qd<=90 + jqd↑ + zl_d翻转
            (pl.col("sd") >= 50) & (pl.col("sd") < 80) & (pl.col("qd") <= 90) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_STRONG_SD50_QD90_JQDUP_ZLFLIP))
        .when(
            # 中等正信号1: qd[80,100) + jqd↑ + zl_d全↑ + M叠加
            (pl.col("qd") >= 80) & (pl.col("qd") < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_all_up") &
            (pl.col("zl_m60_bullish_align") | pl.col("zl_m60_near_zero_up"))
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP_ZLALLUP + SIGNAL_M60_OVERLAY_STRONG))
        .when(
            # 中等正信号2: qd[80,100) + jqd↑ + zl_d全↑
            (pl.col("qd") >= 80) & (pl.col("qd") < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_all_up")
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP_ZLALLUP))
        .when(
            # 中等正信号3: qd[80,100) + jqd↑ + M叠加(zl_m60穿0/多头)
            (pl.col("qd") >= 80) & (pl.col("qd") < 100) &
            (pl.col("jqd_d_dir") == 1) &
            (pl.col("zl_m60_bullish_align") | pl.col("zl_m60_near_zero_up"))
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP + SIGNAL_M60_OVERLAY_STRONG))
        .when(
            # 中等正信号4: qd[80,100) + jqd↑
            (pl.col("qd") >= 80) & (pl.col("qd") < 100) & (pl.col("jqd_d_dir") == 1)
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP))
        .when(
            # 中等正信号5: sd[50,80) + qd<=90 + jqd↑ + zl_d翻转
            (pl.col("sd") >= 50) & (pl.col("sd") < 80) & (pl.col("qd") <= 90) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_MED_ZLFLIP))
        .when(
            # 过滤信号1: 60min qd&jqd过热 (日内过热, 次日回调)
            pl.col("m60_qd_jqd_overheat")
        ).then(pl.lit(SIGNAL_FILTER_M60_OVERHEAT))
        .when(
            # 过滤信号2: ZLCC 上升个数<=1 (弱动能)
            (pl.col("zl_d_up_count") <= 1)
        ).then(pl.lit(SIGNAL_FILTER_ZL_DOWN))
        .otherwise(pl.lit(0.0))
        .alias("dxqr_zlcc_boost")
    )
    day_data = day_data.with_columns(boost_expr)

    # 信号类型标签 (用于输出报告)
    signal_type_expr = (
        pl.when(pl.col("dxqr_zlcc_boost") >= 0.10).then(pl.lit("strong"))
        .when(pl.col("dxqr_zlcc_boost") > 0.0).then(pl.lit("medium"))
        .when(pl.col("dxqr_zlcc_boost") < 0.0).then(pl.lit("filter"))
        .otherwise(pl.lit("none"))
        .alias("signal_type")
    )
    day_data = day_data.with_columns(signal_type_expr)

    return day_data.select(["symbol", "dxqr_zlcc_boost", "signal_type"])


# ============== 单日预测 ==============

def predict_acos21_mp(date_key: str, n: int = 20,
                      preloaded_df: Optional[pl.DataFrame] = None,
                      preloaded_events: Optional[pl.DataFrame] = None,
                      preloaded_mp: Optional[pl.DataFrame] = None,
                      species_mp_ic_override: Optional[dict] = None,
                      mp_weight_override: Optional[float] = None) -> Optional[pl.DataFrame]:
    """ACOS 2.1 多周期增强版单日预测

    Args:
        date_key: 8位日期字符串 (如 "20260702")
        n: 返回前N只 (默认20, 自动进化可调)
        preloaded_df: 预加载的 CS+OHLCV+m60 DataFrame (含 warmup), 避免重复加载
        preloaded_events: 预加载的 EnhancedEventEngine 事件 wide 表
        preloaded_mp: 预加载的多周期事件长表
        species_mp_ic_override: 外部传入的 species_mp_ic map (用于 walkforward),
                                格式: {"SP_REVERSAL": {event_name: ic}, "SP_CITIZEN": {...}}
                                若为 None 则用全样本 build_species_mp_ic_map()
        mp_weight_override: 外部传入的 MP_WEIGHT (用于 walkforward v2 动态权重),
                            若为 None 则用模块常量 MP_WEIGHT=0.3,
                            若为 0.0 则跳过 MP 增强 (低质量降级)

    Returns:
        DataFrame [date, symbol, name, score, rank, regime, species_id, ...]
    """
    # 同步自动进化参数
    load_params()
    # 使用自动进化的 top_n (若 n 未显式指定)
    if n == 20:
        n = TOP_N_V2
    # 动态 MP_WEIGHT: v2 walkforward 可传入自适应权重
    local_mp_weight = MP_WEIGHT if mp_weight_override is None else mp_weight_override
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # === 1. 加载数据 (CS 日线 + OHLCV + m60) ===
    if preloaded_df is not None:
        df = preloaded_df
    else:
        df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
        if df.is_empty():
            return None
        df = compute_structural_features(df)
        df = compute_trajectory_features(df)
        df = compute_m60_trajectory(df)

    if df.is_empty():
        return None

    # === 2. 计算特征 + 生成事件 ===
    if preloaded_events is not None:
        event_wide = preloaded_events
    else:
        # 原生日线事件 (EnhancedEventEngine)
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        event_wide = EnhancedEventEngine.compute_events(df)

    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )

    # 多周期事件 (Range V1.1 generate_mp_events)
    if preloaded_mp is not None:
        mp_events = preloaded_mp
    else:
        mp_events = generate_mp_events(df)

    # 过滤到 target date
    day_cs = df.filter(pl.col("date") == target_dt)
    # 排除垃圾股 (<3元)
    day_cs = day_cs.filter(pl.col("close") > 3)
    day_ev = event_wide.filter(pl.col("date") == target_dt)
    if not mp_events.is_empty():
        mp_events_today = mp_events.filter(pl.col("date") == target_dt)
    else:
        mp_events_today = pl.DataFrame()

    if day_cs.is_empty():
        return None

    # === 3. 市场环境 (用 df 中已有的历史 close 计算, 无需重新加载) ===
    # df 包含 WARMUP_DAYS (200天) 历史, 足以计算 advance_pct_5d
    mkt = (
        df.sort(["symbol", "date"])
        .select("symbol", "date", "close")
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([(pl.col("daily_ret") > 0).sum().alias("advancing"), pl.len().alias("total")])
        .with_columns((pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d"))
        .sort("date")
        .with_columns(
            pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
             .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
             .otherwise(pl.lit("neutral")).alias("market_env")
        )
    )
    target_mkt = mkt.filter(pl.col("date") == target_dt)
    if target_mkt.is_empty():
        env, adv = "neutral", 50.0
    else:
        env = target_mkt["market_env"][0]
        adv = target_mkt["advance_pct_5d"][0] or 50.0
    del mkt

    species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])

    # === 4. 各物种独立评分 ===
    species_scores = {}

    # HUNTER: 因子排名 (不增强)
    hunter_expr = _score_factor_rank(day_cs, HUNTER_WEIGHTS)
    if hunter_expr is not None:
        species_scores["SP_HUNTER"] = day_cs.select("symbol", hunter_expr.alias("score"))

    # BREAKOUT: 事件评分 (不增强)
    breakout_df = _score_event(day_ev, BREAKOUT_EVENTS, "score")
    if breakout_df is not None:
        species_scores["SP_BREAKOUT"] = breakout_df

    # REVERSAL: 事件评分 + 多周期事件加权分
    reversal_df = _score_event(day_ev, REVERSAL_EVENTS, "score")
    if reversal_df is not None:
        species_scores["SP_REVERSAL"] = reversal_df

    # CITIZEN: 因子排名 + 多周期事件加权分
    citizen_expr = _score_factor_rank(day_cs, CITIZEN_WEIGHTS)
    if citizen_expr is not None:
        species_scores["SP_CITIZEN"] = day_cs.select("symbol", citizen_expr.alias("score"))

    if not species_scores:
        return None

    # === 5. 多周期事件增强 REVERSAL 和 CITIZEN ===
    if species_mp_ic_override is not None:
        species_mp_ic = species_mp_ic_override
    else:
        species_mp_ic = build_species_mp_ic_map()

    # MP 增强开关: mp_weight=0 时跳过 (低质量降级)
    mp_enabled = local_mp_weight > 0.0

    # REVERSAL 增强
    if mp_enabled and "SP_REVERSAL" in species_scores and not mp_events_today.is_empty():
        mp_score_df = _compute_mp_score(mp_events_today, species_mp_ic.get("SP_REVERSAL", {}))
        if mp_score_df is not None and not mp_score_df.is_empty():
            # 合并: original_score + mp_score
            rev = species_scores["SP_REVERSAL"].join(mp_score_df, on="symbol", how="left")
            rev = rev.with_columns(pl.col("mp_score").fill_null(0.0))
            # 增强分 = original × (1 - mp_weight) + mp_score_normalized × mp_weight
            # 先归一化 mp_score 到 [0,1]
            mp_min = rev.select(pl.col("mp_score").min()).item() or 0
            mp_max = rev.select(pl.col("mp_score").max()).item() or 1
            if mp_max > mp_min:
                rev = rev.with_columns(((pl.col("mp_score") - mp_min) / (mp_max - mp_min)).alias("mp_norm"))
            else:
                rev = rev.with_columns(pl.lit(0.5).alias("mp_norm"))
            # 归一化 original score 到 [0,1]
            orig_min = rev.select(pl.col("score").min()).item() or 0
            orig_max = rev.select(pl.col("score").max()).item() or 1
            if orig_max > orig_min:
                rev = rev.with_columns(((pl.col("score") - orig_min) / (orig_max - orig_min)).alias("orig_norm"))
            else:
                rev = rev.with_columns(pl.lit(0.5).alias("orig_norm"))
            # 融合
            rev = rev.with_columns(
                (pl.col("orig_norm") * (1 - local_mp_weight) + pl.col("mp_norm") * local_mp_weight).alias("score")
            )
            species_scores["SP_REVERSAL"] = rev.select("symbol", "score")

    # CITIZEN 增强
    if mp_enabled and "SP_CITIZEN" in species_scores and not mp_events_today.is_empty():
        mp_score_df = _compute_mp_score(mp_events_today, species_mp_ic.get("SP_CITIZEN", {}))
        if mp_score_df is not None and not mp_score_df.is_empty():
            cit = species_scores["SP_CITIZEN"].join(mp_score_df, on="symbol", how="left")
            cit = cit.with_columns(pl.col("mp_score").fill_null(0.0))
            mp_min = cit.select(pl.col("mp_score").min()).item() or 0
            mp_max = cit.select(pl.col("mp_score").max()).item() or 1
            if mp_max > mp_min:
                cit = cit.with_columns(((pl.col("mp_score") - mp_min) / (mp_max - mp_min)).alias("mp_norm"))
            else:
                cit = cit.with_columns(pl.lit(0.5).alias("mp_norm"))
            orig_min = cit.select(pl.col("score").min()).item() or 0
            orig_max = cit.select(pl.col("score").max()).item() or 1
            if orig_max > orig_min:
                cit = cit.with_columns(((pl.col("score") - orig_min) / (orig_max - orig_min)).alias("orig_norm"))
            else:
                cit = cit.with_columns(pl.lit(0.5).alias("orig_norm"))
            cit = cit.with_columns(
                (pl.col("orig_norm") * (1 - local_mp_weight) + pl.col("mp_norm") * local_mp_weight).alias("score")
            )
            species_scores["SP_CITIZEN"] = cit.select("symbol", "score")

    # === 6. 归一化 + 市场环境权重融合 ===
    merged = day_cs.select("symbol")
    for sid, sdf in species_scores.items():
        merged = merged.join(sdf.rename({"score": f"{sid}_score"}), on="symbol", how="left")

    norm_cols = {}
    for sid in species_scores:
        col = f"{sid}_score"
        norm_col = f"{sid}_norm"
        norm_cols[sid] = norm_col
        merged = _normalize_score(merged, col, norm_col)

    fusion_parts = []
    for sid, weight in species_weights.items():
        norm_col = norm_cols.get(sid)
        if norm_col and norm_col in merged.columns:
            fusion_parts.append(pl.col(norm_col).fill_null(0.0) * weight)

    if fusion_parts:
        merged = merged.with_columns(pl.sum_horizontal(fusion_parts).alias("fusion_score"))
    else:
        first_col = f"{list(species_scores.keys())[0]}_score"
        merged = merged.with_columns(pl.col(first_col).alias("fusion_score"))

    # === 6.5 DXQR/ZLCC 状态信号加分 ===
    # 基于复盘分析: 上涨组 vs 下跌组在 DXQR/ZLCC 状态变化上的差异
    signal_df = compute_dxqr_zlcc_signals(df, target_dt)
    if not signal_df.is_empty():
        merged = merged.join(signal_df, on="symbol", how="left")
        merged = merged.with_columns(
            pl.col("dxqr_zlcc_boost").fill_null(0.0).alias("dxqr_zlcc_boost"),
            pl.col("signal_type").fill_null("none").alias("signal_type"),
        )
        # 叠加 boost 到 fusion_score
        merged = merged.with_columns(
            (pl.col("fusion_score") + pl.col("dxqr_zlcc_boost")).alias("fusion_score")
        )
    else:
        merged = merged.with_columns(
            pl.lit(0.0).alias("dxqr_zlcc_boost"),
            pl.lit("none").alias("signal_type"),
        )

    # === 7. Top20 + 主导物种 ===
    top20 = merged.sort("fusion_score", descending=True).head(n)
    symbols = top20["symbol"].to_list()
    scores = top20["fusion_score"].to_list()

    dominant_species = []
    for sym in symbols:
        best_sid = None
        best_norm = -1.0
        for sid in species_scores:
            norm_col = norm_cols.get(sid)
            if norm_col and norm_col in top20.columns:
                val = top20.filter(pl.col("symbol") == sym).select(pl.col(norm_col)).item()
                if (val or 0.0) > best_norm:
                    best_norm = val or 0.0
                    best_sid = sid
        dominant_species.append(best_sid or "SP_HUNTER")

    # === 8. 格式化输出 ===
    name_map = SymbolNameMap.get_name_map()
    names = [name_map.get(s, "") for s in symbols]

    # 从 top20 提取信号信息
    signal_types = top20["signal_type"].to_list() if "signal_type" in top20.columns else ["none"] * len(symbols)
    signal_boosts = top20["dxqr_zlcc_boost"].to_list() if "dxqr_zlcc_boost" in top20.columns else [0.0] * len(symbols)

    result = pl.DataFrame({
        "date": [target_dt] * len(symbols),
        "symbol": symbols,
        "name": names,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": [env] * len(symbols),
        "species_id": [SPECIES_ID] * len(symbols),
        "species_name": ["ACOS2.1-MP"] * len(symbols),
        "contributing_species": dominant_species,
        "signal_type": signal_types,
        "dxqr_zlcc_boost": signal_boosts,
        # 占位值 — 由 add_listing_days 在 predict/replay 命令中统一计算
        "is_new": [False] * len(symbols),
        "consecutive_days": [0] * len(symbols),
        "total_days": [0] * len(symbols),
    })

    return result


# ============== 全量 Replay ==============

def replay_acos21_mp(start_date: str = "2025-01-01",
                     end_date: str = "2026-07-03",
                     chunk_months: int = 3) -> pl.DataFrame:
    """ACOS 2.1 多周期增强版全量 Replay

    Args:
        start_date: 起始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        chunk_months: 按月分块处理（控制内存）

    Returns:
        全量 Top20 DataFrame
    """
    from datetime import date as date_type

    start_dt = date_type.fromisoformat(start_date)
    end_dt = date_type.fromisoformat(end_date)

    # 按月分块
    chunks = []
    cur_start = start_dt
    while cur_start <= end_dt:
        cur_year, cur_month = cur_start.year, cur_start.month
        if cur_month + chunk_months > 12:
            cur_end = date_type(cur_year, 12, 31)
        else:
            cur_end = date_type(cur_year, cur_month + chunk_months - 1, 1)
            # 取月末
            if cur_end.month == 12:
                cur_end = date_type(cur_end.year, 12, 31)
            else:
                cur_end = date_type(cur_end.year, cur_end.month + 1, 1) - timedelta(days=1)
        if cur_end > end_dt:
            cur_end = end_dt
        chunks.append((cur_start, cur_end))
        cur_start = cur_end + timedelta(days=1)

    print(f"[ACOS21-MP Replay] {start_date} ~ {end_date}, {len(chunks)} chunks")

    # 预加载多周期事件 IC 映射 (一次)
    species_mp_ic = build_species_mp_ic_map()
    print(f"[MP IC Map] REVERSAL={len(species_mp_ic.get('SP_REVERSAL', {}))} "
          f"CITIZEN={len(species_mp_ic.get('SP_CITIZEN', {}))} "
          f"HUNTER={len(species_mp_ic.get('SP_HUNTER', {}))} "
          f"BREAKOUT={len(species_mp_ic.get('SP_BREAKOUT', {}))}")

    all_results = []
    for i, (cs, ce) in enumerate(chunks, 1):
        print(f"\n[Chunk {i}/{len(chunks)}] {cs} ~ {ce}")

        # 加载该 chunk 的所有交易日
        from sandbox.experiments.range_v11_species import _list_parquet_files, CS_DAILY_DIR
        cs_files = _list_parquet_files(cs, ce, CS_DAILY_DIR)
        if not cs_files:
            print(f"  无 CS 数据文件, 跳过")
            continue

        # 获取所有交易日
        trading_days = set()
        for f in cs_files:
            try:
                df_d = pl.read_parquet(f, columns=["date"])
                for d in df_d["date"].unique().to_list():
                    if cs <= d <= ce:
                        trading_days.add(d)
            except Exception:
                continue

        trading_days = sorted(trading_days)
        print(f"  {len(trading_days)} 个交易日")

        # === 预加载该 chunk 数据 (含 warmup) ===
        # 用 chunk 起始日作为 target, 加载 warmup 天的历史
        chunk_load_start = cs  # load_cs_and_ohlcv 内部会减去 warmup
        print(f"  预加载数据 {chunk_load_start} ~ {ce} (warmup {WARMUP_DAYS}天)...")

        chunk_df = load_cs_and_ohlcv(chunk_load_start, ce, WARMUP_DAYS)
        if chunk_df.is_empty():
            print(f"  数据为空, 跳过")
            continue

        # 计算特征 + 事件 (一次)
        print(f"  计算结构/轨迹特征...")
        chunk_df = compute_structural_features(chunk_df)
        chunk_df = compute_trajectory_features(chunk_df)
        chunk_df = compute_m60_trajectory(chunk_df)

        print(f"  计算原生日线事件 (EnhancedEventEngine)...")
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        chunk_events = EnhancedEventEngine.compute_events(chunk_df)
        if "code" in chunk_events.columns and "symbol" not in chunk_events.columns:
            chunk_events = chunk_events.rename({"code": "symbol"})

        print(f"  计算多周期事件 (generate_mp_events)...")
        chunk_mp = generate_mp_events(chunk_df)
        print(f"  多周期事件: {len(chunk_mp)} 行")

        # 逐日预测 (使用预加载数据)
        for j, td in enumerate(trading_days, 1):
            date_key = td.strftime("%Y%m%d")
            try:
                result = predict_acos21_mp(
                    date_key, n=20,
                    preloaded_df=chunk_df,
                    preloaded_events=chunk_events,
                    preloaded_mp=chunk_mp,
                )
                if result is not None and not result.is_empty():
                    all_results.append(result)
                    if j % 20 == 0 or j == len(trading_days):
                        print(f"  [{j}/{len(trading_days)}] {date_key}: {len(result)} 行")
            except Exception as e:
                print(f"  [{j}/{len(trading_days)}] {date_key} 错误: {e}")
                continue

        # 释放 chunk 数据
        del chunk_df, chunk_events, chunk_mp
        gc.collect()

    if not all_results:
        print("\n[Replay] 无结果")
        return pl.DataFrame()

    final = pl.concat(all_results, how="diagonal_relaxed")
    print(f"\n[Replay 完成] 总行数: {len(final)}, 交易日数: {final['date'].n_unique()}")

    # 保存 (增量合并: 仅替换本次 replay 日期段, 保留其余历史数据)
    from sandbox.experiments.top20_store import merge_replay_result
    final = merge_replay_result(OUTPUT_PATH, final)
    final.write_parquet(str(OUTPUT_PATH))
    print(f"[Replay 保存] {OUTPUT_PATH} ({len(final)} 行, {final['date'].n_unique()} 交易日)")

    return final


if __name__ == "__main__":
    # 单日测试
    print("=== 单日测试 2026-07-03 ===")
    result = predict_acos21_mp("20260703", n=20)
    if result is not None:
        print(f"行数: {len(result)}")
        print(result.select(["symbol", "name", "rank", "score", "regime", "contributing_species"]))
    else:
        print("无结果")
