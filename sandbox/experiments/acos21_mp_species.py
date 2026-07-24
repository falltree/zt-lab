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

SPECIES_ID = "SP_ACOS21_MP"
SOURCE = "acos21_mp"

# ============== ACOS 2.1 物种配置（复制自 trainhub._predict_v21_single） ==============

HUNTER_WEIGHTS = {
    "ub": 1.5, "bb": 1.5, "band_width": 1.0,
    "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
}
BREAKOUT_EVENTS = {
    "bb_brk_0.5_up": 3.0, "bb_brk_0.8_up": 4.0,
    "rsi1_brk_70_up": 2.5, "k_brk_80_up": 2.5,
    "cci_brk_100_up": 2.5, "macd_brk_0_up": 2.0,
    "mavol5_x_mavol35_golden": 2.5, "vol_x_mavol5_golden": 2.0,
    "band_width_EXPANDING": 2.0, "band_width_SQUEEZE_to_EXPANDING": 3.0,
    "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
    "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
}
REVERSAL_EVENTS = {
    "rsi1_brk_20_up": 2.5, "rsi1_brk_30_up": 2.0,
    "rsi2_brk_20_up": 2.0, "k_brk_20_up": 2.0,
    "cci_brk_-100_up": 2.5, "cci_brk_0_up": 1.5,
    "bb_BELOW": 1.5, "dif_NEGATIVE": 1.0, "dea_NEGATIVE": 1.0,
    "bb_BELOW_to_NEUTRAL": 2.0, "dif_NEGATIVE_to_NEUTRAL": 1.5,
    "macd_NEGATIVE_to_NEUTRAL": 1.5,
    "cci_OVERSOLD_to_NEUTRAL": 2.0, "d_OVERSOLD_to_NEUTRAL": 1.5,
    "mavol5_RISING": 1.0, "vol_x_mavol5_golden": 1.5,
}
CITIZEN_WEIGHTS = {
    "vol": 1.5, "mavol5": 1.4, "mavol35": 1.2,
    "dif": 1.2, "macd": 1.2, "rsi1": 1.0, "k": 1.1, "cci": 1.0,
    "qd": 1.5, "sd": 1.3, "zd": 1.3,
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
        n: 返回前N只 (默认20)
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
        "is_new": [False] * len(symbols),
        "consecutive_days": [1] * len(symbols),
        "total_days": [1] * len(symbols),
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

    # 保存
    final.write_parquet(str(OUTPUT_PATH))
    print(f"[Replay 保存] {OUTPUT_PATH}")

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
