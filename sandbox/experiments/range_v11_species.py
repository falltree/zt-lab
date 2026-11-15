"""Range V1.1 震荡物种 V2 — 单日预测 + 全量 Replay 模块

V2 设计 (2026-07-27):
  用户要求: range v1.1 不应该是超卖反弹物种, 而是寻找在震荡市场中
  "刚刚启动或即将启动的强势股". 虽然这些股票可能存在超跌反弹的特征,
  但重点是它们更可能成为强势上涨的股票, 而不仅仅是具备超跌反弹的特征.

V2 改造:
  1. 事件筛选层 (_filter_startup_events):
     - 保留启动型事件: 突破 (brk_*_p90_up), 金叉 (cross_*_golden), 极高位 (ext_*_high),
       上涨加速 (L3_accel_*_bull), 上涨反转 (L3_rev_*_bull), 下跌减速 (L3_decel_*_bear),
       区间向上漂移 (L3_range_drift_up), BB 收紧 (L3_range_bb_squeeze)
     - 删除超卖反弹事件: 极低位 (ext_*_low), 双底共振 (MP_bot_align_*),
       日线超卖+60min回升 (MP_dLow_m60Rev_*), 下跌破位 (brk_*_p10_dn),
       死叉 (cross_*_death), 区间放量同步 (L3_range_vol_sync) 等
  2. 强势特征 z-score 评分 (compute_startup_features):
     - intraday_strength (当日强势)
     - close_strength (收盘强势)
     - up_with_volume (放量上涨)
     - bull_alignment (多头排列)
     - ret_5d_pos (5日正动量)
     - ma5_above_ma20 (短期上穿中期)
     - vol_z_score_pos (量能异动正向)
  3. 自动进化 (_load_dynamic_weights):
     - 每次预测从 feedback_store 加载滚动 AUC, 动态调整特征权重
     - 每次预测后写入特征快照到 feedback_store (供后续 AUC 计算)
     - 基于 is_strong_up (5d涨>5% & 10d涨>5%) 计算 AUC

支持:
  1. predict_range_v11(date_key, n=20) — 单日预测 (用于 trainhub range-v11-predict)
  2. replay_range_v11(start_date, end_date) — 全量 replay (用于 trainhub range-v11-replay)

事件生成 (on-the-fly from CS + raw OHLCV):
  - 100 技术事件 (7 模板扫描 33 CS 因子轨迹, 来自 Script 12) → V2 筛选后 ~30 启动型
  - 18 结构事件 (6 模板扫描 18 OHLCV 结构特征, 来自 Script 50) → V2 筛选后 ~10 启动型
  - 多周期事件 (日线+60min, Script 55) → V2 筛选后 ~20 启动型

冠军配置 (Locked):
  K=70, alpha=0.2, min_n=3, lambda=0.5, TOP-N=20, t3dom
  Regime: hs300_vol_20 >= 13.5

Walkforward IC 策略:
  使用 range_202510 的 walkforward IC (基于 range_202306 的 IC) 作为所有日期的生产 IC。
  这是最新的 IC 估计, 用于生产预测和全量 replay。
  (注: 对早期日期存在 look-ahead bias, 但 replay 目的是展示生产模型在历史日期的输出,
   不是严格 walkforward 回测。严格 walkforward 回测结果见 Script 52。)

输出格式 (与 v4/v8 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import math
import os
import gc
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from engines.cs.cs_ranker import CSRanker
from engines.universe.symbol_name_map import SymbolNameMap

# 共享 Regime 检测器 (基于 ZZ1000)
from sandbox.experiments.regime_detector import RegimeDetector

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# ============== 物种配置 ==============

SPECIES_ID = "SP_RANGE_V11_V2"
SOURCE = "range_v11"

# ============== V2 事件筛选配置 ==============
# 仅保留启动型事件 (用户要求: 寻找"刚刚启动或即将启动的强势股")
# 删除超卖反弹事件 (extreme_low/dbl_bot/d_low_m_rev 等), 这些与 vtype 物种重合

# 启动型事件名前缀 (保留这些, 其余过滤掉)
STARTUP_EVENT_PREFIXES = [
    # 技术事件 - 突破类
    "brk_",          # 注意: 仅 *_p90_up 保留 (在 _is_startup_event 中进一步过滤)
    # 技术事件 - 金叉
    "cross_",        # 仅 *_golden 保留
    # 技术事件 - 极高位 (强势)
    "ext_",          # 仅 *_high 保留
    # 技术事件 - 上涨加速/反转/下跌减速
    "L3_accel_",     # 仅 *_bull 保留
    "L3_rev_",       # 仅 *_bull 保留
    "L3_decel_",     # 仅 *_bear 保留 (下跌减速=启动信号)
    # 技术事件 - 区间启动
    "L3_range_drift_up",
    "L3_range_bb_squeeze",
    # 结构事件 - 启动型 (大写 S_)
    "S_ext_",        # 仅 *_high 保留
    "S_brk_",        # 仅 *_up 保留
    "S_rev_",        # 仅 *_bull 保留
    "S_decel_",      # 仅 *_bear 保留
    "S_accel_",      # 仅 *_bull 保留
    # 多周期事件 - 启动型
    "MP_top_align_",         # 双顶共振 (强势)
    "MP_dHigh_m_dec_",       # 日线高位+60min减速 (强势调整)
    "MP_dbl_brk_up",         # 双周期回升 (启动)
    # 单因子状态事件 - 启动型 (Script 55)
    "MP_d_",                  # 仅 *_extreme_high / *_break_up_p30 / *_trend_up 保留
    "MP_m_",                  # 仅 *_extreme_high / *_break_up_p30 / *_trend_up 保留
    # 跨因子组合 - 启动型 (only *_both_high / *_both_recover)
    "MP_",
]

# 明确要排除的事件名后缀 (超卖反弹类, 与 vtype 重合)
EXCLUDED_EVENT_SUFFIXES = [
    "_p10_dn",        # 跌破前期低位
    "_death",         # 死叉
    "_low",           # 极低位 (超卖)
    "_bull_decel",    # 上涨减速 (乏力) - 仅 *_decel_*_bull
    "_bear_accel",   # 下跌加速 - 仅 *_accel_*_bear
    "_bear_rev",     # 下跌反转 - 仅 *_rev_*_bear
    "_drift_dn",     # 区间向下漂移
    "_vol_sync",     # 区间放量同步 (低位反弹嫌疑)
    "MP_dLow_m60Rev_",   # 日线超卖+60min回升 (超卖反弹)
    "MP_bot_align_",     # 双底共振 (超卖)
    "MP_dbl_brk_dn",     # 双周期回落 (下跌)
    "MP_d_low_m_dec",    # 日线低位+60min减速 (低位)
    "MP_d_low_m_rev",    # 日线低位+60min回升 (超卖反弹)
    "MP_dbl_bot",        # 双底共振 (超卖)
    "_both_low",         # 双因子极低位 (超卖)
    "_both_decline",     # 双因子下跌
    "S_flag_",           # Type D 标志 (fb_down/vol_spike_low 等低位事件)
]

# V2 强势特征评分权重 (默认值, 可由 feedback_store 滚动 AUC 覆盖)
# 这些特征衡量"启动强度", 与 vtype 物种不同 (vtype 关注反转, range_v11 关注启动)
W_INTRADAY_STRENGTH = 1.0    # 当日强势 (AUC 最强)
W_CLOSE_STRENGTH = 0.9       # 收盘强势
W_UP_WITH_VOLUME = 0.8       # 放量上涨
W_BULL_ALIGNMENT = 0.7       # 多头排列
W_RET_5D_POS = 0.6           # 5日正动量
W_MA5_ABOVE_MA20 = 0.5       # 短期上穿中期
W_VOL_Z_POS = 0.4            # 量能异动正向

# V2 强势特征评分混合系数 (alpha_event * (1 - mixing) + strong_zscore * mixing)
# 0.0 = 纯事件评分 (V1 行为), 1.0 = 纯强势评分, 0.5 = 平衡
STRONG_MIXING = 0.4

# ============== 自动进化参数加载 ==============
# 可调参数 (与 species_param_store.py 的 schema 对应)
# 默认值与 schema 默认值一致; load_params() 从 storage/species_params/active/range_v11.json 覆盖

# Top-K IC 事件数 (评分时仅使用 IC 前 K 个事件)
K_VALUE = 70
# IC^alpha 权重指数 (越大头部权重越集中)
ALPHA_VALUE = 0.2
# 最小事件数门槛 (低于此数的候选不输出)
MIN_N_VALUE = 3
# 事件数 boost 系数 (alpha_boosted = alpha_score * (1 + lambda * log2(n)))
LAMBDA_VALUE = 0.5
# 每日输出股票数
TOP_N = 20
# 负 IC 事件惩罚开关 (类似 vtype V3 的 neg_penalty, 2026-07-26 新增)
# True: 将负 IC 事件作为惩罚项, 降低假信号股票得分
USE_NEG_PENALTY = True
# 负 IC 事件惩罚系数 (越大过滤越狠, 0.5 = 适度减分)
NEG_PENALTY_SCALE = 0.5

# V2: 是否启用事件筛选 (启动型事件过滤)
USE_STARTUP_FILTER = True
# V2: 是否启强势特征评分
USE_STRONG_SCORING = True
# V2: 是否启用自动进化 (滚动 AUC 权重)
USE_DYNAMIC_WEIGHTS = True
# V2: 反馈滚动窗口 (天)
FEEDBACK_LOOKBACK_DAYS = 60
# V2: 是否保存反馈快照
SAVE_FEEDBACK_ON_PREDICT = True


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/range_v11.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.

    Returns:
        当前激活的参数 dict
    """
    global K_VALUE, ALPHA_VALUE, MIN_N_VALUE, LAMBDA_VALUE, TOP_N
    global USE_NEG_PENALTY, NEG_PENALTY_SCALE
    global USE_STARTUP_FILTER, USE_STRONG_SCORING, USE_DYNAMIC_WEIGHTS
    global FEEDBACK_LOOKBACK_DAYS, SAVE_FEEDBACK_ON_PREDICT, STRONG_MIXING
    global W_INTRADAY_STRENGTH, W_CLOSE_STRENGTH, W_UP_WITH_VOLUME
    global W_BULL_ALIGNMENT, W_RET_5D_POS, W_MA5_ABOVE_MA20, W_VOL_Z_POS

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("range_v11")
        K_VALUE = params.get("k_value", K_VALUE)
        ALPHA_VALUE = params.get("alpha_value", ALPHA_VALUE)
        MIN_N_VALUE = params.get("min_n_value", MIN_N_VALUE)
        LAMBDA_VALUE = params.get("lambda_value", LAMBDA_VALUE)
        TOP_N = params.get("top_n", TOP_N)
        USE_NEG_PENALTY = params.get("use_neg_penalty", USE_NEG_PENALTY)
        NEG_PENALTY_SCALE = params.get("neg_penalty_scale", NEG_PENALTY_SCALE)
        # V2 新增参数
        USE_STARTUP_FILTER = params.get("use_startup_filter", USE_STARTUP_FILTER)
        USE_STRONG_SCORING = params.get("use_strong_scoring", USE_STRONG_SCORING)
        USE_DYNAMIC_WEIGHTS = params.get("use_dynamic_weights", USE_DYNAMIC_WEIGHTS)
        FEEDBACK_LOOKBACK_DAYS = params.get("feedback_lookback_days", FEEDBACK_LOOKBACK_DAYS)
        SAVE_FEEDBACK_ON_PREDICT = params.get("save_feedback_on_predict", SAVE_FEEDBACK_ON_PREDICT)
        STRONG_MIXING = params.get("strong_mixing", STRONG_MIXING)
        W_INTRADAY_STRENGTH = params.get("w_intraday_strength", W_INTRADAY_STRENGTH)
        W_CLOSE_STRENGTH = params.get("w_close_strength", W_CLOSE_STRENGTH)
        W_UP_WITH_VOLUME = params.get("w_up_with_volume", W_UP_WITH_VOLUME)
        W_BULL_ALIGNMENT = params.get("w_bull_alignment", W_BULL_ALIGNMENT)
        W_RET_5D_POS = params.get("w_ret_5d_pos", W_RET_5D_POS)
        W_MA5_ABOVE_MA20 = params.get("w_ma5_above_ma20", W_MA5_ABOVE_MA20)
        W_VOL_Z_POS = params.get("w_vol_z_pos", W_VOL_Z_POS)
        return params
    except Exception:
        return {
            "k_value": K_VALUE,
            "alpha_value": ALPHA_VALUE,
            "min_n_value": MIN_N_VALUE,
            "lambda_value": LAMBDA_VALUE,
            "top_n": TOP_N,
            "use_neg_penalty": USE_NEG_PENALTY,
            "neg_penalty_scale": NEG_PENALTY_SCALE,
            "use_startup_filter": USE_STARTUP_FILTER,
            "use_strong_scoring": USE_STRONG_SCORING,
            "use_dynamic_weights": USE_DYNAMIC_WEIGHTS,
            "strong_mixing": STRONG_MIXING,
        }


# 模块加载时同步一次参数
load_params()

FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5
WARMUP_DAYS = 200

# Regime 过滤开关 (2026-07-08 关闭)
# 用户明确要求: "我从来没有要求输出预测有regime限制, 不管什么市场都要输出.
#   训练过程是用震荡市场训练, 但是输出预测没有任何限制.
#   而且问题是当前regime下跌, 不代表不是震荡!"
# Regime 检测仅用于展示市场状态, 不阻断预测输出.
# Replay 也必须使用全部 2022-2026 交易日数据, 不限于震荡时间段.
REGIME_FILTER_ENABLED = False

# 33 CS 因子
FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

CROSS_PAIRS = [
    ("pdi", "mdi"), ("qd", "sd"), ("k", "d"),
    ("dif", "dea"), ("mavol5", "mavol35"),
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 多周期事件配置 (日线+60min, 来自 Script 55 数据驱动发现)
# Script 55 全面探索 33因子 × 2周期 × 6状态 + 6跨周期模式 + 4跨因子模式
# 替代 Script 54 的 2 模板 × 10 因子 = 60 候选 (12 有效)
M60_ROLL_WINDOW = 20  # m60轨迹窗口 (15:00 bar按日频, 20日)

# 6 状态类型 (单因子事件)
MP_STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# 6 跨周期模式 (同因子, 日线+m60组合)
MP_CROSS_PERIOD_PATTERNS = {
    "dbl_bot":      ("extreme_low",    "extreme_low"),     # 双底共振
    "dbl_top":      ("extreme_high",   "extreme_high"),    # 双顶共振
    "d_low_m_rev":  ("extreme_low",    "trend_up"),        # 日线超卖+60min恢复
    "d_high_m_dec": ("extreme_high",   "trend_dn"),        # 日线超买+60min减速
    "dbl_brk_up":   ("break_up_p30",   "break_up_p30"),    # 双周期回升
    "dbl_brk_dn":   ("break_down_p70", "break_down_p70"),  # 双周期回落
}

# 4 跨因子模式 (不同因子同期或跨期组合)
MP_CROSS_FACTOR_PATTERNS = {
    "both_low":     ("extreme_low",    "extreme_low"),
    "both_recover": ("break_up_p30",   "break_up_p30"),
    "both_high":    ("extreme_high",   "extreme_high"),
    "both_decline": ("break_down_p70", "break_down_p70"),
}

# 18 结构特征分类 (来自 Script 50)
TYPE_A_COLS = [
    "rp_20d", "rp_60d", "rp_120d",
    "cs_pct_rp_20d", "cs_pct_z_20d", "cs_pct_rsi1", "cs_pct_band_width",
]
TYPE_B_COLS = ["z_20d", "z_60d"]
TYPE_C_COLS = [
    "range_narrow_60d", "range_compress_20d",
    "vol_ratio_5d", "vol_ratio_35d", "mavol5_ratio",
]
TYPE_D_COLS = ["fb_down_20d", "fb_down_60d", "fb_up_20d", "vol_spike_low"]
ALL_STRUCT_COLS = TYPE_A_COLS + TYPE_B_COLS + TYPE_C_COLS + TYPE_D_COLS


# ============== 配置加载 ==============

def load_screened_tech_events() -> list:
    """100 技术事件"""
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_screened_struct_events() -> list:
    """18 结构事件"""
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_screened.parquet"))
    return df.select("event_name").to_series().to_list()


def _load_mp_screened_parquet() -> pl.DataFrame:
    """加载 MP 事件筛选表 (优先 Script 55, 回退 Script 54)"""
    # Script 55: 数据驱动发现 (33因子 × 6状态 + 6跨周期 + 4跨因子)
    path55 = RANGE_DIR / "range_mp55_screened.parquet"
    if path55.exists():
        return pl.read_parquet(str(path55))
    # Script 54: 模板探索 (回退)
    path54 = RANGE_DIR / "range_mp_screened.parquet"
    if path54.exists():
        return pl.read_parquet(str(path54))
    return pl.DataFrame()


def load_screened_mp_events() -> list:
    """多周期事件名列表 (日线+60min, 来自 Script 55/54)"""
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return []
    return df.select("event_name").to_series().to_list()


def load_mp_events_meta() -> pl.DataFrame:
    """加载 MP 事件完整元数据 (event_name, category, factor, period, state, fused_ic)

    Script 55 格式: 包含 category/factor/period/state 列
    Script 54 格式: 仅 event_name/fused_ic, 需从 event_name 解析元数据
    """
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return df

    # Script 55 已有元数据列
    if "category" in df.columns:
        return df.select(["event_name", "category", "factor", "period", "state", "fused_ic"])

    # Script 54 回退: 从 event_name 解析
    # 格式: MP_dLow_m60Rev_{factor} 或 MP_bot_align_{factor}
    rows = []
    for r in df.iter_rows(named=True):
        ev = r["event_name"]
        if ev.startswith("MP_dLow_m60Rev_"):
            factor = ev.replace("MP_dLow_m60Rev_", "")
            rows.append({"event_name": ev, "category": "cross_period",
                         "factor": factor, "period": "cross", "state": "d_low_m_rev",
                         "fused_ic": r["fused_ic"]})
        elif ev.startswith("MP_bot_align_"):
            factor = ev.replace("MP_bot_align_", "")
            rows.append({"event_name": ev, "category": "cross_period",
                         "factor": factor, "period": "cross", "state": "dbl_bot",
                         "fused_ic": r["fused_ic"]})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def load_mp_ic_map() -> dict:
    """加载多周期事件的 fused IC"""
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return {}
    return {row["event_name"]: row["fused_ic"] for row in df.iter_rows(named=True)}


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


def _fuse_ic(ic_dict: dict) -> float:
    return (FUSION_WEIGHTS["t2"] * ic_dict["ic_t2"]
            + FUSION_WEIGHTS["t3"] * ic_dict["ic_t3"]
            + FUSION_WEIGHTS["t4"] * ic_dict["ic_t4"]
            + FUSION_WEIGHTS["t5"] * ic_dict["ic_t5"])


def _build_ic_lookup(ic_matrix: pl.DataFrame) -> dict:
    ic_lookup = {}
    for row in ic_matrix.iter_rows(named=True):
        ev = row["event_name"]
        sid = row["seg_id"]
        if ev not in ic_lookup:
            ic_lookup[ev] = {}
        ic_lookup[ev][sid] = {
            "ic_t2": row["ic_t2"], "ic_t3": row["ic_t3"],
            "ic_t4": row["ic_t4"], "ic_t5": row["ic_t5"],
        }
    return ic_lookup


def _compute_avg_ic_train(ic_lookup: dict, event_names: list, train_seg_ids: list) -> dict:
    avg_ic_train = {}
    for ev in event_names:
        avg_ic_train[ev] = {}
        for key in ["ic_t2", "ic_t3", "ic_t4", "ic_t5"]:
            vals = []
            for sid in train_seg_ids:
                if sid in ic_lookup.get(ev, {}):
                    vals.append(ic_lookup[ev][sid][key])
            avg_ic_train[ev][key] = sum(vals) / len(vals) if vals else 0.0
    return avg_ic_train


def build_production_ic() -> dict:
    """构建生产 IC — 使用 range_202510 的 walkforward IC

    walkforward 链: range_202510 ← range_202306 (前一段)
    即: 用 range_202306 的实际 IC 融合后作为 range_202510 的预测 IC
    """
    tech_ic = pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))
    struct_ic = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))
    combined_ic = pl.concat([tech_ic, struct_ic], how="diagonal_relaxed")
    ic_lookup = _build_ic_lookup(combined_ic)

    segs = load_segments()
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]

    # 所有事件名
    tech_events = load_screened_tech_events()
    struct_events = load_screened_struct_events()
    mp_events = load_screened_mp_events()
    all_events = tech_events + struct_events + mp_events

    avg_ic_train = _compute_avg_ic_train(ic_lookup, all_events, train_seg_ids)

    # range_202510 是最后一个 segment, 其 walkforward IC = range_202306 的 IC
    last_seg_idx = len(segs) - 1
    last_seg_id = seg_order[last_seg_idx]
    prev_seg_id = seg_order[last_seg_idx - 1]

    prod_ic = {}
    for ev in all_events:
        if ev in ic_lookup and prev_seg_id in ic_lookup[ev]:
            fused = _fuse_ic(ic_lookup[ev][prev_seg_id])
            if abs(fused) < 1e-8:
                fused = _fuse_ic(avg_ic_train[ev])
        else:
            fused = _fuse_ic(avg_ic_train[ev])
        prod_ic[ev] = fused

    # 多周期事件: 使用月度IC (更稳健, 不依赖segment walkforward)
    mp_ic_map = load_mp_ic_map()
    for ev, ic_val in mp_ic_map.items():
        prod_ic[ev] = ic_val

    return prod_ic


# ============== 数据加载 ==============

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


def load_min60_eod(start_date: date, end_date: date,
                   warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载60min CS数据, 仅提取15:00 bar (end-of-day intraday state)

    返回: symbol, date, m60_{factor} for each of 33 factors
    若无60min数据 (2022年前), 返回空DataFrame
    """
    from datetime import time as dtime
    warmup_start = start_date - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    if not files:
        return pl.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pl.read_parquet(f, columns=["symbol", "datetime"] + FACTOR_COLS)
            df = df.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if df.is_empty():
                continue
            df = df.with_columns(pl.col("datetime").dt.date().alias("date"))
            df = df.drop("datetime")
            rename_map = {fc: f"m60_{fc}" for fc in FACTOR_COLS}
            df = df.rename(rename_map)
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return pl.DataFrame()

    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    return df


def load_cs_and_ohlcv(start_date: date, end_date: date,
                      warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载 CS + OHLCV + 60minCS (含 warmup), inner join on symbol+date

    60min数据仅2022+可用, 若无则m60_列为null (MP事件不触发)
    """
    warmup_start = start_date - timedelta(days=warmup_days)

    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + FACTOR_COLS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs

    # 加载60min CS (15:00 bar), left join (无60min的日期m60_为null)
    m60 = load_min60_eod(start_date, end_date, warmup_days)
    if not m60.is_empty():
        df = df.join(m60, on=["symbol", "date"], how="left")
    del m60
    gc.collect()
    return df


# ============== 特征计算 ==============

def compute_structural_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 18 结构特征 (来自 Script 07 compute_rmn_features)

    包括 cs_pct_* (需 CSRanker 横截面排名)
    """
    df = df.sort(["symbol", "date"])
    exprs = []

    # Family 1: Range Position
    for w in [20, 60, 120]:
        rolling_min = pl.col("close").rolling_min(w).over("symbol")
        rolling_max = pl.col("close").rolling_max(w).over("symbol")
        rp = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
        exprs.append(rp.cast(pl.Float32).alias(f"rp_{w}d"))

    # Family 2: Mean Reversion (z-score)
    for w in [20, 60]:
        mean = pl.col("close").rolling_mean(w).over("symbol")
        std = pl.col("close").rolling_std(w).over("symbol")
        z = (pl.col("close") - mean) / (std + 1e-8)
        exprs.append(z.cast(pl.Float32).alias(f"z_{w}d"))

    # Family 3: Range Stability
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    exprs.append((pl.col("band_width") / (bw_mean_60 + 1e-8)).cast(pl.Float32).alias("range_narrow_60d"))

    std_20 = pl.col("close").rolling_std(20).over("symbol")
    std_60 = pl.col("close").rolling_std(60).over("symbol")
    exprs.append((std_20 / (std_60 + 1e-8)).cast(pl.Float32).alias("range_compress_20d"))

    # Family 4: False Breakout
    for w in [20, 60]:
        low_min_prev = pl.col("low").rolling_min(w).over("symbol").shift(1)
        broke_down_today = pl.col("low") < low_min_prev
        recovered = pl.col("close") > low_min_prev
        exprs.append((broke_down_today & recovered).cast(pl.Float32).alias(f"fb_down_{w}d"))

    high_max_prev = pl.col("high").rolling_max(20).over("symbol").shift(1)
    broke_up_today = pl.col("high") > high_max_prev
    fell_back = pl.col("close") < high_max_prev
    exprs.append((broke_up_today & fell_back).cast(pl.Float32).alias("fb_up_20d"))

    # Family 5: Volume-Price
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("vol_ratio_5d"))
    exprs.append((pl.col("vol") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("vol_ratio_35d"))
    exprs.append((pl.col("mavol5") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("mavol5_ratio"))

    df = df.with_columns(exprs)

    # vol_spike_low (needs rp_20d)
    df = df.with_columns(
        ((pl.col("vol_ratio_5d") > 2.0) & (pl.col("rp_20d") < 0.3))
        .cast(pl.Float32).alias("vol_spike_low")
    )

    # Family 6: Cross-Sectional Rank
    df = CSRanker.rank(
        df,
        ["rp_20d", "z_20d", "rsi1", "band_width"],
        method="percent",
    )
    df = df.rename({
        "rp_20d_pct": "cs_pct_rp_20d",
        "z_20d_pct": "cs_pct_z_20d",
        "rsi1_pct": "cs_pct_rsi1",
        "band_width_pct": "cs_pct_band_width",
    })

    return df


def compute_trajectory_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算轨迹特征: delta, accel, rolling p10/p30/p70/p90 (来自 Script 12)"""
    df = df.sort(["symbol", "date"])
    exprs = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        roll_mean = col.rolling_mean(ROLL_WINDOW).over("symbol")
        roll_std = col.rolling_std(ROLL_WINDOW).over("symbol")

        exprs.append(roll_mean.alias(f"_rm_{factor}"))
        exprs.append(roll_std.alias(f"_rs_{factor}"))
        exprs.append((roll_mean + Z_P90 * roll_std).alias(f"_p90_{factor}"))
        exprs.append((roll_mean + Z_P70 * roll_std).alias(f"_p70_{factor}"))
        exprs.append((roll_mean + Z_P30 * roll_std).alias(f"_p30_{factor}"))
        exprs.append((roll_mean + Z_P10 * roll_std).alias(f"_p10_{factor}"))

        delta = col.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{factor}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_accel_{factor}"))

    # Range position 20d (for range-specific events)
    rolling_min = pl.col("close").rolling_min(20).over("symbol")
    rolling_max = pl.col("close").rolling_max(20).over("symbol")
    rp_20d = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
    exprs.append(rp_20d.cast(pl.Float32).alias("_rp_20d"))

    # band_width 5d slope
    bw_prev = pl.col("band_width").shift(5).over("symbol")
    bw_slope_5d = (pl.col("band_width") - bw_prev) / 5
    exprs.append(bw_slope_5d.cast(pl.Float32).alias("_bw_slope_5d"))

    # vol/mavol5 ratio
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("_vol_ratio"))

    df = df.with_columns(exprs)
    return df


def get_mp_needed_factors() -> list:
    """从 MP 筛选事件元数据中提取所需的因子列表 (日线+m60)

    Script 55 事件覆盖 33 因子, 但只有出现在筛选集中的因子需要计算 m60 轨迹
    """
    meta = load_mp_events_meta()
    if meta.is_empty():
        # 回退: 无元数据时使用空列表 (MP 事件不会触发)
        return []
    needed = set()
    for row in meta.iter_rows(named=True):
        factor_field = row.get("factor", "")
        if not factor_field:
            continue
        # factor 字段格式: "dea" (单因子) 或 "dea+rsi3" (跨因子)
        for f in factor_field.split("+"):
            f = f.strip()
            if f in FACTOR_COLS:
                needed.add(f)
    return sorted(needed)


def compute_m60_trajectory(df: pl.DataFrame) -> pl.DataFrame:
    """计算m60因子轨迹 (20日窗口, 覆盖 MP 事件所需的所有因子)

    m60因子是15:00 bar的值, 按日频计算轨迹:
      _m_p10_{f}, _m_p30_{f}, _m_p70_{f}, _m_p90_{f}: 滚动分位
      _m_delta_{f}: 当日vs前一日变化
    """
    # 检查是否有m60列 (2022+才有)
    m60_cols = [c for c in df.columns if c.startswith("m60_")]
    if not m60_cols:
        return df

    # 动态获取所需因子 (Script 55 数据驱动)
    needed_factors = get_mp_needed_factors()
    if not needed_factors:
        return df

    df = df.sort(["symbol", "date"])
    exprs = []
    for factor in needed_factors:
        m60_col = f"m60_{factor}"
        if m60_col not in df.columns:
            continue
        c = pl.col(m60_col)
        rm = c.rolling_mean(M60_ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(M60_ROLL_WINDOW).over("symbol")
        exprs.append((rm + Z_P10 * rs).alias(f"_m_p10_{factor}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_m_p30_{factor}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_m_p70_{factor}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_m_p90_{factor}"))
        exprs.append(c.diff().over("symbol").alias(f"_m_delta_{factor}"))

    return df.with_columns(exprs)


def _add_rolling_quantiles_struct(df: pl.DataFrame, cols: list) -> pl.DataFrame:
    """为 Type C 结构特征添加滚动分位 (来自 Script 50)"""
    exprs = []
    for col in cols:
        c = pl.col(col)
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.append(rm.alias(f"_rm_{col}"))
        exprs.append(rs.alias(f"_rs_{col}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_p90_{col}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_p70_{col}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_p30_{col}"))
        exprs.append((rm + Z_P10 * rs).alias(f"_p10_{col}"))
        delta = c.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{col}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_accel_{col}"))
    return df.with_columns(exprs)


# ============== 事件生成 (技术事件, 来自 Script 12) ==============

def _make_event_df(df: pl.DataFrame, mask: pl.Expr, event_name: str,
                   intensity_expr=None) -> pl.DataFrame:
    if intensity_expr is None:
        intensity_expr = pl.lit(1.0, dtype=pl.Float32)
    return df.filter(mask).select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.lit(event_name).alias("event_name"),
        intensity_expr.cast(pl.Float32).alias("intensity"),
    ])


def generate_tech_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成 346 技术事件 (7 模板, 来自 Script 12)"""
    fragments = []

    # L2 Breakout (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        prev_col = col.shift(1).over("symbol")
        prev_p90 = p90.shift(1).over("symbol")
        prev_p10 = p10.shift(1).over("symbol")

        up_active = (prev_col < prev_p90) & (col >= p90) & p90.is_not_null()
        fragments.append(_make_event_df(df, up_active, f"brk_{factor}_p90_up"))
        dn_active = (prev_col > prev_p10) & (col <= p10) & p10.is_not_null()
        fragments.append(_make_event_df(df, dn_active, f"brk_{factor}_p10_dn"))

    # L2 Cross (10)
    for a, b in CROSS_PAIRS:
        if a not in df.columns or b not in df.columns:
            continue
        col_a, col_b = pl.col(a), pl.col(b)
        prev_a = col_a.shift(1).over("symbol")
        prev_b = col_b.shift(1).over("symbol")
        golden = (prev_a < prev_b) & (col_a >= col_b)
        fragments.append(_make_event_df(df, golden, f"cross_{a}_{b}_golden"))
        death = (prev_a >= prev_b) & (col_a < col_b)
        fragments.append(_make_event_df(df, death, f"cross_{a}_{b}_death"))

    # L2 Extreme (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        high_active = (col >= p90) & p90.is_not_null()
        fragments.append(_make_event_df(df, high_active, f"ext_{factor}_high"))
        low_active = (col <= p10) & p10.is_not_null()
        fragments.append(_make_event_df(df, low_active, f"ext_{factor}_low"))

    # L3 Deceleration (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        bull = (col < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
        fragments.append(_make_event_df(df, bull, f"L3_decel_{factor}_bull", accel))
        bear = (col > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(df, bear, f"L3_decel_{factor}_bear", -accel))

    # L3 Acceleration (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        bull = (col < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
        fragments.append(_make_event_df(df, bull, f"L3_accel_{factor}_bull", accel))
        bear = (col > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(df, bear, f"L3_accel_{factor}_bear", -accel))

    # L3 Reversal (66)
    for factor in FACTOR_COLS:
        delta = pl.col(f"_delta_{factor}")
        delta_prev = delta.shift(1).over("symbol")
        bull = (delta_prev < 0) & (delta > 0)
        fragments.append(_make_event_df(df, bull, f"L3_rev_{factor}_bull", delta))
        bear = (delta_prev > 0) & (delta < 0)
        fragments.append(_make_event_df(df, bear, f"L3_rev_{factor}_bear", -delta))

    # L3 Range Specific (6)
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    bw_p15 = bw_mean_60 + Z_P10 * pl.col("band_width").rolling_std(60).over("symbol") * 0.7
    compress = (pl.col("band_width") < bw_p15) & (pl.col("_bw_slope_5d") < 0)
    fragments.append(_make_event_df(df, compress, "L3_range_compress", -pl.col("_bw_slope_5d")))

    rp = pl.col("_rp_20d")
    rp_prev1 = rp.shift(1).over("symbol")
    rp_prev2 = rp.shift(2).over("symbol")
    drift_up = (rp > rp_prev1) & (rp_prev1 > rp_prev2) & (rp < 0.7)
    fragments.append(_make_event_df(df, drift_up, "L3_range_drift_up"))
    drift_dn = (rp < rp_prev1) & (rp_prev1 > rp_prev2) & (rp > 0.3)
    fragments.append(_make_event_df(df, drift_dn, "L3_range_drift_dn"))

    vr = pl.col("_vol_ratio")
    vr_prev = vr.shift(1).over("symbol")
    vol_sync = (vr_prev < 0.8) & (vr > 1.0) & (rp < 0.3)
    fragments.append(_make_event_df(df, vol_sync, "L3_range_vol_sync", vr))

    squeeze = (pl.col("bb") < 0.15) & (pl.col("_bw_slope_5d") < 0) & (pl.col("adx") < 20)
    fragments.append(_make_event_df(df, squeeze, "L3_range_bb_squeeze"))

    low_20 = pl.col("close").rolling_min(20).over("symbol")
    rsi_now = pl.col("rsi1")
    rsi_prev3 = pl.col("rsi1").shift(3).over("symbol")
    price_div = (pl.col("close") <= low_20) & (rsi_now > rsi_prev3)
    fragments.append(_make_event_df(df, price_div, "L3_range_price_div", rsi_now - rsi_prev3))

    parts = [f for f in fragments if not f.is_empty()]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


# ============== 事件生成 (结构事件, 来自 Script 50) ==============

def generate_struct_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成 50 结构事件 (6 模板, 来自 Script 50)

    前置: df 已含 18 结构特征 (compute_structural_features 已调用)
    """
    df = df.sort(["symbol", "date"])
    fragments = []

    # Type A: [0,1] 百分位 (固定阈值)
    for col_name in TYPE_A_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        c_prev = c.shift(1).over("symbol")
        fragments.append(_make_event_df(df, (c <= 0.1) & c.is_not_null(), f"S_ext_{col_name}_low"))
        fragments.append(_make_event_df(df, (c >= 0.9) & c.is_not_null(), f"S_ext_{col_name}_high"))
        fragments.append(_make_event_df(df, (c_prev < 0.3) & (c >= 0.7) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_up"))
        fragments.append(_make_event_df(df, (c_prev > 0.7) & (c <= 0.3) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_dn"))

    # Type B: z-score
    for col_name in TYPE_B_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        c_prev = c.shift(1).over("symbol")
        fragments.append(_make_event_df(df, (c <= Z_P10) & c.is_not_null(), f"S_ext_{col_name}_low"))
        fragments.append(_make_event_df(df, (c >= Z_P90) & c.is_not_null(), f"S_ext_{col_name}_high"))
        fragments.append(_make_event_df(df, (c_prev < Z_P30) & (c >= Z_P70) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_up"))
        fragments.append(_make_event_df(df, (c_prev > Z_P70) & (c <= Z_P30) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_dn"))

    # Type C: 连续比率 (需滚动分位)
    type_c_available = [c for c in TYPE_C_COLS if c in df.columns]
    if type_c_available:
        df = _add_rolling_quantiles_struct(df, type_c_available)
        for col_name in type_c_available:
            c = pl.col(col_name)
            p10 = pl.col(f"_p10_{col_name}")
            p90 = pl.col(f"_p90_{col_name}")
            p30 = pl.col(f"_p30_{col_name}")
            p70 = pl.col(f"_p70_{col_name}")
            delta = pl.col(f"_delta_{col_name}")
            accel = pl.col(f"_accel_{col_name}")
            delta_prev = delta.shift(1).over("symbol")

            fragments.append(_make_event_df(df, (c <= p10) & p10.is_not_null(), f"S_ext_{col_name}_low", c))
            fragments.append(_make_event_df(df, (c >= p90) & p90.is_not_null(), f"S_ext_{col_name}_high", c))
            fragments.append(_make_event_df(df, (delta_prev < 0) & (delta > 0), f"S_rev_{col_name}_bull", delta))
            fragments.append(_make_event_df(df, (delta_prev > 0) & (delta < 0), f"S_rev_{col_name}_bear", -delta))
            bull_decel = (c < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
            fragments.append(_make_event_df(df, bull_decel, f"S_decel_{col_name}_bull", accel))
            bear_decel = (c > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
            fragments.append(_make_event_df(df, bear_decel, f"S_decel_{col_name}_bear", -accel))
            bull_accel = (c < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
            fragments.append(_make_event_df(df, bull_accel, f"S_accel_{col_name}_bull", accel))
            bear_accel = (c > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
            fragments.append(_make_event_df(df, bear_accel, f"S_accel_{col_name}_bear", -accel))

    # Type D: 二值标记
    for col_name in TYPE_D_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        fragments.append(_make_event_df(df, (c >= 1.0) & c.is_not_null(), f"S_flag_{col_name}"))

    parts = [f for f in fragments if not f.is_empty()]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


# ============== 多周期事件生成 (日线+60min, 来自 Script 55 数据驱动) ==============

def _mp_state_mask(factor: str, period: str, state: str) -> Optional[pl.Expr]:
    """生成单因子状态掩码表达式

    Args:
        factor: 因子名 (如 "dea", "rsi3")
        period: "daily" 或 "m60"
        state: 状态类型 (extreme_low, extreme_high, break_up_p30, break_down_p70, trend_up, trend_dn)

    Returns:
        pl.Expr 或 None (所需列不存在时)
    """
    if period == "daily":
        val_col = factor
        p10, p30, p70, p90 = f"_p10_{factor}", f"_p30_{factor}", f"_p70_{factor}", f"_p90_{factor}"
        delta_col = f"_delta_{factor}"
    else:  # m60
        val_col = f"m60_{factor}"
        p10, p30, p70, p90 = f"_m_p10_{factor}", f"_m_p30_{factor}", f"_m_p70_{factor}", f"_m_p90_{factor}"
        delta_col = f"_m_delta_{factor}"

    val = pl.col(val_col)
    delta = pl.col(delta_col)
    prev_val = val.shift(1).over("symbol")
    not_null = val.is_not_null()

    if state == "extreme_low":
        return (val <= pl.col(p10)) & not_null & pl.col(p10).is_not_null()
    elif state == "extreme_high":
        return (val >= pl.col(p90)) & not_null & pl.col(p90).is_not_null()
    elif state == "break_up_p30":
        return ((prev_val < pl.col(p30)) & (val >= pl.col(p30))
                & not_null & pl.col(p30).is_not_null() & prev_val.is_not_null())
    elif state == "break_down_p70":
        return ((prev_val > pl.col(p70)) & (val <= pl.col(p70))
                & not_null & pl.col(p70).is_not_null() & prev_val.is_not_null())
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()
    return None


def generate_mp_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成多周期事件 (日线+60min因子轨迹共振, Script 55 数据驱动发现)

    支持三类事件:
      1. single (单因子状态): MP_{d|m}_{factor}_{state}
         - 33因子 × 2周期 × 6状态 = 396 候选
         - 6状态: extreme_low, extreme_high, break_up_p30, break_down_p70, trend_up, trend_dn

      2. cross_period (跨周期同因子): MP_{factor}_{pattern}
         - 33因子 × 6模式 = 198 候选
         - 6模式: dbl_bot, dbl_top, d_low_m_rev, d_high_m_dec, dbl_brk_up, dbl_brk_dn

      3. cross_factor (跨因子组合): MP_{fx}_{fy}_{d|m|dm}_{pattern}
         - Top15因子 × 4模式 × 同期+跨期 = ~1680 候选
         - 4模式: both_low, both_recover, both_high, both_decline

    仅生成已筛选通过的事件 (来自 range_mp55_screened.parquet)
    """
    # 检查是否有m60列
    m60_cols = [c for c in df.columns if c.startswith("m60_")]
    if not m60_cols:
        return pl.DataFrame()

    # 加载 MP 事件元数据
    meta = load_mp_events_meta()
    if meta.is_empty():
        return pl.DataFrame()

    # 已筛选事件名集合 (用于兼容 Script 54 旧名称)
    screened_mp = set(load_screened_mp_events())

    fragments = []

    for row in meta.iter_rows(named=True):
        ev_name = row["event_name"]
        category = row.get("category", "")
        factor_field = row.get("factor", "")
        period = row.get("period", "")
        state = row.get("state", "")

        # ========== Script 54 兼容: 旧模板名称 ==========
        # MP_dLow_m60Rev_{f}: 日线f在p30以下 AND m60f当日上升
        if ev_name.startswith("MP_dLow_m60Rev_") and ev_name in screened_mp:
            factor = ev_name.replace("MP_dLow_m60Rev_", "")
            if f"m60_{factor}" not in df.columns:
                continue
            d = pl.col(factor)
            d_p30 = pl.col(f"_p30_{factor}")
            m_delta = pl.col(f"_m_delta_{factor}")
            mask = (d <= d_p30) & (m_delta > 0) & d.is_not_null() & d_p30.is_not_null()
            fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # MP_bot_align_{f}: 日线f在p10以下 AND m60f在p10以下
        if ev_name.startswith("MP_bot_align_") and ev_name in screened_mp:
            factor = ev_name.replace("MP_bot_align_", "")
            if f"m60_{factor}" not in df.columns:
                continue
            d = pl.col(factor)
            m = pl.col(f"m60_{factor}")
            d_p10 = pl.col(f"_p10_{factor}")
            m_p10 = pl.col(f"_m_p10_{factor}")
            mask = ((d <= d_p10) & (m <= m_p10) & d.is_not_null() & m.is_not_null()
                    & d_p10.is_not_null() & m_p10.is_not_null())
            fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # ========== Script 55: 数据驱动事件 ==========

        # 1. 单因子状态事件: MP_{d|m}_{factor}_{state}
        if category == "single":
            factor = factor_field
            if factor not in FACTOR_COLS:
                continue
            # period: "daily" → "daily", "m60" → "m60"
            if period == "m60" and f"m60_{factor}" not in df.columns:
                continue
            mask = _mp_state_mask(factor, period, state)
            if mask is not None:
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # 2. 跨周期同因子组合: MP_{factor}_{pattern}
        if category == "cross_period":
            factor = factor_field
            if factor not in FACTOR_COLS:
                continue
            if f"m60_{factor}" not in df.columns:
                continue
            pattern = state  # state 字段存储 pattern 名
            if pattern not in MP_CROSS_PERIOD_PATTERNS:
                continue
            d_state, m_state = MP_CROSS_PERIOD_PATTERNS[pattern]
            d_mask = _mp_state_mask(factor, "daily", d_state)
            m_mask = _mp_state_mask(factor, "m60", m_state)
            if d_mask is not None and m_mask is not None:
                mask = d_mask & m_mask
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # 3. 跨因子组合: MP_{fx}_{fy}_{d|m|dm}_{pattern}
        if category in ("cross_factor_same_period", "cross_factor_cross_period"):
            # factor_field 格式: "fx+fy"
            factors = factor_field.split("+")
            if len(factors) != 2:
                continue
            fx, fy = factors[0].strip(), factors[1].strip()
            if fx not in FACTOR_COLS or fy not in FACTOR_COLS:
                continue
            if f"m60_{fx}" not in df.columns or f"m60_{fy}" not in df.columns:
                continue

            pattern = state  # both_low / both_recover / both_high / both_decline
            if pattern not in MP_CROSS_FACTOR_PATTERNS:
                continue
            s1, s2 = MP_CROSS_FACTOR_PATTERNS[pattern]

            if category == "cross_factor_same_period":
                # period: "daily" 或 "m60"
                p = period
                mask_x = _mp_state_mask(fx, p, s1)
                mask_y = _mp_state_mask(fy, p, s2)
            else:
                # cross_factor_cross_period: daily_X_s1 AND m60_Y_s2
                mask_x = _mp_state_mask(fx, "daily", s1)
                mask_y = _mp_state_mask(fy, "m60", s2)

            if mask_x is not None and mask_y is not None:
                mask = mask_x & mask_y
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

    parts = [f for f in fragments if not f.is_empty()]
    if not parts:
        return pl.DataFrame()
    events = pl.concat(parts, how="diagonal_relaxed")
    return events.unique(subset=["date", "code", "event_name"])


# ============== V2: 事件筛选 + 强势特征 + 自动进化 ==============

def _is_startup_event(event_name: str) -> bool:
    """判断事件是否为启动型事件 (V2 核心)

    启动型事件:
      - 突破前期高位 (brk_*_p90_up)
      - 金叉 (cross_*_golden)
      - 极高位 (ext_*_high)
      - 上涨加速 (L3_accel_*_bull)
      - 上涨反转 (L3_rev_*_bull)
      - 下跌减速 (L3_decel_*_bear)
      - 区间向上漂移 (L3_range_drift_up)
      - BB 收紧 (L3_range_bb_squeeze)
      - 结构启动 (S_ext_*_high, S_brk_*_up, S_rev_*_bull, S_decel_*_bear, S_accel_*_bull)
      - 多周期启动 (MP_top_align_*, MP_dbl_brk_up, MP_dHigh_m_dec_*, 启动型单因子状态)
      - 跨因子启动 (*_both_high, *_both_recover)

    排除事件 (与 vtype 物种重合):
      - 极低位 (ext_*_low, S_ext_*_low)
      - 死叉 (cross_*_death)
      - 跌破前期低位 (brk_*_p10_dn, S_brk_*_dn)
      - 双底共振 (MP_bot_align_*, MP_dbl_bot)
      - 日线超卖+60min回升 (MP_dLow_m60Rev_*)
      - 下跌加速/反转 (L3_accel_*_bear, L3_rev_*_bear)
      - 上涨减速 (L3_decel_*_bull)
      - 区间向下漂移 (L3_range_drift_dn)
      - 区间放量同步 (L3_range_vol_sync)
      - Type D 标志 (S_flag_*)
      - 跨因子下跌 (*_both_low, *_both_decline)
    """
    if not event_name:
        return False

    # 1. 先检查排除规则 (优先级高)
    for suffix in EXCLUDED_EVENT_SUFFIXES:
        if suffix in event_name:
            return False

    # 2. 检查启动型事件前缀
    for prefix in STARTUP_EVENT_PREFIXES:
        if event_name.startswith(prefix):
            # 进一步过滤: 同前缀下的反向事件
            if event_name.endswith("_p10_dn"):
                return False
            if event_name.endswith("_death"):
                return False
            if event_name.endswith("_low"):
                return False
            # L3_decel_*_bull (上涨减速) 和 L3_accel_*_bear (下跌加速) 排除
            if "decel_" in event_name and event_name.endswith("_bull"):
                return False
            if "accel_" in event_name and event_name.endswith("_bear"):
                return False
            # L3_rev_*_bear (下跌反转) 排除
            if event_name.startswith("L3_rev_") and event_name.endswith("_bear"):
                return False
            # L3_range_drift_dn / L3_range_vol_sync 排除
            if event_name == "L3_range_drift_dn":
                return False
            if event_name == "L3_range_vol_sync":
                return False
            # S_ext_*_low, S_brk_*_dn, S_rev_*_bear, S_decel_*_bull, S_accel_*_bear 排除
            if event_name.startswith("S_"):
                if event_name.endswith("_low") or event_name.endswith("_dn"):
                    return False
                if event_name.endswith("_bear") and "decel_" not in event_name:
                    return False
                if event_name.endswith("_bull") and "accel_" not in event_name:
                    return False
            # MP_ 跨因子: 只保留 both_high 和 both_recover
            if "_both_" in event_name:
                if not (event_name.endswith("_both_high") or event_name.endswith("_both_recover")):
                    return False
            # MP 单因子: 只保留 extreme_high, break_up_p30, trend_up
            if event_name.startswith("MP_d_") or event_name.startswith("MP_m_"):
                if not any(s in event_name for s in ["extreme_high", "break_up_p30", "trend_up"]):
                    return False
            # MP_dHigh_m_dec_ 是强势调整, 保留
            # MP_top_align_ 是双顶共振, 保留
            # MP_dbl_brk_up 是双周期回升, 保留
            return True

    # 3. 其他事件名 (无启动型前缀) - 默认排除
    return False


def _filter_startup_events(events: pl.DataFrame) -> pl.DataFrame:
    """过滤事件为启动型 (V2)"""
    if events.is_empty() or not USE_STARTUP_FILTER:
        return events
    return events.filter(
        pl.col("event_name").map_elements(_is_startup_event, return_dtype=pl.Boolean)
    )


def compute_startup_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算强势启动特征 (V2)

    这些特征衡量"启动强度":
      - intraday_strength: (close - open) / open (当日强势, AUC 最强)
      - close_strength: (close - low) / (high - low) (收盘强势)
      - up_with_volume: 放量上涨 (vol_ratio_5d > 1.3 AND ret_1d > 0)
      - bull_alignment: 多头排列 (ma5 > ma10 > ma20 > ma60)
      - ret_5d_pos: 5日正动量 (max(ret_5d, 0))
      - ma5_above_ma20: ma5 > ma20 (短期上穿中期)
      - vol_z_score_pos: max(vol_z_score, 0) (量能异动正向)
    """
    df = df.sort(["symbol", "date"])

    # 价格动量
    df = df.with_columns([
        pl.col("close").pct_change(1).over("symbol").cast(pl.Float32).alias("ret_1d"),
        pl.col("close").pct_change(5).over("symbol").cast(pl.Float32).alias("ret_5d"),
    ])

    # 均线
    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").cast(pl.Float32).alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").cast(pl.Float32).alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").cast(pl.Float32).alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").cast(pl.Float32).alias("ma60"),
    ])

    # 量能
    df = df.with_columns([
        pl.col("volume").rolling_mean(5).over("symbol").cast(pl.Float32).alias("vol_ma5"),
        pl.col("volume").rolling_std(20).over("symbol").cast(pl.Float32).alias("vol_std_20d"),
    ])
    df = df.with_columns([
        (pl.col("volume") / (pl.col("vol_ma5") + 1)).cast(pl.Float32).alias("vol_ratio_5d"),
        (pl.col("volume") / (pl.col("vol_std_20d") + 1)).cast(pl.Float32).alias("vol_z_score"),
    ])

    # 当日强度特征 (AUC 最强)
    df = df.with_columns([
        ((pl.col("close") - pl.col("open")) / (pl.col("open") + 1e-6))
        .cast(pl.Float32).alias("intraday_strength"),
        ((pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-6))
        .cast(pl.Float32).alias("close_strength"),
    ])

    # 量价配合
    df = df.with_columns(
        ((pl.col("ret_1d") > 0) & (pl.col("vol_ratio_5d") > 1.3))
        .alias("up_with_volume")
    )

    # 多头排列
    df = df.with_columns(
        ((pl.col("ma5") > pl.col("ma10")) & (pl.col("ma10") > pl.col("ma20")) &
         (pl.col("ma20") > pl.col("ma60"))).alias("bull_alignment")
    )

    # 5日正动量 (负动量归零)
    df = df.with_columns(
        pl.when(pl.col("ret_5d") > 0)
        .then(pl.col("ret_5d"))
        .otherwise(0.0)
        .cast(pl.Float32).alias("ret_5d_pos")
    )

    # 短期上穿中期
    df = df.with_columns(
        (pl.col("ma5") > pl.col("ma20")).alias("ma5_above_ma20")
    )

    # 量能异动正向
    df = df.with_columns(
        pl.when(pl.col("vol_z_score") > 0)
        .then(pl.col("vol_z_score"))
        .otherwise(0.0)
        .cast(pl.Float32).alias("vol_z_score_pos")
    )

    return df


def compute_strong_zscore(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """计算强势特征 z-score 加权评分 (cross-sectional, 按日)

    Args:
        df: 已计算强势特征的 DataFrame
        target_dates: 目标日期列表

    Returns:
        DataFrame 增加 z_intraday, z_close, z_up_vol, z_bull, z_ret5d, z_ma5xma20, z_vol_z, strong_score 列
    """
    if df.is_empty():
        return df

    # 仅在 target_dates 上做 z-score (避免跨日污染)
    df = df.with_columns(pl.col("date").is_in(target_dates).alias("_is_target"))

    # 计算每日 cross-sectional z-score
    df = df.with_columns([
        ((pl.col("intraday_strength") - pl.col("intraday_strength").mean().over("date")) /
         (pl.col("intraday_strength").std().over("date") + 1e-6))
        .cast(pl.Float32).alias("z_intraday"),
        ((pl.col("close_strength") - pl.col("close_strength").mean().over("date")) /
         (pl.col("close_strength").std().over("date") + 1e-6))
        .cast(pl.Float32).alias("z_close"),
        ((pl.col("ret_5d_pos") - pl.col("ret_5d_pos").mean().over("date")) /
         (pl.col("ret_5d_pos").std().over("date") + 1e-6))
        .cast(pl.Float32).alias("z_ret5d"),
        ((pl.col("vol_z_score_pos") - pl.col("vol_z_score_pos").mean().over("date")) /
         (pl.col("vol_z_score_pos").std().over("date") + 1e-6))
        .cast(pl.Float32).alias("z_vol_z"),
    ])

    # 布尔特征转 0/1
    df = df.with_columns([
        pl.col("up_with_volume").cast(pl.Float32).alias("up_vol_f"),
        pl.col("bull_alignment").cast(pl.Float32).alias("bull_align_f"),
        pl.col("ma5_above_ma20").cast(pl.Float32).alias("ma5xma20_f"),
    ])

    # 加权评分 (动态权重优先, 否则用默认权重)
    df = df.with_columns(
        (pl.col("z_intraday") * W_INTRADAY_STRENGTH +
         pl.col("z_close") * W_CLOSE_STRENGTH +
         pl.col("z_ret5d") * W_RET_5D_POS +
         pl.col("z_vol_z") * W_VOL_Z_POS +
         pl.col("up_vol_f") * W_UP_WITH_VOLUME +
         pl.col("bull_align_f") * W_BULL_ALIGNMENT +
         pl.col("ma5xma20_f") * W_MA5_ABOVE_MA20
        ).cast(pl.Float32).alias("strong_score")
    )

    return df


def _load_dynamic_weights() -> dict:
    """从 feedback_store 加载滚动 AUC 权重 (自动进化核心)

    每次预测时调用, 基于近 60 天反馈数据计算每个特征对"强势上涨"的 AUC,
    AUC 越高权重越大, AUC 接近 0.5 时降权 (区分度弱).

    Returns:
        {feature_name: weight} 归一化后的权重, 若反馈不足返回 None
    """
    if not USE_DYNAMIC_WEIGHTS:
        return None
    try:
        from sandbox.experiments.species_feedback_store import compute_feature_auc
        # 基于 is_strong_up (5d涨>5% & 10d涨>5%) 计算 AUC
        auc_map = compute_feature_auc(
            species=SOURCE,
            features=["intraday_strength", "close_strength", "up_with_volume",
                      "bull_alignment", "ret_5d_pos", "ma5_above_ma20", "vol_z_score_pos"],
            lookback_days=FEEDBACK_LOOKBACK_DAYS,
            target="is_strong_up",
        )
        total = 0.0
        weights = {}
        for f, auc in auc_map.items():
            w = max(0.0, (auc - 0.5) * 2.0)  # 0.5 -> 0, 1.0 -> 1.0
            weights[f] = w
            total += w
        if total < 0.5 or all(w < 0.05 for w in weights.values()):
            return None
        max_w = max(weights.values()) if weights else 1.0
        if max_w < 1e-6:
            return None
        return {f: w / max_w for f, w in weights.items()}
    except Exception:
        return None


# V2 评分使用的所有特征名 (用于 feedback_store 写入和 AUC 计算)
FEATURE_NAMES = [
    "intraday_strength", "close_strength", "up_with_volume",
    "bull_alignment", "ret_5d_pos", "ma5_above_ma20", "vol_z_score_pos",
]


def _save_feedback_snapshot(df: pl.DataFrame, target_dates: list) -> None:
    """保存预测时的特征值快照到 feedback_store (V2 自动进化)

    Args:
        df: 已计算强势特征的完整 DataFrame
        target_dates: 目标日期列表
    """
    if not SAVE_FEEDBACK_ON_PREDICT:
        return
    try:
        from sandbox.experiments.species_feedback_store import (
            _ensure_feedback_dir, _feedback_path, _load_existing_feedback
        )
        from core.path_guard import PathGuard

        snapshot_cols = ["date", "symbol"] + FEATURE_NAMES
        available_cols = [c for c in snapshot_cols if c in df.columns]
        snapshot = df.filter(pl.col("date").is_in(target_dates)).select(available_cols)

        if snapshot.is_empty():
            return

        _ensure_feedback_dir()
        path = _feedback_path(SOURCE)

        existing = _load_existing_feedback(SOURCE)
        if existing.is_empty():
            merged = snapshot.with_columns(pl.lit(SOURCE).alias("species"))
        else:
            new_keys = snapshot.select(["date", "symbol"]).unique()
            existing = existing.join(new_keys, on=["date", "symbol"], how="anti")
            for c in snapshot.columns:
                if c not in existing.columns:
                    existing = existing.with_columns(pl.lit(None).cast(snapshot[c].dtype).alias(c))
            for c in existing.columns:
                if c not in snapshot.columns and c not in ["date", "symbol"]:
                    snapshot = snapshot.with_columns(pl.lit(None).cast(existing[c].dtype).alias(c))
            snapshot = snapshot.with_columns(pl.lit(SOURCE).alias("species"))
            all_cols = list(dict.fromkeys(existing.columns + snapshot.columns))
            existing = existing.select([c for c in all_cols if c in existing.columns])
            snapshot = snapshot.select([c for c in all_cols if c in snapshot.columns])
            merged = pl.concat([existing, snapshot], how="diagonal_relaxed")

        PathGuard.write_parquet(merged, path)
    except Exception:
        pass


# ============== IC + Alpha 评分 ==============

def compute_ic_alpha_weights(ic_map: dict, alpha: float) -> dict:
    """计算 IC^alpha 权重 (仅正 IC 事件)"""
    pos_events = [e for e in ic_map if ic_map[e] > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


def compute_alpha_score(events_df: pl.DataFrame, weight_map: dict,
                        min_n: int, lam: float) -> pl.DataFrame:
    """Alpha 评分: alpha_score = Σ(weight × log1p(|intensity|)), alpha_boosted = alpha_score × (1 + λ × log2(n))

    2026-07-27 修复: 加入 intensity 作为权重乘数, 避免相同事件集合的股票 score 完全相同.
    intensity 经 log1p 变换压缩极端值, null 时用 1.0 (即不改变权重).
    """
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "alpha_boosted": pl.Float64, "n_events": pl.Int32}
    if not weight_map or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    pos_events = list(weight_map.keys())
    events_filtered = events_df.filter(pl.col("event_name").is_in(pos_events))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weight_df = pl.DataFrame({
        "event_name": pos_events,
        "_weight": [weight_map[e] for e in pos_events],
    })
    contrib = events_filtered.join(weight_df, on="event_name", how="inner")
    if contrib.is_empty():
        return pl.DataFrame(schema=schema)

    # intensity 加权: weight × log1p(|intensity|), null 用 1.0
    if "intensity" in contrib.columns:
        contrib = contrib.with_columns(
            pl.col("intensity").abs().fill_null(1.0).log1p().alias("intensity_weight")
        )
        contrib = contrib.with_columns(
            (pl.col("_weight") * pl.col("intensity_weight")).alias("weighted_score")
        )
        agg_expr = pl.col("weighted_score").sum().alias("alpha_score")
    else:
        agg_expr = pl.col("_weight").sum().alias("alpha_score")

    alpha = contrib.group_by(["date", "code"]).agg(
        agg_expr,
        pl.len().alias("n_events"),
    )

    n_f = pl.col("n_events").cast(pl.Float64)
    boost_factor = 1.0 + lam * n_f.log() / math.log(2)
    alpha = alpha.with_columns(
        (pl.col("alpha_score") * boost_factor).alias("alpha_boosted")
    )
    alpha = alpha.filter(pl.col("n_events") >= min_n)
    return alpha.select(["date", "code", "alpha_score", "alpha_boosted", "n_events"])


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int = TOP_N) -> pl.DataFrame:
    """TOP-N 选择 (按 alpha_boosted 降序)"""
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "alpha_boosted"]).rename({"alpha_boosted": "final_score"}),
        on=["date", "code"], how="left"
    ).fill_null(0)
    candidates = alpha_full.filter(pl.col("final_score") > 0)
    if candidates.is_empty():
        return pl.DataFrame()
    return (
        candidates
        .sort(["date", "final_score", "code"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .rename({"code": "symbol"})
        .select(["date", "symbol", "final_score"])
    )


# ============== Regime 检测 ==============

_hs300_cache = None

def _load_hs300() -> pl.DataFrame:
    global _hs300_cache
    if _hs300_cache is not None:
        return _hs300_cache
    path = os.path.join(TDX_INDEX_DIR, "SH#000300.txt")
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            d_str = parts[0].replace("/", "")
            d = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
            close = float(parts[4])
            rows.append({"date": d, "close": close})
        except (ValueError, IndexError):
            continue
    df = pl.DataFrame(rows).sort("date")
    df = df.unique(subset=["date"], keep="last").sort("date")
    _hs300_cache = df
    return df


def compute_hs300_vol_20(target_date: date) -> float:
    """计算 target_date 前 20 日的 HS300 年化波动率"""
    hs300 = _load_hs300()
    pre_data = hs300.filter(pl.col("date") < target_date).tail(60)
    if len(pre_data) < 20:
        return 0.0
    closes = pre_data["close"].to_list()
    rets = np.diff(closes) / closes[:-1]
    if len(rets) < 20:
        return 0.0
    return float(np.std(rets[-20:]) * np.sqrt(252) * 100)


def compute_hs300_vol_20_batch(target_dates: list) -> dict:
    """批量计算多个日期的 HS300 波动率 (高效版)"""
    hs300 = _load_hs300()
    closes = hs300["close"].to_list()
    dates_list = hs300["date"].to_list()
    date_to_idx = {d: i for i, d in enumerate(dates_list)}

    result = {}
    for target_date in target_dates:
        idx = date_to_idx.get(target_date)
        if idx is None:
            # 找最近的前一个交易日
            before = [d for d in dates_list if d < target_date]
            if not before:
                result[target_date] = 0.0
                continue
            idx = date_to_idx[before[-1]]

        if idx < 20:
            result[target_date] = 0.0
            continue
        window_closes = closes[idx - 20:idx + 1]
        rets = np.diff(window_closes) / window_closes[:-1]
        if len(rets) < 20:
            result[target_date] = 0.0
            continue
        result[target_date] = float(np.std(rets[-20:]) * np.sqrt(252) * 100)

    return result


# ============== 核心预测逻辑 ==============

def _score_events_for_dates(events: pl.DataFrame, prod_ic: dict,
                             target_dates: list,
                             strong_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    """对给定事件应用生产 IC + alpha 评分 + TOP-N 选择 (V2 支持强势特征混合)

    Args:
        events: 长表 [date, code, event_name, intensity]
        prod_ic: 生产 IC dict {event_name: fused_ic}
        target_dates: 需要评分的日期列表
        strong_df: (V2 可选) 包含强势特征 z-score 的 DataFrame, 至少有 [date, symbol, strong_score]
                    传入时启用强势评分混合

    Returns:
        DataFrame [date, symbol, final_score]
    """
    if events.is_empty():
        return pl.DataFrame()

    # V2: 事件筛选 (仅启动型)
    if USE_STARTUP_FILTER:
        events = _filter_startup_events(events)
        if events.is_empty():
            return pl.DataFrame()

    # 过滤到目标日期
    events = events.filter(pl.col("date").is_in(target_dates))
    if events.is_empty():
        return pl.DataFrame()

    # IC 排序, 取 top-K (按 |IC| 降序, 同时包含正/负 IC 事件)
    # 2026-07-26 改进: 负 IC 事件作为惩罚项 (类似 vtype V3 的 neg_penalty)
    if USE_NEG_PENALTY:
        # 按 |IC| 降序排序, 取 top-K (混合正负)
        ranked = sorted(prod_ic.keys(), key=lambda e: abs(prod_ic[e]), reverse=True)
        top_k_events = ranked[:K_VALUE]
    else:
        # 旧行为: 按 IC 降序, 取 top-K (仅正 IC)
        ranked = sorted(prod_ic.keys(), key=lambda e: prod_ic[e], reverse=True)
        top_k_events = ranked[:K_VALUE]

    # V2: 进一步过滤 top_k_events 为启动型事件 (避免选到超卖反弹事件)
    if USE_STARTUP_FILTER:
        top_k_events = [e for e in top_k_events if _is_startup_event(e)]
        if not top_k_events:
            return pl.DataFrame()

    # IC^alpha 权重 (正 IC 事件为正权重, 负 IC 事件为惩罚)
    weight_map = {}
    for e in top_k_events:
        ic_val = prod_ic.get(e, 0)
        if ic_val > 0:
            weight_map[e] = ic_val ** ALPHA_VALUE
        elif ic_val < 0 and USE_NEG_PENALTY:
            # 负 IC 事件作为惩罚 (减分), 系数为 NEG_PENALTY_SCALE
            weight_map[e] = -abs(ic_val) ** ALPHA_VALUE * NEG_PENALTY_SCALE

    if not weight_map:
        return pl.DataFrame()

    # Alpha 评分
    alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
    if alpha_df.is_empty():
        return pl.DataFrame()

    # V2: 强势特征评分混合
    # final_score = alpha_boosted * (1 - mixing) + strong_score_normalized * mixing
    if USE_STRONG_SCORING and strong_df is not None and not strong_df.is_empty():
        # 把 strong_df 中的 strong_score 按日 cross-sectional 标准化 (z-score) 后再混合
        # 这样可以与 alpha_boosted (量级差异大) 在统一尺度上比较
        strong_subset = strong_df.select(["date", "symbol", "strong_score"]).rename({"symbol": "code"})
        # 计算每日 z-score, 转为 0-1 区间 (sigmoid-like, 但简单用 (z+3)/6 clip)
        strong_subset = strong_subset.with_columns(
            ((pl.col("strong_score") - pl.col("strong_score").mean().over("date")) /
             (pl.col("strong_score").std().over("date") + 1e-6))
            .cast(pl.Float32).alias("strong_z")
        )
        # clip 到 [-3, 3] 再映射到 [0, 1]
        strong_subset = strong_subset.with_columns(
            (((pl.col("strong_z").clip(-3.0, 3.0) + 3.0) / 6.0))
            .cast(pl.Float32).alias("strong_norm")
        )

        # 与 alpha_df join (按 date+code)
        alpha_df = alpha_df.join(
            strong_subset.select(["date", "code", "strong_norm"]),
            on=["date", "code"], how="left"
        ).with_columns(
            pl.col("strong_norm").fill_null(0.5)  # 缺失时用 0.5 (中性)
        )

        # 混合: final_score = alpha_boosted * (1 - mixing) + strong_norm * scale * mixing
        # scale 用于让 strong_norm (0-1) 与 alpha_boosted (0.5~2 量级) 可比较
        # 这里用 alpha_boosted 的均值作为 scale
        alpha_df = alpha_df.with_columns(
            ((pl.col("alpha_boosted") * (1.0 - STRONG_MIXING)) +
             (pl.col("strong_norm") * pl.col("alpha_boosted").mean().over("date") * STRONG_MIXING))
            .cast(pl.Float64).alias("final_score")
        )
    else:
        # V1 行为: 直接用 alpha_boosted
        alpha_df = alpha_df.with_columns(
            pl.col("alpha_boosted").cast(pl.Float64).alias("final_score")
        )

    # 构建 all_pairs (所有 date×code 组合, 用于 join)
    all_pairs = events.select(["date", "code"]).unique()

    # TOP-N 选择 (按 final_score 降序)
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "final_score"]),
        on=["date", "code"], how="left"
    ).fill_null(0)
    candidates = alpha_full.filter(pl.col("final_score") > 0)
    if candidates.is_empty():
        return pl.DataFrame()
    topn = (
        candidates
        .sort(["date", "final_score", "code"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
        .rename({"code": "symbol"})
        .select(["date", "symbol", "final_score"])
    )
    return topn


def _format_top20(topn_df: pl.DataFrame) -> pl.DataFrame:
    """格式化为 web 显示格式 (与 v4/v8 一致)"""
    if topn_df.is_empty():
        return pl.DataFrame()

    name_map = SymbolNameMap.get_name_map()
    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )
    topn_df = topn_df.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    ])
    topn_df = topn_df.rename({"final_score": "score"})
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


# ============== 单日预测 ==============

def predict_range_v11(date_key: str, n: int = 20) -> Optional[pl.DataFrame]:
    """Range V1.1 V2 单日预测 — 寻找启动型强势股

    Args:
        date_key: 8位日期字符串 (如 "20260702")
        n: 返回前N只 (默认20)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
        如果无事件或无候选, 返回 None

    V2 改造 (2026-07-27):
      - 事件筛选: 仅保留启动型事件 (突破/金叉/极高位/上涨加速等)
      - 强势评分: 加入 7 个强势特征 z-score 加权混合
      - 自动进化: 从 feedback_store 加载滚动 AUC 权重
      - 反馈快照: 预测后保存特征值快照, 供后续 AUC 计算

    Regime (2026-07-08 修正):
        Regime 过滤已关闭. 无论市场状态如何 (range/down/up) 都正常输出预测.
        用户明确要求: "我从来没有要求输出预测有regime限制, 不管什么市场都要输出."
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # Regime 过滤已关闭 (2026-07-08): 无论 regime 如何都执行预测

    # 同步自动进化参数 (从 species_param_store 加载)
    params = load_params()

    # V2: 加载动态权重 (自动进化) - 会覆盖模块全局权重变量
    dyn_weights = _load_dynamic_weights()
    global W_INTRADAY_STRENGTH, W_CLOSE_STRENGTH, W_UP_WITH_VOLUME
    global W_BULL_ALIGNMENT, W_RET_5D_POS, W_MA5_ABOVE_MA20, W_VOL_Z_POS
    if dyn_weights is not None:
        # 将动态权重按比例缩放到与默认权重相近的尺度
        # dyn_weights 已归一化 (max=1), 默认权重在 0.4~1.0 之间
        W_INTRADAY_STRENGTH = 0.4 + 0.6 * dyn_weights.get("intraday_strength", 1.0)
        W_CLOSE_STRENGTH = 0.4 + 0.6 * dyn_weights.get("close_strength", 0.9)
        W_UP_WITH_VOLUME = 0.4 + 0.6 * dyn_weights.get("up_with_volume", 0.8)
        W_BULL_ALIGNMENT = 0.4 + 0.6 * dyn_weights.get("bull_alignment", 0.7)
        W_RET_5D_POS = 0.4 + 0.6 * dyn_weights.get("ret_5d_pos", 0.6)
        W_MA5_ABOVE_MA20 = 0.4 + 0.6 * dyn_weights.get("ma5_above_ma20", 0.5)
        W_VOL_Z_POS = 0.4 + 0.6 * dyn_weights.get("vol_z_score_pos", 0.4)

    # 加载 200 天 warmup + target date
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None

    # 计算结构特征
    df = compute_structural_features(df)

    # V2: 计算强势启动特征
    df = compute_startup_features(df)

    # V2: 计算强势 z-score 评分 (在 target date 上)
    df = compute_strong_zscore(df, [target_dt])

    # 计算轨迹特征
    df = compute_trajectory_features(df)
    df = compute_m60_trajectory(df)

    # 排除垃圾股 (<3元) — 在事件生成前过滤
    df = df.filter(pl.col("close") > 3)

    # 生成事件
    tech_events = generate_tech_events(df)
    struct_events = generate_struct_events(df)
    mp_events = generate_mp_events(df)

    parts = []
    if not tech_events.is_empty():
        parts.append(tech_events)
    if not struct_events.is_empty():
        parts.append(struct_events)
    if not mp_events.is_empty():
        parts.append(mp_events)
    if not parts:
        return None

    events = pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

    # 过滤到 target date
    events = events.filter(pl.col("date") == target_dt)
    if events.is_empty():
        return None

    # V2: 保存反馈快照 (在删除 df 之前)
    _save_feedback_snapshot(df, [target_dt])

    # V2: 提取 strong_df (用于评分混合)
    strong_df = df.filter(pl.col("date") == target_dt).select([
        "date", "symbol", "strong_score"
    ]) if "strong_score" in df.columns else None

    # 生产 IC
    prod_ic = build_production_ic()

    # 评分 (V2: 传入 strong_df 启用强势评分混合)
    topn = _score_events_for_dates(events, prod_ic, [target_dt], strong_df=strong_df)
    if topn.is_empty():
        del df
        gc.collect()
        return None

    # DXQR/ZLCC 状态信号加分 (基于日线+60min DXQR/ZLCC 状态变化)
    from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
    topn = apply_dxqr_zlcc_signals(topn, df, target_dt, "final_score",
                                    daily_prefix="", m60_prefix="m60_")

    del df
    gc.collect()

    # 格式化
    result = _format_top20(topn)
    if n > 0 and len(result) > n:
        result = result.head(n)

    return result


# ============== 全量 Replay ==============

def replay_range_v11(start_date: str = None, end_date: str = None,
                     chunk_months: int = 3) -> pl.DataFrame:
    """Range V1.1 全量 Replay

    对 start_date ~ end_date 的交易日进行预测:
      - Regime 过滤 (2026-07-07 启用): 仅在 range 市场生成 top20
      - 非 range 市场跳过 (不输出), 避免在下跌/恐慌市场输出无效信号

    按 chunk_months 分块处理 (控制内存), 每块带 200 天 warmup

    Args:
        start_date: 起始日期 (YYYY-MM-DD, 默认 2022-01-01)
        end_date: 结束日期 (YYYY-MM-DD, 默认最新交易日)
        chunk_months: 分块大小 (月, 默认3)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
    """
    # 同步自动进化参数 (从 species_param_store 加载)
    params = load_params()
    print(f"  range_v11 参数: K={K_VALUE}, alpha={ALPHA_VALUE}, "
          f"min_n={MIN_N_VALUE}, lambda={LAMBDA_VALUE}, top_n={TOP_N}")

    # 确定日期范围
    cs_files = _list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df = pl.read_parquet(f, columns=["date"])
            for d in df["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass

    all_dates = sorted(all_dates)
    if start_date:
        sd = date.fromisoformat(start_date)
        all_dates = [d for d in all_dates if d >= sd]
    if end_date:
        ed = date.fromisoformat(end_date)
        all_dates = [d for d in all_dates if d <= ed]

    if not all_dates:
        return pl.DataFrame()

    print(f"  Replay 范围: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} 交易日")

    # Regime 统计 (仅展示, 不过滤 — 用户要求不管什么市场都输出)
    if REGIME_FILTER_ENABLED:
        regime_map = RegimeDetector.classify_batch(all_dates)
        range_dates = [d for d in all_dates if regime_map[d] == "range"]
        regime_dist = {}
        for d in all_dates:
            r = regime_map[d]
            regime_dist[r] = regime_dist.get(r, 0) + 1
        print(f"  [Regime 过滤] {len(range_dates)}/{len(all_dates)} 天为 range 市场")
        print(f"    分布: {regime_dist}")
        if not range_dates:
            print(f"  无 range 市场日期, 返回空")
            return pl.DataFrame()
        all_dates = range_dates
    else:
        # Regime 过滤已关闭: 展示分布但不过滤, 处理全部交易日
        try:
            regime_map = RegimeDetector.classify_batch(all_dates)
            regime_dist = {}
            for d in all_dates:
                r = regime_map[d]
                regime_dist[r] = regime_dist.get(r, 0) + 1
            print(f"  [Regime 展示] 全部 {len(all_dates)} 天均参与 replay (不过滤)")
            print(f"    分布: {regime_dist}")
        except Exception as e:
            print(f"  [Regime 展示] 检测失败 ({e}), 继续处理全部日期")

    # 生产 IC
    print(f"  构建生产 IC (range_202510 walkforward)...")
    prod_ic = build_production_ic()
    print(f"  生产 IC: {len(prod_ic)} 事件")

    # 分块处理: 按月分块 (只处理含 range 天的月份, 避免跨月加载海量数据导致 OOM)
    # range 日期分散 (53天跨11个月), 若按 chunk_months*21 个 range 日分块,
    # 单个 chunk 的 start~end 会跨越数月, load_cs_and_ohlcv 会加载数月数据 → OOM.
    # 改为按自然月分块, 每月最多31天数据 + warmup, 内存可控.
    from collections import defaultdict as _dd
    month_to_range_dates = _dd(list)
    for d in all_dates:
        month_to_range_dates[(d.year, d.month)].append(d)

    all_topn = []
    chunk_num = 0
    for (yr, mo) in sorted(month_to_range_dates.keys()):
        chunk_dates = month_to_range_dates[(yr, mo)]
        chunk_start_dt = date(yr, mo, 1)
        # 月末
        if mo == 12:
            chunk_end_dt = date(yr, 12, 31)
        else:
            chunk_end_dt = date(yr, mo + 1, 1) - timedelta(days=1)

        chunk_num += 1
        print(f"\n  [Chunk {chunk_num}] {yr}-{mo:02d} ({len(chunk_dates)} range 天)")

        # 加载数据 (带 warmup, 仅本月)
        df = load_cs_and_ohlcv(chunk_start_dt, chunk_end_dt, WARMUP_DAYS)
        if df.is_empty():
            print(f"    无数据, 跳过")
            continue

        # 计算特征
        df = compute_structural_features(df)
        # V2: 计算强势启动特征
        df = compute_startup_features(df)
        # V2: 计算强势 z-score 评分
        df = compute_strong_zscore(df, chunk_dates)
        df = compute_trajectory_features(df)
        df = compute_m60_trajectory(df)

        # 排除垃圾股 (<3元) — 在事件生成前过滤
        df = df.filter(pl.col("close") > 3)

        # 生成事件
        tech_events = generate_tech_events(df)
        struct_events = generate_struct_events(df)
        mp_events = generate_mp_events(df)

        parts = []
        if not tech_events.is_empty():
            parts.append(tech_events)
        if not struct_events.is_empty():
            parts.append(struct_events)
        if not mp_events.is_empty():
            parts.append(mp_events)

        if parts:
            events = pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])
            # 过滤到 chunk 日期 (仅 range 天)
            events = events.filter(pl.col("date").is_in(chunk_dates))

            if not events.is_empty():
                # V2: 保存反馈快照
                _save_feedback_snapshot(df, chunk_dates)

                # V2: 提取 strong_df (用于评分混合)
                strong_df = None
                if "strong_score" in df.columns:
                    strong_df = df.filter(pl.col("date").is_in(chunk_dates)).select([
                        "date", "symbol", "strong_score"
                    ])

                topn = _score_events_for_dates(events, prod_ic, chunk_dates, strong_df=strong_df)
                if not topn.is_empty():
                    # DXQR/ZLCC 状态信号加分 (基于日线+60min DXQR/ZLCC 状态变化)
                    from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
                    topn = apply_dxqr_zlcc_signals(topn, df, None, "final_score",
                                                    daily_prefix="", m60_prefix="m60_")
                    all_topn.append(topn)
                    n_days = topn["date"].n_unique()
                    print(f"    事件: {len(events):,}, TOP-20: {len(topn)} 行 ({n_days} 天)")

        del df
        if 'events' in dir():
            del events
        gc.collect()

    if not all_topn:
        print("\n  无 TOP-20 数据生成")
        return pl.DataFrame()

    # 合并
    topn_all = pl.concat(all_topn, how="diagonal_relaxed")
    print(f"\n  总 TOP-20: {len(topn_all):,} 行, {topn_all['date'].n_unique()} 天")

    # 格式化
    result = _format_top20(topn_all)
    return result


# ============== 上榜天数统计 ==============

def add_listing_days(df: pl.DataFrame) -> pl.DataFrame:
    """补充 is_new / consecutive_days / total_days 列"""
    if df.is_empty():
        return df

    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])

    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)

    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}

    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]

        hist = history.get(sym, {dk})
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
            if x in hist:
                consecutive += 1
            else:
                break

        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })

    # 删除旧列 (如果存在)
    for col in ("is_new", "consecutive_days", "total_days"):
        if col in df.columns:
            df = df.drop(col)

    df = df.join(listing_df, on=["symbol", "date"], how="left")
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])
    return df


# ============== 保存 ==============

def save_top20(topn_df: pl.DataFrame, output_path: Path = None):
    """保存 top20 到 parquet (与 v4/v8 格式一致)"""
    if output_path is None:
        output_path = OUTPUT_DIR / "range_v11_top20.parquet"

    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    # 测试: 单日预测
    import sys
    if len(sys.argv) > 1:
        date_key = sys.argv[1].replace("-", "")
        print(f"测试 predict_range_v11({date_key})...")
        result = predict_range_v11(date_key, n=20)
        if result is not None:
            print(result)
        else:
            print("无输出 (regime OFF 或无事件)")
