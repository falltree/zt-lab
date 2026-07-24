"""MP-Native Phase 7: 跨周期物种构建 (日线+60min 协同, 动量/突破方向)

用户明确要求 (2026-07-08 方向性纠正):
  "P9物种不应该预设为反转策略, 最初的目标是日线+60分钟多周期组合事件,
   然后组合成genome和物种, 目标是尽量在牛市和震荡市场取得稳定高收益,
   适当向强势突破倾斜, 在强势股启动前或者最早启动期发现信号.
   而反转策略是在下跌股中寻找机会, 这和range v1.1在震荡市场的主要方向重叠了."

设计原则:
  - 日线显示强势 (trend_up / extreme_high / break_up_p30)
  - 60min显示回撤/缩量 (extreme_low / trend_dn)
  - = 强势股启动前或最早启动期的买入信号
  - 所有物种仅保留正 IC combo (负 IC = 动量失败, 不纳入)

4 个动量/突破物种 (2026-07-08 重构, 替代旧 5 个反转物种):

  1. SP_TREND_VOLDRY (趋势缩量蓄势物种, 13 combo, avg_ic=0.009):
     - 物理意义: 日线趋势上升/强势 + 60min成交量萎缩 → 蓄势待发
     - 核心模式: trend_up + vol extreme_low/trend_dn, extreme_high + vol extreme_low
     - 最高IC: D_cci_trend_up__M_vol_trend_dn (0.0125)

  2. SP_BREAKOUT_PULLBACK (突破回撤买点物种, 25 combo, avg_ic=0.006):
     - 物理意义: 日线突破低位 + 60min超卖/下行 → 突破后回撤入场
     - 核心模式: break_up_p30 + extreme_low/trend_dn
     - 最高IC: D_k_break_up_p30__M_macd_extreme_low (0.0157)

  3. SP_TREND_DIP (趋势回撤买点物种, 10 combo, avg_ic=0.005):
     - 物理意义: 日线趋势上升 + 60min因子超卖 → 上升趋势中的回撤买点
     - 核心模式: trend_up + extreme_low/trend_dn (排除vol)
     - 最高IC: D_vol_trend_up__M_macd_trend_dn (0.0070)

  4. SP_VOL_BREAKOUT (量能突破物种, 16 combo, avg_ic=0.005):
     - 物理意义: 日线成交量突破/上升 + 60min超卖/下行 → 量价配合突破
     - 核心模式: vol break_up_p30/trend_up + extreme_low/trend_dn
     - 最高IC: D_vol_trend_up__M_macd_trend_dn (0.0070)

物种评分逻辑 (复用 Phase 4 框架, 全新应用):
  - 物种得分 = Σ(触发事件的 weight) / Σ(所有事件的 weight) × sign(物种平均 IC)
  - weight = |fused_ic| × lift (跨周期 combo 无单事件, lift=1.0)
  - 物种内 rank 归一化 → 跨物种等额配额选股

输入:
  - sandbox/experiments/mp_native/cross_period_combo_screened.parquet (Phase 6, 155 combo)
  - storage/cs/daily/ (日线 CS)
  - storage/cs/min60/ (60min CS)
  - storage/raw/daily/ (收盘价 + 前向收益)

输出:
  - sandbox/experiments/mp_native/cross_species_definition.parquet (物种定义)
  - sandbox/experiments/mp_native/cross_species_scores.parquet (得分)
  - sandbox/experiments/mp_native/cross_species_top20.parquet (每物种 top20)
  - sandbox/experiments/mp_native/cross_final_top20.parquet (跨物种多样性 top20)

用法:
  python3 sandbox/experiments/mp_native/07_cross_period_species.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date, timedelta, time as dtime
from itertools import combinations

import polars as pl
import numpy as np
import importlib.util

from core.path_guard import PathGuard

# 动态导入 Phase 6 (跨周期 combo 探索的基础计算: 加载/分位/状态掩码)
_spec6 = importlib.util.spec_from_file_location(
    "phase6",
    str(Path(__file__).parent / "06_cross_period_combo.py")
)
phase6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(phase6)

# 复用 Phase 6 的基础计算函数 (加载/分位/状态掩码)
load_daily_cs = phase6.load_daily_cs
load_min60_eod = phase6.load_min60_eod
add_daily_quantiles = phase6.add_daily_quantiles
add_min60_quantiles = phase6.add_min60_quantiles
drop_quantiles = phase6.drop_quantiles
daily_state_mask = phase6.daily_state_mask
min60_state_mask = phase6.min60_state_mask
PILOT_FACTORS = phase6.PILOT_FACTORS
STATE_TYPES = phase6.STATE_TYPES

# 动态导入 Phase 2 的 load_close_prices
_spec2 = importlib.util.spec_from_file_location(
    "phase2",
    str(Path(__file__).parent / "02_intraday_event_ic.py")
)
phase2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(phase2)
load_close_prices = phase2.load_close_prices
IC_PERIODS = phase2.IC_PERIODS

# 动态导入 Phase 3 的 fast IC (复用基础计算)
_spec3 = importlib.util.spec_from_file_location(
    "phase3",
    str(Path(__file__).parent / "03_combo_genome_discovery.py"
))
phase3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(phase3)
compute_ic_from_mask_fast = phase3.compute_ic_from_mask_fast

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"


# ============== 跨周期物种定义 (动量/突破方向, 2026-07-08 重构) ==============

# 设计目标: 牛市和震荡市场稳定高收益, 向强势突破倾斜
# 核心逻辑: 日线显示强势 (trend_up/extreme_high/break_up_p30)
#           + 60min显示回撤/缩量 (extreme_low/trend_dn)
#           = 强势股启动前或最早启动期的买入信号
#
# 所有物种仅保留正 IC combo (require_positive_ic=True)
# 负 IC 的动量 combo = 动量失败信号, 不纳入
#
# 趋势方向过滤 (2026-07-08 V2, 多均线趋势检测):
#   require_trend_up: >50%均线向上 (趋势得分 > 0.5, 6组中至少4组向上)
#     → 用于 SP_TREND_VOLDRY, SP_VOL_BREAKOUT
#   require_strong_trend_up: >=67%均线向上 (趋势得分 >= 0.67, 6组中至少4组向上)
#     → 用于 SP_TREND_DIP (更强趋势确认)
#
#   均线组: MA5, MA10, MA20, MA30, MA60, MA135
#   斜率: 当前MA > 3天前MA → 向上
#   趋势得分 = 向上均线数 / 6
#
#   旧版 close>MA20 的问题: 收盘价低于MA20不代表趋势向下,
#   正确判断应基于多组均线在一段时间内的同向变化.
#
#   注意: SP_BREAKOUT_PULLBACK 不加趋势过滤 —
#         底部突破时均线可能尚未全面转多, 但信号有效.

CROSS_SPECIES_DEFINITIONS = {
    "SP_TREND_VOLDRY": {
        "description": "趋势缩量蓄势: 日线趋势上升/强势 + 60min成交量萎缩 → 蓄势待发",
        "state_pairs": [
            ("trend_up", "extreme_low"),
            ("trend_up", "trend_dn"),
            ("extreme_high", "extreme_low"),
            ("extreme_high", "trend_dn"),
        ],
        "factor_b_filter": ["vol"],  # 60min因子必须是成交量
        "require_positive_ic": True,
        "require_trend_up": True,  # >50%均线向上 (排除下跌趋势缩量)
        "combo_types": ["same_factor_cross_period", "cross_factor_cross_period"],
    },
    "SP_BREAKOUT_PULLBACK": {
        "description": "突破回撤买点: 日线突破低位 + 60min超卖/下行 → 突破后回撤入场",
        "state_pairs": [
            ("break_up_p30", "extreme_low"),
            ("break_up_p30", "trend_dn"),
            ("break_up_p30", "break_down_p70"),
        ],
        "require_positive_ic": True,
        # 不加趋势过滤: 底部突破时均线可能尚未全面转多, 但信号有效
        "combo_types": ["same_factor_cross_period", "cross_factor_cross_period",
                         "critical_breakout_resonance"],
    },
    "SP_TREND_DIP": {
        "description": "趋势回撤买点: 日线趋势上升 + 60min因子超卖 → 上升趋势中的回撤买点",
        "state_pairs": [
            ("trend_up", "extreme_low"),
            ("trend_up", "trend_dn"),
        ],
        "factor_b_exclude": ["vol"],  # 排除vol (已归入SP_TREND_VOLDRY)
        "require_positive_ic": True,
        "require_strong_trend_up": True,  # >=67%均线向上 (强上升趋势, 6组中>=4组向上)
        "combo_types": ["same_factor_cross_period", "cross_factor_cross_period"],
    },
    "SP_VOL_BREAKOUT": {
        "description": "量能突破: 日线成交量突破/上升 + 60min超卖/下行 → 量价配合突破",
        "state_pairs": [
            ("break_up_p30", "extreme_low"),
            ("break_up_p30", "trend_dn"),
            ("trend_up", "extreme_low"),
            ("trend_up", "trend_dn"),
            ("extreme_high", "extreme_low"),
        ],
        "factor_a_filter": ["vol"],  # 日线因子必须是成交量
        "require_positive_ic": True,
        "require_trend_up": True,  # >50%均线向上 (量能必须配合上升趋势)
        "combo_types": ["same_factor_cross_period", "cross_factor_cross_period"],
    },
}


def classify_combo_to_species(combo_row: dict) -> list:
    """将跨周期 combo 分类到物种

    Args:
        combo_row: cross_period_combo_screened 的一行 (含 state_a, state_b, combo_type, fused_ic)

    Returns:
        物种 ID 列表 (一个 combo 可属于多个物种)
    """
    species_list = []
    state_pair = (combo_row["state_a"], combo_row["state_b"])
    combo_type = combo_row["combo_type"]
    fused_ic = combo_row["fused_ic"]
    abs_ic = abs(fused_ic)
    factor_a = combo_row.get("factor_a", "")
    factor_b = combo_row.get("factor_b", "")

    for sp_id, sp_def in CROSS_SPECIES_DEFINITIONS.items():
        # combo_type 检查
        if combo_type not in sp_def["combo_types"]:
            continue

        # state_pairs 检查 (None 表示不限制)
        if sp_def["state_pairs"] is not None:
            if state_pair not in sp_def["state_pairs"]:
                continue

        # require_positive_ic 检查 (动量物种只保留正 IC)
        if sp_def.get("require_positive_ic", False):
            if fused_ic <= 0:
                continue

        # factor_a_filter 检查 (日线因子过滤)
        if "factor_a_filter" in sp_def:
            if factor_a not in sp_def["factor_a_filter"]:
                continue

        # factor_b_filter 检查 (60min因子过滤)
        if "factor_b_filter" in sp_def:
            if factor_b not in sp_def["factor_b_filter"]:
                continue

        # factor_b_exclude 检查 (排除特定60min因子)
        if "factor_b_exclude" in sp_def:
            if factor_b in sp_def["factor_b_exclude"]:
                continue

        # min_abs_ic 检查 (跨因子共振物种要求高 IC)
        if "min_abs_ic" in sp_def:
            if abs_ic < sp_def["min_abs_ic"]:
                continue

        species_list.append(sp_id)

    return species_list


# ============== 物种事件映射构建 ==============

def build_cross_species_event_map(combo_df: pl.DataFrame) -> pl.DataFrame:
    """构建 跨周期物种 → combo 事件 映射表

    Returns:
        DataFrame [species_id, event_signature, combo_type, factor_a, factor_b,
                   state_a, state_b, fused_ic, weight, support, stability]
        weight = |fused_ic| (跨周期 combo lift=1.0, 因为没有单事件基线)
    """
    rows = []
    print("  分类跨周期 combo 到物种...")
    for r in combo_df.iter_rows(named=True):
        sp_list = classify_combo_to_species(r)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "event_signature": r["event_signature"],
                "combo_type": r["combo_type"],
                "factor_a": r["factor_a"],
                "factor_b": r["factor_b"],
                "state_a": r["state_a"],
                "state_b": r["state_b"],
                "fused_ic": r["fused_ic"],
                "weight": abs(r["fused_ic"]),  # lift=1.0
                "support": r["support"],
                "stability": r["stability"],
            })

    return pl.DataFrame(rows)


# ============== 多均线趋势检测列 ==============

# 均线窗口 (用户指定: ma5, ma10, ma20, ma30, ma60, ma135)
TREND_MA_WINDOWS = [5, 10, 20, 30, 60, 135]
TREND_SLOPE_LOOKBACK = 3  # 3日斜率: 当前MA vs 3天前MA


def add_trend_columns(df: pl.DataFrame) -> pl.DataFrame:
    """通过多组均线变化判断趋势状态 (替代简单的 close>MA20)

    用户反馈 (2026-07-08):
      "收盘价低于ma20, 不代表趋势就一定向下. 正确做法应通过多组均线
       在一段时间内的相同变化来判断: 最近几天内 ma5/ma10/ma20/ma30/ma60/ma135
       超过50%都是向上的, 那么就是向上趋势."

    计算逻辑:
      1. 6组均线 (MA5, MA10, MA20, MA30, MA60, MA135)
      2. 每组均线的3日斜率: 当前MA值 > 3天前MA值 → 向上
      3. 趋势得分 = 向上均线数 / 总均线数 (范围 0~1)
         - 1.0 = 全部均线向上 (强上升趋势)
         - 0.5 = 一半均线向上 (平衡/震荡)
         - 0.0 = 全部均线向下 (强下降趋势)

    需要的 warmup: MA135 + 3日斜率 = 138 交易日 ≈ 200 自然日

    Returns:
        df 新增列:
          _trend_score: 0.0~1.0 (向上均线比例)
          _trend_up: 得分 > 0.5 (上升趋势, >50%均线向上)
          _strong_trend_up: 得分 >= 0.67 (强上升趋势, >=4/6均线向上)
          _not_limit_up: 日收益率 < 9.5% (备用)
    """
    if "close" not in df.columns:
        return df

    df = df.sort(["symbol", "date"])

    # 1. 计算各组均线
    df = df.with_columns([
        pl.col("close").rolling_mean(w).over("symbol").alias(f"_ma{w}")
        for w in TREND_MA_WINDOWS
    ])

    # 2. 计算每组均线的斜率 (当前 > lookback天前 = 向上=1, 否则=0)
    slope_cols = []
    for w in TREND_MA_WINDOWS:
        ma_col = f"_ma{w}"
        slope_col = f"_slope_ma{w}"
        slope_cols.append(slope_col)
        df = df.with_columns(
            (pl.col(ma_col) > pl.col(ma_col).shift(TREND_SLOPE_LOOKBACK).over("symbol"))
            .cast(pl.Int32).alias(slope_col)
        )

    # 3. 趋势得分 = 向上均线数 / 总均线数 (null视为0=不向上, 仅影响warmup期)
    n_mas = len(TREND_MA_WINDOWS)
    df = df.with_columns(
        (pl.sum_horizontal([pl.col(c).fill_null(0) for c in slope_cols]) / n_mas)
        .cast(pl.Float32).alias("_trend_score")
    )

    # 4. 趋势判断 + 保留 _not_limit_up
    df = df.with_columns([
        (pl.col("_trend_score") > 0.5).alias("_trend_up"),
        (pl.col("_trend_score") >= 4.0 / n_mas).alias("_strong_trend_up"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0) < 0.095).alias("_not_limit_up"),
    ])

    # 清理临时列 (保留 _trend_score 供调试)
    df = df.drop([f"_ma{w}" for w in TREND_MA_WINDOWS] + slope_cols)
    return df


# ============== Mask 列生成 ==============

def generate_combo_masks(df: pl.DataFrame, combo_df: pl.DataFrame) -> pl.DataFrame:
    """为所有筛选的跨周期 combo 生成 boolean mask 列

    Args:
        df: 含日线+60min 因子值 + 分位列的 DataFrame
        combo_df: 筛选后的 combo 表 (含 factor_a, factor_b, state_a, state_b, event_signature)

    Returns:
        df 新增 _mask_{event_signature} 列 (boolean)
    """
    print(f"  生成 {len(combo_df)} 个 combo 的 mask 列...")
    n = 0
    for r in combo_df.iter_rows(named=True):
        sig = r["event_signature"]
        fa, sa = r["factor_a"], r["state_a"]
        fb, sb = r["factor_b"], r["state_b"]
        mask = daily_state_mask(fa, sa) & min60_state_mask(fb, sb)
        df = df.with_columns(mask.cast(pl.Boolean).alias(f"_mask_{sig}"))
        n += 1
        if n % 50 == 0:
            print(f"    {n}/{len(combo_df)} 完成")
    return df


# ============== 物种得分计算 ==============

def compute_cross_species_scores(df: pl.DataFrame,
                                  species_event_map: pl.DataFrame) -> pl.DataFrame:
    """对每只股票每个交易日, 计算各跨周期物种得分

    物种得分 = Σ(触发事件的 weight) / Σ(所有事件的 weight) × sign(物种平均 IC)

    Args:
        df: 含 mask 列的 DataFrame
        species_event_map: 物种 → combo 事件映射

    Returns:
        DataFrame [date, symbol, species_id, species_score, n_triggered, n_total]
    """
    print("\n  计算跨周期物种得分...")

    # 为每个物种收集其事件列表和权重
    species_events = {}
    for r in species_event_map.iter_rows(named=True):
        sp_id = r["species_id"]
        if sp_id not in species_events:
            species_events[sp_id] = {
                "events": [],
                "total_weight": 0.0,
                "sum_ic": 0.0,
                "n_events": 0,
            }
        sig = r["event_signature"]
        mask_col = f"_mask_{sig}"
        species_events[sp_id]["events"].append({
            "signature": sig,
            "mask_col": mask_col,
            "weight": r["weight"],
            "fused_ic": r["fused_ic"],
        })
        species_events[sp_id]["total_weight"] += r["weight"]
        species_events[sp_id]["sum_ic"] += r["fused_ic"]
        species_events[sp_id]["n_events"] += 1

    # 打印物种事件分布
    print(f"\n  跨周期物种事件分布:")
    print(f"  {'species_id':<25} {'n_events':>10} {'total_weight':>14} {'avg_ic':>10} {'ic_dir':>8}")
    print(f"  {'-'*25} {'-'*10} {'-'*14} {'-'*10} {'-'*8}")
    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_dir = "+" if avg_ic > 0 else "-"
        print(f"  {sp_id:<25} {info['n_events']:>10} {info['total_weight']:>14.4f} {avg_ic:>10.4f} {ic_dir:>8}")

    all_scores = []
    t0 = time.time()

    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_sign = 1.0 if avg_ic > 0 else -1.0
        total_weight = info["total_weight"]

        if total_weight <= 0:
            continue

        print(f"\n  计算 {sp_id} 得分 ({info['n_events']} 事件, avg_ic={avg_ic:.4f}, sign={ic_sign})...")

        # 为每个事件计算触发权重
        trigger_cols = []
        for i, ev in enumerate(info["events"]):
            col_name = f"_trig_{sp_id}_{i}"
            mask_col = ev["mask_col"]
            if mask_col not in df.columns:
                print(f"    ⚠ mask 列缺失: {mask_col}, 跳过")
                continue
            df = df.with_columns(
                (pl.col(mask_col).cast(pl.Float32) * float(ev["weight"])).alias(col_name)
            )
            trigger_cols.append(col_name)

        if not trigger_cols:
            print(f"    ✗ 无可用 mask 列, 跳过 {sp_id}")
            continue

        # 物种得分 = sum(trigger_cols) / total_weight × ic_sign
        score_expr = sum(pl.col(c) for c in trigger_cols) / float(total_weight) * ic_sign

        # 多均线趋势过滤 (2026-07-08 V2):
        #   require_strong_trend_up: >=67%均线向上 (强上升趋势, SP_TREND_DIP)
        #   require_trend_up: >50%均线向上 (上升趋势, 排除下跌趋势假信号)
        # 过滤方式: 乘以 boolean (False=0 → 得分归零, 被 >1e-6 过滤排除)
        sp_def = CROSS_SPECIES_DEFINITIONS.get(sp_id, {})
        if sp_def.get("require_strong_trend_up") and "_strong_trend_up" in df.columns:
            score_expr = score_expr * pl.col("_strong_trend_up").cast(pl.Float32)
        elif sp_def.get("require_trend_up") and "_trend_up" in df.columns:
            score_expr = score_expr * pl.col("_trend_up").cast(pl.Float32)

        df = df.with_columns(score_expr.cast(pl.Float32).alias(f"_score_{sp_id}"))

        # 删除临时触发列
        df = df.drop(trigger_cols)

        # 收集得分
        sp_scores = df.select([
            "date", "symbol",
            pl.col(f"_score_{sp_id}").alias("species_score"),
            pl.lit(sp_id).alias("species_id"),
        ]).filter(pl.col("species_score").abs() > 1e-6)
        all_scores.append(sp_scores)

        elapsed = time.time() - t0
        n_active = len(sp_scores)
        print(f"    有效得分行: {n_active} ({elapsed:.1f}s)")

    if not all_scores:
        return pl.DataFrame()

    scores_df = pl.concat(all_scores, how="diagonal_relaxed")
    return scores_df


# ============== Top20 选股 (复用 Phase 4 框架) ==============

def select_top20_per_species(scores_df: pl.DataFrame, top_n: int = 20) -> pl.DataFrame:
    """每个物种每日选 top_n (按 species_score 降序, 选高信号强度股票)

    norm_score 直接使用 species_score (跨物种可比的信号强度):
      species_score = sum(触发事件 weight) / sum(所有事件 weight) × sign(物种平均 IC)
      已归一化到 [-1, 1], 反映物种信号触发强度 × IC 方向, 跨物种可直接比较

    说明 (2026-07-07):
      保留降序选择 (高分=强信号). 之前尝试反转排序选低分股票是错误的 —
      低分股票几乎未触发任何 combo, 等同于无信号随机选股, 整体胜率反而下降.
      下跌市场失效的根因是 species_score 本身 IC 极弱 (0.005~0.010),
      且无 regime 感知. 正确修复方向是 regime 过滤 (见 cross_mp_species.py).
    """
    if scores_df.is_empty():
        return pl.DataFrame()

    n_per_day_species = scores_df.group_by(["date", "species_id"]).len().rename({"len": "n_total"})
    scores_df = scores_df.join(n_per_day_species, on=["date", "species_id"], how="left")

    scores_df = scores_df.with_columns(
        pl.col("species_score").alias("norm_score")
    )

    # 降序选 top_n (高分=强信号优先)
    top20 = scores_df.with_columns(
        pl.col("species_score").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("rank")
    ).filter(pl.col("rank") <= top_n).sort(["date", "species_id", "rank"])

    return top20


def select_final_top20_diverse(top20_df: pl.DataFrame, n_species: int,
                                top_n: int = 20) -> pl.DataFrame:
    """跨物种多样性选股: 每物种等额配额, 去重后补足 (降序, 高分优先)"""
    if top20_df.is_empty():
        return pl.DataFrame()

    quota = max(top_n // n_species, 1)
    print(f"  每物种配额: {quota} (共 {n_species} 物种, 目标 {top_n})")

    candidates = top20_df.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("sp_rank")
    ).filter(pl.col("sp_rank") <= quota)

    candidates = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "symbol"]).alias("_sym_rank")
    ).filter(pl.col("_sym_rank") == 1).drop("_sym_rank")

    final = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("final_rank")
    ).filter(pl.col("final_rank") <= top_n)

    selected_keys = final.select(["date", "symbol"]).unique()
    pool = top20_df.join(
        selected_keys, on=["date", "symbol"], how="anti"
    ).sort(["date", "norm_score"], descending=[False, True])

    n_have = final.group_by("date").len().rename({"len": "n_have"})
    needed_map = n_have.with_columns((top_n - pl.col("n_have")).alias("n_need")).filter(pl.col("n_need") > 0)

    pool = pool.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("_pool_rank")
    )
    pool = pool.join(needed_map.select(["date", "n_need"]), on="date", how="inner")
    pool = pool.join(n_have, on="date", how="left")
    supplement = pool.filter(pl.col("_pool_rank") <= pl.col("n_need"))

    supplement = supplement.with_columns(
        (pl.col("n_have") + pl.col("_pool_rank")).alias("final_rank")
    ).drop(["n_need", "_pool_rank", "n_have"])

    final_cols = ["date", "final_rank", "species_id", "symbol", "species_score", "norm_score"]
    final = final.select(final_cols)
    supplement = supplement.select(final_cols)
    final_all = pl.concat([final, supplement], how="diagonal_relaxed").sort(["date", "final_rank"])

    return final_all


# ============== 主流程 ==============

def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 7: 跨周期物种构建 (日线+60min 协同)")
    print(f"{'='*70}")

    # 1. 加载 Phase 6 的筛选 combo
    print(f"\n[1/6] 加载 Phase 6 筛选的跨周期 combo")
    combo_path = OUTPUT_DIR / "cross_period_combo_screened.parquet"
    combo_df = pl.read_parquet(str(combo_path))
    print(f"  跨周期 combo: {len(combo_df)} 个")

    # 2. 构建物种 → combo 映射
    print(f"\n[2/6] 构建跨周期物种 → combo 映射")
    species_event_map = build_cross_species_event_map(combo_df)
    print(f"  总映射: {len(species_event_map)} 条")

    # 按物种统计
    sp_stats = species_event_map.group_by("species_id").agg(
        pl.len().alias("n_events"),
        pl.col("fused_ic").mean().alias("avg_ic"),
        pl.col("weight").sum().alias("total_weight"),
        pl.col("support").mean().alias("avg_support"),
        pl.col("stability").mean().alias("avg_stab"),
    ).sort("species_id")
    print(f"\n  跨周期物种统计:")
    print(sp_stats)

    # 保存物种定义
    sp_def_path = OUTPUT_DIR / "cross_species_definition.parquet"
    species_event_map.write_parquet(str(sp_def_path))
    print(f"\n  物种定义保存: {sp_def_path}")

    # 3. 加载数据 (日线 CS + 60min EOD CS + 收盘价)
    print(f"\n[3/6] 加载数据")
    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 7)
    print(f"  时间范围: {start_date} ~ {end_date}")

    print(f"  加载日线 CS...")
    daily_cs = load_daily_cs(start_date, end_date, PILOT_FACTORS)
    print(f"  日线 CS: {len(daily_cs)} 行")

    print(f"  加载 60min EOD CS...")
    min60_eod = load_min60_eod(start_date, end_date, PILOT_FACTORS)
    print(f"  60min EOD: {len(min60_eod)} 行")

    print(f"  加载收盘价 + 前向收益 (含 MA135 warmup)...")
    closes_warmup_start = start_date - timedelta(days=300)  # MA135+3日斜率≈138交易日
    closes = load_close_prices(closes_warmup_start, end_date)

    # join (含 close 列用于多均线趋势检测)
    df = closes.select(["date", "symbol", "close"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df)} 行")

    # 添加多均线趋势检测列 (2026-07-08 V2: MA5/10/20/30/60/135 趋势得分)
    df = add_trend_columns(df)
    print(f"  多均线趋势检测列已添加 (_trend_up, _strong_trend_up, _trend_score)")

    # 4. 添加分位列 + 生成 mask
    print(f"\n[4/6] 添加 rolling 分位列 + 生成 combo mask")
    for factor in PILOT_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    print(f"  分位列完成 (日线 120日, 60min 20日)")

    df = generate_combo_masks(df, combo_df)
    mask_cols = [c for c in df.columns if c.startswith("_mask_")]
    print(f"  生成 {len(mask_cols)} 个 mask 列")

    # 5. 计算物种得分
    print(f"\n[5/6] 计算跨周期物种得分")
    scores_df = compute_cross_species_scores(df, species_event_map)

    if scores_df.is_empty():
        print("  ✗ 无有效得分")
        return

    # 删除 mask 列和分位列释放内存
    cols_to_drop = [c for c in df.columns if c.startswith("_mask_") or c.startswith("_d_p")
                    or c.startswith("_m_p") or c.startswith("_d_delta") or c.startswith("_m_delta")]
    df = df.drop(cols_to_drop)
    import gc
    gc.collect()

    # 保存得分
    scores_path = OUTPUT_DIR / "cross_species_scores.parquet"
    scores_df.write_parquet(str(scores_path))
    print(f"\n  得分保存: {scores_path} ({len(scores_df)} 行)")

    # 得分分布
    print(f"\n  跨周期物种得分分布:")
    score_stats = scores_df.group_by("species_id").agg(
        pl.len().alias("n_rows"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("species_score").std().alias("std_score"),
        pl.col("species_score").min().alias("min_score"),
        pl.col("species_score").max().alias("max_score"),
    ).sort("species_id")
    print(score_stats)

    # 6. 选 top20
    print(f"\n[6/6] 每日每物种选 Top20 (物种内 rank 归一化)")
    top20_df = select_top20_per_species(scores_df, top_n=20)
    top20_path = OUTPUT_DIR / "cross_species_top20.parquet"
    top20_df.write_parquet(str(top20_path))
    print(f"  Top20 保存: {top20_path} ({len(top20_df)} 行)")

    n_dates = top20_df["date"].n_unique()
    n_species = top20_df["species_id"].n_unique()
    print(f"  覆盖: {n_dates} 个交易日 × {n_species} 个物种")

    # 物种 top20 数量分布
    print(f"\n  各物种 top20 数量:")
    sp_top20_stats = top20_df.group_by("species_id").agg(
        pl.len().alias("n_top20"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("norm_score").mean().alias("avg_norm_score"),
    ).sort("species_id")
    print(sp_top20_stats)

    # 跨物种多样性选股
    print(f"\n  跨物种多样性选股:")
    final_top20 = select_final_top20_diverse(top20_df, n_species=n_species, top_n=20)

    final_path = OUTPUT_DIR / "cross_final_top20.parquet"
    final_top20.write_parquet(str(final_path))
    print(f"  最终 Top20 保存: {final_path} ({len(final_top20)} 行)")

    # 最终 top20 物种分布
    print(f"\n  最终 Top20 物种分布:")
    final_sp_dist = final_top20.group_by("species_id").agg(
        pl.len().alias("n"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("norm_score").mean().alias("avg_norm_score"),
    ).sort("n", descending=True)
    print(final_sp_dist)

    # 样本预览
    latest_date = final_top20["date"].max()
    print(f"\n{'='*80}")
    print(f" 最新交易日 ({latest_date}) 跨周期物种 Top20")
    print(f"{'='*80}")
    print(f"  {'rank':>4} {'symbol':>10} {'species_id':<25} {'score':>10} {'norm':>8}")
    print(f"  {'-'*4} {'-'*10} {'-'*25} {'-'*10} {'-'*8}")
    latest = final_top20.filter(pl.col("date") == latest_date).head(20)
    for r in latest.iter_rows(named=True):
        print(f"  {r['final_rank']:>4} {r['symbol']:>10} {r['species_id']:<25} {r['species_score']:>10.4f} {r['norm_score']:>8.4f}")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
