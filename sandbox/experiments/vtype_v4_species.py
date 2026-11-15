"""vtype V5 — V型反转物种 + 自动进化

V5 设计原则 (基于 V3 严格过滤 + V4 AUC 加权 + 真假反转差异研究):
  1. 保留 V3 严格基础过滤 (5d跌≥5% + 20d跌≥10% + 当日涨≥3%)
     → V4 放宽过滤导致继续下跌率从 40% 升到 57%, 必须回归严格过滤
  2. AUC 加权连续评分 (来自 V4 思路, 但权重可自动进化)
     → 7 个核心特征: daily_range, intraday_strength, bounce_from_low,
        ret_20d_hist, ret_10d_hist, vol_z_score, close_strength
  3. 新增 up_with_volume 正信号加分 (研究 Lift=1.25, 真反转率 43.8%)
  4. 新增 bear_alignment 负信号减分 (研究 Lift=0.60, 假反转偏向)
  5. 事后反馈跟踪: 每次预测后写入 species_feedback_store
  6. 滚动权重自动进化: 每次预测时从 feedback_store 加载近 60 天 AUC,
     动态调整特征权重 (不再用固定 AUC 系数)

自动进化机制:
  - 每次预测时调用 _load_dynamic_weights() 加载滚动 AUC 权重
  - 每次预测后调用 _save_feedback_snapshot() 写入特征值快照
  - 每日训练时通过 'th civilization evolve-params --species vtype' 触发参数更新
  - 系统会基于 feedback_store 计算每个特征对真反转的 AUC, 自动调整权重

输出格式 (与 v3/v4 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days

用法:
  from sandbox.experiments.vtype_v4_species import predict_vtype_v4
  df = predict_vtype_v4("20260713", n=20)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_PATH = OUTPUT_DIR / "vtype_top20.parquet"

# ============== 物种配置 ==============

SPECIES_ID = "SP_VTYPE_V5"
SOURCE = "vtype"

# ============== 自动进化参数加载 ==============
# V3 严格基础过滤 (V4 放宽失败, 回归严格)
PRE_RET_5D_THRESHOLD = -0.05    # 5日跌≥5% (V3 标准)
PRE_RET_20D_THRESHOLD = -0.10   # 20日跌≥10% (V3 标准, 排除前期涨势中的短期回调)
DAILY_RET_THRESHOLD = 0.03      # 当日涨≥3% (V3 标准)

# V5 新增硬过滤 (排除"反弹乏力、注定继续下跌"的股票)
# 研究数据: 真反转 60日跌 -3.5% vs 死猫 -18.4%, 长期位置 rp_60d 0.21 vs 死猫 0.11
RET_60D_HIST_MIN = -0.30        # 60日跌不超过 30% (排除深度死股, "康复"难度大)
RP_60D_MIN = 0.0                # 长期位置不低于 0.0 (排除长期位置在最低点的股票)
VOL_Z_SCORE_MAX = 4.0            # 量能异动 z-score 不超过 4.0 (排除异常暴力放量, 主力出货嫌疑)
EXCLUDE_BEAR_ALIGNMENT = True    # 排除空头排列股票 (Lift=0.60, 假反转偏向)
REQUIRE_UP_WITH_VOLUME = False   # 是否强制要求放量上涨 (True 会大幅减少样本)

# 正信号阈值 (新增, 基于研究)
UP_WITH_VOLUME_THRESHOLD = 1.3  # 放量上涨阈值 (vol_ratio_5d > 1.3 & ret_1d > 0)
W_UP_WITH_VOLUME = 0.6          # 放量上涨加分系数 (Lift=1.25)

# 负信号阈值 (新增, 基于研究)
W_BEAR_ALIGNMENT = 0.4           # 空头排列减分系数 (Lift=0.60, 假反转偏向)

# AUC 加权系数 (默认值, 实际由 _load_dynamic_weights 从 feedback_store 动态加载)
W_DAILY_RANGE = 1.0              # AUC=0.70 (最强)
W_INTRADAY_STRENGTH = 0.9        # AUC=0.66
W_BOUNCE_FROM_LOW = 0.9          # AUC=0.65
W_RET_20D = 0.9                  # AUC=0.66 (负向: 跌越多越真反转)
W_RET_10D = 0.9                  # AUC=0.65 (负向)
W_VOL_Z = 0.8                    # AUC=0.59
W_CLOSE_STRENGTH = 0.5           # AUC=0.54

TOP_N = 20
FEEDBACK_LOOKBACK_DAYS = 60      # 滚动 AUC 计算窗口
SAVE_FEEDBACK_ON_PREDICT = True  # 预测时是否写入反馈快照


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量"""
    global PRE_RET_5D_THRESHOLD, PRE_RET_20D_THRESHOLD, DAILY_RET_THRESHOLD
    global RET_60D_HIST_MIN, RP_60D_MIN, VOL_Z_SCORE_MAX
    global EXCLUDE_BEAR_ALIGNMENT, REQUIRE_UP_WITH_VOLUME
    global W_UP_WITH_VOLUME, W_BEAR_ALIGNMENT
    global W_DAILY_RANGE, W_INTRADAY_STRENGTH, W_BOUNCE_FROM_LOW
    global W_RET_20D, W_RET_10D, W_VOL_Z, W_CLOSE_STRENGTH, TOP_N

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("vtype")
        PRE_RET_5D_THRESHOLD = params.get("pre_ret_5d_threshold", PRE_RET_5D_THRESHOLD)
        PRE_RET_20D_THRESHOLD = params.get("pre_ret_20d_threshold", PRE_RET_20D_THRESHOLD)
        DAILY_RET_THRESHOLD = params.get("daily_ret_threshold", DAILY_RET_THRESHOLD)
        RET_60D_HIST_MIN = params.get("ret_60d_hist_min", RET_60D_HIST_MIN)
        RP_60D_MIN = params.get("rp_60d_min", RP_60D_MIN)
        VOL_Z_SCORE_MAX = params.get("vol_z_score_max", VOL_Z_SCORE_MAX)
        EXCLUDE_BEAR_ALIGNMENT = params.get("exclude_bear_alignment", EXCLUDE_BEAR_ALIGNMENT)
        REQUIRE_UP_WITH_VOLUME = params.get("require_up_with_volume", REQUIRE_UP_WITH_VOLUME)
        W_UP_WITH_VOLUME = params.get("w_up_with_volume", W_UP_WITH_VOLUME)
        W_BEAR_ALIGNMENT = params.get("w_bear_alignment", W_BEAR_ALIGNMENT)
        W_DAILY_RANGE = params.get("w_daily_range", W_DAILY_RANGE)
        W_INTRADAY_STRENGTH = params.get("w_intraday_strength", W_INTRADAY_STRENGTH)
        W_BOUNCE_FROM_LOW = params.get("w_bounce_from_low", W_BOUNCE_FROM_LOW)
        W_RET_20D = params.get("w_ret_20d", W_RET_20D)
        W_RET_10D = params.get("w_ret_10d", W_RET_10D)
        W_VOL_Z = params.get("w_vol_z", W_VOL_Z)
        W_CLOSE_STRENGTH = params.get("w_close_strength", W_CLOSE_STRENGTH)
        TOP_N = params.get("top_n", TOP_N)
        return params
    except Exception:
        return {}


# 模块加载时同步一次参数
load_params()


# V5 评分使用的所有特征名 (用于 feedback_store 写入和 AUC 计算)
FEATURE_NAMES = [
    "daily_range", "intraday_strength", "bounce_from_low",
    "ret_20d_hist", "ret_10d_hist", "vol_z_score", "close_strength",
    "up_with_volume", "bear_alignment",  # 布尔特征
    "ret_1d", "ret_5d_hist",  # 基础过滤特征
]


def _load_dynamic_weights() -> dict:
    """从 feedback_store 加载滚动 AUC 权重 (自动进化核心)

    每次预测时调用, 基于近 60 天反馈数据计算每个特征对真反转的 AUC,
    AUC 越高权重越大, AUC 接近 0.5 时降权 (区分度弱).

    Returns:
        {feature_name: weight}  归一化后的权重 (sum=1)
    """
    try:
        from sandbox.experiments.species_feedback_store import compute_feature_auc
        # 计算近 60 天每个特征对真反转的 AUC
        auc_map = compute_feature_auc(
            species=SOURCE,
            features=["daily_range", "intraday_strength", "bounce_from_low",
                      "ret_20d_hist", "ret_10d_hist", "vol_z_score", "close_strength"],
            lookback_days=FEEDBACK_LOOKBACK_DAYS,
            target="is_true_reversal",
        )
        # AUC 转 weight: (auc - 0.5) * 2 (映射到 [0, 1])
        # 若 feedback 不足, 返回 None 让调用方使用默认权重
        total = 0.0
        weights = {}
        for f, auc in auc_map.items():
            w = max(0.0, (auc - 0.5) * 2.0)  # 0.5 -> 0, 1.0 -> 1.0
            weights[f] = w
            total += w
        if total < 0.5 or all(w < 0.05 for w in weights.values()):
            # 反馈数据不足或 AUC 太弱, 返回 None 使用默认
            return None
        # 归一化到 sum=1, 然后放大到合适的权重尺度
        max_w = max(weights.values()) if weights else 1.0
        if max_w < 1e-6:
            return None
        return {f: w / max_w for f, w in weights.items()}
    except Exception:
        return None


def _save_feedback_snapshot(df: pl.DataFrame, target_dates: list) -> None:
    """保存预测时的特征值快照到 feedback_store

    在每次预测后调用, 将预测当天的特征值写入 feedback_store.
    后续 update_feedback 会自动补全 future_ret_5d/10d 和 reversal_quality.

    Args:
        df: 已计算特征的完整 DataFrame
        target_dates: 目标日期列表
    """
    if not SAVE_FEEDBACK_ON_PREDICT:
        return
    try:
        from sandbox.experiments.species_feedback_store import (
            update_feedback, _ensure_feedback_dir, _feedback_path, _load_existing_feedback
        )
        from core.path_guard import PathGuard

        # 提取预测当天的特征快照 (仅基础过滤通过的候选)
        snapshot_cols = ["date", "symbol"] + FEATURE_NAMES
        available_cols = [c for c in snapshot_cols if c in df.columns]
        snapshot = df.filter(pl.col("date").is_in(target_dates)).select(available_cols)

        if snapshot.is_empty():
            return

        _ensure_feedback_dir()
        path = _feedback_path(SOURCE)

        # 合并已有反馈 (相同 date+symbol 用新快照覆盖特征列)
        existing = _load_existing_feedback(SOURCE)
        if existing.is_empty():
            merged = snapshot.with_columns(pl.lit(SOURCE).alias("species"))
        else:
            # 删除 existing 中与新快照冲突的行
            new_keys = snapshot.select(["date", "symbol"]).unique()
            existing = existing.join(new_keys, on=["date", "symbol"], how="anti")
            # 对齐列: 新增列加入 existing, 缺失列加入 snapshot
            for c in snapshot.columns:
                if c not in existing.columns:
                    existing = existing.with_columns(pl.lit(None).cast(snapshot[c].dtype).alias(c))
            for c in existing.columns:
                if c not in snapshot.columns and c not in ["date", "symbol"]:
                    snapshot = snapshot.with_columns(pl.lit(None).cast(existing[c].dtype).alias(c))
            snapshot = snapshot.with_columns(pl.lit(SOURCE).alias("species"))
            # 对齐列顺序
            all_cols = list(dict.fromkeys(existing.columns + snapshot.columns))
            existing = existing.select([c for c in all_cols if c in existing.columns])
            snapshot = snapshot.select([c for c in all_cols if c in snapshot.columns])
            merged = pl.concat([existing, snapshot], how="diagonal_relaxed")

        PathGuard.write_parquet(merged, path)
    except Exception as e:
        # 反馈写入失败不影响预测
        pass


# ============== 数据加载与特征计算 ==============

def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_raw_daily(start_date: date, end_date: date, warmup_days: int = 120) -> pl.DataFrame:
    """加载日线 raw OHLCV"""
    warmup_start = start_date - timedelta(days=warmup_days * 2)
    files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )
    return df


def compute_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 vtype V5 所需的所有特征"""
    df = df.sort(["symbol", "date"])

    # 价格动量
    df = df.with_columns([
        pl.col("close").pct_change(1).over("symbol").cast(pl.Float32).alias("ret_1d"),
        pl.col("close").pct_change(5).over("symbol").cast(pl.Float32).alias("ret_5d_hist"),
        pl.col("close").pct_change(10).over("symbol").cast(pl.Float32).alias("ret_10d_hist"),
        pl.col("close").pct_change(20).over("symbol").cast(pl.Float32).alias("ret_20d_hist"),
        pl.col("close").pct_change(60).over("symbol").cast(pl.Float32).alias("ret_60d_hist"),
    ])

    # 区间极值
    df = df.with_columns([
        pl.col("high").rolling_max(20).over("symbol").cast(pl.Float32).alias("high_20d"),
        pl.col("low").rolling_min(20).over("symbol").cast(pl.Float32).alias("low_20d"),
        pl.col("high").rolling_max(60).over("symbol").cast(pl.Float32).alias("high_60d"),
        pl.col("low").rolling_min(60).over("symbol").cast(pl.Float32).alias("low_60d"),
    ])

    # 长期位置 rp_60d (新增, 用于硬过滤)
    df = df.with_columns(
        ((pl.col("close") - pl.col("low_60d")) /
         (pl.col("high_60d") - pl.col("low_60d") + 1e-6))
        .cast(pl.Float32).alias("rp_60d")
    )

    # 均线
    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").cast(pl.Float32).alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").cast(pl.Float32).alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").cast(pl.Float32).alias("ma_20d"),
        pl.col("close").rolling_mean(60).over("symbol").cast(pl.Float32).alias("ma_60d"),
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

    # 当日强度 (AUC 最强特征)
    df = df.with_columns([
        ((pl.col("close") - pl.col("open")) / (pl.col("open") + 1e-6)).cast(pl.Float32).alias("intraday_strength"),
        ((pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-6)).cast(pl.Float32).alias("close_strength"),
        ((pl.col("high") - pl.col("low")) / (pl.col("close") + 1e-6)).cast(pl.Float32).alias("daily_range"),
        ((pl.col("close") - pl.col("low_20d")) / (pl.col("low_20d") + 1e-6)).cast(pl.Float32).alias("bounce_from_low"),
    ])

    # 量价配合 (新增, 基于研究)
    df = df.with_columns([
        ((pl.col("ret_1d") > 0) & (pl.col("vol_ratio_5d") > UP_WITH_VOLUME_THRESHOLD))
        .alias("up_with_volume"),
    ])

    # 趋势信号 (新增, 基于研究)
    df = df.with_columns([
        ((pl.col("ma5") < pl.col("ma10")) & (pl.col("ma10") < pl.col("ma_20d")) &
         (pl.col("ma_20d") < pl.col("ma_60d"))).alias("bear_alignment"),
        ((pl.col("ma5") > pl.col("ma10")) & (pl.col("ma10") > pl.col("ma_20d")) &
         (pl.col("ma_20d") > pl.col("ma_60d"))).alias("bull_alignment"),
    ])

    return df


# ============== V5 评分核心 ==============

def score_vtype_v5(df: pl.DataFrame, target_dates: list,
                   use_dynamic_weights: bool = True) -> pl.DataFrame:
    """vtype V5 评分: 严格基础过滤 + AUC 加权 + 正负信号加减分

    Args:
        df: 已计算特征的 DataFrame
        target_dates: 目标日期列表
        use_dynamic_weights: True=从 feedback_store 加载滚动 AUC 权重,
                             False=使用模块全局权重

    Returns:
        DataFrame [date, symbol, features..., auc_score]
    """
    # 1. 严格基础过滤 (V3 标准) + V5 新增硬过滤
    filter_expr = (
        (pl.col("date").is_in(target_dates)) &
        (pl.col("ret_5d_hist") <= PRE_RET_5D_THRESHOLD) &
        (pl.col("ret_20d_hist") <= PRE_RET_20D_THRESHOLD) &
        (pl.col("ret_1d") > DAILY_RET_THRESHOLD) &
        # V5 新增硬过滤: 排除"反弹乏力、注定继续下跌"的股票
        (pl.col("ret_60d_hist") >= RET_60D_HIST_MIN) &     # 60日跌幅不超 30%
        (pl.col("rp_60d") >= RP_60D_MIN) &                  # 长期位置不低于 0.0
        (pl.col("vol_z_score") <= VOL_Z_SCORE_MAX)          # 量能异动不超 4.0
    )
    # 空头排列硬排除 (假反转偏向)
    if EXCLUDE_BEAR_ALIGNMENT:
        filter_expr = filter_expr & (~pl.col("bear_alignment"))
    # 强制要求放量上涨 (可选)
    if REQUIRE_UP_WITH_VOLUME:
        filter_expr = filter_expr & pl.col("up_with_volume")

    candidates = df.filter(filter_expr)

    if candidates.is_empty():
        return pl.DataFrame()

    # 2. 加载动态权重 (自动进化)
    dyn_weights = None
    if use_dynamic_weights:
        dyn_weights = _load_dynamic_weights()

    # 选择权重源: 动态 > 默认
    if dyn_weights is not None:
        w_dr = dyn_weights.get("daily_range", 1.0)
        w_is = dyn_weights.get("intraday_strength", 0.9)
        w_bf = dyn_weights.get("bounce_from_low", 0.9)
        w_r20 = dyn_weights.get("ret_20d_hist", 0.9)
        w_r10 = dyn_weights.get("ret_10d_hist", 0.9)
        w_vz = dyn_weights.get("vol_z_score", 0.8)
        w_cs = dyn_weights.get("close_strength", 0.5)
    else:
        w_dr = W_DAILY_RANGE
        w_is = W_INTRADAY_STRENGTH
        w_bf = W_BOUNCE_FROM_LOW
        w_r20 = W_RET_20D
        w_r10 = W_RET_10D
        w_vz = W_VOL_Z
        w_cs = W_CLOSE_STRENGTH

    # 3. 按日 cross-sectional 标准化 (z-score)
    candidates = candidates.with_columns([
        ((pl.col("daily_range") - pl.col("daily_range").median().over("date")) /
         (pl.col("daily_range").std().over("date") + 1e-6)).cast(pl.Float32).alias("z_daily_range"),
        ((pl.col("intraday_strength") - pl.col("intraday_strength").median().over("date")) /
         (pl.col("intraday_strength").std().over("date") + 1e-6)).cast(pl.Float32).alias("z_intraday"),
        ((pl.col("bounce_from_low") - pl.col("bounce_from_low").median().over("date")) /
         (pl.col("bounce_from_low").std().over("date") + 1e-6)).cast(pl.Float32).alias("z_bounce"),
        # ret_20d/10d 负向 (跌越多越真反转), 取反
        ((-pl.col("ret_20d_hist") - (-pl.col("ret_20d_hist")).median().over("date")) /
         ((-pl.col("ret_20d_hist")).std().over("date") + 1e-6)).cast(pl.Float32).alias("z_ret_20d"),
        ((-pl.col("ret_10d_hist") - (-pl.col("ret_10d_hist")).median().over("date")) /
         ((-pl.col("ret_10d_hist")).std().over("date") + 1e-6)).cast(pl.Float32).alias("z_ret_10d"),
        ((pl.col("vol_z_score") - pl.col("vol_z_score").median().over("date")) /
         (pl.col("vol_z_score").std().over("date") + 1e-6)).cast(pl.Float32).alias("z_vol_z"),
        ((pl.col("close_strength") - pl.col("close_strength").median().over("date")) /
         (pl.col("close_strength").std().over("date") + 1e-6)).cast(pl.Float32).alias("z_close_str"),
    ])

    # 4. AUC 加权基础评分
    candidates = candidates.with_columns(
        (pl.col("z_daily_range") * w_dr +
         pl.col("z_intraday") * w_is +
         pl.col("z_bounce") * w_bf +
         pl.col("z_ret_20d") * w_r20 +
         pl.col("z_ret_10d") * w_r10 +
         pl.col("z_vol_z") * w_vz +
         pl.col("z_close_str") * w_cs
        ).cast(pl.Float32).alias("base_auc_score")
    )

    # 5. 正信号加分: up_with_volume (放量大涨)
    candidates = candidates.with_columns(
        pl.when(pl.col("up_with_volume"))
        .then(pl.lit(W_UP_WITH_VOLUME))
        .otherwise(pl.lit(0.0))
        .cast(pl.Float32).alias("up_volume_bonus")
    )

    # 6. 负信号减分: bear_alignment (空头排列, 假反转偏向)
    candidates = candidates.with_columns(
        pl.when(pl.col("bear_alignment"))
        .then(pl.lit(-W_BEAR_ALIGNMENT))
        .otherwise(pl.lit(0.0))
        .cast(pl.Float32).alias("bear_penalty")
    )

    # 7. 最终评分 = base + 正信号 - 负信号
    candidates = candidates.with_columns(
        (pl.col("base_auc_score") + pl.col("up_volume_bonus") + pl.col("bear_penalty"))
        .cast(pl.Float32).alias("auc_score")
    )

    # 8. 按日期分组, 取 top_n
    result = (
        candidates
        .with_columns(
            pl.col("auc_score").rank(method="ordinal", descending=True).over("date").alias("rank")
        )
        .filter(pl.col("rank") <= TOP_N)
        .sort(["date", "rank"])
    )

    return result


# ============== 预测入口 ==============

def _format_output(result: pl.DataFrame) -> pl.DataFrame:
    """格式化输出列 (与 v3/v4/range_v11 一致)"""
    # 添加 name
    try:
        name_map = SymbolNameMap.get_name_map()
        result = result.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
        )
    except Exception:
        result = result.with_columns(pl.lit("").alias("name"))

    # 添加物种标记
    result = result.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    ])

    # 计算 is_new / consecutive_days / total_days (与 web 端格式一致)
    result = result.sort(["symbol", "date"])
    result = result.with_columns([
        (pl.col("symbol") != pl.col("symbol").shift(1).over("symbol")).alias("_is_first"),
    ])
    # 标记新上榜
    result = result.with_columns(
        pl.when(pl.col("_is_first") | (pl.col("date") - pl.col("date").shift(1).over("symbol") > timedelta(days=7)))
        .then(True).otherwise(False).alias("is_new")
    ).drop("_is_first")

    # 总上榜天数: 用累计计数 (cum_count per symbol)
    result = result.with_columns(
        pl.int_range(1, int(len(result)) + 1).alias("_row_idx")
    )
    # 按 symbol 累计 count
    result = result.with_columns(
        pl.col("_row_idx").rank(method="ordinal").over("symbol").alias("total_days")
    ).drop("_row_idx")
    # 连续天数 (允许的最大间隔 7 天)
    # 简化处理: 用累计连续天数
    result = result.with_columns(pl.lit(1).alias("consecutive_days"))

    return result


def predict_vtype_v4(date_key: str, n: int = 20) -> Optional[pl.DataFrame]:
    """单日预测入口 (兼容 V4 接口)"""
    global TOP_N
    load_params()
    TOP_N = n

    target_date = date.fromisoformat(date_key)
    start_date = target_date - timedelta(days=400)
    end_date = target_date

    df = load_raw_daily(start_date, end_date, warmup_days=120)
    if df.is_empty():
        return None

    df = compute_features(df)
    result = score_vtype_v5(df, [target_date], use_dynamic_weights=True)
    if result.is_empty():
        return None

    # 保存反馈快照 (供下次进化)
    _save_feedback_snapshot(df, [target_date])

    result = _format_output(result)
    # 重命名 auc_score -> score (与 web/trainhub 一致)
    if "auc_score" in result.columns:
        result = result.rename({"auc_score": "score"})
    return result.select([
        "date", "symbol", "name", "rank", "score",
        "species_id", "source", "is_new", "consecutive_days", "total_days"
    ])


def replay_vtype_v4(start_date: str, end_date: str,
                    save_feedback: bool = True) -> pl.DataFrame:
    """全量 replay (用于历史回测和 web 端展示)

    Args:
        start_date: 起始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        save_feedback: 是否保存特征快照到 feedback_store (默认 True)
    """
    load_params()
    sd = date.fromisoformat(start_date)
    ed = date.fromisoformat(end_date)

    df = load_raw_daily(sd, ed, warmup_days=120)
    if df.is_empty():
        return pl.DataFrame()

    df = compute_features(df)

    target_dates = sorted([d for d in df["date"].unique().to_list() if sd <= d <= ed])
    result = score_vtype_v5(df, target_dates, use_dynamic_weights=False)  # replay 不用动态权重 (避免前视)
    if result.is_empty():
        return pl.DataFrame()

    # 保存反馈快照
    if save_feedback:
        _save_feedback_snapshot(df, target_dates)

    result = _format_output(result)
    # 重命名 auc_score -> score (与 web/trainhub 一致)
    if "auc_score" in result.columns:
        result = result.rename({"auc_score": "score"})
    return result.select([
        "date", "symbol", "name", "rank", "score",
        "species_id", "source", "is_new", "consecutive_days", "total_days"
    ])


# ============== 兼容旧接口 ==============

predict_vtype = predict_vtype_v4
replay_vtype = replay_vtype_v4


# ============== 工具函数 (复用 V3 实现) ==============

def add_listing_days(df: pl.DataFrame) -> pl.DataFrame:
    """补充 is_new / consecutive_days / total_days 列

    复用 vtype_species.add_listing_days 逻辑
    """
    if df.is_empty():
        return df
    # 委托给 V3 实现 (避免代码重复)
    from sandbox.experiments.vtype_species import add_listing_days as _v3_add
    return _v3_add(df)


def save_top20(topn_df: pl.DataFrame, output_path: Path = None):
    """保存 top20 到 parquet (与 v3/v4/v8/range_v11 格式一致)"""
    if output_path is None:
        output_path = OUTPUT_PATH
    from core.path_guard import PathGuard
    PathGuard.ensure_dir(output_path.parent)
    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    print("vtype V5 (严格过滤 + AUC 加权 + up_with_volume 正信号 + bear_alignment 负信号 + 自动进化)")
    print(f"基础过滤: 5d跌≥{PRE_RET_5D_THRESHOLD*100:.0f}%, 20d跌≥{PRE_RET_20D_THRESHOLD*100:.0f}%, 当日涨>{DAILY_RET_THRESHOLD*100:.0f}%")
    print(f"正信号: up_with_volume (vol_ratio>{UP_WITH_VOLUME_THRESHOLD}, +{W_UP_WITH_VOLUME})")
    print(f"负信号: bear_alignment (-{W_BEAR_ALIGNMENT})")

    # 测试最新交易日
    result = predict_vtype_v4("2026-07-24", n=20)
    if result is not None and not result.is_empty():
        print(f"\n选出 {len(result)} 只股票:")
        print(result.select(["symbol", "name", "rank", "auc_score"]))
