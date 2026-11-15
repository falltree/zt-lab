"""DXQR/ZLCC 状态信号公共模块

基于 2022-2026 全文明复盘分析发现的跨文明通用信号规律:
  - 正信号: qd[80,100)+jqd↑, ZLCC排列翻转, ZLCC穿0, ZLCC全↑
  - 负信号: 60min qd&jqd过热, ZLCC上升个数<=1

使用方式:
  from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals

  # 在 predict 函数的 fusion_score 计算后:
  merged = apply_dxqr_zlcc_signals(merged, df, target_dt)
  # merged 新增 dxqr_zlcc_boost, signal_type 列, fusion_score 已叠加 boost
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

from datetime import date
from typing import Optional

import polars as pl


# ============== 信号配置 ==============
LOOKBACK = 5  # 前5日方向对比

_DXQR_FACTORS = ["qd", "sd", "jqd", "jsd"]
_ZLCC_FACTORS = ["zl1", "zl2", "zl3", "zl6", "zl12"]

# 强正信号 (T+5 上涨率 > 35%, Δ基准 > +5%)
SIGNAL_STRONG_QD80_JQDUP_ZLFLIP = 0.12
SIGNAL_STRONG_SD50_QD90_JQDUP_ZLFLIP = 0.12

# 中等正信号 (T+5 上涨率 30~35%, Δ基准 +2~5%)
SIGNAL_MED_QD80_JQDUP = 0.06
SIGNAL_MED_QD80_JQDUP_ZLALLUP = 0.07
SIGNAL_MED_ZLFLIP = 0.05
SIGNAL_MED_ZL_CROSS0 = 0.05  # ZLCC穿0 (reversal文明的最强信号)

# 60分钟叠加正信号
SIGNAL_M60_OVERLAY_STRONG = 0.08
SIGNAL_M60_OVERLAY_MED = 0.04

# 过滤信号 (T+5 上涨率 < 28%, Δ基准 < -1.5%)
SIGNAL_FILTER_ZL_DOWN = -0.06
SIGNAL_FILTER_M60_OVERHEAT = -0.05


def compute_dxqr_zlcc_signals(
    df: pl.DataFrame,
    target_dt: Optional[date] = None,
    daily_prefix: str = "",
    m60_prefix: str = "m60_",
) -> pl.DataFrame:
    """计算 DXQR/ZLCC 状态信号加分

    Args:
        df: 含 warmup 历史的 CS+OHLCV+m60 DataFrame
        target_dt: 目标日期 (None 时计算 df 中所有日期)
        daily_prefix: 日线因子列名前缀 (如 "d_" 表示 d_qd, d_sd 等)
        m60_prefix: 60分钟因子列名前缀 (如 "m60_" 或 "m_")

    Returns:
        DataFrame [symbol, dxqr_zlcc_boost, signal_type] (+ date 如果 target_dt=None)
    """
    if df.is_empty():
        return pl.DataFrame({"symbol": [], "dxqr_zlcc_boost": [], "signal_type": []})

    df_sorted = df.sort(["symbol", "date"])

    # 计算前N日因子值
    for f in _DXQR_FACTORS + _ZLCC_FACTORS:
        col_name = f"{daily_prefix}{f}"
        if col_name in df_sorted.columns:
            df_sorted = df_sorted.with_columns(
                pl.col(col_name).shift(LOOKBACK).over("symbol").alias(f"_prev_{f}")
            )

    # 过滤到目标日期 (或保留全部)
    if target_dt is not None:
        day_data = df_sorted.filter(pl.col("date") == target_dt)
    else:
        day_data = df_sorted
    if day_data.is_empty():
        return pl.DataFrame({"symbol": [], "dxqr_zlcc_boost": [], "signal_type": []})

    # DXQR 方向 (阈值 0.5)
    for f in _DXQR_FACTORS:
        col_name = f"{daily_prefix}{f}"
        prev_col = f"_prev_{f}"
        if col_name in day_data.columns and prev_col in day_data.columns:
            diff = pl.col(col_name) - pl.col(prev_col)
            day_data = day_data.with_columns(
                pl.when(diff > 0.5).then(1).when(diff < -0.5).then(-1).otherwise(0).alias(f"{f}_d_dir")
            )
        else:
            day_data = day_data.with_columns(pl.lit(0).alias(f"{f}_d_dir"))

    # ZLCC 方向 (阈值 0.02)
    for f in _ZLCC_FACTORS:
        col_name = f"{daily_prefix}{f}"
        prev_col = f"_prev_{f}"
        if col_name in day_data.columns and prev_col in day_data.columns:
            diff = pl.col(col_name) - pl.col(prev_col)
            day_data = day_data.with_columns(
                pl.when(diff > 0.02).then(1).when(diff < -0.02).then(-1).otherwise(0).alias(f"{f}_d_dir")
            )
        else:
            day_data = day_data.with_columns(pl.lit(0).alias(f"{f}_d_dir"))

    # ZLCC 排列翻转
    zl1_col = f"{daily_prefix}zl1"
    zl2_col = f"{daily_prefix}zl2"
    zl3_col = f"{daily_prefix}zl3"
    has_prev_zl = all(f"_prev_{f}" in day_data.columns for f in ["zl1", "zl2", "zl3"])
    has_zl = all(c in day_data.columns for c in [zl1_col, zl2_col, zl3_col])

    if has_prev_zl and has_zl:
        day_data = day_data.with_columns(
            (
                ((pl.col("_prev_zl1") <= pl.col("_prev_zl2")) |
                 (pl.col("_prev_zl2") <= pl.col("_prev_zl3"))) &
                (pl.col(zl1_col) > pl.col(zl2_col)) & (pl.col(zl2_col) > pl.col(zl3_col))
            ).alias("zl_d_align_flip_bull")
        )
    else:
        day_data = day_data.with_columns(pl.lit(False).alias("zl_d_align_flip_bull"))

    # ZLCC 上升个数
    zl_dir_cols = [f"{f}_d_dir" for f in _ZLCC_FACTORS]
    day_data = day_data.with_columns(
        pl.sum_horizontal([pl.col(c) > 0 for c in zl_dir_cols]).alias("zl_d_up_count")
    )
    day_data = day_data.with_columns(
        (pl.col("zl_d_up_count") == 5).alias("zl_d_all_up")
    )

    # ZLCC 穿0
    cross0_cols = []
    for f in _ZLCC_FACTORS:
        col_name = f"{daily_prefix}{f}"
        prev_col = f"_prev_{f}"
        if col_name in day_data.columns and prev_col in day_data.columns:
            c0col = f"{f}_d_cross0"
            day_data = day_data.with_columns(
                ((pl.col(prev_col) < 0) & (pl.col(col_name) >= 0)).alias(c0col)
            )
            cross0_cols.append(c0col)
    if cross0_cols:
        day_data = day_data.with_columns(
            pl.sum_horizontal(cross0_cols).alias("zl_d_cross_zero_count")
        )
    else:
        day_data = day_data.with_columns(pl.lit(0).alias("zl_d_cross_zero_count"))

    # 60分钟 ZLCC 状态
    m60_zl1 = f"{m60_prefix}zl1"
    m60_zl2 = f"{m60_prefix}zl2"
    m60_zl3 = f"{m60_prefix}zl3"
    m60_qd = f"{m60_prefix}qd"
    m60_jqd = f"{m60_prefix}jqd"
    has_m60 = all(c in day_data.columns for c in [m60_zl1, m60_zl2, m60_zl3])

    if has_m60:
        day_data = day_data.with_columns(
            ((pl.col(m60_zl1) > pl.col(m60_zl2)) &
             (pl.col(m60_zl2) > pl.col(m60_zl3))).alias("zl_m60_bullish_align")
        )
        day_data = day_data.with_columns(
            ((pl.col(m60_zl1) >= 0) & (pl.col(m60_zl1) < 0.1)).alias("zl_m60_near_zero_up")
        )
        if m60_qd in day_data.columns and m60_jqd in day_data.columns:
            day_data = day_data.with_columns(
                ((pl.col(m60_qd) > 80) & (pl.col(m60_jqd) > 80)).alias("m60_qd_jqd_overheat")
            )
        else:
            day_data = day_data.with_columns(pl.lit(False).alias("m60_qd_jqd_overheat"))
    else:
        day_data = day_data.with_columns(
            pl.lit(False).alias("zl_m60_bullish_align"),
            pl.lit(False).alias("zl_m60_near_zero_up"),
            pl.lit(False).alias("m60_qd_jqd_overheat"),
        )

    # 因子列名引用 (考虑前缀)
    qd_col = f"{daily_prefix}qd"
    sd_col = f"{daily_prefix}sd"

    # 计算综合加分 (从强到弱依次判断)
    boost_expr = (
        pl.when(
            # 强正信号1: qd[80,100) + jqd↑ + zl_d翻转
            (pl.col(qd_col) >= 80) & (pl.col(qd_col) < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_STRONG_QD80_JQDUP_ZLFLIP))
        .when(
            # 强正信号2: sd[50,80) + qd<=90 + jqd↑ + zl_d翻转
            (pl.col(sd_col) >= 50) & (pl.col(sd_col) < 80) & (pl.col(qd_col) <= 90) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_STRONG_SD50_QD90_JQDUP_ZLFLIP))
        .when(
            # 中等正信号: qd[80,100) + jqd↑ + zl_d全↑ + M叠加
            (pl.col(qd_col) >= 80) & (pl.col(qd_col) < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_all_up") &
            (pl.col("zl_m60_bullish_align") | pl.col("zl_m60_near_zero_up"))
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP_ZLALLUP + SIGNAL_M60_OVERLAY_STRONG))
        .when(
            # 中等正信号: qd[80,100) + jqd↑ + zl_d全↑
            (pl.col(qd_col) >= 80) & (pl.col(qd_col) < 100) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_all_up")
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP_ZLALLUP))
        .when(
            # 中等正信号: qd[80,100) + jqd↑ + M叠加
            (pl.col(qd_col) >= 80) & (pl.col(qd_col) < 100) &
            (pl.col("jqd_d_dir") == 1) &
            (pl.col("zl_m60_bullish_align") | pl.col("zl_m60_near_zero_up"))
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP + SIGNAL_M60_OVERLAY_STRONG))
        .when(
            # 中等正信号: qd[80,100) + jqd↑
            (pl.col(qd_col) >= 80) & (pl.col(qd_col) < 100) & (pl.col("jqd_d_dir") == 1)
        ).then(pl.lit(SIGNAL_MED_QD80_JQDUP))
        .when(
            # 中等正信号: sd[50,80) + qd<=90 + jqd↑ + zl_d翻转
            (pl.col(sd_col) >= 50) & (pl.col(sd_col) < 80) & (pl.col(qd_col) <= 90) &
            (pl.col("jqd_d_dir") == 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_MED_ZLFLIP))
        .when(
            # 中等正信号: ZLCC穿0 + 翻转
            (pl.col("zl_d_cross_zero_count") >= 1) & pl.col("zl_d_align_flip_bull")
        ).then(pl.lit(SIGNAL_MED_ZL_CROSS0 + SIGNAL_MED_ZLFLIP))
        .when(
            # 中等正信号: ZLCC穿0 (单独)
            (pl.col("zl_d_cross_zero_count") >= 1)
        ).then(pl.lit(SIGNAL_MED_ZL_CROSS0))
        .when(
            # 过滤信号: 60min qd&jqd过热
            pl.col("m60_qd_jqd_overheat")
        ).then(pl.lit(SIGNAL_FILTER_M60_OVERHEAT))
        .when(
            # 过滤信号: ZLCC 上升个数<=1
            (pl.col("zl_d_up_count") <= 1)
        ).then(pl.lit(SIGNAL_FILTER_ZL_DOWN))
        .otherwise(pl.lit(0.0))
        .alias("dxqr_zlcc_boost")
    )
    day_data = day_data.with_columns(boost_expr)

    signal_type_expr = (
        pl.when(pl.col("dxqr_zlcc_boost") >= 0.10).then(pl.lit("strong"))
        .when(pl.col("dxqr_zlcc_boost") > 0.0).then(pl.lit("medium"))
        .when(pl.col("dxqr_zlcc_boost") < 0.0).then(pl.lit("filter"))
        .otherwise(pl.lit("none"))
        .alias("signal_type")
    )
    day_data = day_data.with_columns(signal_type_expr)

    # 返回 date 列 (多日模式时需要用于 join)
    return_cols = ["symbol", "dxqr_zlcc_boost", "signal_type"]
    if target_dt is None and "date" in day_data.columns:
        return_cols = ["date"] + return_cols
    return day_data.select(return_cols)


def apply_dxqr_zlcc_signals(
    merged: pl.DataFrame,
    df: pl.DataFrame,
    target_dt: date,
    score_col: str = "fusion_score",
    daily_prefix: str = "",
    m60_prefix: str = "m60_",
) -> pl.DataFrame:
    """在 predict 函数中应用 DXQR/ZLCC 信号加分

    使用方式:
        merged = apply_dxqr_zlcc_signals(merged, df, target_dt, "fusion_score")

    Args:
        merged: 包含 symbol 和 score_col 的 DataFrame
        df: 含 warmup 历史的 CS+OHLCV+m60 DataFrame
        target_dt: 目标日期
        score_col: 要叠加 boost 的分数列名
        daily_prefix: 日线因子列名前缀 (如 "d_" 表示 d_qd, d_sd 等)
        m60_prefix: 60分钟因子列名前缀 (如 "m60_" 或 "m_")

    Returns:
        merged 新增 dxqr_zlcc_boost, signal_type 列, score_col 已叠加 boost
    """
    signal_df = compute_dxqr_zlcc_signals(df, target_dt, daily_prefix=daily_prefix, m60_prefix=m60_prefix)
    if signal_df.is_empty():
        return merged.with_columns(
            pl.lit(0.0).alias("dxqr_zlcc_boost"),
            pl.lit("none").alias("signal_type"),
        )

    # 单日模式: 按 symbol join; 多日模式: 按 [date, symbol] join
    if "date" in signal_df.columns and "date" in merged.columns:
        merged = merged.join(signal_df, on=["date", "symbol"], how="left")
    else:
        merged = merged.join(signal_df, on="symbol", how="left")
    merged = merged.with_columns(
        pl.col("dxqr_zlcc_boost").fill_null(0.0).alias("dxqr_zlcc_boost"),
        pl.col("signal_type").fill_null("none").alias("signal_type"),
    )
    if score_col in merged.columns:
        merged = merged.with_columns(
            (pl.col(score_col) + pl.col("dxqr_zlcc_boost")).alias(score_col)
        )
    return merged
