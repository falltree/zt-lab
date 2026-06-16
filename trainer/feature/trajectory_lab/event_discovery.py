"""
Event Discovery - 从因子轨迹自动发现有效事件

核心流程:
  1. Label对齐: 标记上涨/下跌样本 (fwd_ret_5d > threshold)
  2. 轨迹特征化: 提取上涨前的轨迹特征分布
  3. IC发现: 计算每个轨迹特征与未来收益的IC
  4. 模式发现: 发现轨迹特征的组合模式
  5. 自动注册: 注册到Event Registry

输出: event_registry.parquet
  event_id, source, trajectory_signature, ic, stability, support, lift, semantic
"""
from __future__ import annotations

from typing import Dict, List, Tuple
from itertools import combinations

import polars as pl
import numpy as np

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("event_discovery", "trainhub")

# IC筛选阈值
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
MIN_SUPPORT = 15

# 收益标签阈值
BULL_THRESHOLD = 0.03   # 3%以上算上涨
BEAR_THRESHOLD = -0.03  # -3%以下算下跌


class EventDiscovery:
    """从因子轨迹自动发现有效事件

    Stage 1: Label对齐 - 标记上涨/下跌样本
    Stage 2: 轨迹IC计算 - 每个轨迹特征与fwd_ret的IC
    Stage 3: 模式发现 - 轨迹特征组合模式
    Stage 4: 自动注册 - 注册到Event Registry
    """

    @staticmethod
    def discover(
        cs_df: pl.DataFrame,
        trajectory_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """完整事件发现流程

        Args:
            cs_df: CS数据 [symbol, date, close, fwd_ret_5d, ...]
            trajectory_df: 轨迹特征 [date, code, ...trajectory_features]

        Returns:
            event_registry: [event_id, source, signature, ic, stability, support, lift, semantic, direction]
        """
        logger.info("=" * 60)
        logger.info("Event Discovery - Factor Trajectory Lab")
        logger.info("=" * 60)

        # Stage 1: Label对齐
        logger.info("Stage 1: Label alignment...")
        labeled = EventDiscovery._align_labels(cs_df, trajectory_df)
        if labeled.is_empty():
            return pl.DataFrame()

        # Stage 2: 轨迹IC计算
        logger.info("Stage 2: Trajectory IC computation...")
        trajectory_ic = EventDiscovery._compute_trajectory_ic(labeled)
        if trajectory_ic.is_empty():
            return pl.DataFrame()

        # Stage 3: 模式发现 (单特征 + 组合)
        logger.info("Stage 3: Pattern discovery...")
        patterns = EventDiscovery._discover_patterns(labeled, trajectory_ic)

        # Stage 4: 自动注册
        logger.info("Stage 4: Auto-registration...")
        registry = EventDiscovery._auto_register(patterns, trajectory_ic)

        logger.info(f"Event Discovery complete: {registry.height} events registered")
        return registry

    @staticmethod
    def _align_labels(
        cs_df: pl.DataFrame, trajectory_df: pl.DataFrame
    ) -> pl.DataFrame:
        """Stage 1: Label对齐 - 将轨迹特征与未来收益对齐"""
        # 准备CS数据
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
            "fwd_ret_1d",
        ])

        # Join
        labeled = trajectory_df.join(cs_ret, on=["date", "code"], how="inner")
        labeled = labeled.filter(pl.col("fwd_ret_5d").is_not_null())

        # 添加方向标签
        labeled = labeled.with_columns([
            pl.when(pl.col("fwd_ret_5d") > BULL_THRESHOLD).then(1)   # 上涨
             .when(pl.col("fwd_ret_5d") < BEAR_THRESHOLD).then(-1)   # 下跌
             .otherwise(0)                                              # 中性
             .alias("direction_label"),
        ])

        n_bull = labeled.filter(pl.col("direction_label") == 1).height
        n_bear = labeled.filter(pl.col("direction_label") == -1).height
        n_neutral = labeled.filter(pl.col("direction_label") == 0).height

        logger.info(f"  Labeled: {labeled.height:,} rows "
                    f"(bull={n_bull:,}, bear={n_bear:,}, neutral={n_neutral:,})")

        return labeled

    @staticmethod
    def _compute_trajectory_ic(labeled: pl.DataFrame) -> pl.DataFrame:
        """Stage 2: 计算每个轨迹特征与未来收益的IC"""
        feature_cols = [
            c for c in labeled.columns
            if c.startswith("trj_") and c not in ("date", "code", "fwd_ret_5d", "fwd_ret_1d", "direction_label")
        ]

        if not feature_cols:
            logger.warning("  No trajectory features found")
            return pl.DataFrame()

        logger.info(f"  Computing IC for {len(feature_cols)} trajectory features...")

        results = []
        for feat in feature_cols:
            ic, stability, support = EventDiscovery._compute_single_ic(
                labeled, feat, "fwd_ret_5d"
            )

            if abs(ic) > 0.0005:  # 过滤掉极低IC
                # 推断语义
                semantic = EventDiscovery._infer_semantic(feat, ic)
                direction = "bull" if ic > 0 else "bear"

                results.append({
                    "feature": feat,
                    "ic": round(ic, 6),
                    "stability": round(stability, 4),
                    "support": support,
                    "semantic": semantic,
                    "direction": direction,
                })

        if not results:
            return pl.DataFrame()

        ic_df = pl.DataFrame(results)
        ic_df = ic_df.sort("ic", descending=True, nulls_last=True)

        # 打印Top 20
        top = ic_df.head(20)
        logger.info(f"  Top trajectory IC features:")
        for row in top.iter_rows(named=True):
            logger.info(f"    {row['feature']:45s} IC={row['ic']:+.4f}  "
                       f"stab={row['stability']:.2f}  sup={row['support']:4d}  "
                       f"{row['direction']}  {row['semantic']}")

        return ic_df

    @staticmethod
    def _compute_single_ic(
        df: pl.DataFrame, feat_col: str, ret_col: str
    ) -> Tuple[float, float, int]:
        """计算单个轨迹特征的IC"""
        valid = df.filter(
            pl.col(ret_col).is_not_null()
            & pl.col(feat_col).is_not_null()
            & pl.col(feat_col).is_finite()
        )

        if valid.height == 0:
            return 0.0, 0.0, 0

        daily = (
            valid.group_by("date")
            .agg([
                pl.corr(
                    pl.col(feat_col).cast(pl.Float64),
                    pl.col(ret_col).cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                pl.len().alias("_n_total"),
            ])
            .filter(
                (pl.col("_n_total") >= 30)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        support = daily.height
        if support < 5:
            return 0.0, 0.0, 0

        mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
        stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)

        return mean_ic, stability, support

    @staticmethod
    def _infer_semantic(feature_name: str, ic: float) -> str:
        """从特征名推断语义"""
        parts = feature_name.replace("trj_", "").split("_")

        # 因子名
        factor = parts[0] if parts else ""

        # 特征类型
        if "slope" in feature_name:
            if ic > 0:
                return f"{factor}上升趋势"
            else:
                return f"{factor}下降趋势"
        elif "curv" in feature_name:
            if ic > 0:
                return f"{factor}加速上升"
            else:
                return f"{factor}减速/反转"
        elif "vol" in feature_name and "mavol" not in feature_name:
            if ic > 0:
                return f"{factor}波动扩大"
            else:
                return f"{factor}波动收敛"
        elif "pos" in feature_name:
            if ic > 0:
                return f"{factor}高位运行"
            else:
                return f"{factor}低位运行"
        elif "spread" in feature_name:
            if "delta" in feature_name:
                if ic > 0:
                    return f"{factor}组发散"
                else:
                    return f"{factor}组收敛"
            else:
                if ic > 0:
                    return f"{factor}组分散"
                else:
                    return f"{factor}组收敛"
        elif "consensus" in feature_name:
            if "dir" in feature_name:
                if ic > 0:
                    return f"{factor}组一致看多"
                else:
                    return f"{factor}组一致看空"
            else:
                return f"{factor}组方向一致"
        elif "above_zero" in feature_name:
            if ic > 0:
                return f"{factor}组多数为正"
            else:
                return f"{factor}组多数为负"
        elif "ordering" in feature_name:
            if "delta" in feature_name:
                if ic > 0:
                    return f"{factor}短周期领先"
                else:
                    return f"{factor}长周期领先"
            else:
                return f"{factor}排序结构"
        elif "gap" in feature_name:
            if "delta" in feature_name:
                if ic > 0:
                    return f"{parts[0]}vs{parts[1]}差距扩大"
                else:
                    return f"{parts[0]}vs{parts[1]}差距缩小"
            else:
                if ic > 0:
                    return f"{parts[0]}领先{parts[1]}"
                else:
                    return f"{parts[0]}落后{parts[1]}"
        elif "divergence" in feature_name:
            return f"{parts[0]}vs{parts[1]}背离"
        elif "sync" in feature_name:
            if "dir" in feature_name:
                if ic > 0:
                    return "多因子同步上升"
                else:
                    return "多因子同步下降"
            else:
                return "多因子同步度"

        return f"{factor}轨迹模式"

    @staticmethod
    def _discover_patterns(
        labeled: pl.DataFrame, trajectory_ic: pl.DataFrame
    ) -> pl.DataFrame:
        """Stage 3: 发现轨迹特征组合模式

        策略:
        1. 筛选正IC轨迹特征
        2. 对正IC特征进行分位数离散化 (Q25/Q50/Q75)
        3. 计算离散化后的条件IC (在特定分位数区间内的IC)
        4. 发现2-3特征组合模式
        """
        # 筛选显著IC特征
        significant = trajectory_ic.filter(
            (pl.col("ic").abs() > IC_THRESHOLD)
            & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
            & (pl.col("support") >= MIN_SUPPORT)
        )

        if significant.is_empty():
            logger.warning("  No significant trajectory features for pattern discovery")
            return pl.DataFrame()

        feature_names = significant.select("feature").to_series().to_list()
        logger.info(f"  Significant features: {len(feature_names)}")

        # 对每个显著特征进行分位数离散化，计算条件IC
        pattern_results = []

        for feat in feature_names[:50]:  # 限制计算量
            if feat not in labeled.columns:
                continue

            # 分位数离散化
            feat_data = labeled.select(["date", "code", feat, "fwd_ret_5d"]).filter(
                pl.col(feat).is_not_null() & pl.col(feat).is_finite()
            )

            if feat_data.height < 1000:
                continue

            # 计算分位数
            q25 = feat_data.select(pl.col(feat).quantile(0.25)).item()
            q75 = feat_data.select(pl.col(feat).quantile(0.75)).item()

            if q25 is None or q75 is None or q25 == q75:
                continue

            # 低区间 (feat < Q25)
            low = feat_data.filter(pl.col(feat) < q25)
            ic_low = EventDiscovery._compute_conditional_ic(low, feat, "fwd_ret_5d")

            # 高区间 (feat > Q75)
            high = feat_data.filter(pl.col(feat) > q75)
            ic_high = EventDiscovery._compute_conditional_ic(high, feat, "fwd_ret_5d")

            # 中区间 (Q25 <= feat <= Q75)
            mid = feat_data.filter(
                (pl.col(feat) >= q25) & (pl.col(feat) <= q75)
            )
            ic_mid = EventDiscovery._compute_conditional_ic(mid, feat, "fwd_ret_5d")

            # 注册有意义的条件模式
            for region, ic_val, threshold_label in [
                ("low", ic_low, f"<{q25:.2f}"),
                ("mid", ic_mid, f"[{q25:.2f},{q75:.2f}]"),
                ("high", ic_high, f">{q75:.2f}"),
            ]:
                if abs(ic_val[0]) > IC_THRESHOLD and ic_val[2] >= MIN_SUPPORT:
                    base_ic = significant.filter(pl.col("feature") == feat).select("ic").item() or 0
                    lift = abs(ic_val[0]) / (abs(base_ic) + 1e-8)

                    pattern_results.append({
                        "feature": feat,
                        "region": region,
                        "threshold": threshold_label,
                        "ic": ic_val[0],
                        "stability": ic_val[1],
                        "support": ic_val[2],
                        "lift": round(lift, 4),
                        "direction": "bull" if ic_val[0] > 0 else "bear",
                    })

        if not pattern_results:
            return pl.DataFrame()

        patterns = pl.DataFrame(patterns)
        patterns = patterns.sort("ic", descending=True)

        logger.info(f"  Conditional patterns: {patterns.height}")
        for row in patterns.head(15).iter_rows(named=True):
            logger.info(f"    {row['feature']:40s} {row['region']:5s} {row['threshold']:20s} "
                       f"IC={row['ic']:+.4f} stab={row['stability']:.2f} "
                       f"sup={row['support']:4d} lift={row['lift']:.2f} {row['direction']}")

        return patterns

    @staticmethod
    def _compute_conditional_ic(
        df: pl.DataFrame, feat_col: str, ret_col: str
    ) -> Tuple[float, float, int]:
        """计算条件IC (在特定区间内的IC)"""
        if df.height < 100:
            return 0.0, 0.0, 0

        daily = (
            df.group_by("date")
            .agg([
                pl.corr(
                    pl.col(feat_col).cast(pl.Float64),
                    pl.col(ret_col).cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                pl.len().alias("_n"),
            ])
            .filter(
                (pl.col("_n") >= 10)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        support = daily.height
        if support < 5:
            return 0.0, 0.0, 0

        mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
        stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)

        return mean_ic, stability, support

    @staticmethod
    def _auto_register(
        patterns: pl.DataFrame, trajectory_ic: pl.DataFrame
    ) -> pl.DataFrame:
        """Stage 4: 自动注册到Event Registry"""
        results = []

        # 从轨迹IC注册 (无条件)
        for row in trajectory_ic.filter(
            (pl.col("ic").abs() > IC_THRESHOLD)
            & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
        ).iter_rows(named=True):
            event_id = f"TRAJ_{row['feature']}"
            results.append({
                "event_id": event_id,
                "source": "trajectory",
                "signature": row["feature"],
                "ic": row["ic"],
                "stability": row["stability"],
                "support": row["support"],
                "lift": 1.0,
                "semantic": row["semantic"],
                "direction": row["direction"],
            })

        # 从条件模式注册
        if not patterns.is_empty():
            for i, row in enumerate(patterns.iter_rows(named=True)):
                event_id = f"COND_{row['feature']}_{row['region']}"
                results.append({
                    "event_id": event_id,
                    "source": "conditional",
                    "signature": f"{row['feature']}_{row['region']}_{row['threshold']}",
                    "ic": row["ic"],
                    "stability": row["stability"],
                    "support": row["support"],
                    "lift": row["lift"],
                    "semantic": f"{row['feature']} {row['region']}区间",
                    "direction": row["direction"],
                })

        if not results:
            return pl.DataFrame()

        registry = pl.DataFrame(results)
        registry = registry.sort("ic", descending=True)

        logger.info(f"  Registered events: {registry.height}")
        logger.info(f"    Trajectory events: "
                    f"{registry.filter(pl.col('source') == 'trajectory').height}")
        logger.info(f"    Conditional events: "
                    f"{registry.filter(pl.col('source') == 'conditional').height}")

        return registry
