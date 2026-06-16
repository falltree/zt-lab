"""
Trajectory Engine - 因子轨迹提取

核心思想: Event不是输入而是输出。从因子轨迹→价格对齐→自动发现有效模式→注册Event。

因子轨迹 = 因子在时间窗口内的变化特征:
  - 单因子轨迹: mean, slope, curvature, volatility, percentile, cross_count
  - 因子组轨迹: spread, consensus, ordering, zero_cross_ratio (如ZLCC)
  - 因子间轨迹: 交叉趋势, 背离度, 同步度

输出: 每只股票每天的轨迹特征 (宽格式)
  [date, code, qd_slope_5d, qd_curvature_5d, zlcc_spread_5d, ...]
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import polars as pl

from core.logger import Logger

logger = Logger.get_logger("trajectory_engine", "trainhub")

# ============================================================
# 因子组定义: 同一组的因子共享轨迹特征
# ============================================================

FACTOR_GROUPS = {
    "dmi":  ["pdi", "mdi", "adx"],
    "dxqr": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
    "zlcc": ["zl1", "zl2", "zl3", "zl6", "zl12"],
    "rsi":  ["rsi1", "rsi2", "rsi3"],
    "kdj":  ["k", "d", "j"],
    "cci":  ["cci"],
    "adtm": ["adtm"],
    "vol":  ["vol", "mavol5", "mavol35"],
    "boll": ["ub", "lb", "mb", "band_width", "bb"],
    "macd": ["dif", "dea", "macd"],
}

# 所有因子
ALL_FACTORS = []
for _factors in FACTOR_GROUPS.values():
    ALL_FACTORS.extend(_factors)

# 轨迹窗口
WINDOWS = [3, 5, 10]


class TrajectoryEngine:
    """因子轨迹提取引擎

    从CS因子数据提取轨迹特征:
    1. 单因子轨迹: slope, curvature, volatility, percentile, position
    2. 因子组轨迹: spread, consensus, ordering, zero_cross
    3. 因子间轨迹: cross_trend, divergence, sync
    """

    @staticmethod
    def compute(cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算因子轨迹特征

        Args:
            cs_df: CS数据 [symbol, date, ...factor_columns]

        Returns:
            宽格式轨迹特征 [date, code, ...trajectory_features]
        """
        logger.info(f"Computing factor trajectories from {cs_df.height:,} rows")

        df = cs_df.sort(["symbol", "date"])
        fragments = []

        # 1. 单因子轨迹
        for window in WINDOWS:
            single = TrajectoryEngine._compute_single_factor_trajectories(df, window)
            if not single.is_empty():
                fragments.append(single)

        # 2. 因子组轨迹
        for group_name, factors in FACTOR_GROUPS.items():
            available = [f for f in factors if f in df.columns]
            if len(available) < 2:
                continue
            group = TrajectoryEngine._compute_group_trajectories(df, group_name, available)
            if not group.is_empty():
                fragments.append(group)

        # 3. 因子间轨迹 (交叉/背离/同步)
        cross = TrajectoryEngine._compute_cross_trajectories(df)
        if not cross.is_empty():
            fragments.append(cross)

        if not fragments:
            return df.select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
            ])

        # Join all fragments
        result = fragments[0]
        for frag in fragments[1:]:
            result = result.join(frag, on=["date", "code"], how="left")

        # Fill nulls
        feature_cols = [c for c in result.columns if c not in ("date", "code")]
        fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in feature_cols]
        result = result.with_columns(fill_exprs)

        logger.info(f"  Trajectory features: {len(feature_cols)}")
        return result

    @staticmethod
    def _compute_single_factor_trajectories(
        df: pl.DataFrame, window: int
    ) -> pl.DataFrame:
        """计算单因子轨迹特征: slope, curvature, volatility, percentile, position"""
        available = [f for f in ALL_FACTORS if f in df.columns]
        if not available:
            return pl.DataFrame()

        exprs = []
        feature_names = []

        for factor in available:
            col = pl.col(factor)

            # Slope (一阶导): (当前值 - N天前值) / N
            slope = (col - col.shift(window).over("symbol")) / window
            name = f"trj_{factor}_slope_{window}d"
            feature_names.append(name)
            exprs.append(slope.cast(pl.Float32).alias(name))

            # Curvature (二阶导): slope的变化率
            slope_prev = (col.shift(1) - col.shift(window + 1).over("symbol")) / window
            curvature = (slope - slope_prev) * 10  # 放大以便观察
            name = f"trj_{factor}_curv_{window}d"
            feature_names.append(name)
            exprs.append(curvature.cast(pl.Float32).alias(name))

            # Volatility: N日标准差
            vol = col.rolling_std(window).over("symbol")
            name = f"trj_{factor}_vol_{window}d"
            feature_names.append(name)
            exprs.append(vol.cast(pl.Float32).alias(name))

            # Position: 当前值在N日窗口中的排名比例 (简化版)
            # 使用 (当前值 - N日最小) / (N日最大 - N日最小)
            n_min = col.rolling_min(window).over("symbol")
            n_max = col.rolling_max(window).over("symbol")
            position = (col - n_min) / (n_max - n_min + 1e-8)
            name = f"trj_{factor}_pos_{window}d"
            feature_names.append(name)
            exprs.append(position.cast(pl.Float32).alias(name))

        result = df.with_columns(exprs)
        result = result.select(["date", "symbol"] + feature_names)
        result = result.rename({"symbol": "code"})

        logger.info(f"  Single factor trajectories ({window}d): {len(feature_names)} features")
        return result

    @staticmethod
    def _compute_group_trajectories(
        df: pl.DataFrame, group_name: str, factors: List[str]
    ) -> pl.DataFrame:
        """计算因子组轨迹特征: spread, consensus, ordering, zero_cross"""
        exprs = []
        feature_names = []

        factor_cols = [pl.col(f) for f in factors]

        # Spread: 组内标准差 (收敛/发散) - 使用方差之和开方
        # std_horizontal不存在, 用 var_horizontal 替代
        spread_sq = pl.sum_horizontal([
            (c - pl.sum_horizontal(factor_cols) / len(factors)).pow(2)
            for c in factor_cols
        ]) / len(factors)
        spread = spread_sq.sqrt()
        name = f"trj_{group_name}_spread"
        feature_names.append(name)
        exprs.append(spread.cast(pl.Float32).alias(name))

        # Spread变化: spread正在缩小还是扩大
        spread_prev = spread.shift(1).over("symbol")
        spread_delta = (spread - spread_prev) * 10
        name = f"trj_{group_name}_spread_delta"
        feature_names.append(name)
        exprs.append(spread_delta.cast(pl.Float32).alias(name))

        # Consensus: 组内方向一致度 (正/负/混乱)
        # = |sum(sign)| / count, 1=完全一致, 0=完全混乱
        signs = [pl.when(c > 0).then(1).when(c < 0).then(-1).otherwise(0) for c in factor_cols]
        sign_sum = pl.sum_horizontal(signs)
        consensus = (sign_sum.abs() / len(factors)).cast(pl.Float32)
        name = f"trj_{group_name}_consensus"
        feature_names.append(name)
        exprs.append(consensus.alias(name))

        # Consensus方向: 一致为正还是一致为负
        consensus_dir = sign_sum / len(factors)
        name = f"trj_{group_name}_consensus_dir"
        feature_names.append(name)
        exprs.append(consensus_dir.cast(pl.Float32).alias(name))

        # Zero cross ratio: 多少因子在0以上
        above_zero = pl.sum_horizontal([
            pl.when(c > 0).then(1).otherwise(0) for c in factor_cols
        ]) / len(factors)
        name = f"trj_{group_name}_above_zero_ratio"
        feature_names.append(name)
        exprs.append(above_zero.cast(pl.Float32).alias(name))

        # Ordering: 短周期是否领先长周期 (仅对有序因子组有意义)
        if group_name in ("zlcc", "dxqr"):
            # 检查是否按顺序排列: factor[0] > factor[1] > ... > factor[-1]
            ordered_count = 0
            for i in range(len(factors) - 1):
                ordered_count += pl.when(factor_cols[i] > factor_cols[i + 1]).then(1).otherwise(0)
            ordering = (ordered_count / (len(factors) - 1)).cast(pl.Float32)
            name = f"trj_{group_name}_ordering"
            feature_names.append(name)
            exprs.append(ordering.alias(name))

            # Ordering变化: 从逆序变正序 = 短周期资金领先
            ordering_prev = ordering.shift(1).over("symbol")
            ordering_delta = (ordering - ordering_prev) * 5
            name = f"trj_{group_name}_ordering_delta"
            feature_names.append(name)
            exprs.append(ordering_delta.cast(pl.Float32).alias(name))

        result = df.with_columns(exprs)
        result = result.select(["date", "symbol"] + feature_names)
        result = result.rename({"symbol": "code"})

        logger.info(f"  Group {group_name} trajectories: {len(feature_names)} features")
        return result

    @staticmethod
    def _compute_cross_trajectories(df: pl.DataFrame) -> pl.DataFrame:
        """计算因子间轨迹: 交叉趋势, 背离度, 同步度"""
        exprs = []
        feature_names = []

        # 定义有意义的因子对
        cross_pairs = [
            ("pdi", "mdi"),   # DMI趋势方向
            ("qd", "sd"),     # DXQR短中期动量
            ("k", "d"),       # KDJ方向
            ("dif", "dea"),   # MACD方向
            ("vol", "mavol5"), # 量能
            ("mavol5", "mavol35"), # 短长量能
        ]

        for fa, fb in cross_pairs:
            if fa not in df.columns or fb not in df.columns:
                continue

            a = pl.col(fa)
            b = pl.col(fb)

            # Gap: A-B的差值 (正=A在上方, 负=B在上方)
            gap = a - b
            name = f"trj_{fa}_{fb}_gap"
            feature_names.append(name)
            exprs.append(gap.cast(pl.Float32).alias(name))

            # Gap变化: 差值在扩大还是缩小 (趋势)
            gap_prev = gap.shift(1).over("symbol")
            gap_delta = (gap - gap_prev) * 10
            name = f"trj_{fa}_{fb}_gap_delta"
            feature_names.append(name)
            exprs.append(gap_delta.cast(pl.Float32).alias(name))

            # Divergence: A和B方向相反 (背离)
            a_slope = (a - a.shift(5).over("symbol")) / 5
            b_slope = (b - b.shift(5).over("symbol")) / 5
            divergence = (a_slope * b_slope < 0).cast(pl.Int32)  # 1=背离
            name = f"trj_{fa}_{fb}_divergence"
            feature_names.append(name)
            exprs.append(divergence.cast(pl.Float32).alias(name))

        # 全局同步度: 多个因子同时转向
        # 检查RSI, KDJ, MACD方向是否一致
        sync_factors = []
        for f in ["rsi1", "k", "dif", "cci", "adtm"]:
            if f in df.columns:
                slope = (pl.col(f) - pl.col(f).shift(3).over("symbol")) / 3
                direction = pl.when(slope > 0).then(1).when(slope < 0).then(-1).otherwise(0)
                sync_factors.append(direction)

        if len(sync_factors) >= 3:
            sync_sum = pl.sum_horizontal(sync_factors)
            sync_degree = (sync_sum.abs() / len(sync_factors)).cast(pl.Float32)
            name = "trj_global_sync_degree"
            feature_names.append(name)
            exprs.append(sync_degree.alias(name))

            # 同步方向: 一致向上还是一致向下
            sync_dir = (sync_sum / len(sync_factors)).cast(pl.Float32)
            name = "trj_global_sync_dir"
            feature_names.append(name)
            exprs.append(sync_dir.alias(name))

        if not exprs:
            return pl.DataFrame()

        result = df.with_columns(exprs)
        result = result.select(["date", "symbol"] + feature_names)
        result = result.rename({"symbol": "code"})

        logger.info(f"  Cross trajectories: {len(feature_names)} features")
        return result
