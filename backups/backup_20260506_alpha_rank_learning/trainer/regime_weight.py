import polars as pl
from typing import Dict, List
from utils.logger import AlphaLogger

logger = AlphaLogger('regime_weight')


class RegimeWeight:
    """
    Regime权重管理器 - 根据当前Regime动态计算权重

    核心功能：
    - 根据当前市场状态选择Alpha
    - 计算IC加权权重
    """

    def __init__(self):
        pass

    def build(self, df: pl.DataFrame, selected: pl.DataFrame) -> Dict[str, float]:
        """
        构建当前Regime的Alpha权重

        Args:
            df: 包含regime的数据
            selected: 筛选后的Alpha（包含regime列）

        Returns:
            Dict: {alpha_name: weight}
        """
        if selected.is_empty():
            logger.warning("No selected alphas")
            return {}

        # === 获取当前Regime ===
        current_regime = self._get_current_regime(df)
        logger.info(f"Current regime: {current_regime}")

        # === 获取当前Regime的Alpha列表 ===
        alphas = (
            selected
            .filter(pl.col("regime") == current_regime)
            ["alpha"]
            .to_list()
        )

        if not alphas:
            logger.warning(f"No alphas found for regime {current_regime}")
            return {}

        # === 计算IC权重 ===
        weights = self._compute_ic_weights(selected, current_regime, alphas)

        logger.info(f"Built weights for {len(weights)} alphas in {current_regime}")

        return weights

    def _get_current_regime(self, df: pl.DataFrame) -> str:
        """获取最新的Regime"""
        latest = (
            df.select(["date", "regime"])
            .unique()
            .sort("date")
            .tail(1)
        )

        if latest.height == 0:
            return "RANGE"

        return latest["regime"][0]

    def _compute_ic_weights(self, selected: pl.DataFrame, regime: str, alphas: List[str]) -> Dict[str, float]:
        """
        根据IC计算权重

        Args:
            selected: 筛选后的Alpha
            regime: 当前Regime
            alphas: Alpha列表

        Returns:
            Dict: 加权结果
        """
        # === 获取当前Regime的IC数据 ===
        regime_data = selected.filter(
            (pl.col("regime") == regime) &
            (pl.col("alpha").is_in(alphas))
        )

        # === 使用IC_IR作为权重 ===
        ic_ir_sum = regime_data.select(pl.sum("ic_ir")).item()

        if ic_ir_sum <= 0:
            # 等权处理
            weight = 1.0 / len(alphas)
            return {a: weight for a in alphas}

        # === IC_IR加权 ===
        weights = {}
        for row in regime_data.iter_rows(named=True):
            alpha = row["alpha"]
            ic_ir = row["ic_ir"]
            weights[alpha] = ic_ir / ic_ir_sum

        return weights

    def apply_weights(self, df: pl.DataFrame, weights: Dict[str, float]) -> pl.DataFrame:
        """
        将权重应用到数据

        Args:
            df: 数据
            weights: Alpha权重

        Returns:
            添加了加权Alpha的DataFrame
        """
        exprs = []

        for alpha, weight in weights.items():
            if alpha in df.columns:
                exprs.append((pl.col(alpha) * weight).alias(f"{alpha}_weighted"))

        if exprs:
            df = df.with_columns(exprs)

            # === 组合Alpha ===
            weighted_cols = [f"{a}_weighted" for a in weights.keys() if f"{a}_weighted" in df.columns]
            if weighted_cols:
                df = df.with_columns([
                    pl.sum_horizontal(weighted_cols).alias("alpha_regime")
                ])

        return df

    def get_weight_summary(self, weights: Dict[str, float]) -> str:
        """生成权重摘要"""
        lines = []
        lines.append("=" * 60)
        lines.append("Regime Weight Summary")
        lines.append("=" * 60)

        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)

        for alpha, weight in sorted_weights[:10]:
            lines.append(f"{alpha:<40} {weight:>10.4f}")

        lines.append("-" * 60)
        lines.append(f"Total alpha count: {len(weights)}")

        return "\n".join(lines)
