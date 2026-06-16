import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('regime_learner')


class RegimeLearner:
    """
    自动学习不同市场状态下的因子权重

    功能：
    - 根据市场状态（trend/range/high_vol）自动学习最优因子权重
    - 使用IC方法评估每个因子在不同regime下的表现
    - 生成regime-specific的因子权重

    使用Polars进行高效的分组计算
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.regimes = ['trend', 'range', 'high_vol']

    def fit(self, df: pl.DataFrame, factor_cols: List[str], label_col: str = 'future_return') -> List[Dict[str, Any]]:
        """
        根据不同regime学习因子权重

        Args:
            df: 包含 date, symbol, regime, factor_cols, label_col 的DataFrame
            factor_cols: 因子列名列表
            label_col: 标签列名（默认 future_return）

        Returns:
            List[Dict]: 每个regime的权重字典列表
        """
        if 'regime' not in df.columns:
            logger.error("DataFrame must contain 'regime' column")
            return []

        if label_col not in df.columns:
            logger.error(f"Label column '{label_col}' not found")
            return []

        results = []

        for regime in self.regimes:
            logger.info(f"学习 regime: {regime}")

            sub = df.filter(pl.col('regime') == regime)

            if len(sub) == 0:
                logger.warning(f"No data for regime: {regime}")
                results.append({
                    'regime': regime,
                    'weights': {},
                    'ic_mean': 0.0,
                    'ic_std': 0.0,
                    'n_samples': 0
                })
                continue

            weights = {}
            ic_values = []

            for col in factor_cols:
                if col not in sub.columns:
                    continue

                ic = self._calculate_ic_for_regime(sub, col, label_col)
                weights[col] = ic if ic is not None else 0.0
                if ic is not None:
                    ic_values.append(ic)

            ic_mean = sum(ic_values) / len(ic_values) if ic_values else 0.0
            ic_std = (sum((x - ic_mean) ** 2 for x in ic_values) / len(ic_values)) ** 0.5 if ic_values else 0.0

            results.append({
                'regime': regime,
                'weights': weights,
                'ic_mean': ic_mean,
                'ic_std': ic_std,
                'n_samples': len(sub)
            })

            logger.info(f"  {regime}: IC_mean={ic_mean:.4f}, IC_std={ic_std:.4f}, samples={len(sub):,}")

        return results

    def _calculate_ic_for_regime(self, df: pl.DataFrame, factor_col: str, label_col: str) -> float:
        """
        计算单个因子在特定regime下的IC（使用Polars向量化计算）

        Args:
            df: 筛选后的单regime数据
            factor_col: 因子列名
            label_col: 标签列名

        Returns:
            float: IC均值
        """
        try:
            ic_by_date = (
                df.group_by('date')
                .agg([
                    pl.corr(factor_col, label_col).alias('ic')
                ])
            )

            valid_ic = ic_by_date.filter(pl.col('ic').is_not_nan())

            if len(valid_ic) == 0:
                return 0.0

            return valid_ic.select(pl.col('ic').mean()).item()

        except Exception as e:
            logger.debug(f"Failed to calculate IC for {factor_col}: {e}")
            return 0.0

    def get_weight_map(self, regime_weights: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """
        将学习结果转换为weight_map格式

        Args:
            regime_weights: fit() 返回的结果

        Returns:
            Dict: {regime: {factor: weight}}
        """
        return {
            r['regime']: r['weights']
            for r in regime_weights
        }

    def save_weights(self, regime_weights: List[Dict[str, Any]], path: str):
        """
        保存学习到的权重

        Args:
            regime_weights: fit() 返回的结果
            path: 保存路径
        """
        import json

        weight_map = self.get_weight_map(regime_weights)

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(weight_map, f, ensure_ascii=False, indent=2)

        logger.info(f"Regime weights saved to {path}")

    def load_weights(self, path: str) -> List[Dict[str, Any]]:
        """
        加载权重

        Args:
            path: 权重文件路径

        Returns:
            List[Dict]: 权重列表
        """
        import json

        with open(path, 'r', encoding='utf-8') as f:
            weight_map = json.load(f)

        results = []
        for regime, weights in weight_map.items():
            results.append({
                'regime': regime,
                'weights': weights
            })

        logger.info(f"Regime weights loaded from {path}")
        return results