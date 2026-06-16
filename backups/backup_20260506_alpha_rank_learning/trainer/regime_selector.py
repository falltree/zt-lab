import polars as pl
from typing import List, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('regime_selector')


class RegimeSelector:
    """
    Regime Alpha选择器 - 为每个Regime选择最佳Alpha

    核心功能：
    - 按Regime筛选高质量Alpha
    - 每个Regime独立选择
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ic_mean = self.config.get('min_ic_mean', 0.01)
        self.min_pos_rate = self.config.get('min_pos_rate', 0.55)
        self.top_k_per_regime = self.config.get('top_k_per_regime', 10)

    def _classify_alpha(self, alpha_name: str) -> str:
        """
        为Alpha分类（用于强制多样性）

        Args:
            alpha_name: Alpha列名

        Returns:
            分类标签
        """
        name = alpha_name.lower()

        if any(keyword in name for keyword in ["money", "inflow", "volume", "wash"]):
            return "资金"
        elif any(keyword in name for keyword in ["oversold", "exhaust", "revert", "mean"]):
            return "反转"
        elif any(keyword in name for keyword in ["break", "new_high", "60d"]):
            return "突破"
        elif any(keyword in name for keyword in ["ma_up", "ma_down", "adx", "trend"]):
            return "趋势"
        else:
            return "其他"

    def select(self, ic_df: pl.DataFrame) -> pl.DataFrame:
        """
        选择每个Regime的最佳Alpha（含强制多样性）

        Args:
            ic_df: 分Regime的IC统计结果

        Returns:
            筛选后的Alpha列表
        """
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Selecting alphas by regime...")

        # === 添加Alpha类型列 ===
        alpha_type_list = []
        for alpha in ic_df["alpha"].to_list():
            alpha_type_list.append(self._classify_alpha(alpha))

        ic_df = ic_df.with_columns(pl.Series("alpha_type", alpha_type_list))

        # === 筛选高质量Alpha ===
        filtered = ic_df.filter(
            (pl.col("ic_mean") > self.min_ic_mean) &
            (pl.col("pos_rate") > self.min_pos_rate)
        )

        selected_list = []

        # === 按Regime处理 ===
        for regime in filtered["regime"].unique().to_list():
            regime_data = filtered.filter(filtered["regime"] == regime)

            # === 强制多样性：每类至少选3个 ===
            type_selection = []
            for alpha_type in ["资金", "反转", "突破", "趋势", "其他"]:
                type_data = regime_data.filter(regime_data["alpha_type"] == alpha_type)
                if type_data.height > 0:
                    type_selection.append(type_data.sort("ic_mean", descending=True).head(3))

            if type_selection:
                combined = pl.concat(type_selection)
                selected_list.append(combined.head(self.top_k_per_regime))

        if selected_list:
            selected = pl.concat(selected_list)
            logger.info(f"Selected {selected.height} alphas across regimes (with diversity)")
        else:
            selected = pl.DataFrame()
            logger.warning("No alphas passed selection")

        return selected

    def get_regime_alpha_map(self, ic_df: pl.DataFrame) -> Dict[str, List[str]]:
        """
        获取每个Regime对应的Alpha列表

        Args:
            ic_df: 筛选后的IC结果

        Returns:
            Dict: {regime: [alpha1, alpha2, ...]}
        """
        selected = self.select(ic_df)

        result = {}
        for regime in selected["regime"].unique().to_list():
            result[regime] = selected.filter(selected["regime"] == regime)["alpha"].to_list()

        return result

    def get_summary(self, ic_df: pl.DataFrame) -> str:
        """生成选择摘要"""
        if ic_df.is_empty():
            return "No data to summarize"

        selected = self.select(ic_df)

        lines = []
        lines.append("=" * 60)
        lines.append("Regime Alpha Selection Summary")
        lines.append("=" * 60)

        lines.append(f"\n📊 筛选标准：")
        lines.append(f"  - IC均值 > {self.min_ic_mean}")
        lines.append(f"  - 正率 > {self.min_pos_rate}")
        lines.append(f"  - 每Regime最多选 {self.top_k_per_regime} 个")

        lines.append(f"\n📈 选择结果：")
        for regime in selected["regime"].unique().to_list():
            count = selected.filter(selected["regime"] == regime).height
            lines.append(f"  - {regime}: {count} 个Alpha")

        return "\n".join(lines)
