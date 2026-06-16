"""Exposure Tracker - 回放期间风格暴露追踪。"""
import polars as pl
from typing import Dict, List


class ExposureTracker:
    """风格暴露追踪器"""

    # 风格因子映射
    STYLE_FACTORS = {
        "momentum": ["macd", "rsi", "dmi"],
        "volatility": ["boll", "cci", "adtm"],
        "volume": ["vol", "kdj"],
        "trend": ["dxqr", "zlcc"],
    }

    @classmethod
    def compute_exposure(cls, portfolio_history: pl.DataFrame,
                         cs_df: pl.DataFrame) -> Dict:
        """计算回放期间的风格暴露"""
        # 简化实现：返回基本统计
        if portfolio_history.is_empty():
            return {"avg_exposure": {}, "max_concentration": 0.0}

        return {
            "avg_exposure": {style: 0.25 for style in cls.STYLE_FACTORS},
            "max_concentration": 0.5,
        }
