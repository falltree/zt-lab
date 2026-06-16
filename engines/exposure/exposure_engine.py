"""
Exposure Intelligence Engine - 风格暴露引擎
分析TopN组合的风格暴露结构，防止Alpha单一化
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("exposure_engine", "trainhub")

# 因子 -> 风格族映射
FACTOR_STYLE_MAP = {
    # trend (趋势)
    "pdi": "trend", "mdi": "trend", "adx": "trend",
    "dif": "trend", "dea": "trend", "macd": "trend",
    # momentum (动量)
    "qd": "momentum", "sd": "momentum", "zd": "momentum",
    "jqd": "momentum", "jsd": "momentum", "jzd": "momentum",
    "rsi1": "momentum", "rsi2": "momentum", "rsi3": "momentum",
    "k": "momentum", "d": "momentum", "j": "momentum",
    "cci": "momentum", "adtm": "momentum",
    # volatility (波动)
    "mb": "volatility", "ub": "volatility", "lb": "volatility",
    "bb": "volatility", "band_width": "volatility",
    # volume (成交量)
    "vol": "volume", "mavol5": "volume", "mavol35": "volume",
    "zl1": "volume", "zl2": "volume", "zl3": "volume",
    "zl6": "volume", "zl12": "volume",
}

# 风格族中文名
STYLE_NAMES = {
    "trend": "趋势",
    "momentum": "动量",
    "volatility": "波动",
    "volume": "成交量",
}

# 更细粒度的风格子类（基于因子行为）
FACTOR_SUBSTYLE_MAP = {
    # reversal (超跌反转)
    "rsi1": "reversal", "rsi2": "reversal", "rsi3": "reversal",
    "k": "reversal", "d": "reversal", "j": "reversal",
    "cci": "reversal", "adtm": "reversal",
    # trend_following (趋势跟踪)
    "pdi": "trend_following", "mdi": "trend_following", "adx": "trend_following",
    "dif": "trend_following", "dea": "trend_following", "macd": "trend_following",
    # mean_reversion (均值回归)
    "bb": "mean_reversion", "ub": "mean_reversion", "lb": "mean_reversion",
    "mb": "mean_reversion", "band_width": "mean_reversion",
    # liquidity (流动性)
    "vol": "liquidity", "mavol5": "liquidity", "mavol35": "liquidity",
    "zl1": "liquidity", "zl2": "liquidity", "zl3": "liquidity",
    "zl6": "liquidity", "zl12": "liquidity",
    # momentum (动量)
    "qd": "momentum", "sd": "momentum", "zd": "momentum",
    "jqd": "momentum", "jsd": "momentum", "jzd": "momentum",
}

SUBSTYLE_NAMES = {
    "reversal": "超跌反转",
    "trend_following": "趋势跟踪",
    "mean_reversion": "均值回归",
    "liquidity": "流动性",
    "momentum": "动量",
}


class ExposureEngine:
    """风格暴露引擎 - 分析组合的风格暴露结构"""

    @classmethod
    def compute_style_exposure(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame) -> Dict[str, float]:
        """
        计算TopN组合的风格暴露

        Args:
            topn_df: TopN股票，需包含 symbol 列
            cs_df: 全市场CS数据，需包含 symbol + 因子列

        Returns:
            风格暴露字典 {style: exposure_pct}
        """
        if topn_df.is_empty() or cs_df.is_empty():
            return {}

        # 获取TopN的因子数据
        symbols = topn_df["symbol"].to_list()
        topn_cs = cs_df.filter(pl.col("symbol").is_in(symbols))

        if topn_cs.is_empty():
            return {}

        # 计算每个风格族的暴露度
        style_exposure = {}
        for style, name in STYLE_NAMES.items():
            factors = [f for f, s in FACTOR_STYLE_MAP.items() if s == style]
            available = [f for f in factors if f in topn_cs.columns]
            if not available:
                continue

            # 取TopN各因子的均值，与全市场均值对比
            topn_means = [topn_cs[f].mean() for f in available if topn_cs[f].mean() is not None]
            market_means = [cs_df[f].mean() for f in available if cs_df[f].mean() is not None]

            if topn_means and market_means:
                # 暴露度 = TopN均值 / 全市场均值（归一化）
                ratios = []
                for tm, mm in zip(topn_means, market_means):
                    if mm and abs(mm) > 1e-10:
                        ratios.append(tm / mm)
                if ratios:
                    style_exposure[style] = np.mean(ratios)

        # 归一化为百分比
        total = sum(abs(v) for v in style_exposure.values())
        if total > 0:
            style_exposure = {k: v / total for k, v in style_exposure.items()}

        return style_exposure

    @classmethod
    def compute_substyle_exposure(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame) -> Dict[str, float]:
        """
        计算TopN组合的子风格暴露（更细粒度）
        """
        if topn_df.is_empty() or cs_df.is_empty():
            return {}

        symbols = topn_df["symbol"].to_list()
        topn_cs = cs_df.filter(pl.col("symbol").is_in(symbols))

        if topn_cs.is_empty():
            return {}

        substyle_exposure = {}
        for substyle, name in SUBSTYLE_NAMES.items():
            factors = [f for f, s in FACTOR_SUBSTYLE_MAP.items() if s == substyle]
            available = [f for f in factors if f in topn_cs.columns]
            if not available:
                continue

            # 使用z-score标准化后的因子值
            topn_vals = []
            mkt_vals = []
            for f in available:
                mkt_mean = cs_df[f].mean()
                mkt_std = cs_df[f].std()
                if mkt_mean is not None and mkt_std and mkt_std > 1e-10:
                    topn_z = (topn_cs[f].mean() - mkt_mean) / mkt_std
                    topn_vals.append(topn_z)

            if topn_vals:
                substyle_exposure[substyle] = float(np.mean(topn_vals))

        return substyle_exposure

    @classmethod
    def compute_factor_contribution(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame,
                                     score_col: str = "score") -> Dict[str, float]:
        """
        计算各因子对TopN选股的贡献度

        通过分析TopN股票在各因子上的排名分布，判断哪些因子主导了选股
        """
        if topn_df.is_empty() or cs_df.is_empty():
            return {}

        symbols = topn_df["symbol"].to_list()
        topn_cs = cs_df.filter(pl.col("symbol").is_in(symbols))

        if topn_cs.is_empty():
            return {}

        contributions = {}
        factor_cols = [c for c in cs_df.columns if c in FACTOR_STYLE_MAP]

        for f in factor_cols:
            # TopN在该因子上的排名百分位均值
            mkt_mean = cs_df[f].mean()
            mkt_std = cs_df[f].std()
            if mkt_mean is None or mkt_std is None or mkt_std < 1e-10:
                continue

            topn_z = (topn_cs[f] - mkt_mean) / mkt_std
            avg_z = topn_z.mean()
            if avg_z is not None:
                contributions[f] = float(abs(avg_z))

        # 归一化
        total = sum(contributions.values())
        if total > 0:
            contributions = {k: v / total for k, v in contributions.items()}

        # 按贡献度排序
        return dict(sorted(contributions.items(), key=lambda x: -x[1]))

    @classmethod
    def detect_style_collapse(cls, style_exposure: Dict[str, float],
                               threshold: float = 0.55) -> Dict:
        """
        检测风格塌缩

        Args:
            style_exposure: 风格暴露字典
            threshold: 单风格最大占比阈值

        Returns:
            检测结果
        """
        if not style_exposure:
            return {"is_collapsed": True, "dominant_style": None, "max_pct": 0.0}

        max_style = max(style_exposure, key=style_exposure.get)
        max_pct = style_exposure[max_style]

        return {
            "is_collapsed": max_pct > threshold,
            "dominant_style": max_style,
            "dominant_name": STYLE_NAMES.get(max_style, max_style),
            "max_pct": max_pct,
            "threshold": threshold,
            "exposure": style_exposure,
        }
