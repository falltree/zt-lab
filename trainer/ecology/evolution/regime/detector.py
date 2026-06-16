"""Regime Detector - 市场状态检测。

接入现有RegimeFeatures引擎，为Evolution提供regime标签。
映射: regime_trend(6类) → blueprint regime(6类)
"""
import polars as pl
from typing import Dict, List, Optional
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("regime_detector", "trainhub")


class RegimeDetector:
    """市场状态检测器 - 接入现有RegimeFeatures"""

    # Blueprint要求的6种regime类型
    REGIME_TYPES = ["bull", "bear", "sideways", "panic", "volatility_expansion", "liquidity_crisis"]

    # 映射: RegimeFeatures的regime_trend → blueprint regime
    TREND_TO_REGIME = {
        0: "sideways",          # squeeze → sideways
        1: "bull",              # strong_trend → bull
        2: "sideways",          # weak_trend → sideways
        3: "panic",             # panic → panic
        4: "bull",              # momentum → bull
        5: "sideways",          # reversal → sideways
    }

    @classmethod
    def detect(cls, cs_df: pl.DataFrame) -> Dict[str, str]:
        """检测每个日期的市场状态。

        优先使用现有RegimeFeatures的regime_trend列。
        如不可用，使用基于市场收益率的简单规则。

        Returns:
            {date_str: regime_name}
        """
        if cs_df.is_empty():
            return {}

        # 方法1: 尝试使用现有RegimeFeatures
        regime_map = cls._detect_from_regime_features(cs_df)
        if regime_map:
            return regime_map

        # 方法2: 使用已保存的GMM模型
        regime_map = cls._detect_from_saved_model(cs_df)
        if regime_map:
            return regime_map

        # 方法3: 简单规则fallback
        return cls._simple_detect(cs_df)

    @classmethod
    def _detect_from_regime_features(cls, cs_df: pl.DataFrame) -> Dict[str, str]:
        """从CS数据中已有的regime_trend列检测"""
        if "regime_trend" not in cs_df.columns:
            return {}

        result = {}
        for row in cs_df.select(["date", "regime_trend"]).unique().iter_rows(named=True):
            date_str = str(row["date"])
            regime_int = row.get("regime_trend", 0)
            if regime_int is not None:
                result[date_str] = cls.TREND_TO_REGIME.get(int(regime_int), "sideways")

        if result:
            logger.info(f"Detected regimes from regime_trend column: {len(result)} dates")
        return result

    @classmethod
    def _detect_from_saved_model(cls, cs_df: pl.DataFrame) -> Dict[str, str]:
        """使用已保存的GMM模型检测"""
        try:
            import os
            model_dir = str(PathGuard.get_project_root() / "storage" / "models" / "regime")
            if not os.path.exists(model_dir):
                return {}

            from trainer.regime.regime_features import RegimeFeatures
            # 尝试加载模型并预测
            rf = RegimeFeatures()
            if hasattr(rf, 'load_model'):
                rf.load_model(model_dir)
                df_with_regime = rf.transform(cs_df)
                if "regime_trend" in df_with_regime.columns:
                    return cls._detect_from_regime_features(df_with_regime)
        except Exception as e:
            logger.debug(f"Failed to use saved GMM model: {e}")

        return {}

    @classmethod
    def _simple_detect(cls, cs_df: pl.DataFrame) -> Dict[str, str]:
        """简单规则检测 (fallback)

        基于市场平均收益率和波动率判断regime。
        """
        result = {}
        dates = sorted(cs_df["date"].unique().to_list())

        # 计算每日市场统计
        for date in dates:
            day = cs_df.filter(pl.col("date") == date)
            if day.is_empty():
                continue

            # 使用因子值的分布来推断市场状态
            n_stocks = len(day)

            # 计算因子z-score的均值 (作为市场方向代理)
            factor_cols = [c for c in day.columns if c not in ["date", "symbol", "year", "month"]]
            if not factor_cols:
                result[str(date)] = "sideways"
                continue

            # 使用ADX作为趋势代理
            if "adx" in day.columns:
                adx_vals = day["adx"].drop_nulls()
                avg_adx = float(adx_vals.mean()) if len(adx_vals) > 0 else 20.0

                # 使用MACD作为方向代理
                if "macd" in day.columns:
                    macd_vals = day["macd"].drop_nulls()
                    avg_macd = float(macd_vals.mean()) if len(macd_vals) > 0 else 0.0
                else:
                    avg_macd = 0.0

                # 使用band_width作为波动代理
                if "band_width" in day.columns:
                    bw_vals = day["band_width"].drop_nulls()
                    avg_bw = float(bw_vals.mean()) if len(bw_vals) > 0 else 0.5
                else:
                    avg_bw = 0.5

                # 分类规则
                if avg_adx > 40 and avg_macd > 0:
                    regime = "bull"
                elif avg_adx > 40 and avg_macd < 0:
                    regime = "bear"
                elif avg_bw > 1.5:
                    regime = "volatility_expansion"
                elif avg_adx > 35 and avg_bw < 0.3:
                    regime = "panic"
                else:
                    regime = "sideways"
            else:
                regime = "sideways"

            result[str(date)] = regime

        # 统计regime分布
        regime_counts = {}
        for r in result.values():
            regime_counts[r] = regime_counts.get(r, 0) + 1
        logger.info(f"Simple regime detection: {regime_counts}")

        return result
