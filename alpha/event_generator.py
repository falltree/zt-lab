"""
事件因子生成器 - 用于在 FactorEngine 层面扩展因子
"""

import pandas as pd
import numpy as np
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha.event_generator')


class EventGenerator:
    """事件因子生成器"""

    def __init__(self, config=None):
        self.config = config or {}

    def build_event_factors(self, df, factor_names=None):
        """
        基于原始因子构建事件因子（在 FactorEngine 层调用）

        Args:
            df: 包含原始因子的 DataFrame（Pandas 或 Polars）
            factor_names: 需要处理的因子列表

        Returns:
            DataFrame: 包含原始因子+事件因子的数据
        """
        # 先转换为 Pandas 处理
        if not isinstance(df, pd.DataFrame):
            try:
                df_pd = df.to_pandas()
            except Exception:
                df_pd = pd.DataFrame(df)
        else:
            df_pd = df.copy()

        # 如果没有指定因子列表，使用默认因子
        if factor_names is None:
            factor_names = [
                'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
                'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
                'mb', 'ub', 'lb', 'bb', 'band_width',
                'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
                'vol', 'mavol5', 'mavol35',
                'dif', 'dea', 'macd',
                'mtm', 'mtmma',
                'cci',
                'pdi', 'mdi', 'adx',
                'br', 'ar',
                'cr',
                'vr',
                'psy',
                'adtm',
                'k', 'd', 'j',
                'rsi1', 'rsi2', 'rsi3',
            ]

        logger.info(f"Building event factors for {len(factor_names)} raw factors")

        # 只处理在 df 中存在的因子
        valid_factors = [f for f in factor_names if f in df_pd.columns]

        if not valid_factors:
            logger.warning("No valid factors found to build events")
            return df_pd

        # 确保索引正确（date, symbol_index）
        if 'date' in df_pd.columns and 'symbol_index' in df_pd.columns:
            df_pd = df_pd.set_index(['date', 'symbol_index']).sort_index()

        # 构建事件因子
        new_columns = {}

        for factor_name in valid_factors:
            # 获取原始因子
            x = df_pd[factor_name]

            # 1. diff 因子
            diff = x.groupby(level=1).diff()
            new_columns[f"{factor_name}_diff"] = diff

            # 2. soft 因子（标准化过的因子）
            factor_std = x.groupby(level=0).transform(lambda x: x.rolling(20, min_periods=10).std())
            soft = x / (factor_std + 1e-6)
            new_columns[f"{factor_name}_soft"] = soft

            # 3. decay 因子（指数衰减平滑）
            decay = soft.groupby(level=1).transform(lambda x: x.ewm(halflife=3).mean())
            new_columns[f"{factor_name}_decay"] = decay

            # 4. signal/cross（交叉信号）
            # 这里添加简单的信号
            roll_mean = x.groupby(level=1).transform(lambda x: x.rolling(5).mean())
            cross = np.sign(x - roll_mean)
            new_columns[f"{factor_name}_cross"] = cross

        # 合并到原 DataFrame
        for col_name, col_data in new_columns.items():
            df_pd[col_name] = col_data

        logger.info(f"Added {len(new_columns)} event factors")

        return df_pd
