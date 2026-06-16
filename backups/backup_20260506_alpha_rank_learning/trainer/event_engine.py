import polars as pl
from typing import Dict, List, Any, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger('event_engine')


class EventEngine:
    """
    事件因子引擎 - 生成状态变化事件

    核心思路：
    不是看因子的绝对值，而是看状态变化：
    - RSI=80 不重要，但 RSI从30上穿50 很重要
    - 价格=100 不重要，但 价格突破20日高点 很重要

    Level 2: Event Factor（从Raw Factor生成）

    全Polars向量化计算，高效处理大数据
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def generate(self, df: pl.DataFrame, event_types: List[str] = None) -> pl.DataFrame:
        """
        生成事件因子

        Args:
            df: 包含原始因子的DataFrame
            event_types: 指定生成的事件类型，None表示生成所有

        Returns:
            pl.DataFrame: 添加了事件因子列的DataFrame
        """
        if event_types is None:
            event_types = self._get_all_event_types()

        event_exprs = []

        for event_type in event_types:
            expr = self._create_event_expr(df, event_type)
            if expr is not None:
                event_exprs.append(expr)

        if event_exprs:
            df = df.with_columns(event_exprs)
            logger.debug(f"Generated {len(event_exprs)} event factors")

        return df

    def _get_all_event_types(self) -> List[str]:
        """获取所有支持的事件类型（去重）"""
        return [
            'ma_cross_up', 'ma_cross_down',
            'price_breakout_up', 'price_breakout_down',
            'vol_spike', 'vol_drop',
            'rsi_overbought', 'rsi_oversold',
            'rsi_cross_up', 'rsi_cross_down',
            'high_vol_enter', 'high_vol_exit',
            'volume_surge', 'volume_dry',
            'cci_overbought', 'cci_oversold',
            'cci_cross_up', 'cci_cross_down',
            'bollinger_break_up', 'bollinger_break_down',
            'ma5_above_ma20', 'ma5_below_ma20',
            'close_above_ma60', 'close_below_ma60',
        ]

    def _create_event_expr(self, df: pl.DataFrame, event_type: str) -> Optional[pl.Expr]:
        """根据事件类型创建表达式"""
        event_map = {
            'ma_cross_up': self._ma_cross_up,
            'ma_cross_down': self._ma_cross_down,
            'price_breakout_up': self._price_breakout_up,
            'price_breakout_down': self._price_breakout_down,
            'vol_spike': self._vol_spike,
            'vol_drop': self._vol_drop,
            'rsi_overbought': self._rsi_overbought,
            'rsi_oversold': self._rsi_oversold,
            'rsi_cross_up': self._rsi_cross_up,
            'rsi_cross_down': self._rsi_cross_down,
            'trend_start': self._trend_start,
            'trend_end': self._trend_end,
            'high_vol_enter': self._high_vol_enter,
            'high_vol_exit': self._high_vol_exit,
            'volume_surge': self._volume_surge,
            'volume_dry': self._volume_dry,
            'cci_overbought': self._cci_overbought,
            'cci_oversold': self._cci_oversold,
            'cci_cross_up': self._cci_cross_up,
            'cci_cross_down': self._cci_cross_down,
            'bollinger_break_up': self._bollinger_break_up,
            'bollinger_break_down': self._bollinger_break_down,
            'ma5_above_ma20': self._ma5_above_ma20,
            'ma5_below_ma20': self._ma5_below_ma20,
            'close_above_ma60': self._close_above_ma60,
            'close_below_ma60': self._close_below_ma60,
        }

        creator = event_map.get(event_type)
        if creator:
            try:
                return creator(df)
            except Exception as e:
                logger.debug(f"Failed to create event {event_type}: {e}")
        return None

    def _ma_cross_up(self, df: pl.DataFrame) -> pl.Expr:
        """MA金叉事件"""
        return (
            (pl.col('ma5') > pl.col('ma20')) &
            (pl.col('ma5').shift(1) <= pl.col('ma20').shift(1))
        ).cast(pl.Int8).alias('event_ma_cross_up')

    def _ma_cross_down(self, df: pl.DataFrame) -> pl.Expr:
        """MA死叉事件"""
        return (
            (pl.col('ma5') < pl.col('ma20')) &
            (pl.col('ma5').shift(1) >= pl.col('ma20').shift(1))
        ).cast(pl.Int8).alias('event_ma_cross_down')

    def _price_breakout_up(self, df: pl.DataFrame) -> pl.Expr:
        """价格向上突破20日高点"""
        return (
            pl.col('close') > pl.col('close').rolling_max(20)
        ).cast(pl.Int8).alias('event_price_breakout_up')

    def _price_breakout_down(self, df: pl.DataFrame) -> pl.Expr:
        """价格向下突破20日低点"""
        return (
            pl.col('close') < pl.col('close').rolling_min(20)
        ).cast(pl.Int8).alias('event_price_breakout_down')

    def _vol_spike(self, df: pl.DataFrame) -> pl.Expr:
        """成交量爆发事件"""
        vol_ma = pl.col('vol').rolling_mean(20)
        return (
            pl.col('vol') > vol_ma * 1.5
        ).cast(pl.Int8).alias('event_vol_spike')

    def _vol_drop(self, df: pl.DataFrame) -> pl.Expr:
        """成交量萎缩事件"""
        vol_ma = pl.col('vol').rolling_mean(20)
        return (
            pl.col('vol') < vol_ma * 0.5
        ).cast(pl.Int8).alias('event_vol_drop')

    def _rsi_overbought(self, df: pl.DataFrame) -> pl.Expr:
        """RSI超买事件"""
        return (
            pl.col('rsi2') > 70
        ).cast(pl.Int8).alias('event_rsi_overbought')

    def _rsi_oversold(self, df: pl.DataFrame) -> pl.Expr:
        """RSI超卖事件"""
        return (
            pl.col('rsi2') < 30
        ).cast(pl.Int8).alias('event_rsi_oversold')

    def _rsi_cross_up(self, df: pl.DataFrame) -> pl.Expr:
        """RSI上穿50事件"""
        return (
            (pl.col('rsi2') > 50) &
            (pl.col('rsi2').shift(1) <= 50)
        ).cast(pl.Int8).alias('event_rsi_cross_up')

    def _rsi_cross_down(self, df: pl.DataFrame) -> pl.Expr:
        """RSI下穿50事件"""
        return (
            (pl.col('rsi2') < 50) &
            (pl.col('rsi2').shift(1) >= 50)
        ).cast(pl.Int8).alias('event_rsi_cross_down')

    def _trend_start(self, df: pl.DataFrame) -> pl.Expr:
        """趋势开始事件（MA5上穿MA20）"""
        return self._ma_cross_up(df)

    def _trend_end(self, df: pl.DataFrame) -> pl.Expr:
        """趋势结束事件（MA5下穿MA20）"""
        return self._ma_cross_down(df)

    def _high_vol_enter(self, df: pl.DataFrame) -> pl.Expr:
        """进入高波动状态"""
        vol_std = pl.col('vol').rolling_std(20)
        vol_mean = pl.col('vol').rolling_mean(20)
        return (
            vol_std > vol_mean * 0.3
        ).cast(pl.Int8).alias('event_high_vol_enter')

    def _high_vol_exit(self, df: pl.DataFrame) -> pl.Expr:
        """退出高波动状态"""
        vol_std = pl.col('vol').rolling_std(20)
        vol_mean = pl.col('vol').rolling_mean(20)
        return (
            vol_std < vol_mean * 0.2
        ).cast(pl.Int8).alias('event_high_vol_exit')

    def _volume_surge(self, df: pl.DataFrame) -> pl.Expr:
        """成交量突增"""
        vol_ma5 = pl.col('vol').rolling_mean(5)
        vol_ma20 = pl.col('vol').rolling_mean(20)
        return (
            (vol_ma5 > vol_ma20 * 1.5) &
            (pl.col('vol') > pl.col('vol').shift(1) * 1.2)
        ).cast(pl.Int8).alias('event_volume_surge')

    def _volume_dry(self, df: pl.DataFrame) -> pl.Expr:
        """成交量枯竭"""
        vol_ma5 = pl.col('vol').rolling_mean(5)
        vol_ma20 = pl.col('vol').rolling_mean(20)
        return (
            (vol_ma5 < vol_ma20 * 0.5) &
            (pl.col('vol') < pl.col('vol').shift(1) * 0.8)
        ).cast(pl.Int8).alias('event_volume_dry')

    def _cci_overbought(self, df: pl.DataFrame) -> pl.Expr:
        """CCI超买"""
        return (
            pl.col('cci') > 100
        ).cast(pl.Int8).alias('event_cci_overbought')

    def _cci_oversold(self, df: pl.DataFrame) -> pl.Expr:
        """CCI超卖"""
        return (
            pl.col('cci') < -100
        ).cast(pl.Int8).alias('event_cci_oversold')

    def _cci_cross_up(self, df: pl.DataFrame) -> pl.Expr:
        """CCI上穿0"""
        return (
            (pl.col('cci') > 0) &
            (pl.col('cci').shift(1) <= 0)
        ).cast(pl.Int8).alias('event_cci_cross_up')

    def _cci_cross_down(self, df: pl.DataFrame) -> pl.Expr:
        """CCI下穿0"""
        return (
            (pl.col('cci') < 0) &
            (pl.col('cci').shift(1) >= 0)
        ).cast(pl.Int8).alias('event_cci_cross_down')

    def _bollinger_break_up(self, df: pl.DataFrame) -> pl.Expr:
        """布林带上轨突破"""
        mb = pl.col('close').rolling_mean(20)
        std = pl.col('close').rolling_std(20)
        ub = mb + 2 * std
        return (
            pl.col('close') > ub
        ).cast(pl.Int8).alias('event_bollinger_break_up')

    def _bollinger_break_down(self, df: pl.DataFrame) -> pl.Expr:
        """布林带下轨突破"""
        mb = pl.col('close').rolling_mean(20)
        std = pl.col('close').rolling_std(20)
        lb = mb - 2 * std
        return (
            pl.col('close') < lb
        ).cast(pl.Int8).alias('event_bollinger_break_down')

    def _ma5_above_ma20(self, df: pl.DataFrame) -> pl.Expr:
        """MA5在MA20上方"""
        return (
            pl.col('ma5') > pl.col('ma20')
        ).cast(pl.Int8).alias('event_ma5_above_ma20')

    def _ma5_below_ma20(self, df: pl.DataFrame) -> pl.Expr:
        """MA5在MA20下方"""
        return (
            pl.col('ma5') < pl.col('ma20')
        ).cast(pl.Int8).alias('event_ma5_below_ma20')

    def _close_above_ma60(self, df: pl.DataFrame) -> pl.Expr:
        """价格在MA60上方"""
        return (
            pl.col('close') > pl.col('ma60')
        ).cast(pl.Int8).alias('event_close_above_ma60')

    def _close_below_ma60(self, df: pl.DataFrame) -> pl.Expr:
        """价格在MA60下方"""
        return (
            pl.col('close') < pl.col('ma60')
        ).cast(pl.Int8).alias('event_close_below_ma60')

    def get_event_summary(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        获取事件统计摘要

        Returns:
            DataFrame: 每个事件的统计信息
        """
        event_cols = [c for c in df.columns if c.startswith('event_')]

        if not event_cols:
            return pl.DataFrame()

        summary_data = []
        for col in event_cols:
            daily_counts = (
                df.group_by('date')
                .agg(pl.col(col).sum().alias('count'))
            )
            avg_per_day = daily_counts.select(pl.col('count').mean()).item()

            summary_data.append({
                'event': col.replace('event_', ''),
                'total_count': df[col].sum(),
                'avg_per_day': avg_per_day,
                'coverage_rate': df[col].mean()
            })

        return pl.DataFrame(summary_data).sort('total_count', descending=True)