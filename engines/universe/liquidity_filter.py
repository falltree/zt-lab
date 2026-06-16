"""
Liquidity Filter - 流动性过滤器
过滤低流动性股票
"""
from typing import List, Optional
from datetime import date
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from core.config_loader import ConfigLoader

logger = Logger.get_logger("liquidity_filter", "datahub")


class LiquidityFilter:
    """
    流动性过滤器
    """
    
    # 默认最低日成交额（元）
    DEFAULT_MIN_AMOUNT = 10000000
    
    @classmethod
    def load_liquidity_data(cls, trade_date: date) -> Optional[pl.DataFrame]:
        """
        加载指定日期的流动性数据
        
        Args:
            trade_date: 交易日期
            
        Returns:
            包含成交额数据的DataFrame
        """
        try:
            raw_path = PathGuard.get_raw_path("daily")
            year = trade_date.year
            month = trade_date.month
            
            partition_path = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            
            if not PathGuard.exists(partition_path):
                logger.warning(f"Liquidity data not found: {partition_path}")
                return None
            
            df = pl.read_parquet(partition_path)
            df = df.filter(pl.col('date') == trade_date)
            
            return df
        
        except Exception as e:
            logger.error(f"Error loading liquidity data: {e}")
            return None
    
    @classmethod
    def filter_by_amount(cls, symbols: List[str], trade_date: date, 
                        min_amount: float = None) -> List[str]:
        """
        按成交额过滤股票
        
        Args:
            symbols: 股票代码列表
            trade_date: 交易日期
            min_amount: 最低日成交额
            
        Returns:
            满足流动性要求的股票列表
        """
        if min_amount is None:
            config = ConfigLoader.load("execution")
            min_amount = config.get("universe", {}).get("min_liquidity", cls.DEFAULT_MIN_AMOUNT)
        
        liquidity_df = cls.load_liquidity_data(trade_date)
        
        if liquidity_df is None or len(liquidity_df) == 0:
            logger.warning(f"No liquidity data for {trade_date}, skipping filter")
            return symbols
        
        # 过滤成交额
        liquid_symbols = liquidity_df.filter(
            pl.col('amount') >= min_amount
        )['symbol'].to_list()
        
        # 取交集
        result = [s for s in symbols if s in liquid_symbols]
        
        logger.info(f"Liquidity filter: {len(symbols)} -> {len(result)} symbols")
        return result
    
    @classmethod
    def filter_by_volume(cls, symbols: List[str], trade_date: date,
                        min_volume: int = None) -> List[str]:
        """
        按成交量过滤股票
        
        Args:
            symbols: 股票代码列表
            trade_date: 交易日期
            min_volume: 最低日成交量
            
        Returns:
            满足流动性要求的股票列表
        """
        if min_volume is None:
            min_volume = 100000  # 默认10万股
        
        liquidity_df = cls.load_liquidity_data(trade_date)
        
        if liquidity_df is None or len(liquidity_df) == 0:
            logger.warning(f"No liquidity data for {trade_date}, skipping filter")
            return symbols
        
        # 过滤成交量
        liquid_symbols = liquidity_df.filter(
            pl.col('volume') >= min_volume
        )['symbol'].to_list()
        
        # 取交集
        result = [s for s in symbols if s in liquid_symbols]
        
        logger.info(f"Volume filter: {len(symbols)} -> {len(result)} symbols")
        return result
    
    @classmethod
    def get_average_amount(cls, symbol: str, days: int = 20) -> Optional[float]:
        """
        获取股票的平均日成交额
        
        Args:
            symbol: 股票代码
            days: 计算天数
            
        Returns:
            平均日成交额
        """
        try:
            raw_path = PathGuard.get_raw_path("daily")
            parquet_files = sorted(Path(raw_path).glob("**/*.parquet"), reverse=True)[:days//20+1]
            
            if not parquet_files:
                return None
            
            dfs = [pl.read_parquet(f) for f in parquet_files]
            combined_df = pl.concat(dfs)
            
            symbol_df = combined_df.filter(pl.col('symbol') == symbol)
            
            if len(symbol_df) == 0:
                return None
            
            return symbol_df['amount'].mean()
        
        except Exception as e:
            logger.error(f"Error calculating average amount for {symbol}: {e}")
            return None
