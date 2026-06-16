"""
Listing Validator - 上市日期验证器
验证股票是否满足上市天数要求
"""
from typing import List, Optional
from datetime import date, timedelta
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

from engines.universe.symbol_registry import SymbolRegistry

logger = Logger.get_logger("listing_validator", "datahub")


class ListingValidator:
    """
    上市日期验证器
    """
    
    # 默认最低上市天数
    DEFAULT_MIN_LIST_DAYS = 252
    
    @classmethod
    def validate_listing_days(cls, symbol: str, min_days: int = None) -> bool:
        """
        验证股票是否满足最低上市天数要求
        
        Args:
            symbol: 股票代码
            min_days: 最低上市天数
            
        Returns:
            是否满足要求
        """
        if min_days is None:
            min_days = cls.DEFAULT_MIN_LIST_DAYS
        
        info = SymbolRegistry.get(symbol)
        if info is None:
            logger.warning(f"Symbol {symbol} not found in registry")
            return False
        
        if info.listing_date is None:
            logger.warning(f"Symbol {symbol} has no listing date")
            return False
        
        if info.is_delist:
            return False
        
        today = date.today()
        list_days = (today - info.listing_date).days
        
        return list_days >= min_days
    
    @classmethod
    def filter_by_listing_days(cls, symbols: List[str], min_days: int = None) -> List[str]:
        """
        过滤不满足上市天数要求的股票
        
        Args:
            symbols: 股票代码列表
            min_days: 最低上市天数
            
        Returns:
            满足要求的股票列表
        """
        if min_days is None:
            min_days = cls.DEFAULT_MIN_LIST_DAYS
        
        valid_symbols = []
        for symbol in symbols:
            if cls.validate_listing_days(symbol, min_days):
                valid_symbols.append(symbol)
        
        logger.info(f"Filtered {len(symbols)} -> {len(valid_symbols)} symbols by listing days")
        return valid_symbols
    
    @classmethod
    def get_listing_date(cls, symbol: str) -> Optional[date]:
        """
        获取股票的上市日期
        
        Args:
            symbol: 股票代码
            
        Returns:
            上市日期
        """
        info = SymbolRegistry.get(symbol)
        if info:
            return info.listing_date
        return None
    
    @classmethod
    def get_list_days(cls, symbol: str) -> Optional[int]:
        """
        获取股票已上市天数
        
        Args:
            symbol: 股票代码
            
        Returns:
            已上市天数
        """
        listing_date = cls.get_listing_date(symbol)
        if listing_date:
            return (date.today() - listing_date).days
        return None
