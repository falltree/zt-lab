"""
ST Filter - ST股票过滤器
过滤ST、*ST、退市风险等股票
"""
from typing import List, Set, Optional
from datetime import date
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

from engines.universe.symbol_registry import SymbolRegistry

logger = Logger.get_logger("st_filter", "datahub")


class STFilter:
    """
    ST股票过滤器
    """
    
    # ST相关关键词
    ST_KEYWORDS = ['ST', '*ST', 'S*ST', 'SST', 'PT']
    
    @classmethod
    def is_st_stock(cls, symbol: str) -> bool:
        """
        判断是否为ST股票
        
        Args:
            symbol: 股票代码
            
        Returns:
            是否为ST股票
        """
        info = SymbolRegistry.get(symbol)
        if info:
            return info.is_st
        return False
    
    @classmethod
    def filter_stocks(cls, symbols: List[str]) -> List[str]:
        """
        过滤ST股票
        
        Args:
            symbols: 股票代码列表
            
        Returns:
            非ST股票列表
        """
        non_st_symbols = []
        
        for symbol in symbols:
            info = SymbolRegistry.get(symbol)
            if info and not info.is_st:
                non_st_symbols.append(symbol)
        
        logger.info(f"ST filter: {len(symbols)} -> {len(non_st_symbols)} symbols")
        return non_st_symbols
    
    @classmethod
    def get_st_symbols(cls) -> List[str]:
        """
        获取所有ST股票
        
        Returns:
            ST股票列表
        """
        all_symbols = SymbolRegistry.get_all_symbols()
        st_symbols = []
        
        for symbol in all_symbols:
            if cls.is_st_stock(symbol):
                st_symbols.append(symbol)
        
        return st_symbols
    
    @classmethod
    def update_st_status(cls, symbol: str, name: str) -> bool:
        """
        根据股票名称更新ST状态
        
        Args:
            symbol: 股票代码
            name: 股票名称
            
        Returns:
            是否为ST股票
        """
        is_st = any(keyword in name for keyword in cls.ST_KEYWORDS)
        SymbolRegistry.mark_st(symbol, is_st)
        
        if is_st:
            logger.info(f"Marked {symbol} as ST: {name}")
        
        return is_st
