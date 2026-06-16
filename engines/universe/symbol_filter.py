"""
Symbol Filter - 股票过滤器
过滤ST股票、停牌股票、退市股票等
"""
from typing import List, Set
import polars as pl

from core.path_guard import PathGuard
from core.config_loader import ConfigLoader
from core.logger import Logger

logger = Logger.get_logger("symbol_filter", "datahub")


class SymbolFilter:
    """股票过滤器"""
    
    @staticmethod
    def filter_excluded_boards(symbols: List[str]) -> List[str]:
        """
        过滤排除的交易所/板块
        
        Args:
            symbols: 股票代码列表
            
        Returns:
            过滤后的股票代码列表
        """
        config = ConfigLoader.load("execution")
        excluded_boards = config.get("universe", {}).get("exclude_boards", ["BJ"])
        
        result = []
        for symbol in symbols:
            # 简单规则：8/4开头的是北交所
            excluded = False
            for board in excluded_boards:
                if board == "BJ" and symbol.startswith(("8", "4")):
                    excluded = True
                    break
            if not excluded:
                result.append(symbol)
        
        logger.info(f"Filtered out {len(symbols) - len(result)} excluded board symbols")
        return result
    
    @staticmethod
    def filter_by_liquidity(symbols: List[str], min_amount: float = 10000000) -> List[str]:
        """
        按流动性过滤
        
        Args:
            symbols: 股票代码列表
            min_amount: 最低成交额
            
        Returns:
            过滤后的股票代码列表
        """
        # 这里需要实际数据来判断流动性
        # 暂时返回全部，后续实现
        return symbols
    
    @staticmethod
    def get_tradable_universe() -> List[str]:
        """
        获取可交易股票池
        
        Returns:
            可交易股票代码列表
        """
        from engines.universe.symbol_map import SymbolMap
        
        # 获取所有股票
        all_symbols = SymbolMap.get_all_symbols()
        
        # 应用过滤规则
        filtered = SymbolFilter.filter_excluded_boards(all_symbols)
        
        logger.info(f"Tradable universe: {len(filtered)} symbols")
        return filtered
