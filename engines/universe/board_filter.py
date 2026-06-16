"""
Board Filter - 板块过滤器
过滤特定板块的股票
"""
from typing import List, Set
from core.config_loader import ConfigLoader
from core.logger import Logger

from engines.universe.symbol_registry import SymbolRegistry

logger = Logger.get_logger("board_filter", "datahub")


class BoardFilter:
    """
    板块过滤器
    """
    
    # 交易所代码映射
    EXCHANGE_MAP = {
        'SH': 'Shanghai',
        'SZ': 'Shenzhen',
        'BJ': 'Beijing'
    }
    
    @classmethod
    def get_exchange(cls, symbol: str) -> str:
        """
        获取股票交易所
        
        Args:
            symbol: 股票代码
            
        Returns:
            交易所名称
        """
        if symbol.startswith('6'):
            return 'SH'
        elif symbol.startswith(('0', '3')):
            return 'SZ'
        elif symbol.startswith(('8', '4')):
            return 'BJ'
        return 'Unknown'
    
    @classmethod
    def filter_by_exchange(cls, symbols: List[str], allowed_exchanges: List[str]) -> List[str]:
        """
        按交易所过滤股票
        
        Args:
            symbols: 股票代码列表
            allowed_exchanges: 允许的交易所列表
            
        Returns:
            过滤后的股票列表
        """
        result = []
        
        for symbol in symbols:
            exchange = cls.get_exchange(symbol)
            if exchange in allowed_exchanges:
                result.append(symbol)
        
        logger.info(f"Exchange filter: {len(symbols)} -> {len(result)} symbols")
        return result
    
    @classmethod
    def exclude_beijing(cls, symbols: List[str]) -> List[str]:
        """
        排除北京交易所股票
        
        Args:
            symbols: 股票代码列表
            
        Returns:
            过滤后的股票列表
        """
        return cls.filter_by_exchange(symbols, ['SH', 'SZ'])
    
    @classmethod
    def filter_by_boards(cls, symbols: List[str], allowed_boards: List[str]) -> List[str]:
        """
        按板块过滤股票
        
        Args:
            symbols: 股票代码列表
            allowed_boards: 允许的板块列表
            
        Returns:
            过滤后的股票列表
        """
        result = []
        
        for symbol in symbols:
            info = SymbolRegistry.get(symbol)
            if info and info.board in allowed_boards:
                result.append(symbol)
        
        logger.info(f"Board filter: {len(symbols)} -> {len(result)} symbols")
        return result
    
    @classmethod
    def filter_excluded_boards(cls, symbols: List[str]) -> List[str]:
        """
        过滤排除的板块
        
        Returns:
            过滤后的股票列表
        """
        config = ConfigLoader.load("execution")
        excluded_boards = config.get("universe", {}).get("exclude_boards", ["BJ"])
        
        result = []
        for symbol in symbols:
            exchange = cls.get_exchange(symbol)
            if exchange not in excluded_boards:
                result.append(symbol)
        
        logger.info(f"Excluded boards filter: {len(symbols)} -> {len(result)} symbols")
        return result
