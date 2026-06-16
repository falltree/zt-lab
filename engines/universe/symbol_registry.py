"""
Symbol Registry - 股票符号注册表
管理所有股票的元信息
"""
from typing import Dict, Optional, List
from datetime import date, datetime
from dataclasses import dataclass, asdict
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("symbol_registry", "datahub")


@dataclass
class StockInfo:
    """股票信息"""
    symbol: str
    symbol_index: int
    name: str
    board: str
    industry: str
    listing_date: Optional[date]
    delist_date: Optional[date]
    is_st: bool = False
    is_suspended: bool = False
    is_delist: bool = False
    updated_at: datetime = None


class SymbolRegistry:
    """
    股票符号注册表
    """
    
    _instance = None
    _registry: Dict[str, StockInfo] = {}
    _loaded: bool = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def load(cls) -> None:
        """加载注册表"""
        if cls._loaded:
            return
        
        try:
            registry_path = PathGuard.get_meta_path("symbol_registry.parquet")
            if PathGuard.exists(registry_path):
                df = pl.read_parquet(registry_path)
                for row in df.iter_rows(named=True):
                    info = StockInfo(**row)
                    cls._registry[info.symbol] = info
                logger.info(f"Loaded {len(cls._registry)} symbol registry entries")
            cls._loaded = True
        except Exception as e:
            logger.error(f"Error loading symbol registry: {e}")
    
    @classmethod
    def save(cls) -> None:
        """保存注册表"""
        try:
            data = [asdict(info) for info in cls._registry.values()]
            df = pl.DataFrame(data)
            registry_path = PathGuard.get_meta_path("symbol_registry.parquet")
            PathGuard.ensure_dir(registry_path.parent)
            df.write_parquet(registry_path)
            logger.info(f"Saved {len(df)} symbol registry entries")
        except Exception as e:
            logger.error(f"Error saving symbol registry: {e}")
    
    @classmethod
    def register(cls, info: StockInfo) -> None:
        """
        注册股票
        
        Args:
            info: 股票信息
        """
        cls._registry[info.symbol] = info
        logger.debug(f"Registered symbol: {info.symbol}")
    
    @classmethod
    def get(cls, symbol: str) -> Optional[StockInfo]:
        """
        获取股票信息
        
        Args:
            symbol: 股票代码
            
        Returns:
            股票信息
        """
        cls.load()
        return cls._registry.get(symbol)
    
    @classmethod
    def get_all_symbols(cls) -> List[str]:
        """获取所有股票代码"""
        cls.load()
        return list(cls._registry.keys())
    
    @classmethod
    def get_active_symbols(cls) -> List[str]:
        """获取所有活跃股票（未退市、未停牌）"""
        cls.load()
        return [
            symbol for symbol, info in cls._registry.items()
            if not info.is_delist and not info.is_suspended
        ]
    
    @classmethod
    def get_tradable_symbols(cls) -> List[str]:
        """获取可交易股票（排除ST、退市、停牌）"""
        cls.load()
        return [
            symbol for symbol, info in cls._registry.items()
            if not info.is_delist and not info.is_suspended and not info.is_st
        ]
    
    @classmethod
    def get_by_board(cls, board: str) -> List[str]:
        """获取指定板块的股票"""
        cls.load()
        return [
            symbol for symbol, info in cls._registry.items()
            if info.board == board
        ]
    
    @classmethod
    def get_by_industry(cls, industry: str) -> List[str]:
        """获取指定行业的股票"""
        cls.load()
        return [
            symbol for symbol, info in cls._registry.items()
            if info.industry == industry
        ]
    
    @classmethod
    def mark_st(cls, symbol: str, is_st: bool = True) -> None:
        """
        标记ST状态
        
        Args:
            symbol: 股票代码
            is_st: 是否ST
        """
        if symbol in cls._registry:
            cls._registry[symbol].is_st = is_st
            cls._registry[symbol].updated_at = datetime.now()
    
    @classmethod
    def mark_suspended(cls, symbol: str, is_suspended: bool = True) -> None:
        """
        标记停牌状态
        
        Args:
            symbol: 股票代码
            is_suspended: 是否停牌
        """
        if symbol in cls._registry:
            cls._registry[symbol].is_suspended = is_suspended
            cls._registry[symbol].updated_at = datetime.now()
    
    @classmethod
    def mark_delist(cls, symbol: str, delist_date: date) -> None:
        """
        标记退市
        
        Args:
            symbol: 股票代码
            delist_date: 退市日期
        """
        if symbol in cls._registry:
            cls._registry[symbol].is_delist = True
            cls._registry[symbol].delist_date = delist_date
            cls._registry[symbol].updated_at = datetime.now()
    
    @classmethod
    def get_count(cls) -> int:
        """获取注册表中的股票数量"""
        cls.load()
        return len(cls._registry)
