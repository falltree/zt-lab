"""
Symbol Map - 股票代码映射表
管理股票代码与内部ID的映射关系
"""
from typing import Dict, Optional, List
from datetime import date, datetime
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("symbol_map", "datahub")


class SymbolMap:
    """股票代码映射表"""
    
    _instance = None
    _symbol_to_idx: Dict[str, int] = {}
    _idx_to_symbol: Dict[int, str] = {}
    _next_idx: int = 1
    _loaded: bool = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def load(cls):
        """加载映射表"""
        if cls._loaded:
            return
        
        try:
            map_path = PathGuard.get_meta_path("symbol_map.parquet")
            if PathGuard.exists(map_path):
                df = pl.read_parquet(map_path)
                for row in df.iter_rows(named=True):
                    symbol = row['symbol']
                    idx = row['symbol_index']
                    cls._symbol_to_idx[symbol] = idx
                    cls._idx_to_symbol[idx] = symbol
                    if idx >= cls._next_idx:
                        cls._next_idx = idx + 1
                logger.info(f"Loaded {len(cls._symbol_to_idx)} symbol mappings")
            cls._loaded = True
        except Exception as e:
            logger.error(f"Error loading symbol map: {e}")
    
    @classmethod
    def save(cls):
        """保存映射表"""
        try:
            data = [
                {'symbol': symbol, 'symbol_index': idx}
                for symbol, idx in cls._symbol_to_idx.items()
            ]
            df = pl.DataFrame(data)
            map_path = PathGuard.get_meta_path("symbol_map.parquet")
            PathGuard.ensure_dir(map_path.parent)
            df.write_parquet(map_path)
            logger.info(f"Saved {len(df)} symbol mappings")
        except Exception as e:
            logger.error(f"Error saving symbol map: {e}")
    
    @classmethod
    def get_idx(cls, symbol: str) -> int:
        """
        获取股票代码对应的内部ID
        
        Args:
            symbol: 股票代码
            
        Returns:
            内部ID
        """
        cls.load()
        if symbol not in cls._symbol_to_idx:
            cls._symbol_to_idx[symbol] = cls._next_idx
            cls._idx_to_symbol[cls._next_idx] = symbol
            cls._next_idx += 1
            cls.save()
        return cls._symbol_to_idx[symbol]
    
    @classmethod
    def get_symbol(cls, idx: int) -> Optional[str]:
        """
        获取内部ID对应的股票代码
        
        Args:
            idx: 内部ID
            
        Returns:
            股票代码
        """
        cls.load()
        return cls._idx_to_symbol.get(idx)
    
    @classmethod
    def get_all_symbols(cls) -> List[str]:
        """获取所有股票代码"""
        cls.load()
        return list(cls._symbol_to_idx.keys())
    
    @classmethod
    def get_all_indices(cls) -> List[int]:
        """获取所有内部ID"""
        cls.load()
        return list(cls._idx_to_symbol.keys())
