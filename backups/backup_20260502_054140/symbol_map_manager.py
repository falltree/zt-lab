import os
import json
import pandas as pd
from typing import Dict, List, Tuple, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger()

class SymbolMapManager:
    """
    股票符号映射管理器
    
    功能：
    - 管理 symbol ↔ symbol_index 的双向映射
    - 持久化存储到 JSON 文件
    - 支持动态扩展（当新增股票时）
    
    架构：
    - 计算轨：只使用 symbol_index（性能最优）
    - 观测轨：按需还原 symbol（查询验证）
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.storage_path = config['storage']['raw_path']
        self.symbol_map_path = os.path.join(self.storage_path, 'symbol_map.json')
        
        # 初始化空映射
        self.symbol_to_index: Dict[str, int] = {}
        self.index_to_symbol: Dict[int, str] = {}
        
        # 尝试加载已有映射
        self._load_map()
    
    def _load_map(self):
        """加载已有的 symbol map"""
        if os.path.exists(self.symbol_map_path):
            try:
                with open(self.symbol_map_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.symbol_to_index = data.get('symbol_to_index', {})
                    self.index_to_symbol = {
                        int(k): v for k, v in data.get('index_to_symbol', {}).items()
                    }
                logger.info(f"Loaded symbol map with {len(self.symbol_to_index)} symbols")
            except Exception as e:
                logger.error(f"Failed to load symbol map: {e}")
    
    def _save_map(self):
        """保存 symbol map 到文件"""
        os.makedirs(os.path.dirname(self.symbol_map_path), exist_ok=True)
        data = {
            'symbol_to_index': self.symbol_to_index,
            'index_to_symbol': self.index_to_symbol
        }
        try:
            with open(self.symbol_map_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved symbol map with {len(self.symbol_to_index)} symbols")
        except Exception as e:
            logger.error(f"Failed to save symbol map: {e}")
    
    def register_symbols(self, symbols: List[str]):
        """
        注册一组股票代码
        
        Args:
            symbols: 股票代码列表（如 ['000001', '000002', ...]）
        """
        for symbol in symbols:
            if symbol not in self.symbol_to_index:
                new_index = len(self.symbol_to_index)
                self.symbol_to_index[symbol] = new_index
                self.index_to_symbol[new_index] = symbol
                logger.debug(f"Registered symbol: {symbol} ↔ {new_index}")
        
        self._save_map()
    
    def get_index(self, symbol: str) -> Optional[int]:
        """获取 symbol 对应的 index"""
        return self.symbol_to_index.get(symbol)
    
    def get_symbol(self, index: int) -> Optional[str]:
        """获取 index 对应的 symbol"""
        return self.index_to_symbol.get(index)
    
    def batch_get_indices(self, symbols: List[str]) -> List[Optional[int]]:
        """批量获取 symbol 对应的 indices"""
        return [self.get_index(s) for s in symbols]
    
    def batch_get_symbols(self, indices: List[int]) -> List[Optional[str]]:
        """批量获取 index 对应的 symbols"""
        return [self.get_symbol(i) for i in indices]
    
    def add_index_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        给 DataFrame 添加 symbol_index 列（替换 symbol 列）
        
        计算轨使用：将 symbol 替换为 index
        """
        if 'stock_code' not in df.columns:
            logger.warning("No 'stock_code' column found in DataFrame")
            return df
        
        result_df = df.copy()
        
        # 获取 indices
        indices = self.batch_get_indices(result_df['stock_code'].tolist())
        result_df['symbol_index'] = indices
        
        # 移除原始 symbol 列（可选保留，默认移除）
        result_df = result_df.drop(columns=['stock_code', 'stock_name', 'data_cycle', 'adj_type', 'exchange'], errors='ignore')
        
        return result_df
    
    def restore_symbols_in_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        从 DataFrame 还原 symbol 列
        
        观测轨使用：按需恢复
        """
        if 'symbol_index' not in df.columns:
            logger.warning("No 'symbol_index' column found in DataFrame")
            return df
        
        result_df = df.copy()
        
        # 还原 symbols
        symbols = self.batch_get_symbols(result_df['symbol_index'].tolist())
        result_df['stock_code'] = symbols
        
        # 可选：保留 index 列，或者移除
        # result_df = result_df.drop(columns=['symbol_index'])
        
        return result_df
    
    def get_all_symbols(self) -> List[str]:
        """获取所有注册的 symbols"""
        return list(self.symbol_to_index.keys())
    
    def get_all_indices(self) -> List[int]:
        """获取所有注册的 indices"""
        return list(self.index_to_symbol.keys())
    
    def get_symbol_info(self) -> pd.DataFrame:
        """获取股票信息 DataFrame（供观测使用）"""
        data = []
        for idx, symbol in self.index_to_symbol.items():
            data.append({
                'symbol_index': idx,
                'stock_code': symbol
            })
        return pd.DataFrame(data)
