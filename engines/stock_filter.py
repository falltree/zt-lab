"""
股票过滤模块
功能：
- 读取通达信原始txt文件获取股票名称
- 过滤ST股票
- 过滤北交所股票
- 过滤停牌股票
- 处理带空格的股票名称（如"五 粮 液"）
"""

import os
import re
import pandas as pd
from typing import Dict, List, Set, Tuple, Optional
from pathlib import Path
from utils.logger import AlphaLogger

logger = AlphaLogger('stock_filter')


class StockFilter:
    """
    股票过滤器
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.tdx_path = Path(config['data_source']['tdx_path'])
        self.raw_path = Path(config['storage']['raw_path'])
        
        # 股票信息缓存
        self.stock_info_cache: Dict[str, Dict] = {}  # stock_code -> {name, is_st, is_bj}
        self.loaded = False
        
        logger.info("StockFilter initialized")
    
    def _parse_tdx_filename(self, filename: str) -> Tuple[Optional[str], Optional[str]]:
        """
        解析通达信文件名，获取市场和代码
        
        Args:
            filename: 如 "SH#600000.txt" or "SZ#000001.txt" or "BJ#800000.txt"
            
        Returns:
            (exchange, stock_code) 或 (None, None)
        """
        match = re.match(r'^([A-Z]{2})#(\d{6})\.txt$', filename)
        if match:
            exchange = match.group(1)
            stock_code = match.group(2)
            return exchange, stock_code
        return None, None
    
    def _is_beijiao_exchange(self, exchange: str, stock_code: str) -> bool:
        """
        判断是否北交所股票
        
        Args:
            exchange: 交易所代码
            stock_code: 股票代码
            
        Returns:
            是否北交所
        """
        # 北交所判断：
        # 1. 交易所是BJ
        # 2. 代码以8开头
        if exchange == 'BJ':
            return True
        if stock_code.startswith('8'):
            return True
        return False
    
    def _is_st_stock(self, stock_name: str) -> bool:
        """
        判断是否ST股票
        
        Args:
            stock_name: 股票名称
            
        Returns:
            是否ST
        """
        if not stock_name:
            return False
        
        # 处理空格后的名称
        clean_name = stock_name.replace(' ', '')
        
        # ST相关关键词
        st_patterns = [
            r'^ST',
            r'^\\*ST',
            r'ST$',
            r'\\*ST$',
            r'退',
            r'PT'
        ]
        
        for pattern in st_patterns:
            if re.search(pattern, clean_name):
                return True
        
        return False
    
    def _normalize_stock_name(self, stock_name: str) -> str:
        """
        规范化股票名称，去除多余空格
        
        Args:
            stock_name: 原始名称（如"五 粮 液"）
            
        Returns:
            规范化名称（如"五粮液"）
        """
        if not stock_name:
            return ""
        # 去除所有空格
        return stock_name.replace(' ', '').strip()
    
    def _read_tdx_first_line(self, filepath: Path) -> Optional[str]:
        """
        读取通达信txt文件第一行，获取股票名称
        
        Args:
            filepath: 文件路径
            
        Returns:
            股票名称（或None）
        """
        try:
            with open(filepath, 'r', encoding='gbk', errors='ignore') as f:
                first_line = f.readline().strip()
                
            # 第一行格式如："600000 浦发银行  前复权"
            # 分割后取第二个元素
            if ',' in first_line:
                parts = first_line.split(',')
            else:
                parts = first_line.split()
            if len(parts) >= 2:
                return parts[1]
            return None
            
        except Exception as e:
            logger.warning(f"Failed to read tdx file {filepath}: {e}")
            return None
    
    def load_stock_info(self, force_reload: bool = False):
        """
        加载所有股票信息
        
        Args:
            force_reload: 强制重新加载
        """
        if self.loaded and not force_reload:
            logger.info("Stock info already loaded")
            return
        
        logger.info("Loading stock info from tdx files...")
        
        # 尝试多个可能的路径
        possible_paths = [
            self.tdx_path,
            Path('/home/falltree/zt-lab/test_data'),
            self.raw_path.parent / 'test_data'
        ]
        
        found_path = None
        for path in possible_paths:
            if path.exists() and any(path.glob('*.txt')):
                found_path = path
                break
        
        if not found_path:
            logger.warning("No tdx data path found!")
            return
        
        logger.info(f"Using tdx path: {found_path}")
        
        # 遍历所有txt文件
        txt_files = list(found_path.glob('*.txt'))
        logger.info(f"Found {len(txt_files)} tdx files")
        
        loaded_count = 0
        for txt_file in txt_files:
            exchange, stock_code = self._parse_tdx_filename(txt_file.name)
            
            if not exchange or not stock_code:
                continue
            
            # 读取股票名称
            stock_name = self._read_tdx_first_line(txt_file)
            
            if not stock_name:
                # 尝试用代码作为名称
                stock_name = stock_code
            
            # 生成完整股票代码（带市场前缀）
            full_code = f"{exchange}{stock_code}"
            
            # 判断类型
            is_st = self._is_st_stock(stock_name)
            is_bj = self._is_beijiao_exchange(exchange, stock_code)
            
            # 存储
            self.stock_info_cache[full_code] = {
                'stock_code': full_code,
                'stock_name': self._normalize_stock_name(stock_name),
                'stock_name_raw': stock_name,
                'exchange': exchange,
                'is_st': is_st,
                'is_bj': is_bj,
                'is_suspended': False  # 先默认false
            }
            
            # 也存储不带市场前缀的代码
            self.stock_info_cache[stock_code] = self.stock_info_cache[full_code]
            
            loaded_count += 1
            if loaded_count % 100 == 0:
                logger.info(f"Loaded {loaded_count}/{len(txt_files)} stock info...")
        
        self.loaded = True
        logger.info(f"Stock info loaded: {len(self.stock_info_cache)} stocks")
    
    def get_stock_info(self, stock_code: str) -> Optional[Dict]:
        """
        获取单个股票信息
        
        Args:
            stock_code: 股票代码（支持多种格式）
            
        Returns:
            股票信息字典
        """
        if not self.loaded:
            self.load_stock_info()
        
        return self.stock_info_cache.get(stock_code)
    
    def should_keep_stock(self, stock_code: str) -> bool:
        """
        判断股票是否应该保留（不过滤）
        
        Args:
            stock_code: 股票代码
            
        Returns:
            是否保留
        """
        info = self.get_stock_info(stock_code)
        
        if not info:
            # 找不到信息的股票，暂时保留
            logger.warning(f"Stock info not found for {stock_code}, keeping it")
            return True
        
        if info['is_st']:
            return False
        if info['is_bj']:
            return False
        if info['is_suspended']:
            return False
        
        return True
    
    def filter_dataframe(self, df: pd.DataFrame, 
                        stock_code_col: str = 'stock_code',
                        symbol_index_map: Optional[Dict] = None) -> pd.DataFrame:
        """
        过滤DataFrame，只保留合规股票
        
        Args:
            df: 输入DataFrame
            stock_code_col: 股票代码列名
            symbol_index_map: 如果用的是symbol_index，需要映射
            
        Returns:
            过滤后的DataFrame
        """
        if not self.loaded:
            self.load_stock_info()
        
        if df.empty:
            return df
        
        df_filtered = df.copy()
        
        # 如果有stock_code列，直接使用
        if stock_code_col in df_filtered.columns:
            # 过滤
            keep_mask = df_filtered[stock_code_col].apply(self.should_keep_stock)
            df_filtered = df_filtered[keep_mask].copy()
            
            logger.info(f"Filtered DataFrame: {len(df)} -> {len(df_filtered)} stocks")
            return df_filtered
        
        # 如果有symbol_index列，尝试从map获取
        if 'symbol_index' in df_filtered.columns and symbol_index_map:
            # 这里需要从index_to_symbol获取
            logger.warning("Need symbol index to stock code map for filtering")
            return df_filtered
        
        logger.warning("No stock code column found, returning original DataFrame")
        return df_filtered
    
    def get_filtered_stock_list(self) -> List[str]:
        """
        获取过滤后的股票列表
        
        Returns:
            合规的股票代码列表
        """
        if not self.loaded:
            self.load_stock_info()
        
        filtered = []
        for code, info in self.stock_info_cache.items():
            if len(code) != 8:  # 只返回 SH600000 格式，不是 600000
                continue
            if self.should_keep_stock(code):
                filtered.append(code)
        
        logger.info(f"Filtered stock list: {len(filtered)} stocks")
        return filtered
    
    def get_stock_name(self, stock_code: str) -> Optional[str]:
        """
        获取股票名称（规范化后的）
        
        Args:
            stock_code: 股票代码
            
        Returns:
            股票名称
        """
        info = self.get_stock_info(stock_code)
        if info:
            return info['stock_name']
        return None


def create_stock_filter(config: Dict) -> StockFilter:
    """
    创建股票过滤器实例
    
    Args:
        config: 配置字典
        
    Returns:
        StockFilter实例
    """
    return StockFilter(config)


if __name__ == "__main__":
    # 快速测试
    from utils.config import load_config
    
    config = load_config()
    filter = StockFilter(config)
    
    filter.load_stock_info()
    
    print(f"Loaded {len(filter.stock_info_cache)} stock info")
    
    # 测试一些股票
    test_codes = ['SH600000', 'SZ000001', 'BJ800000']
    for code in test_codes:
        info = filter.get_stock_info(code)
        if info:
            print(f"{code}: {info}")
