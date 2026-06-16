import pandas as pd
import os
from utils.logger import AlphaLogger
from engines.symbol_map_manager import SymbolMapManager
from engines.raw_engine import RawEngine
from engines.factor_engine import FactorEngine
from engines.cs_engine import CSEngine

logger = AlphaLogger('debug_engine')

class DebugEngine:
    """调试引擎 - 观测轨"""
    
    def __init__(self, config):
        self.config = config
        self.symbol_manager = SymbolMapManager(config)
        self.raw_engine = RawEngine(config)
        self.factor_engine = FactorEngine(config)
        self.cs_engine = CSEngine(config)
    
    def inspect_symbol(self, symbol, data_type='daily', start_date=None, end_date=None):
        """
        查看单个股票的数据
        
        Args:
            symbol: 股票代码
            data_type: 数据类型 ('daily', 'min60')
            start_date: 开始日期
            end_date: 结束日期
        """
        symbol_index = self.symbol_manager.get_index(symbol)
        if symbol_index is None:
            logger.error(f"Symbol {symbol} not found")
            return None
        
        raw_data = self.raw_engine.load_all_stocks(data_type, restore_symbols=True)
        if raw_data and symbol in raw_data:
            df = raw_data[symbol]
            if len(df) > 0:
                if start_date:
                    df = df[df['date'] >= pd.to_datetime(start_date)]
                if end_date:
                    df = df[df['date'] <= pd.to_datetime(end_date)]
                return df
        
        return None
    
    def inspect_symbol_factors(self, symbol, data_type='daily', start_date=None, end_date=None):
        """
        查看单个股票的因子数据
        
        Args:
            symbol: 股票代码
            data_type: 数据类型 ('daily', 'min60')
            start_date: 开始日期
            end_date: 结束日期
        """
        factor_df = self.factor_engine.load_factors(data_type, restore_symbols=True)
        if factor_df is not None:
            df = factor_df[factor_df['stock_code'] == symbol]
            if start_date:
                df = df[df['date'] >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df['date'] <= pd.to_datetime(end_date)]
            return df
        return None
    
    def inspect_cross_section(self, date, data_type='daily', top_n=10):
        """
        查看某一日期的横截面数据
        
        Args:
            date: 日期
            data_type: 数据类型 ('daily', 'min60')
            top_n: 显示前N个股票
        """
        cs_df = self.cs_engine.load_cross_sections(data_type, restore_symbols=True)
        if cs_df is not None:
            df = cs_df[cs_df['date'] == pd.to_datetime(date)]
            if len(df) > 0 and top_n:
                df = df.head(top_n)
            return df
        return None
    
    def get_symbol_list(self):
        """获取所有股票列表"""
        return self.symbol_manager.get_all_symbols()
    
    def get_symbol_map(self):
        """获取symbol到symbol_index的映射"""
        return self.symbol_manager.symbol_to_index
    
    def inspect_data_quality(self, data_type='daily'):
        """
        检查数据质量
        
        Args:
            data_type: 数据类型 ('daily', 'min60')
        """
        report = {}
        
        raw_data = self.raw_engine.load_all_stocks(data_type, restore_symbols=True)
        if raw_data:
            report['raw_stocks'] = len(raw_data)
            total_records = sum(len(df) for df in raw_data.values())
            report['raw_records'] = total_records
        
        factor_df = self.factor_engine.load_factors(data_type, restore_symbols=True)
        if factor_df is not None:
            report['factor_records'] = len(factor_df)
            report['factor_columns'] = list(factor_df.columns)
        
        cs_df = self.cs_engine.load_cross_sections(data_type, restore_symbols=True)
        if cs_df is not None:
            report['cs_records'] = len(cs_df)
            report['cs_columns'] = list(cs_df.columns)
        
        return report