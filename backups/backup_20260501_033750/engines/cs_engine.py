import os
import pandas as pd
import numpy as np
from utils.logger import AlphaLogger
from pandas.api.types import is_numeric_dtype
from engines.symbol_map_manager import SymbolMapManager

logger = AlphaLogger('cs_engine')

class CSEngine:
    """横截面数据处理引擎 - 双轨系统"""

    def __init__(self, config):
        self.config = config
        self.symbol_manager = SymbolMapManager(config)

    def build_cross_section(self, factor_df, date=None):
        """构建指定日期的横截面数据，如果date为None则返回所有数据"""
        if date is not None:
            cs_data = factor_df[factor_df['date'] == date].copy()
        else:
            cs_data = factor_df.copy()
        cs_data = cs_data.dropna(subset=['symbol_index'])
        return cs_data

    def rank_factors(self, cs_data):
        """对因子进行横截面排名"""
        df = cs_data.copy()

        factor_cols = [col for col in df.columns if col not in ['date', 'symbol_index']]

        for col in factor_cols:
            if col in df.columns and is_numeric_dtype(df[col]):
                df[f'{col}_rank'] = df[col].rank(pct=True)

        return df

    def standardize_cross_section(self, cs_data):
        """横截面标准化"""
        df = cs_data.copy()

        factor_cols = [col for col in df.columns if col not in ['date', 'symbol_index']]

        for col in factor_cols:
            if col in df.columns and is_numeric_dtype(df[col]):
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[f'{col}_std'] = (df[col] - mean) / std

        return df

    def neutralize(self, cs_data, neutral_factors=['market_cap', 'industry']):
        """行业和市值中性化"""
        df = cs_data.copy()

        factor_cols = [col for col in df.columns if col not in ['date', 'symbol_index'] + neutral_factors]

        for col in factor_cols:
            if col in df.columns:
                if 'industry' in df.columns:
                    industry_means = df.groupby('industry')[col].transform('mean')
                    df[f'{col}_neutral'] = df[col] - industry_means

        return df

    def build_all_cross_sections(self, factor_df):
        """构建所有日期的横截面数据"""
        dates = sorted(factor_df['date'].unique())
        cs_list = []

        for date in dates:
            cs_data = self.build_cross_section(factor_df, date)
            cs_data = self.rank_factors(cs_data)
            cs_data = self.standardize_cross_section(cs_data)
            cs_list.append(cs_data)

        return pd.concat(cs_list, ignore_index=True)

    def save_cross_sections(self, cs_df, data_type='daily'):
        """保存横截面数据，按月份分区"""
        if cs_df is None or len(cs_df) == 0:
            return

        cs_df['year'] = cs_df['date'].dt.year
        cs_df['month'] = cs_df['date'].dt.month
        
        for (year_val, month_val), group in cs_df.groupby(['year', 'month']):
            output_dir = os.path.join(
                self.config['storage']['cs_path'],
                data_type,
                f'year={year_val}',
                f'month={month_val:02d}'
            )
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, 'data.parquet')
            group.drop(['year', 'month'], axis=1).to_parquet(output_path, compression=self.config['storage']['compression'])
            logger.info(f"Saved {len(group)} cross-section records to {output_path}")

    def load_cross_sections(self, data_type='daily', restore_symbols=False):
        """
        加载横截面数据
        
        Args:
            data_type: 数据类型 ('daily', 'min60')
            restore_symbols: 观测轨=True，计算轨=False
        """
        all_data = []
        cs_dir = os.path.join(self.config['storage']['cs_path'], data_type)
        
        if not os.path.exists(cs_dir):
            logger.warning(f"Cross-section directory not found: {cs_dir}")
            return None
        
        parquet_files = []
        for root, dirs, files in os.walk(cs_dir):
            for file in files:
                if file == 'data.parquet':
                    parquet_files.append(os.path.join(root, file))
        
        for parquet_file in parquet_files:
            try:
                df = pd.read_parquet(parquet_file)
                all_data.append(df)
            except Exception as e:
                logger.error(f"Error loading parquet file {parquet_file}: {e}")
        
        if all_data:
            cs_df = pd.concat(all_data, ignore_index=True)
            cs_df = cs_df.sort_values(['date', 'symbol_index']).reset_index(drop=True)
            
            if restore_symbols:
                cs_df = self.symbol_manager.restore_symbols_in_dataframe(cs_df)
            
            logger.info(f"Loaded {len(cs_df)} cross-section records")
            return cs_df
        
        return None
