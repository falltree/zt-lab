import pandas as pd
import numpy as np
from utils.logger import AlphaLogger

logger = AlphaLogger('validator')

class Validator:
    """数据验证引擎"""
    
    def __init__(self, config):
        self.config = config
    
    def validate_prices(self, df):
        """验证价格数据"""
        errors = []
        
        if df is None or len(df) == 0:
            errors.append("Empty dataframe")
            return False, errors
        
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")
        
        # 检查价格关系
        invalid_price = df[(df['low'] > df['close']) | (df['close'] > df['high']) | (df['low'] > df['high'])]
        if len(invalid_price) > 0:
            errors.append(f"Invalid price relation: {len(invalid_price)} records")
            df = self._repair_price_relation(df)
        
        # 检查非负成交量
        invalid_volume = df[df['volume'] < 0]
        if len(invalid_volume) > 0:
            errors.append(f"Negative volume: {len(invalid_volume)} records")
            df.loc[df['volume'] < 0, 'volume'] = 0
        
        # 检查价格非负
        invalid_price_val = df[(df['open'] < 0) | (df['close'] < 0)]
        if len(invalid_price_val) > 0:
            errors.append(f"Negative price: {len(invalid_price_val)} records")
        
        if errors:
            logger.warning(f"Validation completed with {len(errors)} warnings")
            for error in errors:
                logger.warning(f"  - {error}")
        
        return len(errors) == 0, errors, df
    
    def validate_factors(self, df):
        """验证因子数据"""
        errors = []
        
        if df is None or len(df) == 0:
            errors.append("Empty dataframe")
            return False, errors, df
        
        required_cols = ['date', 'stock_code']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")
        
        # 检查因子值范围
        factor_cols = [col for col in df.columns if col not in ['date', 'stock_code']]
        
        for col in factor_cols:
            if col in df.columns and np.issubdtype(df[col].dtype, np.number):
                # 检查极端值
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    outliers = df[np.abs(df[col] - mean) > 10 * std]
                    if len(outliers) > 0:
                        errors.append(f"Factor {col} has {len(outliers)} outliers (>10σ)")
        
        # 检查缺失值比例
        missing_ratio = df.isnull().mean()
        high_missing = missing_ratio[missing_ratio > 0.1].index.tolist()
        if high_missing:
            errors.append(f"High missing ratio (>10%): {high_missing}")
        
        if errors:
            logger.warning(f"Factor validation completed with {len(errors)} warnings")
            for error in errors:
                logger.warning(f"  - {error}")
        
        return len(errors) == 0, errors, df
    
    def validate_cross_section(self, df):
        """验证横截面数据"""
        errors = []
        
        if df is None or len(df) == 0:
            errors.append("Empty cross-section dataframe")
            return False, errors, df
        
        # 检查股票数量
        date_counts = df.groupby('date')['stock_code'].nunique()
        low_counts = date_counts[date_counts < self.config['data']['min_stocks']]
        if len(low_counts) > 0:
            errors.append(f"Low stock count on {len(low_counts)} dates")
        
        return len(errors) == 0, errors, df
    
    def _repair_price_relation(self, df):
        """修复价格关系错误"""
        df = df.copy()
        mask = df['low'] > df['close']
        df.loc[mask, 'low'] = df.loc[mask, 'close']
        
        mask = df['close'] > df['high']
        df.loc[mask, 'high'] = df.loc[mask, 'close']
        
        mask = df['low'] > df['high']
        df.loc[mask, 'low'] = df.loc[mask, 'high']
        
        return df
    
    def check_data_completeness(self, df):
        """检查数据完整性"""
        result = {
            'total_rows': len(df),
            'missing_ratio': df.isnull().mean().to_dict(),
            'date_range': {
                'min': df['date'].min(),
                'max': df['date'].max(),
                'count': df['date'].nunique()
            },
            'stock_count': df['stock_code'].nunique()
        }
        return result