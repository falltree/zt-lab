"""
Risk Filter - 风险过滤器
过滤高风险股票
"""
from typing import List, Dict, Optional
import polars as pl

from core.logger import Logger
from core.config_loader import ConfigLoader

logger = Logger.get_logger("risk_filter", "trainhub")


class RiskFilter:
    """
    风险过滤器
    """
    
    def __init__(self):
        config = ConfigLoader.load("execution")
        self.risk_config = config.get("risk", {})
        
        self.max_single_weight = self.risk_config.get("max_single_stock_weight", 0.1)
        self.max_sector_weight = self.risk_config.get("max_sector_weight", 0.3)
        self.stop_loss = self.risk_config.get("stop_loss", 0.08)
        self.take_profit = self.risk_config.get("take_profit", 0.15)
    
    def filter_by_volatility(self, df: pl.DataFrame, vol_col: str = 'volatility',
                           threshold: float = 0.3) -> pl.DataFrame:
        """
        按波动率过滤
        
        Args:
            df: 包含波动率的DataFrame
            vol_col: 波动率列名
            threshold: 波动率阈值
            
        Returns:
            过滤后的DataFrame
        """
        return df.filter(pl.col(vol_col) < threshold)
    
    def filter_by_market_cap(self, df: pl.DataFrame, cap_col: str = 'market_cap',
                            min_cap: float = 1000000000) -> pl.DataFrame:
        """
        按市值过滤
        
        Args:
            df: 包含市值的DataFrame
            cap_col: 市值列名
            min_cap: 最低市值
            
        Returns:
            过滤后的DataFrame
        """
        return df.filter(pl.col(cap_col) >= min_cap)
    
    def filter_by_sector_concentration(self, df: pl.DataFrame, 
                                      sector_col: str = 'sector') -> pl.DataFrame:
        """
        过滤行业集中度
        
        Args:
            df: 包含行业的DataFrame
            sector_col: 行业列名
            
        Returns:
            调整后的DataFrame
        """
        # 计算各行业权重
        sector_weights = df.group_by(sector_col).agg([
            pl.col('weight').sum().alias('sector_weight')
        ])
        
        # 标记超配行业
        over_weighted = sector_weights.filter(
            pl.col('sector_weight') > self.max_sector_weight
        )[sector_col].to_list()
        
        if not over_weighted:
            return df
        
        # 降低超配行业权重
        df = df.with_columns([
            pl.when(pl.col(sector_col).is_in(over_weighted))
            .then(pl.col('weight') * 0.5)
            .otherwise(pl.col('weight'))
            .alias('weight')
        ])
        
        return df
    
    def apply_stop_loss(self, df: pl.DataFrame, return_col: str = 'return',
                       holding_days: int = 1) -> pl.DataFrame:
        """
        应用止损规则
        
        Args:
            df: 包含收益的DataFrame
            return_col: 收益列名
            holding_days: 持有天数
            
        Returns:
            包含交易信号的DataFrame
        """
        threshold = 1 - self.stop_loss
        
        return df.with_columns([
            pl.when(pl.col(return_col) < threshold)
            .then(pl.lit('stop_loss'))
            .otherwise(pl.lit('hold'))
            .alias('signal')
        ])
    
    def check_risk_limits(self, df: pl.DataFrame) -> Dict:
        """
        检查风险限制
        
        Args:
            df: 包含权重的DataFrame
            
        Returns:
            风险检查结果
        """
        result = {
            'pass': True,
            'warnings': []
        }
        
        # 检查单只股票权重
        max_weight = df['weight'].max()
        if max_weight > self.max_single_weight:
            result['pass'] = False
            result['warnings'].append(f"Single stock weight {max_weight:.2%} exceeds limit")
        
        # 检查总权重
        total_weight = df['weight'].sum()
        if abs(total_weight - 1.0) > 0.01:
            result['warnings'].append(f"Total weight {total_weight:.2%} != 100%")
        
        return result
