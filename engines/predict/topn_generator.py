"""
TopN Generator - TopN生成器
生成每日TopN股票列表
"""
from typing import List, Optional
from datetime import date
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("topn_generator", "trainhub")


class TopNGenerator:
    """
    TopN生成器
    """
    
    @staticmethod
    def generate(df: pl.DataFrame, score_col: str, n: int = 20,
                 date_col: str = 'date') -> pl.DataFrame:
        """
        生成TopN
        
        Args:
            df: 包含分数的DataFrame
            score_col: 分数列名
            n: 数量
            date_col: 日期列名
            
        Returns:
            TopN的DataFrame
        """
        latest_date = df[date_col].max()
        latest_df = df.filter(pl.col(date_col) == latest_date)
        
        topn = latest_df.sort(score_col, descending=True).head(n)
        
        logger.info(f"Generated Top{n} for {latest_date}")
        
        return topn
    
    @staticmethod
    def save_topn(df: pl.DataFrame, output_dir: str = "latest") -> str:
        """
        保存TopN
        
        Args:
            df: TopN的DataFrame
            output_dir: 输出子目录
            
        Returns:
            保存的路径
        """
        latest_date = df['date'].max() if 'date' in df.columns else None
        date_str = latest_date.strftime("%Y%m%d") if latest_date else "unknown"
        
        # 保存parquet
        parquet_path = PathGuard.get_predictions_path(output_dir, f"{date_str}_top20.parquet")
        PathGuard.ensure_dir(parquet_path.parent)
        df.write_parquet(parquet_path)
        
        # 保存csv
        csv_path = PathGuard.get_predictions_path(output_dir, f"{date_str}_top20.csv")
        df.write_csv(csv_path)
        
        logger.info(f"Saved Top20 to {parquet_path} and {csv_path}")
        
        return str(parquet_path)
    
    @staticmethod
    def generate_with_metadata(df: pl.DataFrame, score_col: str, 
                               n: int = 20) -> dict:
        """
        生成带元数据的TopN
        
        Args:
            df: 包含分数的DataFrame
            score_col: 分数列名
            n: 数量
            
        Returns:
            包含TopN和元数据的字典
        """
        topn = TopNGenerator.generate(df, score_col, n)
        
        return {
            'topn': topn,
            'symbols': topn['symbol'].to_list() if 'symbol' in topn.columns else [],
            'scores': topn[score_col].to_list() if score_col in topn.columns else [],
            'count': len(topn),
            'date': topn['date'].max() if 'date' in topn.columns else None
        }
