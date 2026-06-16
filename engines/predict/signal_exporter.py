"""
Signal Exporter - 信号导出器
导出交易信号
"""
from typing import List, Dict, Optional
from datetime import date
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("signal_exporter", "trainhub")


class SignalExporter:
    """
    信号导出器
    """
    
    @staticmethod
    def export_top20(df: pl.DataFrame, output_dir: str = "latest") -> Dict[str, str]:
        """
        导出Top20信号
        
        Args:
            df: Top20的DataFrame
            output_dir: 输出目录
            
        Returns:
            导出文件路径字典
        """
        latest_date = df['date'].max() if 'date' in df.columns else date.today()
        date_str = latest_date.strftime("%Y%m%d")
        
        paths = {}
        
        # Parquet
        parquet_path = PathGuard.get_predictions_path(output_dir, f"{date_str}_top20.parquet")
        PathGuard.ensure_dir(parquet_path.parent)
        df.write_parquet(parquet_path)
        paths['parquet'] = str(parquet_path)
        
        # CSV
        csv_path = PathGuard.get_predictions_path(output_dir, f"{date_str}_top20.csv")
        df.write_csv(csv_path)
        paths['csv'] = str(csv_path)
        
        logger.info(f"Exported Top20 to {paths}")
        
        return paths
    
    @staticmethod
    def export_portfolio(df: pl.DataFrame, portfolio_name: str,
                       output_dir: str = "latest") -> Dict[str, str]:
        """
        导出组合
        
        Args:
            df: 组合DataFrame
            portfolio_name: 组合名称
            output_dir: 输出目录
            
        Returns:
            导出文件路径字典
        """
        latest_date = df['date'].max() if 'date' in df.columns else date.today()
        date_str = latest_date.strftime("%Y%m%d")
        
        paths = {}
        
        # Parquet
        parquet_path = PathGuard.get_predictions_path(output_dir, 
                                                       f"{date_str}_{portfolio_name}.parquet")
        PathGuard.ensure_dir(parquet_path.parent)
        df.write_parquet(parquet_path)
        paths['parquet'] = str(parquet_path)
        
        # CSV
        csv_path = PathGuard.get_predictions_path(output_dir,
                                                  f"{date_str}_{portfolio_name}.csv")
        df.write_csv(csv_path)
        paths['csv'] = str(csv_path)
        
        logger.info(f"Exported portfolio to {paths}")
        
        return paths
    
    @staticmethod
    def export_signals(df: pl.DataFrame, signal_type: str,
                     output_dir: str = "latest") -> Dict[str, str]:
        """
        导出交易信号
        
        Args:
            df: 信号DataFrame
            signal_type: 信号类型
            output_dir: 输出目录
            
        Returns:
            导出文件路径字典
        """
        latest_date = df['date'].max() if 'date' in df.columns else date.today()
        date_str = latest_date.strftime("%Y%m%d")
        
        paths = {}
        
        parquet_path = PathGuard.get_predictions_path(output_dir,
                                                       f"{date_str}_{signal_type}_signals.parquet")
        PathGuard.ensure_dir(parquet_path.parent)
        df.write_parquet(parquet_path)
        paths['parquet'] = str(parquet_path)
        
        csv_path = PathGuard.get_predictions_path(output_dir,
                                                  f"{date_str}_{signal_type}_signals.csv")
        df.write_csv(csv_path)
        paths['csv'] = str(csv_path)
        
        logger.info(f"Exported {signal_type} signals to {paths}")
        
        return paths
