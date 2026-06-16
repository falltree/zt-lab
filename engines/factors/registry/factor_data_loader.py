"""
Factor Data Loader - 带preload机制的数据加载器
负责跨partition加载连续历史数据
"""
import polars as pl
from pathlib import Path
from typing import Optional, List
from datetime import datetime, timedelta


class FactorDataLoader:
    """
    因子数据加载器
    
    核心职责：
    1. 跨partition加载连续历史数据
    2. preload机制确保递归因子有足够warmup
    3. 数据去重和排序
    """
    
    def __init__(self, raw_path: str = "/home/falltree/zt-lab/storage/raw/daily"):
        self.raw_path = Path(raw_path)
        self._cache: dict = {}
    
    def load_with_preload(
        self,
        symbol: str,
        target_date: str,
        preload_days: int = 250,
        end_date: Optional[str] = None
    ) -> pl.DataFrame:
        """
        加载带preload的数据
        
        Args:
            symbol: 股票代码
            target_date: 目标日期（计算截止日期）
            preload_days: 预加载天数（确保递归因子warmup）
            end_date: 结束日期（可选，默认=target_date）
        
        Returns:
            包含足够历史数据的DataFrame
        """
        # 计算加载范围
        target_dt = datetime.strptime(target_date, "%Y-%m-%d")
        
        if end_date:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        else:
            end_dt = target_dt
        
        # 向前预加载足够天数
        start_dt = target_dt - timedelta(days=preload_days)
        
        print(f"📊 加载 {symbol}: {start_dt.date()} 到 {end_dt.date()} (preload={preload_days}天)")
        
        # 收集所有相关月份的数据
        all_dfs = []
        
        current_dt = start_dt
        while current_dt <= end_dt:
            year = current_dt.year
            month = current_dt.month
            
            data_file = self.raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                
                if len(df) > 0:
                    # 过滤日期范围
                    df = df.filter(
                        (pl.col("date") >= start_dt) & 
                        (pl.col("date") <= end_dt)
                    )
                    
                    if len(df) > 0:
                        all_dfs.append(df)
            
            # 移到下一个月
            if current_dt.month == 12:
                current_dt = datetime(current_dt.year + 1, 1, 1)
            else:
                current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
        
        if not all_dfs:
            raise ValueError(f"没有找到 {symbol} 在 {start_dt.date()} 到 {end_dt.date()} 的数据")
        
        # 合并、去重、排序
        df = pl.concat(all_dfs, rechunk=True)
        df = df.sort("date")
        df = df.unique(subset=["date"], keep="last")
        
        print(f"✅ 实际加载 {len(df)} 行数据 ({df['date'].min()} 到 {df['date'].max()})")
        
        return df
    
    def load_month_range(
        self,
        symbol: str,
        start_year: int,
        start_month: int,
        end_year: int,
        end_month: int,
        preload_days: int = 250
    ) -> pl.DataFrame:
        """
        加载月份范围内的数据
        
        Args:
            symbol: 股票代码
            start_year, start_month: 开始年月
            end_year, end_month: 结束年月
            preload_days: 预加载天数
        
        Returns:
            DataFrame
        """
        # 计算实际加载范围
        start_dt = datetime(start_year, start_month, 1)
        end_dt = datetime(end_year, end_month, 1)
        
        # 向前预加载
        start_dt = start_dt - timedelta(days=preload_days)
        
        # 收集数据
        all_dfs = []
        current_dt = start_dt
        
        while current_dt <= end_dt:
            year = current_dt.year
            month = current_dt.month
            
            data_file = self.raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                
                if len(df) > 0:
                    df = df.filter(
                        (pl.col("date") >= start_dt) & 
                        (pl.col("date") <= end_dt)
                    )
                    
                    if len(df) > 0:
                        all_dfs.append(df)
            
            # 移到下一个月
            if current_dt.month == 12:
                current_dt = datetime(current_dt.year + 1, 1, 1)
            else:
                current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
        
        if not all_dfs:
            raise ValueError(f"没有找到 {symbol} 的数据")
        
        df = pl.concat(all_dfs, rechunk=True)
        df = df.sort("date")
        df = df.unique(subset=["date"], keep="last")
        
        return df


# 全局单例
_data_loader_instance = None

def get_data_loader() -> FactorDataLoader:
    """获取数据加载器单例"""
    global _data_loader_instance
    if _data_loader_instance is None:
        _data_loader_instance = FactorDataLoader()
    return _data_loader_instance
