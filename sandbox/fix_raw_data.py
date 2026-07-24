"""检查现有数据问题并修复"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path


def check_missing_dates():
    """检查缺失的日期"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    # 加载600036的所有数据
    all_dfs = []
    for year in range(2020, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == "600036")
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        print("❌ 没有找到数据")
        return
    
    df = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    
    print(f"📊 600036 数据统计")
    print(f"数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算期望的交易日数量
    start_date = df["date"].min()
    end_date = df["date"].max()
    
    # 计算工作日数量（粗略估计）
    total_days = (end_date - start_date).days
    expected_trading_days = int(total_days * 5 / 7)  # 粗略估计
    
    print(f"\n期望交易日: ~{expected_trading_days}")
    print(f"实际交易日: {len(df)}")
    print(f"缺失比例: {(1 - len(df)/expected_trading_days)*100:.1f}%")
    
    # 检查具体缺失的月份
    print(f"\n{'='*70}")
    print("各年数据统计:")
    print(f"{'='*70}")
    
    yearly_stats = df.group_by(df["date"].dt.year().alias("year")).agg([
        pl.count("date").alias("count"),
        pl.min("date").alias("first"),
        pl.max("date").alias("last")
    ]).sort("year")
    
    for row in yearly_stats.to_dicts():
        year = row["year"]
        count = row["count"]
        first = row["first"]
        last = row["last"]
        
        # 期望的交易日数（每年约244个）
        expected = 244 if year not in [2020, 2025] else 122
        
        print(f"\n📅 {year}:")
        print(f"  交易日数: {count} (期望: {expected})")
        print(f"  日期范围: {first} 到 {last}")
        
        if count < expected * 0.8:
            print(f"  ⚠️ 数据可能不完整！")


def fix_duplicates():
    """修复重复数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    print(f"\n{'='*70}")
    print("修复重复数据")
    print(f"{'='*70}")
    
    for year in range(2020, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            
            if data_file.exists():
                df = pl.read_parquet(data_file)
                
                # 检查重复
                original_len = len(df)
                df = df.unique(subset=["symbol", "date"], keep="last")
                removed = original_len - len(df)
                
                if removed > 0:
                    print(f"📝 {year}-{month:02d}: 移除 {removed} 行重复")
                    df.write_parquet(data_file)


if __name__ == "__main__":
    check_missing_dates()
    fix_duplicates()
