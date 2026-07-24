"""检查数据质量"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import numpy as np
from datetime import datetime


def load_single_stock_pd(symbol):
    """加载数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2020, 2027):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pd.read_parquet(data_file)
                df = df[df["symbol"] == symbol]
                
                if len(df) > 0:
                    df["date"] = pd.to_datetime(df["date"])
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs)
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.reset_index(drop=True)
    
    return df


def check_data_quality():
    """检查数据质量"""
    symbol = "600036"
    df = load_single_stock_pd(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
    
    # 检查是否有重复
    dup_count = df.duplicated(subset=['date']).sum()
    print(f"\n日期重复数量: {dup_count}")
    
    # 检查是否有缺失日期
    df_sorted = df.sort_values("date")
    date_diff = df_sorted["date"].diff().dt.days
    abnormal_gaps = date_diff[date_diff > 10]
    
    if len(abnormal_gaps) > 0:
        print(f"\n⚠️ 异常日期间隙 (>10天):")
        for idx in abnormal_gaps.index[:5]:
            print(f"  {df_sorted.loc[idx-1, 'date'].date()} -> {df_sorted.loc[idx, 'date'].date()}: {date_diff[idx]}天")
    
    # 检查2024年的数据
    print(f"\n{'='*70}")
    print("2024年数据检查:")
    print(f"{'='*70}")
    
    df_2024 = df[df["date"].dt.year == 2024]
    print(f"2024年数据行数: {len(df_2024)}")
    
    # 2024年应该有约244个交易日
    if len(df_2024) < 200:
        print(f"⚠️ 2024年数据可能不完整！")
    
    # 检查2025年1月的数据
    print(f"\n{'='*70}")
    print("2025年1月数据检查:")
    print(f"{'='*70}")
    
    df_jan25 = df[(df["date"].dt.year == 2025) & (df["date"].dt.month == 1)]
    print(f"2025年1月数据行数: {len(df_jan25)}")
    
    # 检查是否有重复
    jan_dup = df_jan25.duplicated(subset=['date']).sum()
    print(f"2025年1月日期重复数量: {jan_dup}")


if __name__ == "__main__":
    check_data_quality()
