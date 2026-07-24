"""测试不同数据范围的影响"""
import sys
sys.path.insert(0, '/home/falltree')
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import polars as pl
from datetime import datetime
from formula.factors.factors_dxqr import factor_dxqr


def load_data(symbol, start_year, end_year):
    """加载指定年份范围的数据"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df_pl = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    df = df_pl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    
    return df


def test_different_ranges():
    """测试不同数据范围"""
    symbol = "600036"
    
    test_ranges = [
        (2023, 2026),
        (2022, 2026),
        (2021, 2026),
        (2020, 2026),
    ]
    
    print(f"{'='*80}")
    print(f"测试不同数据范围对DXQR的影响")
    print(f"{'='*80}")
    
    for start_year, end_year in test_ranges:
        df = load_data(symbol, start_year, end_year)
        
        if df is None:
            print(f"\n❌ 没有找到 {start_year}-{end_year} 的数据")
            continue
        
        print(f"\n📊 数据范围: {start_year}-{end_year}")
        print(f"   数据行数: {len(df)}")
        print(f"   日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
        
        # 计算DXQR
        df = factor_dxqr(df)
        
        # 检查目标日期
        for date_str in ["2025-01-02", "2026-04-01"]:
            target_dt = pd.to_datetime(date_str)
            mask = df["date"] == target_dt
            
            if mask.any():
                row = df[mask].iloc[0]
                print(f"   {date_str}: qd={row['qd']:.4f}  sd={row['sd']:.4f}  zd={row['zd']:.4f}")
            else:
                print(f"   {date_str}: 无数据")
    
    # 打印期望值
    print(f"\n{'='*80}")
    print("用户提供的期望值")
    print(f"{'='*80}")
    print("2025-01-02: qd=42.81  sd=85.45  zd=82.83")
    print("2026-04-01: qd=60.56  sd=62.43  zd=63.25")


if __name__ == "__main__":
    test_different_ranges()
