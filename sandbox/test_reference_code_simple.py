"""使用参考代码直接计算 - 简化版"""
import sys
sys.path.insert(0, '/home/falltree')
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import polars as pl
from datetime import datetime
from formula.factors.factors_dxqr import factor_dxqr


def test_reference_code():
    """使用参考代码计算"""
    symbol = "600036"
    
    # 使用Polars加载然后转换
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2023, 2027):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        print("❌ 没有找到数据")
        return
    
    df_pl = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    
    # 转换为Pandas
    df = df_pl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    
    print(f"📊 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 使用参考代码计算
    df = factor_dxqr(df)
    
    # 目标日期
    target_dates = ["2025-01-02", "2026-04-01"]
    
    print(f"\n{'='*70}")
    print("参考代码计算结果")
    print(f"{'='*70}")
    
    for date_str in target_dates:
        target_dt = pd.to_datetime(date_str)
        
        mask = df["date"] == target_dt
        if mask.any():
            row = df[mask].iloc[0]
            
            print(f"\n📆 {date_str}:")
            print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
            print(f"    DXQR: qd={row['qd']:.4f}  sd={row['sd']:.4f}  zd={row['zd']:.4f}")
            print(f"    J系列: jqd={row['jqd']:.4f}  jsd={row['jsd']:.4f}  jzd={row['jzd']:.4f}")
        else:
            print(f"\n❌ {date_str}: 没有找到数据")
    
    # 打印期望值对比
    print(f"\n{'='*70}")
    print("用户提供的期望值")
    print(f"{'='*70}")
    print("2025-01-02:")
    print("    qd=42.81  sd=85.45  zd=82.83  jqd=-77.04  jsd=-20.36  jzd=14.70")
    print("2026-04-01:")
    print("    qd=60.56  sd=62.43  zd=63.25  jqd=70.69  jsd=15.47  jzd=-4.71")


if __name__ == "__main__":
    test_reference_code()
