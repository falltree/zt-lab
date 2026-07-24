"""极速计算：600000的46个因子 - 直接计算，高效执行，不修改引擎"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 100)
    print("极速计算：600000的46个因子")
    print("=" * 100)
    
    # Step 1: 加载600000原始数据
    print("\n加载600000原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df_raw = lf.filter(pl.col("symbol") == "600000").collect()
    df_raw = df_raw.sort(["symbol", "date"])
    
    print(f"原始数据加载完成：{len(df_raw)}条")
    
    # Step 2: 计算所有因子
    print("\n计算全部46个因子...")
    df_factors = compute_all_factors(df_raw, "daily")
    print(f"计算完成！")
    
    # Step 3: 找目标日期显示
    target_dates = [
        pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.lit("2026-01-05").str.strptime(pl.Date, "%Y-%m-%d"),
    ]
    
    for target_date in target_dates:
        df_target = df_factors.filter(pl.col("date") == target_date)
        
        if len(df_target) == 0:
            continue
        
        row = df_target.to_dicts()[0]
        
        print(f"\n" + "=" * 100)
        print(f"600000 @ {target_date}")
        print(f"=" * 100)
        
        # 显示价格
        print(f"\n价格：")
        print(f"  Open:  {row['open']:.4f}")
        print(f"  High:  {row['high']:.4f}")
        print(f"  Low:   {row['low']:.4f}")
        print(f"  Close: {row['close']:.4f}")
        
        # 显示所有46个因子
        print(f"\n所有46个因子值：")
        for col in sorted(row.keys()):
            if col in ['symbol', 'date', 'year', 'month', 
                      'open', 'high', 'low', 'close', 'volume', 'amount']:
                continue
            val = row[col]
            if val is not None and not (isinstance(val, float) and val != val):
                print(f"  {col:12s}: {val:20.4f}")
            else:
                print(f"  {col:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("完成！")
    print("=" * 100)


if __name__ == "__main__":
    main()
