"""使用引擎的高效函数计算600000的46个因子"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factor.factor_engine import FactorEngine


def main():
    print("=" * 100)
    print("使用引擎的高效函数：计算600000的全部46个因子")
    print("=" * 100)
    
    # 只计算600000
    print("\n计算600000的因子...")
    df_factors = FactorEngine._compute_factors_for_stocks(["600000"], "daily")
    
    print(f"计算完成！共 {len(df_factors)} 条")
    
    # 找目标日期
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
        
        print(f"\nClose: {row['close']:.4f}")
        
        print(f"\n全部46个因子值：")
        for col in sorted(row.keys()):
            if col in ['symbol', 'date', 'year', 'month', 'open', 'high', 'low', 'close', 'volume', 'amount']:
                continue
            val = row[col]
            if val is not None:
                if isinstance(val, float) and val != val:
                    print(f"  {col:12s}: {'—':20s}")
                else:
                    print(f"  {col:12s}: {val:20.4f}")
            else:
                print(f"  {col:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("完成！")


if __name__ == "__main__":
    main()
