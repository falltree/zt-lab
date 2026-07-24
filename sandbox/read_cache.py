"""直接读因子缓存，立即显示！！！"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl


def main():
    print("=" * 80)
    print("直接读取因子缓存，立即显示！！！")
    print("=" * 80)
    
    # 加载所有因子缓存
    print("\n加载日线因子缓存...")
    factor_path = PathGuard.get_factor_path("daily")
    lf = pl.scan_parquet(factor_path / "**/*.parquet")
    
    # 筛选600000和000001
    df = lf.filter(pl.col("symbol").is_in(["600000", "000001"])).collect()
    
    print(f"读取了 {len(df)} 条数据")
    
    # 目标日期
    target_dates = [
        pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.lit("2026-01-05").str.strptime(pl.Date, "%Y-%m-%d"),
    ]
    
    # 显示列
    print(f"\n所有列：")
    for col in sorted(df.columns):
        print(f"  {col}")
    
    for symbol in ["600000", "000001"]:
        for target_date in target_dates:
            df_target = df.filter(
                (pl.col("symbol") == symbol) & 
                (pl.col("date") == target_date)
            )
            
            if len(df_target) == 0:
                print(f"\n{symbol} @ {target_date} 无数据")
                continue
                
            print(f"\n" + "=" * 80)
            print(f"{symbol} @ {target_date}")
            print("=" * 80)
            
            row = df_target.to_dicts()[0]
            
            print(f"\n价格：Close = {row['close']:.4f}")
            
            print(f"\n所有因子值：")
            for col in sorted(df.columns):
                if col in ['symbol', 'date', 'year', 'month', 'open', 'high', 'low', 'close', 'volume', 'amount']:
                    continue
                val = row[col]
                if val is not None and not (isinstance(val, float) and pl.is_nan(val)):
                    print(f"  {col:20s}: {val:20.4f}")


if __name__ == "__main__":
    main()
