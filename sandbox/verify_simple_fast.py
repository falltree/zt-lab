"""极简快速验证：不修改引擎，不编译Numba，直接快速显示"""
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl


def main():
    print("=" * 100)
    print("极简快速验证：直接读取缓存的因子数据查看")
    print("=" * 100)
    
    # 直接读取因子缓存，不重新计算！
    print("\n读取日线因子缓存...")
    factor_path = PathGuard.get_factor_path("daily")
    lf = pl.scan_parquet(factor_path / "**/*.parquet")
    df = lf.filter(pl.col("symbol") == "600000").collect()
    
    print(f"缓存数据加载完成：{len(df)}条")
    
    # 找一个日期
    df = df.sort("date")
    target_row = df.tail(1).to_dicts()[0]
    target_date = target_row['date']
    print(f"目标日期：{target_date}")
    
    print(f"\n" + "=" * 100)
    print(f"600000 @ {target_date}（缓存中的数据）")
    print(f"=" * 100)
    
    # 显示价格
    print(f"\n价格：")
    print(f"  Open:  {target_row['open']:.4f}")
    print(f"  High:  {target_row['high']:.4f}")
    print(f"  Low:   {target_row['low']:.4f}")
    print(f"  Close: {target_row['close']:.4f}")
    
    # 显示所有因子列
    print(f"\n所有因子值：")
    for col in sorted(target_row.keys()):
        if col in ['symbol', 'date', 'year', 'month', 
                  'open', 'high', 'low', 'close', 'volume', 'amount']:
            continue
        val = target_row[col]
        if val is not None:
            if isinstance(val, float) and math.isnan(val):
                print(f"  {col:12s}: {'—':20s}")
            else:
                print(f"  {col:12s}: {val:20.4f}")
        else:
            print(f"  {col:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("完成！")
    print("=" * 100)


if __name__ == "__main__":
    main()
