"""直接查看缓存中的因子数据"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl


def main():
    print("=" * 80)
    print("查看缓存中 600000 的因子数据")
    print("=" * 80)
    
    # 加载因子缓存
    print("\n加载因子缓存...")
    factor_path = PathGuard.get_factor_path("daily")
    lf = pl.scan_parquet(factor_path)
    df_600000 = lf.filter(pl.col("symbol") == "600000").collect()
    df_600000 = df_600000.sort(["date"])
    
    print(f"数据加载完成，共 {len(df_600000)} 条记录")
    print(f"日期范围：{df_600000['date'].min()} 到 {df_600000['date'].max()}")
    
    # 查看 2025-01-02 的数据
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df_600000.filter(pl.col("date") == target_date)
    
    if len(df_target) == 0:
        print(f"\n2025-01-02 没有数据")
    else:
        print(f"\n" + "=" * 80)
        print(f"2025-01-02 的因子值（来自缓存）")
        print(f"=" * 80)
        
        row = df_target.to_dicts()[0]
        
        print(f"\n价格数据：")
        print(f"  Open:   {row['open']:.4f}")
        print(f"  High:   {row['high']:.4f}")
        print(f"  Low:    {row['low']:.4f}")
        print(f"  Close:  {row['close']:.4f}")
        
        print(f"\n关键因子：")
        key_factors = [
            "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
            "dif", "dea", "macd",
            "pdi", "mdi", "adx",
            "zl1", "zl2", "zl3", "zl6", "zl12"
        ]
        
        for factor in key_factors:
            if factor in row:
                val = row[factor]
                if val is not None and not (isinstance(val, float) and val != val):
                    print(f"  {factor:10s}: {val:16.4f}")
                else:
                    print(f"  {factor:10s}: {'NaN':>16s}")
    
    print(f"\n完成！")


if __name__ == "__main__":
    main()
