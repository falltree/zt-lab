"""最终完整计算：600000的全部46个因子 - 不修改引擎，完整计算"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 100)
    print("完整计算：600000的全部46个因子")
    print("=" * 100)
    
    # 加载600000数据
    print("\n加载600000原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df_raw = lf.filter(pl.col("symbol") == "600000").collect()
    df_raw = df_raw.sort(["symbol", "date"])
    print(f"原始数据加载完成：{len(df_raw)}条")
    
    # 完整计算全部46个因子
    print("\n完整计算全部46个因子...")
    df_factors = compute_all_factors(df_raw, "daily")
    print(f"计算完成！")
    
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
        
        print(f"\n价格信息：")
        print(f"  Close: {row['close']:.4f}")
        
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
    print("全部46个因子计算完成！")
    print("=" * 100)


if __name__ == "__main__":
    main()
