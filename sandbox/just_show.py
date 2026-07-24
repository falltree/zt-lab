"""最简单的脚本：只打印df_factors的列和第一行看看"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 80)
    print("简单调试脚本")
    print("=" * 80)
    
    # 只加载600000
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"原始数据列：{df.columns}")
    
    print("\n计算因子...")
    df_factors = compute_all_factors(df, "daily")
    print(f"计算完成！")
    
    print(f"\n最终DataFrame列：")
    for col in df_factors.columns:
        print(f"  {col}")
    
    # 看最后一行
    print("\n\n看最后一行数据：")
    last_row = df_factors.to_dicts()[-1]
    for k, v in last_row.items():
        print(f"  {k:20s}: {v}")


if __name__ == "__main__":
    main()
