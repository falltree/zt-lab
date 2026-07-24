"""直接重新计算单只股票的因子，不使用缓存"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import (
    compute_factors_for_single_symbol,
    compute_zlcc,
    compute_ma,
    compute_dmi,
    compute_macd,
    compute_dxqr
)


def main():
    print("=" * 80)
    print("直接重新计算 600000 的因子")
    print("=" * 80)
    
    # Step 1: 加载原始数据
    print("\n加载原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df_600000 = lf.filter(pl.col("symbol") == "600000").collect()
    df_600000 = df_600000.sort(["symbol", "date"])
    
    print(f"原始数据加载完成，共 {len(df_600000)} 条记录")
    print(f"日期范围：{df_600000['date'].min()} 到 {df_600000['date'].max()}")
    
    # Step 2: 计算所有因子
    print("\n计算所有因子...")
    df_factors = compute_factors_for_single_symbol(df_600000)
    print(f"因子计算完成！")
    
    # Step 3: 查看 2025-01-02 的结果
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df_factors.filter(pl.col("date") == target_date)
    
    if len(df_target) > 0:
        print(f"\n" + "=" * 80)
        print(f"2025-01-02 的因子计算结果")
        print(f"=" * 80)
        
        row = df_target.to_dicts()[0]
        
        print(f"\n价格：")
        print(f"  Close: {row['close']:.4f}")
        
        print(f"\n关键因子：")
        factors = [
            "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
            "dif", "dea", "macd",
            "pdi", "mdi", "adx",
            "zl1", "zl2", "zl3", "zl6", "zl12",
            "qd", "sd", "zd"
        ]
        for f in factors:
            if f in row and row[f] is not None:
                print(f"  {f:10s}: {row[f]:16.4f}")
        
        print(f"\n" + "=" * 80)
        
        # 单独验证一下 zl12 的计算
        print(f"\n单独验证 zl12（主力净流入 250日求和）：")
        df_zlcc = compute_zlcc(df_600000)
        df_zlcc_target = df_zlcc.filter(pl.col("date") == target_date)
        if len(df_zlcc_target) > 0:
            zl12_val = df_zlcc_target['zl12'][0]
            print(f"  zl12: {zl12_val:.4f}")
    
    print(f"\n计算完成！")


if __name__ == "__main__":
    main()
