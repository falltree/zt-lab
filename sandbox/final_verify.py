"""最终完整验证：直接用修复后的 compute_all_factors"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 80)
    print("最终完整验证：修复后的 46 因子")
    print("=" * 80)
    
    # Step 1: 加载 600000 和 000001 的数据
    print("\n加载原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol").is_in(["600000", "000001"])).collect()
    df = df.sort(["symbol", "date"])
    
    print(f"数据加载完成：{len(df)} 条")
    print(f"股票：{df['symbol'].unique()}")
    
    # Step 2: 计算所有因子
    print("\n计算 46 个因子...")
    df_factors = compute_all_factors(df, "daily")
    print(f"计算完成！")
    
    # Step 3: 显示结果
    target_dates = [
        pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.lit("2026-01-05").str.strptime(pl.Date, "%Y-%m-%d"),
    ]
    
    for symbol in ["600000", "000001"]:
        for target_date in target_dates:
            df_target = df_factors.filter(
                (pl.col("symbol") == symbol) & 
                (pl.col("date") == target_date)
            )
            
            if len(df_target) == 0:
                continue
                
            print(f"\n" + "=" * 80)
            print(f"{symbol} @ {target_date}")
            print("=" * 80)
            
            row = df_target.to_dicts()[0]
            
            print(f"\n价格信息：")
            print(f"  Close: {row['close']:.4f}")
            
            print(f"\n===== 主力筹码 ======")
            for f in ["zl1", "zl2", "zl3", "zl6", "zl12"]:
                if f in row and row[f] is not None:
                    print(f"  {f:5s}: {row[f]:16.4f}")
            
            print(f"\n===== 强弱度 ======")
            for f in ["qd", "sd", "zd", "jsd", "jzd"]:
                if f in row and row[f] is not None:
                    print(f"  {f:5s}: {row[f]:16.4f}")
            
            print(f"\n===== 布林带 ======")
            for f in ["boll_up", "boll_mid", "boll_down"]:
                if f in row and row[f] is not None:
                    print(f"  {f:10s}: {row[f]:14.4f}")
            
            print(f"\n===== 均线 ======")
            for f in ["ma5", "ma10", "ma20", "ma30", "ma60", "ma135"]:
                if f in row and row[f] is not None:
                    print(f"  {f:6s}: {row[f]:16.4f}")
            
            print(f"\n===== MACD ======")
            for f in ["dif", "dea", "macd"]:
                if f in row and row[f] is not None:
                    print(f"  {f:5s}: {row[f]:16.4f}")
            
            print(f"\n===== DMI ======")
            for f in ["pdi", "mdi", "adx"]:
                if f in row and row[f] is not None:
                    print(f"  {f:5s}: {row[f]:16.4f}")
    
    print("\n" + "=" * 80)
    print("验证完成！")


if __name__ == "__main__":
    main()
