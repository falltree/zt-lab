"""快速验证修复后的因子 - 只计算600000的所有因子并显示2025-01-02的值"""
import sys
from pathlib import Path

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 80)
    print("快速验证修复后的因子")
    print("=" * 80)
    
    # 加载600000的数据
    print("\n加载 600000 的原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"数据加载完成！共 {len(df)} 条记录")
    
    # 计算所有因子（高效！）
    print("\n计算所有46个因子...")
    df_factors = compute_all_factors(df, "daily")
    
    print(f"因子计算完成！")
    
    # 找到2025-01-02
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df_factors.filter(pl.col("date") == target_date)
    
    if len(df_target) == 0:
        print("未找到 2025-01-02 的数据")
        return
    
    print("\n" + "=" * 80)
    print("600000 在 2025-01-02 的因子值:")
    print("=" * 80)
    
    row = df_target.to_dicts()[0]
    
    # 显示价格
    print(f"\n价格信息:")
    print(f"  Close: {row['close']:.4f}")
    
    # 显示关键因子
    factors_to_show = [
        "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
        "dif", "dea", "macd",
        "pdi", "mdi", "adx",
        "zl1", "zl2", "zl3", "zl6", "zl12",
        "qd", "sd", "zd", "jsd", "jzd",
        "boll_up", "boll_mid", "boll_down",
        "k", "d", "j",
        "rsi1", "rsi2", "rsi3",
        "br", "ar", "cr"
    ]
    
    print(f"\n关键因子:")
    for f in factors_to_show:
        if f in row and row[f] is not None:
            print(f"  {f:12s} = {row[f]:16.4f}")
    
    print(f"\n" + "=" * 80)
    print("验证完成！")


if __name__ == "__main__":
    main()
