"""快速验证单只股票的因子计算 - 只加载单只股票的数据"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_factors_for_single_symbol


def main():
    print("=" * 80)
    print("快速验证 600000 的因子计算")
    print("=" * 80)
    
    # Step 1: 使用 LazyFrame 只加载 600000 的数据
    print("\n加载数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df_600000 = lf.filter(pl.col("symbol") == "600000").collect()
    df_600000 = df_600000.sort(["symbol", "date"])
    
    print(f"数据加载完成，共 {len(df_600000)} 条记录")
    print(f"日期范围：{df_600000['date'].min()} 到 {df_600000['date'].max()}")
    
    # Step 2: 计算因子（直接用 compute_factors_for_single_symbol，因为已经是单只股票）
    print("\n计算因子...")
    df_factors = compute_factors_for_single_symbol(df_600000)
    print(f"因子计算完成，结果形状：{df_factors.shape}")
    
    # Step 3: 查看 2025-01-02 的因子
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df_factors.filter(pl.col("date") == target_date)
    
    if len(df_target) == 0:
        print(f"\n2025-01-02 没有数据")
        # 找最近的日期
        dates = df_factors['date'].unique().sort()
        idx = dates.search_sorted(target_date)
        nearby_dates = []
        for i in range(max(0, idx-5), min(len(dates), idx+6)):
            nearby_dates.append(str(dates[i]))
        print(f"附近可用日期：{', '.join(nearby_dates)}")
    else:
        print(f"\n" + "=" * 80)
        print(f"2025-01-02 的因子值")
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
            "zl1", "zl2", "zl3", "zl6", "zl12",
            "qd", "sd", "zd"
        ]
        
        for factor in key_factors:
            if factor in row:
                val = row[factor]
                if val is not None and not (isinstance(val, float) and val != val):
                    print(f"  {factor:10s}: {val:16.4f}")
                else:
                    print(f"  {factor:10s}: {'NaN':>16s}")
    
    print(f"\n验证完成！")


if __name__ == "__main__":
    main()
