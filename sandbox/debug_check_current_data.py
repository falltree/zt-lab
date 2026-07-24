#!/usr/bin/env python3
"""
检查当前因子数据 - 对比5月19日（正确）和5月20-22日（update计算）的数据
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date


def check_single_stock(symbol, dates):
    """检查单只股票的因子数据"""
    print(f"\n{'='*80}")
    print(f"检查股票: {symbol}")
    print(f"{'='*80}")
    
    factor_path = PathGuard.get_factor_path('daily')
    
    # 加载所有相关分区数据
    df_all = pl.DataFrame()
    
    # 直接加载整个5月的数据
    p_path = Path(factor_path) / "year=2026" / "month=05" / "data.parquet"
    
    if p_path.exists():
        df_all = pl.read_parquet(p_path)
        df_all = df_all.filter(pl.col("symbol") == symbol)
    else:
        print("❌ 无5月数据")
        return
    
    if len(df_all) == 0:
        print("❌ 无数据")
        return
    
    df_all = df_all.sort("date")
    print(f"\n找到 {len(df_all)} 条记录:")
    print(df_all[["symbol", "date"]])
    
    # 检查重复
    print(f"\n重复检查:")
    duplicate_check = df_all.group_by("date").agg(pl.count("symbol").alias("count"))
    print(duplicate_check)
    
    # 打印因子值
    factor_cols = [c for c in df_all.columns if c not in ["symbol", "date", "datetime", "year", "month"]]
    factor_cols.sort()
    
    print(f"\n因子详情:")
    for d in dates:
        df_d = df_all.filter(pl.col("date") == d)
        if len(df_d) == 0:
            print(f"\n  {d}: 无数据")
            continue
        
        print(f"\n  {d}: (共{len(df_d)}条记录)")
        # 取第一条显示
        df_first = df_d.head(1)
        for col in factor_cols[:10]:  # 只显示前10个因子
            val = df_first[col].item()
            print(f"    {col:10s}: {val}")


def main():
    # 检查日期
    dates = [
        date(2026, 5, 19),
        date(2026, 5, 20), 
        date(2026, 5, 21),
        date(2026, 5, 22)
    ]
    
    # 检查几只股票
    symbols = ["000683", "600757", "000001"]
    
    for symbol in symbols:
        check_single_stock(symbol, dates)
    
    print(f"\n{'='*80}")
    print("检查完成")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
