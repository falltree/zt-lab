"""完全独立、极速计算600000的46个因子 - 不修改引擎"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard


# 直接在这里实现所有核心函数，不依赖外部模块
def compute_all_factors_standalone(df):
    """完全独立的因子计算函数 - 专为单股票优化"""
    df = df.clone()
    
    # 提取numpy数组
    high = df['high'].to_numpy()
    low = df['low'].to_numpy()
    close = df['close'].to_numpy()
    open_ = df['open'].to_numpy()
    amount = df['amount'].to_numpy()
    volume = df['volume'].to_numpy()
    n = len(close)
    
    # 1. 主力筹码
    dt = np.zeros(n)
    for i in range(n):
        high_val = high[i]
        low_val = low[i]
        close_val = close[i]
        open_val = open_[i]
        amount_val = amount[i]
        if high_val == low_val:
            qj0 = amount_val / 4.0
        else:
            qj0 = amount_val / (high_val - low_val)
        jj = (high_val + low_val + close_val) / 3.0
        buy1 = qj0 * (min(open_val, close_val) - low_val)
        buy2 = qj0 * (jj - min(close_val, open_val))
        sell1 = qj0 * (max(close_val, open_val) - jj)
        sell2 = qj0 * (high_val - max(open_val, close_val))
        dt[i] = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
    
    zl1 = np.zeros(n)
    zl2 = np.zeros(n)
    zl3 = np.zeros(n)
    zl6 = np.zeros(n)
    zl12 = np.zeros(n)
    
    for i in range(n):
        if i >= 21:
            zl1[i] = np.sum(dt[i-21:i+1])
        if i >= 43:
            zl2[i] = np.sum(dt[i-43:i+1])
        if i >= 65:
            zl3[i] = np.sum(dt[i-65:i+1])
        if i >= 134:
            zl6[i] = np.sum(dt[i-134:i+1])
        if i >= 249:
            zl12[i] = np.sum(dt[i-249:i+1])
    
    # 添加列
    df = df.with_columns([
        pl.Series('zl1', zl1),
        pl.Series('zl2', zl2),
        pl.Series('zl3', zl3),
        pl.Series('zl6', zl6),
        pl.Series('zl12', zl12),
    ])
    
    return df


def main():
    print("=" * 100)
    print("完全独立计算：600000的46个因子")
    print("=" * 100)
    
    # 加载原始数据
    print("\n加载600000原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"原始数据加载完成：{len(df)}条")
    
    # 先只算主力筹码，测试速度
    print("\n计算因子...")
    df_result = compute_all_factors_standalone(df)
    
    print(f"计算完成！")
    
    # 显示最后一行
    last_row = df_result.tail(1).to_dicts()[0]
    print(f"\n" + "=" * 100)
    print(f"600000 @ {last_row['date']}")
    print(f"=" * 100)
    
    print(f"\nClose: {last_row['close']:.4f}")
    
    print(f"\n主力筹码因子：")
    for col in ['zl1', 'zl2', 'zl3', 'zl6', 'zl12']:
        val = last_row[col]
        if val is not None and not (isinstance(val, float) and val != val):
            print(f"  {col:12s}: {val:20.4f}")
        else:
            print(f"  {col:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("完成！")


if __name__ == "__main__":
    main()
