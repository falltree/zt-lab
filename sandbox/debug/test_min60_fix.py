#!/usr/bin/env python3
"""
测试60分钟时间点修复
"""
import polars as pl
from engines.raw.min60_resampler import resample_min5_to_min60

# 创建测试数据 - 模拟一个交易日的5分钟数据
test_data = [
    # 上午第一时段 (09:35-10:30)
    {'symbol': '600000', 'datetime': '2026-01-05 09:35:00', 'open': 10.0, 'high': 10.1, 'low': 9.9, 'close': 10.05, 'volume': 1000, 'amount': 10050},
    {'symbol': '600000', 'datetime': '2026-01-05 09:40:00', 'open': 10.05, 'high': 10.15, 'low': 10.0, 'close': 10.1, 'volume': 1200, 'amount': 12120},
    # ... 省略中间数据点 ...
    {'symbol': '600000', 'datetime': '2026-01-05 10:30:00', 'open': 10.2, 'high': 10.25, 'low': 10.15, 'close': 10.2, 'volume': 800, 'amount': 8160},
    
    # 上午第二时段 (10:35-11:30)
    {'symbol': '600000', 'datetime': '2026-01-05 10:35:00', 'open': 10.2, 'high': 10.3, 'low': 10.15, 'close': 10.25, 'volume': 1500, 'amount': 15375},
    # ... 省略中间数据点 ...
    {'symbol': '600000', 'datetime': '2026-01-05 11:30:00', 'open': 10.15, 'high': 10.2, 'low': 10.1, 'close': 10.15, 'volume': 900, 'amount': 9135},
    
    # 下午第一时段 (13:05-14:00)
    {'symbol': '600000', 'datetime': '2026-01-05 13:05:00', 'open': 10.15, 'high': 10.25, 'low': 10.1, 'close': 10.2, 'volume': 1100, 'amount': 11220},
    # ... 省略中间数据点 ...
    {'symbol': '600000', 'datetime': '2026-01-05 14:00:00', 'open': 10.25, 'high': 10.3, 'low': 10.2, 'close': 10.28, 'volume': 700, 'amount': 7196},
    
    # 下午第二时段 (14:05-15:00)
    {'symbol': '600000', 'datetime': '2026-01-05 14:05:00', 'open': 10.28, 'high': 10.35, 'low': 10.25, 'close': 10.3, 'volume': 1300, 'amount': 13390},
    # ... 省略中间数据点 ...
    {'symbol': '600000', 'datetime': '2026-01-05 15:00:00', 'open': 10.35, 'high': 10.4, 'low': 10.3, 'close': 10.38, 'volume': 1600, 'amount': 16608},
]

# 创建DataFrame
df = pl.DataFrame(test_data)
df = df.with_columns(pl.col('datetime').str.to_datetime())

# 测试转换
result = resample_min5_to_min60(df)

if result is not None:
    print("【修复后的60分钟时间点】")
    print("-" * 50)
    for row in result.to_dicts():
        print(f"时间段{row['session']+1}: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   开盘: {row['open']:.2f}, 最高: {row['high']:.2f}, 最低: {row['low']:.2f}, 收盘: {row['close']:.2f}")
else:
    print("转换失败")
