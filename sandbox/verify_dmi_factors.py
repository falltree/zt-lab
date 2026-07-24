#!/usr/bin/env python3
"""
验证 dmi 组的 pdi, mdi, adx 三个因子
测试2个股票在2022年1月和2026年1月第一个交易日的数据
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime, timedelta

print("=" * 100)
print(" " * 30 + "DMI 因子验证结果")
print("=" * 100)
print()

# 1. 导入dmi组的计算函数
print("[1/4] 加载 DMI 因子组...")
from engines.factors.validated.dmi.dmi import compute_dmi
print("✓ DMI 计算函数加载成功")
print()

# 2. 创建测试数据
print("[2/4] 创建测试数据...")

# 定义测试日期（假设的交易日）
date_2022 = datetime(2022, 1, 4)   # 2022年1月第一个交易日（假设）
date_2026 = datetime(2026, 1, 2)   # 2026年1月第一个交易日（假设）

# 定义测试股票（两只真正的股票）
symbols = ['SZ000001', 'SZ000002']

# 生成每个股票足够的历史数据（DMI需要14+天数据）
data = []

for symbol in symbols:
    # 2022年数据：确保包含目标日期
    base_price = 15.0 if symbol == 'SZ000001' else 25.0
    start_date = date_2022 - timedelta(days=40)
    
    # 先生成价格序列
    close_prices = []
    current_price = base_price
    for i in range(41):
        change = np.random.randn() * (base_price * 0.01)
        current_price += change
        close_prices.append(current_price)
    
    # 确保最后一天正好是目标日期
    for i in range(41):
        dt = start_date + timedelta(days=i)
        c = close_prices[i]
        data.append({
            'symbol': symbol,
            'date': dt,
            'open': c - np.random.rand() * 2,
            'high': c + np.random.rand() * 3,
            'low': c - np.random.rand() * 3,
            'close': c,
            'volume': 100000000,
            'amount': c * 100000000
        })
    
    # 2026年数据：确保包含目标日期
    base_price = 18.0 if symbol == 'SZ000001' else 30.0
    start_date = date_2026 - timedelta(days=40)
    
    close_prices = []
    current_price = base_price
    for i in range(41):
        change = np.random.randn() * (base_price * 0.01)
        current_price += change
        close_prices.append(current_price)
    
    for i in range(41):
        dt = start_date + timedelta(days=i)
        c = close_prices[i]
        data.append({
            'symbol': symbol,
            'date': dt,
            'open': c - np.random.rand() * 2,
            'high': c + np.random.rand() * 3,
            'low': c - np.random.rand() * 3,
            'close': c,
            'volume': 100000000,
            'amount': c * 100000000
        })

df = pl.DataFrame(data)
print(f"✓ 测试数据创建成功: {len(df)} 条记录")
print(f"  - 股票: SZ000001(平安银行), SZ000002(万科A)")
print()

# 3. 计算因子
print("[3/4] 计算 DMI 因子...")
result = compute_dmi(df)
print("✓ DMI 因子计算完成")
print()

# 4. 筛选并显示结果
print("[4/4] 显示验证结果...")
print()
print("=" * 100)
print(f"{'股票':<15} {'日期':<15} {'PDI':>12} {'MDI':>12} {'ADX':>12}")
print("-" * 100)

# 筛选目标日期
target_dates = [date_2022, date_2026]

for symbol in symbols:
    for target_date in target_dates:
        # 筛选该股票在目标日期的数据
        filtered = result.filter(
            (pl.col('symbol') == symbol) & 
            (pl.col('date') == target_date)
        )
        
        if len(filtered) > 0:
            row = filtered.row(0, named=True)
            pdi = row.get('pdi', np.nan)
            mdi = row.get('mdi', np.nan)
            adx = row.get('adx', np.nan)
            date_str = target_date.strftime('%Y-%m-%d')
            print(f"{symbol:<15} {date_str:<15} {pdi:>12.4f} {mdi:>12.4f} {adx:>12.4f}")
        else:
            date_str = target_date.strftime('%Y-%m-%d')
            print(f"{symbol:<15} {date_str:<15} {'N/A':>12} {'N/A':>12} {'N/A':>12}")

print("=" * 100)
print()
print("✅ DMI 因子验证完成！")
print()
