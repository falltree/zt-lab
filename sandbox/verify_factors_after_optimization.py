#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证优化后因子值的正确性！
"""
import sys
from pathlib import Path

# 把项目根目录加入到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from datetime import date
import polars as pl
from engines.incremental.update_engine import get_all_affected_dates, worker_batch

print("=" * 80)
print(" 验证优化后因子值正确性")
print("=" * 80)

test_symbols = ["603391"]
new_dates = [date(2026, 5, 21), date(2026, 5, 22)]

print(f"\n📊 测试股票: {test_symbols}")
print(f"📊 目标日期: {new_dates}")

# 调用增量更新逻辑
print(f"\n🔢 计算因子（使用优化后的warmup窗口）")
df = worker_batch(test_symbols, "min60", get_all_affected_dates(new_dates, None, "min60"), 0, new_dates)

if df is not None:
    print(f"✅ 计算完成，{len(df)} 行结果")
    print(f"\n📋 因子值结果：")
    df = df.sort(["datetime"])
    
    for row in df.iter_rows(named=True):
        dt_str = row["datetime"].strftime("%Y-%m-%d %H:%M:%S")
        print(f"{dt_str} ADX={row['adx']:.2f}, RSI1={row['rsi1']:.2f}, KDJ_K={row['k']:.2f}, MACD_DIF={row['dif']:.2f}, ZL12={row['zl12']:.2f}")
else:
    print("❌ 没有结果")

print("\n" + "=" * 80)
print("✅ 验证完成！")
print("=" * 80)
