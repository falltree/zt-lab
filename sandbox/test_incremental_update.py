#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试增量更新修复验证脚本
只测试少量股票，验证：
1. 是否只计算目标日期的因子值
2. 是否只写入目标日期所在的分区
"""
import sys
from pathlib import Path

# 把项目根目录加入到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from datetime import date
import polars as pl
from core.path_guard import PathGuard
from engines.incremental.update_engine import (
    get_all_affected_dates,
    worker_batch
)
from engines.factors.validated_factor_calculator import get_calculator

def test_incremental_logic():
    print("=" * 80)
    print(" 测试增量更新修复验证脚本")
    print("=" * 80)

    # 测试参数
    test_symbols = ['603391', '000001']  # 只测试2只股票
    new_dates = [date(2026, 5, 21), date(2026, 5, 22)]  # 目标日期
    warmup_days = 260
    freq = 'min60'

    print(f"\n1. 生成完整日期范围（{warmup_days}个交易日）")
    all_dates = get_all_affected_dates(new_dates, warmup_days, freq)
    print(f"   完整日期: {len(all_dates)}天, 从 {all_dates[0]} 到 {all_dates[-1]}")

    print(f"\n2. 调用worker_batch测试")
    df = worker_batch(
        test_symbols,
        freq,
        all_dates,
        0,
        new_dates  # 传递新增日期
    )

    if df is not None:
        print(f"   结果行数: {len(df)}")
        
        # 检查结果中的日期
        if freq == 'min60':
            result_dates = sorted(df['datetime'].dt.date().unique())
            print(f"   结果包含的日期: {result_dates}")
            
            # 验证：结果中的日期，只包含新增日期！
            if set(result_dates) == set(new_dates):
                print(f"   ✅ 验证通过：只返回新增日期的结果")
            else:
                print(f"   ❌ 验证失败：包含了非目标日期")

        # 查看某只股票的ADX值
        print(f"\n3. 查看603391的ADX值")
        df_603391 = df.filter(pl.col('symbol') == '603391')
        df_603391 = df_603391.select(['symbol', 'datetime', 'adx'])
        print(df_603391)
    else:
        print("   ❌ 没有结果")


if __name__ == '__main__':
    test_incremental_logic()
