#!/usr/bin/env python3
"""
测试to_dict和from_dict的正确性
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, SymbolFactorState
from datetime import date


def test_serialization():
    """测试序列化/反序列化"""
    print(f"{'='*80}")
    print(f"测试to_dict和from_dict的正确性")
    print(f"{'='*80}")

    freq = 'daily'
    symbol = "000683"

    # 1. 加载缓存状态
    print(f"\n[1] 加载缓存状态...")
    cache = FactorStateCache(freq)
    cache.load()
    state = cache.get_state(symbol)

    if state is None:
        print(f"❌ 无缓存状态")
        return

    print(f"✓ last_date: {state.last_date}")
    print(f"✓ EMA12: {state.ema12}")

    # 2. 序列化为字典
    print(f"\n[2] 序列化为字典...")
    state_dict = state.to_dict()
    print(f"✓ 字典键数: {len(state_dict)}")
    print(f"✓ 字典键: {list(state_dict.keys())[:10]}...")

    # 3. 从字典反序列化
    print(f"\n[3] 从字典反序列化...")
    state2 = SymbolFactorState.from_dict(symbol, state_dict)
    print(f"✓ last_date: {state2.last_date}")
    print(f"✓ EMA12: {state2.ema12}")

    # 4. 对比
    print(f"\n[4] 对比...")
    print(f"  EMA12: {state.ema12} vs {state2.ema12}，差异: {abs(state.ema12 - state2.ema12)}")
    print(f"  EMA26: {state.ema26} vs {state2.ema26}，差异: {abs(state.ema26 - state2.ema26)}")
    print(f"  DEA: {state.dea} vs {state2.dea}，差异: {abs(state.dea - state2.dea)}")

    # 检查数组
    print(f"\n  dt_window_250长度: {len(state.dt_window_250)} vs {len(state2.dt_window_250)}")
    if len(state.dt_window_250) > 0:
        print(f"  dt_window_250最后5个: {state.dt_window_250[-5:]}")
        print(f"  dt_window_250最后5个: {state2.dt_window_250[-5:]}")

    # 5. 检查所有属性是否一致
    print(f"\n[5] 检查所有属性...")
    mismatches = []
    for k in state_dict.keys():
        if k == 'symbol':
            continue

        v1 = getattr(state, k)
        v2 = getattr(state2, k)

        if isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray):
            if not np.allclose(v1, v2, rtol=1e-10, atol=1e-10):
                mismatches.append(f"{k}: 数组不一致")
        elif v1 != v2:
            mismatches.append(f"{k}: {v1} vs {v2}")

    if mismatches:
        print(f"❌ 发现 {len(mismatches)} 个不匹配:")
        for m in mismatches[:10]:
            print(f"  {m}")
    else:
        print(f"✅ 所有属性一致！")


if __name__ == "__main__":
    test_serialization()
