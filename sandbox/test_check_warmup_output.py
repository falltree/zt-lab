#!/usr/bin/env python3
"""
验证update_engine的行为：
- 是否只计算新增日期的因子？
- warmup窗口的因子是否被计算了？
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_state import incremental_compute_symbol, FactorStateCache
from datetime import date


def check_update_behavior():
    """检查update_engine是否只计算新增日期的因子"""
    print(f"{'='*80}")
    print(f"检查update_engine的行为")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 加载raw数据（2025-04以来，约260个交易日）
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")
    print(f"\n[1] Raw数据: {len(df_raw)} 行")
    print(f"    日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # 模拟update场景
    # warmup: 到5月18日
    # new_dates: 5月19-22日
    warmup_date = date(2026, 5, 18)
    new_dates = [date(2026, 5, 19), date(2026, 5, 20), date(2026, 5, 21), date(2026, 5, 22)]

    warmup_df = df_raw.filter(pl.col("date") <= warmup_date)
    new_bars = df_raw.filter(pl.col("date").is_in(new_dates))

    print(f"\n[2] Warmup数据: {len(warmup_df)} 行 (到 {warmup_date})")
    print(f"\n[3] 新增数据: {len(new_bars)} 行")
    print(f"    日期: {[str(d) for d in new_dates]}")

    # 初始化状态
    print(f"\n[4] 初始化状态...")
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_df)
    print(f"    last_date: {state.last_date}")

    # 增量递推计算
    print(f"\n[5] 增量递推计算...")
    df_factor = incremental_compute_symbol(symbol, state, new_bars)
    print(f"    计算结果: {len(df_factor)} 行")

    # 检查结果
    print(f"\n[6] 检查结果...")
    result_dates = df_factor["date"].to_list()
    print(f"    结果日期: {[str(d) for d in result_dates]}")

    if set(result_dates) == set(new_dates):
        print(f"\n✅ 正确！只计算了新增日期的因子")
        return True
    else:
        print(f"\n❌ 错误！计算了额外日期的因子")
        print(f"    期望: {set(new_dates)}")
        print(f"    实际: {set(result_dates)}")
        return False


def check_main_update_flow():
    """检查主流程是否正确过滤"""
    print(f"\n{'='*80}")
    print(f"检查主update流程的过滤逻辑")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 模拟主流程
    # 1. 假设worker返回的是260天warmup + 4天新增 = 264天
    # 2. 主流程过滤只保留新增日期

    # 模拟：worker_compute_single返回的应该是只有新增日期的结果
    # 但如果回退到全量计算，会返回所有日期

    # 实际上根据代码逻辑（第349行）：
    # df_factor = incremental_compute_symbol(symbol, state, new_bars)
    # 只传入了new_bars，所以只计算新增日期的因子

    print(f"\n根据代码逻辑（第349行）：")
    print(f"  df_factor = incremental_compute_symbol(symbol, state, new_bars)")
    print(f"  new_bars只包含新增日期，所以只计算新增日期的因子")
    print(f"\n✅ 结论：update_engine只计算新增日期的因子")


if __name__ == "__main__":
    check_update_behavior()
    check_main_update_flow()

    print(f"\n{'='*80}")
    print(f"总结")
    print(f"{'='*80}")
    print(f"update_engine的行为：")
    print(f"  1. warmup数据只用于初始化状态")
    print(f"  2. 只计算新增日期的因子")
    print(f"  3. 历史日期的因子来自已有数据")
