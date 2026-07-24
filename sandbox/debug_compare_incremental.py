
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_engine import FactorEngine
from engines.factors.validated_factor_calculator import get_calculator
from engines.factors.factor_state import incremental_compute_symbol, FactorStateCache, SymbolFactorState
from datetime import date, datetime

# 测试一只股票
symbol = '600757'  # 之前验证过的股票
freq = 'daily'
target_date = date(2026, 5, 20)

# 方法1：全量计算（正确）
print("=== 全量计算 ===")
df_full = FactorEngine._load_stock_data_for_symbols([symbol], freq)
calc = get_calculator()
df_full_factor = calc.compute_all_factors(df_full)
df_full_target = df_full_factor.filter(pl.col('date') == target_date)
print(f"全量计算行数: {len(df_full_target)}")

# 方法2：递推计算（可能有问题）
print("\n=== 递推计算 ===")
# 取5月19日之前作为warmup
warmup_df = df_full.filter(pl.col('date') <= date(2026, 5, 19))
# 5月20-22作为新增
new_bars = df_full.filter(pl.col('date') >= date(2026, 5, 20))
print(f"warmup行数: {len(warmup_df)}, new行数: {len(new_bars)}")

cache = FactorStateCache(freq)
state = cache.init_from_warmup(symbol, warmup_df)
df_incremental_factor = incremental_compute_symbol(symbol, state, new_bars)
df_incremental_target = df_incremental_factor.filter(pl.col('date') == target_date)
print(f"递推计算行数: {len(df_incremental_target)}")

# 对比
print("\n=== 对比结果 ===")
ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
factor_cols = [c for c in df_full_factor.columns if c not in ignore_cols]

diff_count = 0
for col in sorted(factor_cols):
    v1 = df_full_target[col].item()
    v2 = df_incremental_target[col].item()
    if v1 is not None and v2 is not None:
        abs_diff = abs(float(v1) - float(v2))
        if abs_diff > 1e-5:
            diff_count += 1
            print(f"{col:20s} 全量: {float(v1):15.4f}, 递推: {float(v2):15.4f}, 差异: {float(abs_diff):10.6f}")
        else:
            print(f"{col:20s} ✓ 一致")
    else:
        print(f"{col:20s} 全量: {v1}, 递推: {v2}")

print(f"\n总因子数: {len(factor_cols)}, 差异数: {diff_count}")

# 检查warmup初始化后的状态是否与5月19日全量计算结果一致
print("\n=== 检查5月19日状态一致性 ===")
df_full_519 = df_full_factor.filter(pl.col('date') == date(2026, 5, 19))
# 检查state中存储的滑动窗口状态
print(f"state.last_date = {state.last_date}")

# 检查滑动窗口初始化是否正确
print(f"\nstate.ma_5_window (最后5天close): {state.ma_5_window if len(state.ma_5_window) <= 10 else state.ma_5_window[-10:]}")
print(f"state.ma_10_window (最后10天close): {state.ma_10_window if len(state.ma_10_window) <= 10 else state.ma_10_window[-10:]}")
print(f"state.ma_20_window (最后20天close): {state.ma_20_window if len(state.ma_20_window) <= 10 else state.ma_20_window[-10:]}")

# 对比5月19日的因子值
print("\n=== 5月19日因子对比 ===")
warmup_date = date(2026, 5, 19)
df_warmup_end = df_full_factor.filter(pl.col('date') == warmup_date)
# 用warmup最后一天手动计算5月19日的因子值，看是否与state一致
last_close = warmup_df['close'][-1]
print(f"warmup最后一天close: {last_close}")

# 检查BOLL的初始化
print(f"\nBOLL ub_window (最后20天close): {state.boll_ub_window if len(state.boll_ub_window) <= 10 else state.boll_ub_window[-10:]}")
print(f"BOLL ub_sum: {state.boll_ub_sum}")
print(f"BOLL ub_sq_sum: {state.boll_ub_sq_sum}")

