#!/usr/bin/env python3
"""
验证增量计算与全量计算的一致性
用少量股票数据模拟update流程
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx import tdx_ma, tdx_sma, tdx_ref, tdx_ema, tdx_sum, tdx_std, tdx_avedev

# ============================================================
# 读取000711 min60 raw数据
# ============================================================
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
close = df_raw['close'].to_numpy().astype(np.float64)
open_a = df_raw['open'].to_numpy().astype(np.float64)
amount = df_raw['amount'].to_numpy().astype(np.float64)
L = len(close)

print(f"000711 min60 raw: {L} 行")

# ============================================================
# 全量计算（rebuild方式）- 使用修复后的因子代码
# ============================================================
from engines.factors.validated_factor_calculator import get_calculator
calc = get_calculator()
df_factor_full = calc.compute_all_factors(df_raw)
df_factor_full = df_factor_full.sort("datetime")

# ============================================================
# 模拟增量计算
# ============================================================
from engines.factors.factor_state import FactorStateCache, SymbolFactorState, incremental_compute_symbol

# 用前4220行作为warmup，最后12行作为新增
warmup_count = L - 12
warmup_df = df_raw.head(warmup_count)
new_bars_df = df_raw.tail(12)

# 初始化状态
cache = FactorStateCache("min60")
state = cache.init_from_warmup("000711", warmup_df)

# 增量计算
df_factor_inc = incremental_compute_symbol("000711", state, new_bars_df)

# ============================================================
# 对比全量计算和增量计算的最后12行
# ============================================================
print("\n" + "=" * 100)
print("对比: 全量计算 vs 增量计算 (最后12行)")
print("=" * 100)

# 全量计算的最后12行
full_last12 = df_factor_full.tail(12)
inc_last12 = df_factor_inc.sort("datetime")

# 需要对比的因子列
factor_cols = ['rsi1', 'rsi2', 'rsi3', 'adx', 'zl12', 'k', 'd', 'mb', 'ub', 'cci', 'dif', 'dea']

print(f"\n{'因子':>10s} | {'全量(最后值)':>14s} {'增量(最后值)':>14s} {'差异':>10s} | 最大差异")
print("-" * 80)

for col in factor_cols:
    if col not in full_last12.columns or col not in inc_last12.columns:
        print(f"{col:>10s} | 列不存在")
        continue
    
    full_vals = full_last12[col].to_numpy()
    inc_vals = inc_last12[col].to_numpy()
    
    # 确保长度一致
    min_len = min(len(full_vals), len(inc_vals))
    full_vals = full_vals[:min_len].astype(np.float64)
    inc_vals = inc_vals[:min_len].astype(np.float64)
    
    # 计算差异
    max_diff = 0.0
    for i in range(min_len):
        if not np.isnan(full_vals[i]) and not np.isnan(inc_vals[i]):
            diff = abs(full_vals[i] - inc_vals[i])
            max_diff = max(max_diff, diff)
    
    full_last = full_vals[-1]
    inc_last = inc_vals[-1]
    last_diff = abs(full_last - inc_last) if not np.isnan(full_last) and not np.isnan(inc_last) else float('inf')
    
    full_str = f"{full_last:.4f}" if not np.isnan(full_last) else "NaN"
    inc_str = f"{inc_last:.4f}" if not np.isnan(inc_last) else "NaN"
    diff_str = f"{last_diff:.6f}" if last_diff < 100 else "inf"
    max_str = f"{max_diff:.6f}" if max_diff < 100 else "inf"
    
    match = "✓" if max_diff < 0.01 else "✗"
    print(f"{col:>10s} | {full_str:>14s} {inc_str:>14s} {diff_str:>10s} | {max_str:>10s} {match}")

# ============================================================
# 详细对比RSI3
# ============================================================
print("\n" + "=" * 100)
print("RSI3详细对比 (最后12行)")
print("=" * 100)

full_rsi3 = full_last12['rsi3'].to_numpy().astype(np.float64)
inc_rsi3 = inc_last12['rsi3'].to_numpy().astype(np.float64)
dt_full = full_last12['datetime'].to_numpy()
dt_inc = inc_last12['datetime'].to_numpy()

min_len = min(len(full_rsi3), len(inc_rsi3))
for i in range(min_len):
    f_str = f"{full_rsi3[i]:.4f}" if not np.isnan(full_rsi3[i]) else "NaN"
    i_str = f"{inc_rsi3[i]:.4f}" if not np.isnan(inc_rsi3[i]) else "NaN"
    diff = abs(full_rsi3[i] - inc_rsi3[i]) if not np.isnan(full_rsi3[i]) and not np.isnan(inc_rsi3[i]) else float('inf')
    print(f"  {dt_inc[i]}: 全量={f_str:>8s}, 增量={i_str:>8s}, 差异={diff:.6f}")

# ============================================================
# 详细对比BOLL
# ============================================================
print("\n" + "=" * 100)
print("BOLL详细对比 (最后12行)")
print("=" * 100)

for col in ['mb', 'ub', 'lb']:
    full_v = full_last12[col].to_numpy().astype(np.float64)
    inc_v = inc_last12[col].to_numpy().astype(np.float64)
    min_len = min(len(full_v), len(inc_v))
    max_diff = 0.0
    for i in range(min_len):
        if not np.isnan(full_v[i]) and not np.isnan(inc_v[i]):
            max_diff = max(max_diff, abs(full_v[i] - inc_v[i]))
    print(f"  {col}: 最大差异={max_diff:.6f}", "✓" if max_diff < 0.01 else "✗")

# ============================================================
# 详细对比ADX
# ============================================================
print("\n" + "=" * 100)
print("ADX详细对比 (最后12行)")
print("=" * 100)

full_adx = full_last12['adx'].to_numpy().astype(np.float64)
inc_adx = inc_last12['adx'].to_numpy().astype(np.float64)
min_len = min(len(full_adx), len(inc_adx))
for i in range(min_len):
    f_str = f"{full_adx[i]:.4f}" if not np.isnan(full_adx[i]) else "NaN"
    i_str = f"{inc_adx[i]:.4f}" if not np.isnan(inc_adx[i]) else "NaN"
    diff = abs(full_adx[i] - inc_adx[i]) if not np.isnan(full_adx[i]) and not np.isnan(inc_adx[i]) else float('inf')
    print(f"  {dt_inc[i]}: 全量={f_str:>8s}, 增量={i_str:>8s}, 差异={diff:.6f}")
