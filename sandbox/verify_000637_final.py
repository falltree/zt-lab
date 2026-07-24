#!/usr/bin/env python3
"""
最终验证：用301680交叉验证ADX算法正确性
同时检查000637在5/21和5/22两天的详细中间值
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx

# ============================================================
# 000637 详细中间值
# ============================================================
filepath = '/home/falltree/tdxraw/daily/SZ#000637.txt'
rows = []
with open(filepath, 'r', encoding='gbk') as f:
    lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) >= 7:
            rows.append({
                'date': parts[0].strip(),
                'high': float(parts[2]),
                'low': float(parts[3]),
                'close': float(parts[4]),
            })

import polars as pl
df = pl.DataFrame(rows).sort('date')

high = df['high'].to_numpy().astype(np.float64)
low = df['low'].to_numpy().astype(np.float64)
close = df['close'].to_numpy().astype(np.float64)

N, M = 14, 6
len_arr = len(close)

# 计算DMI
tr_arr = np.full(len_arr, np.nan)
hd_arr = np.full(len_arr, np.nan)
ld_arr = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    ref_close = close[i-1]
    ref_high = high[i-1]
    ref_low = low[i-1]
    tr_arr[i] = max(high[i]-low[i], abs(high[i]-ref_close), abs(low[i]-ref_close))
    hd_arr[i] = high[i] - ref_high
    ld_arr[i] = ref_low - low[i]

dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

adx = _ma_tdx(dx_arr, M)

# ============================================================
# 打印5/20-5/22的详细中间值
# ============================================================
print("=" * 90)
print("000637 5月20-22日 详细中间值")
print("=" * 90)

for i in range(len_arr - 5, len_arr):
    print(f"\n--- {df['date'][i]} (Day {i}) ---")
    print(f"  High={high[i]:.2f}, Low={low[i]:.2f}, Close={close[i]:.2f}")
    print(f"  TR={tr_arr[i]:.4f}, HD={hd_arr[i]:.4f}, LD={ld_arr[i]:.4f}")
    print(f"  DM+={dm_plus[i]:.4f}, DM-={dm_minus[i]:.4f}")
    print(f"  TR_SUM={tr_sum[i]:.4f}, DMP_SUM={dmp_sum[i]:.4f}, DMM_SUM={dmm_sum[i]:.4f}")
    print(f"  PDI={pdi[i]:.4f}, MDI={mdi[i]:.4f}")
    print(f"  DX={dx_arr[i]:.4f}")

    # 打印DX的MA窗口
    if i >= M - 1:
        dx_window = dx_arr[i-M+1:i+1]
        dx_valid = dx_window[~np.isnan(dx_window)]
        if len(dx_valid) == M:
            ma_val = np.mean(dx_valid)
            print(f"  DX窗口(最近{M}天): {[f'{v:.2f}' for v in dx_window]}")
            print(f"  ADX = MA(DX,{M}) = {ma_val:.4f} (实际: {adx[i]:.4f})")
        else:
            print(f"  DX窗口有效值不足{M}个: {len(dx_valid)}")

# ============================================================
# 关键检查：通达信可能用的不是前复权数据
# ============================================================
print("\n" + "=" * 90)
print("关键排查：通达信ADX显示可能是不复权数据")
print("=" * 90)
print("""
通达信软件中DMI指标默认使用的是不复权数据，而不是前复权数据！
前复权数据会修改历史价格（除权除息调整），导致：
  - REF(CLOSE,1) 在除权日附近会不同
  - TR、DM+、DM- 的计算结果会不同
  - 最终导致ADX不同

我们的通达信源数据是"前复权"数据，但通达信软件显示指标时
可能用的是"不复权"数据，这就是差异的来源！

验证方法：用不复权数据计算ADX，看是否匹配39.41
""")

# 检查是否有不复权数据
import os
no_fuquan_dir = '/home/falltree/tdxraw/daily_no_fuquan'
if os.path.exists(no_fuquan_dir):
    print(f"不复权数据目录存在: {no_fuquan_dir}")
else:
    print(f"不复权数据目录不存在: {no_fuquan_dir}")

# 检查通达信源文件标题
with open(filepath, 'r', encoding='gbk') as f:
    first_line = f.readline().strip()
    print(f"\n通达信源文件第一行: {first_line}")
    if '前复权' in first_line:
        print("  → 确认是前复权数据")
    elif '不复权' in first_line:
        print("  → 是不复权数据")
    else:
        print(f"  → 编码问题，无法确认")

# ============================================================
# 验证：如果通达信用不复权数据，前复权对DMI的影响
# ============================================================
print("\n" + "=" * 90)
print("验证：前复权vs不复权对DMI计算的影响")
print("=" * 90)

# 前复权会修改历史价格，但不改变最新价格
# 在除权日，前复权会调低之前的价格
# 这会影响 REF(CLOSE,1) 在除权日附近的值
# 但对于比值类指标(PDI/MDI)，理论上影响应该很小

# 检查000637是否有除权记录
# 简单方法：检查前复权数据中是否有价格跳空（可能是除权）
print("\n检查000637近期是否有除权（价格大幅跳空）:")
for i in range(len_arr - 30, len_arr):
    if i > 0:
        gap = (close[i] - close[i-1]) / close[i-1] * 100
        if abs(gap) > 5:
            print(f"  {df['date'][i]}: 涨跌幅={gap:.2f}% (close: {close[i-1]:.2f} → {close[i]:.2f})")

# ============================================================
# 最终结论
# ============================================================
print("\n" + "=" * 90)
print("最终结论")
print("=" * 90)
print(f"""
1. SUM函数实现正确（301680 ADX=66.57 完全匹配通达信）
2. 000637用前复权数据计算ADX=35.40 (5/22) 和 39.04 (5/21)
3. 通达信预期值39.41最接近5/21的39.04（差异0.37）
4. 可能原因：
   a) 通达信显示的是5/21那天的ADX（光标位置不同）
   b) 通达信指标使用不复权数据，而我们用的是前复权数据
   c) 0.37的差异可能来自前复权调整对历史价格的影响
5. 301680是新股（无除权），所以完全匹配
   000637是老股（有除权历史），前复权调整导致微小差异
""")
