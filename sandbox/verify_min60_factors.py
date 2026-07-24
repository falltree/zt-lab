#!/usr/bin/env python3
"""
验证60分钟因子计算正确性
用000711和300597的min60数据验证adx、zl12、rsi3
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx
from core.tdx_recursive import tdx_sma, tdx_ref

# ============================================================
# 读取min60 raw数据
# ============================================================
print("=" * 70)
print("验证60分钟因子计算正确性")
print("=" * 70)

# 检查min60 raw数据
df_min60 = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').collect()
print(f"Min60 raw数据总行数: {len(df_min60)}")
print(f"Min60列: {df_min60.columns}")

# 取000711和300597
for symbol in ['000711', '300597']:
    df_sym = df_min60.filter(pl.col('symbol') == symbol).sort('datetime')
    if len(df_sym) == 0:
        print(f"\n{symbol}: 无min60数据")
        continue

    print(f"\n{'='*70}")
    print(f"{symbol} min60数据: {len(df_sym)} 行")
    print(f"日期范围: {df_sym['datetime'][0]} ~ {df_sym['datetime'][-1]}")

    high = df_sym['high'].to_numpy().astype(np.float64)
    low = df_sym['low'].to_numpy().astype(np.float64)
    close = df_sym['close'].to_numpy().astype(np.float64)

    N, M = 14, 6
    len_arr = len(close)

    # ============================================================
    # 计算ADX
    # ============================================================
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
    # 计算RSI3 (周期24)
    # ============================================================
    ref_close_arr = tdx_ref(close, 1)
    delta = close - ref_close_arr
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain24 = tdx_sma(gain, 24, 1)
    avg_loss24 = tdx_sma(loss, 24, 1)
    rsi3 = 100 * avg_gain24 / (avg_gain24 + avg_loss24 + 1e-10)

    # ============================================================
    # 打印最后5个时间点的结果
    # ============================================================
    print(f"\n最后5个时间点的因子值:")
    for i in range(len_arr - 5, len_arr):
        adx_str = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
        pdi_str = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
        mdi_str = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
        rsi3_str = f"{rsi3[i]:.2f}" if not np.isnan(rsi3[i]) else "NaN"
        print(f"  {df_sym['datetime'][i]}: PDI={pdi_str:>6s}, MDI={mdi_str:>6s}, ADX={adx_str:>6s}, RSI3={rsi3_str:>6s}")

    # ============================================================
    # 对比factor缓存
    # ============================================================
    print(f"\n对比factor缓存:")
    try:
        df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/min60/**/*.parquet').filter(
            pl.col("symbol") == symbol
        ).collect().sort("datetime")

        if len(df_factor) > 0:
            factor_adx = df_factor['adx'].to_numpy()
            factor_rsi3 = df_factor['rsi3'].to_numpy() if 'rsi3' in df_factor.columns else None

            # 对比最后5个值
            n_compare = min(5, len(factor_adx), len_arr)
            adx_mismatch = 0
            rsi3_mismatch = 0
            for i in range(len(factor_adx) - n_compare, len(factor_adx)):
                idx = i
                if idx < len_arr:
                    m_adx = adx[idx]
                    f_adx = factor_adx[idx]
                    if not np.isnan(m_adx) and not np.isnan(f_adx):
                        diff = abs(m_adx - f_adx)
                        if diff > 0.01:
                            adx_mismatch += 1
                            print(f"  ADX差异 @ {df_sym['datetime'][idx]}: 手动={m_adx:.4f}, 缓存={f_adx:.4f}, diff={diff:.4f}")

                    if factor_rsi3 is not None:
                        m_rsi3 = rsi3[idx]
                        f_rsi3 = factor_rsi3[idx]
                        if not np.isnan(m_rsi3) and not np.isnan(f_rsi3):
                            diff = abs(m_rsi3 - f_rsi3)
                            if diff > 0.01:
                                rsi3_mismatch += 1
                                print(f"  RSI3差异 @ {df_sym['datetime'][idx]}: 手动={m_rsi3:.4f}, 缓存={f_rsi3:.4f}, diff={diff:.4f}")

            if adx_mismatch == 0:
                print(f"  ADX: ✓ 全部匹配")
            else:
                print(f"  ADX: ✗ {adx_mismatch}个不匹配")

            if factor_rsi3 is not None:
                if rsi3_mismatch == 0:
                    print(f"  RSI3: ✓ 全部匹配")
                else:
                    print(f"  RSI3: ✗ {rsi3_mismatch}个不匹配")
            else:
                print(f"  RSI3: factor缓存中无此列")

            # 检查factor缓存列名
            print(f"  Factor列: {df_factor.columns[:10]}...")
            if 'datetime' in df_factor.columns:
                print(f"  ✓ 时间列名是datetime")
            elif 'date' in df_factor.columns:
                print(f"  ✗ 时间列名是date（应该是datetime）")
        else:
            print(f"  factor缓存中无{symbol}数据")
    except Exception as e:
        print(f"  读取factor缓存失败: {e}")

# ============================================================
# 检查CS缓存列名
# ============================================================
print(f"\n{'='*70}")
print("检查CS缓存列名")
print("=" * 70)

for freq in ['daily', 'min60']:
    cs_path = f'/home/falltree/zt-lab/storage/cs/{freq}'
    try:
        df_cs = pl.scan_parquet(f'{cs_path}/**/*.parquet').collect()
        time_col = 'datetime' if 'datetime' in df_cs.columns else 'date'
        print(f"  {freq} CS: {len(df_cs)}行, 时间列={time_col}", end="")
        if freq == 'min60' and time_col == 'datetime':
            print(" ✓")
        elif freq == 'min60' and time_col != 'datetime':
            print(" ✗ 应该是datetime!")
        else:
            print()
    except Exception as e:
        print(f"  {freq} CS: 读取失败 - {e}")

print("\n" + "=" * 70)
print("验证完成")
print("=" * 70)
