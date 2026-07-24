#!/usr/bin/env python3
"""
验证ZLCC因子计算 - amount单位问题
通达信源数据: amount单位是元
raw数据: amount单位是万元 (除以10000)
ZLCC公式: qj0 = amount / (high - low)
如果amount是万元，计算结果会偏小10000倍
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from core.tdx import tdx_sum


def compute_zlcc_single(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """ZLCC计算"""
    n = len(close_arr)
    result = np.zeros(n)
    result[:] = 0.0
    
    for i in range(n):
        high_val = high_arr[i]
        low_val = low_arr[i]
        close_val = close_arr[i]
        open_val = open_arr[i]
        amount_val = amount_arr[i]
        
        if high_val == low_val:
            qj0 = amount_val / 4.0
        else:
            qj0 = amount_val / (high_val - low_val)
        
        jj = (high_val + low_val + close_val) / 3.0
        min_oc = min(open_val, close_val)
        max_oc = max(open_val, close_val)
        
        buy1 = qj0 * (min_oc - low_val)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (high_val - max_oc)
        
        result[i] = (buy1 + buy2) - (sell1 + sell2)
    
    return result


def read_tdx_min60(filepath):
    """读取通达信5分钟/60分钟文件"""
    with open(filepath, 'rb') as f:
        content = f.read()
    text = content.decode('gbk')
    lines = text.strip().split('\n')
    data_lines = lines[2:]
    
    datetimes, opens, highs, lows, closes, volumes, amounts = [], [], [], [], [], [], []
    for line in data_lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 8:
            continue
        datetimes.append(f"{parts[0]} {parts[1]}")
        opens.append(float(parts[2]))
        highs.append(float(parts[3]))
        lows.append(float(parts[4]))
        closes.append(float(parts[5]))
        volumes.append(float(parts[6]))
        amounts.append(float(parts[7]))  # 元
    
    return {
        'datetime': datetimes,
        'open': np.array(opens),
        'high': np.array(highs),
        'low': np.array(lows),
        'close': np.array(closes),
        'volume': np.array(volumes),
        'amount': np.array(amounts),  # 元
    }


def main():
    print("=" * 80)
    print("验证ZLCC因子 - 000711 min60 - amount单位问题")
    print("=" * 80)
    
    # 从通达信源数据直接计算
    tdx_path = Path("/home/falltree/tdxraw/5min")
    
    # 找000711的文件
    for prefix in ["SZ#000711", "sz#000711"]:
        f = tdx_path / f"{prefix}.txt"
        if f.exists():
            print(f"找到文件: {f}")
            data = read_tdx_min60(f)
            break
    else:
        print("❌ 未找到000711的通达信源文件")
        return
    
    high = data['high']
    low = data['low']
    close = data['close']
    open_ = data['open']
    amount_yuan = data['amount']  # 元
    
    print(f"数据行数: {len(close)}")
    print(f"最后4行:")
    for i in range(-4, 0):
        print(f"  {data['datetime'][i]}: amount={amount_yuan[i]:.2f}元 = {amount_yuan[i]/10000:.4f}万元")
    
    # 方式1: 用元计算
    dt_yuan = compute_zlcc_single(high, low, close, open_, amount_yuan)
    zl12_yuan = tdx_sum(dt_yuan, 250)
    
    # 方式2: 用万元计算
    amount_wan = amount_yuan / 10000
    dt_wan = compute_zlcc_single(high, low, close, open_, amount_wan)
    zl12_wan = tdx_sum(dt_wan, 250)
    
    # 通达信正确值
    correct = {
        "10:30": {"zl12": 168964.81},
        "11:30": {"zl12": 171188.47},
        "14:00": {"zl12": 180201.81},
        "15:00": {"zl12": 185054.63},
    }
    
    print(f"\n对比最后4行 (20260522):")
    print(f"{'时间':<8} {'ZL12(元)':>15} {'ZL12(万元)':>15} {'正确值':>15} {'元对?':>6} {'万元对?':>6}")
    print("-" * 70)
    for i in range(-4, 0):
        t = data['datetime'][i][11:16] if len(data['datetime'][i]) > 16 else data['datetime'][i][-5:]
        if t in correct:
            c = correct[t]["zl12"]
            ok1 = "✅" if abs(float(zl12_yuan[i]) - c) < 1.0 else "❌"
            ok2 = "✅" if abs(float(zl12_wan[i]) - c) < 1.0 else "❌"
            print(f"{t:<8} {zl12_yuan[i]:>15.2f} {zl12_wan[i]:>15.2f} {c:>15.2f} {ok1:>6} {ok2:>6}")
    
    # 也检查ADX
    print(f"\n\n{'='*80}")
    print("验证DMI因子 - 000711 min60 - amount单位不影响DMI")
    print("=" * 80)
    
    # DMI不依赖amount，只依赖high/low/close
    # 但min60数据是从5分钟数据聚合的，需要检查聚合是否正确
    from core.tdx import tdx_ma, tdx_ref
    
    # 直接用通达信源数据计算
    n = 14
    m = 6
    length = len(close)
    
    tr_arr = np.full(length, np.nan)
    hd_arr = np.full(length, np.nan)
    ld_arr = np.full(length, np.nan)
    
    for i in range(1, length):
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - close[i-1]), abs(low[i] - close[i-1])))
        hd_arr[i] = high[i] - high[i-1]
        ld_arr[i] = low[i-1] - low[i]
    
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), 0.0, dm_plus)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), 0.0, dm_minus)
    
    tr_sum = tdx_sum(tr_arr, n)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    pdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmp_sum / tr_sum * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmm_sum / tr_sum * 100, np.nan)
    
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    adx = tdx_ma(dx_arr, m)
    
    adx_correct = {
        "10:30": 72.73,
        "11:30": 69.94,
        "14:00": 67.92,
        "15:00": 65.9,
    }
    
    print(f"\n从通达信5分钟源数据直接计算ADX:")
    print(f"{'时间':<8} {'ADX(计算)':>10} {'ADX(正确)':>10} {'对?':>6}")
    print("-" * 40)
    for i in range(-4, 0):
        t = data['datetime'][i][11:16] if len(data['datetime'][i]) > 16 else data['datetime'][i][-5:]
        if t in adx_correct:
            c = adx_correct[t]
            ok = "✅" if abs(float(adx[i]) - c) < 0.1 else "❌"
            print(f"{t:<8} {adx[i]:>10.2f} {c:>10.2f} {ok:>6}")


if __name__ == "__main__":
    main()
