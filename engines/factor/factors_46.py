import numpy as np
import pandas as pd
import polars as pl
from numba import njit, prange
from joblib import Parallel, delayed
from typing import Optional, Dict, List
import os

TRADING_DAYS_WARMUP = 270
TRADING_MIN60_WARMUP = 270

@njit(cache=True)
def _sma_tdx(arr, n, m=1):
    """通达信标准SMA函数 - 递归公式 SMA(X,N,M)=(M*X + (N-M)*前SMA)/N"""
    out = np.empty(len(arr))
    out[:] = np.nan
    
    # 找到第一个连续n个有效值的位置
    first_valid = -1
    for i in range(n-1, len(arr)):
        valid = True
        for j in range(n):
            if np.isnan(arr[i-j]):
                valid = False
                break
        if valid:
            first_valid = i
            break
    
    if first_valid == -1:
        return out
    
    # 初始化第一个值：前n个的简单平均
    s = 0.0
    for j in range(n):
        s += arr[first_valid - j]
    out[first_valid] = s / n
    
    # 后续值用递归公式计算
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            # 当前值是NaN，继承前值
            if not np.isnan(out[i-1]):
                out[i] = out[i-1]
        elif not np.isnan(out[i-1]):
            # 递归公式
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out

@njit(cache=True)
def _ma_tdx(arr, n):
    """通达信标准MA函数 - 简单滑动平均"""
    out = np.empty(len(arr))
    out[:] = np.nan
    s = 0.0
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            s += arr[i]
            if i >= n and not np.isnan(arr[i - n]):
                s -= arr[i - n]
            if i >= n - 1:
                out[i] = s / n
    return out

@njit(cache=True)
def _ema_tdx(arr, n):
    """通达信标准EMA函数 - 指数移动平均"""
    out = np.empty(len(arr))
    out[:] = np.nan
    
    # 找到第一个有效索引
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return out
    
    a = 2.0 / (n + 1)
    out[first_valid] = arr[first_valid]
    
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            # 当前值是NaN，继承前值
            if not np.isnan(out[i-1]):
                out[i] = out[i-1]
        else:
            if np.isnan(out[i-1]):
                out[i] = arr[i]
            else:
                out[i] = a * arr[i] + (1 - a) * out[i-1]
    return out

@njit(cache=True)
def _llv_tdx(arr, n):
    """通达信标准LLV函数 - 最低值滑动窗口"""
    out = np.empty(len(arr))
    out[:] = np.nan
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        # 找到该窗口内的最小值，忽略NaN
        min_val = np.inf
        has_valid = False
        for j in range(start, i+1):
            if not np.isnan(arr[j]):
                if arr[j] < min_val:
                    min_val = arr[j]
                has_valid = True
        if has_valid:
            out[i] = min_val
    return out

@njit(cache=True)
def _hhv_tdx(arr, n):
    """通达信标准HHV函数 - 最高值滑动窗口"""
    out = np.empty(len(arr))
    out[:] = np.nan
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        # 找到该窗口内的最大值，忽略NaN
        max_val = -np.inf
        has_valid = False
        for j in range(start, i+1):
            if not np.isnan(arr[j]):
                if arr[j] > max_val:
                    max_val = arr[j]
                has_valid = True
        if has_valid:
            out[i] = max_val
    return out

@njit(cache=True)
def _ref_tdx(arr, n):
    """N日前的值"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n, len(arr)):
        result[i] = arr[i - n]
    return result

@njit(cache=True, parallel=True)
def _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """主力净流入"""
    n = len(close_arr)
    result = np.zeros(n)
    result[:] = 0.0
    for i in prange(n):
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
        buy1 = qj0 * (min(open_val, close_val) - low_val)
        buy2 = qj0 * (jj - min(close_val, open_val))
        sell1 = qj0 * (max(close_val, open_val) - jj)
        sell2 = qj0 * (high_val - max(open_val, close_val))
        result[i] = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
    return result

@njit(cache=True)
def _sum_tdx(arr, n):
    """求和"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n - 1, len(arr)):
        sum_val = 0.0
        count = 0
        for j in range(n):
            val = arr[i - n + 1 + j]
            if not np.isnan(val):
                sum_val += val
                count += 1
        if count == n:
            result[i] = sum_val
    return result

@njit(cache=True, parallel=True)
def _bollinger_bands_numba(close_arr, window, std_mult):
    """布林带"""
    n = len(close_arr)
    mid = np.zeros(n)
    ub = np.zeros(n)
    lb = np.zeros(n)
    mid[:] = np.nan
    ub[:] = np.nan
    lb[:] = np.nan
    for i in prange(window - 1, n):
        sum_val = 0.0
        count = 0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                sum_val += val
                count += 1
        if count < window:
            continue
        mean_val = sum_val / count
        
        sum_sq = 0.0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                diff = val - mean_val
                sum_sq += diff * diff
        
        # 使用 ddof=1，和 Pandas rolling.std() 一致
        var_val = sum_sq / (count - 1)  # 这里是关键修正
        std_val = np.sqrt(var_val)
        
        mid[i] = mean_val
        ub[i] = mean_val + std_mult * std_val
        lb[i] = mean_val - std_mult * std_val
    return mid, ub, lb

@njit(cache=True, parallel=True)
def _kdj_numba(high_arr, low_arr, close_arr, n, m1, m2):
    """KDJ指标"""
    llt = _llv_tdx(low_arr, n)
    hht = _hhv_tdx(high_arr, n)
    len_arr = len(close_arr)
    rsv = np.zeros(len_arr)
    rsv[:] = np.nan
    for i in prange(len_arr):
        llv_val = llt[i]
        hhv_val = hht[i]
        if np.isnan(llv_val) or np.isnan(hhv_val) or hhv_val == llv_val:
            continue
        rsv[i] = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
    k = _sma_tdx(rsv, m1, 1)
    d = _sma_tdx(k, m2, 1)
    j = 3 * k - 2 * d
    return k, d, j

@njit(cache=True)
def _cci_tdx(high_arr, low_arr, close_arr, n):
    """CCI指标"""
    result = np.zeros(len(close_arr))
    result[:] = np.nan
    for i in range(n - 1, len(close_arr)):
        h = high_arr[i]
        l = low_arr[i]
        c = close_arr[i]
        if np.isnan(h) or np.isnan(l) or np.isnan(c):
            continue
        typ = (h + l + c) / 3.0
        sum_val = 0.0
        count = 0
        valid = True
        for j in range(n):
            idx = i - n + 1 + j
            wh = high_arr[idx]
            wl = low_arr[idx]
            wc = close_arr[idx]
            if np.isnan(wh) or np.isnan(wl) or np.isnan(wc):
                valid = False
                break
            sum_val += (wh + wl + wc) / 3.0
            count += 1
        if not valid or count < n:
            continue
        ma = sum_val / count
        adev_sum = 0.0
        for j in range(n):
            idx = i - n + 1 + j
            wh = high_arr[idx]
            wl = low_arr[idx]
            wc = close_arr[idx]
            adev_sum += abs((wh + wl + wc) / 3.0 - ma)
        adev = adev_sum / n
        if adev != 0:
            result[i] = (typ - ma) * 1000 / (15 * adev)
    return result

@njit(cache=True, parallel=True)
def _dmi_tdx(high_arr, low_arr, close_arr, n, m=6):
    """DMI指标 - 通达信标准"""
    len_arr = len(close_arr)
    pdi = np.zeros(len_arr)
    pdi[:] = np.nan
    mdi = np.zeros(len_arr)
    mdi[:] = np.nan
    adx = np.zeros(len_arr)
    adx[:] = np.nan
    
    tr_arr = np.zeros(len_arr)
    tr_arr[:] = np.nan
    hd_arr = np.zeros(len_arr)
    hd_arr[:] = np.nan
    ld_arr = np.zeros(len_arr)
    ld_arr[:] = np.nan
    
    for i in range(1, len_arr):
        ref_high = high_arr[i-1]
        ref_low = low_arr[i-1]
        ref_close = close_arr[i-1]
        if np.isnan(ref_high) or np.isnan(ref_low) or np.isnan(ref_close):
            continue
        tr1 = high_arr[i] - low_arr[i]
        tr2 = abs(high_arr[i] - ref_close)
        tr3 = abs(low_arr[i] - ref_close)
        tr_arr[i] = max(tr1, max(tr2, tr3))
        
        hd = high_arr[i] - ref_high
        ld = ref_low - low_arr[i]
        hd_arr[i] = hd
        ld_arr[i] = ld
    
    for i in range(n, len_arr):
        tr_sum = 0.0
        dm_plus_sum = 0.0
        dm_minus_sum = 0.0
        valid = True
        
        for j in range(n):
            idx = i - n + 1 + j
            if np.isnan(tr_arr[idx]) or np.isnan(hd_arr[idx]) or np.isnan(ld_arr[idx]):
                valid = False
                break
            tr_sum += tr_arr[idx]
            hd = hd_arr[idx]
            ld = ld_arr[idx]
            # DMP: IF(HD>0 AND HD>LD,HD,0)
            if hd > 0 and hd > ld:
                dm_plus_sum += hd
            # DMM: IF(LD>0 AND LD>HD,LD,0)
            if ld > 0 and ld > hd:
                dm_minus_sum += ld
        
        if not valid or tr_sum == 0.0:
            continue
        
        pdi[i] = dm_plus_sum / tr_sum * 100
        mdi[i] = dm_minus_sum / tr_sum * 100
    
    # 计算ADX
    dx_arr = np.zeros(len_arr)
    dx_arr[:] = np.nan
    for i in range(n, len_arr):
        if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
            pd_md = pdi[i] + mdi[i]
            if pd_md != 0.0:
                dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100
    
    # ADX是DX的简单滑动平均MA，周期m=6
    adx = _ma_tdx(dx_arr, m)
    
    return pdi, mdi, adx

def _get_identifier_col(df):
    """获取标识列：优先symbol_index，否则stock_code，否则symbol"""
    if 'symbol_index' in df.columns:
        return 'symbol_index'
    elif 'stock_code' in df.columns:
        return 'stock_code'
    elif 'symbol' in df.columns:
        return 'symbol'
    else:
        raise ValueError("Neither symbol_index nor stock_code nor symbol found in dataframe")

def compute_zlcc(df):
    """主力筹码"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
    result = df.clone()
    result = result.with_columns([
        pl.Series('dt', dt),
        pl.Series('zl1', _sum_tdx(dt, 22)),
        pl.Series('zl2', _sum_tdx(dt, 44)),
        pl.Series('zl3', _sum_tdx(dt, 66)),
        pl.Series('zl6', _sum_tdx(dt, 135)),
        pl.Series('zl12', _sum_tdx(dt, 250)),
    ])
    return result.select([id_col, time_col, 'zl1', 'zl2', 'zl3', 'zl6', 'zl12'])

def compute_dxqr(df):
    """动向期望"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    ref_close = _ref_tdx(close_arr, 1)
    up = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
    dn = np.where(close_arr <= ref_close, np.abs(close_arr - ref_close), 0.0)
    up_sma = _sma_tdx(up, 3, 1)
    dn_sma = _sma_tdx(dn, 3, 1)
    indicator = np.where((up_sma + dn_sma) != 0, 100 * up_sma / (up_sma + dn_sma), 0.0)
    qd = _ema_tdx(indicator, 3)
    # VAR26: (CLOSE-LLV(LOW,27))/(HHV(HIGH,27)-LLV(LOW,27))*100
    llv_low = _llv_tdx(low_arr, 27)
    hhv_high = _hhv_tdx(high_arr, 27)
    denominator = hhv_high - llv_low
    var26 = np.where(denominator != 0, (close_arr - llv_low) / denominator * 100, 0.0)
    var28 = _sma_tdx(var26, 3, 1)
    sd = _sma_tdx(var28, 3, 1)
    zd = _sma_tdx(sd, 3, 1)
    # JQD:ATAN((QD - REF(QD,1))/5)*57.3;
    qd_ma1 = _ref_tdx(qd, 1)
    jqd = np.zeros(len(qd))
    jqd[:] = np.nan
    for i in range(len(qd)):
        if not np.isnan(qd[i]) and not np.isnan(qd_ma1[i]):
            val = (qd[i] - qd_ma1[i]) / 5.0
            jqd[i] = np.arctan(val) * 57.3
    # JSD:ATAN((SD - REF(SD,1))/5)*57.3;
    sd_ma1 = _ref_tdx(sd, 1)
    jsd = np.zeros(len(sd))
    jsd[:] = np.nan
    for i in range(len(sd)):
        if not np.isnan(sd[i]) and not np.isnan(sd_ma1[i]):
            val = (sd[i] - sd_ma1[i]) / 5.0
            jsd[i] = np.arctan(val) * 57.3
    # JZD:ATAN((ZD - REF(ZD,1))/5)*57.3;
    zd_ma1 = _ref_tdx(zd, 1)
    jzd = np.zeros(len(zd))
    jzd[:] = np.nan
    for i in range(len(zd)):
        if not np.isnan(zd[i]) and not np.isnan(zd_ma1[i]):
            val = (zd[i] - zd_ma1[i]) / 5.0
            jzd[i] = np.arctan(val) * 57.3
    result = df.clone()
    result = result.with_columns([
        pl.Series('qd', qd),
        pl.Series('sd', sd),
        pl.Series('zd', zd),
        pl.Series('jqd', jqd),
        pl.Series('jsd', jsd),
        pl.Series('jzd', jzd),
    ])
    return result.select([id_col, time_col, 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd'])

def compute_bollinger(df, window=20, std_mult=2):
    """布林带"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    mid, ub, lb = _bollinger_bands_numba(close_arr, window, std_mult)
    bb = np.where((ub - lb) != 0, (close_arr - lb) / (ub - lb), np.nan)
    band_width = np.where(mid != 0, (ub - lb) / mid * 100, np.nan)
    result = df.clone()
    result = result.with_columns([
        pl.Series('mb', mid),
        pl.Series('ub', ub),
        pl.Series('lb', lb),
        pl.Series('bb', bb),
        pl.Series('band_width', band_width),
    ])
    return result.select([id_col, time_col, 'mb', 'ub', 'lb', 'bb', 'band_width'])

def compute_ma(df):
    """移动平均线 - 使用简单滑动平均（因为之前这个是完全一致的，ma5=3.82）"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    result = df.clone()
    result = result.with_columns([
        pl.Series('ma5', _ma_tdx(close_arr, 5)),
        pl.Series('ma10', _ma_tdx(close_arr, 10)),
        pl.Series('ma20', _ma_tdx(close_arr, 20)),
        pl.Series('ma30', _ma_tdx(close_arr, 30)),
        pl.Series('ma60', _ma_tdx(close_arr, 60)),
        pl.Series('ma135', _ma_tdx(close_arr, 135)),
    ])
    return result.select([id_col, time_col, 'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135'])

def compute_vol(df):
    """成交量"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    vol_arr = df['volume'].to_numpy()
    result = df.clone()
    result = result.with_columns([
        pl.Series('vol', vol_arr),
        pl.Series('mavol5', _ma_tdx(vol_arr, 5)),
        pl.Series('mavol35', _ma_tdx(vol_arr, 35)),
    ])
    return result.select([id_col, time_col, 'vol', 'mavol5', 'mavol35'])

def compute_macd(df, short=12, long=26, mid=9):
    """MACD"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    dif = _ema_tdx(close_arr, short) - _ema_tdx(close_arr, long)
    dea = _ema_tdx(dif, mid)
    macd = (dif - dea) * 2
    result = df.clone()
    result = result.with_columns([
        pl.Series('dif', dif),
        pl.Series('dea', dea),
        pl.Series('macd', macd),
    ])
    return result.select([id_col, time_col, 'dif', 'dea', 'macd'])

def compute_mtm(df, n=12, m=6):
    """动量指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    mtm = close_arr - _ref_tdx(close_arr, n)
    mtmma = _ma_tdx(mtm, m)
    result = df.clone()
    result = result.with_columns([
        pl.Series('mtm', mtm),
        pl.Series('mtmma', mtmma),
    ])
    return result.select([id_col, time_col, 'mtm', 'mtmma'])

def compute_cci(df, n=14):
    """CCI指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    cci = _cci_tdx(high_arr, low_arr, close_arr, n)
    result = df.clone()
    result = result.with_columns([pl.Series('cci', cci)])
    return result.select([id_col, time_col, 'cci'])

def compute_dmi(df, n=14, m=6):
    """DMI指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    pdi, mdi, adx = _dmi_tdx(high_arr, low_arr, close_arr, n, m)
    result = df.clone()
    result = result.with_columns([
        pl.Series('pdi', pdi),
        pl.Series('mdi', mdi),
        pl.Series('adx', adx),
    ])
    return result.select([id_col, time_col, 'pdi', 'mdi', 'adx'])

def compute_brar(df, n=26):
    """BRAR指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    open_arr = df['open'].to_numpy()
    close_arr = df['close'].to_numpy()
    close_ref1 = _ref_tdx(close_arr, 1)
    br = np.zeros(len(close_arr))
    br[:] = np.nan
    ar = np.zeros(len(close_arr))
    ar[:] = np.nan
    for i in range(n, len(close_arr)):
        # BR:SUM(MAX(0,HIGH-REF(CLOSE,1)),N)/SUM(MAX(0,REF(CLOSE,1)-LOW),N)*100;
        # AR:SUM(HIGH-OPEN,N)/SUM(OPEN-LOW,N)*100;
        br_sum = 0.0
        ar_sum = 0.0
        br_denom = 0.0
        ar_denom = 0.0
        valid = True
        for j in range(n):
            idx = i - n + 1 + j
            if idx > 0:
                ref_val = close_ref1[idx]
                if np.isnan(ref_val):
                    valid = False
                    break
                br_sum += max(0, high_arr[idx] - ref_val)
                ar_sum += (high_arr[idx] - open_arr[idx])
                br_denom += max(0, ref_val - low_arr[idx])
                ar_denom += (open_arr[idx] - low_arr[idx])
        if not valid:
            continue
        if br_denom != 0:
            br[i] = br_sum / br_denom * 100
        if ar_denom != 0:
            ar[i] = ar_sum / ar_denom * 100
    result = df.clone()
    result = result.with_columns([
        pl.Series('br', br),
        pl.Series('ar', ar),
    ])
    return result.select([id_col, time_col, 'br', 'ar'])

def compute_cr(df, n=26, m1=10, m2=20, m3=40, m4=62):
    """CR指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    mid_arr = (high_arr + low_arr) / 2.0
    mid_ref1 = _ref_tdx(mid_arr, 1)
    cr = np.zeros(len(high_arr))
    cr[:] = np.nan
    for i in range(n, len(high_arr)):
        cr_sum_high = 0.0
        cr_sum_low = 0.0
        valid = True
        for j in range(n):
            idx = i - n + 1 + j
            if idx > 0:
                ref_mid = mid_ref1[idx]
                if np.isnan(ref_mid):
                    valid = False
                    break
                cr_sum_high += max(0, high_arr[idx] - ref_mid)
                cr_sum_low += max(0, ref_mid - low_arr[idx])
        if not valid:
            continue
        if cr_sum_low != 0:
            cr[i] = cr_sum_high / cr_sum_low * 100
    result = df.clone()
    result = result.with_columns([pl.Series('cr', cr)])
    return result.select([id_col, time_col, 'cr'])

def compute_vr(df, n=26, m=10):
    """VR容量比率"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    vol_arr = df['volume'].to_numpy()
    close_ref1 = _ref_tdx(close_arr, 1)
    th = np.where(close_arr > close_ref1, vol_arr, 0.0)
    tl = np.where(close_arr < close_ref1, vol_arr, 0.0)
    tq = np.where(close_arr == close_ref1, vol_arr, 0.0)
    th_sum = _sum_tdx(th, n)
    tl_sum = _sum_tdx(tl, n)
    tq_sum = _sum_tdx(tq, n)
    vr = np.where((tl_sum * 2 + tq_sum) != 0, (th_sum * 2 + tq_sum) / (tl_sum * 2 + tq_sum) * 100, np.nan)
    result = df.clone()
    result = result.with_columns([
        pl.Series('vr', vr),
    ])
    return result.select([id_col, time_col, 'vr'])

def compute_psy(df, n=12, m=6):
    """心理线"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    close_ref1 = _ref_tdx(close_arr, 1)
    psy_count = np.where(close_arr > close_ref1, 1, 0)
    psy = _sum_tdx(psy_count, n) / n * 100
    result = df.clone()
    result = result.with_columns([
        pl.Series('psy', psy),
    ])
    return result.select([id_col, time_col, 'psy'])

def compute_adtm(df, n=23, m=8):
    """开盘引导指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    open_arr = df['open'].to_numpy()
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    open_ref1 = _ref_tdx(open_arr, 1)
    dtm = np.where(open_arr <= open_ref1, 0.0, np.maximum(high_arr - open_arr, open_arr - open_ref1))
    dbm = np.where(open_arr >= open_ref1, 0.0, np.maximum(open_arr - low_arr, open_ref1 - open_arr))
    stm = _sum_tdx(dtm, n)
    sbm = _sum_tdx(dbm, n)
    adtm = np.where(stm != sbm,
                   np.where(stm > sbm, (stm - sbm) / stm, (stm - sbm) / sbm),
                   0.0)
    result = df.clone()
    result = result.with_columns([
        pl.Series('adtm', adtm),
    ])
    return result.select([id_col, time_col, 'adtm'])

def compute_kdj(df, n=9, m1=3, m2=3):
    """KDJ随机指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    k, d, j = _kdj_numba(high_arr, low_arr, close_arr, n, m1, m2)
    result = df.clone()
    result = result.with_columns([
        pl.Series('k', k),
        pl.Series('d', d),
        pl.Series('j', j),
    ])
    return result.select([id_col, time_col, 'k', 'd', 'j'])

def compute_rsi(df, n1=6, n2=12, n3=24):
    """RSI相对强弱指标"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    close_ref1 = _ref_tdx(close_arr, 1)
    rsv1 = np.maximum(close_arr - close_ref1, 0.0)
    rsv2 = np.abs(close_arr - close_ref1)
    rsi1 = np.zeros(len(close_arr))
    rsi1[:] = np.nan
    rsi2 = np.zeros(len(close_arr))
    rsi2[:] = np.nan
    rsi3 = np.zeros(len(close_arr))
    rsi3[:] = np.nan
    for n_val, rsi_out in [(n1, rsi1), (n2, rsi2), (n3, rsi3)]:
        sma_rsv = _sma_tdx(rsv1, n_val, 1)
        sma_abs = _sma_tdx(rsv2, n_val, 1)
        rsi_out[:] = np.where(sma_abs != 0, sma_rsv / sma_abs * 100, 0.0)
    result = df.clone()
    result = result.with_columns([
        pl.Series('rsi1', rsi1),
        pl.Series('rsi2', rsi2),
        pl.Series('rsi3', rsi3),
    ])
    return result.select([id_col, time_col, 'rsi1', 'rsi2', 'rsi3'])

def compute_all_factors(df: pl.DataFrame, data_type: str = 'daily') -> pl.DataFrame:
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    df = df.sort([id_col, time_col])
    factor_dfs = []
    try:
        factor_dfs.append(compute_zlcc(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_dxqr(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_bollinger(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_ma(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_vol(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_macd(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_mtm(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_cci(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_dmi(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_brar(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_cr(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_vr(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_psy(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_adtm(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_kdj(df))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_rsi(df))
    except Exception:
        pass
    if not factor_dfs:
        return df
    result = df
    for factor_df in factor_dfs:
        join_cols = [id_col, time_col]
        result = result.join(factor_df, on=join_cols, how='left')
    return result

class Factors46:
    def get_all_factor_names(self):
        return FACTOR_LIST

    def __init__(self):
        pass

    def calculate_all(self, df, finance_data=None):
        if isinstance(df, pd.DataFrame):
            df = pl.from_pandas(df)
        result = compute_all_factors(df, "daily")
        if isinstance(result, pl.DataFrame):
            return result.to_pandas()
        return result

FACTOR_LIST = [
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    'mb', 'ub', 'lb', 'bb', 'band_width',
    'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
    'vol', 'mavol5', 'mavol35',
    'dif', 'dea', 'macd',
    'mtm', 'mtmma',
    'cci',
    'pdi', 'mdi', 'adx',
    'br', 'ar',
    'cr',
    'vr',
    'psy',
    'adtm',
    'k', 'd', 'j',
    'rsi1', 'rsi2', 'rsi3',
]

def compute_factors_for_group(df_group):
    """为单个股票分组计算所有因子"""
    factor_dfs = []
    try:
        factor_dfs.append(compute_zlcc(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_dxqr(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_bollinger(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_ma(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_vol(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_macd(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_mtm(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_cci(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_dmi(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_brar(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_cr(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_vr(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_psy(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_adtm(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_kdj(df_group))
    except Exception:
        pass
    try:
        factor_dfs.append(compute_rsi(df_group))
    except Exception:
        pass
    
    if not factor_dfs:
        return df_group
    
    result = df_group
    id_col = _get_identifier_col(result)
    time_col = 'datetime' if 'datetime' in result.columns else 'date'
    for factor_df in factor_dfs:
        join_cols = [id_col, time_col]
        result = result.join(factor_df, on=join_cols, how='left')
    return result

def compute_all_factors_parallel(df: pl.DataFrame, data_type: str = 'daily', n_jobs: int = 8) -> pl.DataFrame:
    """并行版本的因子计算 - 按股票分组并行计算"""
    id_col = _get_identifier_col(df)
    df = df.sort([id_col, 'datetime' if 'datetime' in df.columns else 'date'])
    
    # 按股票分组
    groups = df.group_by(id_col)
    group_dfs = [group for _, group in groups]
    
    print(f"Parallel computing factors for {len(group_dfs)} stocks using {n_jobs} workers...")
    
    # 并行计算
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(compute_factors_for_group)(group)
        for group in group_dfs
    )
    
    # 合并结果
    result = pl.concat(results, rechunk=True)
    result = result.sort([id_col, 'datetime' if 'datetime' in result.columns else 'date'])
    
    return result

def compute_factors_batch_and_save(df: pl.DataFrame, data_type: str = 'daily', batch_size: int = 500, n_jobs: int = 2, save_func=None):
    """分批计算因子并实时保存 - 内存友好版本
    
    Args:
        df: 输入数据
        data_type: 数据类型
        batch_size: 每批处理的股票数
        n_jobs: 并行worker数
        save_func: 保存函数，接收(df, year, month)参数
    """
    import time
    id_col = _get_identifier_col(df)
    df = df.sort([id_col, 'datetime' if 'datetime' in df.columns else 'date'])
    
    # 按股票分组
    groups = list(df.group_by(id_col))
    total_stocks = len(groups)
    total_batches = (total_stocks + batch_size - 1) // batch_size
    
    print(f"Processing {total_stocks} stocks in {total_batches} batches (batch_size={batch_size})")
    
    all_results = []
    total_time = 0
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_stocks)
        batch_groups = [groups[i][1] for i in range(start_idx, end_idx)]
        
        t0 = time.time()
        print(f"\nBatch {batch_idx+1}/{total_batches}: Processing stocks {start_idx}-{end_idx}...")
        
        # 并行计算这一批
        batch_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(compute_factors_for_group)(group)
            for group in batch_groups
        )
        
        # 合并这一批的结果
        batch_df = pl.concat(batch_results, rechunk=True)
        
        t1 = time.time()
        batch_time = t1 - t0
        total_time += batch_time
        
        print(f"  Batch {batch_idx+1} done in {batch_time:.1f}s, {len(batch_df)} records")
        
        # 如果有保存函数，立即保存
        if save_func is not None:
            # 按年月分组保存
            if 'datetime' in batch_df.columns:
                time_col = 'datetime'
            else:
                time_col = 'date'
            
            dates = batch_df[time_col].to_list()
            years = [d.year if hasattr(d, 'year') else d.year() for d in dates]
            months = [d.month if hasattr(d, 'month') else d.month() for d in dates]
            batch_df = batch_df.with_columns([
                pl.Series("year", years),
                pl.Series("month", months)
            ])
            
            # 按年月保存
            for (year, month), g in batch_df.group_by(['year', 'month']):
                g = g.drop(['year', 'month'])
                save_func(g, year, month)
            
            print(f"  Saved batch {batch_idx+1} by month")
        
        # 主动释放内存
        del batch_results
        del batch_df
        import gc
        gc.collect()
    
    print(f"\n✅ All batches complete! Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    return None  # 不返回大结果，直接保存

if __name__ == '__main__':
    print(f'Total factors: {len(FACTOR_LIST)}')
    print('Factors:', FACTOR_LIST)
