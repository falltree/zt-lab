"""
因子定义模块 - 46个金融因子的纯定义
只负责金融逻辑表达，所有计算来自 core.tdx 通达信兼容层
"""
import numpy as np
import polars as pl
from numba import njit, prange
from typing import Optional, Dict, List
import os

from core.tdx import (
    tdx_sum,
    tdx_ma,
    tdx_hhv,
    tdx_llv,
    tdx_sma,
    tdx_ema,
    tdx_ref,
    tdx_cross,
    tdx_count,
    tdx_every,
    tdx_barslast
)
from core.tdx.rolling_ops import (
    _sum_tdx,
    _ma_tdx,
    _hhv_tdx,
    _llv_tdx
)
from core.tdx.stat_ops import (
    _sma_tdx,
    _ema_tdx
)
from core.tdx.reference_ops import (
    _ref_tdx,
    _barslast_tdx
)

TRADING_DAYS_WARMUP = 270
TRADING_MIN60_WARMUP = 270


@njit(cache=True, parallel=True)
def _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """主力资金流入计算 - 金融逻辑定义

    数据中 AMOUNT 单位已经是"万元"，不需要再除以 10000
    """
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
        min_oc = min(open_val, close_val)
        max_oc = max(open_val, close_val)
        buy1 = qj0 * (min_oc - low_val)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (high_val - max_oc)
        result[i] = (buy1 + buy2) - (sell1 + sell2)
    return result


@njit(cache=True, parallel=True)
def _bollinger_bands_numba(close_arr, window, std_mult):
    """布林带计算 - 金融逻辑定义"""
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
        
        var_val = sum_sq / (count - 1)
        std_val = np.sqrt(var_val)
        
        mid[i] = mean_val
        ub[i] = mean_val + std_mult * std_val
        lb[i] = mean_val - std_mult * std_val
    return mid, ub, lb


@njit(cache=True, parallel=True)
def _kdj_numba(high_arr, low_arr, close_arr, n, m1, m2):
    """KDJ指标 - 金融逻辑定义"""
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
    """CCI指标 - 金融逻辑定义"""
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
    """DMI指标 - 通达信标准 - 金融逻辑定义"""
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
    
    ref_high_arr = _ref_tdx(high_arr, 1)
    ref_low_arr = _ref_tdx(low_arr, 1)
    ref_close_arr = _ref_tdx(close_arr, 1)
    
    for i in range(1, len_arr):
        ref_high = ref_high_arr[i]
        ref_low = ref_low_arr[i]
        ref_close = ref_close_arr[i]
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
            if hd > 0 and hd > ld:
                dm_plus_sum += hd
            if ld > 0 and ld > hd:
                dm_minus_sum += ld
        
        if not valid or tr_sum == 0.0:
            continue
        
        pdi[i] = dm_plus_sum / tr_sum * 100
        mdi[i] = dm_minus_sum / tr_sum * 100
    
    dx_arr = np.zeros(len_arr)
    dx_arr[:] = np.nan
    for i in range(n, len_arr):
        if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
            pd_md = pdi[i] + mdi[i]
            if pd_md != 0.0:
                dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100
    
    adx = _ma_tdx(dx_arr, m)
    
    return pdi, mdi, adx


def _get_identifier_col(df):
    """获取标识列"""
    if 'symbol_index' in df.columns:
        return 'symbol_index'
    elif 'stock_code' in df.columns:
        return 'stock_code'
    elif 'symbol' in df.columns:
        return 'symbol'
    else:
        raise ValueError("Neither symbol_index nor stock_code nor symbol found in dataframe")


def compute_zlcc(df):
    """主力筹码因子 - 金融逻辑定义"""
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
        pl.Series('zl1', tdx_sum(dt, 22)),
        pl.Series('zl2', tdx_sum(dt, 44)),
        pl.Series('zl3', tdx_sum(dt, 66)),
        pl.Series('zl6', tdx_sum(dt, 135)),
        pl.Series('zl12', tdx_sum(dt, 250)),
    ])
    return result.select([id_col, time_col, 'zl1', 'zl2', 'zl3', 'zl6', 'zl12'])


def compute_dxqr(df):
    """动向期望因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    ref_close = tdx_ref(close_arr, 1)
    up = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
    dn = np.where(close_arr <= ref_close, np.abs(close_arr - ref_close), 0.0)
    up_sma = tdx_sma(up, 3, 1)
    dn_sma = tdx_sma(dn, 3, 1)
    indicator = np.where((up_sma + dn_sma) != 0, 100 * up_sma / (up_sma + dn_sma), 0.0)
    qd = tdx_ema(indicator, 3)
    llv_low = tdx_llv(low_arr, 27)
    hhv_high = tdx_hhv(high_arr, 27)
    denominator = hhv_high - llv_low
    var26 = np.where(denominator != 0, (close_arr - llv_low) / denominator * 100, 0.0)
    var28 = tdx_sma(var26, 3, 1)
    sd = tdx_sma(var28, 3, 1)
    zd = tdx_sma(sd, 3, 1)
    qd_ma1 = tdx_ref(qd, 1)
    jqd = np.zeros(len(qd))
    jqd[:] = np.nan
    for i in range(len(qd)):
        if not np.isnan(qd[i]) and not np.isnan(qd_ma1[i]):
            val = (qd[i] - qd_ma1[i]) / 5.0
            jqd[i] = np.arctan(val) * 57.3
    sd_ma1 = tdx_ref(sd, 1)
    jsd = np.zeros(len(sd))
    jsd[:] = np.nan
    for i in range(len(sd)):
        if not np.isnan(sd[i]) and not np.isnan(sd_ma1[i]):
            val = (sd[i] - sd_ma1[i]) / 5.0
            jsd[i] = np.arctan(val) * 57.3
    zd_ma1 = tdx_ref(zd, 1)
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
    """布林带因子 - 金融逻辑定义"""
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
    """移动平均因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    result = df.clone()
    result = result.with_columns([
        pl.Series('ma5', tdx_ma(close_arr, 5)),
        pl.Series('ma10', tdx_ma(close_arr, 10)),
        pl.Series('ma20', tdx_ma(close_arr, 20)),
        pl.Series('ma30', tdx_ma(close_arr, 30)),
        pl.Series('ma60', tdx_ma(close_arr, 60)),
        pl.Series('ma135', tdx_ma(close_arr, 135)),
    ])
    return result.select([id_col, time_col, 'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135'])


def compute_vol(df):
    """成交量因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    vol_arr = df['volume'].to_numpy()
    result = df.clone()
    result = result.with_columns([
        pl.Series('vol', vol_arr),
        pl.Series('mavol5', tdx_ma(vol_arr, 5)),
        pl.Series('mavol35', tdx_ma(vol_arr, 35)),
    ])
    return result.select([id_col, time_col, 'vol', 'mavol5', 'mavol35'])


def compute_macd(df, short=12, long=26, mid=9):
    """MACD因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    dif = tdx_ema(close_arr, short) - tdx_ema(close_arr, long)
    dea = tdx_ema(dif, mid)
    macd = (dif - dea) * 2
    result = df.clone()
    result = result.with_columns([
        pl.Series('dif', dif),
        pl.Series('dea', dea),
        pl.Series('macd', macd),
    ])
    return result.select([id_col, time_col, 'dif', 'dea', 'macd'])


def compute_mtm(df, n=12, m=6):
    """动量因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    mtm = close_arr - tdx_ref(close_arr, n)
    mtmma = tdx_ma(mtm, m)
    result = df.clone()
    result = result.with_columns([
        pl.Series('mtm', mtm),
        pl.Series('mtmma', mtmma),
    ])
    return result.select([id_col, time_col, 'mtm', 'mtmma'])


def compute_cci(df, n=14):
    """CCI因子 - 金融逻辑定义"""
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
    """DMI因子 - 金融逻辑定义"""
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
    """BRAR因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    open_arr = df['open'].to_numpy()
    close_arr = df['close'].to_numpy()
    close_ref1 = tdx_ref(close_arr, 1)
    br = np.zeros(len(close_arr))
    br[:] = np.nan
    ar = np.zeros(len(close_arr))
    ar[:] = np.nan
    for i in range(n, len(close_arr)):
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
    """CR因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    mid_arr = (high_arr + low_arr) / 2.0
    mid_ref1 = tdx_ref(mid_arr, 1)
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
    """VR容量比率因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    vol_arr = df['volume'].to_numpy()
    close_ref1 = tdx_ref(close_arr, 1)
    th = np.where(close_arr > close_ref1, vol_arr, 0.0)
    tl = np.where(close_arr < close_ref1, vol_arr, 0.0)
    tq = np.where(close_arr == close_ref1, vol_arr, 0.0)
    th_sum = tdx_sum(th, n)
    tl_sum = tdx_sum(tl, n)
    tq_sum = tdx_sum(tq, n)
    vr = np.where((tl_sum * 2 + tq_sum) != 0, (th_sum * 2 + tq_sum) / (tl_sum * 2 + tq_sum) * 100, np.nan)
    result = df.clone()
    result = result.with_columns([
        pl.Series('vr', vr),
    ])
    return result.select([id_col, time_col, 'vr'])


def compute_psy(df, n=12, m=6):
    """心理线因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    close_ref1 = tdx_ref(close_arr, 1)
    psy_count = np.where(close_arr > close_ref1, 1, 0)
    psy = tdx_sum(psy_count, n) / n * 100
    result = df.clone()
    result = result.with_columns([
        pl.Series('psy', psy),
    ])
    return result.select([id_col, time_col, 'psy'])


def compute_adtm(df, n=23, m=8):
    """开盘引导指标因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    open_arr = df['open'].to_numpy()
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    open_ref1 = tdx_ref(open_arr, 1)
    dtm = np.where(open_arr <= open_ref1, 0.0, np.maximum(high_arr - open_arr, open_arr - open_ref1))
    dbm = np.where(open_arr >= open_ref1, 0.0, np.maximum(open_arr - low_arr, open_ref1 - open_arr))
    stm = tdx_sum(dtm, n)
    sbm = tdx_sum(dbm, n)
    adtm = np.where(stm != sbm,
                   np.where(stm > sbm, (stm - sbm) / stm, (stm - sbm) / sbm),
                   0.0)
    result = df.clone()
    result = result.with_columns([
        pl.Series('adtm', adtm),
    ])
    return result.select([id_col, time_col, 'adtm'])


def compute_kdj(df, n=9, m1=3, m2=3):
    """KDJ随机因子 - 金融逻辑定义"""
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
    """RSI相对强弱因子 - 金融逻辑定义"""
    id_col = _get_identifier_col(df)
    time_col = 'datetime' if 'datetime' in df.columns else 'date'
    close_arr = df['close'].to_numpy()
    close_ref1 = tdx_ref(close_arr, 1)
    rsv1 = np.maximum(close_arr - close_ref1, 0.0)
    rsv2 = np.abs(close_arr - close_ref1)
    rsi1 = np.zeros(len(close_arr))
    rsi1[:] = np.nan
    rsi2 = np.zeros(len(close_arr))
    rsi2[:] = np.nan
    rsi3 = np.zeros(len(close_arr))
    rsi3[:] = np.nan
    for n_val, rsi_out in [(n1, rsi1), (n2, rsi2), (n3, rsi3)]:
        sma_rsv = tdx_sma(rsv1, n_val, 1)
        sma_abs = tdx_sma(rsv2, n_val, 1)
        rsi_out[:] = np.where(sma_abs != 0, sma_rsv / sma_abs * 100, 0.0)
    result = df.clone()
    result = result.with_columns([
        pl.Series('rsi1', rsi1),
        pl.Series('rsi2', rsi2),
        pl.Series('rsi3', rsi3),
    ])
    return result.select([id_col, time_col, 'rsi1', 'rsi2', 'rsi3'])


def compute_all_factors(df: pl.DataFrame, data_type: str = 'daily') -> pl.DataFrame:
    """计算所有46个因子"""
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
    """46个因子计算类"""
    
    def get_all_factor_names(self):
        return FACTOR_LIST
    
    def __init__(self):
        pass
    
    def calculate_all(self, df, finance_data=None):
        if isinstance(df, pl.DataFrame):
            pass
        elif hasattr(df, 'to_pandas'):
            df = pl.from_pandas(df)
        result = compute_all_factors(df, "daily")
        if hasattr(result, 'to_pandas'):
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
    from joblib import Parallel, delayed
    
    id_col = _get_identifier_col(df)
    df = df.sort([id_col, 'datetime' if 'datetime' in df.columns else 'date'])
    
    groups = df.group_by(id_col)
    group_dfs = [group for _, group in groups]
    
    print(f"Parallel computing factors for {len(group_dfs)} stocks using {n_jobs} workers...")
    
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(compute_factors_for_group)(group)
        for group in group_dfs
    )
    
    result = pl.concat(results, rechunk=True)
    result = result.sort([id_col, 'datetime' if 'datetime' in result.columns else 'date'])
    
    return result


def compute_factors_batch_and_save(df: pl.DataFrame, data_type: str = 'daily', batch_size: int = 500, n_jobs: int = 2, save_func=None):
    """分批计算因子并实时保存 - 内存友好版本"""
    import time
    from joblib import Parallel, delayed
    
    id_col = _get_identifier_col(df)
    df = df.sort([id_col, 'datetime' if 'datetime' in df.columns else 'date'])
    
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
        print(f"\nBatch {batch_idx + 1}/{total_batches}: Processing stocks {start_idx}-{end_idx}...")
        
        batch_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(compute_factors_for_group)(group)
            for group in batch_groups
        )
        
        batch_df = pl.concat(batch_results, rechunk=True)
        
        t1 = time.time()
        batch_time = t1 - t0
        total_time += batch_time
        
        print(f"  Batch {batch_idx + 1} done in {batch_time:.1f}s, {len(batch_df)} records")
        
        if save_func is not None:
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
            
            for (year, month), g in batch_df.group_by(['year', 'month']):
                g = g.drop(['year', 'month'])
                save_func(g, year, month)
            
            print(f"  Saved batch {batch_idx + 1} by month")
        
        del batch_results
        del batch_df
        import gc
        gc.collect()
    
    print(f"\n✅ All batches complete! Total time: {total_time:.1f}s ({total_time / 60:.1f} min)")
    return None


if __name__ == '__main__':
    print(f'Total factors: {len(FACTOR_LIST)}')
    print('Factors:', FACTOR_LIST)
