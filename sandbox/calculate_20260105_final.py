"""计算600036在2026-01-05的所有因子 - 最终修复版"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from core.path_guard import PathGuard

class FactorDebugEngine:
    """因子调试引擎 - 最终修复版"""

    def __init__(self):
        pass

    def load_single_stock_with_history(self, symbol, end_date):
        from core.path_guard import PathGuard

        raw_path = PathGuard.get_raw_path("daily")

        all_dfs = []
        for year in range(2014, 2027):
            for month in range(1, 13):
                data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
                if data_file.exists():
                    df = pl.read_parquet(data_file)
                    df = df.filter(pl.col("symbol") == symbol)
                    if len(df) > 0:
                        all_dfs.append(df)

        if not all_dfs:
            raise ValueError(f"No data found for symbol: {symbol}")

        df = pl.concat(all_dfs, rechunk=True)
        df = df.sort("date")
        
        df = df.unique(subset=["date"], keep="last")
        
        return df

    def _tdx_sma(self, arr, n, m=1):
        """通达信SMA函数"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        first_valid = -1
        for i in range(len(arr)):
            if not np.isnan(arr[i]):
                first_valid = i
                break
        
        if first_valid == -1:
            return result
        
        result[first_valid] = arr[first_valid]
        
        for i in range(first_valid + 1, len(arr)):
            if np.isnan(arr[i]):
                result[i] = result[i-1]
            else:
                result[i] = (m * arr[i] + (n - m) * result[i-1]) / n
        
        return result

    def _tdx_ema(self, arr, n):
        """通达信EMA函数"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        first_valid = -1
        for i in range(len(arr)):
            if not np.isnan(arr[i]):
                first_valid = i
                break
        
        if first_valid == -1:
            return result
        
        alpha = 2.0 / (n + 1)
        result[first_valid] = arr[first_valid]
        
        for i in range(first_valid + 1, len(arr)):
            if np.isnan(arr[i]):
                result[i] = result[i-1]
            else:
                result[i] = alpha * arr[i] + (1 - alpha) * result[i-1]
        
        return result

    def _tdx_sum(self, arr, n):
        """通达信SUM函数"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        for i in range(len(arr)):
            if i < n - 1:
                s = 0.0
                for j in range(i + 1):
                    if not np.isnan(arr[j]):
                        s += arr[j]
                result[i] = s
            else:
                s = 0.0
                for j in range(n):
                    val = arr[i - n + 1 + j]
                    if not np.isnan(val):
                        s += val
                result[i] = s
        
        return result

    def _tdx_llv(self, arr, n):
        """通达信LLV函数"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        for i in range(len(arr)):
            start = max(0, i - n + 1)
            min_val = np.inf
            has_valid = False
            for j in range(start, i + 1):
                if not np.isnan(arr[j]):
                    if arr[j] < min_val:
                        min_val = arr[j]
                    has_valid = True
            if has_valid:
                result[i] = min_val
        
        return result

    def _tdx_hhv(self, arr, n):
        """通达信HHV函数"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        for i in range(len(arr)):
            start = max(0, i - n + 1)
            max_val = -np.inf
            has_valid = False
            for j in range(start, i + 1):
                if not np.isnan(arr[j]):
                    if arr[j] > max_val:
                        max_val = arr[j]
                    has_valid = True
            if has_valid:
                result[i] = max_val
        
        return result

    def _tdx_ma(self, arr, n):
        """通达信MA函数 - 简单移动平均"""
        result = np.empty(len(arr))
        result[:] = np.nan
        
        for i in range(len(arr)):
            if i < n - 1:
                s = 0.0
                count = 0
                for j in range(i + 1):
                    if not np.isnan(arr[j]):
                        s += arr[j]
                        count += 1
                if count > 0:
                    result[i] = s / count
            else:
                s = 0.0
                for j in range(n):
                    val = arr[i - n + 1 + j]
                    if not np.isnan(val):
                        s += val
                result[i] = s / n
        
        return result

    def _compute_rsi(self, df):
        """RSI因子"""
        close_arr = df["close"].to_numpy()
        ref_close = np.roll(close_arr, 1)
        ref_close[0] = np.nan
        
        delta = close_arr - ref_close
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        
        avg_gain6 = self._tdx_sma(gain, 6, 1)
        avg_loss6 = self._tdx_sma(loss, 6, 1)
        avg_gain12 = self._tdx_sma(gain, 12, 1)
        avg_loss12 = self._tdx_sma(loss, 12, 1)
        avg_gain24 = self._tdx_sma(gain, 24, 1)
        avg_loss24 = self._tdx_sma(loss, 24, 1)
        
        rsi1 = 100 * avg_gain6 / (avg_gain6 + avg_loss6 + 1e-10)
        rsi2 = 100 * avg_gain12 / (avg_gain12 + avg_loss12 + 1e-10)
        rsi3 = 100 * avg_gain24 / (avg_gain24 + avg_loss24 + 1e-10)
        
        return df.with_columns([
            pl.Series("rsi1", rsi1),
            pl.Series("rsi2", rsi2),
            pl.Series("rsi3", rsi3),
        ])

    def _compute_macd(self, df):
        """MACD因子"""
        close_arr = df["close"].to_numpy()
        
        ema12 = self._tdx_ema(close_arr, 12)
        ema26 = self._tdx_ema(close_arr, 26)
        dif = ema12 - ema26
        dea = self._tdx_ema(dif, 9)
        macd = (dif - dea) * 2
        
        return df.with_columns([
            pl.Series("dif", dif),
            pl.Series("dea", dea),
            pl.Series("macd", macd),
        ])

    def _compute_kdj(self, df):
        """KDJ因子"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        close_arr = df["close"].to_numpy()
        
        llt = self._tdx_llv(low_arr, 9)
        hht = self._tdx_hhv(high_arr, 9)
        
        rsv = 100 * (close_arr - llt) / (hht - llt + 1e-10)
        k = self._tdx_sma(rsv, 3, 1)
        d = self._tdx_sma(k, 3, 1)
        j = 3 * k - 2 * d
        
        return df.with_columns([
            pl.Series("k", k),
            pl.Series("d", d),
            pl.Series("j", j),
        ])

    def _compute_dmi(self, df):
        """DMI因子 - ADX用MA"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        close_arr = df["close"].to_numpy()
        
        ref_high = np.roll(high_arr, 1)
        ref_low = np.roll(low_arr, 1)
        ref_close = np.roll(close_arr, 1)
        
        hd = high_arr - ref_high
        ld = ref_low - low_arr
        
        tr1 = high_arr - low_arr
        tr2 = np.abs(high_arr - ref_close)
        tr3 = np.abs(low_arr - ref_close)
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        
        dm_plus = np.where((hd > 0) & (hd > ld), hd, 0.0)
        dm_minus = np.where((ld > 0) & (ld > hd), ld, 0.0)
        
        tr_sum = self._tdx_sum(tr, 14)
        dmp_sum = self._tdx_sum(dm_plus, 14)
        dmm_sum = self._tdx_sum(dm_minus, 14)
        
        pdi = 100 * dmp_sum / (tr_sum + 1e-10)
        mdi = 100 * dmm_sum / (tr_sum + 1e-10)
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi + 1e-10)
        
        # ADX用MA
        adx = self._tdx_ma(dx, 6)
        
        return df.with_columns([
            pl.Series("pdi", pdi),
            pl.Series("mdi", mdi),
            pl.Series("adx", adx),
        ])

    def _compute_cci(self, df):
        """CCI因子"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        close_arr = df["close"].to_numpy()
        
        typ = (high_arr + low_arr + close_arr) / 3
        
        n = 14
        ma = np.empty(len(typ))
        ma[:] = np.nan
        avedev = np.empty(len(typ))
        avedev[:] = np.nan
        
        for i in range(n - 1, len(typ)):
            window = typ[i - n + 1:i + 1]
            ma[i] = np.mean(window)
            avedev[i] = np.mean(np.abs(window - ma[i]))
        
        cci = (typ - ma) / (0.015 * avedev)
        
        return df.with_columns([pl.Series("cci", cci)])

    def _compute_zlcc(self, df):
        """ZLCC主力筹码因子"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        close_arr = df["close"].to_numpy()
        open_arr = df["open"].to_numpy()
        amount_arr = df["amount"].to_numpy()
        
        jj = (high_arr + low_arr + close_arr) / 3
        spread = np.where(high_arr == low_arr, 4.0, high_arr - low_arr)
        qj0 = amount_arr / spread
        min_oc = np.minimum(open_arr, close_arr)
        max_oc = np.maximum(open_arr, close_arr)
        
        buy1 = qj0 * (min_oc - low_arr)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (high_arr - max_oc)
        
        dt = (buy1 + buy2 - sell1 - sell2) / 10000
        
        zl1 = self._tdx_sum(dt, 22)
        zl2 = self._tdx_sum(dt, 44)
        zl3 = self._tdx_sum(dt, 66)
        zl6 = self._tdx_sum(dt, 135)
        zl12 = self._tdx_sum(dt, 250)
        
        return df.with_columns([
            pl.Series("zl1", zl1),
            pl.Series("zl2", zl2),
            pl.Series("zl3", zl3),
            pl.Series("zl6", zl6),
            pl.Series("zl12", zl12),
        ])

    def _compute_bollinger(self, df):
        """布林带因子"""
        close_arr = df["close"].to_numpy()
        
        n = 20
        mb = np.empty(len(close_arr))
        mb[:] = np.nan
        std = np.empty(len(close_arr))
        std[:] = np.nan
        
        for i in range(n - 1, len(close_arr)):
            window = close_arr[i - n + 1:i + 1]
            mb[i] = np.mean(window)
            std[i] = np.std(window, ddof=1)
        
        ub = mb + 2 * std
        lb = mb - 2 * std
        bb = (close_arr - lb) / (ub - lb + 1e-10)
        band_width = 100 * (ub - lb) / (mb + 1e-10)
        
        return df.with_columns([
            pl.Series("mb", mb),
            pl.Series("ub", ub),
            pl.Series("lb", lb),
            pl.Series("bb", bb),
            pl.Series("band_width", band_width),
        ])

    def _compute_ma(self, df):
        """MA移动平均因子"""
        close_arr = df["close"].to_numpy()
        
        n = len(close_arr)
        
        ma5 = np.empty(n)
        ma5[:] = np.nan
        ma10 = np.empty(n)
        ma10[:] = np.nan
        ma20 = np.empty(n)
        ma20[:] = np.nan
        ma30 = np.empty(n)
        ma30[:] = np.nan
        ma60 = np.empty(n)
        ma60[:] = np.nan
        ma135 = np.empty(n)
        ma135[:] = np.nan
        
        for i in range(n):
            if i >= 4:
                ma5[i] = np.mean(close_arr[i - 4:i + 1])
            elif i >= 0:
                ma5[i] = np.mean(close_arr[:i + 1])
            
            if i >= 9:
                ma10[i] = np.mean(close_arr[i - 9:i + 1])
            elif i >= 0:
                ma10[i] = np.mean(close_arr[:i + 1])
            
            if i >= 19:
                ma20[i] = np.mean(close_arr[i - 19:i + 1])
            elif i >= 0:
                ma20[i] = np.mean(close_arr[:i + 1])
            
            if i >= 29:
                ma30[i] = np.mean(close_arr[i - 29:i + 1])
            elif i >= 0:
                ma30[i] = np.mean(close_arr[:i + 1])
            
            if i >= 59:
                ma60[i] = np.mean(close_arr[i - 59:i + 1])
            elif i >= 0:
                ma60[i] = np.mean(close_arr[:i + 1])
            
            if i >= 134:
                ma135[i] = np.mean(close_arr[i - 134:i + 1])
            elif i >= 0:
                ma135[i] = np.mean(close_arr[:i + 1])
        
        return df.with_columns([
            pl.Series("ma5", ma5),
            pl.Series("ma10", ma10),
            pl.Series("ma20", ma20),
            pl.Series("ma30", ma30),
            pl.Series("ma60", ma60),
            pl.Series("ma135", ma135),
        ])

    def _compute_vol(self, df):
        """成交量因子"""
        vol_arr = df["volume"].to_numpy()
        
        mavol5 = self._tdx_sum(vol_arr, 5) / 5
        mavol35 = self._tdx_sum(vol_arr, 35) / 35
        
        return df.with_columns([
            pl.Series("vol", vol_arr),
            pl.Series("mavol5", mavol5),
            pl.Series("mavol35", mavol35),
        ])

    def _compute_mtm(self, df):
        """MTM动量因子 - mtmma用MA"""
        close_arr = df["close"].to_numpy()
        ref_close = np.roll(close_arr, 12)
        ref_close[:12] = np.nan
        
        mtm = close_arr - ref_close
        
        # mtmma用MA
        mtmma = self._tdx_ma(mtm, 6)
        
        return df.with_columns([
            pl.Series("mtm", mtm),
            pl.Series("mtmma", mtmma),
        ])

    def _compute_brar(self, df):
        """BRAR情绪因子"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        close_arr = df["close"].to_numpy()
        open_arr = df["open"].to_numpy()
        
        ref_close = np.roll(close_arr, 1)
        
        br_high = np.where(high_arr > ref_close, high_arr - ref_close, 0.0)
        br_low = np.where(ref_close > low_arr, ref_close - low_arr, 0.0)
        
        br_high_sum = self._tdx_sum(br_high, 26)
        br_low_sum = self._tdx_sum(br_low, 26)
        
        br = 100 * br_high_sum / (br_low_sum + 1e-10)
        
        ar_high = high_arr - open_arr
        ar_low = open_arr - low_arr
        
        ar_high_sum = self._tdx_sum(ar_high, 26)
        ar_low_sum = self._tdx_sum(ar_low, 26)
        
        ar = 100 * ar_high_sum / (ar_low_sum + 1e-10)
        
        return df.with_columns([
            pl.Series("br", br),
            pl.Series("ar", ar),
        ])

    def _compute_cr(self, df):
        """CR能量因子"""
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        
        mid = (np.roll(high_arr, 1) + np.roll(low_arr, 1)) / 2
        
        cr_high = np.where(high_arr > mid, high_arr - mid, 0.0)
        cr_low = np.where(mid > low_arr, mid - low_arr, 0.0)
        
        cr_high_sum = self._tdx_sum(cr_high, 26)
        cr_low_sum = self._tdx_sum(cr_low, 26)
        
        cr = 100 * cr_high_sum / (cr_low_sum + 1e-10)
        
        return df.with_columns([pl.Series("cr", cr)])

    def _compute_vr(self, df):
        """VR容量因子"""
        close_arr = df["close"].to_numpy()
        vol_arr = df["volume"].to_numpy()
        
        ref_close = np.roll(close_arr, 1)
        
        th = np.where(close_arr > ref_close, vol_arr, 0.0)
        tl = np.where(close_arr < ref_close, vol_arr, 0.0)
        tq = np.where(close_arr == ref_close, vol_arr, 0.0)
        
        th_sum = self._tdx_sum(th, 26)
        tl_sum = self._tdx_sum(tl, 26)
        tq_sum = self._tdx_sum(tq, 26)
        
        vr = 100 * (2 * th_sum + tq_sum) / (2 * tl_sum + tq_sum + 1e-10)
        
        return df.with_columns([pl.Series("vr", vr)])

    def _compute_psy(self, df):
        """PSY心理线因子"""
        close_arr = df["close"].to_numpy()
        ref_close = np.roll(close_arr, 1)
        
        up_day = np.where(close_arr > ref_close, 1, 0)
        up_sum = self._tdx_sum(up_day, 12)
        psy = 100 * up_sum / 12
        
        return df.with_columns([pl.Series("psy", psy)])

    def _compute_adtm(self, df):
        """ADTM轨道因子"""
        open_arr = df["open"].to_numpy()
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        
        ref_open = np.roll(open_arr, 1)
        
        dtm = np.where(open_arr <= ref_open, 0.0, 
                      np.maximum(high_arr - open_arr, open_arr - ref_open))
        dbm = np.where(open_arr >= ref_open, 0.0, 
                      np.maximum(open_arr - low_arr, ref_open - open_arr))
        
        stm = self._tdx_sum(dtm, 23)
        sbm = self._tdx_sum(dbm, 23)
        
        adtm = np.where(stm > sbm, (stm - sbm) / (stm + 1e-10), 
                       (stm - sbm) / (sbm + 1e-10))
        
        return df.with_columns([pl.Series("adtm", adtm)])

    def _compute_dxqr(self, df):
        """DXQR动向期望因子 - 完全按参考代码"""
        close_arr = df["close"].to_numpy()
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        
        ref_close = np.roll(close_arr, 1)
        
        UP = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
        DN = np.where(close_arr <= ref_close, np.abs(close_arr - ref_close), 0.0)
        
        alpha = 1/3
        for i in range(1, len(UP)):
            if not np.isnan(UP[i]) and not np.isnan(UP[i-1]):
                UP[i] = alpha * UP[i] + (1 - alpha) * UP[i-1]
            elif not np.isnan(UP[i-1]):
                UP[i] = UP[i-1]
        
        for i in range(1, len(DN)):
            if not np.isnan(DN[i]) and not np.isnan(DN[i-1]):
                DN[i] = alpha * DN[i] + (1 - alpha) * DN[i-1]
            elif not np.isnan(DN[i-1]):
                DN[i] = DN[i-1]
        
        ind = 100 * UP / (UP + DN + 1e-10)
        
        QD = self._tdx_ema(ind, 3)
        
        LLV_LOW = self._tdx_llv(low_arr, 27)
        HHV_HIGH = self._tdx_hhv(high_arr, 27)
        
        VAR26 = 100 * (close_arr - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
        
        VAR28 = np.zeros(len(VAR26))
        VAR28[0] = VAR26[0] if not np.isnan(VAR26[0]) else 0.0
        for i in range(1, len(VAR26)):
            if not np.isnan(VAR26[i]):
                VAR28[i] = (1 * VAR26[i] + 2 * VAR28[i-1]) / 3
            else:
                VAR28[i] = VAR28[i-1]
        
        SD = np.zeros(len(VAR28))
        SD[0] = VAR28[0] if not np.isnan(VAR28[0]) else 0.0
        for i in range(1, len(VAR28)):
            if not np.isnan(VAR28[i]):
                SD[i] = (1 * VAR28[i] + 2 * SD[i-1]) / 3
            else:
                SD[i] = SD[i-1]
        
        ZD = np.zeros(len(SD))
        ZD[0] = SD[0] if not np.isnan(SD[0]) else 0.0
        for i in range(1, len(SD)):
            if not np.isnan(SD[i]):
                ZD[i] = (1 * SD[i] + 2 * ZD[i-1]) / 3
            else:
                ZD[i] = ZD[i-1]
        
        QD_shift = np.roll(QD, 1)
        SD_shift = np.roll(SD, 1)
        ZD_shift = np.roll(ZD, 1)
        
        JQD = np.arctan((QD - QD_shift) / 5) * 57.3
        JSD = np.arctan((SD - SD_shift) / 5) * 57.3
        JZD = np.arctan((ZD - ZD_shift) / 5) * 57.3
        
        return df.with_columns([
            pl.Series("qd", QD),
            pl.Series("sd", SD),
            pl.Series("zd", ZD),
            pl.Series("jqd", JQD),
            pl.Series("jsd", JSD),
            pl.Series("jzd", JZD),
        ])

    def calculate_all_factors(self, df):
        """计算所有因子"""
        df = self._compute_rsi(df)
        df = self._compute_macd(df)
        df = self._compute_kdj(df)
        df = self._compute_dmi(df)
        df = self._compute_cci(df)
        df = self._compute_zlcc(df)
        df = self._compute_bollinger(df)
        df = self._compute_ma(df)
        df = self._compute_vol(df)
        df = self._compute_mtm(df)
        df = self._compute_brar(df)
        df = self._compute_cr(df)
        df = self._compute_vr(df)
        df = self._compute_psy(df)
        df = self._compute_adtm(df)
        df = self._compute_dxqr(df)
        return df

def main():
    print("=" * 80)
    print("计算600036在2026-01-05的所有因子 - 最终修复版")
    print("=" * 80)
    
    symbol = "600036"
    target_date = pl.date(2026, 1, 5)
    
    print(f"\n股票: {symbol}")
    print(f"目标日期: {target_date}")
    
    engine = FactorDebugEngine()
    df = engine.load_single_stock_with_history(symbol, target_date)
    
    print(f"\n加载的数据行数: {len(df)}")
    print(f"数据日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    print("\n计算所有因子...")
    df_with_factors = engine.calculate_all_factors(df)
    
    target_df = df_with_factors.filter(pl.col("date") == target_date)
    
    if len(target_df) == 0:
        print(f"\n错误: 没有找到 {target_date} 的数据!")
        return
    
    print(f"\n目标日期数据加载成功:")
    print(target_df.select(["date", "symbol", "open", "high", "low", "close", "volume", "amount"]))
    
    factor_order = [
        'rsi1', 'rsi2', 'rsi3',
        'dif', 'dea', 'macd',
        'k', 'd', 'j',
        'pdi', 'mdi', 'adx',
        'cci',
        'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
        'mb', 'ub', 'lb', 'bb', 'band_width',
        'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
        'vol', 'mavol5', 'mavol35',
        'mtm', 'mtmma',
        'br', 'ar',
        'cr',
        'vr',
        'psy',
        'adtm',
        'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    ]
    
    print(f"\n{'=' * 80}")
    print(f"股票 {symbol} 在 {target_date} 的所有因子值:")
    print(f"{'=' * 80}")
    
    row = target_df.to_dicts()[0]
    
    for factor in factor_order:
        if factor in row:
            val = row[factor]
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                if abs(val) > 1e6:
                    print(f"{factor:12} {val:.2e}")
                else:
                    print(f"{factor:12} {val:.4f}")
            else:
                print(f"{factor:12} NA")
    
    print(f"\n{'=' * 80}")
    print(f"总共显示了 {len([f for f in factor_order if f in row])} 个因子")
    print(f"{'=' * 80}")

if __name__ == "__main__":
    main()
