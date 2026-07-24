"""调试600519在2024-01-31的因子 - 对比用户给的正确值"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from core.path_guard import PathGuard

class FactorDebugEngine:
    """因子调试引擎 - 用600519验证"""

    def __init__(self):
        pass

    def load_single_stock_with_history(self, symbol, end_date):
        from core.path_guard import PathGuard

        raw_path = PathGuard.get_raw_path("daily")

        all_dfs = []
        for year in range(2021, 2026):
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
                # 窗口不足，平均现有数据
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

    def _compute_dmi(self, df):
        """DMI因子 - 用MA而不是SMA计算ADX"""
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
        
        # 用MA而不是SMA计算ADX
        adx = self._tdx_ma(dx, 6)
        
        return df.with_columns([
            pl.Series("pdi", pdi),
            pl.Series("mdi", mdi),
            pl.Series("adx", adx),
        ])

    def _compute_mtm(self, df):
        """MTM动量因子"""
        close_arr = df["close"].to_numpy()
        ref_close = np.roll(close_arr, 12)
        ref_close[:12] = np.nan
        
        mtm = close_arr - ref_close
        
        # mtmma是MA(mtm, 6)，不是SMA
        mtmma = self._tdx_ma(mtm, 6)
        
        return df.with_columns([
            pl.Series("mtm", mtm),
            pl.Series("mtmma", mtmma),
        ])

    def _compute_dxqr(self, df):
        """DXQR动向期望因子 - 完全按参考代码"""
        close_arr = df["close"].to_numpy()
        high_arr = df["high"].to_numpy()
        low_arr = df["low"].to_numpy()
        
        ref_close = np.roll(close_arr, 1)
        
        UP = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
        DN = np.where(close_arr <= ref_close, np.abs(close_arr - ref_close), 0.0)
        
        # 首先对UP和DN做SMA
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

    def calculate_selected_factors(self, df):
        """只计算需要验证的因子"""
        df = self._compute_dmi(df)
        df = self._compute_mtm(df)
        df = self._compute_dxqr(df)
        return df

def main():
    print("=" * 80)
    print("验证600519在2024-01-31的因子 - 对比用户给的正确值")
    print("=" * 80)
    
    symbol = "600519"
    target_date = pl.date(2024, 1, 31)
    
    print(f"\n股票: {symbol}")
    print(f"目标日期: {target_date}")
    
    engine = FactorDebugEngine()
    df = engine.load_single_stock_with_history(symbol, target_date)
    
    print(f"\n加载的数据行数: {len(df)}")
    print(f"数据日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    print("\n计算因子...")
    df_with_factors = engine.calculate_selected_factors(df)
    
    target_df = df_with_factors.filter(pl.col("date") == target_date)
    
    if len(target_df) == 0:
        print(f"\n错误: 没有找到 {target_date} 的数据!")
        return
    
    row = target_df.to_dicts()[0]
    
    print(f"\n{'=' * 80}")
    print(f"验证结果 (计算值 vs 用户期望值):")
    print(f"{'=' * 80}")
    
    expected_values = {
        'adx': 30.36,
        'mtmma': 0.07,
        'qd': 68.42,
        'sd': 31.01,
        'zd': 281.5,
        'jqd': 50.57,
        'jsd': 30.13,
        'jzd': 15.96,
    }
    
    for factor, expected in expected_values.items():
        if factor in row:
            val = row[factor]
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                diff = val - expected
                if abs(diff) < 0.1:
                    status = "✅"
                else:
                    status = "❌"
                print(f"{status} {factor:10} 计算: {val:8.4f}  期望: {expected:8.4f}  差: {diff:+.4f}")
            else:
                print(f"❌ {factor:10} 计算: NA  期望: {expected:8.4f}")
    
    print(f"\n{'=' * 80}")

if __name__ == "__main__":
    main()
