"""
FactorState - 因子状态缓存层
实现真正的增量递推计算，而非全窗口rolling

核心思想：
- warmup仅用于初始化递归状态
- target_dates才真正计算输出
- CPU复杂度从 O(股票×270天×因子) 降到 O(股票×新增天数×因子)

状态缓存保存位置：storage/factor_state/{freq}/
"""
import numpy as np
import polars as pl
from pathlib import Path
from typing import Dict, Optional, Any
from dataclasses import dataclass, field
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("factor_state", "datahub")


@dataclass
class SymbolFactorState:
    """单个股票的因子递推状态"""
    symbol: str
    
    # === 递归型状态（只需保存上一个值） ===
    # MACD
    ema12: float = np.nan
    ema26: float = np.nan
    dea: float = np.nan
    
    # RSI (SMA递归) - 通达信公式: SMA(up,N,1)/SMA(abs,N,1)*100
    avg_up6: float = np.nan
    avg_abs6: float = np.nan
    avg_up12: float = np.nan
    avg_abs12: float = np.nan
    avg_up24: float = np.nan
    avg_abs24: float = np.nan
    
    # KDJ (SMA递归)
    k_prev: float = np.nan
    d_prev: float = np.nan
    
    # DXQR (SMA/EMA递归)
    up_sma: float = np.nan
    dn_sma: float = np.nan
    qd_ema: float = np.nan
    var28_sma: float = np.nan
    sd_sma: float = np.nan
    zd_sma: float = np.nan
    qd_prev: float = np.nan
    sd_prev: float = np.nan
    zd_prev: float = np.nan
    
    # DMI (SMA递归 for ADX)
    adx_prev: float = np.nan
    pdi_prev: float = np.nan
    mdi_prev: float = np.nan
    
    # === 滑动窗口型状态（需要保存最近N个值） ===
    # ZLCC - dt值滑动窗口
    dt_window_250: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # DMI - TR/DM+/DM- 滑动窗口
    tr_window_14: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    dmp_window_14: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    dmm_window_14: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # DMI - DX滑动窗口（ADX = MA(DX, 6)）
    dx_window_6: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # ADTM - dtm/dbm 滑动窗口
    dtm_window_23: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    dbm_window_23: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # VOL - volume滑动窗口
    vol_window_35: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # BOLL - close滑动窗口
    close_window_20: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # CCI - tp滑动窗口
    tp_window_14: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # KDJ - high/low滑动窗口
    high_window_9: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    low_window_9: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # DXQR - high/low滑动窗口
    high_window_27: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    low_window_27: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    
    # 递推状态有效性标记 —— 当关键字段为NaN时标记为无效，强制回退warmup初始化
    _state_valid: bool = True

    # === 上一个bar的值（用于REF计算） ===
    prev_close: float = np.nan
    prev_open: float = np.nan
    prev_high: float = np.nan
    prev_low: float = np.nan
    
    # === 元数据 ===
    last_date: str = ""  # 最后更新的日期
    bar_count: int = 0   # 已处理的bar数
    
    # 关键递推字段列表 —— 任一为NaN则状态无效，必须回退warmup
    _CRITICAL_SMA_FIELDS = (
        'avg_up6', 'avg_abs6', 'avg_up12', 'avg_abs12', 'avg_up24', 'avg_abs24',
        'up_sma', 'dn_sma', 'qd_ema', 'var28_sma', 'sd_sma', 'zd_sma',
    )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典"""
        d = {}
        for k, v in self.__dict__.items():
            if k.startswith('_'):
                continue  # 跳过内部标记
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            else:
                d[k] = v
        return d
    
    @classmethod
    def from_dict(cls, symbol: str, d: Dict[str, Any]) -> 'SymbolFactorState':
        """从字典反序列化"""
        state = cls(symbol=symbol)
        for k, v in d.items():
            if k == 'symbol':
                continue
            if hasattr(state, k):
                attr = getattr(state, k)
                if isinstance(attr, np.ndarray):
                    setattr(state, k, np.array(v, dtype=np.float64))
                else:
                    setattr(state, k, v)
        
        # 检测关键字段是否NaN —— 旧版缓存可能缺少RSI等字段
        for field in cls._CRITICAL_SMA_FIELDS:
            val = getattr(state, field, np.nan)
            if isinstance(val, float) and np.isnan(val):
                state._state_valid = False
                logger.warning(f"状态缓存字段 {field} 为NaN，标记为无效: {symbol}")
                break
        
        return state


class FactorStateCache:
    """因子状态缓存管理器"""

    def __init__(self, freq: str):
        self.freq = freq
        self.states: Dict[str, SymbolFactorState] = {}
        self._state_dir = PathGuard.get_meta_path() / "factor_state" / freq
        self._last_date = None  # 状态缓存对应的最后日期

    def _ensure_dir(self):
        PathGuard.ensure_dir(self._state_dir)

    def load(self) -> bool:
        """加载状态缓存"""
        state_file = self._state_dir / "state.parquet"
        if not state_file.exists():
            logger.info(f"无状态缓存: {state_file}")
            return False

        try:
            df = pl.read_parquet(state_file)
            for row in df.iter_rows(named=True):
                symbol = row['symbol']
                state_dict = {k: v for k, v in row.items() if k != 'symbol'}
                self.states[symbol] = SymbolFactorState.from_dict(symbol, state_dict)

            # 加载元数据（最后更新日期）
            self._load_meta()

            logger.info(f"加载状态缓存: {len(self.states)} 只股票, 最后日期: {self._last_date}")
            return True
        except Exception as e:
            logger.warning(f"加载状态缓存失败: {e}")
            return False

    def _meta_path(self) -> Path:
        return self._state_dir / "meta.json"

    def _load_meta(self):
        """加载元数据"""
        meta_file = self._meta_path()
        if meta_file.exists():
            try:
                import json
                data = json.loads(PathGuard.read_bytes(meta_file).decode("utf-8"))
                self._last_date = data.get("last_date")
            except Exception:
                self._last_date = None

    def _save_meta(self):
        """保存元数据"""
        import json
        meta_file = self._meta_path()
        data = {"last_date": self._last_date}
        PathGuard.ensure_dir(self._state_dir)
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def get_last_date(self) -> Optional[str]:
        """获取状态缓存对应的最后日期"""
        return self._last_date

    def set_last_date(self, date_str: str):
        """设置状态缓存对应的最后日期"""
        self._last_date = date_str
    
    def save(self) -> bool:
        """保存状态缓存"""
        self._ensure_dir()
        state_file = self._state_dir / "state.parquet"

        if not self.states:
            return True

        try:
            rows = []
            for symbol, state in self.states.items():
                d = state.to_dict()
                d['symbol'] = symbol
                rows.append(d)

            df = pl.DataFrame(rows)
            df.write_parquet(state_file, compression="zstd")
            # 保存元数据
            self._save_meta()
            logger.info(f"保存状态缓存: {len(self.states)} 只股票, 最后日期: {self._last_date}")
            return True
        except Exception as e:
            logger.error(f"保存状态缓存失败: {e}")
            return False
    
    def get_state(self, symbol: str) -> Optional[SymbolFactorState]:
        """获取股票的因子状态"""
        return self.states.get(symbol)
    
    def set_state(self, symbol: str, state: SymbolFactorState):
        """设置股票的因子状态"""
        self.states[symbol] = state
    
    def init_from_warmup(self, symbol: str, warmup_df: pl.DataFrame) -> SymbolFactorState:
        """
        从warmup数据初始化因子状态
        
        核心思想：warmup数据只用于初始化递归状态，不输出因子值
        """
        from engines.factors.validated_factor_calculator import get_calculator
        
        # 用warmup数据计算一次全量因子
        calc = get_calculator()
        df_factor = calc.compute_all_factors(warmup_df)
        
        # 取最后一行的因子值作为初始状态
        last_row = df_factor.tail(1)
        time_col = "datetime" if "datetime" in df_factor.columns else "date"
        
        # 取warmup原始数据的最后几行（用于滑动窗口）
        raw_tail = warmup_df.tail(260)
        
        state = SymbolFactorState(symbol=symbol)
        
        # MACD状态
        if 'dif' in last_row.columns:
            # 需要从原始计算过程中获取ema12/ema26/dea
            close_arr = warmup_df.filter(pl.col('symbol') == symbol)['close'].to_numpy()
            from core.tdx import tdx_ema
            ema12_arr = tdx_ema(close_arr, 12)
            ema26_arr = tdx_ema(close_arr, 26)
            dif_arr = ema12_arr - ema26_arr
            dea_arr = tdx_ema(dif_arr, 9)
            state.ema12 = ema12_arr[-1]
            state.ema26 = ema26_arr[-1]
            state.dea = dea_arr[-1]
        
        # RSI状态 - 通达信公式: SMA(up,N,1)/SMA(abs,N,1)*100
        if 'rsi1' in last_row.columns:
            close_arr = warmup_df.filter(pl.col('symbol') == symbol)['close'].to_numpy()
            from core.tdx import tdx_ref, tdx_sma
            ref_close = tdx_ref(close_arr, 1)
            delta = close_arr - ref_close
            up = np.where(delta > 0, delta, 0.0)       # MAX(CLOSE-LC, 0)
            abs_delta = np.abs(delta)                     # ABS(CLOSE-LC)
            state.avg_up6 = tdx_sma(up, 6, 1)[-1]
            state.avg_abs6 = tdx_sma(abs_delta, 6, 1)[-1]
            state.avg_up12 = tdx_sma(up, 12, 1)[-1]
            state.avg_abs12 = tdx_sma(abs_delta, 12, 1)[-1]
            state.avg_up24 = tdx_sma(up, 24, 1)[-1]
            state.avg_abs24 = tdx_sma(abs_delta, 24, 1)[-1]
        
        # KDJ状态
        if 'k' in last_row.columns:
            state.k_prev = float(last_row['k'][0])
            state.d_prev = float(last_row['d'][0])
            # 滑动窗口
            high_arr = raw_tail.filter(pl.col('symbol') == symbol)['high'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['high'].to_numpy()
            low_arr = raw_tail.filter(pl.col('symbol') == symbol)['low'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['low'].to_numpy()
            state.high_window_9 = high_arr[-9:] if len(high_arr) >= 9 else high_arr
            state.low_window_9 = low_arr[-9:] if len(low_arr) >= 9 else low_arr
        
        # BOLL状态
        if 'mb' in last_row.columns:
            close_arr = raw_tail.filter(pl.col('symbol') == symbol)['close'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['close'].to_numpy()
            state.close_window_20 = close_arr[-20:] if len(close_arr) >= 20 else close_arr
        
        # VOL状态
        if 'vol' in last_row.columns:
            vol_arr = raw_tail.filter(pl.col('symbol') == symbol)['volume'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['volume'].to_numpy()
            state.vol_window_35 = vol_arr[-35:] if len(vol_arr) >= 35 else vol_arr
        
        # ZLCC状态
        if 'zl1' in last_row.columns:
            from engines.factors.validated.zlcc.zlcc import compute_zlcc_single
            high_arr = warmup_df.filter(pl.col('symbol') == symbol)['high'].to_numpy()
            low_arr = warmup_df.filter(pl.col('symbol') == symbol)['low'].to_numpy()
            close_arr = warmup_df.filter(pl.col('symbol') == symbol)['close'].to_numpy()
            open_arr = warmup_df.filter(pl.col('symbol') == symbol)['open'].to_numpy()
            amount_arr = warmup_df.filter(pl.col('symbol') == symbol)['amount'].to_numpy()
            dt = compute_zlcc_single(high_arr, low_arr, close_arr, open_arr, amount_arr)
            state.dt_window_250 = dt[-250:] if len(dt) >= 250 else dt
        
        # DMI状态
        if 'pdi' in last_row.columns:
            from engines.factors.validated.dmi.dmi import compute_dmi_single
            high_arr = warmup_df.filter(pl.col('symbol') == symbol)['high'].to_numpy()
            low_arr = warmup_df.filter(pl.col('symbol') == symbol)['low'].to_numpy()
            close_arr = warmup_df.filter(pl.col('symbol') == symbol)['close'].to_numpy()
            pdi, mdi, adx = compute_dmi_single(high_arr, low_arr, close_arr)
            state.pdi_prev = pdi[-1]
            state.mdi_prev = mdi[-1]
            state.adx_prev = adx[-1]
            # TR/DM窗口
            from core.tdx import tdx_ref
            ref_high = tdx_ref(high_arr, 1)
            ref_low = tdx_ref(low_arr, 1)
            ref_close = tdx_ref(close_arr, 1)
            tr_arr = np.zeros(len(close_arr))
            hd_arr = np.zeros(len(close_arr))
            ld_arr = np.zeros(len(close_arr))
            for i in range(1, len(close_arr)):
                if not np.isnan(ref_high[i]):
                    tr_arr[i] = max(high_arr[i]-low_arr[i], abs(high_arr[i]-ref_close[i]), abs(low_arr[i]-ref_close[i]))
                    hd_arr[i] = high_arr[i] - ref_high[i]
                    ld_arr[i] = ref_low[i] - low_arr[i]
            dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
            dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
            state.tr_window_14 = tr_arr[-14:] if len(tr_arr) >= 14 else tr_arr
            state.dmp_window_14 = dm_plus[-14:] if len(dm_plus) >= 14 else dm_plus
            state.dmm_window_14 = dm_minus[-14:] if len(dm_minus) >= 14 else dm_minus
            
            # DX窗口（ADX = MA(DX, 6)）
            dx_arr = np.zeros(len(close_arr))
            dx_arr[:] = np.nan
            for i in range(len(pdi)):
                if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
                    pd_md = pdi[i] + mdi[i]
                    if pd_md != 0:
                        dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100
            valid_dx = dx_arr[~np.isnan(dx_arr)]
            state.dx_window_6 = valid_dx[-6:] if len(valid_dx) >= 6 else valid_dx
        
        # ADTM状态
        if 'adtm' in last_row.columns:
            from core.tdx import tdx_ref
            open_arr = warmup_df.filter(pl.col('symbol') == symbol)['open'].to_numpy()
            high_arr = warmup_df.filter(pl.col('symbol') == symbol)['high'].to_numpy()
            low_arr = warmup_df.filter(pl.col('symbol') == symbol)['low'].to_numpy()
            ref_open = tdx_ref(open_arr, 1)
            dtm = np.where(open_arr > ref_open, np.maximum(high_arr - open_arr, open_arr - ref_open), 0.0)
            dbm = np.where(open_arr < ref_open, np.maximum(open_arr - low_arr, ref_open - open_arr), 0.0)
            state.dtm_window_23 = dtm[-23:] if len(dtm) >= 23 else dtm
            state.dbm_window_23 = dbm[-23:] if len(dbm) >= 23 else dbm
        
        # CCI状态
        if 'cci' in last_row.columns:
            high_arr = raw_tail.filter(pl.col('symbol') == symbol)['high'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['high'].to_numpy()
            low_arr = raw_tail.filter(pl.col('symbol') == symbol)['low'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['low'].to_numpy()
            close_arr = raw_tail.filter(pl.col('symbol') == symbol)['close'].to_numpy() if 'symbol' in raw_tail.columns else raw_tail['close'].to_numpy()
            tp = (high_arr + low_arr + close_arr) / 3.0
            state.tp_window_14 = tp[-14:] if len(tp) >= 14 else tp
        
        # DXQR状态 - 需要提取中间递推状态
        if 'qd' in last_row.columns:
            from core.tdx_recursive import tdx_sma, tdx_ema, tdx_llv, tdx_hhv, tdx_ref
            close_arr = warmup_df.filter(pl.col('symbol') == symbol)['close'].to_numpy()
            high_arr = warmup_df.filter(pl.col('symbol') == symbol)['high'].to_numpy()
            low_arr = warmup_df.filter(pl.col('symbol') == symbol)['low'].to_numpy()
            
            # UP = SMA(IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1),0),3,1)
            ref_close = tdx_ref(close_arr, 1)
            up_raw = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
            up_raw[0] = 0.0  # 第一天无ref
            UP = tdx_sma(up_raw, 3, 1)
            
            # DN = SMA(IF(CLOSE<=REF(CLOSE,1),ABS(CLOSE-REF(CLOSE,1)),0),3,1)
            dn_raw = np.where(close_arr <= ref_close, np.abs(close_arr - ref_close), 0.0)
            dn_raw[0] = 0.0
            DN = tdx_sma(dn_raw, 3, 1)
            
            # ind = 100 * UP / (UP + DN)
            ind = 100 * UP / (UP + DN + 1e-10)
            
            # QD = EMA(ind, 3)
            QD = tdx_ema(ind, 3)
            
            # VAR26 = (CLOSE - LLV(LOW,27)) / (HHV(HIGH,27) - LLV(LOW,27)) * 100
            LLV_LOW = tdx_llv(low_arr, 27)
            HHV_HIGH = tdx_hhv(high_arr, 27)
            VAR26 = 100 * (close_arr - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
            
            # VAR28 = SMA(VAR26, 3, 1)
            VAR28 = tdx_sma(VAR26, 3, 1)
            
            # SD = SMA(VAR28, 3, 1)
            SD = tdx_sma(VAR28, 3, 1)
            
            # ZD = SMA(SD, 3, 1)
            ZD = tdx_sma(SD, 3, 1)
            
            state.up_sma = UP[-1]
            state.dn_sma = DN[-1]
            state.qd_ema = QD[-1]
            state.var28_sma = VAR28[-1]
            state.sd_sma = SD[-1]
            state.zd_sma = ZD[-1]
            state.qd_prev = QD[-1]
            state.sd_prev = SD[-1]
            state.zd_prev = ZD[-1]
            state.high_window_27 = high_arr[-27:] if len(high_arr) >= 27 else high_arr
            state.low_window_27 = low_arr[-27:] if len(low_arr) >= 27 else low_arr
        
        # 上一个bar的值
        last_raw = warmup_df.filter(pl.col('symbol') == symbol).tail(1)
        if len(last_raw) > 0:
            state.prev_close = float(last_raw['close'][0])
            state.prev_open = float(last_raw['open'][0])
            state.prev_high = float(last_raw['high'][0])
            state.prev_low = float(last_raw['low'][0])
        
        # 元数据
        last_date_val = last_row[time_col][0]
        state.last_date = str(last_date_val)
        state.bar_count = len(warmup_df.filter(pl.col('symbol') == symbol))
        
        self.states[symbol] = state
        return state


def incremental_compute_symbol(
    symbol: str,
    state: SymbolFactorState,
    new_bars: pl.DataFrame
) -> pl.DataFrame:
    """
    增量递推计算单个股票的因子
    
    核心逻辑：
    - 读取缓存的递归状态
    - 只对新增bar逐条递推
    - 输出新增bar的因子值
    """
    from core.tdx import tdx_ema, tdx_sma, tdx_sum, tdx_ma, tdx_ref, tdx_hhv, tdx_llv
    
    new_bars = new_bars.sort('date' if 'date' in new_bars.columns else 'datetime')
    n = len(new_bars)
    
    high_arr = new_bars['high'].to_numpy()
    low_arr = new_bars['low'].to_numpy()
    close_arr = new_bars['close'].to_numpy()
    open_arr = new_bars['open'].to_numpy()
    amount_arr = new_bars['amount'].to_numpy()
    volume_arr = new_bars['volume'].to_numpy()
    
    # === MACD 递推 ===
    dif_arr = np.zeros(n)
    dea_arr = np.zeros(n)
    macd_arr = np.zeros(n)
    ema12_val = state.ema12
    ema26_val = state.ema26
    dea_val = state.dea
    alpha12 = 2.0 / (12 + 1)
    alpha26 = 2.0 / (26 + 1)
    alpha9 = 2.0 / (9 + 1)
    
    for i in range(n):
        if np.isnan(ema12_val):
            ema12_val = close_arr[i]
        else:
            ema12_val = alpha12 * close_arr[i] + (1 - alpha12) * ema12_val
        
        if np.isnan(ema26_val):
            ema26_val = close_arr[i]
        else:
            ema26_val = alpha26 * close_arr[i] + (1 - alpha26) * ema26_val
        
        dif_arr[i] = ema12_val - ema26_val
        
        if np.isnan(dea_val):
            dea_val = dif_arr[i]
        else:
            dea_val = alpha9 * dif_arr[i] + (1 - alpha9) * dea_val
        dea_arr[i] = dea_val
        macd_arr[i] = (dif_arr[i] - dea_arr[i]) * 2
    
    # 更新状态
    state.ema12 = ema12_val
    state.ema26 = ema26_val
    state.dea = dea_val
    
    # === RSI 递推 - 通达信公式: SMA(up,N,1)/SMA(abs,N,1)*100 ===
    rsi1_arr = np.zeros(n)
    rsi2_arr = np.zeros(n)
    rsi3_arr = np.zeros(n)
    avg_up6 = state.avg_up6
    avg_abs6 = state.avg_abs6
    avg_up12 = state.avg_up12
    avg_abs12 = state.avg_abs12
    avg_up24 = state.avg_up24
    avg_abs24 = state.avg_abs24
    
    for i in range(n):
        prev_c = state.prev_close if i == 0 else close_arr[i - 1]
        delta = close_arr[i] - prev_c
        up = delta if delta > 0 else 0.0       # MAX(CLOSE-LC, 0)
        abs_d = abs(delta)                       # ABS(CLOSE-LC)
        
        # SMA递推: SMA = (M*X + (N-M)*SMA_prev) / N
        if np.isnan(avg_up6):
            avg_up6 = up
        else:
            avg_up6 = (1 * up + (6 - 1) * avg_up6) / 6
        if np.isnan(avg_abs6):
            avg_abs6 = abs_d
        else:
            avg_abs6 = (1 * abs_d + (6 - 1) * avg_abs6) / 6
        
        if np.isnan(avg_up12):
            avg_up12 = up
        else:
            avg_up12 = (1 * up + (12 - 1) * avg_up12) / 12
        if np.isnan(avg_abs12):
            avg_abs12 = abs_d
        else:
            avg_abs12 = (1 * abs_d + (12 - 1) * avg_abs12) / 12
        
        if np.isnan(avg_up24):
            avg_up24 = up
        else:
            avg_up24 = (1 * up + (24 - 1) * avg_up24) / 24
        if np.isnan(avg_abs24):
            avg_abs24 = abs_d
        else:
            avg_abs24 = (1 * abs_d + (24 - 1) * avg_abs24) / 24
        
        # 通达信公式: RSI = SMA(up,N,1) / SMA(abs,N,1) * 100
        rsi1_arr[i] = 100 * avg_up6 / avg_abs6 if avg_abs6 > 1e-10 else np.nan
        rsi2_arr[i] = 100 * avg_up12 / avg_abs12 if avg_abs12 > 1e-10 else np.nan
        rsi3_arr[i] = 100 * avg_up24 / avg_abs24 if avg_abs24 > 1e-10 else np.nan
    
    state.avg_up6 = avg_up6
    state.avg_abs6 = avg_abs6
    state.avg_up12 = avg_up12
    state.avg_abs12 = avg_abs12
    state.avg_up24 = avg_up24
    state.avg_abs24 = avg_abs24
    
    # === KDJ 递推 ===
    k_arr = np.zeros(n)
    d_arr = np.zeros(n)
    j_arr = np.zeros(n)
    k_val = state.k_prev
    d_val = state.d_prev
    high_window = list(state.high_window_9)
    low_window = list(state.low_window_9)
    
    for i in range(n):
        high_window.append(high_arr[i])
        low_window.append(low_arr[i])
        if len(high_window) > 9:
            high_window = high_window[-9:]
        if len(low_window) > 9:
            low_window = low_window[-9:]
        
        hhv_val = max(high_window)
        llv_val = min(low_window)
        
        if hhv_val == llv_val:
            rsv = 50.0
        else:
            rsv = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
        
        # SMA递推
        if np.isnan(k_val):
            k_val = rsv
        else:
            k_val = (1 * rsv + (3 - 1) * k_val) / 3
        
        if np.isnan(d_val):
            d_val = k_val
        else:
            d_val = (1 * k_val + (3 - 1) * d_val) / 3
        
        k_arr[i] = k_val
        d_arr[i] = d_val
        j_arr[i] = 3 * k_val - 2 * d_val
    
    state.k_prev = k_val
    state.d_prev = d_val
    state.high_window_9 = np.array(high_window, dtype=np.float64)
    state.low_window_9 = np.array(low_window, dtype=np.float64)
    
    # === BOLL 递推 ===
    mb_arr = np.zeros(n)
    ub_arr = np.zeros(n)
    lb_arr = np.zeros(n)
    bb_arr = np.zeros(n)
    band_width_arr = np.zeros(n)
    close_window = list(state.close_window_20)
    
    for i in range(n):
        close_window.append(close_arr[i])
        if len(close_window) > 20:
            close_window = close_window[-20:]
        
        if len(close_window) >= 20:
            w = np.array(close_window[-20:])
            mean_val = np.mean(w)
            std_val = np.std(w, ddof=1)
            mb_arr[i] = mean_val
            ub_arr[i] = mean_val + 2 * std_val
            lb_arr[i] = mean_val - 2 * std_val
            if (ub_arr[i] - lb_arr[i]) != 0:
                bb_arr[i] = (close_arr[i] - lb_arr[i]) / (ub_arr[i] - lb_arr[i])
            if mb_arr[i] != 0:
                band_width_arr[i] = (ub_arr[i] - lb_arr[i]) / mb_arr[i] * 100
        else:
            mb_arr[i] = np.nan
            ub_arr[i] = np.nan
            lb_arr[i] = np.nan
            bb_arr[i] = np.nan
            band_width_arr[i] = np.nan
    
    state.close_window_20 = np.array(close_window, dtype=np.float64)
    
    # === VOL 递推 ===
    vol_out = volume_arr.astype(np.float64)
    mavol5_arr = np.zeros(n)
    mavol35_arr = np.zeros(n)
    vol_window = list(state.vol_window_35)
    
    for i in range(n):
        vol_window.append(volume_arr[i])
        if len(vol_window) > 35:
            vol_window = vol_window[-35:]
        
        if len(vol_window) >= 5:
            mavol5_arr[i] = np.mean(vol_window[-5:])
        else:
            mavol5_arr[i] = np.nan
        
        if len(vol_window) >= 35:
            mavol35_arr[i] = np.mean(vol_window[-35:])
        else:
            mavol35_arr[i] = np.nan
    
    state.vol_window_35 = np.array(vol_window, dtype=np.float64)
    
    # === ZLCC 递推 ===
    zl1_arr = np.zeros(n)
    zl2_arr = np.zeros(n)
    zl3_arr = np.zeros(n)
    zl6_arr = np.zeros(n)
    zl12_arr = np.zeros(n)
    dt_window = list(state.dt_window_250)
    
    for i in range(n):
        h = high_arr[i]
        l = low_arr[i]
        c = close_arr[i]
        o = open_arr[i]
        a = amount_arr[i]
        
        if h == l:
            qj0 = a / 4.0
        else:
            qj0 = a / (h - l)
        
        jj = (h + l + c) / 3.0
        min_oc = min(o, c)
        max_oc = max(o, c)
        
        buy1 = qj0 * (min_oc - l)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (h - max_oc)
        
        dt_val = (buy1 + buy2) - (sell1 + sell2)
        dt_window.append(dt_val)
        if len(dt_window) > 250:
            dt_window = dt_window[-250:]
        
        w = np.array(dt_window)
        zl1_arr[i] = np.sum(w[-22:]) if len(w) >= 22 else np.sum(w)
        zl2_arr[i] = np.sum(w[-44:]) if len(w) >= 44 else np.sum(w)
        zl3_arr[i] = np.sum(w[-66:]) if len(w) >= 66 else np.sum(w)
        zl6_arr[i] = np.sum(w[-135:]) if len(w) >= 135 else np.sum(w)
        zl12_arr[i] = np.sum(w[-250:]) if len(w) >= 250 else np.sum(w)
    
    state.dt_window_250 = np.array(dt_window, dtype=np.float64)
    
    # === DMI 递推 ===
    pdi_arr = np.zeros(n)
    mdi_arr = np.zeros(n)
    adx_arr = np.zeros(n)
    tr_window = list(state.tr_window_14)
    dmp_window = list(state.dmp_window_14)
    dmm_window = list(state.dmm_window_14)
    dx_window = list(state.dx_window_6)
    
    for i in range(n):
        prev_c = state.prev_close if i == 0 else close_arr[i - 1]
        prev_h = state.prev_high if i == 0 else high_arr[i - 1]
        prev_l = state.prev_low if i == 0 else low_arr[i - 1]
        
        tr_val = max(high_arr[i]-low_arr[i], abs(high_arr[i]-prev_c), abs(low_arr[i]-prev_c))
        hd = high_arr[i] - prev_h
        ld = prev_l - low_arr[i]
        dmp = hd if (hd > 0 and hd > ld) else 0.0
        dmm = ld if (ld > 0 and ld > hd) else 0.0
        
        tr_window.append(tr_val)
        dmp_window.append(dmp)
        dmm_window.append(dmm)
        if len(tr_window) > 14:
            tr_window = tr_window[-14:]
        if len(dmp_window) > 14:
            dmp_window = dmp_window[-14:]
        if len(dmm_window) > 14:
            dmm_window = dmm_window[-14:]
        
        tr_sum = sum(tr_window)
        dmp_sum = sum(dmp_window)
        dmm_sum = sum(dmm_window)
        
        if tr_sum != 0:
            pdi_arr[i] = dmp_sum / tr_sum * 100
            mdi_arr[i] = dmm_sum / tr_sum * 100
        else:
            pdi_arr[i] = np.nan
            mdi_arr[i] = np.nan
        
        # DX
        dx = np.nan
        if not np.isnan(pdi_arr[i]) and not np.isnan(mdi_arr[i]):
            pd_md = pdi_arr[i] + mdi_arr[i]
            if pd_md != 0:
                dx = abs(pdi_arr[i] - mdi_arr[i]) / pd_md * 100
        
        # ADX = MA(DX, 6) - 简单滑动平均，不是SMA递推！
        if not np.isnan(dx):
            dx_window.append(dx)
            if len(dx_window) > 6:
                dx_window = dx_window[-6:]
            if len(dx_window) >= 6:
                adx_arr[i] = sum(dx_window) / 6.0
            else:
                adx_arr[i] = np.nan
        else:
            adx_arr[i] = np.nan
    
    state.tr_window_14 = np.array(tr_window, dtype=np.float64)
    state.dmp_window_14 = np.array(dmp_window, dtype=np.float64)
    state.dmm_window_14 = np.array(dmm_window, dtype=np.float64)
    state.dx_window_6 = np.array(dx_window, dtype=np.float64)
    
    # === ADTM 递推 ===
    adtm_arr = np.zeros(n)
    dtm_window = list(state.dtm_window_23)
    dbm_window = list(state.dbm_window_23)
    
    for i in range(n):
        prev_o = state.prev_open if i == 0 else open_arr[i - 1]
        
        # dtm: open > ref_open时取max(high-open, open-ref_open)，否则0
        if open_arr[i] > prev_o:
            dtm_val = max(high_arr[i] - open_arr[i], open_arr[i] - prev_o)
        else:
            dtm_val = 0.0
        
        # dbm: open < ref_open时取max(open-low, ref_open-open)，否则0
        if open_arr[i] < prev_o:
            dbm_val = max(open_arr[i] - low_arr[i], prev_o - open_arr[i])
        else:
            dbm_val = 0.0
        
        dtm_window.append(dtm_val)
        dbm_window.append(dbm_val)
        if len(dtm_window) > 23:
            dtm_window = dtm_window[-23:]
        if len(dbm_window) > 23:
            dbm_window = dbm_window[-23:]
        
        stm = sum(dtm_window)
        sbm = sum(dbm_window)
        
        if stm == sbm:
            adtm_arr[i] = 0.0
        elif stm > sbm:
            adtm_arr[i] = (stm - sbm) / stm
        else:
            adtm_arr[i] = (stm - sbm) / sbm
    
    state.dtm_window_23 = np.array(dtm_window, dtype=np.float64)
    state.dbm_window_23 = np.array(dbm_window, dtype=np.float64)
    
    # === CCI 递推 ===
    cci_arr = np.zeros(n)
    tp_window = list(state.tp_window_14)
    
    for i in range(n):
        tp_val = (high_arr[i] + low_arr[i] + close_arr[i]) / 3.0
        tp_window.append(tp_val)
        if len(tp_window) > 14:
            tp_window = tp_window[-14:]
        
        if len(tp_window) >= 14:
            w = np.array(tp_window[-14:])
            ma_tp = np.mean(w)
            mad = np.mean(np.abs(w - ma_tp))
            if mad != 0:
                cci_arr[i] = (tp_val - ma_tp) / (0.015 * mad)
            else:
                cci_arr[i] = np.nan
        else:
            cci_arr[i] = np.nan
    
    state.tp_window_14 = np.array(tp_window, dtype=np.float64)
    
    # === DXQR 递推 ===
    qd_arr = np.zeros(n)
    sd_arr = np.zeros(n)
    zd_arr = np.zeros(n)
    jqd_arr = np.zeros(n)
    jsd_arr = np.zeros(n)
    jzd_arr = np.zeros(n)
    up_sma = state.up_sma
    dn_sma = state.dn_sma
    qd_ema = state.qd_ema
    var28_sma = state.var28_sma
    sd_sma = state.sd_sma
    zd_sma = state.zd_sma
    qd_prev = state.qd_prev
    sd_prev = state.sd_prev
    zd_prev = state.zd_prev
    high_window_27 = list(state.high_window_27)
    low_window_27 = list(state.low_window_27)
    
    for i in range(n):
        prev_c = state.prev_close if i == 0 else close_arr[i - 1]
        
        # UP/DN
        diff = close_arr[i] - prev_c
        up_raw = diff if diff > 0 else 0.0
        dn_raw = -diff if diff <= 0 else 0.0
        
        if np.isnan(up_sma):
            up_sma = up_raw
        else:
            up_sma = (1 * up_raw + (3 - 1) * up_sma) / 3
        
        if np.isnan(dn_sma):
            dn_sma = dn_raw
        else:
            dn_sma = (1 * dn_raw + (3 - 1) * dn_sma) / 3
        
        ind = 100 * up_sma / (up_sma + dn_sma + 1e-10)
        
        # QD = EMA(ind, 3)
        if np.isnan(qd_ema):
            qd_ema = ind
        else:
            qd_ema = (2.0 / (3 + 1)) * ind + (1 - 2.0 / (3 + 1)) * qd_ema
        qd_arr[i] = qd_ema
        
        # VAR26
        high_window_27.append(high_arr[i])
        low_window_27.append(low_arr[i])
        if len(high_window_27) > 27:
            high_window_27 = high_window_27[-27:]
        if len(low_window_27) > 27:
            low_window_27 = low_window_27[-27:]
        
        hhv27 = max(high_window_27)
        llv27 = min(low_window_27)
        var26 = 100 * (close_arr[i] - llv27) / (hhv27 - llv27 + 1e-10)
        
        # VAR28 = SMA(VAR26, 3, 1)
        if np.isnan(var28_sma):
            var28_sma = var26
        else:
            var28_sma = (1 * var26 + (3 - 1) * var28_sma) / 3
        
        # SD = SMA(VAR28, 3, 1)
        if np.isnan(sd_sma):
            sd_sma = var28_sma
        else:
            sd_sma = (1 * var28_sma + (3 - 1) * sd_sma) / 3
        sd_arr[i] = sd_sma
        
        # ZD = SMA(SD, 3, 1)
        if np.isnan(zd_sma):
            zd_sma = sd_sma
        else:
            zd_sma = (1 * sd_sma + (3 - 1) * zd_sma) / 3
        zd_arr[i] = zd_sma
        
        # 角度
        if not np.isnan(qd_prev):
            jqd_arr[i] = np.arctan((qd_arr[i] - qd_prev) / 5) * 57.3
        if not np.isnan(sd_prev):
            jsd_arr[i] = np.arctan((sd_arr[i] - sd_prev) / 5) * 57.3
        if not np.isnan(zd_prev):
            jzd_arr[i] = np.arctan((zd_arr[i] - zd_prev) / 5) * 57.3
        
        qd_prev = qd_arr[i]
        sd_prev = sd_arr[i]
        zd_prev = zd_arr[i]
    
    state.up_sma = up_sma
    state.dn_sma = dn_sma
    state.qd_ema = qd_ema
    state.var28_sma = var28_sma
    state.sd_sma = sd_sma
    state.zd_sma = zd_sma
    state.qd_prev = qd_prev
    state.sd_prev = sd_prev
    state.zd_prev = zd_prev
    state.high_window_27 = np.array(high_window_27, dtype=np.float64)
    state.low_window_27 = np.array(low_window_27, dtype=np.float64)
    
    # 更新prev值
    state.prev_close = close_arr[-1]
    state.prev_open = open_arr[-1]
    state.prev_high = high_arr[-1]
    state.prev_low = low_arr[-1]
    
    # 更新元数据
    time_col = "datetime" if "datetime" in new_bars.columns else "date"
    state.last_date = str(new_bars[time_col][-1])
    state.bar_count += n
    
    # 构建结果DataFrame
    result = new_bars.select(["symbol", time_col]).with_columns([
        pl.Series("dif", dif_arr),
        pl.Series("dea", dea_arr),
        pl.Series("macd", macd_arr),
        pl.Series("rsi1", rsi1_arr),
        pl.Series("rsi2", rsi2_arr),
        pl.Series("rsi3", rsi3_arr),
        pl.Series("k", k_arr),
        pl.Series("d", d_arr),
        pl.Series("j", j_arr),
        pl.Series("mb", mb_arr),
        pl.Series("ub", ub_arr),
        pl.Series("lb", lb_arr),
        pl.Series("bb", bb_arr),
        pl.Series("band_width", band_width_arr),
        pl.Series("vol", vol_out),
        pl.Series("mavol5", mavol5_arr),
        pl.Series("mavol35", mavol35_arr),
        pl.Series("zl1", zl1_arr),
        pl.Series("zl2", zl2_arr),
        pl.Series("zl3", zl3_arr),
        pl.Series("zl6", zl6_arr),
        pl.Series("zl12", zl12_arr),
        pl.Series("pdi", pdi_arr),
        pl.Series("mdi", mdi_arr),
        pl.Series("adx", adx_arr),
        pl.Series("adtm", adtm_arr),
        pl.Series("cci", cci_arr),
        pl.Series("qd", qd_arr),
        pl.Series("sd", sd_arr),
        pl.Series("zd", zd_arr),
        pl.Series("jqd", jqd_arr),
        pl.Series("jsd", jsd_arr),
        pl.Series("jzd", jzd_arr),
    ])
    
    # 添加year/month分区列
    if time_col == "date":
        result = result.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])
    else:
        result = result.with_columns([
            pl.col("datetime").dt.year().alias("year"),
            pl.col("datetime").dt.month().alias("month"),
        ])
    
    # Float32转换（和rebuild一致）
    factor_cols = [c for c in result.columns if c not in ("symbol", time_col, "year", "month")]
    cast_exprs = {c: pl.Float32 for c in factor_cols if result[c].dtype == pl.Float64}
    if cast_exprs:
        result = result.cast(cast_exprs)
    
    return result
