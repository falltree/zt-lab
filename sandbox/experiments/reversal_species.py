"""逆势物种 V6d — 单日预测 + 全量 Replay 模块

物种定义 (V6d - V5g + 强共振 OR 硬过滤 + 加权, 宁缺毋滥):
  通过 "熊市排列 + 60日超跌 + 5日反弹 + 布林下轨超跌 + SMX生命线过滤 + 大角度惩罚
        + 强共振事件 (mdi_el / rsi1_eh / jzd_tdn) OR 硬过滤 + 加权" 组合识别逆势反转股票

V1→V2→V3→V4→V5→V5g→V6d→V6e(回退) 演进 (失败原因):
  V1: break_up_p30 + extreme_high → 顶部信号, 70% 大跌
  V2: extreme_low + bear_align → 38% 大跌 (部分仍在加速下跌)
  V3: + rp_5d>=-8% → 仅对7月1-2日有效, 7月6日后仍 avg_last=-5.74%
      问题: 仅过滤"不暴跌", 但需要的是"开始反弹"
  V4: bear_align + rp_60d<=-0.05 + rp_5d>=0 + lb_el + score=-rp_60d+rp_5d
      跨期13期 avg_last=+0.47% (优于baseline -1.51%), 但7月仍 avg_last=-1.51%
      问题: 部分上榜股仍下跌, 因信号出现时SMX生命线角度过大 (向下)
  V5 (奖励模式, 失败): score = -rp_60d + rp_5d + max(0, 0.5-abs(s5))*2
      问题: bonus 越大收益不单调递增, 奖励模式不是最优 (见 10_v5_smx_pattern_validation.py)
  V5g (惩罚模式): score = -rp_60d + rp_5d - max(0, abs(s5)-0.3)*3
      跨期 top20 avg_last=+0.49%, big_dn=10.3%; 7月 avg_last=+1.94%, big_dn=5.0%
      问题: 仅SMX单因子, 未利用33因子共振
  V6d (强共振硬过滤+加权, 生产版本): V5g + (mdi_el OR rsi1_eh OR jzd_tdn) 硬过滤
      跨期 top20 avg_last=+0.85%, big_dn=3.2%; 7月 avg_last=+5.08%, big_dn=1.2%
      特性: 宁缺毋滥, 候选数随市场状态自然波动 (下跌末期多, 牛市/温和市少)
  V6e (分层选股, 回退): V5g 候选池 + 强共振加权 + Tier1/Tier2 分层
      跨期 top20 avg_last=+0.18%, big_dn=4.8%; 7月 avg_last=+2.83%, big_dn=3.1%
      问题: Tier2 V5g基础补足稀释了Tier1强共振优势, 表现弱于V6d, 已回退

V6d 设计 (宁缺毋滥, 不强求每天选满 20 只):
  核心思路: 仅当强共振事件触发时才入选, 候选数少但质量高

  V6d 硬过滤 (V5g 全部条件 + 强共振 OR 过滤):
    1. bear_align = True (close < ma20 < ma60, 持续下跌趋势)
    2. rp_60d <= -0.05 (60日跌幅至少5%, 前期超跌)
    3. rp_5d >= 0 (5日开始反弹, 排除仍在下跌的股票)
    4. lb_el = True (布林下轨超跌, lb <= rolling p10)
    5. close_vs_smx >= -1 (close接近SMX生命线, 即将突破)
    6. (mdi_el OR rsi1_eh OR jzd_tdn) 强共振事件至少触发一个

  V6d 评分公式 (V5g score + 强共振加权):
    base_score = -rp_60d + rp_5d - max(0, abs(smx_slope_5) - 0.3) * 3
    resonance_bonus = 1.5 * mdi_el + 1.0 * rsi1_eh + 0.8 * jzd_tdn
    final_score = base_score + resonance_bonus (> 0 才入选)

  候选数稀疏说明 (这是设计特性, 不是bug):
    - 强共振事件 (mdi历史极低 / rsi1历史极高 / jzd下降) 只在特定市场状态触发
    - 下跌末期/震荡市: 候选较多 (10-20只/天)
    - 牛市/温和市/加速下跌初期: 候选稀少 (0-5只/天), 部分日期可能无候选
    - 部分日期只有3-5只甚至0只: 表示当日缺乏强共振信号, 不应强行选股

SMX生命线 (通达信公式):
  日均价:=(C*3+H+L+O)/6;
  SA1:=MA(C,5); JUNJ:=IF(C>SA1,L,H);
  ED1:=(-2*REF(JUNJ,2)+REF(JUNJ,1)+2*JUNJ);
  JF1:=SMA(SMA(ED1,3,1),3,1);
  XAM1:=FLOOR(((JF1-MA(JF1,5))/MA(JF1,5)*100)/5);
  生命线:SMA(SMA((EMA(日均价,ABS(5-XAM1))),3,1),3,1);

输出格式 (与 v4/v8/range_v11 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

OUTPUT_PATH = OUTPUT_DIR / "reversal_top20.parquet"

# ============== 物种配置 V6e ==============

SPECIES_ID = "SP_REVERSAL"
SOURCE = "reversal"

# 因子集 (V4-l 需要 lb 计算布林下轨超跌; V6e 需要 mdi/rsi1/jzd 计算强共振事件)
FACTORS = ["lb"]
RESONANCE_FACTORS = ["mdi", "rsi1", "jzd"]  # V6e 强共振事件所需因子
# DXQR/ZLCC 因子 (用于状态信号加分)
SIGNAL_FACTORS = ["qd", "sd", "jqd", "jsd", "zl1", "zl2", "zl3", "zl6", "zl12"]
ALL_REQUIRED_FACTORS = list(set(FACTORS + RESONANCE_FACTORS + SIGNAL_FACTORS))
ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# V4-l 硬过滤阈值
RP_60D_MAX = -0.05  # 60日跌幅至少5%
RP_5D_MIN = 0.0     # 5日收益>=0 (开始反弹)

# V5 SMX 生命线过滤阈值
CLOSE_VS_SMX_MIN = -1.0  # close 相对 SMX 偏离 >= -1% (close 接近生命线, 即将突破)
# V5g 评分公式 (数据验证最优, 10_v5_smx_pattern_validation.py):
#   当 abs(smx_slope_5) > 0.3 时线性惩罚 (惩罚系数 3), 让 top20 避开大角度股票
#   保护平稳股票 (abs<=0.3) 不被惩罚
#   7月验证: V5 current -0.19% → V5g +1.94%, big_dn 12.5% → 5.0%
SMX_PENALTY_THRESHOLD = 0.3  # abs(smx_slope_5) > 0.3 时开始惩罚
SMX_PENALTY_COEF = 3.0        # 惩罚系数

# V6d 强共振事件配置 (来自 12_v6_factor_resonance_explore.py + 13_v6_resonance_design_test.py)
# 跨期+7月数据驱动发现: 这3个事件在V5g候选池上共振效果最强
# 数据验证 (24,090候选, 跨期10期+7月):
#   mdi_extreme_low:   跨期Δ+2.63% / 7月Δ+3.20% (双Top10, big_dn 3.4%/0.0%)
#   rsi1_extreme_high: 跨期Δ+2.80% / 7月 (跨期样本363, big_dn 8.5%)
#   jzd_trend_dn:      7月Δ+3.28% (7月样本519, big_dn 1.0%)
# V6d 实际 top20 验证 (replay, 14_v6d_replay_validation.py):
#   跨期: V5g +0.49% → V6d +0.85%, big_dn 10.3% → 3.2% (实际大幅优于预测)
#   7月:  V5g +1.94% → V6d +5.08%, big_dn 5.0% → 1.2% (实际大幅优于预测)
# V6d 采用 OR 硬过滤 + 加权, 候选数稀疏是设计特性 (宁缺毋滥)
# V6e 曾尝试分层选股补足候选, 但 Tier2 稀释优势表现下降, 已回退至 V6d
STRONG_RESONANCE_EVENTS = [
    # (event_name, factor, event_type, weight)
    # event_type: el=extreme_low, eh=extreme_high, tdn=trend_dn
    ("mdi_el",  "mdi",  "el",  1.5),   # MDI历史极低 (空头能量枯竭)
    ("rsi1_eh", "rsi1", "eh",  1.0),   # RSI1历史极高 (相对强度转强)
    ("jzd_tdn", "jzd",  "tdn", 0.8),   # JZD下降 (主力资金出货减弱)
]

TOP_N = 20
WARMUP_DAYS = 200


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/reversal.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.
    """
    global RP_60D_MAX, RP_5D_MIN, CLOSE_VS_SMX_MIN
    global SMX_PENALTY_THRESHOLD, SMX_PENALTY_COEF, TOP_N

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("reversal")
        RP_60D_MAX = params.get("rp_60d_max", RP_60D_MAX)
        RP_5D_MIN = params.get("rp_5d_min", RP_5D_MIN)
        CLOSE_VS_SMX_MIN = params.get("close_vs_smx_min", CLOSE_VS_SMX_MIN)
        SMX_PENALTY_THRESHOLD = params.get("smx_penalty_threshold", SMX_PENALTY_THRESHOLD)
        SMX_PENALTY_COEF = params.get("smx_penalty_coef", SMX_PENALTY_COEF)
        TOP_N = params.get("top_n", TOP_N)
        return params
    except Exception:
        return {
            "rp_60d_max": RP_60D_MAX, "rp_5d_min": RP_5D_MIN,
            "close_vs_smx_min": CLOSE_VS_SMX_MIN,
            "smx_penalty_threshold": SMX_PENALTY_THRESHOLD,
            "smx_penalty_coef": SMX_PENALTY_COEF, "top_n": TOP_N,
        }


# 模块加载时同步一次参数
load_params()

# ============== SMX 生命线计算 (通达信公式 Python 实现) ==============

def sma_tdx_np(x: np.ndarray, n: int, m: int = 1) -> np.ndarray:
    """通达信SMA: Y = (M*X + (N-M)*Y_prev) / N, 递推实现"""
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and np.isnan(x[first_valid]):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    alpha = m / n
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]):
            y[i] = y[i-1]
        else:
            y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def ema_tdx_np(x: np.ndarray, n: int) -> np.ndarray:
    """通达信EMA: Y = (2*X + (N-1)*Y_prev) / (N+1)"""
    if n < 1:
        n = 1
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and np.isnan(x[first_valid]):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    alpha = 2.0 / (n + 1)
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]):
            y[i] = y[i-1]
        else:
            y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def ema_tdx_dynamic_np(x: np.ndarray, n_arr: np.ndarray) -> np.ndarray:
    """动态周期EMA: 每个bar的周期由n_arr给出 (用于SMX的ABS(5-XAM1))"""
    if len(x) == 0:
        return x.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_arr = np.asarray(n_arr, dtype=np.float64)
    y = np.full_like(x, np.nan, dtype=np.float64)
    first_valid = 0
    while first_valid < len(x) and (np.isnan(x[first_valid]) or np.isnan(n_arr[first_valid])):
        first_valid += 1
    if first_valid >= len(x):
        return y
    y[first_valid] = x[first_valid]
    for i in range(first_valid + 1, len(x)):
        if np.isnan(x[i]) or np.isnan(n_arr[i]):
            y[i] = y[i-1]
            continue
        n = max(1, int(abs(n_arr[i])))
        alpha = 2.0 / (n + 1)
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y


def compute_smx(close, high, low, open_):
    """计算生命线SMX (单只股票的时间序列)

    通达信公式:
      日均价:=(C*3+H+L+O)/6;
      SA1:=MA(C,5); JUNJ:=IF(C>SA1,L,H);
      ED1:=(-2*REF(JUNJ,2)+REF(JUNJ,1)+2*JUNJ);
      JF1:=SMA(SMA(ED1,3,1),3,1);
      XAM1:=FLOOR(((JF1-MA(JF1,5))/MA(JF1,5)*100)/5);
      生命线:SMA(SMA((EMA(日均价,ABS(5-XAM1))),3,1),3,1);
    """
    close = np.asarray(close, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    open_ = np.asarray(open_, dtype=np.float64)

    # 1. 日均价
    avg_price = (close * 3 + high + low + open_) / 6.0

    # 2. SA1 = MA(C, 5)
    sa1 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        sa1[i] = close[i-4:i+1].mean()

    # 3. JUNJ = IF(C > SA1, L, H); 当 sa1 无效时用 close 作为默认
    junj = np.where(np.isnan(sa1), close, np.where(close > sa1, low, high))

    # 4. ED1 = -2*REF(JUNJ,2) + REF(JUNJ,1) + 2*JUNJ
    ed1 = np.full_like(close, np.nan)
    for i in range(2, len(close)):
        ed1[i] = -2 * junj[i-2] + junj[i-1] + 2 * junj[i]

    # 5. JF1 = SMA(SMA(ED1, 3, 1), 3, 1)
    ed1_filled = np.where(np.isnan(ed1), 0.0, ed1)
    sma_inner = sma_tdx_np(ed1_filled, 3, 1)
    jf1 = sma_tdx_np(sma_inner, 3, 1)

    # 6. XAM1 = FLOOR(((JF1 - MA(JF1, 5)) / MA(JF1, 5) * 100) / 5)
    ma_jf1_5 = np.full_like(close, np.nan)
    for i in range(4, len(close)):
        ma_jf1_5[i] = jf1[i-4:i+1].mean()

    pct = (jf1 - ma_jf1_5) / np.where(ma_jf1_5 == 0, np.nan, ma_jf1_5) * 100
    xam1 = np.floor(pct / 5)
    xam1 = np.where(np.isnan(xam1), 0.0, xam1)

    # 7. 生命线 = SMA(SMA(EMA(日均价, ABS(5 - XAM1)), 3, 1), 3, 1)
    n_ema_arr = np.abs(5 - xam1)
    ema_out = ema_tdx_dynamic_np(avg_price, n_ema_arr)
    sma1 = sma_tdx_np(ema_out, 3, 1)
    smx = sma_tdx_np(sma1, 3, 1)

    return smx


def add_smx(df):
    """按 symbol 分组计算 SMX 生命线 + 角度特征

    输出列:
      smx: 生命线值
      _smx_slope_5: 5日SMX变化率(%) — 越接近0越平稳
      _smx_slope_3: 3日SMX变化率(%)
      _smx_slope_10: 10日SMX变化率(%)
      _close_vs_smx: close相对SMX的偏离(%) — >=-1 表示 close 接近或突破SMX
    """
    print(f"  计算 SMX 生命线...")
    df = df.sort(["symbol", "date"])

    symbols = df["symbol"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    opens = df["open"].to_numpy()

    smx_arr = np.full(len(closes), np.nan, dtype=np.float64)

    # 找每个 symbol 的边界 (已按 symbol 排序)
    sym_change = np.where(symbols[:-1] != symbols[1:])[0] + 1
    sym_starts = np.concatenate([[0], sym_change])
    sym_ends = np.concatenate([sym_change, [len(symbols)]])

    for s, e in zip(sym_starts, sym_ends):
        smx = compute_smx(closes[s:e], highs[s:e], lows[s:e], opens[s:e])
        smx_arr[s:e] = smx

    df = df.with_columns(pl.Series("smx", smx_arr, dtype=pl.Float64))

    # 计算 SMX 角度/斜率
    df = df.with_columns([
        ((pl.col("smx") / pl.col("smx").shift(5).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_5"),
        ((pl.col("smx") / pl.col("smx").shift(3).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_3"),
        ((pl.col("smx") / pl.col("smx").shift(10).over("symbol") - 1.0) * 100.0).cast(pl.Float32).alias("_smx_slope_10"),
        ((pl.col("close") / pl.col("smx") - 1.0) * 100.0).cast(pl.Float32).alias("_close_vs_smx"),
    ])
    return df


# ============== 工具函数 ==============

def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_cs_and_ohlcv(start_date, end_date, warmup_days=WARMUP_DAYS):
    """加载 CS 因子 + 完整 OHLCV"""
    warmup_start = start_date - timedelta(days=warmup_days)
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    # V6d: 加载 lb + mdi/rsi1/jzd (共振事件所需)
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_REQUIRED_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_REQUIRED_FACTORS})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    # 关键: 必须按 (symbol, date) 排序, 否则 rolling_mean().over("symbol") 等
    # 窗口函数会基于错误的行顺序计算, 导致 predict (单日) 和 replay (整月) 结果不一致
    df = df.sort(["symbol", "date"])
    del ohlcv, cs
    gc.collect()
    return df


def add_rolling_quantiles(df):
    """计算 rolling 分位 + 均线 + rp + bear_align + lb_el + V6d 共振因子分位"""
    # Rolling 分位 (lb 用于布林下轨超跌)
    exprs = []
    for factor in FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
        ])
    # V6d 共振因子 rolling 分位 (mdi: p10, rsi1: p90, jzd: delta)
    for factor in RESONANCE_FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{factor}"),
        ])
    df = df.with_columns(exprs)

    # 均线 + rp + bear_align + bull_align
    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])
    # bear_align: close < ma20 < ma60 (持续下跌趋势)
    df = df.with_columns(
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align")
    )
    # bull_align: close > ma5 > ma20 > ma60
    df = df.with_columns(
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align")
    )
    # lb_el: 布林下轨超跌 (lb <= rolling p10)
    df = df.with_columns(
        ((pl.col("d_lb") <= pl.col("_p10_lb"))
         & pl.col("d_lb").is_not_null() & pl.col("_p10_lb").is_not_null()).alias("_lb_el")
    )
    # V6d 共振事件 (3个强共振事件)
    # mdi_extreme_low: MDI <= rolling p10 (空头能量枯竭)
    df = df.with_columns(
        ((pl.col("d_mdi") <= pl.col("_p10_mdi"))
         & pl.col("d_mdi").is_not_null() & pl.col("_p10_mdi").is_not_null()).alias("_res_mdi_el")
    )
    # rsi1_extreme_high: RSI1 >= rolling p90 (相对强度转强)
    df = df.with_columns(
        ((pl.col("d_rsi1") >= pl.col("_p90_rsi1"))
         & pl.col("d_rsi1").is_not_null() & pl.col("_p90_rsi1").is_not_null()).alias("_res_rsi1_eh")
    )
    # jzd_trend_dn: JZD 日diff < 0 (主力资金出货减弱)
    df = df.with_columns(
        ((pl.col("_delta_jzd") < 0) & pl.col("_delta_jzd").is_not_null()).alias("_res_jzd_tdn")
    )
    return df


def compute_market_regime(df):
    """计算每日市场 regime (无前视), 加到 df 的 regime 列

    基于全市场中位数 close + MA20/MA60 + 5日收益 (与 smart_gated 系列一致):
      - panic:   ret5 < -3%
      - bear:    ma20 < ma60 AND ret5 < -1%
      - bull:    ma20 > ma60 AND ret5 > 0
      - sideways: 其他
    """
    daily = df.group_by("date", maintain_order=True).agg(pl.col("close").median().alias("mc"))
    daily = daily.sort("date").with_columns(
        pl.col("mc").rolling_mean(20).alias("ma20"),
        pl.col("mc").rolling_mean(60).alias("ma60"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).alias("ret5"),
    )
    regime = (pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
              .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
              .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
              .otherwise(pl.lit("sideways")))
    daily = daily.with_columns(regime.alias("regime")).select(["date", "regime"])
    return df.join(daily, on="date", how="left")


def compute_scores(df, target_dates):
    """计算 V6d-Adaptive 物种评分 (分regime自适应)

    V6d-Adaptive (基于52/54号研究, 用户原则: 任何市场都有逆势反弹股):
      - 严格层 (bear/panic 日, tier=1): 保持 V6d 严格条件 (宁缺毋滥, 保住已验证优势)
          bear_align + rp_60d<=-5% + rp_5d>=0 + lb_el + close_vs_smx>=-1 + 强共振OR + score>0
      - 相对层 (全regime, tier=0, 严格候选不足时兜底): 相对超跌池 (任何市场都有候选)
          个股自身120日 _rp_5d <= p25 (相对超跌)
          + _daily_ret>0 AND _ret_2d>0 (反弹确认)
          + close>3
      两层共用 V6d 评分 (V5g base_score + 强共振加权) 排序, 严格层优先

    V6d 原始设计 (宁缺毋滥, 不强求每天选满 20 只):
      V5g 候选池 + 强共振事件 (mdi_el OR rsi1_eh OR jzd_tdn) 硬过滤 + 加权
      跨期 top20: avg_last=+0.85%, big_dn=3.2% (实际replay)
      7月 top20:  avg_last=+5.08%, big_dn=1.2% (实际replay)

    V6d 硬过滤 (V5g 全部条件 + 强共振 OR 过滤):
      1. bear_align = True (close < ma20 < ma60, 持续下跌趋势)
      2. rp_60d <= -0.05 (60日跌幅至少5%, 前期超跌)
      3. rp_5d >= 0 (5日开始反弹, 排除仍在下跌的股票)
      4. lb_el = True (布林下轨超跌, lb <= rolling p10)
      5. close_vs_smx >= -1 (close 接近 SMX 生命线, 即将突破)
      6. (mdi_el OR rsi1_eh OR jzd_tdn) 强共振事件至少触发一个

    V6d 评分公式 (V5g score + 强共振加权):
      base_score = -rp_60d + rp_5d - max(0, abs(smx_slope_5) - 0.3) * 3
      resonance_bonus = 1.5 * mdi_el + 1.0 * rsi1_eh + 0.8 * jzd_tdn
      final_score = base_score + resonance_bonus (> 0 才入选)

    V6d 选股: 按 (date, final_score) 排序, 每日 top20 (候选不足时自然少于 20)
    """
    # === 分regime自适应 (V6d-Adaptive) ===
    # 用户原则: 无论市场形态, 都存在逆势反弹股, 不应只在下跌市场选股。
    #  - bear/panic: 保持 V6d 严格条件 (宁缺毋滥, 保住已验证优势)
    #  - bull/sideways: 相对超跌池 + 当日反弹 + 布林下轨 (任何市场都有候选)
    # 相对特征 + regime 需在过滤前计算 (依赖完整历史 rolling)

    # 当日/2日收益 (相对池反弹确认)
    df = df.with_columns([
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("_daily_ret"),
        ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("_ret_2d"),
    ])
    # 相对超跌分位 (个股自身120日 _rp_5d 的 p25)
    df = df.with_columns(
        pl.col("_rp_5d").rolling_quantile(0.25, window_size=ROLL_WINDOW).over("symbol")
        .cast(pl.Float32).alias("_rp_5d_q25")
    )
    # 抗跌信号: 全市场中位数日收益 (无前视, 用于筛选跑赢大盘的逆势抗跌股)
    mkt_mdret = df.group_by("date", maintain_order=True).agg(
        pl.col("_daily_ret").median().alias("_mkt_mdret")
    )
    df = df.join(mkt_mdret, on="date", how="left")
    # 市场 regime (无前视)
    df = compute_market_regime(df)

    # 过滤到目标日期
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    # === 强共振 OR (mdi_el / rsi1_eh / jzd_tdn 至少触发一个) ===
    has_resonance = pl.lit(False)
    for event_name, factor, event_type, weight in STRONG_RESONANCE_EVENTS:
        if event_type == "el":
            col = f"_res_{factor}_el"
        elif event_type == "eh":
            col = f"_res_{factor}_eh"
        elif event_type == "tdn":
            col = f"_res_{factor}_tdn"
        else:
            continue
        if col in df.columns:
            has_resonance = has_resonance | pl.col(col)

    # 分regime两层过滤 (质量优先 + 覆盖保障)
    # 严格层 (bear/panic): V6d 严格条件, 质量优先 (保住已验证优势)
    strict_candidates = df.filter(
        (pl.col("_bear_align")
         & (pl.col("_rp_60d") <= RP_60D_MAX)
         & (pl.col("_rp_5d") >= RP_5D_MIN)
         & pl.col("_lb_el")
         & (pl.col("_close_vs_smx") >= CLOSE_VS_SMX_MIN)
         & has_resonance
         & (pl.col("close") > 3))  # 排除垃圾股 (<3元)
    ).with_columns(pl.lit(1).alias("_sel_tier"))
    # 相对层 (全regime, 严格候选不足时兜底): 相对超跌 + 反弹确认 + 抗跌 (任何市场都有候选)
    # 抗跌信号: 当日涨幅 >= 全市场中位数日收益, 体现"不跟随大盘下跌"的逆势优势
    rel_candidates = df.filter(
        ((pl.col("_rp_5d") <= pl.col("_rp_5d_q25"))   # 相对超跌 (自身120日p25)
         & (pl.col("_daily_ret") > 0)                  # 当日反弹
         & (pl.col("_ret_2d") > 0)                     # 反弹持续2天 (确认反弹成功)
         & (pl.col("_daily_ret") >= pl.col("_mkt_mdret"))  # 跑赢大盘 (抗跌/逆势)
         & (pl.col("close") > 3))
    ).with_columns(pl.lit(0).alias("_sel_tier"))

    if strict_candidates.is_empty() and rel_candidates.is_empty():
        return pl.DataFrame()

    # 合并: 严格层优先 (tier=1 排前), 同tier内按 final_score 排序 (评分在下方计算)
    df = pl.concat([strict_candidates, rel_candidates], how="diagonal_relaxed")
    df = df.unique(subset=["date", "symbol"], keep="first")  # 严格层优先 (先concat)
    if df.is_empty():
        return pl.DataFrame()

    # === V6d 评分公式: V5g score + 强共振加权 ===
    smx_penalty = (
        pl.when(pl.col("_smx_slope_5").abs() > SMX_PENALTY_THRESHOLD)
        .then((pl.col("_smx_slope_5").abs() - SMX_PENALTY_THRESHOLD) * SMX_PENALTY_COEF)
        .otherwise(0.0)
    ).cast(pl.Float32)
    base_score = (-pl.col("_rp_60d") + pl.col("_rp_5d") - smx_penalty).cast(pl.Float32)

    # V6d 强共振加权
    resonance_bonus = pl.lit(0.0)
    for event_name, factor, event_type, weight in STRONG_RESONANCE_EVENTS:
        if event_type == "el":
            col = f"_res_{factor}_el"
        elif event_type == "eh":
            col = f"_res_{factor}_eh"
        elif event_type == "tdn":
            col = f"_res_{factor}_tdn"
        else:
            continue
        if col in df.columns:
            resonance_bonus = resonance_bonus + pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(pl.lit(0.0))

    df = df.with_columns(
        (base_score + resonance_bonus).cast(pl.Float32).alias("final_score")
    )

    # 分层质量门: 严格层要求 score>0 (V6d 已验证), 相对层为覆盖保障不做 score 过滤
    df = df.filter(
        ((pl.col("_sel_tier") == 1) & (pl.col("final_score") > 0))
        | (pl.col("_sel_tier") == 0)
    )

    # 选股: 严格层优先 (tier=1), 同tier内按 final_score 排序, 每日 top20
    df = df.sort(["date", "_sel_tier", "final_score"], descending=[False, True, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    df = df.drop("_sel_tier")

    return df.select(["date", "symbol", "final_score"])


def _format_top20(topn_df):
    if topn_df.is_empty():
        return pl.DataFrame()
    name_map = SymbolNameMap.get_name_map()
    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )
    topn_df = topn_df.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    ])
    topn_df = topn_df.rename({"final_score": "score"})
    # 排序: score 降序
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


# ============== 单日预测 ==============

def predict_reversal(date_key, n=20):
    # 同步自动进化参数
    load_params()
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None
    df = add_rolling_quantiles(df)
    df = add_smx(df)
    scored = compute_scores(df, [target_dt])
    if scored.is_empty():
        return None
    # DXQR/ZLCC 状态信号加分
    from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
    scored = apply_dxqr_zlcc_signals(scored, df, target_dt, "final_score",
                                      daily_prefix="d_", m60_prefix="m60_")
    del df
    gc.collect()
    result = _format_top20(scored)
    if n > 0 and len(result) > n:
        result = result.head(n)
    return result


# ============== 全量 Replay ==============

def replay_reversal(start_date=None, end_date=None):
    # 同步自动进化参数
    load_params()
    print(f"  reversal 参数: rp_60d_max={RP_60D_MAX}, rp_5d_min={RP_5D_MIN}, "
          f"close_vs_smx_min={CLOSE_VS_SMX_MIN}, smx_penalty={SMX_PENALTY_THRESHOLD}/{SMX_PENALTY_COEF}, "
          f"top_n={TOP_N}")
    # 扫描 CS 文件以确定可用交易日 (从 2022-01 开始, 支持 4+ 年全量 replay)
    scan_start = date.fromisoformat(start_date) if start_date else date(2022, 1, 1)
    scan_end = date.fromisoformat(end_date) if end_date else date.today()
    cs_files = _list_parquet_files(scan_start, scan_end, CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df = pl.read_parquet(f, columns=["date"])
            for d in df["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(all_dates)
    if start_date:
        sd = date.fromisoformat(start_date)
        all_dates = [d for d in all_dates if d >= sd]
    if end_date:
        ed = date.fromisoformat(end_date)
        all_dates = [d for d in all_dates if d <= ed]
    if not all_dates:
        return pl.DataFrame()

    print(f"  Replay 范围: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} 交易日")

    # 按月分块
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    all_topn = []
    chunk_num = 0
    for (yr, mo) in sorted(month_to_dates.keys()):
        chunk_dates = month_to_dates[(yr, mo)]
        chunk_start = date(yr, mo, 1)
        chunk_end = date(yr, 12, 31) if mo == 12 else date(yr, mo + 1, 1) - timedelta(days=1)

        chunk_num += 1
        print(f"\n  [Chunk {chunk_num}] {yr}-{mo:02d} ({len(chunk_dates)} 交易日)")

        df = load_cs_and_ohlcv(chunk_start, chunk_end, WARMUP_DAYS)
        if df.is_empty():
            continue

        df = add_rolling_quantiles(df)
        df = add_smx(df)
        scored = compute_scores(df, chunk_dates)

        # DXQR/ZLCC 状态信号加分
        if not scored.is_empty():
            from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
            scored = apply_dxqr_zlcc_signals(scored, df, None, "final_score",
                                              daily_prefix="d_", m60_prefix="m60_")

        if not scored.is_empty():
            all_topn.append(scored)
            n_days = scored["date"].n_unique()
            print(f"    候选: {len(scored):,} 行 ({n_days} 天)")

        del df
        gc.collect()

    if not all_topn:
        return pl.DataFrame()

    topn_all = pl.concat(all_topn, how="diagonal_relaxed")
    print(f"\n  总候选: {len(topn_all):,} 行, {topn_all['date'].n_unique()} 天")

    topn_all = topn_all.sort(["date", "final_score"], descending=[False, True])
    topn_all = topn_all.group_by("date", maintain_order=True).head(TOP_N)

    result = _format_top20(topn_all)
    return result


# ============== 上榜天数 ==============

def add_listing_days(df):
    if df.is_empty():
        return df
    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])
    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)
    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        hist = history.get(sym, {dk})
        recent = [x for x in sorted_dates if x <= dk][-20:]
        total = sum(1 for x in recent if x in hist)
        consecutive = 0
        for x in reversed(recent):
            if x in hist:
                consecutive += 1
            else:
                break
        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })
    for col in ("is_new", "consecutive_days", "total_days"):
        if col in df.columns:
            df = df.drop(col)
    df = df.join(listing_df, on=["symbol", "date"], how="left")
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])
    return df


def save_top20(topn_df, output_path=None):
    if output_path is None:
        output_path = OUTPUT_PATH
    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        date_key = sys.argv[1].replace("-", "")
        print(f"测试 predict_reversal({date_key})...")
        result = predict_reversal(date_key, n=20)
        if result is not None:
            print(result)
        else:
            print("无输出")
