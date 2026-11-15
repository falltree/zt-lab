"""pattern_advisor — 个股形态分析 + 四档交易策略建议

目标:
  基于现有数据 (raw 日线 OHLCV + CS 缓存33因子 + 市场 regime),
  判断一只股票当前处于什么形态, 并给出四档交易策略建议:
    buy(买入) / hold(持股) / sell(卖出) / wait(等待)
  每只股票每日最多保留 2 个形态 (主形态 + 次形态, 跨家族), 附置信度和因子依据.

形态体系 (12 形态, 4 家族, 融合已验证物种研究):
  trend     : PT_TREND_UP(上升趋势) / PT_TREND_DN(下降趋势) / PT_RANGE(横盘震荡)
  reversal  : PT_V_REVERSAL(V型反转) / PT_CONTRARIAN(逆势抗跌) / PT_OVERSOLD_BOUNCE(超跌反弹)
              / PT_RANGE_LAUNCH(震荡启动)
  volume    : PT_VOL_BREAKOUT(放量突破) / PT_VOL_DIVERGE(量价背离) / PT_SHRINK_PULLBACK(缩量回调)
  state     : PT_OVERBOUGHT(超买) / PT_OVERSOLD(超卖)

数据来源:
  - storage/cs/daily      (33因子: pdi/mdi/adx/qd/sd/zd/jqd/jsd/jzd/zl1..12/rsi1..3/k/d/j/
                             vol/mavol5/mavol35/adtm/mb/ub/lb/bb/band_width/dif/dea/macd/cci)
  - storage/cs/min60      (60min EOD 15:00, 同日线因子)
  - storage/raw/daily     (open/high/low/close/volume/amount)

复用:
  - vtype_species: load_cs_min60_close / add_rolling_quantiles / compute_market_regime / _daily_state_mask
  - signal_library: add_divergence_events (L1背离×13 + multi_div)

用法:
  from sandbox.experiments.pattern_advisor import predict, analyze_symbol, replay, backtest
  df = predict("20260904")            # 当日各文明top20上榜股的四档建议
  row = analyze_symbol("600000", "20260904")   # 单股单日查询
  bt = backtest("2022-01-01")         # 形态×action×regime 的 T+5/T+10 回测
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

from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from engines.universe.symbol_name_map import SymbolNameMap

# 复用 vtype_species 的状态工具
from sandbox.experiments.vtype_species import (
    Z_P10,
    Z_P30,
    Z_P70,
    Z_P90,
)
from sandbox.experiments.signal_library import add_divergence_events

# 三层市场视角整合: 指数驱动 regime + 行业/概念板块势能
from sandbox.experiments import board_context

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
PRED_DIR = PROJECT_ROOT / "storage" / "predictions" / "pattern_advisor"

ROLL_WINDOW = 120
WARMUP_DAYS = 300  # 120日滚动窗口 + 60日MA + 60min 20日窗口 足够, 缩短回测加载量
TOP_N = 20

# 个股实时分析磁盘缓存 (analyze_symbol): 按 symbol+date 落盘, 源数据 mtime 签名失效
ANALYZE_CACHE_DIR = PROJECT_ROOT / "storage" / "cache" / "analyze_symbol"

# 全部 33 个已验证因子 (与 CS 缓存列一致)
ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]
DAILY_FACTORS = ALL_FACTORS

# ============== 形态定义 ==============
# 每形态: id, 名称, 家族, 默认策略, 优先级类 (卖出4>买入3>持股2>等待1/0)
PATTERN_DEFS = {
    "PT_TREND_UP":        {"name": "上升趋势", "family": "trend",    "action": "hold", "priority": 2},
    "PT_TREND_DN":        {"name": "下降趋势", "family": "trend",    "action": "wait", "priority": 1},
    "PT_RANGE":           {"name": "横盘震荡", "family": "trend",    "action": "wait", "priority": 0},
    "PT_V_REVERSAL":      {"name": "V型反转",  "family": "reversal", "action": "buy",  "priority": 3},
    "PT_CONTRARIAN":      {"name": "逆势抗跌", "family": "reversal", "action": "buy",  "priority": 3},
    "PT_OVERSOLD_BOUNCE": {"name": "超跌反弹", "family": "reversal", "action": "buy",  "priority": 3},
    "PT_RANGE_LAUNCH":    {"name": "震荡启动", "family": "reversal", "action": "buy",  "priority": 3},
    "PT_VOL_BREAKOUT":    {"name": "放量突破", "family": "volume",   "action": "buy",  "priority": 3},
    "PT_VOL_DIVERGE":     {"name": "量价背离", "family": "volume",   "action": "sell", "priority": 4},
    "PT_SHRINK_PULLBACK": {"name": "缩量回调", "family": "volume",   "action": "hold", "priority": 2},
    "PT_OVERBOUGHT":      {"name": "超买",     "family": "state",    "action": "wait", "priority": 4},
    "PT_OVERSOLD":        {"name": "超卖",     "family": "state",    "action": "wait", "priority": 0},
}

# 通过回测验证的形态白名单 (P0 回测后填充)
# 2022-2026 全量回测结论: 买入形态全正超额 (V_REVERSAL +4.03%/RANGE_LAUNCH +1.90%/CONTRARIAN +1.70%);
#   卖出形态 bear 下 T+10 转负 (VOL_DIVERGE -1.14%, OVERBOUGHT -0.66%, win<44%);
#   板块势能增量: 强板块买入超额显著更高, 弱板块拖累 (OVERSOLD_BOUNCE weak 转负 -1.10%)
ACTIVE_PATTERNS = set(PATTERN_DEFS.keys())

# 形态条件权重 (置信度 = clip(Σ命中条件权重, 0, 1))
PATTERN_CONDITIONS = {
    "PT_TREND_UP": [
        ("_bull_align", 0.40, "均线多头排列(close>ma5>ma20>ma60)"),
        ("_adx_gt25", 0.25, "ADX>25趋势确认"),
        ("_pdi_gt_mdi", 0.15, "PDI>MDI多方主导"),
        ("_rp20_gt0", 0.20, "20日收益为正"),
    ],
    "PT_TREND_DN": [
        ("_bear_align", 0.40, "均线空头排列(close<ma20<ma60)"),
        ("_adx_gt25", 0.25, "ADX>25趋势确认"),
        ("_mdi_gt_pdi", 0.15, "MDI>PDI空方主导"),
        ("_rp20_lt0", 0.20, "20日收益为负"),
    ],
    "PT_RANGE": [
        ("_adx_lt20", 0.45, "ADX<20无趋势"),
        ("_bb_narrow", 0.30, "布林带收窄"),
        ("_rp20_small", 0.25, "20日振幅<8%"),
    ],
    "PT_V_REVERSAL": [
        ("_pre5_deep", 0.20, "5日深跌<=-5%"),
        ("_daily_strong", 0.25, "当日强反弹>3%"),
        ("_pre20_deep", 0.15, "20日深跌<=-10%"),
        ("_vol_decline", 0.10, "缩量反弹"),
        ("_zl1_flip", 0.15, "ZL1翻转向上"),
        ("_m_jqd_decline", 0.15, "60min JQD减弱"),
    ],
    "PT_CONTRARIAN": [
        ("_bear_align", 0.25, "均线空头排列"),
        ("_rp60_deep", 0.20, "60日超跌<=-5%"),
        ("_rp5_flat", 0.15, "5日止跌回升"),
        ("_lb_el", 0.15, "布林下轨超跌"),
        ("_resonance", 0.25, "强共振事件"),
    ],
    "PT_OVERSOLD_BOUNCE": [
        ("_pre5_q25", 0.30, "5日收益<=自身120日p25(相对超跌)"),
        ("_yang_line", 0.25, "阳线(close>open)"),
        ("_ret2_pos", 0.25, "反弹持续2天"),
        ("_close_gt_ma5", 0.20, "收盘站上5日线"),
    ],
    "PT_RANGE_LAUNCH": [
        ("_hi20_break", 0.30, "突破20日新高"),
        ("_vol_surge2", 0.30, "强放量(>2倍5日均量)"),
        ("_yang_line", 0.20, "阳线"),
        ("_ret2_pos", 0.20, "反弹持续2天"),
    ],
    "PT_VOL_BREAKOUT": [
        ("_hi60_break", 0.35, "突破60日新高"),
        ("_vol_surge2", 0.35, "强放量(>2倍5日均量)"),
        ("_yang_line", 0.15, "阳线"),
        ("_rp5_pos", 0.15, "5日收益为正"),
    ],
    "PT_VOL_DIVERGE": [
        ("_multi_div5", 0.55, "5+因子背离共振"),
        ("_rp20_gt0", 0.25, "20日上涨(顶部区)"),
        ("_vol_decline", 0.20, "缩量确认"),
    ],
    "PT_SHRINK_PULLBACK": [
        ("_below_ma5", 0.25, "收盘低于5日线"),
        ("_above_ma20", 0.25, "收盘高于20日线"),
        ("_shrink", 0.30, "缩量(vol<0.8*mavol5)"),
        ("_rp20_pos", 0.20, "20日收益为正(上升趋势回调)"),
    ],
    "PT_OVERBOUGHT": [
        ("_k_high", 0.25, "K>80"),
        ("_j_high", 0.25, "J>90"),
        ("_rsi_high", 0.25, "RSI1>=自身p90"),
        ("_cci_high", 0.25, "CCI>=自身p90"),
    ],
    "PT_OVERSOLD": [
        ("_k_low", 0.25, "K<20"),
        ("_j_low", 0.25, "J<10"),
        ("_rsi_low", 0.25, "RSI1<=自身p10"),
        ("_cci_low", 0.25, "CCI<=自身p10"),
    ],
}

# regime 置信度乘数 (来自 52/55 号研究)
REGIME_MULT = {
    "PT_V_REVERSAL": {"bull": 0.5},        # bull 下 V反转超额为负
    "PT_TREND_UP": {"panic": 0.7, "bear": 0.7},
    "PT_VOL_BREAKOUT": {"panic": 0.7, "bear": 0.7},
}


def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    """按月列举 start~end 范围内的 parquet 文件 (与 vtype_species 一致)"""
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


def load_cs_min60_close(start_date, end_date, warmup_days=WARMUP_DAYS, symbols=None):
    """加载日线 CS (完整33因子) + 60min EOD CS (完整33因子) + raw OHLCV

    自包含实现, 不依赖 vtype_species 的子集因子列表.
    60min 仅取 15:00 EOD 最后一根, 重命名为 m_{factor}.
    symbols 传入时在 parquet 读取阶段做谓词下推, 只读目标股票, 大幅减少 I/O.
    """
    warmup_start = start_date - timedelta(days=warmup_days)

    # 日线 CS (完整33因子)
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    lf = pl.scan_parquet(cs_files).select(["symbol", "date"] + ALL_FACTORS)
    lf = lf.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    daily_cs = lf.collect().rename({f: f"d_{f}" for f in ALL_FACTORS})

    # 60min EOD (15:00 最后一根, 完整33因子)
    m60_files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    m60_dfs = []
    if m60_files:
        lf = pl.scan_parquet(m60_files).select(["symbol", "datetime"] + ALL_FACTORS)
        lf = lf.filter((pl.col("datetime").dt.time() == _dtime(15, 0))
                       & (pl.col("datetime").dt.date() >= warmup_start)
                       & (pl.col("datetime").dt.date() <= end_date))
        if symbols:
            lf = lf.filter(pl.col("symbol").is_in(symbols))
        try:
            m60 = lf.collect()
            if not m60.is_empty():
                m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date")).drop("datetime")
                m60 = m60.rename({f: f"m_{f}" for f in ALL_FACTORS})
                m60_dfs.append(m60)
        except Exception:
            m60_dfs = []
    if not m60_dfs:
        return pl.DataFrame()
    min60_eod = pl.concat(m60_dfs, how="diagonal_relaxed")
    min60_eod = min60_eod.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    # raw OHLCV
    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    lf = pl.scan_parquet(raw_files).select(["symbol", "date", "open", "high", "low", "close", "volume"])
    lf = lf.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    raw = lf.collect()

    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    df = df.sort(["symbol", "date"])

    del daily_cs, min60_eod, raw
    gc.collect()
    return df


def _dtime(h, m):
    from datetime import time as dtime
    return dtime(h, m)


def add_rolling_quantiles_full(df: pl.DataFrame) -> pl.DataFrame:
    """为全部33因子 (日线+60min EOD) 添加 rolling 分位 p10/p30/p70/p90 + delta

    日线窗口 120, 60min 窗口 20 (与 vtype_species.add_rolling_quantiles 一致,
    但覆盖全部因子, 供形态判定使用).
    """
    exprs = []
    for f in ALL_FACTORS:
        c = pl.col(f"d_{f}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs += [
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{f}"),
        ]
        cm = pl.col(f"m_{f}")
        rm2 = cm.rolling_mean(20).over("symbol")
        rs2 = cm.rolling_std(20).over("symbol")
        exprs += [
            (rm2 + Z_P10 * rs2).cast(pl.Float32).alias(f"_m_p10_{f}"),
            (rm2 + Z_P30 * rs2).cast(pl.Float32).alias(f"_m_p30_{f}"),
            (rm2 + Z_P70 * rs2).cast(pl.Float32).alias(f"_m_p70_{f}"),
            (rm2 + Z_P90 * rs2).cast(pl.Float32).alias(f"_m_p90_{f}"),
            cm.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{f}"),
        ]
    return df.with_columns(exprs)


def add_pattern_features(df: pl.DataFrame) -> pl.DataFrame:
    """统一前置特征: 分位/均线/排列/收益/量能/突破/背离"""
    df = add_rolling_quantiles_full(df)
    # 三层市场视角: 指数驱动 regime + 行业/概念板块势能 (替换原全市场中位数 regime)
    df = board_context.add_board_context(df)
    df = board_context.compute_board_mult(df)
    # 板块/指数 33因子趋势 (regime 不可靠时自下而上选股依据)
    try:
        from sandbox.experiments.board_factors import add_board_trend_to
        df = add_board_trend_to(df)
    except Exception:
        pass
    df = add_divergence_events(df, prefix="d_")  # 因子列带 d_ 前缀

    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("_rp_5d"),
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0).cast(pl.Float32).alias("_rp_20d"),
        ((pl.col("close") / pl.col("close").shift(60).over("symbol")) - 1.0).cast(pl.Float32).alias("_rp_60d"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("_daily_ret"),
        ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("_ret_2d"),
    ])
    df = df.with_columns([
        (pl.col("close") > pl.col("open")).alias("_yang_line"),
        ((pl.col("close") < pl.col("_ma5")) & (pl.col("close") > pl.col("_ma20"))).alias("_below_ma5_above_ma20"),
    ])
    # 相对超跌分位 (个股自身120日 _rp_5d 的 p25)
    df = df.with_columns(
        pl.col("_rp_5d").rolling_quantile(0.25, window_size=ROLL_WINDOW).over("symbol")
        .cast(pl.Float32).alias("_q25_rp5")
    )
    return df


def compute_pattern_masks(df: pl.DataFrame) -> pl.DataFrame:
    """为 12 个形态生成布尔列 _pt_{id} + 各条件布尔列 (供评分)"""
    exprs = []

    # ---- 统一条件 (评分用) ----
    exprs += [
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20")) & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align"),
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align"),
        (pl.col("d_adx") > 25).alias("_adx_gt25"),
        (pl.col("d_adx") < 20).alias("_adx_lt20"),
        (pl.col("d_pdi") > pl.col("d_mdi")).alias("_pdi_gt_mdi"),
        (pl.col("d_mdi") > pl.col("d_pdi")).alias("_mdi_gt_pdi"),
        (pl.col("_rp_20d") > 0).alias("_rp20_gt0"),
        (pl.col("_rp_20d") < 0).alias("_rp20_lt0"),
        (pl.col("_rp_20d").abs() < 0.08).alias("_rp20_small"),
        (pl.col("d_band_width") <= pl.col("_d_p30_band_width")).alias("_bb_narrow"),
        (pl.col("_rp_5d") <= -0.05).alias("_pre5_deep"),
        (pl.col("_daily_ret") > 0.03).alias("_daily_strong"),
        (pl.col("_rp_20d") <= -0.10).alias("_pre20_deep"),
        ((pl.col("d_vol") < pl.col("d_vol").shift(1).over("symbol"))).alias("_vol_decline"),
        ((pl.col("d_zl1") > pl.col("d_zl1").shift(1).over("symbol"))).alias("_zl1_flip"),
        ((pl.col("m_jqd") < pl.col("m_jqd").shift(1).over("symbol"))).alias("_m_jqd_decline"),
        (pl.col("_rp_60d") <= -0.05).alias("_rp60_deep"),
        (pl.col("_rp_5d") >= 0).alias("_rp5_flat"),
        ((pl.col("d_lb") <= pl.col("_d_p10_lb"))).alias("_lb_el"),
        ((pl.col("d_mdi") <= pl.col("_d_p10_mdi"))
         | (pl.col("d_rsi1") >= pl.col("_d_p90_rsi1"))
         | (pl.col("_d_delta_jzd") < 0)).alias("_resonance"),
        (pl.col("_rp_5d") <= pl.col("_q25_rp5")).alias("_pre5_q25"),
        (pl.col("_ret_2d") > 0).alias("_ret2_pos"),
        (pl.col("close") > pl.col("_ma5")).alias("_close_gt_ma5"),
        (pl.col("close") >= pl.col("close").rolling_max(20).shift(1).over("symbol")).alias("_hi20_break"),
        (pl.col("close") >= pl.col("close").rolling_max(60).shift(1).over("symbol")).alias("_hi60_break"),
        ((pl.col("d_vol") / pl.col("d_mavol5").clip(lower_bound=1e-6)) > 1.5).alias("_vol_surge"),
        ((pl.col("d_vol") / pl.col("d_mavol5").clip(lower_bound=1e-6)) > 2.0).alias("_vol_surge2"),
        (pl.col("close") <= pl.col("close").rolling_min(20).shift(1).over("symbol")).alias("_lo20_break"),
        ((pl.col("d_qd") >= pl.col("_d_p30_qd")) & (pl.col("d_qd").shift(1).over("symbol") < pl.col("_d_p30_qd"))).alias("_qd_break"),
        ((pl.col("d_band_width") <= pl.col("_d_p30_band_width"))
         & (pl.col("close") > pl.col("_ma20")) & (pl.col("_daily_ret") > 0.02)).alias("_bb_squeeze_launch"),
        (pl.col("_rp_5d") > 0).alias("_rp5_pos"),
        (pl.col("multi_div_3") == True).alias("_multi_div3") if "multi_div_3" in df.columns else pl.lit(False).alias("_multi_div3"),
        (pl.col("multi_div_5") == True).alias("_multi_div5") if "multi_div_5" in df.columns else pl.lit(False).alias("_multi_div5"),
        (pl.col("div_price_vol") == True).alias("_div_price_vol") if "div_price_vol" in df.columns else pl.lit(False).alias("_div_price_vol"),
        (pl.col("close") < pl.col("_ma5")).alias("_below_ma5"),
        (pl.col("close") > pl.col("_ma20")).alias("_above_ma20"),
        ((pl.col("d_vol") / pl.col("d_mavol5").clip(lower_bound=1e-6)) < 0.8).alias("_shrink"),
        (pl.col("d_k") > 80).alias("_k_high"),
        (pl.col("d_j") > 90).alias("_j_high"),
        ((pl.col("d_rsi1") >= pl.col("_d_p90_rsi1"))).alias("_rsi_high"),
        ((pl.col("d_cci") >= pl.col("_d_p90_cci"))).alias("_cci_high"),
        (pl.col("d_k") < 20).alias("_k_low"),
        (pl.col("d_j") < 10).alias("_j_low"),
        ((pl.col("d_rsi1") <= pl.col("_d_p10_rsi1"))).alias("_rsi_low"),
        ((pl.col("d_cci") <= pl.col("_d_p10_cci"))).alias("_cci_low"),
    ]
    df = df.with_columns(exprs)

    # 形态布尔列
    pattern_exprs = {
        "PT_TREND_UP": pl.col("_bull_align") & pl.col("_adx_gt25") & pl.col("_pdi_gt_mdi") & pl.col("_rp20_gt0"),
        "PT_TREND_DN": pl.col("_bear_align") & pl.col("_adx_gt25") & pl.col("_mdi_gt_pdi") & pl.col("_rp20_lt0"),
        "PT_RANGE": pl.col("_adx_lt20") & pl.col("_bb_narrow") & pl.col("_rp20_small"),
        "PT_V_REVERSAL": (pl.col("_pre5_deep") & pl.col("_daily_strong") & pl.col("_pre20_deep")
                          & pl.col("_vol_decline") & pl.col("_zl1_flip") & pl.col("_m_jqd_decline")
                          & (pl.col("close") > 3)),
        "PT_CONTRARIAN": (pl.col("_bear_align") & pl.col("_rp60_deep") & pl.col("_rp5_flat")
                          & pl.col("_lb_el") & pl.col("_resonance") & (pl.col("close") > 3)),
        "PT_OVERSOLD_BOUNCE": (pl.col("_pre5_q25") & pl.col("_yang_line") & pl.col("_ret2_pos")
                               & pl.col("_close_gt_ma5") & (pl.col("close") > 3)),
        "PT_RANGE_LAUNCH": (pl.col("_hi20_break") & pl.col("_vol_surge2") & pl.col("_yang_line")
                            & pl.col("_ret2_pos")),
        "PT_VOL_BREAKOUT": pl.col("_hi60_break") & pl.col("_vol_surge2") & pl.col("_yang_line") & pl.col("_rp5_pos"),
        "PT_VOL_DIVERGE": (pl.col("_multi_div5") & pl.col("_rp20_gt0") & pl.col("_vol_decline")),
        "PT_SHRINK_PULLBACK": pl.col("_below_ma5") & pl.col("_above_ma20") & pl.col("_shrink") & pl.col("_rp20_gt0"),
        "PT_OVERBOUGHT": (pl.col("_k_high").cast(pl.Int32) + pl.col("_j_high").cast(pl.Int32)
                          + pl.col("_rsi_high").cast(pl.Int32) + pl.col("_cci_high").cast(pl.Int32)) >= 3,
        "PT_OVERSOLD": (pl.col("_k_low").cast(pl.Int32) + pl.col("_j_low").cast(pl.Int32)
                        + pl.col("_rsi_low").cast(pl.Int32) + pl.col("_cci_low").cast(pl.Int32)) >= 3,
    }
    for pid, expr in pattern_exprs.items():
        df = df.with_columns(expr.alias(f"_pt_{pid}"))
    return df


def compute_pattern_confidence(df: pl.DataFrame) -> pl.DataFrame:
    """逐形态计算置信度 (条件权重和 + regime 乘数)"""
    for pid, conds in PATTERN_CONDITIONS.items():
        score_expr = pl.lit(0.0)
        for cond, weight, _ in conds:
            if cond in df.columns:
                score_expr = score_expr + pl.when(pl.col(cond)).then(pl.lit(weight)).otherwise(pl.lit(0.0))
        score_expr = score_expr.clip(0.0, 1.0)
        # regime 乘数
        mult = REGIME_MULT.get(pid, {})
        if mult:
            for regime, m in mult.items():
                score_expr = pl.when(pl.col("regime") == regime).then(score_expr * m).otherwise(score_expr)
        # 板块势能加权 (行业+概念, 强势板块上调, 弱势下调), 不改 action
        if "board_mult" in df.columns:
            score_expr = score_expr * pl.col("board_mult")
        # 最终置信度夹回 [0,1]
        score_expr = score_expr.clip(0.0, 1.0)
        df = df.with_columns(score_expr.cast(pl.Float32).alias(f"_conf_{pid}"))
    return df


def classify_patterns(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """互斥消解 → 主/次形态 → action 决策树 → evidence"""
    target_set = set(target_dates)

    # 收集每行的触发形态 (id, family, priority, conf)
    pid_list = list(PATTERN_DEFS.keys())

    # 主形态: 优先级类最高 (卖出4>买入3>持股2>等待1/0); 同优先级取 conf 最高
    def pick_main(row, active):
        best = None
        for pid in pid_list:
            if pid not in active:
                continue
            if not row.get(f"_pt_{pid}", False):
                continue
            conf = row.get(f"_conf_{pid}", 0.0) or 0.0
            pri = PATTERN_DEFS[pid]["priority"]
            if best is None or pri > best[0] or (pri == best[0] and conf > best[2]):
                best = (pri, pid, conf)
        return best

    def pick_sub(row, main_pid):
        if main_pid is None:
            return None, 0.0
        main_fam = PATTERN_DEFS[main_pid]["family"]
        best = None
        for pid in pid_list:
            if pid == main_pid:
                continue
            if PATTERN_DEFS[pid]["family"] == main_fam:
                continue  # 跨家族
            if not row.get(f"_pt_{pid}", False):
                continue
            conf = row.get(f"_conf_{pid}", 0.0) or 0.0
            if best is None or conf > best[1]:
                best = (pid, conf)
        return best if best else (None, 0.0)

    def decide_action(row, main_pid):
        """action 决策树 (卖出>买入>持股>等待) — 回测优化版

        卖出 (2022-2026 回测):
          - PT_VOL_DIVERGE: 仅 bear 触发, 各板块 t10 均负 (strong -1.09%/mid -1.13%)
          - PT_OVERBOUGHT: 仅 bear+强势板块触发 (strong t10=-0.95%/win42%, mid 转正+0.72% 失效)
          - panic 下超买/背离失灵 (恐慌后超跌反弹拉走, t10 仍正) → 降级 hold
        买入 (regime × 板块势能门控):
          - 反转类 (V_REVERSAL/CONTRARIAN/OVERSOLD_BOUNCE): bull 无效 (全负) → 禁买;
            weak 板块拖累 (OVERSOLD_BOUNCE weak t5=-1.10%) → 禁买
          - 启动类 (RANGE_LAUNCH): bear t10=-1.06%/win40%, panic 无效 → 禁买;
            sideways+weak 板块启动不可靠 → 禁买
        PT_TREND_DN 无有效卖出信号, 一律等待.
        """
        regime = row.get("regime", "")
        # 板块势能均值 (行业+概念, 缺数据按中性)
        ind_q = row.get("ind_q")
        con_q = row.get("con_q")
        if ind_q is not None and con_q is not None:
            bq = (float(ind_q) + float(con_q)) / 2.0
        else:
            bq = 0.5
        # 板块 33因子趋势 (regime 不可靠时的自下而上选股信号, 回测: 行业趋势分<0.4 个股 t10 +0.1%以下, >=0.4 +1.2%)
        ind_ts = row.get("ind_trend_score")
        if ind_ts is None:
            ind_ts = 0.5  # 缺数据按中性
        unreliable = regime in ("sideways", "unknown")
        # 1. 卖出信号
        if main_pid in ("PT_VOL_DIVERGE", "PT_OVERBOUGHT"):
            if regime == "bear":
                if main_pid == "PT_VOL_DIVERGE" or bq > 0.5:
                    return "sell"
                return "hold"  # 超买+非强势板块: 卖出后不跌
            return "hold"  # 强势市/恐慌市超买或背离 → 持股观察
        # 2. 买入形态 (反转类: 弱势市+强势板块有效)
        if main_pid in ("PT_V_REVERSAL", "PT_CONTRARIAN", "PT_OVERSOLD_BOUNCE"):
            if regime == "bull":
                return "hold"  # 反转类牛市无效 (CONTRARIAN bull -0.36%)
            if bq < 0.4:
                return "wait"  # weak 板块: 超跌/反转信号被板块拖累
            if unreliable and ind_ts < 0.4:
                return "wait"  # regime 不可靠 + 行业因子趋势弱 → 板块无上行动力
            return "buy"
        # 3. 启动/突破类 (强势市有效)
        if main_pid in ("PT_RANGE_LAUNCH", "PT_VOL_BREAKOUT"):
            if regime in ("bear", "panic"):
                return "wait"  # 弱势市启动失败率高
            if regime == "sideways" and bq < 0.4:
                return "wait"  # 震荡市弱板块启动不可靠
            if unreliable and ind_ts < 0.4:
                return "wait"  # regime 不可靠 + 行业因子趋势弱
            return "buy"
        # 4. 持股
        if main_pid == "PT_TREND_UP":
            if regime == "bear":
                return "wait"  # 上升趋势在熊市持有 T+10=-2.42% (n=9909), 降级退出
            if unreliable and ind_ts < 0.3:
                return "wait"  # 震荡市 + 行业趋势极弱 → 上升趋势存疑
            return "hold"
        if main_pid == "PT_SHRINK_PULLBACK":
            if regime == "bear":
                return "wait"  # 缩量回调在熊市 T+10=-1.04%, 降级退出
            if unreliable and ind_ts < 0.3:
                return "wait"
            return "hold"
        # 5. 其余 → 等待
        return "wait"

    records = []
    for row in df.iter_rows(named=True):
        if row["date"] not in target_set:
            continue
        main = pick_main(row, ACTIVE_PATTERNS)
        main_pid = main[1] if main else None
        sub_pid, sub_conf = pick_sub(row, main_pid)
        action = decide_action(row, main_pid)

        # evidence: 主形态命中的条件标签
        evidence_parts = []
        if main_pid:
            for cond, weight, label in PATTERN_CONDITIONS[main_pid]:
                if row.get(cond, False):
                    evidence_parts.append(label)
            if row.get("_daily_ret") is not None:
                evidence_parts.append(f"当日{row['_daily_ret']:+.1%}")
        if sub_pid:
            evidence_parts.append(f"[次:{PATTERN_DEFS[sub_pid]['name']}]")

        conf = main[2] if main else 0.0
        if main_pid and sub_pid:
            conf = min(conf + 0.05, 0.95)

        records.append({
            "date": row["date"],
            "symbol": row["symbol"],
            "pattern": main_pid or "NONE",
            "sub_pattern": sub_pid or "",
            "action": action,
            "confidence": round(conf, 4),
            "score": round(conf, 4),
            "evidence": "+".join(evidence_parts),
            "regime": row.get("regime", ""),
            "ind_q": row.get("ind_q"),
            "con_q": row.get("con_q"),
            "board_mult": row.get("board_mult"),
            "ind_trend_score": row.get("ind_trend_score"),
            "ind_trend_dir": row.get("ind_trend_dir"),
            "con_trend_score": row.get("con_trend_score"),
            "con_trend_dir": row.get("con_trend_dir"),
            "close": row.get("close"),
            "daily_ret": row.get("_daily_ret"),
        })

    if not records:
        return pl.DataFrame()
    out = pl.DataFrame(records)
    return out


# ============== 分析入口 ==============

def _analyze_cache_sig() -> str:
    """源数据 mtime 签名: CS daily/min60 + 板块日线 + 指数 (板块源变动也会影响 ind_q/趋势列)"""
    import hashlib
    from sandbox.experiments.board_factors import TDX_INDUSTRY_DIR, TDX_CONCEPT_DIR
    dirs = [CS_DAILY_DIR, CS_MIN60_DIR, RAW_DAILY_DIR,
            board_context.INDUSTRY_FACTS_DIR, board_context.CONCEPT_FACTS_DIR,
            board_context.INDEX_RAW_DIR, TDX_INDUSTRY_DIR, TDX_CONCEPT_DIR]
    h = hashlib.md5()
    for d in dirs:
        try:
            files = sorted(d.glob("*.*"))
            for f in files[-8:]:  # 只看最近 8 个文件控制开销
                h.update(f.name.encode())
                h.update(str(f.stat().st_mtime_ns).encode())
        except Exception:
            pass
    return h.hexdigest()[:12]


def _analyze_cache_path(symbol: str, date_key: str) -> Path:
    return ANALYZE_CACHE_DIR / f"{symbol}_{date_key}_{_analyze_cache_sig()}.parquet"


def analyze_symbol_features(symbol: str, date_key: str, use_cache: bool = True) -> Optional[dict]:
    """单股单日完整特征向量 (add_pattern_features 全量数值列), 供 LGB 推理.

    与训练/导出同源 (load_cs_min60_close + add_pattern_features) → 实时特征与训练一致.
    Returns: 一行 dict (含 date/symbol/close + 全量特征列) 或 None.
             缺失特征由 direction_model.extract_feature_vector 填 0.
    """
    date_key = str(date_key).replace("-", "")
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    feat_dir = PROJECT_ROOT / "storage" / "cache" / "analyze_features"

    if use_cache:
        try:
            p = feat_dir / f"{symbol}_{date_key}_{_analyze_cache_sig()}.parquet"
            if p.exists():
                cached = pl.read_parquet(p)
                if not cached.is_empty():
                    return cached.to_dicts()[0]
        except Exception:
            pass

    df = load_cs_min60_close(target_dt, target_dt, WARMUP_DAYS, symbols=[symbol])
    if df.is_empty():
        return None
    df = df.filter(pl.col("symbol") == symbol)
    if df.is_empty():
        return None
    df = add_pattern_features(df)
    row = df.filter(pl.col("date") == target_dt)
    if row.is_empty():
        return None
    row_dict = row.to_dicts()[0]
    if use_cache:
        try:
            PathGuard.ensure_dir(feat_dir)
            PathGuard.write_parquet(row, feat_dir / f"{symbol}_{date_key}_{_analyze_cache_sig()}.parquet")
        except Exception:
            pass
    return row_dict


def analyze_symbol(symbol: str, date_key: str, use_cache: bool = True) -> Optional[pl.DataFrame]:
    """单只股票单日分析 (用户查询)

    Args:
        symbol: 股票代码 (如 "600000")
        date_key: 日期 YYYYMMDD 或 YYYY-MM-DD
        use_cache: 优先读磁盘缓存 (按 symbol+date, 源数据 mtime 签名失效)

    Returns:
        一行 DataFrame: [date, symbol, name, pattern, sub_pattern, action, confidence, evidence, regime, close, daily_ret]
        或 None (无数据)
    """
    date_key = str(date_key).replace("-", "")
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    if use_cache:
        try:
            path = _analyze_cache_path(symbol, date_key)
            if path.exists():
                cached = pl.read_parquet(path)
                if not cached.is_empty():
                    return cached
        except Exception:
            pass

    df = load_cs_min60_close(target_dt, target_dt, WARMUP_DAYS, symbols=[symbol])
    if df.is_empty():
        return None
    df = df.filter(pl.col("symbol") == symbol)
    if df.is_empty():
        return None
    df = add_pattern_features(df)
    df = compute_pattern_masks(df)
    df = compute_pattern_confidence(df)
    out = classify_patterns(df, [target_dt])
    if out.is_empty():
        return None
    out = _format_output(out)
    if use_cache and not out.is_empty():
        try:
            PathGuard.ensure_dir(ANALYZE_CACHE_DIR)
            PathGuard.write_parquet(out, _analyze_cache_path(symbol, date_key))
        except Exception:
            pass
    return out


def build_listed_universe(start_date, end_date) -> Optional[pl.DataFrame]:
    """构建上榜股票池: 各文明 top20 并集 (对齐 sp_sellguard 建池逻辑)

    Args:
        start_date/end_date: date 类型或 YYYYMMDD/YYYY-MM-DD 字符串
    """
    def _norm(d):
        if isinstance(d, str):
            s = d.replace("-", "")
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return d
    start_date = _norm(start_date)
    end_date = _norm(end_date)

    sources = [
        PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet",
    ]
    sandbox_sources = [
        "vanguard_top20.parquet", "hunter_v4_top20.parquet", "hunter_v8_top20.parquet",
        "cross_mp_top20.parquet", "reversal_top20.parquet", "vtype_top20.parquet",
        "range_v11_top20.parquet", "acos21_mp_top20.parquet",
    ]
    parts = []
    for s in sources:
        if s.exists():
            try:
                parts.append(pl.read_parquet(str(s)))
            except Exception:
                continue
    for name in sandbox_sources:
        f = OUTPUT_DIR / name
        if f.exists():
            try:
                parts.append(pl.read_parquet(str(f)))
            except Exception:
                continue
    if not parts:
        return None
    df = pl.concat(parts, how="diagonal_relaxed")
    if "date" not in df.columns:
        return None
    # 统一 date 列为 date 类型
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("date"))
    elif df["date"].dtype == pl.Datetime:
        df = df.with_columns(pl.col("date").dt.date().alias("date"))
    df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    if "rank" in df.columns:
        df = df.filter(pl.col("rank") <= TOP_N)
    df = df.select(["date", "symbol"]).unique(subset=["date", "symbol"])
    return df


def predict(date_key: str, universe_df: Optional[pl.DataFrame] = None) -> Optional[pl.DataFrame]:
    """单日批量分析: 当日各文明 top20 上榜股

    Args:
        date_key: YYYYMMDD 或 YYYY-MM-DD
        universe_df: 可选, 指定股票池 [date, symbol]; 默认加载当日上榜池

    Returns:
        DataFrame: 当日上榜股的四档建议 (schema 见 _format_output)
    """
    date_key = str(date_key).replace("-", "")
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    if universe_df is None:
        universe_df = build_listed_universe(target_dt, target_dt)
    if universe_df is None or universe_df.is_empty():
        return None
    symbols = universe_df["symbol"].unique().to_list()
    if not symbols:
        return None

    df = load_cs_min60_close(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None
    df = df.filter(pl.col("symbol").is_in(symbols))
    if df.is_empty():
        return None
    df = add_pattern_features(df)
    df = compute_pattern_masks(df)
    df = compute_pattern_confidence(df)
    out = classify_patterns(df, [target_dt])
    if out.is_empty():
        return None
    out = _format_output(out)
    return out


def replay(start_date: str = None, end_date: str = None, universe_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    """按月分块全量重放 (用于回测/历史分析)

    Args:
        start_date/end_date: 窗口 (YYYYMMDD 或 YYYY-MM-DD)
        universe_df: 可选 [date, symbol] 股票池覆盖窗口. 默认用 build_listed_universe (各文明上榜池).
                     传入全市场池即可做"上榜池 vs 全市场"对比.
    """
    # 扫描交易日
    cs_files = _list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            for d in pl.read_parquet(f, columns=["date"])["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(d for d in all_dates if d >= date(2022, 1, 1))
    if start_date:
        s = date(int(start_date[:4]), int(start_date[4:6]), int(start_date[6:8]))
        all_dates = [d for d in all_dates if d >= s]
    if end_date:
        e = date(int(end_date[:4]), int(end_date[4:6]), int(end_date[6:8]))
        all_dates = [d for d in all_dates if d <= e]

    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    # 全窗口universe一次构建, 按月内存过滤 (避免逐月重读大源文件)
    if universe_df is not None and not universe_df.is_empty():
        universe = universe_df
    else:
        universe = build_listed_universe(all_dates[0], all_dates[-1])
    if universe is None or universe.is_empty():
        return pl.DataFrame()
    if universe["date"].dtype != pl.Date:
        universe = universe.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("date"))

    results = []
    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]
        print(f"[{yr}-{mo:02d}] {len(chunk_dates)}日", flush=True)
        # 按月过滤股票池: 仅当月上榜股票 (回测窗口大, 全窗口universe≈全市场, 逐月可大幅减少数据量)
        month_universe = universe.filter((pl.col("date") >= chunk_start) & (pl.col("date") <= chunk_end))
        if month_universe.is_empty():
            continue
        syms = month_universe["symbol"].unique().to_list()
        df = load_cs_min60_close(chunk_start, chunk_end, WARMUP_DAYS, symbols=syms)
        if df.is_empty():
            continue
        df = add_pattern_features(df)
        df = compute_pattern_masks(df)
        df = compute_pattern_confidence(df)
        out = classify_patterns(df, chunk_dates)
        if not out.is_empty():
            results.append(out)
        del df, out, month_universe
        gc.collect()

    if not results:
        return pl.DataFrame()
    return pl.concat(results, how="diagonal_relaxed").unique(subset=["date", "symbol"])


def _format_output(df: pl.DataFrame) -> pl.DataFrame:
    """名称映射 + 输出列整理"""
    try:
        name_map = SymbolNameMap.get_name_map()
    except Exception:
        name_map = {}
    if "symbol" in df.columns:
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )
    out_cols = ["date", "symbol", "name", "pattern", "sub_pattern", "action",
                "confidence", "score", "evidence", "regime", "ind_q", "con_q", "board_mult",
                "ind_trend_score", "ind_trend_dir", "con_trend_score", "con_trend_dir",
                "close", "daily_ret"]
    avail = [c for c in out_cols if c in df.columns]
    return df.select(avail)


def save_daily(df: pl.DataFrame, date_key: str = None) -> str:
    """保存当日分析结果到 storage/predictions/pattern_advisor/"""
    PathGuard.ensure_dir(PRED_DIR)
    path = PRED_DIR / "pattern_advisor_daily.parquet"
    PathGuard.write_parquet(df, path)
    print(f"已保存: {path} ({df.height} 行)")
    return str(path)


# ============== backtest ==============

def _add_forward_returns(df: pl.DataFrame, s: date, e: date) -> pl.DataFrame:
    """给形态分类结果补 T+5/T+10 真实收益 + 当日全市场基准中位数 (无前视)

    s/e: 分析日期范围. 收益取范围内 raw close 的 shift(-5/-10),
    尾部日期 (未来数据不足) ret_5d/ret_10d 为 null, 页面正常显示不阻塞.
    """
    uni_symbols = df["symbol"].unique().to_list()
    lf = pl.scan_parquet(_list_parquet_files(s, e, RAW_DAILY_DIR)) \
        .select(["symbol", "date", "close"]) \
        .filter((pl.col("date") >= s) & (pl.col("date") <= e)) \
        .filter(pl.col("symbol").is_in(uni_symbols))
    raw = lf.collect().sort(["symbol", "date"])
    raw = raw.unique(subset=["symbol", "date"], maintain_order=True)
    raw = raw.with_columns([
        pl.col("close").shift(-5).over("symbol").alias("close_t5"),
        pl.col("close").shift(-10).over("symbol").alias("close_t10"),
    ])
    fwd = raw.with_columns([
        ((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("ret_5d"),
        ((pl.col("close_t10") / pl.col("close")) - 1.0).cast(pl.Float32).alias("ret_10d"),
    ]).select(["date", "symbol", "ret_5d", "ret_10d"])

    # 基准: 当日全市场 ret 中位数
    bench = fwd.filter(pl.col("ret_5d").is_not_null()).group_by("date").agg(
        pl.col("ret_5d").median().alias("bench_5d"),
        pl.col("ret_10d").median().alias("bench_10d"),
    )
    return df.join(fwd, on=["date", "symbol"], how="left").join(bench, on="date", how="left")


def backtest(start_date: str = "2022-01-01", end_date: str = None, universe_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    """形态×action×regime 的 T+5/T+10 回测

    基准: 当日全市场 ret_5d/ret_10d 中位数 (无前视)

    Args:
        universe_df: 可选 [date, symbol] 股票池; 默认上榜池 (见 replay).
    """
    s = date(*[int(x) for x in start_date.split("-")]) if isinstance(start_date, str) else start_date
    e = end_date if end_date else date(2026, 12, 31)
    if isinstance(e, str):
        e = date(*[int(x) for x in e.split("-")])

    print("Step 1: 重放形态分类...")
    df = replay(s.strftime("%Y%m%d"), e.strftime("%Y%m%d"), universe_df=universe_df)
    if df.is_empty():
        print("无候选")
        return pl.DataFrame()
    print(f"形态分类: {df.height} 行, {df['date'].n_unique()} 天")

    print("Step 2: 加载 raw close 计算 forward return...")
    return _add_forward_returns(df, s, e)


def _latest_cs_date() -> Optional[date]:
    """CS daily 数据最新交易日"""
    last = None
    for f in _list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), CS_DAILY_DIR):
        try:
            m = pl.read_parquet(f, columns=["date"])["date"].max()
        except Exception:
            m = None
        if m and (last is None or m > last):
            last = m
    return last


def extend_backtest(end_date: str = None, save: bool = True) -> pl.DataFrame:
    """增量扩展 pattern_advisor_backtest.parquet 到最新交易日 (保留历史, 只补缺失日期)

    背景: 回测文件可能停在某个历史日 (数据截止时点), 之后每日 predict 只写最新一天,
    Web 日历的中间日期会缺失. 每次 predict 后调用本函数即可保证回测覆盖全部交易日,
    尾部日期 ret_5d/ret_10d 为 null (无需等待 T+10 生成即显示).

    Args:
        end_date: 扩展目标日期 (默认 CS daily 最新交易日)
        save: 是否写回 parquet
    """
    bt_path = OUTPUT_DIR / "pattern_advisor_backtest.parquet"
    old = None
    if bt_path.exists():
        try:
            old = pl.read_parquet(str(bt_path))
            if old.is_empty() or "date" not in old.columns or old["date"].max() is None:
                old = None
        except Exception:
            old = None

    if end_date:
        s_end = str(end_date).replace("-", "")
        e = date(int(s_end[:4]), int(s_end[4:6]), int(s_end[6:8]))
    else:
        e = _latest_cs_date()
    if e is None:
        print("  ✗ 无法确定最新交易日")
        return old if old is not None else pl.DataFrame()

    old_max = old["date"].max() if old is not None else None
    if old_max is not None and old_max >= e:
        print(f"  ✓ 回测已是最新 ({old_max}), 无需扩展")
        return old

    # 起点: 上回尾部前推 ~25 天, 使最近行 T+5/T+10 用新数据重新计算; 不早于文件/2022 起点
    s = (old_max - timedelta(days=25)) if old_max is not None else date(2022, 1, 1)
    if s < date(2022, 1, 1):
        s = date(2022, 1, 1)
    if old is not None:
        s = max(s, old["date"].min())

    print(f"  扩展回测: {s} ~ {e} (重放 + 补 T+5/T+10)")
    with ExecutionGuard.enter("pattern_advisor"):
        df = replay(s.strftime("%Y%m%d"), e.strftime("%Y%m%d"))
        if df.is_empty():
            print("  无新数据")
            return old if old is not None else df
        df = _add_forward_returns(df, s, e)
        if old is not None:
            keep_old = old.filter(pl.col("date") < s)
            df = pl.concat([df, keep_old], how="diagonal_relaxed").unique(subset=["date", "symbol"])
        if save:
            PathGuard.write_parquet(df, bt_path)
            print(f"  ✓ 已扩展: pattern_advisor_backtest.parquet ({df['date'].n_unique()} 天, 至 {e})")
        return df


def run_backtest_report(start_date: str = "2022-01-01", end_date: str = None) -> None:
    """运行回测并输出聚合报告"""
    with ExecutionGuard.enter("pattern_advisor"):
        bt = backtest(start_date, end_date)
        if bt.is_empty():
            print("回测无数据")
            return
        bt = bt.filter(pl.col("ret_5d").is_not_null())

        lines = []
        lines.append(f"===== pattern_advisor 回测 ({start_date} ~ {end_date or '今'}) =====")
        lines.append(f"样本: {bt.height:,} 行, {bt['date'].n_unique()} 天, {bt['symbol'].n_unique()} 只\n")

        # 按 (pattern, action) 聚合
        g = bt.group_by(["pattern", "action"]).agg([
            pl.len().alias("n"),
            pl.col("ret_5d").mean().round(4).alias("mean_t5"),
            (pl.col("ret_5d") > 0).mean().round(4).alias("win_t5"),
            pl.col("ret_10d").mean().round(4).alias("mean_t10"),
            (pl.col("ret_10d") > 0).mean().round(4).alias("win_t10"),
            pl.col("bench_5d").mean().round(4).alias("bench_5d"),
        ]).sort(["action", "n"], descending=[False, True])
        g = g.with_columns((pl.col("mean_t5") - pl.col("bench_5d")).round(4).alias("excess_t5"))
        lines.append("--- 形态×行动 聚合 ---")
        lines.append(str(g))

        # 按 (pattern, regime) 聚合
        g2 = bt.group_by(["pattern", "regime"]).agg([
            pl.len().alias("n"),
            pl.col("ret_5d").mean().round(4).alias("mean_t5"),
            (pl.col("ret_5d") > 0).mean().round(4).alias("win_t5"),
        ]).sort(["pattern", "n"], descending=[False, True])
        lines.append("\n--- 形态×regime 聚合 ---")
        lines.append(str(g2))

        report = "\n".join(lines)
        print(report)
        out = OUTPUT_DIR / "pattern_advisor_backtest_report.txt"
        with open(out, "w") as f:
            f.write(report + "\n")
        print(f"\n报告: {out}")
        bt.write_parquet(str(OUTPUT_DIR / "pattern_advisor_backtest.parquet"))
        print(f"样本已保存: {OUTPUT_DIR / 'pattern_advisor_backtest.parquet'}")


def main():
    """命令行入口"""
    args = sys.argv[1:]
    cmd = args[0] if args else "help"

    if cmd == "backtest":
        start = args[1] if len(args) > 1 else "2022-01-01"
        end = args[2] if len(args) > 2 else None
        run_backtest_report(start, end)
    elif cmd == "predict":
        date_key = args[1] if len(args) > 1 else None
        if not date_key:
            print("用法: python3 pattern_advisor.py predict YYYYMMDD")
            return
        with ExecutionGuard.enter("pattern_advisor"):
            out = predict(date_key)
            if out is None or out.is_empty():
                print("当日无上榜股或数据不足")
                return
            save_daily(out, date_key)
            print(out.head(20))
    elif cmd == "analyze":
        symbol = args[1] if len(args) > 1 else None
        date_key = args[2] if len(args) > 2 else None
        if not symbol or not date_key:
            print("用法: python3 pattern_advisor.py analyze SYMBOL YYYYMMDD")
            return
        out = analyze_symbol(symbol, date_key)
        if out is None or out.is_empty():
            print("无数据")
            return
        print(out)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
