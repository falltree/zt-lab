"""V型反转物种 V7 — 单日预测 + 全量 Replay 模块

物种定义演进:
  V1 (旧版): 4因子 extreme_low 超卖反弹 (已废弃)
  V2: 强势股回撤反弹 (基础过滤 + 10个Top IC combo事件)
  V3: V2 + 回撤深度过滤 + 负信号减分 (基于47/48/49号真假反转差异研究)
  V6: 多维度 z-score 评分 + 硬过滤 (基于2022-2026真反转vs假反转AUC分析)
  V7: 拐点研究状态变化条件 (基于2022-2026真反转vs假反转拐点前后状态变化研究)

V7 设计 (基于 vtype_breakout_research 真反转vs假反转拐点前后状态变化研究):
  基础过滤 (保留 V3): pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%
  V7 状态变化硬过滤 (基于研究区分度最高的因子, 替代V6的m_sd>15):
    - vol[today] < vol[prev1]:    缩量反弹       (真反转倾向下降, 差异-10.4%)
    - zl1[today] > zl1[prev1]:    日线ZL1翻转向上 (真反转倾向上升, 差异+8.6%)
    - m_jqd[today] < m_jqd[prev1]: 60min JQD减弱  (真反转倾向下降, 差异-10.4%)
    - close > 3:                  排除垃圾股
  V7 评分: V6 z-score(m_sd + d_jsd + m_zl1 - 0.5*close) + 状态变化加分(zl2↑/jqd↓/m_zl12↑)

验证结果 (2022-2026 VTYPE replay):
  V7 评分: mean+2.47%, win56.2%, up>5%=29.7%, dn>5%=15.0%
  V6 baseline: mean+1.23%, win52.8%, up>5%=24.2%, dn>5%=17.6%

输出格式 (与 v4/v8/range_v11/cross_mp 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days

用法:
  from sandbox.experiments.vtype_species import predict_vtype, replay_vtype
  df = predict_vtype("20260713", n=20)  # 默认 V7
  df = predict_vtype("20260713", n=20, version="v6")  # 使用 V6
  df = replay_vtype("2022-01-01", "2026-07-17")  # 默认 V7
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from collections import defaultdict
from datetime import date, timedelta, time as dtime
from pathlib import Path
from typing import Optional

import polars as pl

from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"

# 默认输出路径 (与 cross_mp_species 风格一致)
OUTPUT_PATH = OUTPUT_DIR / "vtype_top20.parquet"

# ============== 物种配置 ==============

SPECIES_ID = "SP_VTYPE_V6"
SOURCE = "vtype"  # 与 experiment.py / trainhub.py 匹配

# ============== 自动进化参数加载 ==============
# 可调参数 (与 species_param_store.py 的 schema 对应)
# 默认值与 schema 默认值保持一致; load_params() 会从 storage/species_params/active/vtype.json 覆盖

# 5日回撤过滤阈值 (基础过滤: pre_ret_5d <= threshold)
PRE_RET_5D_THRESHOLD = -0.05
# 当日反弹启动阈值 (基础过滤: daily_ret > threshold)
DAILY_RET_THRESHOLD = 0.03
# 回撤深度过滤阈值 (V3: pre_ret_20d <= threshold)
PRE_RET_20D_THRESHOLD = -0.10
# 负信号减分系数 (V3: V2_score - scale * neg_penalty)
NEG_PENALTY_SCALE = 0.5


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/vtype.json
    来调整这些参数, 本函数在 predict/replay 入口处被调用以同步最新参数.

    Returns:
        当前激活的参数 dict
    """
    global PRE_RET_5D_THRESHOLD, DAILY_RET_THRESHOLD
    global PRE_RET_20D_THRESHOLD, NEG_PENALTY_SCALE

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("vtype")
        PRE_RET_5D_THRESHOLD = params.get("pre_ret_5d_threshold", PRE_RET_5D_THRESHOLD)
        DAILY_RET_THRESHOLD = params.get("daily_ret_threshold", DAILY_RET_THRESHOLD)
        PRE_RET_20D_THRESHOLD = params.get("pre_ret_20d_threshold", PRE_RET_20D_THRESHOLD)
        NEG_PENALTY_SCALE = params.get("neg_penalty_scale", NEG_PENALTY_SCALE)
        return params
    except Exception:
        # param_store 不可用时回退到默认值
        return {
            "pre_ret_5d_threshold": PRE_RET_5D_THRESHOLD,
            "daily_ret_threshold": DAILY_RET_THRESHOLD,
            "pre_ret_20d_threshold": PRE_RET_20D_THRESHOLD,
            "neg_penalty_scale": NEG_PENALTY_SCALE,
        }


# 模块加载时同步一次参数 (后续 predict/replay 入口还会再同步)
load_params()

# 45号 Top IC 事件 (IC > 0.05 AND n_hit > 200)
# (factor_a, state_a, factor_b, state_b, ic)
TOP_EVENTS = [
    ("rsi3", "extreme_low", "rsi1", "extreme_high", 0.0909),   # n=3252
    ("rsi2", "extreme_low", "rsi1", "extreme_high", 0.0944),   # n=1715
    ("rsi3", "extreme_low", "vol", "extreme_high", 0.0776),    # n=1774
    ("mdi", "extreme_high", "rsi1", "extreme_high", 0.0762),   # n=3887
    ("qd", "break_up_p30", "rsi1", "extreme_high", 0.0759),    # n=1677
    ("rsi3", "extreme_low", "cci", "extreme_high", 0.0716),    # n=3987
    ("rsi3", "extreme_low", "macd", "extreme_high", 0.0680),   # n=4865
    ("rsi1", "extreme_low", "vol", "extreme_high", 0.0850),    # n=324
    ("rsi1", "extreme_low", "macd", "extreme_low", 0.0699),    # n=478
    ("rsi2", "extreme_low", "cci", "extreme_high", 0.0731),    # n=2173
]

# V3 负信号 (47号发现6个假反弹偏向状态, 占比diff < -13%)
# (factor, state, weight) — weight = |diff|/100
# 日线负信号
NEG_SIGNALS_DAILY = [
    ("rsi3", "trend_up", 0.1569),       # -15.69%
    ("sd", "trend_dn", 0.1431),         # -14.31%
    ("adx", "trend_dn", 0.1315),        # -13.15%
]
# 60min EOD 负信号
NEG_SIGNALS_MIN60 = [
    ("qd", "break_up_p30", 0.1759),     # -17.59%
    ("rsi1", "break_up_p30", 0.1566),   # -15.66%
    ("cci", "break_up_p30", 0.1462),    # -14.62%
]

# 注: NEG_PENALTY_SCALE / PRE_RET_20D_THRESHOLD 已在上方"自动进化参数加载"区定义
# 此处由 load_params() 从 species_param_store 动态加载, 不再硬编码

# 所有需要的因子 (V2事件因子 + V3负信号因子 + V6多维度评分因子, 去重排序)
# V6 新增: jsd(日线), sd(60min), zl1/zl2/zl3(日线+60min) — 用于多维度 rank 评分
V6_DAILY_EXTRA = ["jsd", "zl1", "zl2", "zl3"]
V6_MIN60_EXTRA = ["sd", "zl1", "zl2", "zl3"]

# V7 额外因子 (基于拐点研究发现的状态变化因子)
# 研究发现 (2022-2026 VTYPE replay 真反转vs假反转拐点前后状态变化):
#   方向翻转区分度 Top因子:
#     vol:     真反转倾向下降 (-10.4%) — 缩量反弹
#     m_jqd:   真反转倾向下降 (-10.4%) — 60min空头动能减弱
#     zl1:     真反转倾向上升 (+8.6%)  — 日线ZLCC翻转
#     jqd:     真反转倾向下降 (-7.2%)  — DXQR空头动能减弱
#     zl2:     真反转倾向上升 (+6.7%)  — 日线ZLCC翻转
#     m_zl12:  真反转倾向上升 (+5.5%)  — 60min ZLCC翻转
V7_DAILY_EXTRA = ["vol", "mavol5", "mavol35", "zl6", "zl12", "jqd"]
V7_MIN60_EXTRA = ["zl6", "zl12", "jqd"]
DAILY_FACTORS = sorted(set(
    [e[0] for e in TOP_EVENTS] +
    [f for f, _, _ in NEG_SIGNALS_DAILY] +
    V6_DAILY_EXTRA +
    V7_DAILY_EXTRA
))
MIN60_FACTORS = sorted(set(
    [e[2] for e in TOP_EVENTS] +
    [f for f, _, _ in NEG_SIGNALS_MIN60] +
    V6_MIN60_EXTRA +
    V7_MIN60_EXTRA
))

# ============== V6 多维度评分配置 ==============
# 基于 2022-2026 VTYPE replay 真反转 vs 假反转 AUC 分析:
#   m_sd   (60min SD):  AUC=0.555, 真反转偏高 (60min趋势转强)
#   d_jsd  (日线 JSD):  AUC=0.554, 真反转偏高 (下跌动能减弱)
#   m_zl1  (60min ZL1): AUC=0.565, 真反转偏高
#   close:              AUC=0.452, 真反转偏低 (低价股反弹更强势)
# 验证结果 (Top 20%):
#   m_sd+d_jsd+m_zl1: mean+0.97%, win50.7%, up>5%=27.6%, dn>5%=22.9%
#   baseline:         mean-0.12%, win43.9%, up>5%=22.7%, dn>5%=27.4%
# 硬过滤验证:
#   close<15 AND m_sd>25: mean+1.45%, win50.4%, up>5%=28.1%, dn>5%=19.8%
V6_CLOSE_MIN = 3.0    # 最低价格过滤 (低于3元为垃圾股, 不参与)
V6_M_SD_MIN = 15.0    # 60min SD 趋势转强过滤

# 状态 Z 值
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# Rolling 分位窗口
ROLL_WINDOW_D = 120  # 日线
ROLL_WINDOW_M = 20   # 60min EOD

TOP_N = 20
WARMUP_DAYS = 400  # 日线 rolling 120 + 60min rolling 20 + 充分缓冲


# ============== 工具函数 ==============

def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    """列出 [start, end] 月份范围内的 parquet 文件"""
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_cs_min60_close(start_date: date, end_date: date,
                        warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载日线 CS + 60min EOD CS + raw close (含 warmup), inner join on symbol+date

    Args:
        start_date: 目标起始日期
        end_date: 目标结束日期
        warmup_days: 自然日 warmup

    Returns:
        DataFrame [symbol, date, close, d_{factor}, m_{factor}]
    """
    warmup_start = start_date - timedelta(days=warmup_days)

    # 日线 CS
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    daily_cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + DAILY_FACTORS)
    daily_cs = daily_cs.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )
    daily_cs = daily_cs.rename({f: f"d_{f}" for f in DAILY_FACTORS})

    # 60min EOD (15:00 收盘最后一根)
    m60_files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    m60_dfs = []
    for f in m60_files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + MIN60_FACTORS)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({f: f"m_{f}" for f in MIN60_FACTORS})
            m60_dfs.append(m60)
        except Exception:
            continue
    if not m60_dfs:
        return pl.DataFrame()
    min60_eod = pl.concat(m60_dfs, how="diagonal_relaxed")
    min60_eod = min60_eod.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    # raw close + open (用于 pre_ret_5d/daily_ret 基础过滤 + close_gt_open 阳线判断)
    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "close"])
    raw = raw.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    # Join
    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    df = df.sort(["symbol", "date"])

    del daily_cs, min60_eod, raw
    gc.collect()
    return df


def add_rolling_quantiles(df: pl.DataFrame) -> pl.DataFrame:
    """为日线 + 60min 因子添加 rolling 分位阈值和 delta (6 状态所需)

    日线 rolling 窗口 120, 60min EOD rolling 窗口 20
    """
    for f in DAILY_FACTORS:
        c = pl.col(f"d_{f}")
        rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{f}"),
        ])

    for f in MIN60_FACTORS:
        c = pl.col(f"m_{f}")
        rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{f}"),
        ])
    return df


def compute_market_regime(df: pl.DataFrame) -> pl.DataFrame:
    """计算每日市场 regime (无前视), 加到 df 的 regime 列

    基于全市场中位数 close + MA20/MA60 + 5日收益 (与 52/54 号研究一致):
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


def _daily_state_mask(factor: str, state: str):
    """日线因子状态 mask (6 状态)"""
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_d_p10_{factor}")
    p30 = pl.col(f"_d_p30_{factor}")
    p70 = pl.col(f"_d_p70_{factor}")
    p90 = pl.col(f"_d_p90_{factor}")
    delta = pl.col(f"_d_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev >= p70) & (val < p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & not_null & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & not_null & delta.is_not_null()
    raise ValueError(f"Unknown state: {state}")


def _min60_state_mask(factor: str, state: str):
    """60min EOD 因子状态 mask (6 状态)"""
    val = pl.col(f"m_{factor}")
    p10 = pl.col(f"_m_p10_{factor}")
    p30 = pl.col(f"_m_p30_{factor}")
    p70 = pl.col(f"_m_p70_{factor}")
    p90 = pl.col(f"_m_p90_{factor}")
    delta = pl.col(f"_m_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev >= p70) & (val < p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & not_null & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & not_null & delta.is_not_null()
    raise ValueError(f"Unknown state: {state}")


def compute_vtype_scores(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """计算 V型反转物种 V3 评分

    评分公式 (无前视):
      基础过滤: pre_ret_5d <= -5% (回撤) AND daily_ret > 3% (反弹启动)
      回撤深度过滤: pre_ret_20d <= -10% (排除前期涨势中短期回调的假反弹)
      V2事件评分: sum(IC * event_hit) — 10个日线×60min combo
      负信号减分: V2_score - 0.5 * neg_penalty (6个假反弹偏向状态)
      最终评分: V2_score - NEG_PENALTY_SCALE * neg_penalty

    Args:
        df: 已加 rolling 分位的 DataFrame
        target_dates: 目标日期列表 (仅这些日期输出)

    Returns:
        DataFrame [date, symbol, final_score]
    """
    # 基础过滤所需列
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )
    # 回撤深度 (V3新增)
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_20d")
    )

    # V2 事件 mask + 评分
    event_cols = []
    for i, (fa, sa, fb, sb, ic) in enumerate(TOP_EVENTS):
        col_name = f"_evt_{i}"
        d_mask = _daily_state_mask(fa, sa)
        m_mask = _min60_state_mask(fb, sb)
        df = df.with_columns((d_mask & m_mask).cast(pl.Float32).alias(col_name))
        event_cols.append((col_name, ic))

    v2_score = pl.sum_horizontal([pl.col(c) * ic for c, ic in event_cols])

    # V3 负信号 mask + 减分
    neg_cols = []
    for f, s, w in NEG_SIGNALS_DAILY:
        col_name = f"_neg_d_{f}_{s}"
        df = df.with_columns(_daily_state_mask(f, s).cast(pl.Float32).alias(col_name))
        neg_cols.append((col_name, w))
    for f, s, w in NEG_SIGNALS_MIN60:
        col_name = f"_neg_m_{f}_{s}"
        df = df.with_columns(_min60_state_mask(f, s).cast(pl.Float32).alias(col_name))
        neg_cols.append((col_name, w))

    neg_penalty = pl.sum_horizontal([pl.col(c) * w for c, w in neg_cols])

    # 最终评分 = V2_score - NEG_PENALTY_SCALE * neg_penalty
    final_score = v2_score - NEG_PENALTY_SCALE * neg_penalty
    df = df.with_columns(final_score.cast(pl.Float32).alias("final_score"))

    # 基础过滤 (V3) + V6 硬过滤 + 评分 > 0
    # 注意: 当前条件为临时版本, 待拐点研究完成后重新设计
    df = df.filter(
        (pl.col("pre_ret_5d") <= PRE_RET_5D_THRESHOLD) &
        (pl.col("daily_ret") > DAILY_RET_THRESHOLD) &
        (pl.col("pre_ret_20d") <= PRE_RET_20D_THRESHOLD) &
        (pl.col("close") > V6_CLOSE_MIN) &   # V6 硬过滤: 排除垃圾股 (<3元)
        (pl.col("m_sd") > V6_M_SD_MIN) &      # V6 硬过滤: 60min 趋势转强
        (pl.col("final_score") > 0)
    )

    # 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    return df.select(["date", "symbol", "final_score"])


def compute_vtype_v6_scores(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """V型反转物种 V6 评分 (多维度 z-score 评分 + 硬过滤)

    V6 设计 (基于 2022-2026 真反转 vs 假反转 AUC 分析):
      基础过滤 (保留 V3): pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%
      V6 硬过滤: close > 3 (排除垃圾股) AND m_sd > 15 (60min趋势转强)
      V6 评分: z(m_sd) + z(d_jsd) + z(m_zl1) - 0.5 * z(close)
        - m_sd:   60min SD  (AUC=0.555, 真反转偏高, 60min趋势转强)
        - d_jsd:  日线 JSD  (AUC=0.554, 真反转偏高, 下跌动能减弱)
        - m_zl1:  60min ZL1 (AUC=0.565, 真反转偏高)
        - close:  收盘价    (AUC=0.452, 真反转偏低, 低价股反弹更强势, 取反)

    验证结果 (2022-2026 VTYPE replay, Top 20%):
      V6 评分: mean+0.97%, win50.7%, up>5%=27.6%, dn>5%=22.9%
      V3 baseline: mean-0.12%, win43.9%, up>5%=22.7%, dn>5%=27.4%
    硬过滤验证 (close<15 AND m_sd>25):
      mean+1.45%, win50.4%, up>5%=28.1%, dn>5%=19.8%

    Args:
        df: 已加 rolling 分位的 DataFrame (需含 close, m_sd, d_jsd, m_zl1 列)
        target_dates: 目标日期列表 (仅这些日期输出)

    Returns:
        DataFrame [date, symbol, final_score]
    """
    # 基础过滤特征
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_20d")
    )

    # V6 多维度评分: rolling z-score 标准化
    # z(x) = (x - rolling_mean(x, ROLL_WINDOW_D)) / rolling_std(x, ROLL_WINDOW_D)
    v6_features = [
        ("m_sd", 1.0),    # 60min SD (正信号, 趋势转强)
        ("d_jsd", 1.0),   # 日线 JSD (正信号, 下跌动能减弱)
        ("m_zl1", 1.0),   # 60min ZL1 (正信号)
        ("close", -0.5),  # 收盘价 (负信号, 低价股优势, 权重减半)
    ]

    score_expr = pl.lit(0.0)
    for col, weight in v6_features:
        if col in df.columns:
            rm = pl.col(col).rolling_mean(ROLL_WINDOW_D).over("symbol")
            rs = pl.col(col).rolling_std(ROLL_WINDOW_D).over("symbol")
            z = (pl.col(col) - rm) / rs
            score_expr = score_expr + z * weight

    df = df.with_columns(score_expr.cast(pl.Float32).alias("final_score"))

    # 基础过滤 (V3) + V6 硬过滤 + 评分 > 0
    # 注意: 当前条件为临时版本, 待拐点研究完成后重新设计
    df = df.filter(
        (pl.col("pre_ret_5d") <= PRE_RET_5D_THRESHOLD) &
        (pl.col("daily_ret") > DAILY_RET_THRESHOLD) &
        (pl.col("pre_ret_20d") <= PRE_RET_20D_THRESHOLD) &
        (pl.col("close") > V6_CLOSE_MIN) &   # V6 硬过滤: 排除垃圾股 (<3元)
        (pl.col("m_sd") > V6_M_SD_MIN) &      # V6 硬过滤: 60min 趋势转强
        (pl.col("final_score") > 0)
    )

    # 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    return df.select(["date", "symbol", "final_score"])


def compute_vtype_v7_scores(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """V型反转物种 V7 评分 (基于拐点研究的状态变化条件)

    V7 设计 (基于2022-2026真反转vs假反转拐点前后状态变化研究):
      基础过滤 (保留V3): pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%
      V7 状态变化硬过滤 (基于研究区分度最高的因子, 替代V6的m_sd>15):
        - vol[today] < vol[prev1]:    缩量反弹       (真反转倾向下降, 差异-10.4%)
        - zl1[today] > zl1[prev1]:    日线ZL1翻转向上 (真反转倾向上升, 差异+8.6%)
        - m_jqd[today] < m_jqd[prev1]: 60min JQD减弱  (真反转倾向下降, 差异-10.4%)
        - close > 3:                  排除垃圾股
      V7 评分: 保留V6多维度z-score (m_sd + d_jsd + m_zl1 - 0.5*close)
        + 状态变化加分: zl2上升(+), jqd下降(+), m_zl12上升(+)

    Args:
        df: 已加 rolling 分位的 DataFrame (需含 close, d_vol, d_zl1, d_zl2, d_jqd, m_jqd, m_zl12, m_sd, d_jsd, m_zl1)
        target_dates: 目标日期列表 (仅这些日期输出)

    Returns:
        DataFrame [date, symbol, final_score]
    """
    # 基础过滤特征
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_20d")
    )

    # V7 状态变化条件 (基于拐点研究Top区分度因子)
    # 1. 缩量反弹: vol今天 < vol昨天 (差异-10.4%, 真反转倾向下降)
    vol_decline = pl.col("d_vol") < pl.col("d_vol").shift(1).over("symbol")
    # 2. 日线ZL1翻转向上: zl1今天 > zl1昨天 (差异+8.6%, 真反转倾向上升)
    zl1_flip_up = pl.col("d_zl1") > pl.col("d_zl1").shift(1).over("symbol")
    # 3. 60min JQD减弱: m_jqd今天 < m_jqd昨天 (差异-10.4%, 真反转倾向下降)
    m_jqd_decline = pl.col("m_jqd") < pl.col("m_jqd").shift(1).over("symbol")

    # V6 多维度评分: rolling z-score 标准化 (保留V6评分核心)
    v6_features = [
        ("m_sd", 1.0),    # 60min SD (正信号, 趋势转强)
        ("d_jsd", 1.0),   # 日线 JSD (正信号, 下跌动能减弱)
        ("m_zl1", 1.0),   # 60min ZL1 (正信号)
        ("close", -0.5),  # 收盘价 (负信号, 低价股优势, 权重减半)
    ]

    score_expr = pl.lit(0.0)
    for col, weight in v6_features:
        if col in df.columns:
            rm = pl.col(col).rolling_mean(ROLL_WINDOW_D).over("symbol")
            rs = pl.col(col).rolling_std(ROLL_WINDOW_D).over("symbol")
            z = (pl.col(col) - rm) / rs
            score_expr = score_expr + z * weight

    # V7 状态变化加分 (次要区分度因子, 作为score微调)
    # zl2上升 (+6.7%), jqd下降 (+7.2%), m_zl12上升 (+5.5%) — 每个命中+0.1 z-score
    state_bonus = pl.lit(0.0)
    if "d_zl2" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("d_zl2") > pl.col("d_zl2").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)
    if "d_jqd" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("d_jqd") < pl.col("d_jqd").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)
    if "m_zl12" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("m_zl12") > pl.col("m_zl12").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)

    df = df.with_columns((score_expr + state_bonus).cast(pl.Float32).alias("final_score"))

    # 基础过滤 (V3) + V7状态变化硬过滤 + 评分 > 0
    df = df.filter(
        (pl.col("pre_ret_5d") <= PRE_RET_5D_THRESHOLD) &
        (pl.col("daily_ret") > DAILY_RET_THRESHOLD) &
        (pl.col("pre_ret_20d") <= PRE_RET_20D_THRESHOLD) &
        (pl.col("close") > V6_CLOSE_MIN) &   # 排除垃圾股 (<3元)
        vol_decline &                          # V7: 缩量反弹
        zl1_flip_up &                          # V7: 日线ZL1翻转
        m_jqd_decline &                        # V7: 60min JQD减弱
        (pl.col("final_score") > 0)
    )

    # 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    return df.select(["date", "symbol", "final_score"])


def compute_vtype_v8_scores(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """V型反转物种 V8 — 分regime自适应 (任何市场都有候选)

    设计依据 (52/53/54号研究):
      用户原则: 无论什么形态的市场, 都存在V型反弹股 (连续下跌→反弹→确认), 不应只在下跌市场选股。
      相对形态: 用个股自身历史分位定义超跌, 天然市场自适应 (任意regime日均候选136~442只)。

    V8 过滤 (两层, 质量优先 + 覆盖保障):
      严格层 (bear/panic 日): 保持 V7 严格绝对条件 (深跌反弹, 宁缺毋滥, 保住已验证优势)
          pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%
          + V7状态变化 (vol↓ / zl1↑ / m_jqd↓) + close>3 + score>0
      相对层 (全regime, 严格候选不足时兜底): 相对超跌池 + 阳线 + 反弹2天确认 (54号网格 combo B)
          pre_ret_5d <= 自身120日 p25 (相对超跌)
          AND daily_ret > 0 AND close > open (阳线反弹启动)
          AND ret_2d > 0 (反弹持续2天, 确认反弹成功)
          AND close > 3
      - 严格层 tier=1 优先入选, 相对层 tier=0 补齐, 确保任何市场都有候选
      - 两分支共用 V7 评分 (V6 z-score + 状态变化加分) 排序

    54号网格验证 (相对层):
      bull: mean_t5 +0.05%, sideways: mean_t5 +0.88%, panic: +1.11%, 候选充足
    """
    # 基础过滤特征
    df = df.with_columns([
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_20d"),
        ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("ret_2d"),
        (pl.col("close") > pl.col("open")).alias("close_gt_open"),
    ])
    # 相对超跌分位 (个股自身120日 pre_ret_5d 的 p25)
    df = df.with_columns(
        pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=ROLL_WINDOW_D).over("symbol")
        .cast(pl.Float32).alias("q25_pre5")
    )
    # 市场 regime (无前视)
    df = compute_market_regime(df)
    # 反转确认信号: 5日均线 (close>ma5 表示站在5日线上, 确认结束下跌进入上升)
    df = df.with_columns(
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5")
    )

    # V7 状态变化条件
    vol_decline = pl.col("d_vol") < pl.col("d_vol").shift(1).over("symbol")
    zl1_flip_up = pl.col("d_zl1") > pl.col("d_zl1").shift(1).over("symbol")
    m_jqd_decline = pl.col("m_jqd") < pl.col("m_jqd").shift(1).over("symbol")

    # V6 多维度 z-score 评分
    v6_features = [
        ("m_sd", 1.0),    # 60min SD (正信号, 趋势转强)
        ("d_jsd", 1.0),   # 日线 JSD (正信号, 下跌动能减弱)
        ("m_zl1", 1.0),   # 60min ZL1 (正信号)
        ("close", -0.5),  # 收盘价 (负信号, 低价股优势, 权重减半)
    ]
    score_expr = pl.lit(0.0)
    for col, weight in v6_features:
        if col in df.columns:
            rm = pl.col(col).rolling_mean(ROLL_WINDOW_D).over("symbol")
            rs = pl.col(col).rolling_std(ROLL_WINDOW_D).over("symbol")
            z = (pl.col(col) - rm) / rs
            score_expr = score_expr + z * weight

    # V7 状态变化加分
    state_bonus = pl.lit(0.0)
    if "d_zl2" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("d_zl2") > pl.col("d_zl2").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)
    if "d_jqd" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("d_jqd") < pl.col("d_jqd").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)
    if "m_zl12" in df.columns:
        state_bonus = state_bonus + pl.when(
            pl.col("m_zl12") > pl.col("m_zl12").shift(1).over("symbol")
        ).then(0.1).otherwise(0.0)

    df = df.with_columns((score_expr + state_bonus).cast(pl.Float32).alias("final_score"))

    # 分regime条件定义
    strict_mask = pl.col("regime").is_in(["bear", "panic"])
    strict_cond = ((pl.col("pre_ret_5d") <= PRE_RET_5D_THRESHOLD) &
                   (pl.col("daily_ret") > DAILY_RET_THRESHOLD) &
                   (pl.col("pre_ret_20d") <= PRE_RET_20D_THRESHOLD) &
                   vol_decline & zl1_flip_up & m_jqd_decline)
    # 相对层适用于全regime (作为覆盖保障, 尤其在 bear/panic 严格候选不足时兜底)
    # close>ma5: 反转确认 (价格站上5日线, 确认结束下跌进入上升)
    rel_cond = ((pl.col("pre_ret_5d") <= pl.col("q25_pre5")) &
                (pl.col("daily_ret") > 0) &
                pl.col("close_gt_open") &
                (pl.col("ret_2d") > 0) &
                (pl.col("close") > pl.col("_ma5")))

    # 分regime两层过滤 (质量优先 + 覆盖保障)
    # 严格层 (bear/panic): V7 严格绝对条件 + score>0, 质量优先 (保住已验证优势)
    strict_candidates = df.filter(
        (pl.col("close") > V6_CLOSE_MIN) &
        (pl.col("final_score") > 0) &
        (strict_mask & strict_cond)
    ).with_columns(pl.lit(1).alias("_sel_tier"))
    # 相对层 (全regime): 相对超跌+阳线+反弹2天, 覆盖保障 (任何市场都有候选, 不做score>0过滤)
    rel_candidates = df.filter(
        (pl.col("close") > V6_CLOSE_MIN) &
        rel_cond
    ).with_columns(pl.lit(0).alias("_sel_tier"))

    if strict_candidates.is_empty() and rel_candidates.is_empty():
        return pl.DataFrame()

    # 合并: 严格层优先 (tier=1 排前), 同tier内按 final_score 排序
    df = pl.concat([strict_candidates, rel_candidates], how="diagonal_relaxed")
    df = df.unique(subset=["date", "symbol"], keep="first")  # 严格层优先 (先concat)
    df = df.sort(["date", "_sel_tier", "final_score"], descending=[False, True, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    df = df.drop("_sel_tier")

    # 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    return df.select(["date", "symbol", "final_score"])


def _format_top20(topn_df: pl.DataFrame) -> pl.DataFrame:
    """格式化为 web 显示格式 (与 v4/v8/range_v11/cross_mp 一致)"""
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
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


# ============== 单日预测 ==============

def predict_vtype(date_key: str, n: int = 20, version: str = "v8") -> Optional[pl.DataFrame]:
    """V型反转物种 单日预测

    Args:
        date_key: 8位日期字符串 (如 "20260713")
        n: 返回前N只 (默认20)
        version: 评分版本 ("v6" 旧版多维度评分, "v7" 状态变化条件, "v8" 分regime自适应默认)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
        如果无候选, 返回 None
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # 同步自动进化参数 (从 species_param_store 加载)
    params = load_params()

    # 加载 warmup + target date
    df = load_cs_min60_close(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None

    # 计算 rolling 分位
    df = add_rolling_quantiles(df)

    # 按版本选择评分函数
    if version == "v6":
        scored = compute_vtype_v6_scores(df, [target_dt])
    elif version == "v7":
        scored = compute_vtype_v7_scores(df, [target_dt])
    else:
        scored = compute_vtype_v8_scores(df, [target_dt])
    if scored.is_empty():
        return None

    # DXQR/ZLCC 状态信号加分 (基于复盘分析的跨文明通用信号)
    from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
    scored = apply_dxqr_zlcc_signals(scored, df, target_dt, "final_score",
                                      daily_prefix="d_", m60_prefix="m_")

    del df
    gc.collect()

    # 格式化 + 每日 top20
    result = _format_top20(scored)
    if n > 0 and len(result) > n:
        result = result.head(n)

    return result


# ============== 全量 Replay ==============

def replay_vtype(start_date: str = None, end_date: str = None,
                 version: str = "v8") -> pl.DataFrame:
    """V型反转物种 全量 Replay

    对 start_date ~ end_date 的每个交易日生成 top20 (按月分块控制内存)

    Args:
        start_date: 起始日期 (YYYY-MM-DD, 默认 2022-01-01)
        end_date: 结束日期 (YYYY-MM-DD, 默认最新交易日)
        version: 评分版本 ("v6" 旧版多维度评分, "v7" 状态变化条件, "v8" 分regime自适应默认)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
    """
    # 同步自动进化参数 (从 species_param_store 加载)
    params = load_params()
    print(f"  vtype[{version}] 参数: pre_ret_5d={PRE_RET_5D_THRESHOLD}, daily_ret={DAILY_RET_THRESHOLD}, "
          f"pre_ret_20d={PRE_RET_20D_THRESHOLD}, neg_penalty={NEG_PENALTY_SCALE}")

    # 确定日期范围 (扫描全部 CS 文件以获得完整交易日列表)
    cs_files = _list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), CS_DAILY_DIR)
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
        sd = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
        all_dates = [d for d in all_dates if d >= sd]
    if end_date:
        ed = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
        all_dates = [d for d in all_dates if d <= ed]

    if not all_dates:
        return pl.DataFrame()

    print(f"  Replay 范围: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} 交易日")

    # 按月分块 (控制内存, 每月加 warmup)
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    all_topn = []
    chunk_num = 0
    total_chunks = len(month_to_dates)

    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_num += 1
        chunk_start_dt = chunk_dates[0]
        chunk_end_dt = chunk_dates[-1]
        print(f"  [{chunk_num}/{total_chunks}] {yr}-{mo:02d}: {chunk_start_dt} ~ {chunk_end_dt} ({len(chunk_dates)} 日)")

        try:
            df = load_cs_min60_close(chunk_start_dt, chunk_end_dt, WARMUP_DAYS)
            if df.is_empty():
                print(f"    无数据, 跳过")
                continue

            df = add_rolling_quantiles(df)
            if version == "v6":
                scored = compute_vtype_v6_scores(df, chunk_dates)
            elif version == "v7":
                scored = compute_vtype_v7_scores(df, chunk_dates)
            else:
                scored = compute_vtype_v8_scores(df, chunk_dates)

            # DXQR/ZLCC 状态信号加分
            if not scored.is_empty():
                from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
                scored = apply_dxqr_zlcc_signals(scored, df, None, "final_score",
                                                  daily_prefix="d_", m60_prefix="m_")

            if not scored.is_empty():
                # 每日取 top20
                scored = scored.sort(["date", "final_score"], descending=[False, True])
                scored = scored.group_by("date", maintain_order=True).head(TOP_N)
                formatted = _format_top20(scored)
                if not formatted.is_empty():
                    all_topn.append(formatted)
                    n_days = formatted["date"].n_unique()
                    print(f"    候选: {len(formatted):,} 行 ({n_days} 天)")

            del df
            gc.collect()
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

    if not all_topn:
        print("\n  无 TOP-20 数据生成")
        return pl.DataFrame()

    result = pl.concat(all_topn, how="diagonal_relaxed")
    print(f"\n  总候选: {len(result):,} 行, {result['date'].n_unique()} 天")
    return result


# ============== 上榜天数统计 ==============

def add_listing_days(df: pl.DataFrame) -> pl.DataFrame:
    """补充 is_new / consecutive_days / total_days 列

    复用 range_v11_species.add_listing_days 逻辑
    """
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
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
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


# ============== 保存 ==============

def save_top20(topn_df: pl.DataFrame, output_path: Path = None):
    """保存 top20 到 parquet (与 v4/v8/range_v11 格式一致)"""
    if output_path is None:
        output_path = OUTPUT_PATH

    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    # 测试: 单日预测
    if len(sys.argv) > 1:
        date_key = sys.argv[1].replace("-", "")
        print(f"测试 predict_vtype({date_key})...")
        result = predict_vtype(date_key, n=20)
        if result is not None:
            print(result)
        else:
            print("无输出 (无候选)")
