"""V型反转物种 V3 — 单日预测 + 全量 Replay 模块

物种定义演进:
  V1 (旧版): 4因子 extreme_low 超卖反弹 (已废弃)
  V2: 强势股回撤反弹 (基础过滤 + 10个Top IC combo事件)
  V3: V2 + 回撤深度过滤 + 负信号减分 (基于47/48/49号真假反弹差异研究)

V3 设计 (49号验证最优方案):
  基础过滤 (无前视): pre_ret_5d <= -5% AND daily_ret > 3%
  回撤深度过滤 (新增): pre_ret_20d <= -10%
    → 47号发现: 真反弹 pre_ret_20d=-17% vs 假反弹 +3% (IC=-0.32)
    → 排除"前期涨势中短期回调"的假反弹, 只保留"长期下跌后反弹"
  V2事件评分 (保留): sum(IC * event_hit) — 10个日线×60min combo
  负信号减分 (新增): V2_score - 0.5 * neg_penalty
    → 47号发现6个假反弹偏向状态 (占比diff < -13%)
    → 适度减分(0.5x)避免过滤太狠, 保持样本覆盖率

6个负信号 (假反弹偏向):
  日线: rsi3_trend_up (w=0.157), sd_trend_dn (w=0.143), adx_trend_dn (w=0.132)
  60min: qd_break_up_p30 (w=0.176), rsi1_break_up_p30 (w=0.157), cci_break_up_p30 (w=0.146)

验证结果 (49号, 2022-01-01 ~ 2026-07-17):
  V3: n=4914, days=231, mean=4.37%, win=58.91%, big_up=29.34%, big_dn=18.99%, IC=0.2801
  V2: n=13925, days=489, mean=2.09%, win=52.76%, big_up=20.62%, big_dn=20.11%, IC=0.2144
  ✓ V3 mean = V2 的 2.1倍 (Δ+2.28%)
  ✓ V3 win_rate +6.15%, big_dn -1.13%, IC +0.066
  ✓ 2026年6-7月假反弹期: V3 mean=-1.44% vs V2 -2.11% (改善0.67%), big_dn 35.04% vs 42.60% (改善7.56%)
  ✓ 覆盖率 47% (days=231/489), 平衡了质量与数量

10 个 V2 Top IC 事件 (保留):
  d_rsi3_extreme_low × m_rsi1_extreme_high: IC=9.09%
  d_rsi2_extreme_low × m_rsi1_extreme_high: IC=9.44%
  d_rsi3_extreme_low × m_vol_extreme_high:  IC=7.76%
  d_mdi_extreme_high × m_rsi1_extreme_high: IC=7.62%
  d_qd_break_up_p30 × m_rsi1_extreme_high:  IC=7.59%
  d_rsi3_extreme_low × m_cci_extreme_high:  IC=7.16%
  d_rsi3_extreme_low × m_macd_extreme_high: IC=6.80%
  d_rsi1_extreme_low × m_vol_extreme_high:  IC=8.50%
  d_rsi1_extreme_low × m_macd_extreme_low:  IC=6.99%
  d_rsi2_extreme_low × m_cci_extreme_high:  IC=7.31%

输出格式 (与 v4/v8/range_v11/cross_mp 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days

用法:
  from sandbox.experiments.vtype_species import predict_vtype, replay_vtype
  df = predict_vtype("20260713", n=20)
  df = replay_vtype("2022-01-01", "2026-07-17")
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

SPECIES_ID = "SP_VTYPE_V3"
SOURCE = "vtype"  # 与 experiment.py / trainhub.py 匹配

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

# 负信号减分系数 (49号验证: 0.5x 最优, 平衡质量与覆盖率)
NEG_PENALTY_SCALE = 0.5

# 回撤深度过滤阈值 (47号: 真反弹 pre_ret_20d=-17% vs 假反弹 +3%)
PRE_RET_20D_THRESHOLD = -0.10

# 所有需要的因子 (V2事件因子 + V3负信号因子, 去重排序)
DAILY_FACTORS = sorted(set(
    [e[0] for e in TOP_EVENTS] +
    [f for f, _, _ in NEG_SIGNALS_DAILY]
))
MIN60_FACTORS = sorted(set(
    [e[2] for e in TOP_EVENTS] +
    [f for f, _, _ in NEG_SIGNALS_MIN60]
))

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

    # raw close (用于 pre_ret_5d 和 daily_ret 基础过滤)
    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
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

    # 最终评分 = V2_score - 0.5 * neg_penalty
    final_score = v2_score - NEG_PENALTY_SCALE * neg_penalty
    df = df.with_columns(final_score.cast(pl.Float32).alias("final_score"))

    # 基础过滤 + 回撤深度过滤 + 评分 > 0
    df = df.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("daily_ret") > 0.03) &
        (pl.col("pre_ret_20d") <= PRE_RET_20D_THRESHOLD) &
        (pl.col("final_score") > 0)
    )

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

def predict_vtype(date_key: str, n: int = 20) -> Optional[pl.DataFrame]:
    """V型反转物种 V3 单日预测

    Args:
        date_key: 8位日期字符串 (如 "20260713")
        n: 返回前N只 (默认20)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
        如果无候选, 返回 None
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # 加载 warmup + target date
    df = load_cs_min60_close(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None

    # 计算 rolling 分位
    df = add_rolling_quantiles(df)

    # 计算 V3 评分
    scored = compute_vtype_scores(df, [target_dt])
    if scored.is_empty():
        return None

    del df
    gc.collect()

    # 格式化 + 每日 top20
    result = _format_top20(scored)
    if n > 0 and len(result) > n:
        result = result.head(n)

    return result


# ============== 全量 Replay ==============

def replay_vtype(start_date: str = None, end_date: str = None) -> pl.DataFrame:
    """V型反转物种 V3 全量 Replay

    对 start_date ~ end_date 的每个交易日生成 top20 (按月分块控制内存)

    Args:
        start_date: 起始日期 (YYYY-MM-DD, 默认 2022-01-01)
        end_date: 结束日期 (YYYY-MM-DD, 默认最新交易日)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
    """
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
            scored = compute_vtype_scores(df, chunk_dates)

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
