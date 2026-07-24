"""21 物种完整候选池 × SMX 状态交叉增强分析 (按年分块, 内存优化版)
=============================================================

方法论修正 (基于用户反馈):
  旧方法: 用各物种 top20 picks × SMX 状态 → 样本不足, 不可信
  新方法: 用各物种的因子入场条件从全市场 CS 数据定义完整候选池 × SMX 状态
          样本充足 (每桶 >= 500), 可信可复现

内存优化:
  按年分块处理 (2022/2023/2024/2025/2026), 每年带6个月 warmup
  每年只保留必要列 (symbol, date, smx_*, ret_5d_fwd, smx_buckets)
  最终 concat 所有年份的精简数据后做统计

候选池定义 (基于各物种原理):
  - v8 (突破前夜): 全市场 CS 股票 (评分式, 无硬过滤)
  - v4 (事件硬过滤): 触发任一 EXTREME_STRONG_EVENT 的股票
  - v2 (acos21_mp): 全市场 CS 股票 (评分式, 同 v8)
  - vanguard: 全市场 CS 股票 (同 v2)
  - reversal (V6d): bear_align + rp_60d<=-0.05 + rp_5d>=0
                   + lb_el + close_vs_smx>=-1 + 强共振 (mdi_el OR rsi1_eh OR jzd_tdn)
  - vtype (V型反转): 至少一个因子 extreme_low 触发 (n_hits >= 1)

SMX 状态分桶:
  - smx_slope_5 (5档): 强向下(<-0.5) / 弱向下(-0.5~-0.1) / 平稳(-0.1~0.1)
                       / 弱向上(0.1~0.5) / 强向上(>0.5)
  - smx_turning_up: True/False
  - smx_flat: True/False
  - close_vs_smx (5档): <<-3% / -3~-1% / -1~1% / 1~3% / >3%

评估指标 (每个 SMX 桶内):
  - n_obs, mean_ret_5d_fwd, win_rate, big_up_rate(>5%), big_dn_rate(<-5%)

增强效应判断:
  - delta_vs_pool = (桶 mean_ret) - (整体池 mean_ret)
  - 正向增强: delta > +0.5% AND n >= 500
  - 负向减损: delta < -0.5% AND n >= 500
  - 中性: |delta| <= 0.5% 或样本不足

输出:
  /home/falltree/zt-lab/sandbox/experiments/july_reversal_v4/
    21_pool_smx_enhancement_report.txt
    21_pool_smx_enhancement_detail.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
SANDBOX_DIR = PROJECT_ROOT / "sandbox" / "experiments"
OUT_DIR = SANDBOX_DIR / "july_reversal_v4"
REPORT_PATH = OUT_DIR / "21_pool_smx_enhancement_report.txt"
DETAIL_PATH = OUT_DIR / "21_pool_smx_enhancement_detail.parquet"

RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

# 分析范围
START_DATE = date(2022, 1, 4)
END_DATE = date(2026, 7, 17)
WARMUP_DAYS = 200  # rolling 120 + 缓冲

SMX_STATE_PATH = SANDBOX_DIR / "smx_state.parquet"

# 按年分块 (每年带6个月 warmup overlap)
YEAR_CHUNKS = [
    (date(2022, 1, 4), date(2022, 12, 31)),
    (date(2023, 1, 1), date(2023, 12, 31)),
    (date(2024, 1, 1), date(2024, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2026, 1, 1), date(2026, 7, 17)),
]

# 需要的因子列 (CS 数据)
REQUIRED_FACTORS = [
    "lb", "mdi", "rsi1", "jzd",  # reversal
    "rsi1", "macd", "k", "cci",   # vtype
    # v4/v8 events 需要的因子由 EnhancedEventEngine 内部处理
]

# v4 EXTREME_STRONG_EVENTS
V4_STRONG_EVENTS = {
    "bb_brk_0.8_up": 4.0, "cci_brk_100_up": 3.0, "adtm_brk_0.5_up": 3.0,
    "dif_x_dea_golden": 3.0, "mavol5_x_mavol35_golden": 3.0,
    "band_width_SQUEEZE_to_EXPANDING": 3.0, "rsi1_brk_70_up": 2.5,
    "k_brk_80_up": 2.5, "adtm_brk_0_up": 2.5, "pdi_x_mdi_golden": 2.5,
    "vol_x_mavol5_golden": 2.5, "bb_brk_0.5_up": 2.0, "macd_brk_0_up": 2.0,
    "j_brk_0_up": 2.0, "k_x_d_golden": 2.0, "j_EXTREME_LOW_to_NEUTRAL": 2.0,
    "cci_brk_0_up": 1.5, "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
    "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
}


# ============================================================
# 数据加载
# ============================================================

def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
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


def load_cs_year(year_start: date, year_end: date,
                 warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载单年 CS 因子 + OHLCV + 事件 (含 warmup)

    Returns:
        DataFrame [symbol, date, open, high, low, close, <33 factors>, <event cols>]
    """
    warmup_start = year_start - timedelta(days=warmup_days)

    # CS 因子
    cs_files = _list_parquet_files(warmup_start, year_end, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    # raw OHLCV
    raw_files = _list_parquet_files(warmup_start, year_end, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(
        raw_files, columns=["symbol", "date", "open", "high", "low", "close"]
    )
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    # 计算事件
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    event_wide = EnhancedEventEngine.compute_events(df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )
    df = df.join(event_wide, on=["symbol", "date"], how="left")
    del event_wide
    gc.collect()

    # 只保留目标年份 (丢弃 warmup)
    df = df.filter((pl.col("date") >= year_start) & (pl.col("date") <= year_end))

    return df


def load_smx_state() -> pl.DataFrame:
    smx = pl.read_parquet(str(SMX_STATE_PATH))
    return smx


# ============================================================
# SMX 状态分桶
# ============================================================

def add_smx_buckets(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        pl.when(pl.col("smx_slope_5") < -0.5).then(pl.lit("1_strong_dn"))
        .when(pl.col("smx_slope_5") < -0.1).then(pl.lit("2_weak_dn"))
        .when(pl.col("smx_slope_5") <= 0.1).then(pl.lit("3_flat"))
        .when(pl.col("smx_slope_5") <= 0.5).then(pl.lit("4_weak_up"))
        .otherwise(pl.lit("5_strong_up"))
        .alias("smx_slope_bucket")
    )
    df = df.with_columns(
        pl.when(pl.col("close_vs_smx") < -3.0).then(pl.lit("A_<<-3%"))
        .when(pl.col("close_vs_smx") < -1.0).then(pl.lit("B_-3~-1%"))
        .when(pl.col("close_vs_smx") <= 1.0).then(pl.lit("C_-1~1%"))
        .when(pl.col("close_vs_smx") <= 3.0).then(pl.lit("D_1~3%"))
        .otherwise(pl.lit("E_>>3%"))
        .alias("close_vs_smx_bucket")
    )
    return df


# ============================================================
# 候选池定义辅助函数
# ============================================================

def _compute_extreme_low_hits(df: pl.DataFrame, factors: list,
                              window: int = 120, z_p10: float = -1.282) -> pl.DataFrame:
    for f in factors:
        c = pl.col(f)
        rm = c.rolling_mean(window).over("symbol")
        rs = c.rolling_std(window).over("symbol")
        df = df.with_columns(
            (rm + z_p10 * rs).cast(pl.Float32).alias(f"_p10_{f}")
        )
        df = df.with_columns(
            ((c <= pl.col(f"_p10_{f}")) & c.is_not_null()).alias(f"_hit_{f}")
        )
    hit_cols = [f"_hit_{f}" for f in factors]
    df = df.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in hit_cols]).alias("vtype_n_hits")
    )
    return df


def _compute_extreme_high_low_states(df: pl.DataFrame, factors: list,
                                     window: int = 120) -> pl.DataFrame:
    z_p10 = -1.282
    z_p90 = 1.282
    for f in factors:
        c = pl.col(f)
        rm = c.rolling_mean(window).over("symbol")
        rs = c.rolling_std(window).over("symbol")
        df = df.with_columns(
            (rm + z_p10 * rs).cast(pl.Float32).alias(f"_p10_{f}")
        )
        df = df.with_columns(
            (rm + z_p90 * rs).cast(pl.Float32).alias(f"_p90_{f}")
        )
        df = df.with_columns(
            ((c <= pl.col(f"_p10_{f}")) & c.is_not_null()).alias(f"_el_{f}")
        )
        df = df.with_columns(
            ((c >= pl.col(f"_p90_{f}")) & c.is_not_null()).alias(f"_eh_{f}")
        )
    return df


def _compute_trend_dn_states(df: pl.DataFrame, factors: list,
                             window: int = 120) -> pl.DataFrame:
    z_p30 = -0.524
    z_p70 = 0.524
    for f in factors:
        c = pl.col(f)
        rm = c.rolling_mean(window).over("symbol")
        rs = c.rolling_std(window).over("symbol")
        df = df.with_columns(
            (rm + z_p30 * rs).cast(pl.Float32).alias(f"_p30_{f}")
        )
        df = df.with_columns(
            (rm + z_p70 * rs).cast(pl.Float32).alias(f"_p70_{f}")
        )
        df = df.with_columns(
            (c.rolling_max(5).over("symbol").shift(1) > pl.col(f"_p70_{f}")).alias(f"_was_high_{f}")
        )
        df = df.with_columns(
            ((c < pl.col(f"_p30_{f}")) & pl.col(f"_was_high_{f}") & c.is_not_null())
            .alias(f"_tdn_{f}")
        )
    return df


# ============================================================
# 单年候选池定义 (返回精简 DataFrame)
# ============================================================

# 输出列 (精简, 节省内存)
POOL_OUTPUT_COLS = [
    "symbol", "date", "ret_5d_fwd",
    "smx_slope_5", "smx_turning_up", "smx_flat", "close_vs_smx",
    "smx_slope_bucket", "close_vs_smx_bucket",
]


def define_pools_for_year(df: pl.DataFrame) -> dict:
    """定义各物种候选池 (单年), 返回精简 DataFrame

    Returns:
        {species_name: pl.DataFrame with POOL_OUTPUT_COLS}
    """
    pools = {}

    # ---- v8 / v2 / vanguard: 全市场 CS 股票 ----
    full_pool = df.filter(pl.col("close").is_not_null())
    pools["v8"] = full_pool
    pools["v2_acos21"] = full_pool
    pools["vanguard"] = full_pool

    # ---- v4: 触发任一 EXTREME_STRONG_EVENT ----
    available_v4_events = [e for e in V4_STRONG_EVENTS.keys() if e in df.columns]
    if available_v4_events:
        v4_mask = pl.lit(False)
        for ev in available_v4_events:
            v4_mask = v4_mask | (pl.col(ev) > 0)
        pools["v4"] = df.filter(v4_mask)
    else:
        pools["v4"] = pl.DataFrame()

    # ---- vtype: n_hits >= 1 ----
    vtype_factors = ["rsi1", "macd", "k", "cci"]
    available_vtype_factors = [f for f in vtype_factors if f in df.columns]
    if available_vtype_factors:
        df_vtype = _compute_extreme_low_hits(df, available_vtype_factors)
        pools["vtype"] = df_vtype.filter(pl.col("vtype_n_hits") >= 1)
    else:
        pools["vtype"] = pl.DataFrame()

    # ---- reversal (V6d): 6个硬过滤 ----
    if "close_vs_smx" in df.columns and "lb" in df.columns:
        df_rev = df.sort(["symbol", "date"])
        df_rev = df_rev.with_columns(
            pl.col("close").rolling_mean(20).over("symbol").alias("_ma20")
        )
        df_rev = df_rev.with_columns(
            pl.col("close").rolling_mean(60).over("symbol").alias("_ma60")
        )
        df_rev = df_rev.with_columns(
            (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0)
            .cast(pl.Float32).alias("_rp_60d")
        )
        df_rev = df_rev.with_columns(
            (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0)
            .cast(pl.Float32).alias("_rp_5d")
        )
        df_rev = df_rev.with_columns(
            pl.col("lb").rolling_mean(120).over("symbol").alias("_lb_mean")
        )
        df_rev = df_rev.with_columns(
            pl.col("lb").rolling_std(120).over("symbol").alias("_lb_std")
        )
        df_rev = df_rev.with_columns(
            (pl.col("_lb_mean") + (-1.282) * pl.col("_lb_std"))
            .cast(pl.Float32).alias("_lb_p10")
        )
        df_rev = df_rev.with_columns(
            ((pl.col("lb") <= pl.col("_lb_p10")) & pl.col("lb").is_not_null())
            .alias("_lb_el")
        )
        df_rev = _compute_extreme_high_low_states(df_rev, ["mdi", "rsi1"])
        df_rev = _compute_trend_dn_states(df_rev, ["jzd"])
        df_rev = df_rev.with_columns(
            (pl.col("_el_mdi") | pl.col("_eh_rsi1") | pl.col("_tdn_jzd"))
            .alias("_strong_resonance")
        )
        df_rev = df_rev.with_columns(
            ((pl.col("close") < pl.col("_ma20")) &
             (pl.col("_ma20") < pl.col("_ma60")))
            .alias("_bear_align")
        )
        rev_mask = (
            pl.col("_bear_align") &
            (pl.col("_rp_60d") <= -0.05) &
            (pl.col("_rp_5d") >= 0.0) &
            pl.col("_lb_el") &
            (pl.col("close_vs_smx") >= -1.0) &
            pl.col("_strong_resonance")
        )
        pools["reversal_v6d"] = df_rev.filter(rev_mask)
    else:
        pools["reversal_v6d"] = pl.DataFrame()

    # 精简化每个 pool (只保留输出列)
    for sp_name in list(pools.keys()):
        pool = pools[sp_name]
        if pool.is_empty():
            continue
        available_cols = [c for c in POOL_OUTPUT_COLS if c in pool.columns]
        pools[sp_name] = pool.select(available_cols)

    return pools


# ============================================================
# 主流程: 按年分块处理
# ============================================================

def main():
    t0 = time.time()
    print("=" * 100)
    print(" 21 物种完整候选池 × SMX 状态交叉增强分析 (按年分块)")
    print("=" * 100)
    print(f" 分析范围: {START_DATE} ~ {END_DATE}")
    print(f" 评估指标: T+5d forward return")

    # 加载 SMX 状态 (全量, 较小)
    print(f"\n[1/4] 加载 SMX 状态")
    smx = load_smx_state()
    print(f"  SMX: {len(smx):,} 行, {smx['symbol'].n_unique()} 股票, "
          f"{smx['date'].n_unique()} 天")

    # 按年分块处理
    print(f"\n[2/4] 按年分块加载 CS + 事件 + 定义候选池")
    all_pools = {}  # {species: [year_pool_df, ...]}
    for year_idx, (y_start, y_end) in enumerate(YEAR_CHUNKS):
        print(f"\n  --- 年份 {y_start.year} ({y_start} ~ {y_end}) ---")
        t_year = time.time()

        # 加载 CS + 事件
        df = load_cs_year(y_start, y_end, WARMUP_DAYS)
        if df.is_empty():
            print(f"    无数据, 跳过")
            continue
        print(f"    CS+事件: {len(df):,} 行, {df['symbol'].n_unique()} 股票, "
              f"{df['date'].n_unique()} 天")

        # join SMX
        df = df.join(smx, on=["symbol", "date"], how="left")
        df = df.filter(pl.col("smx_slope_5").is_not_null())
        print(f"    join SMX 后: {len(df):,} 行")

        # 计算 T+5d forward return
        df = df.sort(["symbol", "date"])
        df = df.with_columns(
            pl.col("close").shift(-5).over("symbol").alias("_close_fwd_5d")
        )
        df = df.with_columns(
            ((pl.col("_close_fwd_5d") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias("ret_5d_fwd")
        )
        df = df.drop("_close_fwd_5d")

        # 过滤掉 ret_5d_fwd 为 null 的行 (年末最后5天)
        df = df.filter(pl.col("ret_5d_fwd").is_not_null())

        # 添加 SMX 桶
        df = add_smx_buckets(df)

        # 定义各物种候选池
        pools = define_pools_for_year(df)

        # 释放主 df
        del df
        gc.collect()

        # 累积各物种的 pool
        for sp_name, pool_df in pools.items():
            if pool_df.is_empty():
                continue
            if sp_name not in all_pools:
                all_pools[sp_name] = []
            all_pools[sp_name].append(pool_df)
            print(f"    [{sp_name}] 候选池: {len(pool_df):,} 行")

        del pools
        gc.collect()
        print(f"    年份 {y_start.year} 耗时: {time.time()-t_year:.0f}s")

    # 合并各物种的 pool
    print(f"\n[3/4] 合并各物种候选池 (跨年)")
    merged_pools = {}
    for sp_name, pool_list in all_pools.items():
        if not pool_list:
            continue
        merged = pl.concat(pool_list, how="diagonal_relaxed")
        merged_pools[sp_name] = merged
        print(f"  [{sp_name}] 合并后: {len(merged):,} 行")
        del pool_list
    del all_pools
    gc.collect()

    # 分析 SMX 桶
    print(f"\n[4/4] 分析 SMX 桶 × 候选池 T+5d 收益")
    results = []
    for sp_name, pool_df in merged_pools.items():
        print(f"  [{sp_name}] 分析 SMX 桶 (n={len(pool_df):,})...")
        r = analyze_pool_smx_buckets(pool_df, sp_name)
        results.append(r)
        del pool_df
        gc.collect()

    # 写报告
    print(f"\n[Report] 写报告...")
    write_report(results, REPORT_PATH)
    save_detail_parquet(results, DETAIL_PATH)

    print(f"\n  总耗时: {time.time()-t0:.0f}s")


# ============================================================
# SMX 桶分析
# ============================================================

def analyze_pool_smx_buckets(pool_df: pl.DataFrame, species_name: str) -> dict:
    if pool_df.is_empty():
        return None

    pool = pool_df.filter(
        pl.col("ret_5d_fwd").is_not_null() &
        pl.col("smx_slope_5").is_not_null()
    )
    if pool.is_empty():
        return None

    total_n = len(pool)
    pool_mean = pool["ret_5d_fwd"].mean()
    pool_win = (pool["ret_5d_fwd"] > 0).mean()
    pool_big_up = (pool["ret_5d_fwd"] > 0.05).mean()
    pool_big_dn = (pool["ret_5d_fwd"] < -0.05).mean()

    result = {
        "species": species_name,
        "pool_n": total_n,
        "pool_mean_ret": pool_mean,
        "pool_win_rate": pool_win,
        "pool_big_up_rate": pool_big_up,
        "pool_big_dn_rate": pool_big_dn,
        "slope_buckets": [],
        "turning_up_buckets": [],
        "flat_buckets": [],
        "close_vs_smx_buckets": [],
    }

    def _agg_stats(group_col):
        return (
            pool.group_by(group_col)
            .agg([
                pl.len().alias("n"),
                pl.col("ret_5d_fwd").mean().alias("mean_ret"),
                (pl.col("ret_5d_fwd") > 0).mean().alias("win_rate"),
                (pl.col("ret_5d_fwd") > 0.05).mean().alias("big_up_rate"),
                (pl.col("ret_5d_fwd") < -0.05).mean().alias("big_dn_rate"),
            ])
            .sort(group_col)
        )

    for row in _agg_stats("smx_slope_bucket").iter_rows(named=True):
        delta = (row["mean_ret"] - pool_mean) if row["mean_ret"] is not None else None
        result["slope_buckets"].append({
            "bucket": row["smx_slope_bucket"], "n": row["n"],
            "mean_ret": row["mean_ret"], "win_rate": row["win_rate"],
            "big_up_rate": row["big_up_rate"], "big_dn_rate": row["big_dn_rate"],
            "delta_vs_pool": delta,
        })

    for row in _agg_stats("smx_turning_up").iter_rows(named=True):
        delta = (row["mean_ret"] - pool_mean) if row["mean_ret"] is not None else None
        result["turning_up_buckets"].append({
            "bucket": "turning_up" if row["smx_turning_up"] else "no_turning",
            "n": row["n"], "mean_ret": row["mean_ret"], "win_rate": row["win_rate"],
            "big_up_rate": row["big_up_rate"], "big_dn_rate": row["big_dn_rate"],
            "delta_vs_pool": delta,
        })

    for row in _agg_stats("smx_flat").iter_rows(named=True):
        delta = (row["mean_ret"] - pool_mean) if row["mean_ret"] is not None else None
        result["flat_buckets"].append({
            "bucket": "flat" if row["smx_flat"] else "not_flat",
            "n": row["n"], "mean_ret": row["mean_ret"], "win_rate": row["win_rate"],
            "big_up_rate": row["big_up_rate"], "big_dn_rate": row["big_dn_rate"],
            "delta_vs_pool": delta,
        })

    for row in _agg_stats("close_vs_smx_bucket").iter_rows(named=True):
        delta = (row["mean_ret"] - pool_mean) if row["mean_ret"] is not None else None
        result["close_vs_smx_buckets"].append({
            "bucket": row["close_vs_smx_bucket"], "n": row["n"],
            "mean_ret": row["mean_ret"], "win_rate": row["win_rate"],
            "big_up_rate": row["big_up_rate"], "big_dn_rate": row["big_dn_rate"],
            "delta_vs_pool": delta,
        })

    return result


# ============================================================
# 报告生成
# ============================================================

def _fmt_pct(x, prec=2):
    if x is None:
        return "N/A"
    return f"{x*100:.{prec}f}%"


def _fmt_delta(x, prec=2):
    if x is None:
        return "N/A"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x*100:.{prec}f}%"


def _classify_enhancement(delta, n, threshold=0.005, min_n=500):
    if delta is None or n is None or n < min_n:
        return "样本不足"
    if delta > threshold:
        return "正向增强"
    if delta < -threshold:
        return "负向减损"
    return "中性"


def write_report(results: list, report_path: Path):
    lines = []
    lines.append("=" * 100)
    lines.append(" 21 物种完整候选池 × SMX 状态交叉增强分析报告")
    lines.append(" (基于完整候选池, 非top20, 样本充足, 按年分块处理)")
    lines.append("=" * 100)
    lines.append("")
    lines.append("方法学:")
    lines.append("  - 对每个物种, 用其因子入场条件从全市场 CS 数据定义完整候选池")
    lines.append("  - 计算候选池每只股票的 T+5d forward return")
    lines.append("  - 按 SMX 状态分桶, 对比各桶 vs 整体池的 T+5d 平均收益")
    lines.append("  - delta_vs_pool = 桶 mean_ret - 整体池 mean_ret")
    lines.append("  - 增强判断: |delta| > 0.5% AND n >= 500 → 正向增强/负向减损")
    lines.append("")
    lines.append(f"分析范围: {START_DATE} ~ {END_DATE}")
    lines.append(f"评估指标: T+5日 forward return")
    lines.append(f"SMX 状态源: {SMX_STATE_PATH}")
    lines.append(f"按年分块: {len(YEAR_CHUNKS)} 个年份块, 每块 {WARMUP_DAYS} 天 warmup")
    lines.append("")
    lines.append("候选池定义:")
    lines.append("  - v8/v2_acos21/vanguard: 全市场 CS 股票 (评分式, 无硬过滤)")
    lines.append("  - v4: 触发任一 EXTREME_STRONG_EVENT (21个事件) 的股票")
    lines.append("  - vtype: 4因子(rsi1/macd/k/cci) extreme_low 命中数 >= 1")
    lines.append("  - reversal_v6d: 6个硬过滤 (bear_align + rp_60d<=-5% + rp_5d>=0")
    lines.append("                  + lb_el + close_vs_smx>=-1% + 强共振事件)")
    lines.append("  - cross_mp: 跳过 (需 60min 数据)")
    lines.append("")

    # 汇总表
    lines.append("=" * 100)
    lines.append(" 一、各物种候选池概览")
    lines.append("=" * 100)
    lines.append(f"{'物种':<18}{'候选池样本':>12}{'平均T+5d':>12}{'胜率':>10}{'大涨>5%':>10}{'大跌<-5%':>10}")
    lines.append("-" * 100)
    for r in results:
        if r is None:
            continue
        lines.append(
            f"{r['species']:<18}"
            f"{r['pool_n']:>12,}"
            f"{_fmt_pct(r['pool_mean_ret']):>12}"
            f"{_fmt_pct(r['pool_win_rate']):>10}"
            f"{_fmt_pct(r['pool_big_up_rate']):>10}"
            f"{_fmt_pct(r['pool_big_dn_rate']):>10}"
        )
    lines.append("")

    # SMX slope buckets 分析
    lines.append("=" * 100)
    lines.append(" 二、SMX slope_5 分桶 × 候选池 T+5d 收益")
    lines.append(" (1_strong_dn << -0.5, 2_weak_dn -0.5~-0.1, 3_flat -0.1~0.1, "
                 "4_weak_up 0.1~0.5, 5_strong_up > 0.5)")
    lines.append("=" * 100)
    for r in results:
        if r is None:
            continue
        lines.append("")
        lines.append(f"  [{r['species']}] 候选池平均 T+5d = {_fmt_pct(r['pool_mean_ret'])} "
                     f"(n={r['pool_n']:,})")
        lines.append(f"    {'桶':<20}{'n':>10}{'平均T+5d':>12}{'Δvs池':>10}"
                     f"{'胜率':>10}{'大涨':>10}{'大跌':>10}  增强")
        lines.append("    " + "-" * 96)
        for b in r["slope_buckets"]:
            cls = _classify_enhancement(b["delta_vs_pool"], b["n"])
            lines.append(
                f"    {b['bucket']:<20}{b['n']:>10,}"
                f"{_fmt_pct(b['mean_ret']):>12}{_fmt_delta(b['delta_vs_pool']):>10}"
                f"{_fmt_pct(b['win_rate']):>10}{_fmt_pct(b['big_up_rate']):>10}"
                f"{_fmt_pct(b['big_dn_rate']):>10}  {cls}"
            )

    # SMX turning_up 分析
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 三、SMX turning_up (拐头向上) × 候选池 T+5d 收益")
    lines.append("=" * 100)
    for r in results:
        if r is None:
            continue
        lines.append("")
        lines.append(f"  [{r['species']}] 候选池平均 T+5d = {_fmt_pct(r['pool_mean_ret'])}")
        lines.append(f"    {'桶':<20}{'n':>10}{'平均T+5d':>12}{'Δvs池':>10}"
                     f"{'胜率':>10}{'大涨':>10}{'大跌':>10}  增强")
        lines.append("    " + "-" * 96)
        for b in r["turning_up_buckets"]:
            cls = _classify_enhancement(b["delta_vs_pool"], b["n"])
            lines.append(
                f"    {b['bucket']:<20}{b['n']:>10,}"
                f"{_fmt_pct(b['mean_ret']):>12}{_fmt_delta(b['delta_vs_pool']):>10}"
                f"{_fmt_pct(b['win_rate']):>10}{_fmt_pct(b['big_up_rate']):>10}"
                f"{_fmt_pct(b['big_dn_rate']):>10}  {cls}"
            )

    # SMX flat 分析
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 四、SMX flat (平稳) × 候选池 T+5d 收益")
    lines.append("=" * 100)
    for r in results:
        if r is None:
            continue
        lines.append("")
        lines.append(f"  [{r['species']}] 候选池平均 T+5d = {_fmt_pct(r['pool_mean_ret'])}")
        lines.append(f"    {'桶':<20}{'n':>10}{'平均T+5d':>12}{'Δvs池':>10}"
                     f"{'胜率':>10}{'大涨':>10}{'大跌':>10}  增强")
        lines.append("    " + "-" * 96)
        for b in r["flat_buckets"]:
            cls = _classify_enhancement(b["delta_vs_pool"], b["n"])
            lines.append(
                f"    {b['bucket']:<20}{b['n']:>10,}"
                f"{_fmt_pct(b['mean_ret']):>12}{_fmt_delta(b['delta_vs_pool']):>10}"
                f"{_fmt_pct(b['win_rate']):>10}{_fmt_pct(b['big_up_rate']):>10}"
                f"{_fmt_pct(b['big_dn_rate']):>10}  {cls}"
            )

    # close_vs_smx 分析
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 五、close_vs_smx (close 相对 SMX 偏离%) × 候选池 T+5d 收益")
    lines.append(" (A_<<-3%, B_-3~-1%, C_-1~1%, D_1~3%, E_>>3%)")
    lines.append("=" * 100)
    for r in results:
        if r is None:
            continue
        lines.append("")
        lines.append(f"  [{r['species']}] 候选池平均 T+5d = {_fmt_pct(r['pool_mean_ret'])}")
        lines.append(f"    {'桶':<20}{'n':>10}{'平均T+5d':>12}{'Δvs池':>10}"
                     f"{'胜率':>10}{'大涨':>10}{'大跌':>10}  增强")
        lines.append("    " + "-" * 96)
        for b in r["close_vs_smx_buckets"]:
            cls = _classify_enhancement(b["delta_vs_pool"], b["n"])
            lines.append(
                f"    {b['bucket']:<20}{b['n']:>10,}"
                f"{_fmt_pct(b['mean_ret']):>12}{_fmt_delta(b['delta_vs_pool']):>10}"
                f"{_fmt_pct(b['win_rate']):>10}{_fmt_pct(b['big_up_rate']):>10}"
                f"{_fmt_pct(b['big_dn_rate']):>10}  {cls}"
            )

    # 结论
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 六、SMX 增强效应汇总 (仅列出 |Δ| > 0.5% AND n >= 500 的桶)")
    lines.append("=" * 100)
    significant_count = 0
    for r in results:
        if r is None:
            continue
        all_buckets = (
            [(b, "slope", r["species"]) for b in r["slope_buckets"]]
            + [(b, "turning_up", r["species"]) for b in r["turning_up_buckets"]]
            + [(b, "flat", r["species"]) for b in r["flat_buckets"]]
            + [(b, "close_vs_smx", r["species"]) for b in r["close_vs_smx_buckets"]]
        )
        for b, dim, sp in all_buckets:
            cls = _classify_enhancement(b["delta_vs_pool"], b["n"])
            if cls in ("正向增强", "负向减损"):
                lines.append(
                    f"  [{sp:<16}] {dim:<14} {b['bucket']:<20}"
                    f"n={b['n']:>7,}  Δ={_fmt_delta(b['delta_vs_pool']):>8}  → {cls}"
                )
                significant_count += 1
    if significant_count == 0:
        lines.append("  (无显著增强/减损的 SMX 桶)")
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 报告结束")
    lines.append("=" * 100)

    PathGuard.ensure_dir(report_path.parent)
    PathGuard.write_bytes(str(report_path), "\n".join(lines).encode("utf-8"))
    print(f"\n  报告已写入: {report_path}")


def save_detail_parquet(results: list, detail_path: Path):
    rows = []
    for r in results:
        if r is None:
            continue
        for dim_key, dim_name in [
            ("slope_buckets", "slope"),
            ("turning_up_buckets", "turning_up"),
            ("flat_buckets", "flat"),
            ("close_vs_smx_buckets", "close_vs_smx"),
        ]:
            for b in r[dim_key]:
                rows.append({
                    "species": r["species"],
                    "dimension": dim_name,
                    "bucket": b["bucket"],
                    "n": b["n"],
                    "mean_ret_5d_fwd": b["mean_ret"],
                    "delta_vs_pool": b["delta_vs_pool"],
                    "win_rate": b["win_rate"],
                    "big_up_rate": b["big_up_rate"],
                    "big_dn_rate": b["big_dn_rate"],
                    "pool_n": r["pool_n"],
                    "pool_mean_ret": r["pool_mean_ret"],
                })
    if not rows:
        return
    detail_df = pl.DataFrame(rows)
    PathGuard.write_parquet(detail_df, str(detail_path))
    print(f"  详细数据已写入: {detail_path}  ({len(detail_df)} 行)")


if __name__ == "__main__":
    main()
