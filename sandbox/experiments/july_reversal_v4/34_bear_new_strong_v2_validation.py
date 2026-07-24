"""34 BearNewStrong V2 — 加入 '持续性验证' 的熊市新产生强势股物种

V1 (33号) 失败原因分析:
  - 候选数过多 (177 天平均 18.4 只/天, 93.2% 天有 >= 10 只)
  - 仅验证单日/单周信号 (rp_5d > 0 + alpha_5d > 0)
  - 大量 '昙花一现' 的假强势股被选入, T+5d 后跌回

V2 核心改进: 加入 '持续性验证' (宁缺毋滥)
  - 不只验证单日信号, 而是验证 '连续 N 日' 的持续成长
  - 真强势股应该 '连续上涨 + 资金持续流入 + 量能持续放大 + 突破前高'

V2 设计原理 (在 V1 基础上加入 4 项持续性验证):
  核心 5 项 (同 V1):
    1. 熊市环境: market regime = bear
    2. 新产生 (不是前期高位): rp_60d in [-5%, +5%]
    3. 开始上涨且不跟随大盘: rp_5d > 0 AND market_ret_5d < 0 AND alpha_5d > 0
    4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%]
    5. 资金与量能配合: vol > mavol5 AND jzd diff > 0

  新增 4 项持续性验证 (V2 关键改进):
    6. 连续上涨: close 连续 3 日上涨 (不是单日反弹)
    7. 资金持续流入: jzd 连续 3 日上升 (主力资金真持续流入)
    8. 量能持续放大: vol 连续 3 日 > mavol5 (持续放量, 不是单日放量)
    9. 突破前高: close >= rolling max(close, 20) (真突破 20 日高点)

V2 评分公式 (相对强度 + 持续性权重最大):
  score = 2.0 * alpha_5d_z              # 相对强度 (核心: 不跟随下跌)
        + 1.5 * rp_5d_z                  # 近期动能
        + 1.0 * consecutive_up_z         # 连续上涨天数 (持续性)
        + 1.0 * jzd_persistence_z        # 资金持续流入 (持续性)
        + 0.5 * breakout_strength_z      # 突破强度
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "34_bear_new_strong_v2_report.txt"
BEAR_NEW_STRONG_V2_PARQUET = OUTPUT_DIR / "34_bear_new_strong_v2_top20.parquet"

SPECIES_FILES = {
    "v8":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    "v4":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v2":        PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet",
    "vanguard":  PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "vtype":     PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet",
    "reversal":  PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet",
    "cross_mp":  PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
}

FORWARD_DAYS = 5
TOP_N = 20
WARMUP_DAYS = 200

# V2 硬过滤阈值
RP_60D_MIN = -0.05
RP_60D_MAX = 0.05
RP_5D_MIN = 0.0
RP_20D_MIN = 0.0
RP_20D_MAX = 0.20
MARKET_RET_5D_MAX = 0.0
ALPHA_5D_MIN = 0.0

# V2 持续性验证阈值
CONSECUTIVE_UP_MIN = 3      # 连续 3 日上涨
JZD_CONSECUTIVE_UP_MIN = 3  # jzd 连续 3 日上升
VOL_CONSECUTIVE_HIGH_MIN = 3  # vol 连续 3 日 > mavol5

# ============== 工具函数 ==============

def log(msg):
    print(msg)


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


def load_raw_close(start_date, end_date):
    files = _list_parquet_files(start_date, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    return raw


def load_cs_factors(start_date, end_date, factors):
    warmup_start = start_date - timedelta(days=WARMUP_DAYS)
    files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    cs = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in factors})
    return cs


def compute_forward_returns(raw, forward_days=FORWARD_DAYS):
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        pl.col("close").shift(-forward_days).over("symbol").alias("close_t5")
    )
    raw = raw.with_columns(
        ((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd_ret_5d")
    )
    raw = raw.filter(pl.col("close_t5").is_not_null())
    return raw.select(["date", "symbol", "close", "close_t5", "fwd_ret_5d"])


def compute_market_features(raw):
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns(
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d")
    )

    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if isinstance(ret5d, float) and np.isnan(ret5d):
            return None
        if ret5d < -0.03:
            return "panic"
        if ma20 < ma60 and ret5d < -0.01:
            return "bear"
        if ma20 > ma60 and ret5d > 0:
            return "bull"
        return "sideways"

    ma20_arr = daily["market_ma20"].to_list()
    ma60_arr = daily["market_ma60"].to_list()
    ret5d_arr = daily["market_ret_5d"].to_list()
    regime_arr = [_classify(m20, m60, r) for m20, m60, r in zip(ma20_arr, ma60_arr, ret5d_arr)]
    daily = daily.with_columns(pl.Series("regime", regime_arr, dtype=pl.Utf8))
    daily = daily.filter(pl.col("regime").is_not_null())
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_5d", "regime"])


def load_species_top20():
    out = {}
    for name, path in SPECIES_FILES.items():
        if not path.exists():
            continue
        df = pl.read_parquet(str(path))
        if "date" not in df.columns or "symbol" not in df.columns or "rank" not in df.columns:
            continue
        df = df.select(["date", "symbol", "rank"])
        df = df.unique(subset=["date", "symbol"])
        out[name] = df
    return out


# ============== BearNewStrong V2 物种实现 ==============

def compute_bear_new_strong_v2_features(df):
    """计算 BearNewStrong V2 物种所需的全部特征 (V1 + 持续性验证)"""
    df = df.sort(["symbol", "date"])

    # 收益
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])

    # alpha_5d = 个股 5日收益 - 市场 5日收益
    df = df.with_columns(
        (pl.col("_rp_5d") - pl.col("market_ret_5d")).cast(pl.Float32).alias("_alpha_5d")
    )

    # 20 日最高收盘价 + 突破比
    df = df.with_columns(
        pl.col("close").rolling_max(20).over("symbol").alias("_high_20")
    )
    df = df.with_columns(
        (pl.col("close") / pl.col("_high_20")).cast(pl.Float32).alias("_breakout_ratio")
    )

    # jzd diff (资金流入)
    df = df.with_columns(
        pl.col("d_jzd").diff().over("symbol").cast(pl.Float32).alias("_delta_jzd")
    )

    # vol ratio (量能比)
    df = df.with_columns(
        (pl.col("volume") / pl.col("d_mavol5").replace(0, None)).cast(pl.Float32).alias("_vol_ratio")
    )

    # === V2 新增: 持续性验证 ===

    # 1. 连续上涨天数 (close 连续上涨)
    # 思路: 计算 close > prev_close 的布尔值, 然后用 rle 计算连续 True 的长度
    df = df.with_columns(
        (pl.col("close") > pl.col("close").shift(1).over("symbol")).alias("_up_today")
    )
    # 用滚动窗口计算近 N 日上涨天数
    df = df.with_columns(
        pl.col("_up_today").rolling_sum(window_size=CONSECUTIVE_UP_MIN, min_periods=1).over("symbol").alias("_recent_up_days")
    )
    # 连续上涨: 近 N 日全部上涨
    df = df.with_columns(
        (pl.col("_recent_up_days") >= CONSECUTIVE_UP_MIN).alias("_consecutive_up")
    )

    # 2. jzd 连续上升天数
    df = df.with_columns(
        (pl.col("d_jzd") > pl.col("d_jzd").shift(1).over("symbol")).alias("_jzd_up_today")
    )
    df = df.with_columns(
        pl.col("_jzd_up_today").rolling_sum(window_size=JZD_CONSECUTIVE_UP_MIN, min_periods=1).over("symbol").alias("_recent_jzd_up_days")
    )
    df = df.with_columns(
        (pl.col("_recent_jzd_up_days") >= JZD_CONSECUTIVE_UP_MIN).alias("_jzd_persistent_up")
    )

    # 3. vol 连续 > mavol5 天数
    df = df.with_columns(
        (pl.col("volume") > pl.col("d_mavol5")).alias("_vol_high_today")
    )
    df = df.with_columns(
        pl.col("_vol_high_today").rolling_sum(window_size=VOL_CONSECUTIVE_HIGH_MIN, min_periods=1).over("symbol").alias("_recent_vol_high_days")
    )
    df = df.with_columns(
        (pl.col("_recent_vol_high_days") >= VOL_CONSECUTIVE_HIGH_MIN).alias("_vol_persistent_high")
    )

    # 4. 突破前高 (真突破: close >= high_20)
    df = df.with_columns(
        (pl.col("close") >= pl.col("_high_20")).alias("_breakout_high")
    )

    # 持续性综合评分 (0-4, 满足几项)
    df = df.with_columns(
        (
            pl.col("_consecutive_up").cast(pl.Int32)
            + pl.col("_jzd_persistent_up").cast(pl.Int32)
            + pl.col("_vol_persistent_high").cast(pl.Int32)
            + pl.col("_breakout_high").cast(pl.Int32)
        ).alias("_persistence_score")
    )

    # 连续上涨天数 (用于评分)
    df = df.with_columns(
        pl.col("_recent_up_days").cast(pl.Float32).alias("_consecutive_up_days")
    )

    return df


def compute_bear_new_strong_v2_scores(df, target_dates):
    """计算 BearNewStrong V2 物种评分

    硬过滤 (9 项全部满足, 宁缺毋滥):
      1. (外部) market regime = bear
      2. 新产生: rp_60d in [-5%, +5%]
      3. 开始上涨且不跟随大盘: rp_5d > 0 AND market_ret_5d < 0 AND alpha_5d > 0
      4. 早期成长: rp_20d in [0%, 20%]
      5. 资金与量能配合: vol > mavol5 AND jzd diff > 0
      6. 连续上涨: close 连续 3 日上涨
      7. 资金持续流入: jzd 连续 3 日上升
      8. 量能持续放大: vol 连续 3 日 > mavol5
      9. 突破前高: close >= rolling max(close, 20)
    """
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    # 硬过滤 (V1 5 项 + V2 4 项持续性验证)
    df = df.filter(
        # V1 核心 5 项
        (pl.col("_rp_60d") >= RP_60D_MIN)
        & (pl.col("_rp_60d") <= RP_60D_MAX)
        & pl.col("_rp_60d").is_not_null()
        & (pl.col("_rp_5d") > RP_5D_MIN)
        & pl.col("_rp_5d").is_not_null()
        & (pl.col("market_ret_5d") < MARKET_RET_5D_MAX)
        & (pl.col("_alpha_5d") > ALPHA_5D_MIN)
        & pl.col("_alpha_5d").is_not_null()
        & (pl.col("_rp_20d") >= RP_20D_MIN)
        & (pl.col("_rp_20d") <= RP_20D_MAX)
        & pl.col("_rp_20d").is_not_null()
        & (pl.col("_vol_ratio") > 1.0)
        & pl.col("_vol_ratio").is_not_null()
        & (pl.col("_delta_jzd") > 0)
        & pl.col("_delta_jzd").is_not_null()
        # V2 持续性验证 4 项
        & pl.col("_consecutive_up")
        & pl.col("_jzd_persistent_up")
        & pl.col("_vol_persistent_high")
        & pl.col("_breakout_high")
    )
    if df.is_empty():
        return pl.DataFrame()

    # 截面标准化
    df = df.with_columns([
        ((pl.col("_alpha_5d") - pl.col("_alpha_5d").mean().over("date"))
         / pl.col("_alpha_5d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_alpha_z"),
        ((pl.col("_rp_5d") - pl.col("_rp_5d").mean().over("date"))
         / pl.col("_rp_5d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_rp_5d_z"),
        ((pl.col("_consecutive_up_days") - pl.col("_consecutive_up_days").mean().over("date"))
         / pl.col("_consecutive_up_days").std().over("date").replace(0, None)).cast(pl.Float32).alias("_consec_up_z"),
        ((pl.col("_recent_jzd_up_days") - pl.col("_recent_jzd_up_days").mean().over("date"))
         / pl.col("_recent_jzd_up_days").std().over("date").replace(0, None)).cast(pl.Float32).alias("_jzd_persist_z"),
        ((pl.col("_breakout_ratio") - pl.col("_breakout_ratio").mean().over("date"))
         / pl.col("_breakout_ratio").std().over("date").replace(0, None)).cast(pl.Float32).alias("_breakout_z"),
    ])

    # 评分公式 (相对强度 + 持续性权重最大)
    df = df.with_columns(
        (
            2.0 * pl.col("_alpha_z").fill_null(0.0)
            + 1.5 * pl.col("_rp_5d_z").fill_null(0.0)
            + 1.0 * pl.col("_consec_up_z").fill_null(0.0)
            + 1.0 * pl.col("_jzd_persist_z").fill_null(0.0)
            + 0.5 * pl.col("_breakout_z").fill_null(0.0)
        ).cast(pl.Float32).alias("final_score")
    )

    df = df.sort(["date", "final_score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)

    return df.select(["date", "symbol", "final_score"])


def stats_block(df, label):
    s = df["fwd_ret_5d"].drop_nulls()
    if len(s) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    s_arr = s.to_numpy()
    s_filtered = s_arr[np.isfinite(s_arr)]
    if len(s_filtered) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    return {
        "label": label,
        "n": len(s_filtered),
        "mean": float(np.mean(s_filtered)),
        "median": float(np.median(s_filtered)),
        "win_rate": float((s_filtered > 0).mean()),
        "big_up": float((s_filtered > 0.05).mean()),
        "big_dn": float((s_filtered < -0.05).mean()),
    }


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def main():
    log("=" * 100)
    log(" 34 BearNewStrong V2 — 加入 '持续性验证' 的熊市新产生强势股物种")
    log("=" * 100)
    log("")
    log("V1 (33号) 失败原因:")
    log("  - 候选数过多 (177 天平均 18.4 只/天)")
    log("  - 仅验证单日/单周信号, 大量 '昙花一现' 假强势股被选入")
    log("")
    log("V2 核心改进: 加入 '持续性验证' (宁缺毋滥)")
    log("  真强势股应该 '连续上涨 + 资金持续流入 + 量能持续放大 + 突破前高'")
    log("")
    log("V2 设计原理 (V1 5 项 + 新增 4 项持续性验证):")
    log("  核心 5 项 (同 V1):")
    log("    1. 熊市环境: market regime = bear")
    log("    2. 新产生 (不是前期高位): rp_60d in [-5%, +5%]")
    log("    3. 开始上涨且不跟随大盘: rp_5d > 0 AND market_ret_5d < 0 AND alpha_5d > 0")
    log("    4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%]")
    log("    5. 资金与量能配合: vol > mavol5 AND jzd diff > 0")
    log("")
    log("  新增 4 项持续性验证 (V2 关键改进):")
    log("    6. 连续上涨: close 连续 3 日上涨 (不是单日反弹)")
    log("    7. 资金持续流入: jzd 连续 3 日上升 (主力资金真持续流入)")
    log("    8. 量能持续放大: vol 连续 3 日 > mavol5 (持续放量, 不是单日放量)")
    log("    9. 突破前高: close >= rolling max(close, 20) (真突破 20 日高点)")
    log("")
    log("  V2 评分公式 (相对强度 + 持续性权重最大):")
    log("    score = 2.0*alpha_5d_z + 1.5*rp_5d_z + 1.0*consec_up_z + 1.0*jzd_persist_z + 0.5*breakout_z")
    log("")

    # Step 1: 加载子物种 top20
    log("[Step 1] 加载子物种 top20 ...")
    species_data = load_species_top20()
    for name, df in species_data.items():
        log(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    # Step 2: 日期范围
    all_dates = set()
    for df in species_data.values():
        for d in df["date"].unique().to_list():
            all_dates.add(d)
    min_date = min(all_dates)
    max_date = max(all_dates)
    log(f"\n[Step 2] 日期范围: {min_date} ~ {max_date}")

    # Step 3: 加载 raw close + regime + forward return
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)
    log(f"\n[Step 3] 加载 raw close [{raw_start} ~ {raw_end}] ...")
    raw = load_raw_close(raw_start, raw_end)
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)
    log(f"  regime 分布:")
    regime_counts = regime_df.group_by("regime").len().sort("len", descending=True)
    for row in regime_counts.iter_rows(named=True):
        log(f"    {row['regime']:<10} {row['len']:>6} 天 ({row['len']/len(regime_df)*100:.1f}%)")

    # Step 4: 加载 CS 因子
    log(f"\n[Step 4] 加载 CS 因子 (rsi1, jzd, adx, mavol5) ...")
    cs_factors = ["rsi1", "jzd", "adx", "mavol5"]
    cs = load_cs_factors(min_date, max_date, cs_factors)
    log(f"  CS 行数: {len(cs):,}")

    # Step 5: 合并
    log(f"\n[Step 5] 合并 raw + cs + market regime ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(cs, on=["symbol", "date"], how="inner")
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]), on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后行数: {len(df):,}")
    del raw, cs
    import gc
    gc.collect()

    # Step 6: 计算 V2 特征
    log(f"\n[Step 6] 计算 BearNewStrong V2 特征 (含持续性验证) ...")
    df = compute_bear_new_strong_v2_features(df)

    # Step 7: 选股
    bear_dates = regime_df.filter(pl.col("regime") == "bear")["date"].to_list()
    log(f"\n[Step 7] Bear regime 日期数: {len(bear_dates)}")
    log(f"  BearNewStrong V2 选股 (仅在 bear regime 中) ...")

    bns_v2_scores = compute_bear_new_strong_v2_scores(df, bear_dates)
    if bns_v2_scores.is_empty():
        log("  ✗ BearNewStrong V2 无候选 (硬过滤过严, 持续性验证排除了所有候选)")
        # 生成空报告
        _generate_empty_report(min_date, max_date, len(bear_dates))
        return
    log(f"  ✓ BearNewStrong V2 候选: {len(bns_v2_scores):,} 行, {bns_v2_scores['date'].n_unique()} 天")
    log(f"     平均候选数/天: {len(bns_v2_scores) / bns_v2_scores['date'].n_unique():.1f}")

    bns_v2_scores.write_parquet(str(BEAR_NEW_STRONG_V2_PARQUET))
    log(f"  已保存: {BEAR_NEW_STRONG_V2_PARQUET}")

    # Step 8: 关联 forward return
    log(f"\n[Step 8] 关联 forward return + regime ...")
    bns_v2_with_ret = bns_v2_scores.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    ).join(
        regime_df.select(["date", "regime", "market_ret_5d"]),
        on="date", how="left"
    )

    # 各物种在 bear regime 的表现
    species_with_ret = {}
    for name, df_sp in species_data.items():
        joined = df_sp.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime"]),
            on="date", how="left"
        )
        species_with_ret[name] = joined

    # Step 9: 随机 baseline
    log(f"\n[Step 9] 计算随机 baseline (bear regime) ...")
    rng = np.random.default_rng(42)
    fwd_bear = fwd.join(
        regime_df.filter(pl.col("regime") == "bear").select(["date"]),
        on="date", how="inner"
    )
    rng_rows = []
    for d, group in fwd_bear.to_pandas().groupby("date"):
        if len(group) <= TOP_N:
            picked = group
        else:
            picked = group.sample(n=TOP_N, random_state=int(rng.integers(0, 2**31 - 1)))
        for _, row in picked.iterrows():
            rng_rows.append({"date": d, "fwd_ret_5d": row["fwd_ret_5d"]})
    random_bear = pl.DataFrame(rng_rows) if rng_rows else pl.DataFrame()
    log(f"  random bear baseline: {len(random_bear)} 行")

    # Step 10: 生成报告
    log(f"\n[Step 10] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 34 BearNewStrong V2 验证报告 — 加入持续性验证的熊市新产生强势股物种")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {len(bear_dates)}")
    lines.append("")

    lines.append("V1 (33号) 失败原因:")
    lines.append("  - 候选数过多 (177 天平均 18.4 只/天)")
    lines.append("  - 仅验证单日/单周信号, 大量 '昙花一现' 假强势股被选入")
    lines.append("")
    lines.append("V2 核心改进: 加入 '持续性验证' (宁缺毋滥)")
    lines.append("  真强势股应该 '连续上涨 + 资金持续流入 + 量能持续放大 + 突破前高'")
    lines.append("")
    lines.append("V2 设计原理 (V1 5 项 + 新增 4 项持续性验证):")
    lines.append("  核心 5 项 (同 V1):")
    lines.append("    1. 熊市环境: market regime = bear")
    lines.append("    2. 新产生 (不是前期高位): rp_60d in [-5%, +5%]")
    lines.append("    3. 开始上涨且不跟随大盘: rp_5d > 0 AND market_ret_5d < 0 AND alpha_5d > 0")
    lines.append("    4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%]")
    lines.append("    5. 资金与量能配合: vol > mavol5 AND jzd diff > 0")
    lines.append("")
    lines.append("  新增 4 项持续性验证 (V2 关键改进):")
    lines.append("    6. 连续上涨: close 连续 3 日上涨 (不是单日反弹)")
    lines.append("    7. 资金持续流入: jzd 连续 3 日上升 (主力资金真持续流入)")
    lines.append("    8. 量能持续放大: vol 连续 3 日 > mavol5 (持续放量)")
    lines.append("    9. 突破前高: close >= rolling max(close, 20) (真突破)")
    lines.append("")
    lines.append("  V2 评分公式 (相对强度 + 持续性权重最大):")
    lines.append("    score = 2.0*alpha_5d_z + 1.5*rp_5d_z + 1.0*consec_up_z + 1.0*jzd_persist_z + 0.5*breakout_z")
    lines.append("")

    # 整体对比
    lines.append("=" * 100)
    lines.append(" 一、Bear Regime 整体 T+5d 收益对比 (BearNewStrong V2 vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<22}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 82)
    sources = [("random_bear", random_bear),
               ("BearNewStrong_V2", bns_v2_with_ret)] + \
              [(name, species_with_ret[name].filter(pl.col("regime") == "bear"))
               for name in species_data.keys()]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<22}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # V2 vs V1 vs reversal 详细对比
    lines.append("=" * 100)
    lines.append(" 二、BearNewStrong V2 vs V1 vs Reversal 在 Bear Regime 详细对比")
    lines.append("=" * 100)
    v2_st = stats_block(bns_v2_with_ret, "BearNewStrong V2")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    rnd_st = stats_block(random_bear, "random")
    lines.append(f"\n  {'指标':<15}{'BNS-V2':>15}{'Reversal':>15}{'Random':>15}{'V2-R':>12}{'V2-Rev':>12}")
    lines.append("-" * 90)
    for metric, key in [("n", "n"), ("mean", "mean"), ("median", "median"),
                         ("win_rate", "win_rate"), ("big_up", "big_up"), ("big_dn", "big_dn")]:
        if metric == "n":
            lines.append(f"  {metric:<15}{v2_st[key]:>15,}{rev_st[key]:>15,}{rnd_st[key]:>15,}{'':>12}{'':>12}")
        else:
            d_v2_r = v2_st[key] - rnd_st[key] if not (np.isnan(v2_st[key]) or np.isnan(rnd_st[key])) else np.nan
            d_v2_rev = v2_st[key] - rev_st[key] if not (np.isnan(v2_st[key]) or np.isnan(rev_st[key])) else np.nan
            lines.append(
                f"  {metric:<15}"
                f"{fmt_pct(v2_st[key], 13):>15}"
                f"{fmt_pct(rev_st[key], 13):>15}"
                f"{fmt_pct(rnd_st[key], 13):>15}"
                f"{fmt_pct(d_v2_r, 10):>12}"
                f"{fmt_pct(d_v2_rev, 10):>12}"
            )
    lines.append("")

    # 候选数分布 (V2 vs V1)
    lines.append("=" * 100)
    lines.append(" 三、候选数分布对比 (V2 持续性验证应大幅减少候选数)")
    lines.append("=" * 100)
    n_per_day = bns_v2_with_ret.group_by("date").len().sort("len")
    n_arr = n_per_day["len"].to_numpy()
    lines.append(f"\n  V2 候选数统计:")
    lines.append(f"    总天数: {len(n_per_day)}")
    lines.append(f"    平均候选数/天: {n_arr.mean():.1f}")
    lines.append(f"    中位数: {np.median(n_arr):.0f}")
    lines.append(f"    最大: {n_arr.max()}")
    lines.append(f"    最小: {n_arr.min()}")
    lines.append(f"    分布:")
    for threshold in [1, 5, 10, 15, 20]:
        cnt = (n_arr >= threshold).sum()
        lines.append(f"      >= {threshold} 只/天: {cnt} 天 ({cnt/len(n_per_day)*100:.1f}%)")
    lines.append(f"\n  对比 V1 (33号): 平均 18.4 只/天, 93.2% 天有 >= 10 只")
    lines.append(f"  V2 持续性验证是否有效减少候选数: {'是' if n_arr.mean() < 18.4 else '否'}")
    lines.append("")

    # V2 在历史 bear 月份的表现
    lines.append("=" * 100)
    lines.append(" 四、BearNewStrong V2 在历史 bear 月份的表现")
    lines.append("=" * 100)
    v2_monthly = bns_v2_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("v2_mean"),
        pl.col("fwd_ret_5d").count().alias("v2_n"),
    ).sort("ym")
    rev_monthly = species_with_ret["reversal"].filter(pl.col("regime") == "bear").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    ).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rev_mean"),
        pl.col("fwd_ret_5d").count().alias("rev_n"),
    ).sort("ym")
    rnd_monthly = random_bear.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rnd_mean"),
    ).sort("ym")
    monthly = v2_monthly.join(rev_monthly, on="ym", how="outer", suffix="_rev").join(rnd_monthly, on="ym", how="outer", suffix="_rnd").sort("ym")
    lines.append(f"\n  {'月份':<10}{'BNS-V2':>17}{'Reversal':>15}{'Random':>15}{'V2-R':>12}{'V2-Rev':>12}")
    lines.append("-" * 90)
    for row in monthly.iter_rows(named=True):
        ym = row["ym"] if row["ym"] is not None else (row.get("ym_rev") or row.get("ym_rnd") or "?")
        v2_m = row.get("v2_mean")
        rev_m = row.get("rev_mean")
        rnd_m = row.get("rnd_mean")
        v2_n = row.get("v2_n") or 0
        rev_n = row.get("rev_n") or 0
        d_v2_r = v2_m - rnd_m if v2_m is not None and rnd_m is not None else np.nan
        d_v2_rev = v2_m - rev_m if v2_m is not None and rev_m is not None else np.nan
        lines.append(
            f"  {ym:<10}"
            f"{fmt_pct(v2_m, 12) + f' ({v2_n})':>17}"
            f"{fmt_pct(rev_m, 12) + f' ({rev_n})':>15}"
            f"{fmt_pct(rnd_m, 13):>15}"
            f"{fmt_pct(d_v2_r, 10):>12}"
            f"{fmt_pct(d_v2_rev, 10):>12}"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    if not np.isnan(v2_st["mean"]):
        delta_v2_r = v2_st["mean"] - rnd_st["mean"] if not np.isnan(rnd_st["mean"]) else np.nan
        delta_v2_rev = v2_st["mean"] - rev_st["mean"] if not np.isnan(rev_st["mean"]) else np.nan
        lines.append(f"\n  BearNewStrong V2 整体 (bear regime):")
        lines.append(f"    mean:     {fmt_pct(v2_st['mean'])}  (n={v2_st['n']})")
        lines.append(f"    win_rate: {fmt_pct(v2_st['win_rate'])}")
        lines.append(f"    big_up:   {fmt_pct(v2_st['big_up'])}")
        lines.append(f"    big_dn:   {fmt_pct(v2_st['big_dn'])}")
        lines.append(f"  vs Random:  Δmean = {fmt_pct(delta_v2_r)}")
        lines.append(f"  vs Reversal: Δmean = {fmt_pct(delta_v2_rev)}")
    lines.append("")
    lines.append("  原理性结论:")
    lines.append("    1. V2 加入 4 项持续性验证 (连续上涨 + 资金持续 + 量能持续 + 突破前高)")
    lines.append("    2. 持续性验证是否有效提高质量: 见候选数分布和 mean 对比")
    lines.append("    3. 真强势股应该满足 '持续成长' 而非 '单日反弹'")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    log(f"  BearNewStrong V2 picks: {BEAR_NEW_STRONG_V2_PARQUET}")


def _generate_empty_report(min_date, max_date, n_bear_days):
    lines = []
    lines.append("=" * 100)
    lines.append(" 34 BearNewStrong V2 验证报告 — 加入持续性验证的熊市新产生强势股物种")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {n_bear_days}")
    lines.append("")
    lines.append("结果: V2 无候选 (硬过滤过严, 4 项持续性验证排除了所有候选)")
    lines.append("")
    lines.append("原理性结论:")
    lines.append("  V2 持续性验证 (连续 3 日上涨 + 资金持续 3 日 + 量能持续 3 日 + 突破前高)")
    lines.append("  在历史 bear regime 中极少同时满足, 说明:")
    lines.append("  - 熊市中真正 '持续成长' 的强势股极其稀少")
    lines.append("  - 简单的持续性验证可能过严, 需要调整阈值")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
