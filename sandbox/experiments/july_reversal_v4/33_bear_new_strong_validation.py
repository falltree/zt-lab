"""33 BearNewStrong 物种验证 — 从原理出发设计 "熊市中产生并成长的强势股" 物种

设计原理 (从用户明确定义出发):
  熊市强势股 = "在熊市中产生并开始上涨的股票, 不跟随市场下跌, 连续上涨, 早期可追"
  - 不是 "前期已经强势的股" (熊市来临时已在高位 → 会大幅补跌)
  - 不是 "熊市中已经大幅上涨的股" (追高风险大)
  - 是 "熊市中新产生并开始成长的强势股" (早期可追)

三大核心特征 (区别于前期强势股和已大涨股):
  1. 新产生 (不是前期高位):
     - rp_60d 在 [-5%, +5%] 范围 (前期平稳, 没大涨也没大跌, 刚启动)
     - 排除 rp_60d > 5% (前期强势股, 熊市来临时已在高位)
     - 排除 rp_60d < -5% (前期超跌股, 属于 reversal 范畴)
  2. 开始上涨且不跟随大盘:
     - rp_5d > 0 (个股近 5 日上涨)
     - market_ret_5d < 0 (大盘同期下跌)
     - alpha_5d = rp_5d - market_ret_5d > 0 (相对强度为正, 不跟随下跌)
  3. 早期成长 (不是已经大涨):
     - rp_20d 在 [0%, 20%] 范围 (启动后涨幅适中, 未到高位)
     - 排除 rp_20d > 20% (已经大幅上涨, 追高风险)

附加信号 (确认成长性):
  4. 量能放大: vol > mavol5 (资金介入)
  5. 资金流入: jzd diff > 0 (主力资金流入)
  6. 突破迹象: close >= rolling max(close, 20) * 0.95 (接近或突破 20 日高点)

评分公式 (从原理出发, 相对强度权重最大):
  score = 2.0 * alpha_5d_z              # 相对强度 (核心: 不跟随下跌)
        + 1.5 * rp_5d_z                  # 近期动能 (开始上涨)
        + 1.0 * vol_ratio_z              # 量能放大 (资金介入)
        + 1.0 * jzd_delta_z              # 资金流入
        + 0.5 * breakout_z               # 突破迹象

对比基线:
  - reversal (V6d): 超跌反弹 (rp_60d <= -5%, 与本物种完全不同范畴)
  - BearStrong (32号): 前期强势股 (rp_60d > 0, 已被验证失败)
  - vtype / cross_mp / random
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
REPORT_PATH = OUTPUT_DIR / "33_bear_new_strong_report.txt"
BEAR_NEW_STRONG_PARQUET = OUTPUT_DIR / "33_bear_new_strong_top20.parquet"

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

# BearNewStrong 硬过滤阈值
RP_60D_MIN = -0.05      # 前期没大跌 (排除 reversal 范畴)
RP_60D_MAX = 0.05       # 前期没大涨 (排除前期强势股)
RP_5D_MIN = 0.0         # 近 5 日上涨
RP_20D_MIN = 0.0        # 启动后上涨
RP_20D_MAX = 0.20       # 但涨幅 < 20% (早期, 未到高位)
MARKET_RET_5D_MAX = 0.0 # 大盘下跌
ALPHA_5D_MIN = 0.0      # 相对强度为正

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


# ============== BearNewStrong 物种实现 ==============

def compute_bear_new_strong_features(df):
    """计算 BearNewStrong 物种所需的全部特征

    输入: df[symbol, date, close, volume, d_rsi1, d_jzd, d_adx, d_mavol5, market_ret_5d]
    输出: 添加列
      _rp_5d, _rp_20d, _rp_60d: 5/20/60 日收益
      _alpha_5d: 个股 5 日收益 - 市场 5 日收益 (相对强度)
      _high_20: 20 日最高收盘价
      _breakout_ratio: close / high_20 (接近 1 = 突破)
      _delta_jzd: jzd 日 diff (资金流入方向)
      _vol_ratio: vol / mavol5 (量能比)
    """
    # 收益
    df = df.sort(["symbol", "date"])
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])

    # alpha_5d = 个股 5日收益 - 市场 5日收益 (相对强度, 不跟随下跌)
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

    return df


def compute_bear_new_strong_scores(df, target_dates):
    """计算 BearNewStrong 物种评分

    硬过滤 (5 大核心特征全部满足, 宁缺毋滥):
      1. (外部) market regime = bear
      2. 新产生 (不是前期高位): rp_60d in [-5%, +5%]
      3. 开始上涨且不跟随大盘:
         - rp_5d > 0
         - market_ret_5d < 0
         - alpha_5d > 0
      4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%]
      5. 资金与量能配合: vol > mavol5 AND jzd diff > 0

    评分公式 (相对强度权重最大):
      score = 2.0 * alpha_5d_z              # 相对强度 (核心)
            + 1.5 * rp_5d_z                  # 近期动能
            + 1.0 * vol_ratio_z              # 量能放大
            + 1.0 * jzd_delta_z              # 资金流入
            + 0.5 * breakout_z               # 突破迹象
    """
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    # 硬过滤 (5 大核心特征)
    df = df.filter(
        # 2. 新产生: rp_60d in [-5%, +5%]
        (pl.col("_rp_60d") >= RP_60D_MIN)
        & (pl.col("_rp_60d") <= RP_60D_MAX)
        & pl.col("_rp_60d").is_not_null()
        # 3. 开始上涨且不跟随大盘
        & (pl.col("_rp_5d") > RP_5D_MIN)
        & pl.col("_rp_5d").is_not_null()
        & (pl.col("market_ret_5d") < MARKET_RET_5D_MAX)
        & (pl.col("_alpha_5d") > ALPHA_5D_MIN)
        & pl.col("_alpha_5d").is_not_null()
        # 4. 早期成长: rp_20d in [0%, 20%]
        & (pl.col("_rp_20d") >= RP_20D_MIN)
        & (pl.col("_rp_20d") <= RP_20D_MAX)
        & pl.col("_rp_20d").is_not_null()
        # 5. 资金与量能配合
        & (pl.col("_vol_ratio") > 1.0)
        & pl.col("_vol_ratio").is_not_null()
        & (pl.col("_delta_jzd") > 0)
        & pl.col("_delta_jzd").is_not_null()
    )
    if df.is_empty():
        return pl.DataFrame()

    # 截面标准化 (按 date 分组 zscore)
    df = df.with_columns([
        ((pl.col("_alpha_5d") - pl.col("_alpha_5d").mean().over("date"))
         / pl.col("_alpha_5d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_alpha_z"),
        ((pl.col("_rp_5d") - pl.col("_rp_5d").mean().over("date"))
         / pl.col("_rp_5d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_rp_5d_z"),
        ((pl.col("_vol_ratio") - pl.col("_vol_ratio").mean().over("date"))
         / pl.col("_vol_ratio").std().over("date").replace(0, None)).cast(pl.Float32).alias("_vol_z"),
        ((pl.col("_delta_jzd") - pl.col("_delta_jzd").mean().over("date"))
         / pl.col("_delta_jzd").std().over("date").replace(0, None)).cast(pl.Float32).alias("_jzd_z"),
        ((pl.col("_breakout_ratio") - pl.col("_breakout_ratio").mean().over("date"))
         / pl.col("_breakout_ratio").std().over("date").replace(0, None)).cast(pl.Float32).alias("_breakout_z"),
    ])

    # 评分公式 (相对强度权重最大)
    df = df.with_columns(
        (
            2.0 * pl.col("_alpha_z").fill_null(0.0)
            + 1.5 * pl.col("_rp_5d_z").fill_null(0.0)
            + 1.0 * pl.col("_vol_z").fill_null(0.0)
            + 1.0 * pl.col("_jzd_z").fill_null(0.0)
            + 0.5 * pl.col("_breakout_z").fill_null(0.0)
        ).cast(pl.Float32).alias("final_score")
    )

    # 按 (date, final_score) 排序, 每日 top20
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
    log(" 33 BearNewStrong 物种验证 — 熊市中产生并成长的强势股")
    log("=" * 100)
    log("")
    log("设计原理 (用户明确定义):")
    log("  熊市强势股 = '在熊市中产生并开始上涨, 不跟随市场下跌, 连续上涨, 早期可追'")
    log("  - 不是 '前期已经强势的股' (熊市来临时已在高位 → 会大幅补跌, 32号已验证失败)")
    log("  - 不是 '熊市中已经大幅上涨的股' (追高风险大)")
    log("  - 是 '熊市中新产生并开始成长的强势股' (早期可追)")
    log("")
    log("  5 大核心特征 → 因子映射:")
    log("    1. 熊市环境: market regime = bear")
    log("    2. 新产生 (不是前期高位): rp_60d in [-5%, +5%] (前期平稳, 刚启动)")
    log("       - 排除 rp_60d > 5% (前期强势股, 会补跌)")
    log("       - 排除 rp_60d < -5% (前期超跌股, 属 reversal 范畴)")
    log("    3. 开始上涨且不跟随大盘:")
    log("       - rp_5d > 0 (个股上涨)")
    log("       - market_ret_5d < 0 (大盘下跌)")
    log("       - alpha_5d = rp_5d - market_ret_5d > 0 (相对强度为正)")
    log("    4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%] (涨幅适中, 未到高位)")
    log("       - 排除 rp_20d > 20% (已大涨, 追高风险)")
    log("    5. 资金与量能配合: vol > mavol5 (放量) AND jzd diff > 0 (资金流入)")
    log("")
    log("  评分公式 (相对强度权重最大):")
    log("    score = 2.0*alpha_5d_z + 1.5*rp_5d_z + 1.0*vol_z + 1.0*jzd_z + 0.5*breakout_z")
    log("")

    # Step 1: 加载子物种 top20 (用于对比)
    log("[Step 1] 加载子物种 top20 ...")
    species_data = load_species_top20()
    for name, df in species_data.items():
        log(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    # Step 2: 确定 bear regime 日期范围
    all_dates = set()
    for df in species_data.values():
        for d in df["date"].unique().to_list():
            all_dates.add(d)
    min_date = min(all_dates)
    max_date = max(all_dates)
    log(f"\n[Step 2] 日期范围: {min_date} ~ {max_date}")

    # Step 3: 加载 raw close + 计算 market regime + forward return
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

    # Step 4: 加载 CS 因子 (rsi1, jzd, adx, mavol5)
    log(f"\n[Step 4] 加载 CS 因子 (rsi1, jzd, adx, mavol5) ...")
    cs_factors = ["rsi1", "jzd", "adx", "mavol5"]
    cs = load_cs_factors(min_date, max_date, cs_factors)
    log(f"  CS 行数: {len(cs):,}")

    # Step 5: 合并 raw + cs + market regime
    log(f"\n[Step 5] 合并 raw + cs + market regime ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(cs, on=["symbol", "date"], how="inner")
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]), on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后行数: {len(df):,}")
    del raw, cs
    import gc
    gc.collect()

    # Step 6: 计算 BearNewStrong 特征
    log(f"\n[Step 6] 计算 BearNewStrong 特征 ...")
    df = compute_bear_new_strong_features(df)

    # Step 7: 仅在 bear regime 日期选股
    bear_dates = regime_df.filter(pl.col("regime") == "bear")["date"].to_list()
    log(f"\n[Step 7] Bear regime 日期数: {len(bear_dates)}")
    log(f"  BearNewStrong 选股 (仅在 bear regime 中) ...")

    bear_new_strong_scores = compute_bear_new_strong_scores(df, bear_dates)
    if bear_new_strong_scores.is_empty():
        log("  ✗ BearNewStrong 无候选 (硬过滤过严)")
        return
    log(f"  ✓ BearNewStrong 候选: {len(bear_new_strong_scores):,} 行, {bear_new_strong_scores['date'].n_unique()} 天")
    log(f"     平均候选数/天: {len(bear_new_strong_scores) / bear_new_strong_scores['date'].n_unique():.1f}")

    # 保存 parquet
    bear_new_strong_scores.write_parquet(str(BEAR_NEW_STRONG_PARQUET))
    log(f"  已保存: {BEAR_NEW_STRONG_PARQUET}")

    # Step 8: 关联 forward return + regime
    log(f"\n[Step 8] 关联 forward return + regime ...")
    bns_with_ret = bear_new_strong_scores.join(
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

    # Step 9: 计算随机 baseline (bear regime)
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
    lines.append(" 33 BearNewStrong 物种验证报告 — 熊市中产生并成长的强势股")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {len(bear_dates)}")
    lines.append("")

    lines.append("设计原理 (用户明确定义):")
    lines.append("  熊市强势股 = '在熊市中产生并开始上涨, 不跟随市场下跌, 连续上涨, 早期可追'")
    lines.append("  - 不是 '前期已经强势的股' (熊市来临时已在高位 → 会大幅补跌, 32号已验证失败)")
    lines.append("  - 不是 '熊市中已经大幅上涨的股' (追高风险大)")
    lines.append("  - 是 '熊市中新产生并开始成长的强势股' (早期可追)")
    lines.append("")
    lines.append("  5 大核心特征 → 因子映射:")
    lines.append("    1. 熊市环境: market regime = bear")
    lines.append("    2. 新产生 (不是前期高位): rp_60d in [-5%, +5%] (前期平稳, 刚启动)")
    lines.append("       - 排除 rp_60d > 5% (前期强势股, 会补跌)")
    lines.append("       - 排除 rp_60d < -5% (前期超跌股, 属 reversal 范畴)")
    lines.append("    3. 开始上涨且不跟随大盘:")
    lines.append("       - rp_5d > 0 (个股上涨)")
    lines.append("       - market_ret_5d < 0 (大盘下跌)")
    lines.append("       - alpha_5d = rp_5d - market_ret_5d > 0 (相对强度为正)")
    lines.append("    4. 早期成长 (不是已经大涨): rp_20d in [0%, 20%] (涨幅适中, 未到高位)")
    lines.append("       - 排除 rp_20d > 20% (已大涨, 追高风险)")
    lines.append("    5. 资金与量能配合: vol > mavol5 (放量) AND jzd diff > 0 (资金流入)")
    lines.append("")
    lines.append("  评分公式 (相对强度权重最大):")
    lines.append("    score = 2.0*alpha_5d_z + 1.5*rp_5d_z + 1.0*vol_z + 1.0*jzd_z + 0.5*breakout_z")
    lines.append("")

    # 整体对比 (bear regime)
    lines.append("=" * 100)
    lines.append(" 一、Bear Regime 整体 T+5d 收益对比 (BearNewStrong vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<20}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random_bear", random_bear),
               ("BearNewStrong", bns_with_ret)] + \
              [(name, species_with_ret[name].filter(pl.col("regime") == "bear"))
               for name in species_data.keys()]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<20}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # BearNewStrong vs reversal vs BearStrong(32) 在 bear regime 详细对比
    lines.append("=" * 100)
    lines.append(" 二、BearNewStrong vs Reversal vs BearStrong(32) 在 Bear Regime 详细对比")
    lines.append("=" * 100)
    bns_st = stats_block(bns_with_ret, "BearNewStrong")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    rnd_st = stats_block(random_bear, "random")
    lines.append(f"\n  {'指标':<15}{'BearNewStrong':>17}{'Reversal':>15}{'Random':>15}{'BNS-R':>12}{'BNS-Rev':>12}")
    lines.append("-" * 95)
    for metric, key in [("n", "n"), ("mean", "mean"), ("median", "median"),
                         ("win_rate", "win_rate"), ("big_up", "big_up"), ("big_dn", "big_dn")]:
        if metric == "n":
            lines.append(f"  {metric:<15}{bns_st[key]:>17,}{rev_st[key]:>15,}{rnd_st[key]:>15,}{'':>12}{'':>12}")
        else:
            d_bns_r = bns_st[key] - rnd_st[key] if not (np.isnan(bns_st[key]) or np.isnan(rnd_st[key])) else np.nan
            d_bns_rev = bns_st[key] - rev_st[key] if not (np.isnan(bns_st[key]) or np.isnan(rev_st[key])) else np.nan
            lines.append(
                f"  {metric:<15}"
                f"{fmt_pct(bns_st[key], 15):>17}"
                f"{fmt_pct(rev_st[key], 13):>15}"
                f"{fmt_pct(rnd_st[key], 13):>15}"
                f"{fmt_pct(d_bns_r, 10):>12}"
                f"{fmt_pct(d_bns_rev, 10):>12}"
            )
    lines.append("")

    # 原理对比表
    lines.append("=" * 100)
    lines.append(" 三、原理对比表 (3 种熊市选股原理)")
    lines.append("=" * 100)
    lines.append(f"\n  {'维度':<25}{'BearNewStrong':<25}{'Reversal':<25}{'BearStrong(32号)':<25}")
    lines.append("-" * 95)
    lines.append(f"  {'选股原理':<25}{'熊市新产生强势股':<25}{'超跌反弹':<25}{'前期强势':<25}")
    lines.append(f"  {'目标股票':<25}{'熊市中新启动的成长股':<25}{'前期超跌+开始反弹':<25}{'熊市来临时已强势股':<25}")
    lines.append(f"  {'rp_60d 要求':<25}{'in [-5%, +5%]':<25}{'<= -5%':<25}{'> 0':<25}")
    lines.append(f"  {'rp_20d 要求':<25}{'in [0%, 20%]':<25}{'(无)':<25}{'> 0':<25}")
    lines.append(f"  {'rp_5d 要求':<25}{'> 0':<25}{'>= 0':<25}{'> 0':<25}")
    lines.append(f"  {'alpha_5d 要求':<25}{'> 0 (不跟随下跌)':<25}{'(无)':<25}{'(无)':<25}")
    lines.append(f"  {'均线要求':<25}{'(无)':<25}{'close<ma20<ma60':<25}{'close>ma20>ma60':<25}")
    lines.append(f"  {'Vol 要求':<25}{'vol > mavol5':<25}{'(无)':<25}{'(无)':<25}")
    lines.append(f"  {'JZD 要求':<25}{'diff > 0 (流入)':<25}{'diff < 0 (减弱)':<25}{'diff > 0 (流入)':<25}")
    lines.append(f"  {'市场环境':<25}{'bear regime':<25}{'bear/panic regime':<25}{'bear regime':<25}")
    lines.append(f"  {'候选数预期':<25}{'稀疏 (高质量)':<25}{'稀疏 (高质量)':<25}{'稀疏':<25}")
    lines.append("")

    # BearNewStrong 在不同 bear 月份的表现
    lines.append("=" * 100)
    lines.append(" 四、BearNewStrong 在历史 bear 月份的表现")
    lines.append("=" * 100)
    bns_monthly = bns_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("bns_mean"),
        pl.col("fwd_ret_5d").count().alias("bns_n"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("bns_win"),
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
    monthly = bns_monthly.join(rev_monthly, on="ym", how="outer", suffix="_rev").join(rnd_monthly, on="ym", how="outer", suffix="_rnd").sort("ym")
    lines.append(f"\n  {'月份':<10}{'BearNewStrong':>17}{'Reversal':>15}{'Random':>15}{'BNS-R':>12}{'BNS-Rev':>12}")
    lines.append("-" * 90)
    for row in monthly.iter_rows(named=True):
        ym = row["ym"] if row["ym"] is not None else (row.get("ym_rev") or row.get("ym_rnd") or "?")
        bns_m = row.get("bns_mean")
        rev_m = row.get("rev_mean")
        rnd_m = row.get("rnd_mean")
        bns_n = row.get("bns_n") or 0
        rev_n = row.get("rev_n") or 0
        d_bns_r = bns_m - rnd_m if bns_m is not None and rnd_m is not None else np.nan
        d_bns_rev = bns_m - rev_m if bns_m is not None and rev_m is not None else np.nan
        lines.append(
            f"  {ym:<10}"
            f"{fmt_pct(bns_m, 12) + f' ({bns_n})':>17}"
            f"{fmt_pct(rev_m, 12) + f' ({rev_n})':>15}"
            f"{fmt_pct(rnd_m, 13):>15}"
            f"{fmt_pct(d_bns_r, 10):>12}"
            f"{fmt_pct(d_bns_rev, 10):>12}"
        )
    lines.append("")

    # 候选数分布
    lines.append("=" * 100)
    lines.append(" 五、BearNewStrong 候选数分布 (验证 '稀疏但高质量' 假设)")
    lines.append("=" * 100)
    n_per_day = bns_with_ret.group_by("date").len().sort("len")
    n_arr = n_per_day["len"].to_numpy()
    lines.append(f"\n  候选数统计:")
    lines.append(f"    总天数: {len(n_per_day)}")
    lines.append(f"    平均候选数/天: {n_arr.mean():.1f}")
    lines.append(f"    中位数: {np.median(n_arr):.0f}")
    lines.append(f"    最大: {n_arr.max()}")
    lines.append(f"    最小: {n_arr.min()}")
    lines.append(f"    分布:")
    for threshold in [1, 5, 10, 15, 20]:
        cnt = (n_arr >= threshold).sum()
        lines.append(f"      >= {threshold} 只/天: {cnt} 天 ({cnt/len(n_per_day)*100:.1f}%)")
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 六、总结")
    lines.append("=" * 100)
    if not np.isnan(bns_st["mean"]):
        delta_bns_r = bns_st["mean"] - rnd_st["mean"] if not np.isnan(rnd_st["mean"]) else np.nan
        delta_bns_rev = bns_st["mean"] - rev_st["mean"] if not np.isnan(rev_st["mean"]) else np.nan
        lines.append(f"\n  BearNewStrong 整体 (bear regime):")
        lines.append(f"    mean:     {fmt_pct(bns_st['mean'])}  (n={bns_st['n']})")
        lines.append(f"    win_rate: {fmt_pct(bns_st['win_rate'])}")
        lines.append(f"    big_up:   {fmt_pct(bns_st['big_up'])}")
        lines.append(f"    big_dn:   {fmt_pct(bns_st['big_dn'])}")
        lines.append(f"  vs Random:  Δmean = {fmt_pct(delta_bns_r)}")
        lines.append(f"  vs Reversal: Δmean = {fmt_pct(delta_bns_rev)}")
    lines.append("")
    lines.append("  原理性结论:")
    lines.append("    1. BearNewStrong 基于 '熊市中产生并成长' 原理, 选刚启动的早期成长股")
    lines.append("    2. 与 BearStrong(32号) '前期强势' 原理完全不同 (排除 rp_60d > 5%)")
    lines.append("    3. 与 Reversal '超跌反弹' 原理完全不同 (排除 rp_60d < -5%)")
    lines.append("    4. 核心信号: rp_60d 平稳 + rp_5d 上涨 + alpha_5d > 0 (不跟随大盘跌) + 资金流入")
    lines.append("    5. 数据验证将证明 '熊市新产生强势股' 原理是否有效")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    log(f"  BearNewStrong picks: {BEAR_NEW_STRONG_PARQUET}")


if __name__ == "__main__":
    main()
