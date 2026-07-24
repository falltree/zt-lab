"""43 启动第一天"能延续"因子选股验证 — 用 zd/sd/adtm 等构建评分

42 号关键发现:
  启动第一天候选 (bear regime, 当日涨>5% + 前期未启动 + 放量): 4,625 行
  能延续 (T+5d>=3%): 24.91%
  不延续 (T+5d<=0%): 61.77%
  盲选启动第一天 T+5d mean -1.39% (差于 random -1.10%)

  能延续 vs 不延续 的启动当日因子差异 (差异比 35-40 号更明显):
    zd 偏高 (0.21 std), sd 偏高 (0.20), adtm 偏高 (0.18)
    ub 偏高 (0.16), rsi3 偏高 (0.15), mb 偏高 (0.15), lb 偏高 (0.14)
    mdi 偏低 (0.14), jsd 偏低 (0.14)
    mavol35 偏高 (0.14), band_width 偏高 (0.11), zl1 偏低 (0.11)

43 号思路:
  1. 在 bear regime 识别启动第一天候选 (同 42 号)
  2. 用启动当日"能延续"因子构建评分 (截面 zscore)
  3. 选评分 top20, 验证 T+5d 收益
  4. 多个变体对比 (单因子/少因子/多因子/加权)

预期:
  如果评分能把"能延续"的 24.91% 提升到 40%+, 则 T+5d mean 可能转正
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
REPORT_PATH = OUTPUT_DIR / "43_start_day_continuation_signal_validation.txt"
SIGNAL_PARQUET = OUTPUT_DIR / "43_start_day_continuation_top20.parquet"

SPECIES_FILES = {
    "v8":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    "v4":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v2":        PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet",
    "vanguard":  PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "vtype":     PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet",
    "reversal":  PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet",
    "cross_mp":  PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
}

# 启动第一天定义 (同 42 号)
START_DAY_RET_THRESHOLD = 0.05
PRE_START_MAX_RET = 0.03
VOLUME_RATIO_THRESHOLD = 1.5

# 42 号发现的"能延续"因子
# 偏高 (能延续 > 不延续)
SIGNAL_FACTORS_HIGH = ["zd", "sd", "adtm", "ub", "rsi3", "mb", "lb", "mavol35",
                       "band_width", "rsi2", "d", "k", "bb"]
# 偏低 (能延续 < 不延续)
SIGNAL_FACTORS_LOW = ["mdi", "jsd", "zl1", "macd", "jqd", "jzd"]

# 多个变体
VARIANTS = {
    "V1_top3": {
        "high": ["zd", "sd", "adtm"],
        "low": ["mdi", "jsd"],
        "desc": "Top3 高 + Top2 低"
    },
    "V2_top5": {
        "high": ["zd", "sd", "adtm", "ub", "rsi3"],
        "low": ["mdi", "jsd"],
        "desc": "Top5 高 + Top2 低"
    },
    "V3_top8": {
        "high": ["zd", "sd", "adtm", "ub", "rsi3", "mb", "lb", "mavol35"],
        "low": ["mdi", "jsd"],
        "desc": "Top8 高 + Top2 低"
    },
    "V4_zd_sd_加权": {
        "high": ["zd", "sd", "adtm", "ub", "rsi3"],
        "low": ["mdi", "jsd"],
        "weights": {"zd": 3.0, "sd": 2.5, "adtm": 2.0, "ub": 1.0, "rsi3": 1.0},
        "desc": "zd 3x + sd 2.5x + adtm 2x"
    },
    "V5_全因子": {
        "high": SIGNAL_FACTORS_HIGH,
        "low": SIGNAL_FACTORS_LOW,
        "desc": "全部 13 高 + 6 低"
    },
    "V6_zd_only": {
        "high": ["zd"],
        "low": [],
        "desc": "zd 单因子"
    },
}

FORWARD_DAYS = 5
TOP_N = 20
WARMUP_DAYS = 200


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


def load_raw(start_date, end_date):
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


def compute_features(raw):
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )
    raw = raw.with_columns(
        ((pl.col("close").shift(1).over("symbol") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_4d")
    )
    raw = raw.with_columns(
        pl.col("volume").rolling_mean(5).over("symbol").alias("mavol5_raw")
    )
    raw = raw.with_columns(
        (pl.col("volume") / pl.col("mavol5_raw")).cast(pl.Float32).alias("vol_ratio")
    )
    for n in [1, 3, 5]:
        raw = raw.with_columns(
            ((pl.col("close").shift(-n).over("symbol") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"fwd_ret_{n}d")
        )
    return raw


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


def stats_block(df, label):
    s = df["fwd_ret_5d"].drop_nulls()
    if len(s) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan,
                "continue_rate": np.nan}
    s_arr = s.to_numpy()
    s_filtered = s_arr[np.isfinite(s_arr)]
    if len(s_filtered) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan,
                "continue_rate": np.nan}
    return {
        "label": label,
        "n": len(s_filtered),
        "mean": float(np.mean(s_filtered)),
        "median": float(np.median(s_filtered)),
        "win_rate": float((s_filtered > 0).mean()),
        "big_up": float((s_filtered > 0.05).mean()),
        "big_dn": float((s_filtered < -0.05).mean()),
        "continue_rate": float((s_filtered >= 0.03).mean()),
    }


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def compute_signal_score(df, high_factors, low_factors, weights=None):
    """用启动当日因子构建评分 (截面 zscore)"""
    high_z_cols = []
    for f in high_factors:
        col = f"d_{f}"
        z_col = f"_z_{f}"
        df = df.with_columns(
            ((pl.col(col) - pl.col(col).mean().over("date"))
             / pl.col(col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        high_z_cols.append((f, z_col))

    low_z_cols = []
    for f in low_factors:
        col = f"d_{f}"
        z_col = f"_z_{f}"
        df = df.with_columns(
            ((pl.col(col) - pl.col(col).mean().over("date"))
             / pl.col(col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        low_z_cols.append((f, z_col))

    if weights:
        high_exprs = [pl.lit(weights.get(f, 1.0)) * pl.col(c).fill_null(0.0) for f, c in high_z_cols]
        low_exprs = [pl.lit(weights.get(f, 1.0)) * pl.col(c).fill_null(0.0) for f, c in low_z_cols]
    else:
        high_exprs = [pl.col(c).fill_null(0.0) for _, c in high_z_cols]
        low_exprs = [pl.col(c).fill_null(0.0) for _, c in low_z_cols]

    high_sum = pl.sum_horizontal(high_exprs)
    if low_exprs:
        low_sum = pl.sum_horizontal(low_exprs)
        df = df.with_columns((high_sum - low_sum).cast(pl.Float32).alias("signal_score"))
    else:
        df = df.with_columns(high_sum.cast(pl.Float32).alias("signal_score"))
    return df


def select_top20_by_signal(df, target_dates):
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()
    df = df.filter(pl.col("signal_score").is_not_null())
    if df.is_empty():
        return pl.DataFrame()
    df = df.sort(["date", "signal_score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    return df.select(["date", "symbol", "signal_score"])


def main():
    log("=" * 100)
    log(" 43 启动第一天'能延续'因子选股验证")
    log("=" * 100)
    log("")
    log("42 号发现:")
    log("  启动第一天候选 4,625 行, 能延续 24.91%, 不延续 61.77%")
    log("  盲选 T+5d mean -1.39% (差于 random -1.10%)")
    log("  能延续 vs 不延续 因子差异: zd/sd/adtm偏高 + mdi/jsd偏低")
    log("")
    log("43 号思路:")
    log("  1. 在 bear regime 识别启动第一天候选 (同 42 号)")
    log("  2. 用启动当日'能延续'因子构建评分")
    log("  3. 选评分 top20, 验证 T+5d 收益")
    log("  4. 6 个变体对比")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)

    all_factors = list(set(SIGNAL_FACTORS_HIGH + SIGNAL_FACTORS_LOW))
    raw = load_raw(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, all_factors)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: features + regime
    log(f"\n[Step 2] 计算 features + regime ...")
    raw = compute_features(raw)
    regime_df = compute_market_features(raw)

    # Step 3: 合并数据
    log(f"\n[Step 3] 合并数据 ...")
    df = raw.select([
        "symbol", "date", "close", "volume", "daily_ret", "pre_ret_4d",
        "vol_ratio", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"
    ]).join(cs, on=["symbol", "date"], how="inner")
    df = df.join(regime_df.select(["date", "regime", "market_ret_5d"]), on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    log(f"  合并后: {len(df):,} 行")

    # Step 4: 识别启动第一天
    log(f"\n[Step 4] 识别启动第一天候选 (bear regime) ...")
    start_days = df.filter(
        (pl.col("regime") == "bear") &
        (pl.col("daily_ret") > START_DAY_RET_THRESHOLD) &
        (pl.col("pre_ret_4d") < PRE_START_MAX_RET) &
        (pl.col("vol_ratio") > VOLUME_RATIO_THRESHOLD) &
        (pl.col("fwd_ret_5d").is_not_null())
    )
    log(f"  启动第一天候选: {len(start_days):,} 行, {start_days['date'].n_unique()} 天")

    # Step 5: 加载子物种
    log(f"\n[Step 5] 加载子物种 top20 ...")
    species_data = load_species_top20()

    # Step 6: 各变体评分 + 选股
    log(f"\n[Step 6] 各变体评分 + 选股 ...")
    start_dates = start_days["date"].unique().to_list()
    log(f"  启动第一天日期数: {len(start_dates)}")

    variant_results = {}
    for vname, vcfg in VARIANTS.items():
        log(f"\n  -- 变体 {vname}: {vcfg['desc']} --")
        # 只在启动第一天候选中评分
        df_v = start_days.clone()
        df_v = compute_signal_score(df_v, vcfg["high"], vcfg["low"], vcfg.get("weights"))
        signal_scores = select_top20_by_signal(df_v, start_dates)
        if signal_scores.is_empty():
            log(f"    ✗ 无候选")
            variant_results[vname] = None
            continue
        log(f"    ✓ 候选: {len(signal_scores):,} 行, {signal_scores['date'].n_unique()} 天")
        # 关联 forward return
        signal_with_ret = signal_scores.join(
            start_days.select(["date", "symbol", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        )
        variant_results[vname] = signal_with_ret

        # 保存 V2_top5 的 parquet
        if vname == "V2_top5":
            signal_scores.write_parquet(str(SIGNAL_PARQUET))

    # Step 7: 随机 baseline (启动第一天候选中随机选 top20)
    log(f"\n[Step 7] 计算随机 baseline (启动第一天候选中随机选) ...")
    rng = np.random.default_rng(42)
    start_random = start_days.with_columns(
        pl.col("symbol").shuffle(seed=int(rng.integers(0, 2**31 - 1))).over("date").alias("_rnd_key")
    )
    random_start = (
        start_random.sort(["date", "_rnd_key"])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
        .select(["date", "symbol", "fwd_ret_5d"])
    )

    # 各物种在 bear regime 的整体表现
    fwd = df.select(["date", "symbol", "fwd_ret_5d"])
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

    # bear regime 随机
    rng2 = np.random.default_rng(42)
    fwd_bear = fwd.join(
        regime_df.filter(pl.col("regime") == "bear").select(["date"]),
        on="date", how="inner"
    )
    fwd_bear = fwd_bear.with_columns(
        pl.col("symbol").shuffle(seed=int(rng2.integers(0, 2**31 - 1))).over("date").alias("_rnd_key")
    )
    random_bear = (
        fwd_bear.sort(["date", "_rnd_key"])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
        .select(["date", "fwd_ret_5d"])
    )

    # Step 8: 生成报告
    log(f"\n[Step 8] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 43 启动第一天'能延续'因子选股验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("42 号发现:")
    lines.append("  启动第一天候选 4,625 行, 能延续 24.91%, 不延续 61.77%")
    lines.append("  盲选 T+5d mean -1.39% (差于 random -1.10%)")
    lines.append("  能延续 vs 不延续 因子差异: zd/sd/adtm偏高 + mdi/jsd偏低")
    lines.append("")
    lines.append("43 号思路:")
    lines.append("  在启动第一天候选中, 用'能延续'因子评分选 top20")
    lines.append("  目标: 把'能延续'比例从 24.91% 提升到 40%+, T+5d mean 转正")
    lines.append("")
    lines.append(f"启动第一天定义:")
    lines.append(f"  1. 当日涨幅 > {START_DAY_RET_THRESHOLD*100:.0f}%")
    lines.append(f"  2. T-5 到 T-1 涨幅 < {PRE_START_MAX_RET*100:.0f}% (前期未启动)")
    lines.append(f"  3. vol > {VOLUME_RATIO_THRESHOLD} * mavol5 (放量)")
    lines.append(f"  4. bear regime")
    lines.append("")
    lines.append(f"启动第一天候选: {len(start_days):,} 行, {start_days['date'].n_unique()} 天")
    lines.append("")

    # 整体对比
    lines.append("=" * 100)
    lines.append(" 一、各变体 vs 随机 vs 各物种 在启动第一天的 T+5d 收益对比")
    lines.append("=" * 100)
    lines.append(f"{'source':<28}{'n':>8}{'mean':>10}{'median':>10}{'win_rate':>10}{'continue':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 96)

    sources = [
        ("random_start (启动盲选)", random_start),
        ("random_bear (熊市随机)", random_bear),
    ]
    for vname in VARIANTS.keys():
        if variant_results[vname] is not None:
            sources.append((f"{vname}", variant_results[vname]))
    sources.append(("reversal (bear)", species_with_ret["reversal"].filter(pl.col("regime") == "bear")))
    sources.append(("v2 (bear)", species_with_ret["v2"].filter(pl.col("regime") == "bear")))

    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<28}{st['n']:>8}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['continue_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # 各变体详细对比
    lines.append("=" * 100)
    lines.append(" 二、各变体 vs 随机 详细对比")
    lines.append("=" * 100)
    rnd_start_st = stats_block(random_start, "random_start")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    lines.append(f"\n  {'变体':<18}{'n':>8}{'mean':>10}{'win_rate':>10}{'continue':>10}{'big_dn':>10}{'vs Rnd':>10}{'vs Rev':>10}")
    lines.append("-" * 86)
    lines.append(f"  {'random_start':<18}{rnd_start_st['n']:>8}{fmt_pct(rnd_start_st['mean']):>10}{fmt_pct(rnd_start_st['win_rate']):>10}{fmt_pct(rnd_start_st['continue_rate']):>10}{fmt_pct(rnd_start_st['big_dn']):>10}{'':>10}{'':>10}")
    lines.append(f"  {'reversal':<18}{rev_st['n']:>8}{fmt_pct(rev_st['mean']):>10}{fmt_pct(rev_st['win_rate']):>10}{fmt_pct(rev_st['continue_rate']):>10}{fmt_pct(rev_st['big_dn']):>10}{'':>10}{'':>10}")
    for vname in VARIANTS.keys():
        if variant_results[vname] is None:
            continue
        st = stats_block(variant_results[vname], vname)
        d_r = st["mean"] - rnd_start_st["mean"] if not (np.isnan(st["mean"]) or np.isnan(rnd_start_st["mean"])) else np.nan
        d_rev = st["mean"] - rev_st["mean"] if not (np.isnan(st["mean"]) or np.isnan(rev_st["mean"])) else np.nan
        lines.append(
            f"  {vname:<18}{st['n']:>8}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['continue_rate']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
            f"{fmt_pct(d_r):>10}"
            f"{fmt_pct(d_rev):>10}"
        )
    lines.append("")

    # T+1d / T+3d 也对比
    lines.append("=" * 100)
    lines.append(" 三、各变体在 T+1d / T+3d 的表现 (启动后短期延续性)")
    lines.append("=" * 100)
    lines.append(f"\n  {'变体':<18}{'T+1d mean':>12}{'T+3d mean':>12}{'T+5d mean':>12}{'T+1d win':>12}{'T+3d win':>12}{'T+5d win':>12}")
    lines.append("-" * 90)
    for vname in VARIANTS.keys():
        if variant_results[vname] is None:
            continue
        df_v = variant_results[vname]
        for n in [1, 3, 5]:
            pass
        v1 = df_v["fwd_ret_1d"].drop_nulls().to_numpy()
        v1 = v1[np.isfinite(v1)] if len(v1) > 0 else v1
        v3 = df_v["fwd_ret_3d"].drop_nulls().to_numpy()
        v3 = v3[np.isfinite(v3)] if len(v3) > 0 else v3
        v5 = df_v["fwd_ret_5d"].drop_nulls().to_numpy()
        v5 = v5[np.isfinite(v5)] if len(v5) > 0 else v5
        lines.append(
            f"  {vname:<18}"
            f"{(np.mean(v1) if len(v1)>0 else float('nan'))*100:>11.2f}%"
            f"{(np.mean(v3) if len(v3)>0 else float('nan'))*100:>11.2f}%"
            f"{(np.mean(v5) if len(v5)>0 else float('nan'))*100:>11.2f}%"
            f"{(np.mean(v1>0) if len(v1)>0 else float('nan'))*100:>11.2f}%"
            f"{(np.mean(v3>0) if len(v3)>0 else float('nan'))*100:>11.2f}%"
            f"{(np.mean(v5>0) if len(v5)>0 else float('nan'))*100:>11.2f}%"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 四、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  1. 43 号在启动第一天候选中, 用'能延续'因子评分选 top20")
    lines.append("  2. 对比 6 个变体, 看哪个最优")
    lines.append("  3. 如果变体 mean > random_start + reversal, 说明延续性信号有效")
    lines.append("  4. continue_rate (T+5d>=3%占比) 是关键指标, 24.91% 是盲选基线")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
