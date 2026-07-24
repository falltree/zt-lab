"""40 T-1 时点精准启动信号验证 — 用 jqd 主导的少量强因子选股

35-39 号演进总结:
  35号: 分析 T 日因子, 发现 21 因子 (全是动量高位) → 36号用其选股失败
  37号: 分析 T-1/T-3/T-5/T-10/T-15, 发现 T-5 时多因子差异 3-4 std (但实际是动量中段)
  38号: 用 T-5 的 19 因子 zscore 相加 → 失败 (mean -1.64%, big_dn 38%)
  39号: 重新定义真正启动型 (T+5d>=8% AND pre_ret_5d<3%), 发现 T-5 仍动量高位

39 号关键发现 (T-1 时点, 即 T 日选股能看到的前一天):
  T-1 时只有少数因子显著, 不再是动量高位全面偏高:
    jqd: 0.981 std (最强! 强势 29.84 vs 一般 -18.88)
    rsi1: 0.553
    bb: 0.493
    rsi2: 0.466
    rsi3: 0.403
    cci: 0.354
    qd: 0.280
    j: 0.251

40 号思路:
  1. 在 T 日, 用 T-1 的 top 5-7 强因子构建评分 (jqd 主导)
  2. 选 top20, 验证 T+5d 收益
  3. 对比 38 号 (19 因子稀释) 看是否更精准

时间关系:
  T 日 = 选股日 (能看到 T-1 因子)
  T-1 = T 日的前一天 = 启动前一天信号
  T+5d = 选股后 5 天收益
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
REPORT_PATH = OUTPUT_DIR / "40_t1_precise_signal_validation.txt"
SIGNAL_PARQUET = OUTPUT_DIR / "40_t1_precise_signal_top20.parquet"

SPECIES_FILES = {
    "v8":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    "v4":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v2":        PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet",
    "vanguard":  PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "vtype":     PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet",
    "reversal":  PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet",
    "cross_mp":  PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
}

# T-1 时点的强信号因子 (39 号发现, Top 7, jqd 主导)
# 这些因子在 T-1 时强势股显著高于一般股票
SIGNAL_FACTORS_T1_HIGH = ["jqd", "rsi1", "bb", "rsi2", "rsi3", "cci", "qd"]
# 偏低因子 (39 号 T-1 时 mdi 偏低)
SIGNAL_FACTORS_T1_LOW = ["mdi"]

# 不同变体
VARIANTS = {
    "V1_jqd_only": {
        "high": ["jqd"],
        "low": [],
        "desc": "jqd 单因子"
    },
    "V2_jqd_rsi": {
        "high": ["jqd", "rsi1", "rsi2", "rsi3"],
        "low": ["mdi"],
        "desc": "jqd + RSI族 + mdi"
    },
    "V3_top5": {
        "high": ["jqd", "rsi1", "bb", "rsi2", "rsi3"],
        "low": ["mdi"],
        "desc": "T-1 Top5 高 + mdi"
    },
    "V4_top7": {
        "high": SIGNAL_FACTORS_T1_HIGH,
        "low": SIGNAL_FACTORS_T1_LOW,
        "desc": "T-1 Top7 高 + mdi"
    },
    "V5_jqd_加权": {
        "high": ["jqd", "rsi1", "bb", "rsi2", "rsi3"],
        "low": ["mdi"],
        "weights": {"jqd": 3.0, "rsi1": 1.0, "bb": 1.0, "rsi2": 1.0, "rsi3": 1.0},
        "desc": "jqd 权重 3x + 其他"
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


def compute_t1_signal_score(df, high_factors, low_factors, weights=None):
    """用 T-1 因子构建信号评分 (在 T 日时, 看 1 天前的因子)"""
    # 取 T-1 (1 天前的因子值)
    high_z_cols = []
    for f in high_factors:
        col = f"d_{f}"
        t1_col = f"_t1_{f}"
        z_col = f"_z_{f}"
        df = df.sort(["symbol", "date"]).with_columns(
            pl.col(col).shift(1).over("symbol").cast(pl.Float32).alias(t1_col)
        )
        df = df.with_columns(
            ((pl.col(t1_col) - pl.col(t1_col).mean().over("date"))
             / pl.col(t1_col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        high_z_cols.append((f, z_col))

    low_z_cols = []
    for f in low_factors:
        col = f"d_{f}"
        t1_col = f"_t1_{f}"
        z_col = f"_z_{f}"
        df = df.sort(["symbol", "date"]).with_columns(
            pl.col(col).shift(1).over("symbol").cast(pl.Float32).alias(t1_col)
        )
        df = df.with_columns(
            ((pl.col(t1_col) - pl.col(t1_col).mean().over("date"))
             / pl.col(t1_col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        low_z_cols.append((f, z_col))

    # 评分 = sum(weight * high_z) - sum(weight * low_z)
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
    log(" 40 T-1 时点精准启动信号验证 — 用 jqd 主导的少量强因子选股")
    log("=" * 100)
    log("")
    log("35-39 号演进总结:")
    log("  35号: T日因子 21个 (动量高位) → 36号失败")
    log("  37号: T-5多因子 3-4std (动量中段) → 38号用19因子失败")
    log("  39号: T-1时点只有 jqd(0.98), rsi1(0.55), bb(0.49) 等少数因子显著")
    log("")
    log("40 号思路:")
    log("  1. 在 T 日, 用 T-1 的 top 5-7 强因子构建评分 (jqd 主导)")
    log("  2. 选 top20, 验证 T+5d 收益")
    log("  3. 多个变体对比: V1单因子/V2少因子/V3 Top5/V4 Top7/V5加权")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw close + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)

    all_factors = list(set(SIGNAL_FACTORS_T1_HIGH + SIGNAL_FACTORS_T1_LOW))
    raw = load_raw_close(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, all_factors)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: 计算 forward return + market regime
    log(f"\n[Step 2] 计算 forward return + market regime ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)

    # Step 3: 加载子物种 top20
    log(f"\n[Step 3] 加载子物种 top20 ...")
    species_data = load_species_top20()

    # Step 4: 合并数据
    log(f"\n[Step 4] 合并数据 ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(
        cs, on=["symbol", "date"], how="inner"
    )
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]),
                 on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后: {len(df):,} 行")

    del raw, cs
    import gc
    gc.collect()

    # Step 5: 各变体评分 + 选股
    log(f"\n[Step 5] 各变体评分 + 选股 ...")
    bear_dates = regime_df.filter(pl.col("regime") == "bear")["date"].to_list()
    log(f"  Bear regime 日期数: {len(bear_dates)}")

    variant_results = {}
    for vname, vcfg in VARIANTS.items():
        log(f"\n  -- 变体 {vname}: {vcfg['desc']} --")
        df_v = df.clone()
        df_v = compute_t1_signal_score(
            df_v, vcfg["high"], vcfg["low"], vcfg.get("weights")
        )
        signal_scores = select_top20_by_signal(df_v, bear_dates)
        if signal_scores.is_empty():
            log(f"    ✗ 无候选")
            variant_results[vname] = None
            continue
        log(f"    ✓ 候选: {len(signal_scores):,} 行, {signal_scores['date'].n_unique()} 天")

        # 关联 forward return
        signal_with_ret = signal_scores.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        )
        variant_results[vname] = signal_with_ret

        # 保存最佳变体的 parquet (V3)
        if vname == "V3_top5":
            signal_scores.write_parquet(str(SIGNAL_PARQUET))

    # Step 6: 随机 baseline
    log(f"\n[Step 6] 计算随机 baseline (bear regime) ...")
    rng = np.random.default_rng(42)
    fwd_bear = fwd.join(
        regime_df.filter(pl.col("regime") == "bear").select(["date"]),
        on="date", how="inner"
    )
    fwd_bear = fwd_bear.with_columns(
        pl.col("symbol").shuffle(seed=int(rng.integers(0, 2**31 - 1))).over("date").alias("_rnd_key")
    )
    random_bear = (
        fwd_bear.sort(["date", "_rnd_key"])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
        .select(["date", "fwd_ret_5d"])
    )

    # 各物种在 bear regime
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

    # Step 7: 生成报告
    log(f"\n[Step 7] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 40 T-1 时点精准启动信号验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {len(bear_dates)}")
    lines.append("")
    lines.append("35-39 号演进:")
    lines.append("  35号: T日因子 21个 (动量高位) → 36号失败")
    lines.append("  37号: T-5多因子 3-4std (动量中段) → 38号用19因子失败")
    lines.append("  39号: T-1时点只有 jqd(0.98), rsi1(0.55), bb(0.49) 等少数因子显著")
    lines.append("")
    lines.append("40 号思路:")
    lines.append("  在 T 日, 用 T-1 的 top 5-7 强因子构建评分 (jqd 主导)")
    lines.append("  多个变体对比: V1单因子/V2少因子/V3 Top5/V4 Top7/V5加权")
    lines.append("")

    # 整体对比: 各变体 vs random vs reversal
    lines.append("=" * 100)
    lines.append(" 一、各变体 vs Random vs Reversal 在 Bear Regime 整体对比")
    lines.append("=" * 100)
    lines.append(f"{'source':<28}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 88)

    sources = [("random_bear", random_bear)]
    for vname in VARIANTS.keys():
        if variant_results[vname] is not None:
            sources.append((f"{vname}", variant_results[vname]))
    sources.append(("reversal", species_with_ret["reversal"].filter(pl.col("regime") == "bear")))
    for name in ["v2", "vtype", "cross_mp"]:
        if name in species_with_ret:
            sources.append((name, species_with_ret[name].filter(pl.col("regime") == "bear")))

    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<28}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # 各变体 vs Random 详细
    lines.append("=" * 100)
    lines.append(" 二、各变体 vs Random 详细对比")
    lines.append("=" * 100)
    rnd_st = stats_block(random_bear, "random")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    lines.append(f"\n  {'变体':<18}{'n':>8}{'mean':>10}{'win_rate':>10}{'big_dn':>10}{'vs Rnd':>10}{'vs Rev':>10}")
    lines.append("-" * 80)
    lines.append(f"  {'random':<18}{rnd_st['n']:>8}{fmt_pct(rnd_st['mean']):>10}{fmt_pct(rnd_st['win_rate']):>10}{fmt_pct(rnd_st['big_dn']):>10}{'':>10}{'':>10}")
    lines.append(f"  {'reversal':<18}{rev_st['n']:>8}{fmt_pct(rev_st['mean']):>10}{fmt_pct(rev_st['win_rate']):>10}{fmt_pct(rev_st['big_dn']):>10}{'':>10}{'':>10}")
    for vname in VARIANTS.keys():
        if variant_results[vname] is None:
            continue
        st = stats_block(variant_results[vname], vname)
        d_r = st["mean"] - rnd_st["mean"] if not (np.isnan(st["mean"]) or np.isnan(rnd_st["mean"])) else np.nan
        d_rev = st["mean"] - rev_st["mean"] if not (np.isnan(st["mean"]) or np.isnan(rev_st["mean"])) else np.nan
        lines.append(
            f"  {vname:<18}{st['n']:>8}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
            f"{fmt_pct(d_r):>10}"
            f"{fmt_pct(d_rev):>10}"
        )
    lines.append("")

    # 月度对比 (用 V3_top5 作为代表)
    lines.append("=" * 100)
    lines.append(" 三、V3 Top5 (jqd+rsi1+bb+rsi2+rsi3-mdi) 在历史 bear 月份的表现")
    lines.append("=" * 100)
    if variant_results.get("V3_top5") is not None:
        v3 = variant_results["V3_top5"]
        sig_monthly = v3.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
            pl.col("fwd_ret_5d").mean().alias("sig_mean"),
            pl.col("fwd_ret_5d").count().alias("sig_n"),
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
        monthly = sig_monthly.join(rev_monthly, on="ym", how="outer", suffix="_rev").join(rnd_monthly, on="ym", how="outer", suffix="_rnd").sort("ym")
        lines.append(f"\n  {'月份':<10}{'V3 Top5':>17}{'Reversal':>15}{'Random':>15}{'V3-R':>12}{'V3-Rev':>12}")
        lines.append("-" * 90)
        for row in monthly.iter_rows(named=True):
            ym = row["ym"] if row["ym"] is not None else (row.get("ym_rev") or row.get("ym_rnd") or "?")
            sig_m = row.get("sig_mean")
            rev_m = row.get("rev_mean")
            rnd_m = row.get("rnd_mean")
            sig_n = row.get("sig_n") or 0
            rev_n = row.get("rev_n") or 0
            d_sig_r = sig_m - rnd_m if sig_m is not None and rnd_m is not None else np.nan
            d_sig_rev = sig_m - rev_m if sig_m is not None and rev_m is not None else np.nan
            lines.append(
                f"  {ym:<10}"
                f"{fmt_pct(sig_m, 12) + f' ({sig_n})':>17}"
                f"{fmt_pct(rev_m, 12) + f' ({rev_n})':>15}"
                f"{fmt_pct(rnd_m, 13):>15}"
                f"{fmt_pct(d_sig_r, 10):>12}"
                f"{fmt_pct(d_sig_rev, 10):>12}"
            )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 四、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  1. 40 号用 T-1 时点的少量精准因子 (jqd 主导) 选股")
    lines.append("  2. 对比 5 个变体, 看哪个最优")
    lines.append("  3. 如果 V3/V4 优于 random + reversal, 说明 T-1 信号有效")
    lines.append("  4. 如果仍失败, 说明 jqd 等因子虽在统计上显著, 但选股效果有限")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
