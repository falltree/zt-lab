"""38 熊市强势股启动前信号验证 — 用 T-5 因子选股预测 T+5d 收益

37 号关键发现:
  T-5 是最强'启动前'信号时间点, 多个因子在 T-5 差异高达 3-4 std, 但 T 日很弱
  真正的启动前信号 (T-5 强 + T 日弱):
    cci:   T-5=3.885, T日=0.000  (强势股 T-5 时 CCI 显著偏高)
    rsi1:  T-5=3.441, T日=0.000
    qd:    T-5=3.551, T日=0.000
    j:     T-5=3.614, T日=0.000
    jzd:   T-5=2.217, T日=0.000
    macd:  T-5=1.137, T日=0.000
    zl1, zl2, zl3, zl6: T-5 显著, T 日不显著

时间关系说明:
  - 用户想'在启动前或启动第一天发现它们'
  - 启动前 5 天 = T-5 (启动第一天的前 5 天)
  - 在 T 日时点, 我们能看到的因子数据 = T 日及之前的因子
  - 'T-5 因子' = T 日的 5 天前的因子状态 (shift(5))
  - 选股逻辑: 在 T 日, 用 T-5 的因子信号选股, 预测 T+5d 收益

本脚本:
  Step 1: 用 T-5 因子构建评分 (启动前显著因子)
  Step 2: 在每个 bear regime 日选 top20
  Step 3: 验证 T+5d 收益, 对比 random/reversal/各物种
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
REPORT_PATH = OUTPUT_DIR / "38_bear_strong_pre_start_signal_validation.txt"
SIGNAL_PARQUET = OUTPUT_DIR / "38_bear_strong_pre_start_signal_top20.parquet"

SPECIES_FILES = {
    "v8":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    "v4":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v2":        PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet",
    "vanguard":  PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "vtype":     PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet",
    "reversal":  PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet",
    "cross_mp":  PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
}

# T-5 启动前显著因子 (37 号发现)
# 这些因子在 T-5 时强势股显著高于一般股票 (差异>0.8 std)
SIGNAL_FACTORS_T5_HIGH = [
    "cci", "rsi1", "qd", "j", "jzd", "k", "rsi2", "bb",
    "jsd", "rsi3", "pdi", "d", "sd", "adtm", "dif",
    "macd", "dea", "zd", "vol",
]

# 偏低因子
SIGNAL_FACTORS_T5_LOW = [
    "mdi",
]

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


# ============== T-5 启动前信号评分 ==============

def compute_pre_start_signal_score(df, t5_factors_high, t5_factors_low):
    """用 T-5 因子构建启动前信号评分

    评分 = sum(zscore(偏高因子 T-5 值)) - sum(zscore(偏低因子 T-5 值))
    截面标准化 (按 date 分组 zscore)
    """
    # 为每个因子创建 T-5 偏移值 (shift 5)
    high_z_cols = []
    for f in t5_factors_high:
        col = f"d_{f}"
        t5_col = f"_t5_{f}"
        z_col = f"_z_{f}"
        # 取 T-5 (5 天前的因子值)
        df = df.sort(["symbol", "date"]).with_columns(
            pl.col(col).shift(5).over("symbol").cast(pl.Float32).alias(t5_col)
        )
        # 截面 zscore (按 date 分组)
        df = df.with_columns(
            ((pl.col(t5_col) - pl.col(t5_col).mean().over("date"))
             / pl.col(t5_col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        high_z_cols.append(z_col)

    low_z_cols = []
    for f in t5_factors_low:
        col = f"d_{f}"
        t5_col = f"_t5_{f}"
        z_col = f"_z_{f}"
        df = df.sort(["symbol", "date"]).with_columns(
            pl.col(col).shift(5).over("symbol").cast(pl.Float32).alias(t5_col)
        )
        df = df.with_columns(
            ((pl.col(t5_col) - pl.col(t5_col).mean().over("date"))
             / pl.col(t5_col).std().over("date").replace(0, None)).cast(pl.Float32).alias(z_col)
        )
        low_z_cols.append(z_col)

    # 评分 = sum(high_z) - sum(low_z)
    high_sum = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in high_z_cols])
    low_sum = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in low_z_cols])
    df = df.with_columns((high_sum - low_sum).cast(pl.Float32).alias("signal_score"))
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
    log(" 38 熊市强势股启动前信号验证 — 用 T-5 因子选股预测 T+5d 收益")
    log("=" * 100)
    log("")
    log("37 号关键发现:")
    log("  T-5 是最强'启动前'信号时间点, 多个因子在 T-5 差异高达 3-4 std, 但 T 日很弱")
    log("  真正的启动前信号 (T-5 强 + T 日弱): cci, rsi1, qd, j, jzd, macd, zl1-zl6")
    log("")
    log("本脚本:")
    log("  Step 1: 用 T-5 因子构建评分 (在 T 日时点, 看 5 天前的因子状态)")
    log("  Step 2: 在每个 bear regime 日选评分 top20")
    log("  Step 3: 验证 T+5d 收益, 对比 random/reversal/各物种")
    log("")
    log("时间关系:")
    log("  T 日 = 选股日 (能看到 T 日及之前的因子)")
    log("  T-5 = T 日的 5 天前 = 启动前 5 天")
    log("  T+5d = 选股后 5 天的收益")
    log("  用 T-5 因子信号 → 在 T 日选股 → 验证 T+5d 收益")
    log("  (即: 用 5 天前的启动前信号, 提前发现将要变成强势股的股票)")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw close + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)

    all_factors = SIGNAL_FACTORS_T5_HIGH + SIGNAL_FACTORS_T5_LOW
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
    for name, df in species_data.items():
        log(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    # Step 4: 合并数据 + 计算 T-5 信号评分
    log(f"\n[Step 4] 合并数据 + 计算 T-5 启动前信号评分 ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(
        cs, on=["symbol", "date"], how="inner"
    )
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]),
                 on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后: {len(df):,} 行")

    df = compute_pre_start_signal_score(df, SIGNAL_FACTORS_T5_HIGH, SIGNAL_FACTORS_T5_LOW)
    log(f"  T-5 信号评分计算完成")

    del raw, cs
    import gc
    gc.collect()

    # Step 5: 在 bear regime 选股
    bear_dates = regime_df.filter(pl.col("regime") == "bear")["date"].to_list()
    log(f"\n[Step 5] Bear regime 日期数: {len(bear_dates)}")
    log(f"  用 T-5 启动前信号评分选股 ...")

    signal_scores = select_top20_by_signal(df, bear_dates)
    if signal_scores.is_empty():
        log("  ✗ 无候选")
        return
    log(f"  ✓ 候选: {len(signal_scores):,} 行, {signal_scores['date'].n_unique()} 天")

    signal_scores.write_parquet(str(SIGNAL_PARQUET))
    log(f"  已保存: {SIGNAL_PARQUET}")

    # Step 6: 关联 forward return
    log(f"\n[Step 6] 关联 forward return + regime ...")
    signal_with_ret = signal_scores.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    ).join(
        regime_df.select(["date", "regime", "market_ret_5d"]),
        on="date", how="left"
    )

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

    # Step 7: 随机 baseline
    log(f"\n[Step 7] 计算随机 baseline (bear regime) ...")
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
    log(f"  random bear baseline: {len(random_bear)} 行")

    # Step 8: 生成报告
    log(f"\n[Step 8] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 38 熊市强势股启动前信号验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {len(bear_dates)}")
    lines.append("")
    lines.append("37 号关键发现:")
    lines.append("  T-5 是最强'启动前'信号时间点, 多个因子在 T-5 差异高达 3-4 std, 但 T 日很弱")
    lines.append("  真正的启动前信号 (T-5 强 + T 日弱): cci, rsi1, qd, j, jzd, macd, zl1-zl6")
    lines.append("")
    lines.append("本脚本:")
    lines.append("  Step 1: 用 T-5 因子构建评分 (在 T 日时点, 看 5 天前的因子状态)")
    lines.append("  Step 2: 在每个 bear regime 日选评分 top20")
    lines.append("  Step 3: 验证 T+5d 收益, 对比 random/reversal/各物种")
    lines.append("")
    lines.append("时间关系:")
    lines.append("  T 日 = 选股日 (能看到 T 日及之前的因子)")
    lines.append("  T-5 = T 日的 5 天前 = 启动前 5 天")
    lines.append("  T+5d = 选股后 5 天的收益")
    lines.append("  用 T-5 因子信号 → 在 T 日选股 → 验证 T+5d 收益")
    lines.append("  (即: 用 5 天前的启动前信号, 提前发现将要变成强势股的股票)")
    lines.append("")
    lines.append("评分公式:")
    lines.append("  score = sum(zscore(偏高因子 T-5 值)) - sum(zscore(偏低因子 T-5 值))")
    lines.append(f"  偏高因子 ({len(SIGNAL_FACTORS_T5_HIGH)}): {', '.join(SIGNAL_FACTORS_T5_HIGH)}")
    lines.append(f"  偏低因子 ({len(SIGNAL_FACTORS_T5_LOW)}): {', '.join(SIGNAL_FACTORS_T5_LOW)}")
    lines.append("")

    # 整体对比
    lines.append("=" * 100)
    lines.append(" 一、Bear Regime 整体 T+5d 收益对比 (T-5 启动前信号 vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<28}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 88)
    sources = [("random_bear", random_bear),
               ("T-5 启动前信号 (19因子)", signal_with_ret)] + \
              [(name, species_with_ret[name].filter(pl.col("regime") == "bear"))
               for name in species_data.keys()]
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

    # 启动前信号 vs reversal vs random 详细对比
    lines.append("=" * 100)
    lines.append(" 二、T-5 启动前信号 vs Reversal vs Random 在 Bear Regime 详细对比")
    lines.append("=" * 100)
    sig_st = stats_block(signal_with_ret, "T-5 启动前信号")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    rnd_st = stats_block(random_bear, "random")
    lines.append(f"\n  {'指标':<15}{'T-5信号':>15}{'Reversal':>15}{'Random':>15}{'Sig-R':>12}{'Sig-Rev':>12}")
    lines.append("-" * 90)
    for metric, key in [("n", "n"), ("mean", "mean"), ("median", "median"),
                         ("win_rate", "win_rate"), ("big_up", "big_up"), ("big_dn", "big_dn")]:
        if metric == "n":
            lines.append(f"  {metric:<15}{sig_st[key]:>15,}{rev_st[key]:>15,}{rnd_st[key]:>15,}{'':>12}{'':>12}")
        else:
            d_sig_r = sig_st[key] - rnd_st[key] if not (np.isnan(sig_st[key]) or np.isnan(rnd_st[key])) else np.nan
            d_sig_rev = sig_st[key] - rev_st[key] if not (np.isnan(sig_st[key]) or np.isnan(rev_st[key])) else np.nan
            lines.append(
                f"  {metric:<15}"
                f"{fmt_pct(sig_st[key], 13):>15}"
                f"{fmt_pct(rev_st[key], 13):>15}"
                f"{fmt_pct(rnd_st[key], 13):>15}"
                f"{fmt_pct(d_sig_r, 10):>12}"
                f"{fmt_pct(d_sig_rev, 10):>12}"
            )
    lines.append("")

    # 月度对比
    lines.append("=" * 100)
    lines.append(" 三、T-5 启动前信号在历史 bear 月份的表现")
    lines.append("=" * 100)
    sig_monthly = signal_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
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
    lines.append(f"\n  {'月份':<10}{'T-5信号':>17}{'Reversal':>15}{'Random':>15}{'Sig-R':>12}{'Sig-Rev':>12}")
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
    if not np.isnan(sig_st["mean"]):
        delta_sig_r = sig_st["mean"] - rnd_st["mean"] if not np.isnan(rnd_st["mean"]) else np.nan
        delta_sig_rev = sig_st["mean"] - rev_st["mean"] if not np.isnan(rev_st["mean"]) else np.nan
        lines.append(f"\n  T-5 启动前信号 (19 因子) 整体 (bear regime):")
        lines.append(f"    mean:     {fmt_pct(sig_st['mean'])}  (n={sig_st['n']})")
        lines.append(f"    win_rate: {fmt_pct(sig_st['win_rate'])}")
        lines.append(f"    big_up:   {fmt_pct(sig_st['big_up'])}")
        lines.append(f"    big_dn:   {fmt_pct(sig_st['big_dn'])}")
        lines.append(f"  vs Random:  Δmean = {fmt_pct(delta_sig_r)}")
        lines.append(f"  vs Reversal: Δmean = {fmt_pct(delta_sig_rev)}")
    lines.append("")
    lines.append("  原理性结论:")
    lines.append("    1. T-5 因子是真正的'启动前'信号 (37 号发现)")
    lines.append("    2. 如果 T-5 信号有效 (mean > random + reversal), 说明提前 5 天发现成功")
    lines.append("    3. 如果 T-5 信号无效, 说明 T-5 因子虽然差异显著但仍无法预测未来 5 天收益")
    lines.append("    4. 可能需要: 加入更多过滤条件 / 用 T-3 / 用更精细的评分公式")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
