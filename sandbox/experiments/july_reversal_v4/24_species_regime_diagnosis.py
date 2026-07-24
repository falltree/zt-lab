"""24 全物种 × 市场状态 × 月度表现诊断
=====================================
目的: 回答 "2026年7月连续下跌时各物种胜率差，6月上涨时表现合格" 的根因

诊断流程:
  1. 加载7物种 top20 picks (v8/v4/v2/vanguard/vtype/reversal/cross_mp)
  2. 计算每个 pick 的 T+5d forward return (close[T+5]/close[T] - 1)
  3. 计算每日市场状态 (用全市场中位数 close vs MA20/MA60 判断)
  4. 按月 + 按 regime 分桶统计各物种胜率/收益/大跌率
  5. 比较 "下跌日所有 species picks" vs "随机选股" 的 T+5d 表现
  6. 提取下跌日 species picks 的共性失败特征 (e.g. factor state)

输出:
  24_diagnosis_report.txt     - 文字报告
  24_diagnosis_monthly.parquet - 按月明细
  24_diagnosis_regime.parquet  - 按regime明细
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "24_diagnosis_report.txt"
MONTHLY_PARQUET = OUTPUT_DIR / "24_diagnosis_monthly.parquet"
REGIME_PARQUET = OUTPUT_DIR / "24_diagnosis_regime.parquet"

# 7 物种 top20 parquet 路径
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


def log(msg):
    print(msg)


def load_species_top20():
    """加载7物种 top20 picks, 返回 {species: DataFrame[date, symbol, source]}"""
    out = {}
    for name, path in SPECIES_FILES.items():
        if not path.exists():
            log(f"  ⚠ {name}: 文件不存在 {path}")
            continue
        df = pl.read_parquet(str(path))
        # 标准化列
        cols = df.columns
        if "date" not in cols or "symbol" not in cols:
            log(f"  ⚠ {name}: 缺少 date/symbol 列, 跳过")
            continue
        df = df.select(["date", "symbol"] + (["source"] if "source" in cols else []))
        df = df.with_columns(pl.lit(name).alias("species"))
        out[name] = df.unique(subset=["date", "symbol"])
        log(f"  ✓ {name}: {len(out[name]):,} 行, {out[name]['date'].n_unique()} 天")
    return out


def load_raw_close(start_date, end_date):
    """加载全市场 raw daily close (用于 forward return + 市场状态)"""
    log(f"\n  加载 raw daily close [{start_date} ~ {end_date}] ...")
    files = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    log(f"    {len(raw):,} 行, {raw['symbol'].n_unique()} 股票, {raw['date'].n_unique()} 天")
    return raw


def compute_forward_returns(raw: pl.DataFrame, forward_days: int = FORWARD_DAYS) -> pl.DataFrame:
    """计算每只股票每个日期的 T+5d forward return

    Returns:
        DataFrame [date, symbol, close, close_t5, fwd_ret_5d]
    """
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        pl.col("close").shift(-forward_days).over("symbol").alias("close_t5")
    )
    raw = raw.with_columns(
        ((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd_ret_5d")
    )
    raw = raw.filter(pl.col("close_t5").is_not_null())
    return raw.select(["date", "symbol", "close", "close_t5", "fwd_ret_5d"])


def compute_market_regime(raw: pl.DataFrame) -> pl.DataFrame:
    """计算每日市场状态 (用全市场中位数 close vs MA20/MA60 + 5日中位数 return 判断)

    Market regime 定义:
      - bull:    market_ma20 > market_ma60 AND market_ret_5d > 0
      - bear:    market_ma20 < market_ma60 AND market_ret_5d < -0.01
      - panic:   market_ret_5d < -0.03 (5日跌幅>3%)
      - sideways: 其他

    Returns:
        DataFrame [date, market_ret_5d, market_ma20, market_ma60, regime]
    """
    # 每日全市场中位数 close (作为 market index proxy)
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
        pl.col("close").count().alias("n_stocks"),
    )
    daily = daily.sort("date")
    # 计算 MA20, MA60, 5日 return
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns(
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d")
    )

    # regime 分类 (要求 MA60 有效, 即 60 日后才能分类)
    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if ret5d is not None and not np.isnan(ret5d) and ret5d < -0.03:
            return "panic"
        if ma20 > ma60 and ret5d > 0:
            return "bull"
        if ma20 < ma60 and ret5d is not None and not np.isnan(ret5d) and ret5d < -0.01:
            return "bear"
        return "sideways"

    ma20_arr = daily["market_ma20"].to_list()
    ma60_arr = daily["market_ma60"].to_list()
    ret5d_arr = daily["market_ret_5d"].to_list()
    regime_arr = [_classify(m20, m60, r) for m20, m60, r in zip(ma20_arr, ma60_arr, ret5d_arr)]
    daily = daily.with_columns(pl.Series("regime", regime_arr, dtype=pl.Utf8))

    # 删除 regime 为 null 的早期数据
    daily = daily.filter(pl.col("regime").is_not_null())
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_5d", "regime"])


def compute_random_baseline(raw: pl.DataFrame, regime_df: pl.DataFrame,
                            n_per_day: int = 20, seed: int = 42) -> pl.DataFrame:
    """计算随机选股 baseline (每日随机选 n 只股票, 计算 T+5d forward return)

    Returns:
        DataFrame [date, regime, fwd_ret_5d]
    """
    rng = np.random.default_rng(seed)
    # 把 raw join regime + fwd_ret
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    fwd = fwd.join(regime_df.select(["date", "regime"]), on="date", how="inner")

    # 每日随机选 n 只
    log(f"  计算随机 baseline (每日 n={n_per_day}) ...")
    rng_data = fwd.select(["date", "symbol", "regime", "fwd_ret_5d"]).to_pandas()
    rng_data = rng_data.dropna(subset=["fwd_ret_5d"])

    # 按 date 分组采样
    samples = []
    grouped = rng_data.groupby("date")
    for d, group in grouped:
        if len(group) <= n_per_day:
            samples.append(group)
            continue
        samples.append(group.sample(n=n_per_day, random_state=rng.integers(0, 2**31 - 1)))
    result = pl.from_pandas(pl.DataFrame(samples[0]).to_pandas().iloc[0:0]) if not samples else pl.from_pandas(samples[0])

    # 重新构建 (避免 pandas/polars 转换混乱)
    rows = []
    for d, group in grouped:
        if len(group) <= n_per_day:
            picked = group
        else:
            picked = group.sample(n=n_per_day, random_state=int(rng.integers(0, 2**31 - 1)))
        for _, row in picked.iterrows():
            rows.append({"date": d, "regime": row["regime"], "fwd_ret_5d": row["fwd_ret_5d"]})

    result = pl.DataFrame({
        "date": [r["date"] for r in rows],
        "regime": [r["regime"] for r in rows],
        "fwd_ret_5d": [r["fwd_ret_5d"] for r in rows],
    })
    log(f"    随机 baseline: {len(result):,} 行, {result['date'].n_unique()} 天")
    return result


def stats_block(df: pl.DataFrame, label: str) -> dict:
    """计算 T+5d 收益统计"""
    s = df["fwd_ret_5d"].drop_nulls()
    if len(s) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    return {
        "label": label,
        "n": len(s),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "win_rate": float((s > 0).mean()),
        "big_up": float((s > 0.05).mean()),
        "big_dn": float((s < -0.05).mean()),
    }


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def fmt_num(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):>{w},}"
    return f"{float(x):>{w}.4f}"


def main():
    log("=" * 100)
    log(" 24 全物种 × 市场状态 × 月度表现诊断")
    log("=" * 100)

    # Step 1: 加载所有物种 top20 picks
    log("\n[Step 1] 加载7物种 top20 picks ...")
    species_data = load_species_top20()

    # Step 2: 确定 raw close 加载范围
    all_dates = set()
    for df in species_data.values():
        for d in df["date"].unique().to_list():
            all_dates.add(d)
    if not all_dates:
        log("✗ 无 species picks")
        return
    min_date = min(all_dates)
    max_date = max(all_dates)
    # raw 范围需要扩展 5 天 forward + 60 天 MA warmup
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)
    log(f"\n  species picks 范围: {min_date} ~ {max_date}")
    log(f"  raw close 加载范围: {raw_start} ~ {raw_end}")

    # Step 3: 加载 raw close
    raw = load_raw_close(raw_start, raw_end)
    if raw.is_empty():
        log("✗ raw close 加载失败")
        return

    # Step 4: 计算 forward return
    log("\n[Step 2] 计算 T+5d forward return ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    log(f"  forward return: {len(fwd):,} 行")

    # Step 5: 计算市场 regime
    log("\n[Step 3] 计算市场 regime ...")
    regime_df = compute_market_regime(raw)
    log(f"  regime: {len(regime_df)} 天")
    log(f"  regime 分布:")
    for r, cnt in regime_df.group_by("regime").len().sort("regime").iter_rows():
        log(f"    {r}: {cnt} 天 ({cnt/len(regime_df)*100:.1f}%)")

    # 2026 年 6-7 月 regime 详情
    log(f"\n  2026-06 ~ 2026-07 regime 详情:")
    june_july = regime_df.filter(
        (pl.col("date") >= date(2026, 6, 1)) &
        (pl.col("date") <= date(2026, 7, 31))
    )
    for row in june_july.iter_rows(named=True):
        log(f"    {row['date']} regime={row['regime']:>10} mkt_ret5d={row['market_ret_5d']*100:>6.2f}%")

    # Step 6: 把 forward return join 到 species picks
    log("\n[Step 4] 关联 species picks 与 forward return + regime ...")
    species_with_ret = {}
    for name, df in species_data.items():
        joined = df.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        )
        joined = joined.join(regime_df.select(["date", "regime"]), on="date", how="left")
        n_null = joined.filter(pl.col("fwd_ret_5d").is_null()).height
        log(f"  {name}: {len(joined):,} 行, 无 forward return: {n_null}")
        species_with_ret[name] = joined

    # Step 7: 计算随机 baseline
    log("\n[Step 5] 计算随机 baseline (T+5d forward return) ...")
    random_baseline = compute_random_baseline(raw, regime_df, n_per_day=20)

    # Step 8: 按月统计每物种
    log("\n[Step 6] 按月统计各物种 vs 随机 baseline ...")
    monthly_rows = []
    for name, df in species_with_ret.items():
        df2 = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        for (ym_key, group) in df2.group_by("ym", maintain_order=True):
            stats = stats_block(group, name)
            stats["ym"] = ym_key[0] if isinstance(ym_key, tuple) else ym_key
            stats["type"] = "species"
            monthly_rows.append(stats)
    # 随机 baseline
    rb = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    for (ym_key, group) in rb.group_by("ym", maintain_order=True):
        stats = stats_block(group, "random")
        stats["ym"] = ym_key[0] if isinstance(ym_key, tuple) else ym_key
        stats["type"] = "random"
        monthly_rows.append(stats)
    monthly_df = pl.DataFrame(monthly_rows) if monthly_rows else pl.DataFrame()
    if not monthly_df.is_empty():
        monthly_df.write_parquet(str(MONTHLY_PARQUET))
        log(f"  保存月度明细: {MONTHLY_PARQUET}")

    # Step 9: 按 regime 统计每物种
    log("\n[Step 7] 按 regime 统计各物种 vs 随机 baseline ...")
    regime_rows = []
    for name, df in species_with_ret.items():
        for (regime_key, group) in df.group_by("regime", maintain_order=True):
            stats = stats_block(group, name)
            stats["regime"] = regime_key[0] if isinstance(regime_key, tuple) else regime_key
            stats["type"] = "species"
            regime_rows.append(stats)
    # 随机 baseline
    for (regime_key, group) in random_baseline.group_by("regime", maintain_order=True):
        stats = stats_block(group, "random")
        stats["regime"] = regime_key[0] if isinstance(regime_key, tuple) else regime_key
        stats["type"] = "random"
        regime_rows.append(stats)
    regime_summary = pl.DataFrame(regime_rows) if regime_rows else pl.DataFrame()
    if not regime_summary.is_empty():
        regime_summary.write_parquet(str(REGIME_PARQUET))
        log(f"  保存 regime 明细: {REGIME_PARQUET}")

    # Step 10: 生成报告
    log("\n[Step 8] 生成诊断报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 24 全物种 × 市场状态 × 月度表现诊断报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"物种数: {len(species_data)} ({', '.join(species_data.keys())})")
    lines.append("")

    # 10.1 整体 regime 分布
    lines.append("=" * 100)
    lines.append(" 一、整体市场 regime 分布")
    lines.append("=" * 100)
    lines.append(f"{'regime':<12}{'天数':>8}{'占比':>10}{'平均mkt_ret5d':>16}")
    lines.append("-" * 100)
    regime_groups = regime_df.group_by("regime", maintain_order=True).agg(
        pl.len().alias("cnt"),
        pl.col("market_ret_5d").mean().alias("avg_ret"),
    )
    total = len(regime_df)
    for row in regime_groups.iter_rows(named=True):
        cnt = row["cnt"]
        pct = cnt / total * 100
        avg_ret = row["avg_ret"]
        lines.append(f"{row['regime']:<12}{cnt:>8}{pct:>9.1f}%{avg_ret*100:>15.2f}%")
    lines.append("")

    # 10.2 按 regime 统计各物种 vs random
    lines.append("=" * 100)
    lines.append(" 二、按 regime 统计各物种 T+5d 收益 vs 随机 baseline")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<12}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        # random
        rb_stats = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        lines.append(
            f"{'random':<12}{rb_stats['n']:>10,}"
            f"{fmt_pct(rb_stats['mean']):>10}"
            f"{fmt_pct(rb_stats['median']):>10}"
            f"{fmt_pct(rb_stats['win_rate']):>10}"
            f"{fmt_pct(rb_stats['big_up']):>10}"
            f"{fmt_pct(rb_stats['big_dn']):>10}"
        )
        # species
        for name in species_data.keys():
            sp_stats = stats_block(
                species_with_ret[name].filter(pl.col("regime") == regime),
                name
            )
            lines.append(
                f"{name:<12}{sp_stats['n']:>10,}"
                f"{fmt_pct(sp_stats['mean']):>10}"
                f"{fmt_pct(sp_stats['median']):>10}"
                f"{fmt_pct(sp_stats['win_rate']):>10}"
                f"{fmt_pct(sp_stats['big_up']):>10}"
                f"{fmt_pct(sp_stats['big_dn']):>10}"
            )
    lines.append("")

    # 10.3 月度统计 - 重点展示 2026-06 与 2026-07
    lines.append("=" * 100)
    lines.append(" 三、2026-06 ~ 2026-07 月度表现 (重点)")
    lines.append("=" * 100)
    if not monthly_df.is_empty():
        focus_ym = ["2026-06", "2026-07"]
        for ym in focus_ym:
            sub = monthly_df.filter(pl.col("ym") == ym)
            if sub.is_empty():
                continue
            lines.append(f"\n  ◆ 月份: {ym}")
            lines.append(f"{'source':<12}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
            lines.append("-" * 80)
            # 按 mean 排序
            sub_sorted = sub.sort("mean", descending=True)
            for row in sub_sorted.iter_rows(named=True):
                lines.append(
                    f"{row['label']:<12}{int(row['n']):>10,}"
                    f"{fmt_pct(row['mean']):>10}"
                    f"{fmt_pct(row['median']):>10}"
                    f"{fmt_pct(row['win_rate']):>10}"
                    f"{fmt_pct(row['big_up']):>10}"
                    f"{fmt_pct(row['big_dn']):>10}"
                )
    lines.append("")

    # 10.4 完整月度统计
    lines.append("=" * 100)
    lines.append(" 四、全期间月度表现")
    lines.append("=" * 100)
    if not monthly_df.is_empty():
        all_ym = sorted(monthly_df["ym"].unique().to_list())
        for ym in all_ym:
            sub = monthly_df.filter(pl.col("ym") == ym)
            if sub.is_empty():
                continue
            lines.append(f"\n  ◆ 月份: {ym}")
            lines.append(f"{'source':<12}{'n':>10}{'mean':>10}{'win_rate':>10}{'big_dn':>10}")
            lines.append("-" * 60)
            sub_sorted = sub.sort("mean", descending=True)
            for row in sub_sorted.iter_rows(named=True):
                lines.append(
                    f"{row['label']:<12}{int(row['n']):>10,}"
                    f"{fmt_pct(row['mean']):>10}"
                    f"{fmt_pct(row['win_rate']):>10}"
                    f"{fmt_pct(row['big_dn']):>10}"
                )
    lines.append("")

    # 10.5 下跌日的失败特征
    lines.append("=" * 100)
    lines.append(" 五、下跌日 (regime=bear/panic) 各物种 vs 随机 减益分析")
    lines.append("=" * 100)
    for name in species_data.keys():
        sp_bear = species_with_ret[name].filter(pl.col("regime").is_in(["bear", "panic"]))
        rb_bear = random_baseline.filter(pl.col("regime").is_in(["bear", "panic"]))
        sp_stats = stats_block(sp_bear, name)
        rb_stats = stats_block(rb_bear, "random")
        delta_mean = sp_stats["mean"] - rb_stats["mean"] if not (np.isnan(sp_stats["mean"]) or np.isnan(rb_stats["mean"])) else np.nan
        delta_win = sp_stats["win_rate"] - rb_stats["win_rate"] if not (np.isnan(sp_stats["win_rate"]) or np.isnan(rb_stats["win_rate"])) else np.nan
        lines.append(
            f"  {name:<10}  n={int(sp_stats['n']):>6,}  "
            f"mean={fmt_pct(sp_stats['mean']):>9}  "
            f"win={fmt_pct(sp_stats['win_rate']):>8}  "
            f"|  vs random  Δmean={fmt_pct(delta_mean):>9}  Δwin={fmt_pct(delta_win):>8}"
        )
    lines.append("")

    # 10.6 按 market_ret_5d 分桶 (更细致)
    lines.append("=" * 100)
    lines.append(" 六、按 market_ret_5d 分桶 - 各物种 vs 随机")
    lines.append("=" * 100)
    # 把 market_ret_5d 分桶 (使用 polars 表达式)
    bucket_specs = [
        ("暴跌 <<-3%",         pl.col("market_ret_5d") < -0.03),
        ("下跌[-3%, -1%]",     (pl.col("market_ret_5d") >= -0.03) & (pl.col("market_ret_5d") < -0.01)),
        ("微跌[-1%, 0]",       (pl.col("market_ret_5d") >= -0.01) & (pl.col("market_ret_5d") < 0)),
        ("微涨[0, 1%]",        (pl.col("market_ret_5d") >= 0) & (pl.col("market_ret_5d") < 0.01)),
        ("上涨[1%, 3%]",       (pl.col("market_ret_5d") >= 0.01) & (pl.col("market_ret_5d") < 0.03)),
        ("大涨>>3%",           pl.col("market_ret_5d") >= 0.03),
    ]
    # 给 species_with_ret 加上 market_ret_5d 列
    regime_for_join = regime_df.select(["date", "market_ret_5d"]).with_columns(
        pl.col("date").cast(pl.Date).alias("date")
    )
    for name in species_data.keys():
        species_with_ret[name] = species_with_ret[name].with_columns(
            pl.col("date").cast(pl.Date).alias("date")
        ).join(regime_for_join, on="date", how="left")
    rb_with_ret = random_baseline.with_columns(
        pl.col("date").cast(pl.Date).alias("date")
    ).join(regime_for_join, on="date", how="left")

    for label, expr in bucket_specs:
        lines.append(f"\n  ◆ 桶: {label}")
        lines.append(f"{'source':<12}{'n':>10}{'mean':>10}{'win_rate':>10}{'big_dn':>10}")
        lines.append("-" * 60)
        # random
        rb_b = rb_with_ret.filter(expr)
        rb_stats = stats_block(rb_b, "random")
        lines.append(
            f"{'random':<12}{rb_stats['n']:>10,}"
            f"{fmt_pct(rb_stats['mean']):>10}"
            f"{fmt_pct(rb_stats['win_rate']):>10}"
            f"{fmt_pct(rb_stats['big_dn']):>10}"
        )
        # species
        for name in species_data.keys():
            sp_b = species_with_ret[name].filter(expr)
            sp_stats = stats_block(sp_b, name)
            lines.append(
                f"{name:<12}{sp_stats['n']:>10,}"
                f"{fmt_pct(sp_stats['mean']):>10}"
                f"{fmt_pct(sp_stats['win_rate']):>10}"
                f"{fmt_pct(sp_stats['big_dn']):>10}"
            )
    lines.append("")

    # 写入文件
    PathGuard_ensure_dir(OUTPUT_DIR)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    log(f"  月度明细: {MONTHLY_PARQUET}")
    log(f"  Regime 明细: {REGIME_PARQUET}")


def PathGuard_ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
