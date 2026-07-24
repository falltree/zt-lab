"""Cross-MP 修复前后收益对比分析

对比 cross_mp_top20_before_fix.parquet (修复前: norm_score=rank/n_total)
和 cross_mp_top20.parquet (修复后: norm_score=species_score) 的真实收益。

统计维度:
  1. 整体: T+1/T+3/T+5 平均收益 + 胜率
  2. 按物种: 各物种的 T+1/T+3/T+5
  3. 按时间段: 6月中旬前/后
  4. 物种分布: rank 1-4 占比 (验证修复是否改变了物种霸占问题)
  5. 月度: 按月统计 T+5 收益

用法:
  python3 sandbox/debug/cross_mp_fix_comparison.py
"""
import sys
from pathlib import Path
from datetime import date, timedelta

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
BEFORE_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20_before_fix.parquet"
AFTER_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet"


def load_close_prices_with_fwd_ret(start_date, end_date):
    """加载收盘价 + T+1/T+3/T+5 前向收益"""
    months = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1

    frames = []
    for y, m in months:
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            df = pl.read_parquet(str(f), columns=["symbol", "date", "close"])
            frames.append(df)

    if not frames:
        return pl.DataFrame()

    closes = pl.concat(frames, how="diagonal_relaxed")
    closes = closes.sort(["symbol", "date"])

    for n in [1, 3, 5]:
        closes = closes.with_columns(
            ((pl.col("close").shift(-n).over("symbol") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"fwd_ret_{n}d")
        )
    return closes


def compute_portfolio(top20_df, closes):
    """join top20 与前向收益"""
    return top20_df.join(
        closes.select(["date", "symbol", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]),
        on=["date", "symbol"], how="inner"
    )


def fmt_pct(x):
    return f"{x*100:+.3f}%"


def analyze_overall(portfolio, label):
    """整体统计"""
    daily = portfolio.group_by("date").agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
        pl.len().alias("n_stocks"),
    ]).sort("date").filter(pl.col("ret_1d").is_not_null())

    if daily.is_empty():
        print(f"  [{label}] 无数据")
        return {}

    n_days = len(daily)
    stats = {
        "n_days": n_days,
        "avg_1d": float(daily["ret_1d"].mean()),
        "avg_3d": float(daily["ret_3d"].mean()),
        "avg_5d": float(daily["ret_5d"].mean()),
        "win_1d": float((daily["ret_1d"] > 0).mean()),
        "win_3d": float((daily["ret_3d"] > 0).mean()),
        "win_5d": float((daily["ret_5d"] > 0).mean()),
    }
    print(f"  [{label}] 整体 ({n_days} 天):")
    print(f"    T+1: avg={fmt_pct(stats['avg_1d'])}  win={stats['win_1d']*100:.1f}%")
    print(f"    T+3: avg={fmt_pct(stats['avg_3d'])}  win={stats['win_3d']*100:.1f}%")
    print(f"    T+5: avg={fmt_pct(stats['avg_5d'])}  win={stats['win_5d']*100:.1f}%")
    return stats


def analyze_by_species(portfolio, label):
    """按物种统计"""
    sp_daily = portfolio.group_by(["date", "species_id"]).agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
        pl.len().alias("n"),
    ]).filter(pl.col("ret_1d").is_not_null())

    if sp_daily.is_empty():
        return {}

    sp_stats = sp_daily.group_by("species_id").agg([
        pl.col("ret_1d").mean().alias("avg_1d"),
        pl.col("ret_3d").mean().alias("avg_3d"),
        pl.col("ret_5d").mean().alias("avg_5d"),
        (pl.col("ret_5d") > 0).mean().alias("win_5d"),
        pl.len().alias("n_days"),
    ]).sort("species_id")

    print(f"\n  [{label}] 按物种:")
    print(f"    {'species_id':<25} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'win5d':>8} {'天数':>6}")
    print(f"    {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
    result = {}
    for r in sp_stats.iter_rows(named=True):
        sp = r["species_id"]
        result[sp] = {
            "avg_1d": r["avg_1d"], "avg_3d": r["avg_3d"], "avg_5d": r["avg_5d"],
            "win_5d": r["win_5d"], "n_days": r["n_days"],
        }
        print(f"    {sp:<25} {fmt_pct(r['avg_1d']):>10} {fmt_pct(r['avg_3d']):>10} "
              f"{fmt_pct(r['avg_5d']):>10} {r['win_5d']*100:>7.1f}% {r['n_days']:>6}")
    return result


def analyze_by_period(portfolio, label, split_date=date(2026, 6, 15)):
    """按时间段统计 (6月中旬前/后)"""
    df = portfolio.with_columns(
        pl.when(pl.col("date") < split_date).then(pl.lit("before_0615"))
        .otherwise(pl.lit("after_0615")).alias("period")
    )
    period_daily = df.group_by(["date", "period"]).agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
    ]).filter(pl.col("ret_1d").is_not_null())

    if period_daily.is_empty():
        return {}

    period_stats = period_daily.group_by("period").agg([
        pl.col("ret_1d").mean().alias("avg_1d"),
        pl.col("ret_3d").mean().alias("avg_3d"),
        pl.col("ret_5d").mean().alias("avg_5d"),
        (pl.col("ret_5d") > 0).mean().alias("win_5d"),
        pl.len().alias("n_days"),
    ]).sort("period")

    print(f"\n  [{label}] 按时间段 (分割: {split_date}):")
    print(f"    {'period':<15} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'win5d':>8} {'天数':>6}")
    print(f"    {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
    result = {}
    for r in period_stats.iter_rows(named=True):
        p = r["period"]
        result[p] = {
            "avg_1d": r["avg_1d"], "avg_3d": r["avg_3d"], "avg_5d": r["avg_5d"],
            "win_5d": r["win_5d"], "n_days": r["n_days"],
        }
        print(f"    {p:<15} {fmt_pct(r['avg_1d']):>10} {fmt_pct(r['avg_3d']):>10} "
              f"{fmt_pct(r['avg_5d']):>10} {r['win_5d']*100:>7.1f}% {r['n_days']:>6}")
    return result


def analyze_by_month(portfolio, label):
    """按月统计 T+5"""
    df = portfolio.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    )
    monthly = df.group_by(["date", "ym"]).agg([
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
    ]).filter(pl.col("ret_5d").is_not_null())

    if monthly.is_empty():
        return {}

    month_stats = monthly.group_by("ym").agg([
        pl.col("ret_5d").mean().alias("avg_5d"),
        (pl.col("ret_5d") > 0).mean().alias("win_5d"),
        pl.len().alias("n_days"),
    ]).sort("ym")

    print(f"\n  [{label}] 按月 T+5:")
    print(f"    {'月份':<10} {'T+5':>10} {'win5d':>8} {'天数':>6}")
    print(f"    {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
    result = {}
    for r in month_stats.iter_rows(named=True):
        ym = r["ym"]
        result[ym] = {"avg_5d": r["avg_5d"], "win_5d": r["win_5d"], "n_days": r["n_days"]}
        print(f"    {ym:<10} {fmt_pct(r['avg_5d']):>10} {r['win_5d']*100:>7.1f}% {r['n_days']:>6}")
    return result


def analyze_species_distribution(top20_df, label):
    """物种分布: rank 1-4 vs 15-20 占比"""
    print(f"\n  [{label}] 物种分布 (按 rank 区间):")
    df = top20_df.with_columns(
        pl.when(pl.col("rank") <= 4).then(pl.lit("rank_1_4"))
        .when(pl.col("rank") <= 10).then(pl.lit("rank_5_10"))
        .otherwise(pl.lit("rank_11_20")).alias("rank_bucket")
    )
    total = len(df)
    if total == 0:
        print("    无数据")
        return {}

    cross_tab = df.group_by(["rank_bucket", "species_id"]).len().sort(["rank_bucket", "species_id"])
    buckets = ["rank_1_4", "rank_5_10", "rank_11_20"]
    result = {}
    for b in buckets:
        sub = cross_tab.filter(pl.col("rank_bucket") == b)
        b_total = sub["len"].sum()
        print(f"    {b} (共 {b_total} 行):")
        result[b] = {}
        for r in sub.iter_rows(named=True):
            sp = r["species_id"]
            pct = r["len"] / b_total * 100 if b_total > 0 else 0
            result[b][sp] = pct
            print(f"      {sp:<25} {r['len']:>5} ({pct:>5.1f}%)")
    return result


def main():
    print("=" * 70)
    print(" Cross-MP 修复前后收益对比分析")
    print(" 修复前: norm_score = rank(species_score) / n_total (触发池偏差)")
    print(" 修复后: norm_score = species_score (跨物种可比信号强度)")
    print("=" * 70)

    before_df = pl.read_parquet(str(BEFORE_PATH))
    after_df = pl.read_parquet(str(AFTER_PATH))

    print(f"\n修复前: {len(before_df)} 行, {before_df['date'].n_unique()} 天, "
          f"{before_df['date'].min()} ~ {before_df['date'].max()}")
    print(f"修复后: {len(after_df)} 行, {after_df['date'].n_unique()} 天, "
          f"{after_df['date'].min()} ~ {after_df['date'].max()}")

    all_dates = pl.concat([before_df.select("date"), after_df.select("date")])
    start_date = all_dates["date"].min()
    end_date = all_dates["date"].max()
    end_date_ext = end_date + timedelta(days=20)

    print(f"\n加载收盘价 + 前向收益 ({start_date} ~ {end_date_ext})...")
    closes = load_close_prices_with_fwd_ret(start_date, end_date_ext)
    print(f"收盘价: {len(closes)} 行, {closes['date'].n_unique()} 天")

    before_pf = compute_portfolio(before_df, closes)
    after_pf = compute_portfolio(after_df, closes)
    print(f"修复前匹配: {len(before_pf)} 行")
    print(f"修复后匹配: {len(after_pf)} 行")

    # ===== 整体 =====
    print("\n" + "=" * 70)
    print(" [1] 整体收益对比")
    print("=" * 70)
    before_overall = analyze_overall(before_pf, "修复前")
    after_overall = analyze_overall(after_pf, "修复后")

    if before_overall and after_overall:
        print(f"\n  {'指标':<12} {'修复前':>12} {'修复后':>12} {'变化':>12}")
        print(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
        for k in ["avg_1d", "avg_3d", "avg_5d"]:
            b, a = before_overall[k], after_overall[k]
            print(f"  {k:<12} {fmt_pct(b):>12} {fmt_pct(a):>12} {fmt_pct(a-b):>12}")
        for k in ["win_1d", "win_3d", "win_5d"]:
            b, a = before_overall[k], after_overall[k]
            print(f"  {k:<12} {b*100:>11.1f}% {a*100:>11.1f}% {(a-b)*100:>+11.1f}%")

    # ===== 按物种 =====
    print("\n" + "=" * 70)
    print(" [2] 按物种收益对比")
    print("=" * 70)
    before_sp = analyze_by_species(before_pf, "修复前")
    after_sp = analyze_by_species(after_pf, "修复后")

    if before_sp and after_sp:
        all_sps = sorted(set(list(before_sp.keys()) + list(after_sp.keys())))
        print(f"\n  {'species_id':<25} {'修复前T+5':>12} {'修复后T+5':>12} {'变化':>12}")
        print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
        for sp in all_sps:
            b = before_sp.get(sp, {}).get("avg_5d", None)
            a = after_sp.get(sp, {}).get("avg_5d", None)
            b_str = fmt_pct(b) if b is not None else "N/A"
            a_str = fmt_pct(a) if a is not None else "N/A"
            d_str = fmt_pct(a - b) if (b is not None and a is not None) else "N/A"
            print(f"  {sp:<25} {b_str:>12} {a_str:>12} {d_str:>12}")

    # ===== 按时间段 =====
    print("\n" + "=" * 70)
    print(" [3] 按时间段收益对比 (6月中旬分割)")
    print("=" * 70)
    before_period = analyze_by_period(before_pf, "修复前")
    after_period = analyze_by_period(after_pf, "修复后")

    if before_period and after_period:
        all_periods = sorted(set(list(before_period.keys()) + list(after_period.keys())))
        print(f"\n  {'period':<15} {'修复前T+5':>12} {'修复后T+5':>12} {'变化':>12}")
        print(f"  {'-'*15} {'-'*12} {'-'*12} {'-'*12}")
        for p in all_periods:
            b = before_period.get(p, {}).get("avg_5d", None)
            a = after_period.get(p, {}).get("avg_5d", None)
            b_str = fmt_pct(b) if b is not None else "N/A"
            a_str = fmt_pct(a) if a is not None else "N/A"
            d_str = fmt_pct(a - b) if (b is not None and a is not None) else "N/A"
            print(f"  {p:<15} {b_str:>12} {a_str:>12} {d_str:>12}")

    # ===== 按月 =====
    print("\n" + "=" * 70)
    print(" [4] 按月 T+5 收益对比")
    print("=" * 70)
    before_month = analyze_by_month(before_pf, "修复前")
    after_month = analyze_by_month(after_pf, "修复后")

    if before_month and after_month:
        all_months = sorted(set(list(before_month.keys()) + list(after_month.keys())))
        print(f"\n  {'月份':<10} {'修复前T+5':>12} {'修复后T+5':>12} {'变化':>12}")
        print(f"  {'-'*10} {'-'*12} {'-'*12} {'-'*12}")
        for ym in all_months:
            b = before_month.get(ym, {}).get("avg_5d", None)
            a = after_month.get(ym, {}).get("avg_5d", None)
            b_str = fmt_pct(b) if b is not None else "N/A"
            a_str = fmt_pct(a) if a is not None else "N/A"
            d_str = fmt_pct(a - b) if (b is not None and a is not None) else "N/A"
            print(f"  {ym:<10} {b_str:>12} {a_str:>12} {d_str:>12}")

    # ===== 物种分布 =====
    print("\n" + "=" * 70)
    print(" [5] 物种分布对比 (验证修复是否消除霸占问题)")
    print("=" * 70)
    before_dist = analyze_species_distribution(before_df, "修复前")
    after_dist = analyze_species_distribution(after_df, "修复后")

    # ===== 结论 =====
    print("\n" + "=" * 70)
    print(" 结论")
    print("=" * 70)
    if before_overall and after_overall:
        d_5d = after_overall["avg_5d"] - before_overall["avg_5d"]
        d_win = after_overall["win_5d"] - before_overall["win_5d"]
        print(f"\n  T+5 收益变化: {fmt_pct(d_5d)} ({fmt_pct(before_overall['avg_5d'])} → {fmt_pct(after_overall['avg_5d'])})")
        print(f"  T+5 胜率变化: {d_win*100:+.1f}% ({before_overall['win_5d']*100:.1f}% → {after_overall['win_5d']*100:.1f}%)")
        if d_5d > 0 and after_overall["avg_5d"] > 0:
            print(f"\n  ✓ 修复有效: T+5 收益改善且为正, 说明 norm_score 计算缺陷是根本原因")
        elif d_5d > 0:
            print(f"\n  △ 部分改善: T+5 收益提升但仍为负, 可能需要进一步优化")
        else:
            print(f"\n  ✗ 修复无效: T+5 收益未改善, 说明核心逻辑存在更深层问题, 需重新探索")


if __name__ == "__main__":
    main()
