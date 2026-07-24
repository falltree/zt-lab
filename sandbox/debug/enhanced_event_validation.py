"""
ACOS 3.0 临界事件IC验证 (Redesigned)

核心改变: 从确认事件转向临界事件
  - 旧: drift_from_oversold (RSI<30且回升 → 已反弹, 确认)
  - 新: decel_bull (RSI<35且下降减速 → 还没反弹但快了, 临界)
  - 旧: compression (BB收缩 → 状态)
  - 新: compression_setup (BB收缩+量不缩+价靠MA+ADX低 → 蓄能待突破, 临界)
  - 旧: divergence (价格已创新低+因子更高 → 已背离, 确认)
  - 新: div_build (价格接近前低+因子已更高 → 背离形成中, 临界)

在完整CS数据上计算(不逐月拆分), 保证滚动窗口正确
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from datetime import datetime

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("critical_event_val", "trainhub")


def load_cs_with_close(years: int = 2) -> pl.DataFrame:
    """加载最近N年CS数据 + close价格 + 前向收益"""
    cs_base = PathGuard.get_cs_path("daily")
    parquet_files = sorted(cs_base.glob("**/data.parquet"))

    cutoff_year = datetime.now().year - years
    recent_files = [
        f for f in parquet_files
        if any(p.startswith("year=") and int(p.split("=")[1]) >= cutoff_year
               for p in f.parts)
    ]

    print(f"Loading {len(recent_files)} CS partitions...")
    dfs = []
    for f in recent_files:
        try:
            df = PathGuard.read_parquet(f)
            dfs.append(df)
        except Exception as e:
            print(f"  Error reading {f}: {e}")

    if not dfs:
        return pl.DataFrame()

    cs_df = pl.concat(dfs, how="diagonal_relaxed")
    print(f"  Raw CS rows: {cs_df.height}")

    if "close" not in cs_df.columns:
        raw_base = PathGuard.get_raw_path("daily")
        raw_files = sorted(raw_base.glob("**/data.parquet"))
        raw_recent = [
            f for f in raw_files
            if any(p.startswith("year=") and int(p.split("=")[1]) >= cutoff_year
                   for p in f.parts)
        ]
        print(f"Loading {len(raw_recent)} raw partitions for close prices...")
        close_dfs = []
        for rf in raw_recent:
            try:
                rdf = PathGuard.read_parquet(rf, columns=["symbol", "date", "close"])
                close_dfs.append(rdf)
            except Exception:
                pass
        if close_dfs:
            close_df = pl.concat(close_dfs, how="diagonal_relaxed")
            cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")

    if "close" not in cs_df.columns:
        print("ERROR: No close prices available")
        return pl.DataFrame()

    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d"),
        (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
    ])

    cs_df = cs_df.drop(["year", "month"], strict=False)

    print(f"  Final CS: {cs_df.height} rows, {cs_df.width} cols")
    print(f"  Date range: {cs_df['date'].min()} ~ {cs_df['date'].max()}")
    return cs_df


def compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """在完整CS数据上计算4类临界事件"""
    from trainer.genome.critical_event_engine import CriticalEventEngine

    print(f"\nComputing critical events on {cs_df.height:,} rows...")

    events = CriticalEventEngine.compute_events(cs_df)

    if events.is_empty():
        print("ERROR: No critical events computed!")
        return pl.DataFrame()

    # 添加L3_前缀
    events = events.with_columns(
        ("L3_" + pl.col("event_name")).alias("event_name")
    )

    print(f"\nTotal critical events: {events.height:,}")

    # 统计每种事件
    event_counts = (
        events.group_by("event_name")
        .len()
        .sort("len", descending=True)
    )
    print("\nEvent type distribution:")
    for row in event_counts.iter_rows(named=True):
        print(f"  {row['event_name']}: {row['len']:,}")

    return events


def compute_event_ic(events_df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
    """计算事件IC (Spearman rank IC vs fwd_ret_5d)"""
    unique_events = (
        events_df.select("event_name")
        .unique()
        .sort("event_name")
        .to_series()
        .to_list()
    )
    print(f"\nComputing IC for {len(unique_events)} event types...")

    events_unique = events_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))

    pivoted = events_unique.pivot(
        on="event_name",
        index=["date", "code"],
        values="_active",
    )

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"),
        "date",
        "fwd_ret_5d",
    ])

    joined = pivoted.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"Joined data: {joined.height:,} rows")

    results = []
    for ev_name in event_cols:
        ic, stability, support = _compute_ic(joined, ev_name, "fwd_ret_5d")
        results.append({
            "event_name": ev_name,
            "ic": ic,
            "stability": stability,
            "support": support,
        })

    return pl.DataFrame(results)


def _compute_ic(df, event_col, ret_col):
    """计算单个事件的Spearman rank IC"""
    daily_ic = (
        df.group_by("date")
        .agg([
            pl.corr(
                pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                pl.col(ret_col).rank(method="ordinal").cast(pl.Float64),
            ).alias("_ic"),
            pl.col(event_col).sum().cast(pl.Int32).alias("_n_active"),
            pl.len().alias("_n_total"),
        ])
        .filter(
            (pl.col("_n_total") >= 30)
            & (pl.col("_n_active") >= 3)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
    )

    support = daily_ic.height
    if support < 10:
        return 0.0, 0.0, 0

    mean_ic = float(daily_ic.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily_ic.select((pl.col("_ic") > 0).mean()).item() or 0)
    return mean_ic, stability, support


def walkforward_critical(
    cs_df: pl.DataFrame,
    events: pl.DataFrame,
    train_days: int = 400,
    test_days: int = 60,
    step_days: int = 30,
    top_n: int = 20,
):
    """Walk-forward验证临界事件驱动选股"""
    print("\n" + "=" * 60)
    print("Walk-Forward: Critical Events (LEADING signals)")
    print("=" * 60)

    all_dates = (
        cs_df.select("date").unique().sort("date")
        .to_series().to_list()
    )

    results = []
    i = 0

    while i + train_days + test_days <= len(all_dates):
        train_start = all_dates[i]
        train_end = all_dates[i + train_days - 1]
        test_start = all_dates[i + train_days]
        test_end_idx = min(i + train_days + test_days - 1, len(all_dates) - 1)
        test_end = all_dates[test_end_idx]

        print(f"\nWindow: train={train_start}~{train_end}, test={test_start}~{test_end}")

        train_events = events.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )
        train_cs = cs_df.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )

        if train_events.is_empty():
            print("  No training events")
            i += step_days
            continue

        event_ic = compute_event_ic(train_events, train_cs)
        positive_ic = event_ic.filter(
            (pl.col("ic").abs() > 0.003) & (pl.col("stability") > 0.40)
        )

        if positive_ic.is_empty():
            print("  No positive IC critical events in training")
            i += step_days
            continue

        event_ic_map = dict(positive_ic.select("event_name", "ic").iter_rows())
        print(f"  Positive IC events: {positive_ic.height}")
        for row in positive_ic.sort("ic", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_name']}: IC={row['ic']:.4f}, "
                  f"stability={row['stability']:.2f}, support={row['support']}")

        test_cs = cs_df.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )
        test_events = events.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )

        alpha_returns = []
        random_returns = []

        test_dates = (
            test_cs.select("date").unique().sort("date")
            .to_series().to_list()
        )

        for td in test_dates:
            day_cs = test_cs.filter(pl.col("date") == td)
            day_events = test_events.filter(pl.col("date") == td)

            if day_cs.is_empty() or day_events.is_empty():
                continue

            day_ev = day_events.filter(
                pl.col("event_name").is_in(list(event_ic_map.keys()))
            )
            if day_ev.is_empty():
                continue

            events_pivot = day_ev.pivot(
                on="event_name",
                index=["code"],
                values="intensity",
                aggregate_function="max",
            )

            score_exprs = []
            event_cols = [c for c in events_pivot.columns if c != "code"]
            for ev_name in event_cols:
                ic_val = event_ic_map.get(ev_name, 0.0)
                if ic_val != 0.0:
                    score_exprs.append(
                        (pl.col(ev_name).fill_null(0.0) * ic_val).alias(f"_score_{ev_name}")
                    )

            if not score_exprs:
                continue

            events_scored = events_pivot.with_columns(score_exprs)
            score_cols = [c for c in events_scored.columns if c.startswith("_score_")]
            events_scored = events_scored.with_columns(
                pl.sum_horizontal(score_cols).alias("alpha_score")
            )

            scored_stocks = day_cs.select([
                pl.col("symbol").alias("code"),
                "fwd_ret_1d",
            ]).join(
                events_scored.select(["code", "alpha_score"]),
                on="code",
                how="left",
            ).with_columns(
                pl.col("alpha_score").fill_null(0.0)
            ).filter(
                pl.col("fwd_ret_1d").is_not_null()
            )

            if scored_stocks.height < top_n:
                continue

            top_alpha = scored_stocks.sort("alpha_score", descending=True).head(top_n)
            alpha_ret = float(top_alpha.select(pl.col("fwd_ret_1d").mean()).item() or 0)

            top_random = scored_stocks.sample(n=min(top_n, scored_stocks.height), seed=42)
            random_ret = float(top_random.select(pl.col("fwd_ret_1d").mean()).item() or 0)

            alpha_returns.append(alpha_ret)
            random_returns.append(random_ret)

        if alpha_returns:
            alpha_mean = np.mean(alpha_returns) * 100
            random_mean = np.mean(random_returns) * 100
            diff = alpha_mean - random_mean

            from scipy import stats
            diffs = [a - r for a, r in zip(alpha_returns, random_returns)]
            t_stat, p_value = 0.0, 1.0
            if len(diffs) > 2:
                t_stat, p_value = stats.ttest_1samp(diffs, 0)

            sig_mark = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
            print(f"  Alpha: {alpha_mean:.4f}%, Random: {random_mean:.4f}%, "
                  f"Diff: {diff:+.4f}% {sig_mark} (p={p_value:.4f}, n={len(alpha_returns)})")

            results.append({
                "test_start": str(test_start),
                "test_end": str(test_end),
                "alpha_return_pct": alpha_mean,
                "random_return_pct": random_mean,
                "diff_pct": diff,
                "n_days": len(alpha_returns),
                "p_value": p_value,
                "n_positive_ic": positive_ic.height,
            })

        i += step_days

    if results:
        print("\n" + "=" * 60)
        print("Critical Events Walk-Forward Summary")
        print("=" * 60)
        print(f"Total windows: {len(results)}")
        print(f"Mean alpha: {np.mean([r['alpha_return_pct'] for r in results]):.4f}%")
        print(f"Mean random: {np.mean([r['random_return_pct'] for r in results]):.4f}%")
        print(f"Mean diff: {np.mean([r['diff_pct'] for r in results]):.4f}%")
        wins = sum(1 for r in results if r['diff_pct'] > 0)
        print(f"Win rate: {wins}/{len(results)} ({wins/len(results)*100:.0f}%)")

    return results


def main():
    print("=" * 60)
    print("ACOS 3.0 Critical Events IC Validation (Redesigned)")
    print("LEADING signals, not CONFIRMATION signals")
    print("=" * 60)

    # Step 1: 加载完整CS数据
    print("\n[Step 1] Loading CS data...")
    cs_df = load_cs_with_close(years=2)

    if cs_df.is_empty():
        print("ERROR: No CS data loaded")
        return

    # Step 2: 计算临界事件
    print("\n[Step 2] Computing critical events...")
    events = compute_critical_events(cs_df)

    if events.is_empty():
        print("ERROR: No critical events computed")
        return

    # Step 3: 计算IC
    print("\n[Step 3] Computing critical event IC...")
    event_ic = compute_event_ic(events, cs_df)

    if not event_ic.is_empty():
        print("\n" + "=" * 60)
        print("Critical Event IC Summary (LEADING signals)")
        print("=" * 60)
        print(f"Total event types: {event_ic.height}")

        sorted_ic = event_ic.with_columns(
            pl.col("ic").abs().alias("abs_ic")
        ).sort("abs_ic", descending=True)

        for row in sorted_ic.iter_rows(named=True):
            ic_val = row['ic']
            if ic_val == 0:
                continue
            # 分类
            ev = row['event_name']
            if 'decel_bull' in ev:
                cls = "DECEL-BULL"
            elif 'decel_bear' in ev:
                cls = "DECEL-BEAR"
            elif 'compression' in ev:
                cls = "COMPRESS"
            elif 'div_build_bull' in ev:
                cls = "DIV-BUILD-BULL"
            elif 'div_build_bear' in ev:
                cls = "DIV-BUILD-BEAR"
            elif 'sync_bull' in ev:
                cls = "SYNC-BULL"
            elif 'sync_bear' in ev:
                cls = "SYNC-BEAR"
            else:
                cls = "OTHER"
            print(f"  [{cls}] {ev}: IC={ic_val:+.4f}, "
                  f"stability={row['stability']:.2f}, support={row['support']}")

        positive = event_ic.filter(pl.col("ic") > 0.003)
        negative = event_ic.filter(pl.col("ic") < -0.003)
        print(f"\nPositive IC events (IC>0.003): {positive.height}")
        print(f"Negative IC events (IC<-0.003): {negative.height}")

        # 关键: 临界事件 vs 确认事件
        print("\n--- LEADING vs CONFIRMATION Analysis ---")
        for row in sorted_ic.iter_rows(named=True):
            ev = row['event_name']
            ic_val = row['ic']
            if ic_val == 0:
                continue
            # 临界事件: decel, compression_setup, div_build, sync
            # 这些都是"即将发生什么"的信号
            is_leading = any(k in ev for k in ['decel', 'compression_setup', 'div_build', 'sync'])
            tag = "LEADING" if is_leading else "CONFIRM"
            print(f"  [{tag}] {ev}: IC={ic_val:+.4f}, stability={row['stability']:.2f}")

    # Step 4: Walk-forward验证
    print("\n[Step 4] Walk-forward validation...")
    wf_results = walkforward_critical(cs_df, events)


if __name__ == "__main__":
    main()
