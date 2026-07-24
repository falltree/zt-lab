"""
Event Alpha Engine 验证脚本

验证ACOS 3.0事件驱动选股流程:
1. 计算所有事件类型的IC
2. 筛选正IC事件
3. 发现Combo
4. 构建Genome/Embryo/Species
5. Walk-forward OOS验证

目标: 确认事件驱动alpha_score能否超越随机选股
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from datetime import datetime, timedelta

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("event_alpha_test", "trainhub")


def load_cs_with_returns(years: int = 2) -> pl.DataFrame:
    """加载CS数据并计算前向收益"""
    cs_base = PathGuard.get_cs_path("daily")
    parquet_files = sorted(cs_base.glob("**/data.parquet"))

    cutoff_year = datetime.now().year - years
    recent_files = [
        f for f in parquet_files
        if any(p.startswith("year=") and int(p.split("=")[1]) >= cutoff_year
               for p in f.parts)
    ]
    if not recent_files:
        recent_files = parquet_files[-24:]

    dfs = []
    for f in recent_files:
        try:
            df = PathGuard.read_parquet(f)
            dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return pl.DataFrame()

    cs_df = pl.concat(dfs, how="diagonal_relaxed")

    # 确保有close列
    if "close" not in cs_df.columns:
        raw_base = PathGuard.get_raw_path("daily")
        if raw_base.exists():
            raw_files = sorted(raw_base.glob("**/data.parquet"))[-24:]
            close_dfs = []
            for rf in raw_files:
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

    # 计算前向收益
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d"),
        (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
    ])

    print(f"CS data: {cs_df.height} rows, {cs_df['date'].min()} ~ {cs_df['date'].max()}")
    return cs_df


def load_all_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """加载4层事件"""
    fragments = []

    # Layer 3: Critical events
    try:
        from trainer.genome.critical_event_engine import CriticalEventEngine
        critical = CriticalEventEngine.load_events()
        if not critical.is_empty():
            l3 = critical.with_columns(
                ("L3_" + pl.col("event_name")).alias("event_name")
            ).select(["date", "code", "event_name", "intensity"])
            fragments.append(l3)
            print(f"Layer 3: {l3.height} critical events")
    except Exception as e:
        print(f"Failed to load critical events: {e}")

    # Layer 4: Propagation events
    try:
        from trainer.genome.propagation_event_engine import PropagationEventEngine
        propagation = PropagationEventEngine.load_events()
        if not propagation.is_empty():
            l4 = propagation.with_columns(
                ("L4_" + pl.col("event_name")).alias("event_name")
            ).select(["date", "code", "event_name", "intensity"])
            fragments.append(l4)
            print(f"Layer 4: {l4.height} propagation events")
    except Exception as e:
        print(f"Failed to load propagation events: {e}")

    if not fragments:
        return pl.DataFrame()

    result = pl.concat(fragments, how="diagonal_relaxed")

    # 过滤到CS数据日期范围
    if not cs_df.is_empty():
        min_date = cs_df["date"].min()
        max_date = cs_df["date"].max()
        result = result.filter(
            (pl.col("date") >= min_date) & (pl.col("date") <= max_date)
        )

    print(f"Total events: {result.height}")
    return result


def compute_event_ic(events_df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
    """计算所有事件类型的IC"""
    if events_df.is_empty() or cs_df.is_empty():
        return pl.DataFrame()

    unique_events = (
        events_df.select("event_name")
        .unique()
        .sort("event_name")
        .to_series()
        .to_list()
    )
    print(f"\nComputing IC for {len(unique_events)} event types...")

    # Pivot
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

    # Join with returns
    symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
    cs_ret = cs_df.select([
        pl.col(symbol_col).alias("code"),
        "date",
        "fwd_ret_5d",
    ])

    joined = pivoted.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

    print(f"Joined data: {joined.height} rows")

    # 计算IC
    results = []
    for ev_name in event_cols:
        ic, stability, support = _compute_single_ic(joined, ev_name, "fwd_ret_5d")

        layer = "L1L2"
        if ev_name.startswith("L3_"):
            layer = "L3"
        elif ev_name.startswith("L4_"):
            layer = "L4"

        results.append({
            "event_name": ev_name,
            "ic": ic,
            "stability": stability,
            "support": support,
            "layer": layer,
        })

    return pl.DataFrame(results)


def _compute_single_ic(df: pl.DataFrame, event_col: str, ret_col: str):
    """计算单个事件的IC"""
    valid_df = df.filter(pl.col(ret_col).is_not_null())

    daily_ic = (
        valid_df.group_by("date")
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


def walkforward_test(
    cs_df: pl.DataFrame,
    events_df: pl.DataFrame,
    train_days: int = 400,
    test_days: int = 60,
    step_days: int = 30,
    top_n: int = 20,
) -> pl.DataFrame:
    """Walk-forward OOS验证事件驱动选股"""
    print("\n" + "=" * 60)
    print("Walk-Forward OOS Validation")
    print("=" * 60)

    all_dates = (
        cs_df.select("date").unique().sort("date")
        .to_series().to_list()
    )

    if len(all_dates) < train_days + test_days:
        print("Not enough data for walk-forward")
        return pl.DataFrame()

    results = []
    i = 0

    while i + train_days + test_days <= len(all_dates):
        train_start = all_dates[i]
        train_end = all_dates[i + train_days - 1]
        test_start = all_dates[i + train_days]
        test_end_idx = min(i + train_days + test_days - 1, len(all_dates) - 1)
        test_end = all_dates[test_end_idx]

        print(f"\nWindow: train={train_start}~{train_end}, test={test_start}~{test_end}")

        # 训练: 计算事件IC
        train_cs = cs_df.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )
        train_events = events_df.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )

        if train_events.is_empty():
            i += step_days
            continue

        event_ic = compute_event_ic(train_events, train_cs)

        # 筛选正IC事件
        positive_ic = event_ic.filter(
            (pl.col("ic") > 0.003) & (pl.col("stability") > 0.40)
        )

        if positive_ic.is_empty():
            print("  No positive IC events, skipping")
            i += step_days
            continue

        # 构建event_ic_map
        event_ic_map = dict(positive_ic.select("event_name", "ic").iter_rows())
        print(f"  Positive IC events: {positive_ic.height}")
        print(f"  Top 5 events by IC:")
        for row in positive_ic.sort("ic", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_name']}: IC={row['ic']:.4f}, "
                  f"stability={row['stability']:.2f}, support={row['support']}")

        # 测试: 计算每日alpha
        test_cs = cs_df.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )
        test_events = events_df.filter(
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

            # 计算alpha_score
            day_ev = day_events.filter(
                pl.col("event_name").is_in(list(event_ic_map.keys()))
            )

            if day_ev.is_empty():
                continue

            # Pivot
            events_pivot = day_ev.pivot(
                on="event_name",
                index=["code"],
                values="intensity",
                aggregate_function="max",
            )

            # 计算alpha_score = Σ(event_ic × event_intensity)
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

            # Join with returns
            symbol_col = "symbol" if "symbol" in day_cs.columns else "code"
            scored_stocks = day_cs.select([
                pl.col(symbol_col).alias("code"),
                pl.col("fwd_ret_1d"),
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

            # Alpha: Top N by alpha_score
            top_alpha = scored_stocks.sort("alpha_score", descending=True).head(top_n)
            alpha_ret = float(top_alpha.select(pl.col("fwd_ret_1d").mean()).item() or 0)

            # Random: Random N
            top_random = scored_stocks.sample(n=min(top_n, scored_stocks.height), seed=42)
            random_ret = float(top_random.select(pl.col("fwd_ret_1d").mean()).item() or 0)

            alpha_returns.append(alpha_ret)
            random_returns.append(random_ret)

        if alpha_returns:
            alpha_mean = np.mean(alpha_returns) * 100
            random_mean = np.mean(random_returns) * 100
            diff = alpha_mean - random_mean

            # 显著性检验
            from scipy import stats
            diffs = [a - r for a, r in zip(alpha_returns, random_returns)]
            t_stat, p_value = 0.0, 1.0
            if len(diffs) > 2:
                t_stat, p_value = stats.ttest_1samp(diffs, 0)

            results.append({
                "test_start": str(test_start),
                "test_end": str(test_end),
                "alpha_return_pct": alpha_mean,
                "random_return_pct": random_mean,
                "diff_pct": diff,
                "n_days": len(alpha_returns),
                "n_pos_ic_events": positive_ic.height,
                "t_stat": t_stat,
                "p_value": p_value,
                "significant": bool(p_value < 0.05),
            })

            sig_mark = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
            print(f"  Alpha: {alpha_mean:.4f}%, Random: {random_mean:.4f}%, "
                  f"Diff: {diff:+.4f}% {sig_mark} (p={p_value:.4f})")

        i += step_days

    if not results:
        print("\nNo valid walk-forward windows")
        return pl.DataFrame()

    result_df = pl.DataFrame(results)

    print("\n" + "=" * 60)
    print("Walk-Forward Summary")
    print("=" * 60)
    print(f"Total windows: {result_df.height}")
    print(f"Mean alpha return: {result_df['alpha_return_pct'].mean():.4f}%")
    print(f"Mean random return: {result_df['random_return_pct'].mean():.4f}%")
    print(f"Mean diff: {result_df['diff_pct'].mean():.4f}%")
    print(f"Significant windows: {result_df.filter(pl.col('significant')).height} / {result_df.height}")
    print(f"Mean p-value: {result_df['p_value'].mean():.4f}")

    # 整体显著性
    all_alpha = []
    all_random = []
    for r in results:
        all_alpha.append(r["alpha_return_pct"] / 100 * r["n_days"])
        all_random.append(r["random_return_pct"] / 100 * r["n_days"])

    if len(all_alpha) > 1:
        t_stat, p_value = stats.ttest_rel(
            [r["alpha_return_pct"] for r in results],
            [r["random_return_pct"] for r in results],
        )
        print(f"Overall t-test: t={t_stat:.3f}, p={p_value:.4f}")

    return result_df


def main():
    print("=" * 60)
    print("ACOS 3.0 Event-Driven Alpha Validation")
    print("=" * 60)

    # Step 1: 加载数据
    print("\nStep 1: Loading CS data...")
    cs_df = load_cs_with_returns(years=2)
    if cs_df.is_empty():
        print("ERROR: No CS data")
        return

    # Step 2: 加载事件
    print("\nStep 2: Loading events...")
    events_df = load_all_events(cs_df)
    if events_df.is_empty():
        print("ERROR: No events")
        return

    # Step 3: 计算全量事件IC
    print("\nStep 3: Computing full event IC...")
    event_ic = compute_event_ic(events_df, cs_df)

    if not event_ic.is_empty():
        print("\n--- Event IC Summary ---")
        print(f"Total event types: {event_ic.height}")

        # 按层统计
        for layer in ["L1L2", "L3", "L4"]:
            layer_df = event_ic.filter(pl.col("layer") == layer)
            if not layer_df.is_empty():
                pos_count = layer_df.filter(pl.col("ic") > 0).height
                print(f"\n{layer}: {layer_df.height} events, {pos_count} positive IC")
                # Top 5 by IC
                top5 = layer_df.sort("ic", descending=True).head(5)
                for row in top5.iter_rows(named=True):
                    print(f"  {row['event_name']}: IC={row['ic']:.4f}, "
                          f"stability={row['stability']:.2f}, support={row['support']}")

        # 保存
        output_path = PathGuard.get_events_path("alpha", "event_ic_full.parquet")
        PathGuard.ensure_dir(output_path.parent)
        PathGuard.write_parquet(event_ic, output_path)
        print(f"\nEvent IC saved to {output_path}")

    # Step 4: Walk-forward验证
    print("\nStep 4: Walk-forward validation...")
    wf_result = walkforward_test(cs_df, events_df)

    if not wf_result.is_empty():
        output_path = PathGuard.get_events_path("alpha", "walkforward_result.parquet")
        PathGuard.ensure_dir(output_path.parent)
        PathGuard.write_parquet(wf_result, output_path)
        print(f"\nWalk-forward results saved to {output_path}")


if __name__ == "__main__":
    main()
