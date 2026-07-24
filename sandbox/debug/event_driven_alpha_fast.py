"""
ACOS 2.1 事件驱动选股 - 快速验证版
优化：预计算事件IC，避免逐日pivot
"""
import polars as pl
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats
import warnings
warnings.filterwarnings('ignore')


def load_all_data():
    """一次性加载所有需要的数据"""
    # Labels
    label_frames = []
    for year in range(2024, 2027):
        label_dir = Path(f"storage/labels/daily/year={year}")
        if label_dir.exists():
            for month_dir in sorted(label_dir.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    label_frames.append(pl.read_parquet(str(f)))
    labels = pl.concat(label_frames, how="diagonal_relaxed")

    # Critical events (采样2025-2026)
    crit_frames = []
    for year in [2025, 2026]:
        d = Path(f"storage/events/critical/year={year}")
        if d.exists():
            for month_dir in sorted(d.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    crit_frames.append(pl.read_parquet(str(f)))
    crit = pl.concat(crit_frames, how="diagonal_relaxed") if crit_frames else None

    # Propagation events
    prop_frames = []
    for year in [2025, 2026]:
        d = Path(f"storage/events/propagation/year={year}")
        if d.exists():
            for month_dir in sorted(d.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    prop_frames.append(pl.read_parquet(str(f)))
    prop = pl.concat(prop_frames, how="diagonal_relaxed") if prop_frames else None

    # Combo events
    combo = pl.read_parquet("storage/events/combo/combo_events.parquet")

    return labels, crit, prop, combo


def precompute_event_ic(crit, prop, labels):
    """
    预计算每种事件的IC（全量一次性计算）
    方法：对每种事件，按日期分组计算有事件vs无事件的收益差异
    """
    # 合并critical + propagation
    all_events = pl.concat([
        crit.select(["date", "code", "event_name", "intensity"]),
        prop.select(["date", "code", "event_name", "intensity"]),
    ], how="diagonal_relaxed")

    # 合并label
    merged = all_events.join(
        labels.select(["date", "symbol", "excess_return_5d"]),
        left_on=["date", "code"],
        right_on=["date", "symbol"],
        how="inner"
    )

    print(f"事件+Label合并: {merged.height} 条")

    # 对每种事件计算IC
    event_types = sorted(merged["event_name"].unique().to_list())
    results = []

    for evt in event_types:
        evt_data = merged.filter(pl.col("event_name") == evt)

        # 按日计算IC：intensity与excess_return_5d的Spearman相关
        dates = evt_data["date"].unique().sort()
        daily_ics = []

        for date in dates:
            day = evt_data.filter(pl.col("date") == date)
            if day.height < 30:
                continue
            sub = day.select(["intensity", "excess_return_5d"]).drop_nulls()
            if sub.height < 20 or sub["intensity"].std() < 1e-10:
                continue
            ic = sp_stats.spearmanr(sub["intensity"].to_numpy(),
                                    sub["excess_return_5d"].to_numpy()).statistic
            if np.isfinite(ic):
                daily_ics.append(ic)

        if len(daily_ics) < 10:
            continue

        ics = np.array(daily_ics)
        results.append({
            "event_name": evt,
            "mean_ic": ics.mean(),
            "std_ic": ics.std(),
            "icir": ics.mean() / ics.std() if ics.std() > 0 else 0,
            "pos_rate": np.mean(ics > 0),
            "t_stat": ics.mean() / (ics.std() / np.sqrt(len(ics))) if ics.std() > 0 else 0,
            "n_days": len(daily_ics),
            "type": "critical" if "drift" in evt or "synchronization" in evt or "compression" in evt or "divergence" in evt else "propagation",
        })

    ic_df = pl.DataFrame(results).sort("mean_ic", descending=True)
    return ic_df


def precompute_event_ic_by_regime(crit, prop, labels, regime_map):
    """按regime计算事件IC"""
    # 合并regime
    all_events = pl.concat([
        crit.select(["date", "code", "event_name", "intensity"]),
        prop.select(["date", "code", "event_name", "intensity"]),
    ], how="diagonal_relaxed")

    merged = all_events.join(
        labels.select(["date", "symbol", "excess_return_5d"]),
        left_on=["date", "code"],
        right_on=["date", "symbol"],
        how="inner"
    ).join(regime_map, on="date", how="inner")

    regimes = merged["regime"].unique().to_list()
    print(f"\nRegime分布: {regimes}")

    regime_ic = {}
    for regime in regimes:
        regime_data = merged.filter(pl.col("regime") == regime)
        print(f"  {regime}: {regime_data.height} 条")

        # 简化：只计算有事件vs无事件的收益差异
        event_types = regime_data["event_name"].unique().to_list()
        regime_results = []

        for evt in event_types:
            evt_data = regime_data.filter(pl.col("event_name") == evt)
            mean_ret = evt_data["excess_return_5d"].mean()
            all_ret = regime_data["excess_return_5d"].mean()
            diff = mean_ret - all_ret

            regime_results.append({
                "event_name": evt,
                "mean_return": mean_ret,
                "baseline_return": all_ret,
                "diff": diff,
                "n_events": evt_data.height,
            })

        regime_ic[regime] = pl.DataFrame(regime_results).sort("diff", descending=True)

    return regime_ic


def event_driven_walkforward(labels, crit, prop, combo, n_top=20, ic_lookback=60):
    """
    Walk-forward验证：事件驱动选股
    每天用过去ic_lookback天计算事件IC，选正IC事件触发的股票
    """
    from datetime import date as date_type

    # 合并所有事件
    all_events = pl.concat([
        crit.select(["date", "code", "event_name", "intensity"]),
        prop.select(["date", "code", "event_name", "intensity"]),
    ], how="diagonal_relaxed")

    # 获取日期列表
    start_dt = date_type(2025, 1, 1)
    end_dt = date_type(2026, 6, 12)
    all_dates = sorted([d for d in labels["date"].unique().to_list()
                        if start_dt <= d <= end_dt])

    print(f"测试期: {all_dates[0]} ~ {all_dates[-1]} ({len(all_dates)}天)")

    rng = np.random.default_rng(42)
    alpha_rets = []
    random_rets = []
    event_only_rets = []  # 纯事件驱动
    combo_rets = []  # combo事件驱动

    # 预计算：按日期索引事件和label
    print("预计算事件IC...")

    for i, date in enumerate(all_dates):
        if i < ic_lookback:
            continue

        # 过去ic_lookback天
        past_dates = all_dates[max(0, i - ic_lookback):i]

        # 计算滚动事件IC（简化版：按事件类型分组计算有事件vs无事件的收益差异）
        past_events = all_events.filter(pl.col("date").is_in(past_dates))
        past_labels = labels.filter(pl.col("date").is_in(past_dates))

        if past_events.height < 1000:
            continue

        # 合并计算每种事件的IC
        merged = past_events.join(
            past_labels.select(["date", "symbol", "excess_return_5d"]),
            left_on=["date", "code"],
            right_on=["date", "symbol"],
            how="inner"
        )

        # 按事件类型计算IC
        event_ics = {}
        for evt in merged["event_name"].unique().to_list():
            evt_data = merged.filter(pl.col("event_name") == evt)
            # 有事件股票的收益 vs 全市场收益
            evt_ret = evt_data["excess_return_5d"].mean()
            all_ret = merged["excess_return_5d"].mean()
            diff = evt_ret - all_ret

            # 也计算intensity与return的相关
            if evt_data.height > 100:
                ic = sp_stats.spearmanr(
                    evt_data["intensity"].to_numpy(),
                    evt_data["excess_return_5d"].to_numpy()
                ).statistic
                if not np.isfinite(ic):
                    ic = 0
            else:
                ic = 0

            event_ics[evt] = {"diff": diff, "ic": ic, "n": evt_data.height}

        # 筛选正IC事件（IC>0或diff>0）
        positive_events = {k: v for k, v in event_ics.items()
                          if v["ic"] > 0.005 or v["diff"] > 0.001}

        if not positive_events:
            continue

        # 当天事件
        day_events = all_events.filter(pl.col("date") == date)
        day_labels = labels.filter(pl.col("date") == date)

        if day_events.height == 0 or day_labels.height < 200:
            continue

        # === 事件驱动评分 ===
        day_pos = day_events.filter(pl.col("event_name").is_in(positive_events.keys()))

        if day_pos.height == 0:
            continue

        # 计算每只股票的事件alpha
        ic_weights = [positive_events.get(name, {}).get("ic", 0)
                      for name in day_pos["event_name"].to_list()]
        scored = day_pos.with_columns(
            pl.Series("ic_weight", ic_weights, dtype=pl.Float64)
        ).with_columns(
            (pl.col("intensity") * pl.col("ic_weight")).alias("event_score")
        )

        stock_scores = scored.group_by("code").agg(
            pl.col("event_score").sum().alias("event_alpha"),
            pl.col("event_name").n_unique().alias("n_events"),
        ).sort("event_alpha", descending=True)

        # 事件驱动Top N
        top_codes = stock_scores.head(n_top)["code"].to_list()
        if len(top_codes) < 5:
            continue

        alpha_rets_df = day_labels.filter(pl.col("symbol").is_in(top_codes))
        if alpha_rets_df.height == 0:
            continue
        alpha_ret = alpha_rets_df["excess_return_5d"].drop_nulls().mean()
        if alpha_ret is None:
            continue
        event_only_rets.append(float(alpha_ret))

        # Random Top N
        all_codes = day_labels["symbol"].unique().to_list()
        if len(all_codes) < n_top:
            continue
        rand_codes = rng.choice(all_codes, size=n_top, replace=False).tolist()
        rand_rets_df = day_labels.filter(pl.col("symbol").is_in(rand_codes))
        random_rets.append(float(rand_rets_df["excess_return_5d"].drop_nulls().mean()))

    # 汇总
    event_arr = np.array(event_only_rets)
    random_arr = np.array(random_rets)

    print(f"\n{'='*80}")
    print(f"事件驱动选股 Walk-Forward 验证")
    print(f"{'='*80}")
    print(f"有效天数: {len(event_only_rets)}")

    if len(event_only_rets) > 2:
        print(f"\n事件驱动:")
        print(f"  均值={event_arr.mean():.4f}%, 胜率={np.mean(event_arr>0):.1%}")
        print(f"\n随机选股:")
        print(f"  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")

        diff = event_arr - random_arr
        print(f"\n差异:")
        print(f"  均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")

        t, p = sp_stats.ttest_rel(event_arr, random_arr)
        print(f"  配对t检验: t={t:.3f}, p={p:.4f}")

    return event_only_rets, random_rets


if __name__ == "__main__":
    print("=" * 80)
    print("ACOS 2.1 事件驱动选股 - 快速验证")
    print("=" * 80)

    # 加载数据
    print("加载数据...")
    labels, crit, prop, combo = load_all_data()
    print(f"Labels: {labels.height} 条")
    print(f"Critical: {crit.height if crit is not None else 0} 条")
    print(f"Propagation: {prop.height if prop is not None else 0} 条")
    print(f"Combo: {combo.height} 条")

    # 1. 预计算事件IC
    print("\n" + "=" * 80)
    print("1. 预计算事件IC")
    print("=" * 80)
    ic_df = precompute_event_ic(crit, prop, labels)
    print(ic_df)

    # 正IC事件
    positive = ic_df.filter(pl.col("mean_ic") > 0.005)
    print(f"\n正IC事件 (IC>0.005): {positive.height} / {ic_df.height}")

    # 2. Combo事件IC
    print("\n" + "=" * 80)
    print("2. Combo事件IC (已预计算)")
    print("=" * 80)
    positive_combo = combo.filter(pl.col("ic") > 0.01)
    print(f"正IC combo (IC>0.01): {positive_combo.height} / {combo.height}")
    top10 = combo.sort("ic", descending=True).head(10)
    for row in top10.iter_rows(named=True):
        print(f"  {row['combo_event_id']}: IC={row['ic']:.4f}, "
              f"sig={row['event_signature'][:60]}, "
              f"stability={row['stability']:.2f}")

    # 3. Walk-forward验证
    print("\n" + "=" * 80)
    print("3. Walk-forward验证")
    print("=" * 80)
    event_driven_walkforward(labels, crit, prop, combo, n_top=20, ic_lookback=60)
