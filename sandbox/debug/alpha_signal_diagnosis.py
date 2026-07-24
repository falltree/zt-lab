"""
Alpha信号深度诊断：为什么Alpha打不过随机？
诊断目标：
1. 每个因子的真实IC（全截面 + 条件IC）
2. Alpha_score的IC vs 单因子IC
3. IC在Top20层面的信号衰减
4. 事件信号的预测力
5. Alpha vs Random的严格对比
"""
import polars as pl
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats

# ============================================================
# 1. 加载数据
# ============================================================
def load_cs_and_labels(start_year=2024, end_year=2026):
    """加载CS因子 + Labels"""
    cs_frames = []
    label_frames = []

    for year in range(start_year, end_year + 1):
        cs_dir = Path(f"storage/cs/daily/year={year}")
        label_dir = Path(f"storage/labels/daily/year={year}")

        if cs_dir.exists():
            for month_dir in sorted(cs_dir.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    cs_frames.append(pl.read_parquet(str(f)))

        if label_dir.exists():
            for month_dir in sorted(label_dir.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    label_frames.append(pl.read_parquet(str(f)))

    cs_df = pl.concat(cs_frames, how="diagonal_relaxed")
    labels_df = pl.concat(label_frames, how="diagonal_relaxed")

    # Join CS + Labels
    df = cs_df.join(labels_df, on=["date", "symbol"], how="inner")
    print(f"加载完成: {df.height} 行, {df.width} 列, 日期范围 {df['date'].min()} ~ {df['date'].max()}")
    print(f"每日股票数(均值): {df.group_by('date').agg(pl.col('symbol').n_unique()).select(pl.col('symbol').mean()).item():.0f}")
    return df


def load_critical_events(start_year=2024, end_year=2026):
    """加载临界事件"""
    frames = []
    for year in range(start_year, end_year + 1):
        d = Path(f"storage/events/critical/year={year}")
        if d.exists():
            for month_dir in sorted(d.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    frames.append(pl.read_parquet(str(f)))
    if not frames:
        return None
    events = pl.concat(frames, how="diagonal_relaxed")
    print(f"临界事件: {events.height} 条, 事件类型: {events['event_name'].n_unique()}")
    return events


# ============================================================
# 2. IC计算
# ============================================================
FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "cci", "adtm",
    "vol", "mavol5", "mavol35",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd",
]


def compute_daily_ic(df, factor_cols, label_col="excess_return_5d"):
    """计算每日截面IC (Spearman rank correlation)"""
    dates = df["date"].unique().sort()

    ic_rows = []
    for date in dates:
        day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])

        if day_df.height < 100:
            continue

        row = {"date": date}
        for fc in factor_cols:
            if fc not in day_df.columns:
                continue
            sub = day_df.drop_nulls(subset=[fc, label_col])
            if sub.height < 100:
                continue
            # Spearman = Pearson on ranks
            ic_val = sp_stats.spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy()).statistic
            row[fc] = ic_val

        ic_rows.append(row)

    ic_df = pl.DataFrame(ic_rows)
    return ic_df


def summarize_ic(ic_df, factor_cols):
    """汇总IC统计"""
    results = []
    for fc in factor_cols:
        if fc not in ic_df.columns:
            continue
        vals = ic_df[fc].drop_nulls()
        if len(vals) < 10:
            continue
        mean_ic = vals.mean()
        std_ic = vals.std()
        ic_ir = mean_ic / std_ic if std_ic > 0 else 0
        pos_rate = (vals > 0).sum() / len(vals)
        t_stat = mean_ic / (std_ic / np.sqrt(len(vals))) if std_ic > 0 else 0

        results.append({
            "factor": fc,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ic_ir": ic_ir,
            "pos_rate": pos_rate,
            "t_stat": t_stat,
            "n_days": len(vals),
        })

    return pl.DataFrame(results).sort("mean_ic", descending=True)


# ============================================================
# 3. Alpha Score IC分析
# ============================================================
def compute_alpha_score_ic(df, factor_cols, label_col="excess_return_5d"):
    """计算不同alpha_score构建方式的IC"""
    dates = df["date"].unique().sort()

    results = {
        "equal_weight": [],
        "ic_weighted": [],
        "top_factor_only": [],
        "random_5": [],
    }

    # 先计算全量IC来确定IC加权权重
    ic_summary = summarize_ic(compute_daily_ic(df, factor_cols), factor_cols)
    print("\n=== 因子IC排名 (Top 10) ===")
    print(ic_summary.head(10))

    # IC加权权重（只用正IC因子）
    positive_ic = ic_summary.filter(pl.col("mean_ic") > 0.01)
    ic_weights = dict(zip(positive_ic["factor"].to_list(), positive_ic["mean_ic"].to_list()))
    top_factor = positive_ic["factor"][0] if positive_ic.height > 0 else "band_width"

    print(f"\n正IC因子数: {len(ic_weights)}")
    print(f"最强因子: {top_factor}, IC={ic_weights.get(top_factor, 0):.4f}")

    for date in dates:
        day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day_df.height < 100:
            continue

        # --- Equal Weight Alpha Score ---
        rank_cols = []
        for fc in factor_cols:
            if fc in day_df.columns:
                rank_cols.append(pl.col(fc).rank().over("date"))

        if rank_cols:
            equal_score = day_df.with_columns(
                (sum(rank_cols) / len(rank_cols)).alias("alpha_equal")
            )
            ic_eq = sp_stats.spearmanr(
                equal_score["alpha_equal"].to_numpy(),
                equal_score[label_col].to_numpy()
            ).statistic
            results["equal_weight"].append(ic_eq)

        # --- IC Weighted Alpha Score ---
        weighted_ranks = []
        for fc, w in ic_weights.items():
            if fc in day_df.columns:
                weighted_ranks.append(pl.col(fc).rank().over("date") * w)

        if weighted_ranks:
            ic_weighted_score = day_df.with_columns(
                (sum(weighted_ranks)).alias("alpha_ic_weighted")
            )
            ic_iw = sp_stats.spearmanr(
                ic_weighted_score["alpha_ic_weighted"].to_numpy(),
                ic_weighted_score[label_col].to_numpy()
            ).statistic
            results["ic_weighted"].append(ic_iw)

        # --- Top Factor Only ---
        if top_factor in day_df.columns:
            ic_top = sp_stats.spearmanr(
                day_df[top_factor].to_numpy(),
                day_df[label_col].to_numpy()
            ).statistic
            results["top_factor_only"].append(ic_top)

        # --- Random 5 Factors ---
        import random
        random_factors = random.sample([f for f in factor_cols if f in day_df.columns], min(5, len(factor_cols)))
        rand_ranks = [pl.col(fc).rank().over("date") for fc in random_factors]
        rand_score = day_df.with_columns(
            (sum(rand_ranks) / len(rand_ranks)).alias("alpha_random")
        )
        ic_rand = sp_stats.spearmanr(
            rand_score["alpha_random"].to_numpy(),
            rand_score[label_col].to_numpy()
        ).statistic
        results["random_5"].append(ic_rand)

    # 汇总
    print("\n=== Alpha Score IC对比 ===")
    for method, ics in results.items():
        if ics:
            arr = np.array(ics)
            print(f"  {method:20s}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
                  f"ICIR={arr.mean()/arr.std():.3f}, pos_rate={((arr>0).sum()/len(arr)):.2%}")

    return results


# ============================================================
# 4. Top20信号衰减分析
# ============================================================
def analyze_topk_signal_decay(df, factor_cols, label_col="excess_return_5d", k_values=[20, 50, 100, 200, 500]):
    """分析不同TopK下的信号强度"""
    dates = df["date"].unique().sort()

    # 用IC加权alpha_score
    ic_df = compute_daily_ic(df, factor_cols, label_col)
    ic_summary = summarize_ic(ic_df, factor_cols)
    positive_ic = ic_summary.filter(pl.col("mean_ic") > 0.01)
    ic_weights = dict(zip(positive_ic["factor"].to_list(), positive_ic["mean_ic"].to_list()))

    print("\n=== TopK信号衰减分析 ===")

    for k in k_values:
        win_rates = []
        mean_returns = []

        for date in dates:
            day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
            if day_df.height < 200:
                continue

            # 计算alpha_score
            weighted_ranks = []
            for fc, w in ic_weights.items():
                if fc in day_df.columns:
                    weighted_ranks.append(pl.col(fc).rank().over("date") * w)

            if not weighted_ranks:
                continue

            scored = day_df.with_columns(
                (sum(weighted_ranks)).alias("alpha_score")
            )

            # Top K by alpha_score
            topk = scored.sort("alpha_score", descending=True).head(k)

            # 胜率 = 超额收益>0的比例
            win_rate = (topk[label_col] > 0).sum() / topk.height
            mean_ret = topk[label_col].mean()

            win_rates.append(win_rate)
            mean_returns.append(mean_ret)

        if win_rates:
            wr = np.array(win_rates)
            mr = np.array(mean_returns)
            print(f"  Top{k:4d}: 胜率={wr.mean():.2%}±{wr.std():.2%}, "
                  f"超额均值={mr.mean():.4f}%, 超额>0天数比例={((mr>0).sum()/len(mr)):.2%}")


# ============================================================
# 5. Alpha vs Random严格对比
# ============================================================
def alpha_vs_random(df, factor_cols, label_col="excess_return_5d", n_top=20, n_random_trials=100):
    """Alpha选股 vs 随机选股严格对比"""
    dates = df["date"].unique().sort()

    # IC加权alpha_score
    ic_df = compute_daily_ic(df, factor_cols, label_col)
    ic_summary = summarize_ic(ic_df, factor_cols)
    positive_ic = ic_summary.filter(pl.col("mean_ic") > 0.01)
    ic_weights = dict(zip(positive_ic["factor"].to_list(), positive_ic["mean_ic"].to_list()))

    alpha_returns = []
    random_returns = []

    rng = np.random.default_rng(42)

    for date in dates:
        day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day_df.height < 200:
            continue

        # Alpha score
        weighted_ranks = []
        for fc, w in ic_weights.items():
            if fc in day_df.columns:
                weighted_ranks.append(pl.col(fc).rank().over("date") * w)

        if not weighted_ranks:
            continue

        scored = day_df.with_columns(
            (sum(weighted_ranks)).alias("alpha_score")
        )

        # Alpha Top20
        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_ret = top_alpha[label_col].mean()
        alpha_returns.append(alpha_ret)

        # Random Top20 (多次采样取均值)
        rand_rets = []
        for _ in range(n_random_trials):
            indices = rng.choice(day_df.height, size=min(n_top, day_df.height), replace=False)
            rand_ret = day_df[label_col].to_numpy()[indices].mean()
            rand_rets.append(rand_ret)
        random_returns.append(np.mean(rand_rets))

    alpha_arr = np.array(alpha_returns)
    random_arr = np.array(random_returns)
    diff = alpha_arr - random_arr

    print(f"\n=== Alpha vs Random (Top{n_top}, {len(alpha_returns)}天) ===")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 胜率={((alpha_arr>0).sum()/len(alpha_arr)):.2%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={((random_arr>0).sum()/len(random_arr)):.2%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={((diff>0).sum()/len(diff)):.2%}")

    # 统计显著性
    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr)
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")
    if p_value < 0.05:
        print(f"  结论: Alpha {'显著优于' if diff.mean() > 0 else '显著劣于'} Random (p<0.05)")
    else:
        print(f"  结论: Alpha与Random无显著差异 (p>0.05)")


# ============================================================
# 6. 事件信号预测力分析
# ============================================================
def analyze_event_predictive_power(df, events, label_col="excess_return_5d"):
    """分析临界事件的预测力"""
    if events is None:
        print("\n无事件数据，跳过")
        return

    # 合并事件
    events_renamed = events.rename({"code": "symbol"})
    df_with_events = df.join(events_renamed, on=["date", "symbol"], how="left")

    # 对每种事件类型，计算有事件 vs 无事件的收益差异
    event_types = events["event_name"].unique().to_list()

    print(f"\n=== 事件预测力分析 ({len(event_types)}种事件) ===")
    print(f"{'事件类型':<30s} {'覆盖率':>8s} {'有事件均值':>10s} {'无事件均值':>10s} {'差异':>10s} {'t-stat':>8s}")
    print("-" * 80)

    for evt in sorted(event_types):
        has_event = df_with_events.filter(
            (pl.col("event_name") == evt) & (pl.col("intensity").is_not_null())
        )
        no_event = df_with_events.filter(
            pl.col("event_name").is_null() | (pl.col("event_name") != evt)
        )

        if has_event.height < 50:
            continue

        coverage = has_event.height / df_with_events.height
        mean_with = has_event[label_col].mean()
        mean_without = no_event[label_col].mean()
        diff = mean_with - mean_without

        # t-test
        t_stat = diff / np.sqrt(
            has_event[label_col].var() / has_event.height +
            no_event[label_col].var() / no_event.height
        ) if has_event.height > 1 and no_event.height > 1 else 0

        print(f"  {evt:<28s} {coverage:>7.2%} {mean_with:>9.4f}% {mean_without:>9.4f}% {diff:>9.4f}% {t_stat:>7.2f}")


# ============================================================
# 7. 高IC条件下的选股效果
# ============================================================
def analyze_conditional_alpha(df, factor_cols, label_col="excess_return_5d"):
    """条件Alpha：只在IC强的时候选股"""
    dates = df["date"].unique().sort()

    # 计算每日IC
    ic_df = compute_daily_ic(df, factor_cols, label_col)
    ic_summary = summarize_ic(ic_df, factor_cols)
    positive_ic = ic_summary.filter(pl.col("mean_ic") > 0.01)
    ic_weights = dict(zip(positive_ic["factor"].to_list(), positive_ic["mean_ic"].to_list()))

    # 计算每日alpha_score的IC
    daily_alpha_ic = {}
    for date in dates:
        day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day_df.height < 200:
            continue

        weighted_ranks = []
        for fc, w in ic_weights.items():
            if fc in day_df.columns:
                weighted_ranks.append(pl.col(fc).rank().over("date") * w)

        if not weighted_ranks:
            continue

        scored = day_df.with_columns(
            (sum(weighted_ranks)).alias("alpha_score")
        )
        ic_val = sp_stats.spearmanr(
            scored["alpha_score"].to_numpy(),
            scored[label_col].to_numpy()
        ).statistic
        daily_alpha_ic[date] = ic_val

    # 按IC强度分组
    ic_vals = list(daily_alpha_ic.values())
    ic_median = np.median(ic_vals)

    high_ic_dates = [d for d, ic in daily_alpha_ic.items() if ic > ic_median]
    low_ic_dates = [d for d, ic in daily_alpha_ic.items() if ic <= ic_median]

    print(f"\n=== 条件Alpha分析 ===")
    print(f"  Alpha Score IC: mean={np.mean(ic_vals):.4f}, median={ic_median:.4f}")
    print(f"  高IC天数: {len(high_ic_dates)}, 低IC天数: {len(low_ic_dates)}")

    # 在高IC和低IC日期分别选股
    for label, date_set in [("高IC日", high_ic_dates), ("低IC日", low_ic_dates)]:
        top20_rets = []
        rand_rets = []
        rng = np.random.default_rng(42)

        for date in date_set:
            day_df = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
            if day_df.height < 200:
                continue

            weighted_ranks = []
            for fc, w in ic_weights.items():
                if fc in day_df.columns:
                    weighted_ranks.append(pl.col(fc).rank().over("date") * w)

            if not weighted_ranks:
                continue

            scored = day_df.with_columns(
                (sum(weighted_ranks)).alias("alpha_score")
            )

            top20 = scored.sort("alpha_score", descending=True).head(20)
            top20_rets.append(top20[label_col].mean())

            indices = rng.choice(day_df.height, size=20, replace=False)
            rand_rets.append(day_df[label_col].to_numpy()[indices].mean())

        if top20_rets:
            t_arr = np.array(top20_rets)
            r_arr = np.array(rand_rets)
            diff = t_arr - r_arr
            print(f"  {label}: Alpha均值={t_arr.mean():.4f}%, Random均值={r_arr.mean():.4f}%, "
                  f"差异={diff.mean():.4f}%, Alpha胜率={((diff>0).sum()/len(diff)):.2%}")


# ============================================================
# 主流程
# ============================================================
if __name__ == "__main__":
    print("=" * 80)
    print("Alpha信号深度诊断")
    print("=" * 80)

    # 加载数据
    df = load_cs_and_labels(2024, 2026)
    events = load_critical_events(2024, 2026)

    # 1. 单因子IC
    print("\n" + "=" * 80)
    print("1. 单因子IC分析")
    print("=" * 80)
    ic_df = compute_daily_ic(df, FACTOR_COLS, "excess_return_5d")
    ic_summary = summarize_ic(ic_df, FACTOR_COLS)
    print("\n=== 全部因子IC排名 ===")
    print(ic_summary)

    # 2. Alpha Score IC
    print("\n" + "=" * 80)
    print("2. Alpha Score IC对比")
    print("=" * 80)
    alpha_results = compute_alpha_score_ic(df, FACTOR_COLS, "excess_return_5d")

    # 3. TopK信号衰减
    print("\n" + "=" * 80)
    print("3. TopK信号衰减分析")
    print("=" * 80)
    analyze_topk_signal_decay(df, FACTOR_COLS, "excess_return_5d")

    # 4. Alpha vs Random
    print("\n" + "=" * 80)
    print("4. Alpha vs Random严格对比")
    print("=" * 80)
    alpha_vs_random(df, FACTOR_COLS, "excess_return_5d", n_top=20)

    # 5. 事件预测力
    print("\n" + "=" * 80)
    print("5. 事件预测力分析")
    print("=" * 80)
    analyze_event_predictive_power(df, events, "excess_return_5d")

    # 6. 条件Alpha
    print("\n" + "=" * 80)
    print("6. 条件Alpha分析")
    print("=" * 80)
    analyze_conditional_alpha(df, FACTOR_COLS, "excess_return_5d")

    # 7. 不同标签的IC
    print("\n" + "=" * 80)
    print("7. 不同期限标签的IC对比")
    print("=" * 80)
    for label in ["excess_return_1d", "excess_return_5d", "excess_return_10d", "excess_return_20d"]:
        ic_df_h = compute_daily_ic(df, FACTOR_COLS, label)
        ic_sum_h = summarize_ic(ic_df_h, FACTOR_COLS)
        top3 = ic_sum_h.head(3)
        print(f"\n  {label}:")
        print(f"    Top3因子: {top3['factor'].to_list()}")
        print(f"    Top3 IC:  {[f'{x:.4f}' for x in top3['mean_ic'].to_list()]}")
        print(f"    Top3 ICIR: {[f'{x:.3f}' for x in top3['ic_ir'].to_list()]}")
