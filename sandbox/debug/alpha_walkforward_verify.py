"""
深度验证：IC自适应方向 + meta因子 + walk-forward测试
"""
import polars as pl
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats
import warnings
warnings.filterwarnings("ignore")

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


def load_data():
    cs_frames = []
    label_frames = []
    for year in range(2024, 2027):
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
    df = cs_df.join(labels_df, on=["date", "symbol"], how="inner")
    return df


def load_meta_data():
    """加载meta因子数据"""
    meta_frames = []
    meta_dir = Path("storage/meta")
    for f in meta_dir.glob("*.parquet"):
        df = pl.read_parquet(str(f))
        meta_frames.append(df)
    if not meta_frames:
        return None
    return pl.concat(meta_frames, how="diagonal_relaxed")


def safe_spearmanr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 50 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return np.nan
    r, _ = sp_stats.spearmanr(x, y)
    return r if np.isfinite(r) else np.nan


def walkforward_ic_adaptive(df, label_col="excess_return_5d", n_top=20,
                             lookback=20, train_start="2024-01-01",
                             test_start="2025-01-01"):
    """Walk-forward测试：用训练期IC方向预测测试期收益"""
    dates = sorted(df["date"].unique().to_list())

    # 预计算每日因子IC
    print("预计算每日因子IC...")
    daily_factor_ic = {}
    for date in dates:
        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue
        factor_ics = {}
        for fc in FACTOR_COLS:
            if fc not in day.columns:
                continue
            sub = day.select([fc, label_col]).drop_nulls()
            if sub.height < 50:
                continue
            ic = safe_spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy())
            if np.isfinite(ic):
                factor_ics[fc] = ic
        daily_factor_ic[date] = factor_ics

    sorted_dates = sorted(daily_factor_ic.keys())

    # Walk-forward: 只在test_start之后评估
    from datetime import date as date_type
    test_start_dt = date_type(2025, 1, 1)
    test_dates = [d for d in sorted_dates if d >= test_start_dt]
    print(f"训练期: {train_start} ~ {test_start}")
    print(f"测试期: {test_start} ~ {sorted_dates[-1]} ({len(test_dates)}天)")

    rng = np.random.default_rng(42)
    alpha_rets = []
    random_rets = []
    fixed_dir_rets = []  # 固定IC方向（用全量数据IC）
    alpha_ics = []

    # 全量IC方向（有look-ahead bias，作为上界）
    all_factor_ic = {}
    for fc in FACTOR_COLS:
        ics = [daily_factor_ic[d].get(fc, np.nan) for d in sorted_dates]
        ics = [x for x in ics if np.isfinite(x)]
        if ics:
            all_factor_ic[fc] = np.mean(ics)

    for i, date in enumerate(sorted_dates):
        if date < test_start_dt:
            continue

        idx = sorted_dates.index(date)
        if idx < lookback:
            continue

        # 自适应方向：用过去lookback天的IC
        past_dates = sorted_dates[max(0, idx-lookback):idx]
        adaptive_dirs = {}
        adaptive_weights = {}
        for fc in FACTOR_COLS:
            past_ics = [daily_factor_ic[d].get(fc, np.nan) for d in past_dates]
            past_ics = [x for x in past_ics if np.isfinite(x)]
            if len(past_ics) < 5:
                continue
            mean_ic = np.mean(past_ics)
            adaptive_dirs[fc] = 1 if mean_ic > 0 else -1
            adaptive_weights[fc] = abs(mean_ic)

        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue

        # 自适应Alpha
        rank_exprs = []
        for fc, direction in adaptive_dirs.items():
            if fc not in day.columns:
                continue
            w = adaptive_weights[fc]
            if direction > 0:
                rank_exprs.append(pl.col(fc).rank() * w)
            else:
                rank_exprs.append(pl.col(fc).rank(descending=True) * w)

        if not rank_exprs:
            continue

        scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))
        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_ret = top_alpha[label_col].mean()
        alpha_rets.append(alpha_ret)

        # Alpha IC
        ic = safe_spearmanr(scored["alpha_score"].to_numpy(), scored[label_col].to_numpy())
        if np.isfinite(ic):
            alpha_ics.append(ic)

        # Random
        indices = rng.choice(day.height, size=n_top, replace=False)
        random_rets.append(day[label_col].to_numpy()[indices].mean())

    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr
    ics = np.array(alpha_ics)

    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr) if len(alpha_arr) > 2 else (0, 1)

    print(f"\n=== Walk-Forward IC自适应方向 (lookback={lookback}, Top{n_top}) ===")
    print(f"  测试期: {test_dates[0]} ~ {test_dates[-1]} ({len(alpha_rets)}天)")
    print(f"  Alpha Score IC: mean={ics.mean():.4f}, ICIR={ics.mean()/ics.std():.3f}")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 中位数={np.median(alpha_arr):.4f}%, 胜率={np.mean(alpha_arr>0):.1%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")

    # 月度分析
    print(f"\n  月度表现:")
    monthly_data = {}
    for i, date in enumerate(test_dates[lookback:lookback+len(alpha_rets)]):
        month = str(date)[:7]
        if month not in monthly_data:
            monthly_data[month] = {"alpha": [], "random": []}
        if i < len(alpha_rets):
            monthly_data[month]["alpha"].append(alpha_rets[i])
            monthly_data[month]["random"].append(random_rets[i])

    for month, data in sorted(monthly_data.items()):
        a = np.array(data["alpha"])
        r = np.array(data["random"])
        d = a - r
        print(f"    {month}: Alpha={a.mean():.4f}%, Random={r.mean():.4f}%, 差={d.mean():.4f}%, Alpha胜={np.mean(d>0):.1%}")

    return alpha_arr, random_arr


def test_meta_factors(df, label_col="excess_return_5d"):
    """测试meta因子（size/valuation/quality/sector）的IC"""
    # 检查哪些meta因子可用
    meta_cols = [c for c in df.columns if c.endswith("_rank") or c.endswith("_strength") or c.endswith("_heat")]
    print(f"\n可用meta因子: {meta_cols}")

    if not meta_cols:
        # 尝试从meta文件加载
        print("CS数据中无meta因子，尝试从meta文件加载...")
        try:
            size_df = pl.read_parquet("storage/meta/size_classification.parquet")
            print(f"  size_classification: {size_df.columns}")
        except:
            print("  无法加载meta数据")
        return

    # 计算meta因子IC
    dates = sorted(df["date"].unique().to_list())[:100]
    for mc in meta_cols:
        ics = []
        for date in dates:
            day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col, mc])
            if day.height < 100:
                continue
            ic = safe_spearmanr(day[mc].to_numpy(), day[label_col].to_numpy())
            if np.isfinite(ic):
                ics.append(ic)
        if ics:
            print(f"  {mc}: IC={np.mean(ics):.4f}, ICIR={np.mean(ics)/np.std(ics):.3f}, "
                  f"正IC率={np.mean(np.array(ics)>0):.1%}")


def test_combined_technical_meta(df, label_col="excess_return_5d", n_top=20, lookback=20):
    """测试技术因子 + meta因子组合"""
    meta_cols = [c for c in df.columns if c.endswith("_rank") or c.endswith("_strength") or c.endswith("_heat")]
    all_factors = FACTOR_COLS + meta_cols

    if not meta_cols:
        print("无meta因子，跳过组合测试")
        return

    dates = sorted(df["date"].unique().to_list())

    # 预计算每日因子IC
    print("预计算每日因子IC (技术+meta)...")
    daily_factor_ic = {}
    for date in dates:
        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue
        factor_ics = {}
        for fc in all_factors:
            if fc not in day.columns:
                continue
            sub = day.select([fc, label_col]).drop_nulls()
            if sub.height < 50:
                continue
            ic = safe_spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy())
            if np.isfinite(ic):
                factor_ics[fc] = ic
        daily_factor_ic[date] = factor_ics

    sorted_dates = sorted(daily_factor_ic.keys())
    from datetime import date as date_type
    test_start_dt = date_type(2025, 1, 1)
    rng = np.random.default_rng(42)

    alpha_rets = []
    random_rets = []

    for i, date in enumerate(sorted_dates):
        if date < test_start_dt:
            continue
        idx = sorted_dates.index(date)
        if idx < lookback:
            continue

        past_dates = sorted_dates[max(0, idx-lookback):idx]
        adaptive_dirs = {}
        adaptive_weights = {}
        for fc in all_factors:
            past_ics = [daily_factor_ic[d].get(fc, np.nan) for d in past_dates]
            past_ics = [x for x in past_ics if np.isfinite(x)]
            if len(past_ics) < 5:
                continue
            mean_ic = np.mean(past_ics)
            adaptive_dirs[fc] = 1 if mean_ic > 0 else -1
            adaptive_weights[fc] = abs(mean_ic)

        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue

        rank_exprs = []
        for fc, direction in adaptive_dirs.items():
            if fc not in day.columns:
                continue
            w = adaptive_weights[fc]
            if direction > 0:
                rank_exprs.append(pl.col(fc).rank() * w)
            else:
                rank_exprs.append(pl.col(fc).rank(descending=True) * w)

        if not rank_exprs:
            continue

        scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))
        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_rets.append(top_alpha[label_col].mean())

        indices = rng.choice(day.height, size=n_top, replace=False)
        random_rets.append(day[label_col].to_numpy()[indices].mean())

    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr

    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr) if len(alpha_arr) > 2 else (0, 1)

    print(f"\n=== 技术因子+Meta因子 IC自适应 (Top{n_top}) ===")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 胜率={np.mean(alpha_arr>0):.1%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")


def test_different_lookback(df, label_col="excess_return_5d", n_top=20):
    """测试不同lookback窗口"""
    dates = sorted(df["date"].unique().to_list())

    # 预计算每日因子IC
    print("预计算每日因子IC...")
    daily_factor_ic = {}
    for date in dates:
        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue
        factor_ics = {}
        for fc in FACTOR_COLS:
            if fc not in day.columns:
                continue
            sub = day.select([fc, label_col]).drop_nulls()
            if sub.height < 50:
                continue
            ic = safe_spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy())
            if np.isfinite(ic):
                factor_ics[fc] = ic
        daily_factor_ic[date] = factor_ics

    sorted_dates = sorted(daily_factor_ic.keys())
    from datetime import date as date_type
    test_start_dt = date_type(2025, 1, 1)
    rng = np.random.default_rng(42)

    print(f"\n=== 不同lookback窗口效果 ===")
    print(f"{'lookback':>10s} {'Alpha均值':>10s} {'Random均值':>10s} {'差异':>10s} {'Alpha胜':>8s} {'t值':>8s} {'p值':>8s}")

    for lookback in [5, 10, 20, 40, 60]:
        alpha_rets = []
        random_rets = []

        for i, date in enumerate(sorted_dates):
            if date < test_start_dt:
                continue
            idx = sorted_dates.index(date)
            if idx < lookback:
                continue

            past_dates = sorted_dates[max(0, idx-lookback):idx]
            adaptive_dirs = {}
            adaptive_weights = {}
            for fc in FACTOR_COLS:
                past_ics = [daily_factor_ic[d].get(fc, np.nan) for d in past_dates]
                past_ics = [x for x in past_ics if np.isfinite(x)]
                if len(past_ics) < 3:
                    continue
                mean_ic = np.mean(past_ics)
                adaptive_dirs[fc] = 1 if mean_ic > 0 else -1
                adaptive_weights[fc] = abs(mean_ic)

            day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
            if day.height < 200:
                continue

            rank_exprs = []
            for fc, direction in adaptive_dirs.items():
                if fc not in day.columns:
                    continue
                w = adaptive_weights[fc]
                if direction > 0:
                    rank_exprs.append(pl.col(fc).rank() * w)
                else:
                    rank_exprs.append(pl.col(fc).rank(descending=True) * w)

            if not rank_exprs:
                continue

            scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))
            top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
            alpha_rets.append(top_alpha[label_col].mean())

            indices = rng.choice(day.height, size=n_top, replace=False)
            random_rets.append(day[label_col].to_numpy()[indices].mean())

        alpha_arr = np.array(alpha_rets)
        random_arr = np.array(random_rets)
        diff = alpha_arr - random_arr

        t, p = sp_stats.ttest_rel(alpha_arr, random_arr) if len(alpha_arr) > 2 else (0, 1)
        print(f"  {lookback:>8d} {alpha_arr.mean():>9.4f}% {random_arr.mean():>9.4f}% {diff.mean():>9.4f}% {np.mean(diff>0):>7.1%} {t:>7.2f} {p:>7.4f}")


if __name__ == "__main__":
    print("=" * 80)
    print("IC自适应方向深度验证")
    print("=" * 80)

    df = load_data()
    print(f"数据: {df.height} 行, 日期 {df['date'].min()} ~ {df['date'].max()}")

    # 1. Walk-forward测试
    print("\n" + "=" * 80)
    print("1. Walk-Forward IC自适应方向 (2025-2026 OOS)")
    print("=" * 80)
    walkforward_ic_adaptive(df, lookback=20, test_start="2025-01-01")

    # 2. Meta因子IC
    print("\n" + "=" * 80)
    print("2. Meta因子IC分析")
    print("=" * 80)
    test_meta_factors(df)

    # 3. 不同lookback窗口
    print("\n" + "=" * 80)
    print("3. 不同lookback窗口效果")
    print("=" * 80)
    test_different_lookback(df)

    # 4. 技术+Meta组合
    print("\n" + "=" * 80)
    print("4. 技术因子+Meta因子组合")
    print("=" * 80)
    test_combined_technical_meta(df)
