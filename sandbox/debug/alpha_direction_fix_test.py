"""
验证：反转因子方向后Alpha能否超越Random？
核心假设：当前系统因子方向全部反了，导致Alpha劣于Random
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

# 从v2诊断得到的IC方向
FACTOR_IC = {
    "mdi": 0.0395, "zl12": -0.0043, "adx": -0.0065, "zl6": -0.0071,
    "jqd": -0.0073, "jsd": -0.0135, "jzd": -0.0178, "zl3": -0.0182,
    "lb": -0.0204, "zl2": -0.0208, "j": -0.0224, "zl1": -0.0226,
    "d": -0.0228, "mb": -0.0240, "k": -0.0244, "ub": -0.0264,
    "macd": -0.0279, "mavol35": -0.0318, "zd": -0.0343, "sd": -0.0366,
    "qd": -0.0377, "rsi1": -0.0439, "cci": -0.0445, "band_width": -0.0464,
    "bb": -0.0468, "mavol5": -0.0497, "dea": -0.0509, "rsi2": -0.0532,
    "vol": -0.0555, "adtm": -0.0568, "dif": -0.0573, "rsi3": -0.0594,
    "pdi": -0.0639,
}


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
    print(f"数据: {df.height} 行, 日期 {df['date'].min()} ~ {df['date'].max()}")
    return df


def safe_spearmanr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 50 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return np.nan
    r, _ = sp_stats.spearmanr(x, y)
    return r if np.isfinite(r) else np.nan


def build_alpha_score(day_df, factor_directions, factor_weights=None):
    """构建alpha_score，factor_directions控制方向"""
    rank_exprs = []
    for fc in FACTOR_COLS:
        if fc not in day_df.columns:
            continue
        direction = factor_directions.get(fc, 1)
        weight = factor_weights.get(fc, 1.0) if factor_weights else abs(FACTOR_IC.get(fc, 0))

        if direction > 0:
            rank_exprs.append(pl.col(fc).rank() * weight)
        else:
            # 反向：rank越小越好 → 用 (N - rank) 或 (1 - rank_pct)
            rank_exprs.append(pl.col(fc).rank(descending=True) * weight)

    if not rank_exprs:
        return None

    return day_df.with_columns(
        (sum(rank_exprs)).alias("alpha_score")
    )


def test_strategy(df, strategy_name, factor_directions, factor_weights=None,
                  label_col="excess_return_5d", n_top=20):
    """测试一种选股策略"""
    dates = sorted(df["date"].unique().to_list())
    rng = np.random.default_rng(42)

    alpha_rets = []
    random_rets = []
    alpha_ics = []

    for date in dates:
        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue

        scored = build_alpha_score(day, factor_directions, factor_weights)
        if scored is None:
            continue

        # Alpha Top N
        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_ret = top_alpha[label_col].mean()
        alpha_rets.append(alpha_ret)

        # Alpha Score IC
        ic = safe_spearmanr(scored["alpha_score"].to_numpy(), scored[label_col].to_numpy())
        if np.isfinite(ic):
            alpha_ics.append(ic)

        # Random Top N
        rand_samples = []
        for _ in range(100):
            indices = rng.choice(day.height, size=n_top, replace=False)
            rand_samples.append(day[label_col].to_numpy()[indices].mean())
        random_rets.append(np.mean(rand_samples))

    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr
    ics = np.array(alpha_ics)

    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr) if len(alpha_arr) > 2 else (0, 1)

    print(f"\n=== {strategy_name} (Top{n_top}, {len(alpha_rets)}天) ===")
    print(f"  Alpha Score IC: mean={ics.mean():.4f}, ICIR={ics.mean()/ics.std():.3f}" if len(ics) > 0 else "  Alpha Score IC: N/A")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 胜率={np.mean(alpha_arr>0):.1%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")

    return alpha_arr, random_arr


def test_topk_variants(df, factor_directions, factor_weights, label_col="excess_return_5d"):
    """测试不同TopK的效果"""
    dates = sorted(df["date"].unique().to_list())
    rng = np.random.default_rng(42)

    print(f"\n=== 不同TopK效果 (IC方向校正后) ===")
    for k in [10, 20, 50, 100, 200]:
        a_rets = []
        r_rets = []
        for date in dates:
            day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
            if day.height < 200:
                continue
            scored = build_alpha_score(day, factor_directions, factor_weights)
            if scored is None:
                continue
            top = scored.sort("alpha_score", descending=True).head(k)
            a_rets.append(top[label_col].mean())
            indices = rng.choice(day.height, size=min(k, day.height), replace=False)
            r_rets.append(day[label_col].to_numpy()[indices].mean())

        a = np.array(a_rets)
        r = np.array(r_rets)
        d = a - r
        t, p = sp_stats.ttest_rel(a, r) if len(a) > 2 else (0, 1)
        print(f"  Top{k:4d}: Alpha={a.mean():.4f}%, Random={r.mean():.4f}%, "
              f"差={d.mean():.4f}%, Alpha胜={np.mean(d>0):.1%}, t={t:.2f}, p={p:.3f}")


def test_ic_adaptive_direction(df, label_col="excess_return_5d", n_top=20, lookback=20):
    """IC自适应方向：用过去N天的IC方向决定当天的因子方向"""
    dates = sorted(df["date"].unique().to_list())
    rng = np.random.default_rng(42)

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

    # 用滚动IC方向
    sorted_dates = sorted(daily_factor_ic.keys())
    alpha_rets = []
    random_rets = []

    for i, date in enumerate(sorted_dates):
        if i < lookback:
            continue

        # 计算过去lookback天的IC方向
        past_dates = sorted_dates[max(0, i-lookback):i]
        rolling_directions = {}
        rolling_weights = {}
        for fc in FACTOR_COLS:
            past_ics = [daily_factor_ic[d].get(fc, np.nan) for d in past_dates]
            past_ics = [x for x in past_ics if np.isfinite(x)]
            if len(past_ics) < 5:
                continue
            mean_ic = np.mean(past_ics)
            rolling_directions[fc] = 1 if mean_ic > 0 else -1
            rolling_weights[fc] = abs(mean_ic)

        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 200:
            continue

        scored = build_alpha_score(day, rolling_directions, rolling_weights)
        if scored is None:
            continue

        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_ret = top_alpha[label_col].mean()
        alpha_rets.append(alpha_ret)

        rand_samples = []
        for _ in range(100):
            indices = rng.choice(day.height, size=n_top, replace=False)
            rand_samples.append(day[label_col].to_numpy()[indices].mean())
        random_rets.append(np.mean(rand_samples))

    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr

    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr) if len(alpha_arr) > 2 else (0, 1)

    print(f"\n=== IC自适应方向 (lookback={lookback}, Top{n_top}, {len(alpha_rets)}天) ===")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 胜率={np.mean(alpha_arr>0):.1%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")


if __name__ == "__main__":
    print("=" * 80)
    print("反转因子方向验证实验")
    print("=" * 80)

    df = load_data()

    # 策略1：原始方向（当前系统使用的）
    original_directions = {fc: 1 for fc in FACTOR_COLS}  # 全部正向
    test_strategy(df, "策略1: 原始方向(全部正向)", original_directions)

    # 策略2：IC方向校正（根据IC符号反转）
    ic_directions = {fc: 1 if FACTOR_IC[fc] > 0 else -1 for fc in FACTOR_COLS}
    test_strategy(df, "策略2: IC方向校正", ic_directions)

    # 策略3：IC方向校正 + IC加权
    ic_weights = {fc: abs(FACTOR_IC[fc]) for fc in FACTOR_COLS}
    test_strategy(df, "策略3: IC方向校正 + IC绝对值加权", ic_directions, ic_weights)

    # 策略4：只用显著因子（|IC|>0.03且t>3）
    significant_factors = {fc: 1 if FACTOR_IC[fc] > 0 else -1
                          for fc, ic in FACTOR_IC.items() if abs(ic) > 0.03}
    significant_weights = {fc: abs(FACTOR_IC[fc])
                          for fc, ic in FACTOR_IC.items() if abs(ic) > 0.03}
    print(f"\n显著因子数 (|IC|>0.03): {len(significant_factors)}")
    test_strategy(df, "策略4: 只用显著因子", significant_factors, significant_weights)

    # 策略5：只用最强因子mdi
    mdi_only_dir = {"mdi": 1}
    mdi_only_w = {"mdi": 0.0395}
    test_strategy(df, "策略5: 只用mdi", mdi_only_dir, mdi_only_w)

    # TopK变体
    print("\n" + "=" * 80)
    print("IC方向校正后不同TopK效果")
    print("=" * 80)
    test_topk_variants(df, ic_directions, ic_weights)

    # IC自适应方向
    print("\n" + "=" * 80)
    print("IC自适应方向实验")
    print("=" * 80)
    test_ic_adaptive_direction(df, lookback=20)

    # 不同标签
    print("\n" + "=" * 80)
    print("不同标签下的IC方向校正效果")
    print("=" * 80)
    for label in ["excess_return_1d", "excess_return_5d", "excess_return_10d", "excess_return_20d"]:
        print(f"\n--- {label} ---")
        # 先计算该标签下的IC
        dates = sorted(df["date"].unique().to_list())[:100]  # 采样100天
        factor_ics = {}
        for fc in FACTOR_COLS:
            ics = []
            for date in dates:
                day = df.filter(pl.col("date") == date).drop_nulls(subset=[label])
                if day.height < 200 or fc not in day.columns:
                    continue
                sub = day.select([fc, label]).drop_nulls()
                if sub.height < 50:
                    continue
                ic = safe_spearmanr(sub[fc].to_numpy(), sub[label].to_numpy())
                if np.isfinite(ic):
                    ics.append(ic)
            if ics:
                factor_ics[fc] = np.mean(ics)

        directions = {fc: 1 if ic > 0 else -1 for fc, ic in factor_ics.items()}
        weights = {fc: abs(ic) for fc, ic in factor_ics.items()}
        test_strategy(df, f"IC校正({label})", directions, weights, label)
