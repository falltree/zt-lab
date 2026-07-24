"""
Alpha信号深度诊断 v2 - 修复NaN问题
核心问题：为什么Alpha打不过随机？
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
    """加载CS因子 + Labels"""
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
    """安全的Spearman相关系数，处理NaN和常数列"""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 50:
        return np.nan
    if np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return np.nan
    r, p = sp_stats.spearmanr(x, y)
    return r if np.isfinite(r) else np.nan


def compute_all_factor_ic(df, label_col="excess_return_5d"):
    """计算每个因子每天的IC"""
    dates = sorted(df["date"].unique().to_list())
    print(f"计算{len(FACTOR_COLS)}个因子在{len(dates)}天的IC...")

    # 转为字典加速
    date_data = {}
    for date in dates:
        day = df.filter(pl.col("date") == date).drop_nulls(subset=[label_col])
        if day.height < 100:
            continue
        date_data[date] = day

    ic_results = {}
    for fc in FACTOR_COLS:
        ics = []
        for date, day in date_data.items():
            if fc not in day.columns:
                continue
            sub = day.select([fc, label_col]).drop_nulls()
            if sub.height < 50:
                continue
            ic = safe_spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy())
            if np.isfinite(ic):
                ics.append(ic)
        if ics:
            ic_results[fc] = np.array(ics)

    # 打印结果
    print(f"\n{'因子':<12s} {'均值IC':>8s} {'标准差':>8s} {'ICIR':>8s} {'正IC率':>8s} {'t值':>8s} {'天数':>6s}")
    print("-" * 65)

    sorted_factors = sorted(ic_results.items(), key=lambda x: np.nanmean(x[1]), reverse=True)
    factor_ic_summary = {}
    for fc, ics in sorted_factors:
        mean_ic = np.nanmean(ics)
        std_ic = np.nanstd(ics)
        icir = mean_ic / std_ic if std_ic > 0 else 0
        pos_rate = np.mean(ics > 0)
        t_stat = mean_ic / (std_ic / np.sqrt(len(ics))) if std_ic > 0 else 0
        print(f"  {fc:<10s} {mean_ic:>8.4f} {std_ic:>8.4f} {icir:>8.3f} {pos_rate:>7.1%} {t_stat:>8.2f} {len(ics):>6d}")
        factor_ic_summary[fc] = {"mean": mean_ic, "std": std_ic, "icir": icir, "pos_rate": pos_rate, "t": t_stat}

    return factor_ic_summary, date_data


def analyze_alpha_vs_random(date_data, factor_ic_summary, label_col="excess_return_5d", n_top=20):
    """Alpha vs Random严格对比"""
    # 只用正IC且显著的因子
    good_factors = {fc: info for fc, info in factor_ic_summary.items()
                    if info["mean"] > 0.01 and info["t"] > 2.0}
    print(f"\n有效正IC因子 (IC>0.01, t>2.0): {list(good_factors.keys())}")

    if not good_factors:
        print("没有有效正IC因子！尝试放宽条件...")
        good_factors = {fc: info for fc, info in factor_ic_summary.items()
                        if info["mean"] > 0.005}
        print(f"放宽后有效因子: {list(good_factors.keys())}")

    # 构建IC加权alpha_score
    ic_weights = {fc: info["mean"] for fc, info in good_factors.items()}

    alpha_rets = []
    random_rets = []
    rng = np.random.default_rng(42)

    for date, day in date_data.items():
        if day.height < 200:
            continue

        # 计算alpha_score
        rank_exprs = []
        for fc, w in ic_weights.items():
            if fc in day.columns:
                rank_exprs.append(pl.col(fc).rank() * w)

        if not rank_exprs:
            continue

        scored = day.with_columns(
            (sum(rank_exprs)).alias("alpha_score")
        )

        # Alpha Top N
        top_alpha = scored.sort("alpha_score", descending=True).head(n_top)
        alpha_ret = top_alpha[label_col].mean()
        alpha_rets.append(alpha_ret)

        # Random Top N (100次采样)
        rand_samples = []
        for _ in range(100):
            indices = rng.choice(day.height, size=n_top, replace=False)
            rand_ret = day[label_col].to_numpy()[indices].mean()
            rand_samples.append(rand_ret)
        random_rets.append(np.mean(rand_samples))

    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr

    print(f"\n=== Alpha vs Random (Top{n_top}, {len(alpha_rets)}天) ===")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 中位数={np.median(alpha_arr):.4f}%")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 中位数={np.median(random_arr):.4f}%")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜率={np.mean(diff>0):.1%}")

    t_stat, p_value = sp_stats.ttest_rel(alpha_arr, random_arr)
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")

    # 按不同TopK分析
    print(f"\n=== 不同TopK的Alpha vs Random ===")
    for k in [10, 20, 50, 100, 200, 500]:
        a_rets = []
        r_rets = []
        for date, day in date_data.items():
            if day.height < 200:
                continue
            rank_exprs = []
            for fc, w in ic_weights.items():
                if fc in day.columns:
                    rank_exprs.append(pl.col(fc).rank() * w)
            if not rank_exprs:
                continue
            scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))
            top = scored.sort("alpha_score", descending=True).head(k)
            a_rets.append(top[label_col].mean())
            indices = rng.choice(day.height, size=min(k, day.height), replace=False)
            r_rets.append(day[label_col].to_numpy()[indices].mean())

        a = np.array(a_rets)
        r = np.array(r_rets)
        d = a - r
        t, p = sp_stats.ttest_rel(a, r)
        print(f"  Top{k:4d}: Alpha={a.mean():.4f}%, Random={r.mean():.4f}%, "
              f"差={d.mean():.4f}%, Alpha胜={np.mean(d>0):.1%}, t={t:.2f}, p={p:.3f}")


def analyze_signal_at_topk(date_data, factor_ic_summary, label_col="excess_return_5d"):
    """分析信号在TopK层面的衰减"""
    good_factors = {fc: info for fc, info in factor_ic_summary.items()
                    if info["mean"] > 0.01 and info["t"] > 2.0}
    ic_weights = {fc: info["mean"] for fc, info in good_factors.items()}

    print(f"\n=== TopK层面的信号强度 ===")

    for k in [20, 50, 100, 200, 500]:
        win_rates = []
        mean_rets = []
        excess_positive = []

        for date, day in date_data.items():
            if day.height < 200:
                continue

            rank_exprs = []
            for fc, w in ic_weights.items():
                if fc in day.columns:
                    rank_exprs.append(pl.col(fc).rank() * w)
            if not rank_exprs:
                continue

            scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))
            topk = scored.sort("alpha_score", descending=True).head(k)

            rets = topk[label_col].to_numpy()
            win_rates.append(np.mean(rets > 0))
            mean_rets.append(np.mean(rets))
            excess_positive.append(np.mean(rets) > 0)

        wr = np.array(win_rates)
        mr = np.array(mean_rets)
        print(f"  Top{k:4d}: 胜率={wr.mean():.2%}±{wr.std():.2%}, "
              f"超额均值={mr.mean():.4f}%, 正收益天数={np.mean(excess_positive):.1%}")


def analyze_factor_direction_stability(date_data, factor_ic_summary, label_col="excess_return_5d"):
    """分析因子IC方向稳定性 - 核心问题诊断"""
    print(f"\n=== 因子IC方向稳定性分析 ===")

    # 选几个代表性因子
    test_factors = [fc for fc, info in factor_ic_summary.items()
                    if abs(info["mean"]) > 0.02]

    for fc in test_factors:
        # 计算滚动IC
        dates_sorted = sorted(date_data.keys())
        rolling_ics = []
        for date in dates_sorted:
            day = date_data[date]
            if fc not in day.columns:
                continue
            sub = day.select([fc, label_col]).drop_nulls()
            if sub.height < 50:
                continue
            ic = safe_spearmanr(sub[fc].to_numpy(), sub[label_col].to_numpy())
            if np.isfinite(ic):
                rolling_ics.append((date, ic))

        if len(rolling_ics) < 50:
            continue

        ics = np.array([x[1] for x in rolling_ics])
        # IC翻转率：相邻两天IC符号不同的比例
        flips = np.mean(np.diff(np.sign(ics)) != 0)
        # IC在正负之间的分布
        pos_pct = np.mean(ics > 0)
        neg_pct = np.mean(ics < 0)
        # IC的绝对值分布
        abs_ic_mean = np.mean(np.abs(ics))

        info = factor_ic_summary[fc]
        print(f"  {fc:<12s}: 均值IC={info['mean']:+.4f}, 翻转率={flips:.1%}, "
              f"正IC天={pos_pct:.1%}, 负IC天={neg_pct:.1%}, |IC|均值={abs_ic_mean:.4f}")


def analyze_why_random_wins(date_data, factor_ic_summary, label_col="excess_return_5d"):
    """分析为什么Random比Alpha好 - 核心诊断"""
    print(f"\n=== 为什么Random比Alpha好？===")

    good_factors = {fc: info for fc, info in factor_ic_summary.items()
                    if info["mean"] > 0.01 and info["t"] > 2.0}
    ic_weights = {fc: info["mean"] for fc, info in good_factors.items()}

    # 分析Alpha选的股票特征
    alpha_volatilities = []
    random_volatilities = []
    alpha_bandwidths = []
    random_bandwidths = []

    for date, day in list(date_data.items())[:100]:  # 采样100天
        if day.height < 200:
            continue

        rank_exprs = []
        for fc, w in ic_weights.items():
            if fc in day.columns:
                rank_exprs.append(pl.col(fc).rank() * w)
        if not rank_exprs:
            continue

        scored = day.with_columns((sum(rank_exprs)).alias("alpha_score"))

        # Alpha Top20
        top_alpha = scored.sort("alpha_score", descending=True).head(20)

        # Random Top20
        rng = np.random.default_rng(42)
        indices = rng.choice(day.height, size=20, replace=False)
        top_random = day.with_row_index().filter(pl.col("index").is_in(indices.tolist())).drop("index")

        # 比较特征
        if "band_width" in top_alpha.columns and "band_width" in top_random.columns:
            alpha_bandwidths.append(top_alpha["band_width"].mean())
            random_bandwidths.append(top_random["band_width"].mean())

        if "vol" in top_alpha.columns and "vol" in top_random.columns:
            alpha_volatilities.append(top_alpha["vol"].mean())
            random_volatilities.append(top_random["vol"].mean())

    if alpha_bandwidths:
        print(f"  Alpha选股 band_width均值: {np.mean(alpha_bandwidths):.4f}")
        print(f"  Random选股 band_width均值: {np.mean(random_bandwidths):.4f}")
        print(f"  → Alpha偏向{'高' if np.mean(alpha_bandwidths) > np.mean(random_bandwidths) else '低'}波动股票")

    if alpha_volatilities:
        print(f"  Alpha选股 vol均值: {np.mean(alpha_volatilities):.4f}")
        print(f"  Random选股 vol均值: {np.mean(random_volatilities):.4f}")

    # 分析：高波动股票的收益分布
    print(f"\n  高/低波动股票的收益分布:")
    for date, day in list(date_data.items())[:50]:
        if "band_width" not in day.columns:
            continue
        bw_median = day["band_width"].median()
        high_bw = day.filter(pl.col("band_width") > bw_median)
        low_bw = day.filter(pl.col("band_width") <= bw_median)
        if high_bw.height > 50 and low_bw.height > 50:
            high_ret = high_bw[label_col].mean()
            low_ret = low_bw[label_col].mean()
            # 只打印汇总
            break

    # 全量统计
    all_high_rets = []
    all_low_rets = []
    for date, day in date_data.items():
        if "band_width" not in day.columns:
            continue
        bw_median = day["band_width"].median()
        high_bw = day.filter(pl.col("band_width") > bw_median)
        low_bw = day.filter(pl.col("band_width") <= bw_median)
        if high_bw.height > 50 and low_bw.height > 50:
            all_high_rets.append((high_bw[label_col] > 0).mean())
            all_low_rets.append((low_bw[label_col] > 0).mean())

    if all_high_rets:
        print(f"  高band_width组: 胜率={np.mean(all_high_rets):.2%}")
        print(f"  低band_width组: 胜率={np.mean(all_low_rets):.2%}")
        print(f"  → 高波动股票胜率{'更高' if np.mean(all_high_rets) > np.mean(all_low_rets) else '更低'}，"
              f"但均值收益可能{'更高' if np.mean(all_high_rets) > np.mean(all_low_rets) else '更低'}")


def analyze_different_labels(date_data, factor_ic_summary):
    """不同期限标签的IC对比"""
    print(f"\n=== 不同期限标签的因子IC ===")

    labels = ["excess_return_1d", "excess_return_5d", "excess_return_10d", "excess_return_20d"]

    for label in labels:
        # 只取前50天做快速分析
        sample_dates = list(date_data.keys())[:50]
        factor_ics = {}
        for fc in FACTOR_COLS:
            ics = []
            for date in sample_dates:
                day = date_data[date]
                if fc not in day.columns or label not in day.columns:
                    continue
                sub = day.select([fc, label]).drop_nulls()
                if sub.height < 50:
                    continue
                ic = safe_spearmanr(sub[fc].to_numpy(), sub[label].to_numpy())
                if np.isfinite(ic):
                    ics.append(ic)
            if ics:
                factor_ics[fc] = np.mean(ics)

        # 找最强因子
        if factor_ics:
            best = max(factor_ics.items(), key=lambda x: abs(x[1]))
            n_positive = sum(1 for v in factor_ics.values() if v > 0.01)
            print(f"  {label}: 最强因子={best[0]}(IC={best[1]:.4f}), 正IC因子数={n_positive}/{len(factor_ics)}")


if __name__ == "__main__":
    print("=" * 80)
    print("Alpha信号深度诊断 v2")
    print("=" * 80)

    df = load_data()

    # 1. 全量因子IC
    print("\n" + "=" * 80)
    print("1. 全量因子IC (2024-2026, excess_return_5d)")
    print("=" * 80)
    factor_ic_summary, date_data = compute_all_factor_ic(df, "excess_return_5d")

    # 2. 信号在TopK层面的衰减
    print("\n" + "=" * 80)
    print("2. TopK信号衰减")
    print("=" * 80)
    analyze_signal_at_topk(date_data, factor_ic_summary, "excess_return_5d")

    # 3. Alpha vs Random
    print("\n" + "=" * 80)
    print("3. Alpha vs Random严格对比")
    print("=" * 80)
    analyze_alpha_vs_random(date_data, factor_ic_summary, "excess_return_5d")

    # 4. 因子IC方向稳定性
    print("\n" + "=" * 80)
    print("4. 因子IC方向稳定性")
    print("=" * 80)
    analyze_factor_direction_stability(date_data, factor_ic_summary, "excess_return_5d")

    # 5. 为什么Random比Alpha好
    print("\n" + "=" * 80)
    print("5. 为什么Random比Alpha好")
    print("=" * 80)
    analyze_why_random_wins(date_data, factor_ic_summary, "excess_return_5d")

    # 6. 不同期限标签
    print("\n" + "=" * 80)
    print("6. 不同期限标签的IC")
    print("=" * 80)
    analyze_different_labels(date_data, factor_ic_summary)
