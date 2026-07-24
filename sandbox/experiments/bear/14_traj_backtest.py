"""阶段14: 轨迹物种 T+2/T+3/T+4 回测

对 traj_top20_bear_2018/2022/2023.parquet 计算 T+2/T+3/T+4/T+5 收益率,
对比 bear_predefined (预定义事件) 和 v4/v8/vanguard.

核心对比: traj (轨迹事件) vs predefined (预定义事件) 在 T+2/T+3/T+4 的差异.

收益率 = (T+N收盘 - T收盘) / T收盘 * 100%
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"

HOLD_DAYS = [2, 3, 4, 5]

BEAR_SEGS = [
    ("bear_2018", date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", date(2023, 1, 1), date(2023, 12, 31)),
]


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_top20(prefix: str, seg_id: str) -> pl.DataFrame:
    path = BEAR_DIR / f"{prefix}_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path))


def load_baseline_top20(version: str, seg_start: date, seg_end: date) -> pl.DataFrame:
    path_map = {
        "v4": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
        "v8": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
        "vanguard": PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    }
    path = path_map.get(version)
    if path is None or not path.exists():
        return pl.DataFrame()

    df = pl.read_parquet(str(path))
    df = df.filter(
        (pl.col("date") >= seg_start) &
        (pl.col("date") <= seg_end) &
        (pl.col("rank") <= 20)
    )
    return df.select(["date", "symbol", "rank"])


def compute_profits_from_close(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    if top20_df.is_empty():
        return pl.DataFrame()

    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )

    df = top20_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )

    for n in HOLD_DAYS:
        target_map = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        df = df.join(target_map, on="didx", how="left")
        df = df.join(
            close_with_idx.select(["symbol", "date", "close"]).rename(
                {"date": "tdate", "close": f"cl_t{n}"}
            ),
            left_on=["symbol", "tdate"], right_on=["symbol", "tdate"], how="left",
        )
        df = df.with_columns(
            ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}")
        )
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])

    return df.drop(["close", "didx"])


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t+{n}"
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0, "median": 0, "win_rate": 0, "count": 0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    vals_sorted = sorted(vals)
    mid = len(vals_sorted) // 2
    median = vals_sorted[mid] if len(vals_sorted) % 2 == 1 else (vals_sorted[mid-1] + vals_sorted[mid]) / 2
    return {
        "mean": sum(vals) / len(vals),
        "median": median,
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


def cumulative_return(df: pl.DataFrame, n: int) -> float:
    col = f"ret_t+{n}"
    daily = (
        df.filter(pl.col(col).is_not_null())
        .group_by("date")
        .agg(pl.col(col).mean().alias("daily_ret"))
        .sort("date")
    )
    rets = [r for r in daily["daily_ret"].to_list() if r is not None]
    if not rets:
        return 0.0
    cum = 1.0
    for r in rets:
        cum *= (1 + r / 100)
    return (cum - 1) * 100


VERSIONS = ["traj", "bear_predefined", "v4", "v8", "vanguard"]
VERSION_LABELS = {
    "traj": "traj_species",
    "bear_predefined": "predefined",
    "v4": "v4",
    "v8": "v8",
    "vanguard": "vanguard",
}


def main():
    print("=" * 70)
    print(" 阶段14: 轨迹物种 T+2/T+3/T+4 回测")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    all_results = {}

    for seg_id, seg_start, seg_end in BEAR_SEGS:
        print(f"\n{'='*60}")
        print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        print(f"{'='*60}")

        seg_results = {}

        # traj_species (轨迹事件)
        print(f"  traj_species...")
        traj_top20 = load_top20("traj", seg_id)
        if traj_top20.is_empty():
            print(f"    无 traj_top20 数据!")
        else:
            print(f"    traj_top20: {len(traj_top20)} 行, {traj_top20['date'].n_unique()} 天")
            traj_profit = compute_profits_from_close(traj_top20, close_df)
            print(f"    traj_profit: {len(traj_profit)} 行")
            seg_results["traj"] = traj_profit

        # bear_predefined (预定义事件)
        print(f"  bear_predefined...")
        bear_top20 = load_top20("bear", seg_id)
        if bear_top20.is_empty():
            print(f"    无 bear_top20 数据!")
        else:
            print(f"    bear_top20: {len(bear_top20)} 行, {bear_top20['date'].n_unique()} 天")
            bear_profit = compute_profits_from_close(bear_top20, close_df)
            print(f"    bear_profit: {len(bear_profit)} 行")
            seg_results["bear_predefined"] = bear_profit

        # baselines
        for version in ["v4", "v8", "vanguard"]:
            print(f"  {version}...")
            baseline_top20 = load_baseline_top20(version, seg_start, seg_end)
            if baseline_top20.is_empty():
                print(f"    {version}: 无数据")
                continue
            print(f"    {version}: {len(baseline_top20)} 行, {baseline_top20['date'].n_unique()} 天")
            baseline_profit = compute_profits_from_close(baseline_top20, close_df)
            print(f"    {version}_profit: {len(baseline_profit)} 行")
            seg_results[version] = baseline_profit

        all_results[seg_id] = seg_results

    # 生成报告
    print(f"\n{'='*70}")
    print(f"  生成回测报告")
    print(f"{'='*70}")

    report = []
    report.append("=" * 100)
    report.append(" 轨迹物种 T+2/T+3/T+4 回测报告 (traj vs predefined vs v4/v8/vanguard)")
    report.append("=" * 100)
    report.append("")
    report.append(f"分析期间: 2018 / 2022 / 2023 三个熊段")
    report.append(f"收益率定义: T 日收盘买入, T+N 日收盘卖出 (%)")
    report.append(f"持仓周期: T+{HOLD_DAYS} (短线为主)")
    report.append(f"核心对比: traj (轨迹事件) vs predefined (预定义事件)")
    report.append("")

    for seg_id, seg_start, seg_end in BEAR_SEGS:
        report.append(f"{'='*100}")
        report.append(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        report.append(f"{'='*100}")

        seg_results = all_results.get(seg_id, {})
        if not seg_results:
            report.append("  无数据")
            report.append("")
            continue

        # T+N 均值对比表
        report.append(f"\n  【T+N 平均收益率对比 (%)】")
        report.append(f"  {'版本':<18} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS) + f" {'样本':>8}")
        report.append(f"  {'-'*18} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS) + f" {'-'*8}")

        for version in VERSIONS:
            if version not in seg_results:
                continue
            df = seg_results[version]
            label = VERSION_LABELS.get(version, version)
            row = f"  {label:<18} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['mean']:>10.3f} "
            s3 = stats_for(df, 3)
            row += f"{s3['count']:>8}"
            report.append(row)

        # T+N 胜率对比表
        report.append(f"\n  【T+N 胜率对比 (%)】")
        report.append(f"  {'版本':<18} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*18} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for version in VERSIONS:
            if version not in seg_results:
                continue
            df = seg_results[version]
            label = VERSION_LABELS.get(version, version)
            row = f"  {label:<18} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['win_rate']:>10.1f} "
            report.append(row)

        # 累计复利对比
        report.append(f"\n  【累计复利收益对比 (%)】")
        report.append(f"  {'版本':<18} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*18} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for version in VERSIONS:
            if version not in seg_results:
                continue
            df = seg_results[version]
            label = VERSION_LABELS.get(version, version)
            row = f"  {label:<18} "
            for n in HOLD_DAYS:
                cum = cumulative_return(df, n)
                row += f"{cum:>10.2f} "
            report.append(row)

        # traj vs predefined 超额 (核心对比)
        if "traj" in seg_results and "bear_predefined" in seg_results:
            report.append(f"\n  【traj vs predefined 超额收益 (T+N均值差, %)】")
            traj_df = seg_results["traj"]
            pred_df = seg_results["bear_predefined"]
            for n in HOLD_DAYS:
                traj_s = stats_for(traj_df, n)
                pred_s = stats_for(pred_df, n)
                excess = traj_s["mean"] - pred_s["mean"]
                report.append(f"    T+{n}: traj={traj_s['mean']:.3f}% predefined={pred_s['mean']:.3f}% "
                              f"超额={excess:+.3f}%")

        # traj vs v4 超额
        if "traj" in seg_results and "v4" in seg_results:
            report.append(f"\n  【traj vs v4 超额收益 (T+N均值差, %)】")
            traj_df = seg_results["traj"]
            v4_df = seg_results["v4"]
            for n in HOLD_DAYS:
                traj_s = stats_for(traj_df, n)
                v4_s = stats_for(v4_df, n)
                excess = traj_s["mean"] - v4_s["mean"]
                report.append(f"    T+{n}: traj={traj_s['mean']:.3f}% v4={v4_s['mean']:.3f}% "
                              f"超额={excess:+.3f}%")

        report.append("")

    # 总结
    report.append(f"{'='*100}")
    report.append(f"  总结")
    report.append(f"{'='*100}")

    for seg_id, _, _ in BEAR_SEGS:
        seg_results = all_results.get(seg_id, {})
        if "traj" not in seg_results:
            continue
        traj_s3 = stats_for(seg_results["traj"], 3)
        pred_s3 = stats_for(seg_results.get("bear_predefined", pl.DataFrame()), 3) if "bear_predefined" in seg_results else {"mean": 0}
        v4_s3 = stats_for(seg_results.get("v4", pl.DataFrame()), 3) if "v4" in seg_results else {"mean": 0}
        excess_pred = traj_s3["mean"] - pred_s3["mean"]
        excess_v4 = traj_s3["mean"] - v4_s3["mean"]
        report.append(f"  {seg_id}: traj T+3={traj_s3['mean']:.3f}% 胜率={traj_s3['win_rate']:.1f}% "
                      f"vs predefined超额={excess_pred:+.3f}% vs v4超额={excess_v4:+.3f}%")

    report.append("")
    report.append(f"{'='*100}")
    report.append(f"  关键发现 (traj T+3 短线表现)")
    report.append(f"{'='*100}")
    for seg_id, _, _ in BEAR_SEGS:
        seg_results = all_results.get(seg_id, {})
        if "traj" not in seg_results:
            continue
        report.append(f"\n  {seg_id}:")
        for n in HOLD_DAYS:
            s = stats_for(seg_results["traj"], n)
            report.append(f"    T+{n}: 均值={s['mean']:.3f}% 中位={s['median']:.3f}% "
                          f"胜率={s['win_rate']:.1f}% 样本={s['count']}")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "traj_profit_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
