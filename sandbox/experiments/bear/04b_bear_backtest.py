"""阶段4b: 熊市选股物种三段回测

对 bear_top20_bear_2018/2022/2023.parquet 计算 T+1/T+2/T+3/T+4/T+5/T+10 收益率,
对比 v4/v8/vanguard (2022+ 可用), 输出 bear_profit_report.txt.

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

HOLD_DAYS = [1, 2, 3, 4, 5, 10]

BEAR_SEGS = [
    ("bear_2018", date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", date(2023, 1, 1), date(2023, 12, 31)),
]


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_bear_top20(seg_id: str) -> pl.DataFrame:
    path = BEAR_DIR / f"bear_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path))


def load_baseline_top20(version: str, seg_start: date, seg_end: date) -> pl.DataFrame:
    """加载 v4/v8/vanguard top20, 过滤到指定时间段"""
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
    """从 close 矩阵计算 T+N 收益率"""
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


def monthly_stats(df: pl.DataFrame, n: int) -> pl.DataFrame:
    col = f"ret_t+{n}"
    mdf = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
    return (
        mdf.filter(pl.col(col).is_not_null())
        .group_by("month")
        .agg([
            pl.col(col).mean().alias("avg_ret"),
            (pl.col(col) > 0).mean().alias("win_rate"),
            pl.col("symbol").count().alias("count"),
        ])
        .sort("month")
    )


def main():
    print("=" * 70)
    print(" 阶段4b: 熊市选股物种三段回测")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    all_results = {}

    for seg_id, seg_start, seg_end in BEAR_SEGS:
        print(f"\n{'='*60}")
        print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        print(f"{'='*60}")

        seg_results = {}

        # bear_species
        print(f"  bear_species...")
        bear_top20 = load_bear_top20(seg_id)
        if bear_top20.is_empty():
            print(f"    无 bear_top20 数据!")
        else:
            print(f"    bear_top20: {len(bear_top20)} 行, {bear_top20['date'].n_unique()} 天")
            bear_profit = compute_profits_from_close(bear_top20, close_df)
            print(f"    bear_profit: {len(bear_profit)} 行")
            seg_results["bear"] = bear_profit

        # baselines (v4/v8/vanguard, 仅 2022+ 有数据)
        for version in ["v4", "v8", "vanguard"]:
            print(f"  {version}...")
            baseline_top20 = load_baseline_top20(version, seg_start, seg_end)
            if baseline_top20.is_empty():
                print(f"    {version}: 无数据 (可能时间段不在覆盖范围)")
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
    report.append("=" * 90)
    report.append(" 熊市选股物种三段回测报告 (bear_species vs v4/v8/vanguard)")
    report.append("=" * 90)
    report.append("")
    report.append(f"分析期间: 2018 / 2022 / 2023 三个熊段")
    report.append(f"收益率定义: T 日收盘买入, T+N 日收盘卖出 (%)")
    report.append(f"持仓周期: T+{HOLD_DAYS}")
    report.append("")

    for seg_id, seg_start, seg_end in BEAR_SEGS:
        report.append(f"{'='*90}")
        report.append(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        report.append(f"{'='*90}")

        seg_results = all_results.get(seg_id, {})
        if not seg_results:
            report.append("  无数据")
            report.append("")
            continue

        # T+N 均值对比表
        report.append(f"\n  【T+N 平均收益率对比 (%)】")
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS) + f" {'样本':>8}")
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS) + f" {'-'*8}")

        for version in ["bear", "v4", "v8", "vanguard"]:
            if version not in seg_results:
                continue
            df = seg_results[version]
            row = f"  {version:<15} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['mean']:>10.3f} "
            s5 = stats_for(df, 5)
            row += f"{s5['count']:>8}"
            report.append(row)

        # T+N 胜率对比表
        report.append(f"\n  【T+N 胜率对比 (%)】")
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for version in ["bear", "v4", "v8", "vanguard"]:
            if version not in seg_results:
                continue
            df = seg_results[version]
            row = f"  {version:<15} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['win_rate']:>10.1f} "
            report.append(row)

        # 累计复利对比
        report.append(f"\n  【累计复利收益对比 (%)】")
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for version in ["bear", "v4", "v8", "vanguard"]:
            if version not in seg_results:
                continue
            df = seg_results[version]
            row = f"  {version:<15} "
            for n in HOLD_DAYS:
                cum = cumulative_return(df, n)
                row += f"{cum:>10.2f} "
            report.append(row)

        # bear vs v4 超额
        if "bear" in seg_results and "v4" in seg_results:
            report.append(f"\n  【bear_species vs v4 超额收益 (T+N均值差, %)】")
            bear_df = seg_results["bear"]
            v4_df = seg_results["v4"]
            for n in HOLD_DAYS:
                bear_s = stats_for(bear_df, n)
                v4_s = stats_for(v4_df, n)
                excess = bear_s["mean"] - v4_s["mean"]
                report.append(f"    T+{n}: bear={bear_s['mean']:.3f}% v4={v4_s['mean']:.3f}% 超额={excess:+.3f}%")

        # 月度 T+5 统计 (bear_species)
        if "bear" in seg_results:
            report.append(f"\n  【bear_species 月度 T+5 统计】")
            mstats = monthly_stats(seg_results["bear"], 5)
            report.append(f"  {'月份':<10} {'均值%':>10} {'胜率%':>10} {'样本':>8}")
            report.append(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
            for row in mstats.iter_rows(named=True):
                report.append(f"  {row['month']:<10} {row['avg_ret']:>10.3f} {row['win_rate']*100:>10.1f} {row['count']:>8}")

        report.append("")

    # 总结
    report.append(f"{'='*90}")
    report.append(f"  总结")
    report.append(f"{'='*90}")

    for seg_id, _, _ in BEAR_SEGS:
        seg_results = all_results.get(seg_id, {})
        if "bear" not in seg_results:
            continue
        bear_s5 = stats_for(seg_results["bear"], 5)
        v4_s5 = stats_for(seg_results.get("v4", pl.DataFrame()), 5) if "v4" in seg_results else {"mean": 0}
        excess = bear_s5["mean"] - v4_s5["mean"]
        report.append(f"  {seg_id}: bear T+5={bear_s5['mean']:.3f}% 胜率={bear_s5['win_rate']:.1f}% vs v4超额={excess:+.3f}%")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "bear_profit_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
