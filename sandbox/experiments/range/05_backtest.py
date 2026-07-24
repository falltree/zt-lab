"""阶段05: T+2/T+3/T+4/T+5 统一回测 — 震荡全段

对 14 段 × {V0, V2, v4, v8, vanguard} × T+{2,3,4,5} 计算收益率.

基线对比限制: v4/v8/vanguard 仅覆盖 2022-01-04 ~ 2026-06-30.
  - 有基线对比的段: range_202211 (训练) + 4 个 OOS = 5 段
  - 无基线对比的段: 9 个早期训练段 (仅 V0 vs V2)

输出: range_profit_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

HOLD_DAYS = [2, 3, 4, 5]


def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        seg_id = row["seg_id"]
        start = date.fromisoformat(row["start"])
        end = date.fromisoformat(row["end"])
        segs.append((seg_id, start, end, row["n_days"], row["split"]))
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_top20(version: str, seg_id: str) -> pl.DataFrame:
    """加载 V0/V2 top20"""
    path_map = {
        "v0": RANGE_DIR / f"v0_top20_{seg_id}.parquet",
        "v2": RANGE_DIR / f"v2_top20_{seg_id}.parquet",
    }
    path = path_map.get(version)
    if path is None or not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path)).select(["date", "symbol", "rank"])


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
    if df.is_empty() or col not in df.columns:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    vals_sorted = sorted(vals)
    mid = len(vals_sorted) // 2
    median = vals_sorted[mid] if len(vals_sorted) % 2 == 1 else (vals_sorted[mid - 1] + vals_sorted[mid]) / 2
    return {
        "mean": sum(vals) / len(vals),
        "median": median,
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


def cumulative_return(df: pl.DataFrame, n: int) -> float:
    col = f"ret_t+{n}"
    if df.is_empty() or col not in df.columns:
        return 0.0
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


def has_baseline(seg_start: date) -> bool:
    """检查段是否有 v4/v8/vanguard 基线 (2022-01-04 起)"""
    return seg_start >= date(2022, 1, 1)


def main():
    print("=" * 70)
    print(" 阶段05: T+2/T+3/T+4/T+5 统一回测 (震荡全段 14 段)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    segs = load_segments()
    print(f"段数: {len(segs)}")

    # 收集所有结果
    # results[seg_id][version] = profits_df
    all_results = {}
    all_stats = {}

    for seg_id, seg_start, seg_end, n_days, split in segs:
        print(f"\n{'='*60}")
        print(f"  段: {seg_id} ({seg_start} ~ {seg_end}) {split} ({n_days}天)")
        print(f"{'='*60}")

        seg_results = {}
        seg_stats = {}

        versions = ["v0", "v2"]
        if has_baseline(seg_start):
            versions += ["v4", "v8", "vanguard"]

        for version in versions:
            print(f"  {version}...")
            if version in ("v0", "v2"):
                top20 = load_top20(version, seg_id)
            else:
                top20 = load_baseline_top20(version, seg_start, seg_end)

            if top20.is_empty():
                print(f"    无 {version} 数据")
                continue

            print(f"    top20: {len(top20)} 行, {top20['date'].n_unique()} 天")
            profit = compute_profits_from_close(top20, close_df)
            print(f"    profit: {len(profit)} 行")

            seg_results[version] = profit
            seg_stats[version] = {n: stats_for(profit, n) for n in HOLD_DAYS}

        all_results[seg_id] = seg_results
        all_stats[seg_id] = seg_stats

    # 生成报告
    print(f"\n{'='*70}")
    print(f"  生成报告...")
    print(f"{'='*70}")

    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append(" 震荡市场物种回测报告 — V0 vs V2 vs baselines")
    report_lines.append("=" * 100)
    report_lines.append("")

    # 1. 每段详细报告
    report_lines.append("=" * 100)
    report_lines.append(" 1. 每段详细报告 (T+3 为主)")
    report_lines.append("=" * 100)

    for seg_id, seg_start, seg_end, n_days, split in segs:
        report_lines.append("")
        report_lines.append(f"  {seg_id} ({seg_start} ~ {seg_end}) {split} ({n_days}天)")
        report_lines.append(f"  {'version':<10} {'T+2_mean':>10} {'T+3_mean':>10} {'T+4_mean':>10} {'T+5_mean':>10} "
                            f"{'T+3_win%':>10} {'T+3_cum%':>10} {'count':>8}")
        report_lines.append(f"  {'-'*80}")

        seg_stats = all_stats.get(seg_id, {})
        seg_results = all_results.get(seg_id, {})

        for version in ["v0", "v2", "v4", "v8", "vanguard"]:
            if version not in seg_stats:
                continue
            stats = seg_stats[version]
            results = seg_results.get(version, pl.DataFrame())

            t2_mean = stats[2]["mean"]
            t3_mean = stats[3]["mean"]
            t4_mean = stats[4]["mean"]
            t5_mean = stats[5]["mean"]
            t3_win = stats[3]["win_rate"]
            t3_cum = cumulative_return(results, 3)
            count = stats[3]["count"]

            report_lines.append(
                f"  {version:<10} {t2_mean:>10.4f} {t3_mean:>10.4f} {t4_mean:>10.4f} {t5_mean:>10.4f} "
                f"{t3_win:>10.2f} {t3_cum:>10.2f} {count:>8}"
            )

    # 2. 汇总: 训练段
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append(" 2. 训练段汇总 (10 段, V0 vs V2)")
    report_lines.append("=" * 100)

    train_segs = [(s, st, en, n, sp) for s, st, en, n, sp in segs if sp == "train"]
    for version in ["v0", "v2"]:
        report_lines.append("")
        report_lines.append(f"  {version}:")
        report_lines.append(f"  {'seg_id':<16} {'T+2_mean':>10} {'T+3_mean':>10} {'T+4_mean':>10} {'T+5_mean':>10} "
                            f"{'T+3_win%':>10} {'count':>8}")
        report_lines.append(f"  {'-'*80}")

        all_profits = []
        for seg_id, _, _, _, _ in train_segs:
            seg_results = all_results.get(seg_id, {})
            if version not in seg_results:
                continue
            profit = seg_results[version]
            if profit.is_empty():
                continue
            stats = all_stats[seg_id][version]
            report_lines.append(
                f"  {seg_id:<16} {stats[2]['mean']:>10.4f} {stats[3]['mean']:>10.4f} "
                f"{stats[4]['mean']:>10.4f} {stats[5]['mean']:>10.4f} "
                f"{stats[3]['win_rate']:>10.2f} {stats[3]['count']:>8}"
            )
            all_profits.append(profit)

        if all_profits:
            combined = pl.concat(all_profits, how="diagonal_relaxed")
            for n in HOLD_DAYS:
                stats = stats_for(combined, n)
                cum = cumulative_return(combined, n)
                report_lines.append(
                    f"  {'TOTAL':<16} T+{n}: mean={stats['mean']:.4f}% win={stats['win_rate']:.2f}% "
                    f"cum={cum:.2f}% count={stats['count']}"
                )

    # 3. 汇总: OOS 段
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append(" 3. OOS 段汇总 (4 段, V0 vs V2 vs baselines)")
    report_lines.append("=" * 100)

    oos_segs = [(s, st, en, n, sp) for s, st, en, n, sp in segs if sp == "oos"]
    for version in ["v0", "v2", "v4", "v8", "vanguard"]:
        report_lines.append("")
        report_lines.append(f"  {version}:")
        report_lines.append(f"  {'seg_id':<16} {'T+2_mean':>10} {'T+3_mean':>10} {'T+4_mean':>10} {'T+5_mean':>10} "
                            f"{'T+3_win%':>10} {'count':>8}")
        report_lines.append(f"  {'-'*80}")

        all_profits = []
        for seg_id, _, _, _, _ in oos_segs:
            seg_results = all_results.get(seg_id, {})
            if version not in seg_results:
                continue
            profit = seg_results[version]
            if profit.is_empty():
                continue
            stats = all_stats[seg_id][version]
            report_lines.append(
                f"  {seg_id:<16} {stats[2]['mean']:>10.4f} {stats[3]['mean']:>10.4f} "
                f"{stats[4]['mean']:>10.4f} {stats[5]['mean']:>10.4f} "
                f"{stats[3]['win_rate']:>10.2f} {stats[3]['count']:>8}"
            )
            all_profits.append(profit)

        if all_profits:
            combined = pl.concat(all_profits, how="diagonal_relaxed")
            for n in HOLD_DAYS:
                stats = stats_for(combined, n)
                cum = cumulative_return(combined, n)
                report_lines.append(
                    f"  {'TOTAL':<16} T+{n}: mean={stats['mean']:.4f}% win={stats['win_rate']:.2f}% "
                    f"cum={cum:.2f}% count={stats['count']}"
                )

    # 4. 核心对比: OOS T+3 V0 vs V2 vs v4
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append(" 4. 核心对比: OOS T+3 V0 vs V2 vs v4 vs v8 vs vanguard")
    report_lines.append("=" * 100)
    report_lines.append(f"  {'version':<10} {'mean%':>10} {'median%':>10} {'win%':>10} {'cum%':>10} {'count':>8}")
    report_lines.append(f"  {'-'*60}")

    for version in ["v0", "v2", "v4", "v8", "vanguard"]:
        all_profits = []
        for seg_id, _, _, _, _ in oos_segs:
            seg_results = all_results.get(seg_id, {})
            if version not in seg_results:
                continue
            profit = seg_results[version]
            if not profit.is_empty():
                all_profits.append(profit)

        if not all_profits:
            continue

        combined = pl.concat(all_profits, how="diagonal_relaxed")
        stats = stats_for(combined, 3)
        cum = cumulative_return(combined, 3)
        report_lines.append(
            f"  {version:<10} {stats['mean']:>10.4f} {stats['median']:>10.4f} "
            f"{stats['win_rate']:>10.2f} {cum:>10.2f} {stats['count']:>8}"
        )

    # 5. T+2/T+3/T+4/T+5 完整对比 (OOS)
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append(" 5. OOS 完整 T+2/T+3/T+4/T+5 对比")
    report_lines.append("=" * 100)

    for n in HOLD_DAYS:
        report_lines.append(f"\n  T+{n}:")
        report_lines.append(f"  {'version':<10} {'mean%':>10} {'win%':>10} {'cum%':>10} {'count':>8}")
        report_lines.append(f"  {'-'*50}")

        for version in ["v0", "v2", "v4", "v8", "vanguard"]:
            all_profits = []
            for seg_id, _, _, _, _ in oos_segs:
                seg_results = all_results.get(seg_id, {})
                if version not in seg_results:
                    continue
                profit = seg_results[version]
                if not profit.is_empty():
                    all_profits.append(profit)

            if not all_profits:
                continue

            combined = pl.concat(all_profits, how="diagonal_relaxed")
            stats = stats_for(combined, n)
            cum = cumulative_return(combined, n)
            report_lines.append(
                f"  {version:<10} {stats['mean']:>10.4f} {stats['win_rate']:>10.2f} "
                f"{cum:>10.2f} {stats['count']:>8}"
            )

    # 写入报告文件
    report_path = RANGE_DIR / "range_profit_report.txt"
    with open(str(report_path), "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n报告已保存: {report_path}")

    # 打印报告
    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
