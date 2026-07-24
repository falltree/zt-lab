"""阶段19: 状态改变物种 T+2/T+3/T+4 短线回测 (V2)

对 sc_top20_bear_*.parquet (V2) 计算 T+2/T+3/T+4/T+5 收益率,
对比 traj_species (V1), predefined (V0), v4/v8/vanguard.

核心对比: V2 (sc) vs V1 (traj) vs V0 (predefined) 在 T+2/T+3/T+4

输出: sc_profit_report.txt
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


def load_top20(version: str, seg_id: str, seg_start: date, seg_end: date) -> pl.DataFrame:
    """加载各版本 top20, 过滤到指定时间段"""
    path_map = {
        "sc": BEAR_DIR / f"sc_top20_{seg_id}.parquet",
        "traj": BEAR_DIR / f"traj_top20_{seg_id}.parquet",
        "predefined": BEAR_DIR / f"bear_top20_{seg_id}.parquet",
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
        return {"mean": 0, "median": 0, "win_rate": 0, "count": 0}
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


def main():
    print("=" * 70)
    print(" 阶段19: 状态改变物种 T+2/T+3/T+4 短线回测 (V2)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    all_results = {}

    for seg_id, seg_start, seg_end in BEAR_SEGS:
        print(f"\n{'='*60}")
        print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        print(f"{'='*60}")

        seg_results = {}

        # V2 sc_species
        print(f"  sc_species (V2)...")
        sc_top20 = load_top20("sc", seg_id, seg_start, seg_end)
        if sc_top20.is_empty():
            print(f"    无 sc_top20 数据!")
        else:
            print(f"    sc_top20: {len(sc_top20)} 行, {sc_top20['date'].n_unique()} 天")
            sc_profit = compute_profits_from_close(sc_top20, close_df)
            print(f"    sc_profit: {len(sc_profit)} 行")
            seg_results["sc"] = sc_profit

        # V1 traj_species
        print(f"  traj_species (V1)...")
        traj_top20 = load_top20("traj", seg_id, seg_start, seg_end)
        if traj_top20.is_empty():
            print(f"    无 traj_top20 数据!")
        else:
            print(f"    traj_top20: {len(traj_top20)} 行, {traj_top20['date'].n_unique()} 天")
            traj_profit = compute_profits_from_close(traj_top20, close_df)
            print(f"    traj_profit: {len(traj_profit)} 行")
            seg_results["traj"] = traj_profit

        # V0 predefined
        print(f"  predefined (V0)...")
        pred_top20 = load_top20("predefined", seg_id, seg_start, seg_end)
        if pred_top20.is_empty():
            print(f"    无 predefined 数据!")
        else:
            print(f"    predefined: {len(pred_top20)} 行, {pred_top20['date'].n_unique()} 天")
            pred_profit = compute_profits_from_close(pred_top20, close_df)
            print(f"    pred_profit: {len(pred_profit)} 行")
            seg_results["predefined"] = pred_profit

        # baselines (v4/v8/vanguard)
        for version in ["v4", "v8", "vanguard"]:
            baseline_top20 = load_baseline_top20(version, seg_start, seg_end)
            if baseline_top20.is_empty():
                continue
            print(f"  {version}: {len(baseline_top20)} 行")
            baseline_profit = compute_profits_from_close(baseline_top20, close_df)
            seg_results[version] = baseline_profit

        all_results[seg_id] = seg_results

    # 生成报告
    print(f"\n{'='*70}")
    print(f"  生成回测报告")
    print(f"{'='*70}")

    report = []
    report.append("=" * 100)
    report.append(" 状态改变物种 T+2/T+3/T+4 回测报告 (V2 sc vs V1 traj vs V0 predefined vs v4/v8/vanguard)")
    report.append("=" * 100)
    report.append("")
    report.append(f"分析期间: 2018 / 2022 / 2023 三个熊段")
    report.append(f"收益率定义: T 日收盘买入, T+N 日收盘卖出 (%)")
    report.append(f"持仓周期: T+{HOLD_DAYS} (短线为主)")
    report.append(f"核心对比: V2 (sc, 状态改变事件) vs V1 (traj, Q25/Q75离散化) vs V0 (predefined, 预定义事件)")
    report.append("")

    versions = ["sc", "traj", "predefined", "v4", "v8", "vanguard"]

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
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS) + f" {'样本':>8}")
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS) + f" {'-'*8}")

        for v in versions:
            if v not in seg_results:
                continue
            df = seg_results[v]
            row = f"  {v:<15} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['mean']:>10.3f} "
            s3 = stats_for(df, 3)
            row += f"{s3['count']:>8}"
            report.append(row)

        # T+N 胜率对比表
        report.append(f"\n  【T+N 胜率对比 (%)】")
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for v in versions:
            if v not in seg_results:
                continue
            df = seg_results[v]
            row = f"  {v:<15} "
            for n in HOLD_DAYS:
                s = stats_for(df, n)
                row += f"{s['win_rate']:>10.1f} "
            report.append(row)

        # 累计复利对比
        report.append(f"\n  【累计复利收益对比 (%)】")
        report.append(f"  {'版本':<15} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
        report.append(f"  {'-'*15} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))

        for v in versions:
            if v not in seg_results:
                continue
            df = seg_results[v]
            row = f"  {v:<15} "
            for n in HOLD_DAYS:
                cum = cumulative_return(df, n)
                row += f"{cum:>10.2f} "
            report.append(row)

        # V2 vs V1 vs V0 超额
        report.append(f"\n  【V2 (sc) 超额收益 (T+N均值差, %)】")
        for n in HOLD_DAYS:
            sc_s = stats_for(seg_results.get("sc", pl.DataFrame()), n)
            traj_s = stats_for(seg_results.get("traj", pl.DataFrame()), n)
            pred_s = stats_for(seg_results.get("predefined", pl.DataFrame()), n)
            v4_s = stats_for(seg_results.get("v4", pl.DataFrame()), n)
            report.append(f"    T+{n}: sc={sc_s['mean']:.3f}% "
                          f"vs traj={traj_s['mean']:.3f}% (Δ={sc_s['mean']-traj_s['mean']:+.3f}%) "
                          f"vs pred={pred_s['mean']:.3f}% (Δ={sc_s['mean']-pred_s['mean']:+.3f}%) "
                          f"vs v4={v4_s['mean']:.3f}% (Δ={sc_s['mean']-v4_s['mean']:+.3f}%)")
        report.append("")

    # 总结
    report.append(f"{'='*100}")
    report.append(f"  总结")
    report.append(f"{'='*100}")

    for seg_id, _, _ in BEAR_SEGS:
        seg_results = all_results.get(seg_id, {})
        sc_s3 = stats_for(seg_results.get("sc", pl.DataFrame()), 3) if "sc" in seg_results else {"mean": 0, "win_rate": 0}
        traj_s3 = stats_for(seg_results.get("traj", pl.DataFrame()), 3) if "traj" in seg_results else {"mean": 0}
        pred_s3 = stats_for(seg_results.get("predefined", pl.DataFrame()), 3) if "predefined" in seg_results else {"mean": 0}
        v4_s3 = stats_for(seg_results.get("v4", pl.DataFrame()), 3) if "v4" in seg_results else {"mean": 0}
        report.append(f"  {seg_id}: sc T+3={sc_s3['mean']:.3f}% 胜率={sc_s3['win_rate']:.1f}% "
                      f"vs traj={sc_s3['mean']-traj_s3['mean']:+.3f}% "
                      f"vs pred={sc_s3['mean']-pred_s3['mean']:+.3f}% "
                      f"vs v4={sc_s3['mean']-v4_s3['mean']:+.3f}%")

    report.append(f"\n  关键发现 (V2 sc T+3 短线表现):")
    for seg_id, _, _ in BEAR_SEGS:
        seg_results = all_results.get(seg_id, {})
        if "sc" not in seg_results:
            continue
        for n in HOLD_DAYS:
            s = stats_for(seg_results["sc"], n)
            report.append(f"    {seg_id} T+{n}: 均值={s['mean']:.3f}% 中位={s['median']:.3f}% "
                          f"胜率={s['win_rate']:.1f}% 样本={s['count']}")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "sc_profit_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
