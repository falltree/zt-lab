"""P9 (cross_mp) 增量价值分析

核心问题: P9 是否只是 acos v2 / vanguard 的微调版?
如果 P9 选股与 v2/vanguard 重合率高且收益无显著优势, 则 P9 无独立存在价值。

分析维度:
  1. 逐日选股重合率 (P9 vs acos_v2, P9 vs vanguard)
  2. 收益对比 (P9 / acos_v2 / vanguard 的 T+1/T+3/T+5)
  3. P9 独有股票的收益 (增量价值核心)
  4. P9 与各源的独有/共享股票收益分解

用法:
  python3 sandbox/debug/cross_mp_value_analysis.py
"""
import sys
from pathlib import Path
from datetime import date, timedelta

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

SOURCES = {
    "P9": PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
    "acos_v2": PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_v2_walkforward_top20.parquet",
    "vanguard": PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "v4": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v8": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
}


def load_close_prices_with_fwd_ret(start_date, end_date):
    """加载收盘价 + T+1/T+3/T+5 前向收益"""
    months = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    frames = []
    for y, m in months:
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            frames.append(pl.read_parquet(str(f), columns=["symbol", "date", "close"]))
    if not frames:
        return pl.DataFrame()
    closes = pl.concat(frames, how="diagonal_relaxed").sort(["symbol", "date"])
    for n in [1, 3, 5]:
        closes = closes.with_columns(
            ((pl.col("close").shift(-n).over("symbol") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"fwd_ret_{n}d")
        )
    return closes


def load_top20(path):
    """加载 top20, 统一列名, 只保留 date/symbol/rank"""
    df = pl.read_parquet(str(path))
    return df.select(["date", "symbol", "rank"])


def fmt_pct(x):
    if x is None:
        return "N/A"
    return f"{x*100:+.3f}%"


def compute_returns(top20_df, closes, label):
    """计算 top20 等权组合的 T+1/T+3/T+5 收益"""
    portfolio = top20_df.join(
        closes.select(["date", "symbol", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]),
        on=["date", "symbol"], how="inner"
    )
    daily = portfolio.group_by("date").agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
        pl.len().alias("n"),
    ]).sort("date").filter(pl.col("ret_1d").is_not_null())

    if daily.is_empty():
        return {}
    return {
        "label": label,
        "n_days": len(daily),
        "avg_1d": float(daily["ret_1d"].mean()),
        "avg_3d": float(daily["ret_3d"].mean()),
        "avg_5d": float(daily["ret_5d"].mean()),
        "win_1d": float((daily["ret_1d"] > 0).mean()),
        "win_5d": float((daily["ret_5d"] > 0).mean()),
    }


def overlap_analysis(p9_df, other_df, other_name):
    """计算 P9 与 other 的逐日重合率"""
    p9_daily = p9_df.group_by("date").agg(pl.col("symbol").alias("p9_syms"))
    other_daily = other_df.group_by("date").agg(pl.col("symbol").alias("other_syms"))
    joined = p9_daily.join(other_daily, on="date", how="inner")

    if joined.is_empty():
        return None

    rows = []
    for r in joined.iter_rows(named=True):
        p9_set = set(r["p9_syms"])
        other_set = set(r["other_syms"])
        overlap = p9_set & other_set
        p9_only = p9_set - other_set
        other_only = other_set - p9_set
        union = p9_set | other_set
        jaccard = len(overlap) / len(union) if union else 0
        overlap_rate = len(overlap) / len(p9_set) if p9_set else 0
        rows.append({
            "date": r["date"],
            "n_p9": len(p9_set),
            "n_other": len(other_set),
            "n_overlap": len(overlap),
            "n_p9_only": len(p9_only),
            "jaccard": jaccard,
            "overlap_rate": overlap_rate,
        })
    return pl.DataFrame(rows).sort("date")


def main():
    print("=" * 80)
    print(" P9 (cross_mp) 增量价值分析")
    print(" 核心问题: P9 是否只是 acos_v2 / vanguard 的微调版?")
    print("=" * 80)

    # 加载数据
    dfs = {}
    for name, path in SOURCES.items():
        if not path.exists():
            print(f"  ✗ {name} 不存在: {path}")
            continue
        dfs[name] = load_top20(path)
        print(f"  {name}: {len(dfs[name])} 行, {dfs[name]['date'].n_unique()} 天, "
              f"{dfs[name]['date'].min()} ~ {dfs[name]['date'].max()}")

    if "P9" not in dfs:
        print("P9 数据缺失, 退出")
        return

    # 共同日期范围
    p9_dates = set(dfs["P9"]["date"].unique().to_list())
    all_common = set(p9_dates)
    for name in ["acos_v2", "vanguard", "v4", "v8"]:
        if name in dfs:
            all_common &= set(dfs[name]["date"].unique().to_list())

    print(f"\n共同日期: {len(all_common)} 天")
    if all_common:
        print(f"  范围: {min(all_common)} ~ {max(all_common)}")

    # 限制到共同日期
    for name in dfs:
        dfs[name] = dfs[name].filter(pl.col("date").is_in(list(all_common)))

    # 加载收盘价
    start_d = min(all_common) if all_common else date(2025, 1, 2)
    end_d = max(all_common) + timedelta(days=20) if all_common else date(2026, 7, 23)
    print(f"\n加载收盘价 ({start_d} ~ {end_d})...")
    closes = load_close_prices_with_fwd_ret(start_d, end_d)
    print(f"收盘价: {len(closes)} 行")

    # ===== [1] 重合率分析 =====
    print("\n" + "=" * 80)
    print(" [1] P9 与其他数据源的逐日选股重合率")
    print("=" * 80)

    overlap_results = {}
    for name in ["acos_v2", "vanguard", "v4", "v8"]:
        if name not in dfs:
            continue
        result = overlap_analysis(dfs["P9"], dfs[name], name)
        if result is not None and not result.is_empty():
            avg_jaccard = float(result["jaccard"].mean())
            avg_overlap = float(result["overlap_rate"].mean())
            overlap_results[name] = {"jaccard": avg_jaccard, "overlap_rate": avg_overlap}
            print(f"\n  P9 vs {name}:")
            print(f"    平均 Jaccard 相似度: {avg_jaccard:.3f} (0=完全不同, 1=完全相同)")
            print(f"    平均重合率 (P9∩other / P9): {avg_overlap:.3f}")
            print(f"    P9 独有股票平均数量: {result['n_p9_only'].mean():.1f} / 20")
            print(f"    重合数分布: min={result['n_overlap'].min()} "
                  f"median={result['n_overlap'].median()} max={result['n_overlap'].max()}")

    # ===== [2] 收益对比 =====
    print("\n" + "=" * 80)
    print(" [2] 各数据源收益对比 (共同日期范围)")
    print("=" * 80)
    print(f"\n  {'数据源':<12} {'天数':>5} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'win1d':>8} {'win5d':>8}")
    print(f"  {'-'*12} {'-'*5} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")

    returns = {}
    for name in ["P9", "acos_v2", "vanguard", "v4", "v8"]:
        if name not in dfs:
            continue
        r = compute_returns(dfs[name], closes, name)
        if r:
            returns[name] = r
            print(f"  {name:<12} {r['n_days']:>5} {fmt_pct(r['avg_1d']):>10} "
                  f"{fmt_pct(r['avg_3d']):>10} {fmt_pct(r['avg_5d']):>10} "
                  f"{r['win_1d']*100:>7.1f}% {r['win_5d']*100:>7.1f}%")

    # ===== [3] P9 增量价值: 独有股票 vs 重合股票收益 =====
    print("\n" + "=" * 80)
    print(" [3] P9 增量价值: 独有股票 vs 重合股票收益分解")
    print("=" * 80)

    for compare_name in ["acos_v2", "vanguard"]:
        if compare_name not in dfs:
            continue
        print(f"\n  --- P9 vs {compare_name} ---")

        # 逐日标记 P9 股票是 "独有" 还是 "重合"
        p9_df = dfs["P9"].select(["date", "symbol"])
        other_df = dfs[compare_name].select(["date", "symbol"]).with_columns(
            pl.lit(True).alias("in_other")
        )
        p9_tagged = p9_df.join(other_df, on=["date", "symbol"], how="left")
        p9_tagged = p9_tagged.with_columns(
            pl.col("in_other").fill_null(False).alias("is_overlap")
        )

        # join 收益
        p9_tagged = p9_tagged.join(
            closes.select(["date", "symbol", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]),
            on=["date", "symbol"], how="inner"
        ).filter(pl.col("fwd_ret_1d").is_not_null())

        # 按独有/重合分组计算收益
        group_stats = p9_tagged.group_by("is_overlap").agg([
            pl.col("fwd_ret_1d").mean().alias("avg_1d"),
            pl.col("fwd_ret_3d").mean().alias("avg_3d"),
            pl.col("fwd_ret_5d").mean().alias("avg_5d"),
            (pl.col("fwd_ret_5d") > 0).mean().alias("win_5d"),
            pl.len().alias("n_rows"),
        ]).sort("is_overlap")

        print(f"    {'类别':<18} {'行数':>6} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'win5d':>8}")
        print(f"    {'-'*18} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
        for r in group_stats.iter_rows(named=True):
            label = "与{}重合".format(compare_name) if r["is_overlap"] else "P9独有"
            print(f"    {label:<18} {r['n_rows']:>6} {fmt_pct(r['avg_1d']):>10} "
                  f"{fmt_pct(r['avg_3d']):>10} {fmt_pct(r['avg_5d']):>10} "
                  f"{r['win_5d']*100:>7.1f}%")

        # 日维度: P9 独有股票的每日平均收益 vs 重合股票的每日平均收益
        daily_p9_only = p9_tagged.filter(~pl.col("is_overlap")).group_by("date").agg(
            pl.col("fwd_ret_5d").mean().alias("only_ret_5d")
        )
        daily_overlap = p9_tagged.filter(pl.col("is_overlap")).group_by("date").agg(
            pl.col("fwd_ret_5d").mean().alias("overlap_ret_5d")
        )
        daily_cmp = daily_p9_only.join(daily_overlap, on="date", how="inner").filter(
            pl.col("only_ret_5d").is_not_null() & pl.col("overlap_ret_5d").is_not_null()
        )
        if not daily_cmp.is_empty():
            avg_only = float(daily_cmp["only_ret_5d"].mean())
            avg_ovlp = float(daily_cmp["overlap_ret_5d"].mean())
            n_days = len(daily_cmp)
            win_only = float((daily_cmp["only_ret_5d"] > 0).mean())
            win_ovlp = float((daily_cmp["overlap_ret_5d"] > 0).mean())
            print(f"\n    日维度 ({n_days} 天):")
            print(f"      P9 独有股票 T+5: {fmt_pct(avg_only)}  win={win_only*100:.1f}%")
            print(f"      重合股票   T+5: {fmt_pct(avg_ovlp)}  win={win_ovlp*100:.1f}%")
            print(f"      独有 - 重合     : {fmt_pct(avg_only - avg_ovlp)}")
            if avg_only > avg_ovlp:
                print(f"      ✓ P9 独有股票收益更高, 有增量价值")
            else:
                print(f"      ✗ P9 独有股票收益更低, 无增量价值")

    # ===== [4] 结论 =====
    print("\n" + "=" * 80)
    print(" [4] 总结与结论")
    print("=" * 80)

    if "P9" in returns and "acos_v2" in returns:
        d_5d = returns["P9"]["avg_5d"] - returns["acos_v2"]["avg_5d"]
        print(f"\n  P9 vs acos_v2 T+5 差: {fmt_pct(d_5d)} "
              f"({fmt_pct(returns['P9']['avg_5d'])} vs {fmt_pct(returns['acos_v2']['avg_5d'])})")
    if "P9" in returns and "vanguard" in returns:
        d_5d = returns["P9"]["avg_5d"] - returns["vanguard"]["avg_5d"]
        print(f"  P9 vs vanguard T+5 差: {fmt_pct(d_5d)} "
              f"({fmt_pct(returns['P9']['avg_5d'])} vs {fmt_pct(returns['vanguard']['avg_5d'])})")

    for name in ["acos_v2", "vanguard"]:
        if name in overlap_results:
            r = overlap_results[name]
            print(f"  P9 vs {name} 重合率: {r['overlap_rate']*100:.1f}% "
                  f"(Jaccard={r['jaccard']:.3f})")

    # 综合判断
    print(f"\n  综合判断:")
    has_value = False
    if "P9" in returns and "acos_v2" in returns:
        if returns["P9"]["avg_5d"] > returns["acos_v2"]["avg_5d"] + 0.005:
            has_value = True
            print(f"    ✓ P9 T+5 显著高于 acos_v2 (+{(returns['P9']['avg_5d']-returns['acos_v2']['avg_5d'])*100:.2f}%)")
    if "P9" in returns and "vanguard" in returns:
        if returns["P9"]["avg_5d"] > returns["vanguard"]["avg_5d"] + 0.005:
            has_value = True
            print(f"    ✓ P9 T+5 显著高于 vanguard (+{(returns['P9']['avg_5d']-returns['vanguard']['avg_5d'])*100:.2f}%)")

    if not has_value:
        print(f"    ✗ P9 收益未显著高于现有数据源 (需 >0.5% 优势)")
        print(f"    → P9 的跨周期物种逻辑可能未提供独立信号, 需重新思考核心逻辑")


if __name__ == "__main__":
    main()
