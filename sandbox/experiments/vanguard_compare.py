"""
Vanguard 物种 vs v2/v2.1 覆盖率对比工具

核心逻辑：
- 对于每个日期 D，取 Vanguard T+0 的 top20
- 对于 v2/v2.1，取 T+1、T+2、T+3 的 top20
- 计算 Vanguard T+0 与 v2/v2.1 T+1/T+2/T+3 的重叠率
- 目标：覆盖率 >= 60%

用法:
    python3 sandbox/experiments/vanguard_compare.py [--start-date 2026-04-01] [--end-date 2026-06-26]
"""
import sys
from datetime import date as date_type, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
VANGUARD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet"
V2_PATH = PROJECT_ROOT / "storage" / "predictions" / "civilization" / "top20_all.parquet"
V21_PATH = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
RAW_DAILY_PATH = PROJECT_ROOT / "storage" / "raw" / "daily"


def load_predictions(path: Path, label: str) -> pl.DataFrame:
    """加载预测结果，返回 [date, symbol, rank]"""
    if not path.exists():
        print(f"  ✗ {label} 数据不存在: {path}")
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    # 统一日期列
    if "date" not in df.columns:
        print(f"  ✗ {label} 缺少 date 列")
        return pl.DataFrame()
    # 确保日期格式统一
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    return df.select(["date", "symbol", "rank"] if "rank" in df.columns else ["date", "symbol"])


def get_top20_symbols(df: pl.DataFrame, target_date: date_type) -> set:
    """获取指定日期的 top20 股票集合"""
    if df.is_empty():
        return set()
    filtered = df.filter(pl.col("date") == target_date)
    if filtered.is_empty():
        return set()
    if "rank" in filtered.columns:
        filtered = filtered.filter(pl.col("rank") <= 20)
    else:
        filtered = filtered.head(20)
    return set(filtered["symbol"].to_list())


def get_trading_days(vanguard_df: pl.DataFrame) -> list:
    """获取 Vanguard replay 的交易日列表（排序）"""
    if vanguard_df.is_empty():
        return []
    dates = vanguard_df["date"].unique().sort().to_list()
    return dates


def compute_coverage(vanguard_df: pl.DataFrame, baseline_df: pl.DataFrame,
                     baseline_label: str, max_lookahead: int = 3) -> dict:
    """计算 Vanguard T+0 与 baseline T+1/T+2/T+3 的重叠率

    Args:
        vanguard_df: Vanguard 预测结果
        baseline_df: v2 或 v2.1 的预测结果
        baseline_label: "v2" 或 "v2.1"
        max_lookahead: 最大前看天数

    Returns:
        {
            "per_day": [{date, vanguard_top20, baseline_t1, overlap_t1, ...}, ...],
            "avg_overlap_t1": float,
            "avg_overlap_t2": float,
            "avg_overlap_t3": float,
            "avg_overlap_any": float,  # T+1 或 T+2 或 T+3 任一重叠
        }
    """
    trading_days = get_trading_days(vanguard_df)
    if not trading_days:
        return {}

    # 获取 baseline 的所有交易日（用于查找 T+N 交易日）
    if baseline_df.is_empty():
        return {}
    baseline_dates = sorted(baseline_df["date"].unique().to_list())

    per_day = []
    overlaps_t1 = []
    overlaps_t2 = []
    overlaps_t3 = []
    overlaps_any = []

    for i, d in enumerate(trading_days):
        vanguard_symbols = get_top20_symbols(vanguard_df, d)
        if not vanguard_symbols:
            continue

        # 找到 d 在 baseline_dates 中的位置，取后续 T+1/T+2/T+3 交易日
        future_baseline_dates = [bd for bd in baseline_dates if bd > d][:max_lookahead]

        overlaps = {}
        for j, fd in enumerate(future_baseline_dates):
            baseline_symbols = get_top20_symbols(baseline_df, fd)
            if baseline_symbols:
                overlap = len(vanguard_symbols & baseline_symbols)
                overlaps[f"t{j+1}"] = overlap / len(vanguard_symbols) if vanguard_symbols else 0
            else:
                overlaps[f"t{j+1}"] = 0

        # 任意一天重叠
        any_overlap_symbols = set()
        for fd in future_baseline_dates:
            any_overlap_symbols |= get_top20_symbols(baseline_df, fd)
        overlap_any = len(vanguard_symbols & any_overlap_symbols) / len(vanguard_symbols) if vanguard_symbols else 0

        per_day.append({
            "date": str(d),
            "vanguard_n": len(vanguard_symbols),
            f"{baseline_label}_t1": overlaps.get("t1", 0),
            f"{baseline_label}_t2": overlaps.get("t2", 0),
            f"{baseline_label}_t3": overlaps.get("t3", 0),
            f"{baseline_label}_any": overlap_any,
            "vanguard_top10": list(vanguard_symbols)[:10],  # 前10只用于展示
        })

        if "t1" in overlaps:
            overlaps_t1.append(overlaps["t1"])
        if "t2" in overlaps:
            overlaps_t2.append(overlaps["t2"])
        if "t3" in overlaps:
            overlaps_t3.append(overlaps["t3"])
        overlaps_any.append(overlap_any)

    return {
        "per_day": per_day,
        "avg_overlap_t1": sum(overlaps_t1) / len(overlaps_t1) if overlaps_t1 else 0,
        "avg_overlap_t2": sum(overlaps_t2) / len(overlaps_t2) if overlaps_t2 else 0,
        "avg_overlap_t3": sum(overlaps_t3) / len(overlaps_t3) if overlaps_t3 else 0,
        "avg_overlap_any": sum(overlaps_any) / len(overlaps_any) if overlaps_any else 0,
        "n_days": len(per_day),
    }


def load_close_prices(start_date: date_type, end_date: date_type) -> pl.DataFrame:
    """加载 raw daily close 数据"""
    dfs = []
    for f in sorted(RAW_DAILY_PATH.glob("**/data.parquet")):
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
            if p.startswith("month="):
                month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f), columns=["symbol", "date", "close"]))
            except Exception:
                pass
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    return df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))


def compute_returns(vanguard_df: pl.DataFrame, hold_days: int = 5) -> dict:
    """计算 Vanguard top20 的 T+0→T+hold_days 平均收益率

    用于评估收益表现（目标3）
    """
    trading_days = get_trading_days(vanguard_df)
    if not trading_days:
        return {}

    # 加载 close 数据（从第一天到最后一天+hold_days）
    start = trading_days[0]
    end = trading_days[-1] + timedelta(days=hold_days * 3)  # 多加载一些
    close_df = load_close_prices(start, end)
    if close_df.is_empty():
        return {}

    # 获取所有交易日（从 close 数据中提取）
    all_trading_days = sorted(close_df["date"].unique().to_list())

    per_day_returns = []
    for i, d in enumerate(trading_days):
        vanguard_symbols = get_top20_symbols(vanguard_df, d)
        if not vanguard_symbols:
            continue

        # 找到 d 之后的第 hold_days 个交易日
        future_days = [td for td in all_trading_days if td > d][:hold_days]
        if len(future_days) < hold_days:
            continue
        exit_date = future_days[-1]

        # 获取买入日和卖出日的 close
        entry_prices = close_df.filter(
            (pl.col("date") == d) & (pl.col("symbol").is_in(list(vanguard_symbols)))
        ).select(["symbol", "close"]).rename({"close": "entry_close"})

        exit_prices = close_df.filter(
            (pl.col("date") == exit_date) & (pl.col("symbol").is_in(list(vanguard_symbols)))
        ).select(["symbol", "close"]).rename({"close": "exit_close"})

        merged = entry_prices.join(exit_prices, on="symbol", how="inner")
        if merged.is_empty():
            continue

        merged = merged.with_columns(
            ((pl.col("exit_close") - pl.col("entry_close")) / pl.col("entry_close")).alias("ret")
        )
        avg_ret = merged["ret"].mean()
        median_ret = merged["ret"].median()
        win_rate = (merged["ret"] > 0).sum() / len(merged)

        per_day_returns.append({
            "date": str(d),
            "avg_ret": float(avg_ret) if avg_ret is not None else 0,
            "median_ret": float(median_ret) if median_ret is not None else 0,
            "win_rate": float(win_rate),
            "n_stocks": len(merged),
        })

    if not per_day_returns:
        return {}

    avg_rets = [d["avg_ret"] for d in per_day_returns]
    win_rates = [d["win_rate"] for d in per_day_returns]

    # 计算累计收益（每天等权持仓）
    cumulative = 1.0
    for r in avg_rets:
        cumulative *= (1 + r)

    return {
        "per_day": per_day_returns,
        "avg_daily_ret": sum(avg_rets) / len(avg_rets),
        "avg_win_rate": sum(win_rates) / len(win_rates),
        "cumulative_ret": cumulative - 1,
        "n_days": len(per_day_returns),
        "hold_days": hold_days,
    }


def compute_early_prediction(vanguard_df: pl.DataFrame, baseline_df: pl.DataFrame,
                             baseline_label: str, max_lookahead: int = 3) -> dict:
    """计算提前预测率

    提前预测 = Vanguard T+0 选了X, baseline T+0 没选X, baseline T+1/T+2/T+3 选了X

    Returns:
        {
            "total_vanguard_picks": int,     # Vanguard 总选股数
            "early_picks": int,              # 提前预测数
            "early_rate": float,             # 提前预测率
            "ahead_1d": int,                 # 提前1天
            "ahead_2d": int,                 # 提前2天
            "ahead_3d": int,                 # 提前3天
            "examples": list,                # 示例案例
        }
    """
    trading_days = get_trading_days(vanguard_df)
    if not trading_days or baseline_df.is_empty():
        return {}

    baseline_dates = sorted(baseline_df["date"].unique().to_list())

    total_picks = 0
    early_picks = 0
    ahead_1d = ahead_2d = ahead_3d = 0
    examples = []

    for d in trading_days:
        vg_syms = get_top20_symbols(vanguard_df, d)
        if not vg_syms:
            continue
        baseline_today = get_top20_symbols(baseline_df, d)
        future_dates = [bd for bd in baseline_dates if bd > d][:max_lookahead]

        # 收集未来 baseline 选股
        future_syms_by_day = {}
        for i, fd in enumerate(future_dates, 1):
            future_syms_by_day[i] = get_top20_symbols(baseline_df, fd)

        for sym in vg_syms:
            total_picks += 1
            if sym in baseline_today:
                continue  # baseline 当天已选，不算提前
            # 检查是否在 T+1/T+2/T+3 被选中
            for ahead_days, future_syms in future_syms_by_day.items():
                if sym in future_syms:
                    early_picks += 1
                    if ahead_days == 1:
                        ahead_1d += 1
                    elif ahead_days == 2:
                        ahead_2d += 1
                    elif ahead_days == 3:
                        ahead_3d += 1
                    if len(examples) < 20:
                        examples.append({
                            "date": str(d), "symbol": sym,
                            "ahead": ahead_days,
                            "v2_date": str(future_dates[ahead_days - 1]) if ahead_days <= len(future_dates) else "",
                        })
                    break

    return {
        "total_vanguard_picks": total_picks,
        "early_picks": early_picks,
        "early_rate": early_picks / total_picks if total_picks > 0 else 0,
        "ahead_1d": ahead_1d,
        "ahead_2d": ahead_2d,
        "ahead_3d": ahead_3d,
        "examples": examples,
    }


def _compute_union_coverage(vanguard_df: pl.DataFrame, v2_df: pl.DataFrame,
                            v21_df: pl.DataFrame, max_lookahead: int = 3) -> float:
    """计算 Vanguard T+0 vs (v2 T+1~T+3) ∪ (v2.1 T+1~T+3) 的合并覆盖率"""
    trading_days = get_trading_days(vanguard_df)
    if not trading_days:
        return 0.0
    v2_dates = sorted(v2_df["date"].unique().to_list())
    v21_dates = sorted(v21_df["date"].unique().to_list())

    overlaps = []
    for d in trading_days:
        vg_syms = get_top20_symbols(vanguard_df, d)
        if not vg_syms:
            continue
        # v2 future symbols
        v2_future = [bd for bd in v2_dates if bd > d][:max_lookahead]
        v2_syms = set()
        for fd in v2_future:
            v2_syms |= get_top20_symbols(v2_df, fd)
        # v2.1 future symbols
        v21_future = [bd for bd in v21_dates if bd > d][:max_lookahead]
        v21_syms = set()
        for fd in v21_future:
            v21_syms |= get_top20_symbols(v21_df, fd)
        # union
        union = v2_syms | v21_syms
        if union:
            overlaps.append(len(vg_syms & union) / len(vg_syms))
    return sum(overlaps) / len(overlaps) if overlaps else 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Vanguard vs v2/v2.1 覆盖率对比")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--hold-days", type=int, default=5, help="持仓天数（收益评估）")
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f" Vanguard (先锋突破前夜) vs v2/v2.1 覆盖率与收益对比")
    print(f"{'='*70}")

    # 加载数据
    vanguard_df = load_predictions(VANGUARD_PATH, "Vanguard")
    v2_df = load_predictions(V2_PATH, "v2")
    v21_df = load_predictions(V21_PATH, "v2.1")

    if vanguard_df.is_empty():
        print("\n  ✗ Vanguard 数据为空，请先运行 vanguard-replay")
        return

    # 日期过滤
    if args.start_date:
        sd = date_type.fromisoformat(args.start_date)
        vanguard_df = vanguard_df.filter(pl.col("date") >= sd)
    if args.end_date:
        ed = date_type.fromisoformat(args.end_date)
        vanguard_df = vanguard_df.filter(pl.col("date") <= ed)

    vanguard_dates = get_trading_days(vanguard_df)
    print(f"\n  Vanguard 日期范围: {vanguard_dates[0]} ~ {vanguard_dates[-1]} ({len(vanguard_dates)} 天)")
    print(f"  v2 数据: {v2_df.height} 行" if not v2_df.is_empty() else "  v2 数据: 无")
    print(f"  v2.1 数据: {v21_df.height} 行" if not v21_df.is_empty() else "  v2.1 数据: 无")

    # 1. 覆盖率对比
    print(f"\n{'='*70}")
    print(f" [1] 覆盖率对比 (Vanguard T+0 vs v2/v2.1 T+1/T+2/T+3)")
    print(f"{'='*70}")

    if not v2_df.is_empty():
        v2_cov = compute_coverage(vanguard_df, v2_df, "v2")
        if v2_cov:
            print(f"\n  Vanguard vs v2 ({v2_cov['n_days']} 天):")
            print(f"    T+1 平均重叠率: {v2_cov['avg_overlap_t1']:.1%}")
            print(f"    T+2 平均重叠率: {v2_cov['avg_overlap_t2']:.1%}")
            print(f"    T+3 平均重叠率: {v2_cov['avg_overlap_t3']:.1%}")
            print(f"    T+1~T+3 任一重叠: {v2_cov['avg_overlap_any']:.1%}  ← 目标 >= 60%")

    if not v21_df.is_empty():
        v21_cov = compute_coverage(vanguard_df, v21_df, "v2.1")
        if v21_cov:
            print(f"\n  Vanguard vs v2.1 ({v21_cov['n_days']} 天):")
            print(f"    T+1 平均重叠率: {v21_cov['avg_overlap_t1']:.1%}")
            print(f"    T+2 平均重叠率: {v21_cov['avg_overlap_t2']:.1%}")
            print(f"    T+3 平均重叠率: {v21_cov['avg_overlap_t3']:.1%}")
            print(f"    T+1~T+3 任一重叠: {v21_cov['avg_overlap_any']:.1%}  ← 目标 >= 60%")

    # 2. 每日详情（前10天）
    if not v2_df.is_empty():
        v2_cov = compute_coverage(vanguard_df, v2_df, "v2")
        if v2_cov and v2_cov["per_day"]:
            print(f"\n  每日详情 (前10天, Vanguard vs v2):")
            print(f"  {'日期':<12} {'v2 T+1':>8} {'v2 T+2':>8} {'v2 T+3':>8} {'v2 any':>8}")
            for d in v2_cov["per_day"][:10]:
                print(f"  {d['date']:<12} {d['v2_t1']:>7.1%} {d['v2_t2']:>7.1%} {d['v2_t3']:>7.1%} {d['v2_any']:>7.1%}")

    # 2b. 合并覆盖率 (v2 + v2.1 union)
    if not v2_df.is_empty() and not v21_df.is_empty():
        union_cov = _compute_union_coverage(vanguard_df, v2_df, v21_df)
        if union_cov:
            print(f"\n  Vanguard vs v2+v2.1 合并覆盖率 (T+1~T+3 任一): {union_cov:.1%}  ← 目标 >= 60%")

    # 2c. 提前预测率
    print(f"\n{'='*70}")
    print(f" [1b] 提前预测率 (Vanguard T+0选出, v2/v2.1 T+0未选, T+1~T+3才选)")
    print(f"{'='*70}")

    if not v2_df.is_empty():
        v2_early = compute_early_prediction(vanguard_df, v2_df, "v2")
        if v2_early:
            print(f"\n  Vanguard vs v2 提前预测:")
            print(f"    总选股数: {v2_early['total_vanguard_picks']}")
            print(f"    提前预测数: {v2_early['early_picks']}")
            print(f"    提前预测率: {v2_early['early_rate']:.1%}  ← 目标 >= 20%")
            print(f"    其中: 提前1天={v2_early['ahead_1d']}, 提前2天={v2_early['ahead_2d']}, 提前3天={v2_early['ahead_3d']}")

    if not v21_df.is_empty():
        v21_early = compute_early_prediction(vanguard_df, v21_df, "v2.1")
        if v21_early:
            print(f"\n  Vanguard vs v2.1 提前预测:")
            print(f"    总选股数: {v21_early['total_vanguard_picks']}")
            print(f"    提前预测数: {v21_early['early_picks']}")
            print(f"    提前预测率: {v21_early['early_rate']:.1%}  ← 目标 >= 20%")
            print(f"    其中: 提前1天={v21_early['ahead_1d']}, 提前2天={v21_early['ahead_2d']}, 提前3天={v21_early['ahead_3d']}")

    # 3. 收益对比
    print(f"\n{'='*70}")
    print(f" [2] 收益对比 (Vanguard top20 持仓 {args.hold_days} 天)")
    print(f"{'='*70}")

    vanguard_ret = compute_returns(vanguard_df, hold_days=args.hold_days)
    if vanguard_ret:
        print(f"\n  Vanguard ({vanguard_ret['n_days']} 天, 持仓 {vanguard_ret['hold_days']} 天):")
        print(f"    日均收益: {vanguard_ret['avg_daily_ret']:.2%}")
        print(f"    平均胜率: {vanguard_ret['avg_win_rate']:.1%}")
        print(f"    累计收益: {vanguard_ret['cumulative_ret']:.2%}")

    # v2 收益对比
    if not v2_df.is_empty():
        # 过滤 v2 到相同日期范围
        v2_filtered = v2_df.filter(
            (pl.col("date") >= vanguard_dates[0]) & (pl.col("date") <= vanguard_dates[-1])
        )
        v2_ret = compute_returns(v2_filtered, hold_days=args.hold_days)
        if v2_ret:
            print(f"\n  v2 ({v2_ret['n_days']} 天, 持仓 {v2_ret['hold_days']} 天):")
            print(f"    日均收益: {v2_ret['avg_daily_ret']:.2%}")
            print(f"    平均胜率: {v2_ret['avg_win_rate']:.1%}")
            print(f"    累计收益: {v2_ret['cumulative_ret']:.2%}")

    # v2.1 收益对比
    if not v21_df.is_empty():
        v21_filtered = v21_df.filter(
            (pl.col("date") >= vanguard_dates[0]) & (pl.col("date") <= vanguard_dates[-1])
        )
        v21_ret = compute_returns(v21_filtered, hold_days=args.hold_days)
        if v21_ret:
            print(f"\n  v2.1 ({v21_ret['n_days']} 天, 持仓 {v21_ret['hold_days']} 天):")
            print(f"    日均收益: {v21_ret['avg_daily_ret']:.2%}")
            print(f"    平均胜率: {v21_ret['avg_win_rate']:.1%}")
            print(f"    累计收益: {v21_ret['cumulative_ret']:.2%}")

    print(f"\n{'='*70}")
    print()


if __name__ == "__main__":
    main()
