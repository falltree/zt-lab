"""
三策略整体盈亏对比: v2 vs v2.1 vs Vanguard (2022-2026)
=====================================================

计算口径:
  - 对每个交易日 D, 取该日 top20 股票 (v2/v2.1/Vanguard)
  - 持有 N 个交易日后卖出 (T+N), 等权配置
  - 当日平均收益 = mean((close_{T+N} - close_T) / close_T) * 100
  - 累计收益 = product(1 + daily_avg_ret) - 1

输出:
  1. 年度盈亏对比表 (T+5 和 T+10)
  2. 全期累计收益对比
  3. 月度累计收益曲线 (用于观察趋势)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from datetime import date as date_type, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
V2_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"
V21_PATH = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
VANGUARD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet"
RAW_DAILY_PATH = PROJECT_ROOT / "storage" / "raw" / "daily"


def load_v2() -> pl.DataFrame:
    """加载 v2 预测"""
    records = []
    if V2_DIR.exists():
        for d in sorted(V2_DIR.iterdir()):
            if not d.is_dir() or not d.name.startswith("20") or len(d.name) != 8:
                continue
            top20_path = d / "top20.parquet"
            if not top20_path.exists():
                continue
            try:
                df = pl.read_parquet(str(top20_path), columns=["symbol"])
                # v2 top20 文件通常已按 rank 排序，取前20
                date_val = date_type(int(d.name[:4]), int(d.name[4:6]), int(d.name[6:8]))
                for sym in df["symbol"].to_list()[:20]:
                    records.append({"date": date_val, "symbol": sym})
            except Exception:
                pass
    if not records:
        return pl.DataFrame()
    return pl.DataFrame(records)


def load_v21() -> pl.DataFrame:
    """加载 v2.1 预测"""
    if not V21_PATH.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(V21_PATH))
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    # 只取 rank <= 20
    if "rank" in df.columns:
        df = df.filter(pl.col("rank") <= 20)
    return df.select(["date", "symbol"])


def load_vanguard() -> pl.DataFrame:
    """加载 Vanguard 预测"""
    if not VANGUARD_PATH.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(VANGUARD_PATH))
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    if "rank" in df.columns:
        df = df.filter(pl.col("rank") <= 20)
    return df.select(["date", "symbol"])


def load_close_prices(start_date, end_date) -> pl.DataFrame:
    """加载日线收盘价"""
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
        if file_date >= date_type(start_date.year, start_date.month, 1) and \
           file_date <= date_type(end_date.year, end_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f), columns=["symbol", "date", "close"]))
            except Exception:
                pass
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    return df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))


def compute_strategy_returns(pred_df: pl.DataFrame, close_df: pl.DataFrame,
                              trading_days: list, hold_days: int) -> dict:
    """计算策略收益

    Returns:
        {
            "per_day": [{date, avg_ret, win_rate, n_stocks}, ...],
            "by_year": {year: {avg_ret, win_rate, cum_ret, n_days}},
            "overall_cum": float,
            "overall_avg_ret": float,
            "overall_win_rate": float,
        }
    """
    if pred_df.is_empty():
        return {"per_day": [], "by_year": {}, "overall_cum": 0, "overall_avg_ret": 0, "overall_win_rate": 0}

    # 按 date 分组获取每日选股
    pred_by_date = {}
    for row in pred_df.group_by("date").agg(pl.col("symbol").alias("symbols")).iter_rows(named=True):
        pred_by_date[row["date"]] = set(row["symbols"])

    per_day = []
    for d in sorted(pred_by_date.keys()):
        syms = pred_by_date[d]
        if not syms:
            continue

        # 找到 d 之后的第 hold_days 个交易日
        future_days = [td for td in trading_days if td > d][:hold_days]
        if len(future_days) < hold_days:
            continue
        sell_date = future_days[-1]

        buy_prices = close_df.filter(
            (pl.col("date") == d) & pl.col("symbol").is_in(syms)
        ).select(["symbol", "close"])
        sell_prices = close_df.filter(
            (pl.col("date") == sell_date) & pl.col("symbol").is_in(syms)
        ).select(["symbol", "close"]).rename({"close": "close_sell"})

        merged = buy_prices.join(sell_prices, on="symbol", how="inner")
        if merged.is_empty():
            continue

        merged = merged.with_columns(
            ((pl.col("close_sell") - pl.col("close")) / pl.col("close") * 100).alias("ret")
        )
        avg_ret = float(merged["ret"].mean()) if merged.height > 0 else 0.0
        win_rate = float((merged["ret"] > 0).sum() / merged.height * 100) if merged.height > 0 else 0.0

        per_day.append({
            "date": d,
            "avg_ret": avg_ret,
            "win_rate": win_rate,
            "n_stocks": merged.height,
        })

    # 按年统计
    by_year = defaultdict(lambda: {"rets": [], "n_days": 0})
    for r in per_day:
        y = r["date"].year
        by_year[y]["rets"].append(r["avg_ret"])
        by_year[y]["n_days"] += 1

    year_stats = {}
    for y, d in sorted(by_year.items()):
        rets = d["rets"]
        if not rets:
            continue
        avg = sum(rets) / len(rets)
        win = sum(1 for r in rets if r > 0) / len(rets) * 100
        cum = 1.0
        for r in rets:
            cum *= (1 + r / 100)
        year_stats[y] = {
            "avg_ret": avg,
            "win_rate": win,
            "cum_ret": (cum - 1) * 100,
            "n_days": d["n_days"],
        }

    # 全期
    all_rets = [r["avg_ret"] for r in per_day]
    overall_cum = 1.0
    for r in all_rets:
        overall_cum *= (1 + r / 100)
    overall_avg = sum(all_rets) / len(all_rets) if all_rets else 0
    overall_win = sum(1 for r in all_rets if r > 0) / len(all_rets) * 100 if all_rets else 0

    return {
        "per_day": per_day,
        "by_year": year_stats,
        "overall_cum": (overall_cum - 1) * 100,
        "overall_avg_ret": overall_avg,
        "overall_win_rate": overall_win,
        "n_days": len(per_day),
    }


def main():
    print("=" * 80)
    print("三策略整体盈亏对比: v2 vs v2.1 vs Vanguard (2022-2026)")
    print("=" * 80)

    v2_df = load_v2()
    v21_df = load_v21()
    vg_df = load_vanguard()

    print(f"\n数据概览:")
    print(f"  v2:       {len(v2_df):>6} 条, {v2_df['date'].n_unique() if not v2_df.is_empty() else 0:>4} 天")
    print(f"  v2.1:     {len(v21_df):>6} 条, {v21_df['date'].n_unique() if not v21_df.is_empty() else 0:>4} 天")
    print(f"  Vanguard: {len(vg_df):>6} 条, {vg_df['date'].n_unique() if not vg_df.is_empty() else 0:>4} 天")

    # 加载收盘价 (覆盖 2022-01-01 ~ 2026-07-31 多加载一些用于 T+10)
    start = date_type(2022, 1, 1)
    end = date_type(2026, 7, 31)
    print(f"\n加载收盘价 {start} ~ {end} ...")
    close_df = load_close_prices(start, end)
    if close_df.is_empty():
        print("  ✗ 无收盘价数据")
        return
    print(f"  收盘价: {len(close_df)} 条, {close_df['date'].n_unique()} 个交易日")

    trading_days = sorted(close_df["date"].unique().to_list())

    # T+5
    print("\n" + "=" * 80)
    print("T+5 持有期对比")
    print("=" * 80)
    print(f"\n  {'年份':<6} {'v2 平均% / 胜率% / 累计%':<35} {'v2.1 平均% / 胜率% / 累计%':<35} {'VG 平均% / 胜率% / 累计%':<35}")
    print(f"  {'─'*6} {'─'*35} {'─'*35} {'─'*35}")

    v2_stats = compute_strategy_returns(v2_df, close_df, trading_days, hold_days=5)
    v21_stats = compute_strategy_returns(v21_df, close_df, trading_days, hold_days=5)
    vg_stats = compute_strategy_returns(vg_df, close_df, trading_days, hold_days=5)

    all_years = sorted(set(list(v2_stats["by_year"].keys()) +
                          list(v21_stats["by_year"].keys()) +
                          list(vg_stats["by_year"].keys())))
    for y in all_years:
        v2y = v2_stats["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})
        v21y = v21_stats["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})
        vgy = vg_stats["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})

        v2_str = f"{v2y['avg_ret']:>6.2f} / {v2y['win_rate']:>5.1f} / {v2y['cum_ret']:>7.1f} ({v2y['n_days']:>3}d)"
        v21_str = f"{v21y['avg_ret']:>6.2f} / {v21y['win_rate']:>5.1f} / {v21y['cum_ret']:>7.1f} ({v21y['n_days']:>3}d)"
        vg_str = f"{vgy['avg_ret']:>6.2f} / {vgy['win_rate']:>5.1f} / {vgy['cum_ret']:>7.1f} ({vgy['n_days']:>3}d)"
        print(f"  {y:<6} {v2_str:<35} {v21_str:<35} {vg_str:<35}")

    print(f"\n  {'全期':<6} {v2_stats['overall_avg_ret']:>6.2f} / {v2_stats['overall_win_rate']:>5.1f} / {v2_stats['overall_cum']:>7.1f} ({v2_stats['n_days']:>3}d)"
          f" {v21_stats['overall_avg_ret']:>6.2f} / {v21_stats['overall_win_rate']:>5.1f} / {v21_stats['overall_cum']:>7.1f} ({v21_stats['n_days']:>3}d)"
          f" {vg_stats['overall_avg_ret']:>6.2f} / {vg_stats['overall_win_rate']:>5.1f} / {vg_stats['overall_cum']:>7.1f} ({vg_stats['n_days']:>3}d)")

    # T+10
    print("\n" + "=" * 80)
    print("T+10 持有期对比")
    print("=" * 80)
    print(f"\n  {'年份':<6} {'v2 平均% / 胜率% / 累计%':<35} {'v2.1 平均% / 胜率% / 累计%':<35} {'VG 平均% / 胜率% / 累计%':<35}")
    print(f"  {'─'*6} {'─'*35} {'─'*35} {'─'*35}")

    v2_stats10 = compute_strategy_returns(v2_df, close_df, trading_days, hold_days=10)
    v21_stats10 = compute_strategy_returns(v21_df, close_df, trading_days, hold_days=10)
    vg_stats10 = compute_strategy_returns(vg_df, close_df, trading_days, hold_days=10)

    all_years = sorted(set(list(v2_stats10["by_year"].keys()) +
                          list(v21_stats10["by_year"].keys()) +
                          list(vg_stats10["by_year"].keys())))
    for y in all_years:
        v2y = v2_stats10["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})
        v21y = v21_stats10["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})
        vgy = vg_stats10["by_year"].get(y, {"avg_ret": 0, "win_rate": 0, "cum_ret": 0, "n_days": 0})

        v2_str = f"{v2y['avg_ret']:>6.2f} / {v2y['win_rate']:>5.1f} / {v2y['cum_ret']:>7.1f} ({v2y['n_days']:>3}d)"
        v21_str = f"{v21y['avg_ret']:>6.2f} / {v21y['win_rate']:>5.1f} / {v21y['cum_ret']:>7.1f} ({v21y['n_days']:>3}d)"
        vg_str = f"{vgy['avg_ret']:>6.2f} / {vgy['win_rate']:>5.1f} / {vgy['cum_ret']:>7.1f} ({vgy['n_days']:>3}d)"
        print(f"  {y:<6} {v2_str:<35} {v21_str:<35} {vg_str:<35}")

    print(f"\n  {'全期':<6} {v2_stats10['overall_avg_ret']:>6.2f} / {v2_stats10['overall_win_rate']:>5.1f} / {v2_stats10['overall_cum']:>7.1f} ({v2_stats10['n_days']:>3}d)"
          f" {v21_stats10['overall_avg_ret']:>6.2f} / {v21_stats10['overall_win_rate']:>5.1f} / {v21_stats10['overall_cum']:>7.1f} ({v21_stats10['n_days']:>3}d)"
          f" {vg_stats10['overall_avg_ret']:>6.2f} / {vg_stats10['overall_win_rate']:>5.1f} / {vg_stats10['overall_cum']:>7.1f} ({vg_stats10['n_days']:>3}d)")

    # 总结
    print("\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    print(f"\n  T+5 累计收益:")
    print(f"    v2:       {v2_stats['overall_cum']:>+8.1f}%")
    print(f"    v2.1:     {v21_stats['overall_cum']:>+8.1f}%")
    print(f"    Vanguard: {vg_stats['overall_cum']:>+8.1f}%")
    print(f"\n  T+10 累计收益:")
    print(f"    v2:       {v2_stats10['overall_cum']:>+8.1f}%")
    print(f"    v2.1:     {v21_stats10['overall_cum']:>+8.1f}%")
    print(f"    Vanguard: {vg_stats10['overall_cum']:>+8.1f}%")

    # 谁赢
    print(f"\n  排名 (T+5 累计): ", end="")
    ranking = sorted([("v2", v2_stats['overall_cum']),
                      ("v2.1", v21_stats['overall_cum']),
                      ("Vanguard", vg_stats['overall_cum'])],
                     key=lambda x: x[1], reverse=True)
    print(" > ".join(f"{n} ({v:+.1f}%)" for n, v in ranking))


if __name__ == "__main__":
    main()
