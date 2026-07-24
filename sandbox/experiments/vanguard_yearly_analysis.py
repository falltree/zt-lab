"""
Vanguard 年度分析 + 上榜天数后处理
==================================

功能:
  1. 为 vanguard_top20.parquet 补充 is_new / consecutive_days / total_days 列
  2. 按年度统计 Vanguard 提前预测 v2/v2.1 的覆盖率
  3. 按年度统计 Vanguard top20 的盈亏表现

用法:
    python3 sandbox/experiments/vanguard_yearly_analysis.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from datetime import date as date_type, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
VANGUARD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet"
V2_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"
V21_PATH = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
RAW_DAILY_PATH = PROJECT_ROOT / "storage" / "raw" / "daily"


# ============================================================
# Part 1: 上榜天数后处理
# ============================================================
def fix_listing_days():
    """为 vanguard_top20.parquet 补充上榜天数列"""
    print("=" * 60)
    print("Part 1: 补充 Vanguard 上榜天数")
    print("=" * 60)

    if not VANGUARD_PATH.exists():
        print("  ✗ vanguard_top20.parquet 不存在")
        return

    df = pl.read_parquet(str(VANGUARD_PATH))
    print(f"  原始记录数: {len(df)}")
    print(f"  日期范围: {df['date'].min()} ~ {df['date'].max()}")

    # 构建历史: symbol -> set(date_keys)
    history = {}
    trading_dates = set()
    for row in df.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        if sym not in history:
            history[sym] = set()
        history[sym].add(dk)
        trading_dates.add(dk)

    sorted_dates = sorted(trading_dates)

    # 为每行计算上榜天数
    is_new_list = []
    consecutive_list = []
    total_list = []

    for row in df.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]

        hist = history.get(sym, {dk})
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
            if x in hist:
                consecutive += 1
            else:
                break
        is_new_list.append(total == 1)
        consecutive_list.append(consecutive)
        total_list.append(total)

    df = df.with_columns([
        pl.Series("is_new", is_new_list),
        pl.Series("consecutive_days", consecutive_list),
        pl.Series("total_days", total_list),
    ])

    df.write_parquet(str(VANGUARD_PATH))
    print(f"  ✓ 已补充 is_new / consecutive_days / total_days 列")
    print(f"  首次上榜比例: {sum(is_new_list) / len(is_new_list) * 100:.1f}%")
    print(f"  平均连续上榜: {sum(consecutive_list) / len(consecutive_list):.1f} 天")
    print(f"  平均总上榜: {sum(total_list) / len(total_list):.1f} 天")


# ============================================================
# Part 2: 年度提前预测覆盖率
# ============================================================
def load_v2_predictions() -> pl.DataFrame:
    """加载 v2 预测数据"""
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
                date_val = date_type(int(d.name[:4]), int(d.name[4:6]), int(d.name[6:8]))
                for sym in df["symbol"].to_list():
                    records.append({"date": date_val, "symbol": sym})
            except Exception:
                pass
    if not records:
        return pl.DataFrame()
    return pl.DataFrame(records)


def load_v21_predictions() -> pl.DataFrame:
    """加载 v2.1 预测数据"""
    if not V21_PATH.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(V21_PATH))
    if "date" in df.columns:
        df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    return df.select(["date", "symbol"])


def get_top20_set(df: pl.DataFrame, target_date) -> set:
    """获取指定日期的 top20 股票集合"""
    if df.is_empty():
        return set()
    filtered = df.filter(pl.col("date") == target_date)
    return set(filtered["symbol"].to_list())


def analyze_yearly_coverage(vanguard_df, v2_df, v21_df):
    """按年度统计提前预测覆盖率"""
    print("\n" + "=" * 60)
    print("Part 2: 年度提前预测覆盖率")
    print("=" * 60)

    vg_dates = sorted(vanguard_df["date"].unique().to_list())
    v2_dates = sorted(v2_df["date"].unique().to_list()) if not v2_df.is_empty() else []
    v21_dates = sorted(v21_df["date"].unique().to_list()) if not v21_df.is_empty() else []

    # 按年分组
    years = sorted(set(d.year for d in vg_dates))

    print(f"\n  {'年份':<8} {'天数':<8} {'v2提前%':<12} {'v21提前%':<12} {'任一提前%':<12}")
    print(f"  {'─'*8} {'─'*8} {'─'*12} {'─'*12} {'─'*12}")

    for year in years:
        year_dates = [d for d in vg_dates if d.year == year]
        if not year_dates:
            continue

        v2_early = 0
        v21_early = 0
        any_early = 0
        total = 0

        for d in year_dates:
            vg_symbols = get_top20_set(vanguard_df, d)
            if not vg_symbols:
                continue
            total += 1

            # 检查 v2 在 T+1/T+2/T+3 是否有重叠
            v2_future = [bd for bd in v2_dates if bd > d][:3]
            v2_overlap = any(
                len(vg_symbols & get_top20_set(v2_df, fd)) > 0
                for fd in v2_future
            ) if v2_future else False

            # 检查 v2.1 在 T+1/T+2/T+3 是否有重叠
            v21_future = [bd for bd in v21_dates if bd > d][:3]
            v21_overlap = any(
                len(vg_symbols & get_top20_set(v21_df, fd)) > 0
                for fd in v21_future
            ) if v21_future else False

            if v2_overlap:
                v2_early += 1
            if v21_overlap:
                v21_early += 1
            if v2_overlap or v21_overlap:
                any_early += 1

        v2_pct = v2_early / total * 100 if total > 0 else 0
        v21_pct = v21_early / total * 100 if total > 0 else 0
        any_pct = any_early / total * 100 if total > 0 else 0

        print(f"  {year:<8} {total:<8} {v2_pct:<12.1f} {v21_pct:<12.1f} {any_pct:<12.1f}")

    # 详细统计：提前天数分布
    print(f"\n  提前天数分布 (Vanguard → v2/v2.1):")
    print(f"  {'年份':<8} {'提前1天':<12} {'提前2天':<12} {'提前3天':<12}")
    print(f"  {'─'*8} {'─'*12} {'─'*12} {'─'*12}")

    for year in years:
        year_dates = [d for d in vg_dates if d.year == year]
        lead1 = lead2 = lead3 = 0
        total = 0

        for d in year_dates:
            vg_symbols = get_top20_set(vanguard_df, d)
            if not vg_symbols:
                continue
            total += 1

            # 检查每个提前天数
            for lead, counter_idx in [(1, 1), (2, 2), (3, 3)]:
                v2_future = [bd for bd in v2_dates if bd > d][:lead]
                v21_future = [bd for bd in v21_dates if bd > d][:lead]
                v2_overlap = any(
                    len(vg_symbols & get_top20_set(v2_df, fd)) > 0
                    for fd in v2_future
                ) if v2_future else False
                v21_overlap = any(
                    len(vg_symbols & get_top20_set(v21_df, fd)) > 0
                    for fd in v21_future
                ) if v21_future else False

                if lead == 1 and (v2_overlap or v21_overlap):
                    lead1 += 1
                elif lead == 2 and (v2_overlap or v21_overlap):
                    lead2 += 1
                elif lead == 3 and (v2_overlap or v21_overlap):
                    lead3 += 1

        print(f"  {year:<8} {lead1:<12} {lead2:<12} {lead3:<12}")


# ============================================================
# Part 3: 年度盈亏统计
# ============================================================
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


def analyze_yearly_returns(vanguard_df):
    """按年度统计 Vanguard top20 盈亏"""
    print("\n" + "=" * 60)
    print("Part 3: 年度盈亏统计 (T+5 持有期)")
    print("=" * 60)

    vg_dates = sorted(vanguard_df["date"].unique().to_list())
    if not vg_dates:
        print("  ✗ 无数据")
        return

    # 加载收盘价（多加载一些用于 T+5）
    start = vg_dates[0]
    end = vg_dates[-1] + timedelta(days=30)
    close_df = load_close_prices(start, end)
    if close_df.is_empty():
        print("  ✗ 无收盘价数据")
        return

    all_trading_days = sorted(close_df["date"].unique().to_list())
    years = sorted(set(d.year for d in vg_dates))

    HOLD_DAYS = 5

    print(f"\n  {'年份':<8} {'天数':<8} {'平均收益%':<12} {'胜率%':<12} {'累计收益%':<14}")
    print(f"  {'─'*8} {'─'*8} {'─'*12} {'─'*12} {'─'*14}")

    for year in years:
        year_dates = [d for d in vg_dates if d.year == year]
        daily_returns = []

        for d in year_dates:
            vg_symbols = get_top20_set(vanguard_df, d)
            if not vg_symbols:
                continue

            # 找到 d 之后的第 HOLD_DAYS 个交易日
            future_days = [td for td in all_trading_days if td > d][:HOLD_DAYS]
            if len(future_days) < HOLD_DAYS:
                continue

            sell_date = future_days[-1]

            # 计算 T+0 和 T+HOLD_DAYS 的收盘价
            buy_prices = close_df.filter(
                (pl.col("date") == d) & pl.col("symbol").is_in(vg_symbols)
            ).select(["symbol", "close"])
            sell_prices = close_df.filter(
                (pl.col("date") == sell_date) & pl.col("symbol").is_in(vg_symbols)
            ).select(["symbol", "close"])

            if buy_prices.is_empty() or sell_prices.is_empty():
                continue

            merged = buy_prices.join(sell_prices, on="symbol", suffix="_sell")
            if merged.is_empty():
                continue

            # 计算每只股票的收益率，取平均
            merged = merged.with_columns(
                ((pl.col("close_sell") - pl.col("close")) / pl.col("close") * 100).alias("ret")
            )
            avg_ret = merged["ret"].mean()
            if avg_ret is not None:
                daily_returns.append(avg_ret)

        if not daily_returns:
            print(f"  {year:<8} {'N/A':<8} {'N/A':<12} {'N/A':<12} {'N/A':<14}")
            continue

        avg_ret = sum(daily_returns) / len(daily_returns)
        win_rate = sum(1 for r in daily_returns if r > 0) / len(daily_returns) * 100
        # 累计收益 = 产品 of (1 + r/100)
        cum = 1.0
        for r in daily_returns:
            cum *= (1 + r / 100)
        cum_ret = (cum - 1) * 100

        print(f"  {year:<8} {len(daily_returns):<8} {avg_ret:<12.2f} {win_rate:<12.1f} {cum_ret:<14.1f}")

    # 同时统计 T+10
    print(f"\n  T+10 持有期:")
    print(f"  {'年份':<8} {'天数':<8} {'平均收益%':<12} {'胜率%':<12} {'累计收益%':<14}")
    print(f"  {'─'*8} {'─'*8} {'─'*12} {'─'*12} {'─'*14}")

    HOLD_DAYS = 10
    for year in years:
        year_dates = [d for d in vg_dates if d.year == year]
        daily_returns = []

        for d in year_dates:
            vg_symbols = get_top20_set(vanguard_df, d)
            if not vg_symbols:
                continue

            future_days = [td for td in all_trading_days if td > d][:HOLD_DAYS]
            if len(future_days) < HOLD_DAYS:
                continue

            sell_date = future_days[-1]

            buy_prices = close_df.filter(
                (pl.col("date") == d) & pl.col("symbol").is_in(vg_symbols)
            ).select(["symbol", "close"])
            sell_prices = close_df.filter(
                (pl.col("date") == sell_date) & pl.col("symbol").is_in(vg_symbols)
            ).select(["symbol", "close"])

            if buy_prices.is_empty() or sell_prices.is_empty():
                continue

            merged = buy_prices.join(sell_prices, on="symbol", suffix="_sell")
            if merged.is_empty():
                continue

            merged = merged.with_columns(
                ((pl.col("close_sell") - pl.col("close")) / pl.col("close") * 100).alias("ret")
            )
            avg_ret = merged["ret"].mean()
            if avg_ret is not None:
                daily_returns.append(avg_ret)

        if not daily_returns:
            print(f"  {year:<8} {'N/A':<8} {'N/A':<12} {'N/A':<12} {'N/A':<14}")
            continue

        avg_ret = sum(daily_returns) / len(daily_returns)
        win_rate = sum(1 for r in daily_returns if r > 0) / len(daily_returns) * 100
        cum = 1.0
        for r in daily_returns:
            cum *= (1 + r / 100)
        cum_ret = (cum - 1) * 100

        print(f"  {year:<8} {len(daily_returns):<8} {avg_ret:<12.2f} {win_rate:<12.1f} {cum_ret:<14.1f}")


# ============================================================
# 主函数
# ============================================================
def main():
    # Part 1: 修复上榜天数
    fix_listing_days()

    # 加载数据
    if not VANGUARD_PATH.exists():
        print("✗ vanguard_top20.parquet 不存在")
        return

    vanguard_df = pl.read_parquet(str(VANGUARD_PATH))
    vanguard_df = vanguard_df.with_columns(pl.col("date").cast(pl.Date).alias("date"))

    v2_df = load_v2_predictions()
    v21_df = load_v21_predictions()

    print(f"\n数据概览:")
    print(f"  Vanguard: {len(vanguard_df)} 条, {vanguard_df['date'].n_unique()} 天")
    print(f"  V2: {len(v2_df)} 条, {v2_df['date'].n_unique() if not v2_df.is_empty() else 0} 天")
    print(f"  V2.1: {len(v21_df)} 条, {v21_df['date'].n_unique() if not v21_df.is_empty() else 0} 天")

    # Part 2: 年度覆盖率
    analyze_yearly_coverage(vanguard_df, v2_df, v21_df)

    # Part 3: 年度盈亏
    analyze_yearly_returns(vanguard_df)

    print("\n" + "=" * 60)
    print("分析完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
