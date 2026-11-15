"""V型反转 V6 vs V7 对比验证

对比 V6 (多维度z-score评分+硬过滤) vs V7 (状态变化条件) 的 T+5 收益表现

用法: python3 sandbox/experiments/vtype_v6_v7_compare.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
from datetime import date, timedelta
from pathlib import Path


def load_closes(symbols: set, start: date, end: date) -> pl.DataFrame:
    """从通达信raw daily加载收盘价"""
    raw = Path("/home/falltree/tdxraw/daily")
    frames = []
    for sf in raw.glob("*.txt"):
        name = sf.name
        if "#" not in name:
            continue
        sym = name.split("#")[1].replace(".txt", "")
        if sym not in symbols:
            continue
        try:
            df = pl.read_csv(
                str(sf), skip_rows=2, encoding="gbk",
                separator=",", has_header=False,
                new_columns=["date", "open", "high", "low", "close", "volume", "amount"]
            )
            df = df.with_columns([
                pl.lit(sym).alias("symbol"),
                pl.col("date").str.strptime(pl.Date, "%Y/%m/%d", strict=False)
            ])
            df = df.filter(pl.col("date").is_not_null())
            df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
            if df.height > 0:
                frames.append(df.select(["date", "symbol", "close"]))
        except Exception:
            pass
    return pl.concat(frames) if frames else pl.DataFrame()


def compute_t5_returns(picks_df: pl.DataFrame, closes: pl.DataFrame) -> pl.DataFrame:
    """计算每个选股的T+5收益"""
    if picks_df.is_empty():
        return pl.DataFrame()

    # 确保date列是Date类型
    if picks_df["date"].dtype != pl.Date:
        picks_df = picks_df.with_columns(pl.col("date").cast(pl.Date))

    # join收盘价
    picks_with_close = picks_df.select(["date", "symbol", "rank", "score"]).join(
        closes.select(["date", "symbol", "close"]),
        on=["date", "symbol"], how="inner"
    )

    # 计算T+5收盘价
    closes_sorted = closes.sort(["symbol", "date"])
    closes_sorted = closes_sorted.with_columns(
        pl.col("close").shift(-5).over("symbol").alias("close_t5")
    )

    picks_with_t5 = picks_with_close.join(
        closes_sorted.select(["date", "symbol", "close_t5"]),
        on=["date", "symbol"], how="inner"
    )

    picks_with_t5 = picks_with_t5.with_columns(
        ((pl.col("close_t5") - pl.col("close")) / pl.col("close")).alias("ret_t5")
    )
    picks_with_t5 = picks_with_t5.filter(pl.col("ret_t5").is_not_null())

    return picks_with_t5


def print_stats(label: str, df: pl.DataFrame):
    """打印收益统计"""
    if df.is_empty():
        print(f"\n  {label}: 无数据")
        return

    n = df.height
    n_days = df["date"].n_unique()
    mean_ret = df["ret_t5"].mean()
    median_ret = df["ret_t5"].median()
    win_rate = (df["ret_t5"] > 0).mean()
    up5 = (df["ret_t5"] > 0.05).mean()
    dn5 = (df["ret_t5"] < -0.05).mean()
    std_ret = df["ret_t5"].std()

    print(f"\n  {label}:")
    print(f"    选股数: {n} 只, {n_days} 天")
    print(f"    T+5均值: {mean_ret:+.2%}")
    print(f"    T+5中位数: {median_ret:+.2%}")
    print(f"    T+5标准差: {std_ret:.2%}")
    print(f"    胜率: {win_rate:.1%}")
    print(f"    涨>5%: {up5:.1%}")
    print(f"    跌>5%: {dn5:.1%}")

    # 按年统计
    df = df.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        df.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_picks"),
            pl.col("ret_t5").mean().alias("mean_ret"),
            (pl.col("ret_t5") > 0).mean().alias("win_rate"),
            (pl.col("ret_t5") > 0.05).mean().alias("up5"),
            (pl.col("ret_t5") < -0.05).mean().alias("dn5"),
        ])
        .sort("year")
    )
    print(f"\n    按年统计:")
    print(f"    {'year':<6} {'days':>6} {'picks':>7} {'mean':>8} {'win':>7} {'up5':>7} {'dn5':>7}")
    for row in year_stats.iter_rows(named=True):
        print(f"    {row['year']:<6} {row['n_days']:>6} {row['n_picks']:>7} "
              f"{row['mean_ret']:>+8.2%} {row['win_rate']:>7.1%} {row['up5']:>7.1%} {row['dn5']:>7.1%}")


def main():
    print("=" * 70)
    print("  V型反转 V6 vs V7 对比验证")
    print("=" * 70)

    # 加载V6和V7选股结果
    v6_path = Path("/home/falltree/zt-lab/sandbox/experiments/vtype_v6_top20.parquet")
    v7_path = Path("/home/falltree/zt-lab/sandbox/experiments/vtype_v7_top20.parquet")

    v6_df = pl.read_parquet(str(v6_path))
    v7_df = pl.read_parquet(str(v7_path))

    print(f"\n[1] 加载选股结果:")
    print(f"  V6: {v6_df.height} 行, {v6_df['date'].n_unique()} 天")
    print(f"  V7: {v7_df.height} 行, {v7_df['date'].n_unique()} 天")

    # 加载收盘价
    print(f"\n[2] 加载收盘价...")
    all_symbols = set(v6_df["symbol"].to_list()) | set(v7_df["symbol"].to_list())
    min_d = min(v6_df["date"].min(), v7_df["date"].min())
    max_d = max(v6_df["date"].max(), v7_df["date"].max()) + timedelta(days=15)
    closes = load_closes(all_symbols, min_d, max_d)
    print(f"  收盘价: {closes.height} 行, {closes['symbol'].n_unique()} 只")

    # 计算T+5收益
    print(f"\n[3] 计算T+5收益...")
    v6_with_ret = compute_t5_returns(v6_df, closes)
    v7_with_ret = compute_t5_returns(v7_df, closes)
    print(f"  V6有效: {v6_with_ret.height} 行")
    print(f"  V7有效: {v7_with_ret.height} 行")

    # 对比统计
    print(f"\n[4] 收益对比:")
    print_stats("V6 (旧: 多维度z-score + m_sd>15硬过滤)", v6_with_ret)
    print_stats("V7 (新: 状态变化条件 vol↓+zl1↑+m_jqd↓)", v7_with_ret)

    # 共同日期对比 (公平比较)
    print(f"\n[5] 共同日期对比 (公平比较):")
    v6_dates = set(v6_with_ret["date"].unique().to_list())
    v7_dates = set(v7_with_ret["date"].unique().to_list())
    common_dates = v6_dates & v7_dates
    print(f"  V6日期: {len(v6_dates)}, V7日期: {len(v7_dates)}, 共同: {len(common_dates)}")

    if common_dates:
        v6_common = v6_with_ret.filter(pl.col("date").is_in(list(common_dates)))
        v7_common = v7_with_ret.filter(pl.col("date").is_in(list(common_dates)))
        print_stats("V6 (共同日期)", v6_common)
        print_stats("V7 (共同日期)", v7_common)

    # V7独有日期 (V7找到但V6没找到的)
    print(f"\n[6] V7独有日期 (V7找到但V6没找到):")
    v7_only_dates = v7_dates - v6_dates
    if v7_only_dates:
        v7_only = v7_with_ret.filter(pl.col("date").is_in(list(v7_only_dates)))
        print_stats("V7 (独有日期)", v7_only)
    else:
        print("  无独有日期")

    # V6独有日期 (V6找到但V7没找到的)
    print(f"\n[7] V6独有日期 (V6找到但V7没找到):")
    v6_only_dates = v6_dates - v7_dates
    if v6_only_dates:
        v6_only = v6_with_ret.filter(pl.col("date").is_in(list(v6_only_dates)))
        print_stats("V6 (独有日期)", v6_only)
    else:
        print("  无独有日期")

    # 总结
    print(f"\n[8] 总结:")
    if not v6_with_ret.is_empty() and not v7_with_ret.is_empty():
        v6_mean = v6_with_ret["ret_t5"].mean()
        v7_mean = v7_with_ret["ret_t5"].mean()
        diff = v7_mean - v6_mean
        print(f"  V6 T+5均值: {v6_mean:+.2%}")
        print(f"  V7 T+5均值: {v7_mean:+.2%}")
        print(f"  V7 - V6: {diff:+.2%}")
        if diff > 0:
            print(f"  → V7 优于 V6")
        else:
            print(f"  → V6 优于 V7")


if __name__ == "__main__":
    main()
