"""P9 跨周期物种 & Range V1.1 震荡物种 — 实际 T+5 胜率分析

计算逻辑:
  1. 加载 top20 预测数据 (cross_mp_top20 / range_v11_top20)
  2. 加载 raw daily 收盘价
  3. 对每个预测日期 d, 计算 T+5 实际收益 = (close[d+5] - close[d]) / close[d]
  4. 按月统计: 胜率 (收益>0 比例), 平均收益, 中位数收益

注意:
  - T+5 = 预测日后的第 5 个交易日 (非自然日)
  - 需要有完整的 T+5 收盘价才能计算, 最近 5 天的预测无法计算
"""
import os
import polars as pl
from datetime import date, timedelta

PROJECT_ROOT = "/home/falltree/zt-lab"
RAW_DAILY = os.path.join(PROJECT_ROOT, "storage/raw/daily")


def load_raw_closes() -> pl.DataFrame:
    """加载 2024-2026 raw daily 收盘价, 只保留 symbol/date/close"""
    dfs = []
    for yd in sorted(os.listdir(RAW_DAILY)):
        if not yd.startswith("year="):
            continue
        year = int(yd.split("=")[1])
        if year < 2024:
            continue
        year_path = os.path.join(RAW_DAILY, yd)
        for md in sorted(os.listdir(year_path)):
            if not md.startswith("month="):
                continue
            month_path = os.path.join(year_path, md)
            for f in os.listdir(month_path):
                if f.endswith(".parquet"):
                    fp = os.path.join(month_path, f)
                    try:
                        df = pl.read_parquet(fp, columns=["symbol", "date", "close"])
                        dfs.append(df)
                    except Exception as e:
                        print(f"  读取失败 {fp}: {e}")
    if not dfs:
        return pl.DataFrame()
    return pl.concat(dfs, how="diagonal_relaxed")


def calc_t5_performance(top20_df: pl.DataFrame, closes: pl.DataFrame, label: str):
    """计算 T+5 胜率, 按月统计"""
    print(f"\n{'='*70}")
    print(f"=== {label} T+5 表现分析 ===")
    print(f"{'='*70}")

    # 获取所有交易日 (有序)
    trading_days = sorted(closes["date"].unique().to_list())
    td_set = set(trading_days)
    td_index = {d: i for i, d in enumerate(trading_days)}

    # 为每个预测日期找到 T+5 日期
    pred_dates = sorted(top20_df["date"].unique().to_list())

    # 构建 date -> t5_date 映射
    date_to_t5 = {}
    for d in pred_dates:
        if d not in td_index:
            continue
        idx = td_index[d]
        if idx + 5 < len(trading_days):
            date_to_t5[d] = trading_days[idx + 5]

    if not date_to_t5:
        print("无法计算: 没有足够的 T+5 数据")
        return

    print(f"可计算日期数: {len(date_to_t5)} / {len(pred_dates)}")
    print(f"分析区间: {min(date_to_t5.keys())} ~ {max(date_to_t5.keys())}")

    # 构建 T+5 映射 DataFrame
    t5_map_df = pl.DataFrame({
        "date": list(date_to_t5.keys()),
        "t5_date": list(date_to_t5.values()),
    })

    # Join top20 与 T+5 日期
    df = top20_df.join(t5_map_df, on="date", how="inner")

    # Join 收盘价 (预测日)
    df = df.join(
        closes.rename({"close": "close_d0", "date": "date"}),
        on=["symbol", "date"],
        how="inner"
    )

    # Join 收盘价 (T+5 日)
    df = df.join(
        closes.rename({"close": "close_t5", "date": "t5_date_join"}),
        left_on=["symbol", "t5_date"],
        right_on=["symbol", "t5_date_join"],
        how="inner"
    )

    # 计算 T+5 收益率
    df = df.with_columns(
        ((pl.col("close_t5") - pl.col("close_d0")) / pl.col("close_d0") * 100).alias("ret_t5")
    )

    # 过滤异常值 (涨跌停 / 停牌导致 close_d0=0)
    df = df.filter(pl.col("close_d0") > 0)
    df = df.filter(pl.col("ret_t5").is_not_null())

    # === 整体统计 ===
    total = len(df)
    win = df.filter(pl.col("ret_t5") > 0).height
    win_rate = win / total * 100 if total > 0 else 0
    avg_ret = df["ret_t5"].mean()
    med_ret = df["ret_t5"].median()

    print(f"\n--- 整体统计 ---")
    print(f"总预测数: {total}")
    print(f"胜率: {win_rate:.1f}%  ({win}/{total})")
    print(f"平均 T+5 收益: {avg_ret:.3f}%")
    print(f"中位数 T+5 收益: {med_ret:.3f}%")

    # === 按月统计 ===
    df = df.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("year_month")
    )

    monthly = df.group_by("year_month").agg(
        pl.len().alias("count"),
        (pl.col("ret_t5") > 0).sum().alias("wins"),
        pl.col("ret_t5").mean().alias("avg_ret"),
        pl.col("ret_t5").median().alias("med_ret"),
    ).sort("year_month")

    print(f"\n--- 按月统计 ---")
    print(f"{'月份':<10} {'预测数':>6} {'胜率':>7} {'平均收益':>10} {'中位收益':>10}")
    print("-" * 50)
    for row in monthly.iter_rows(named=True):
        wr = row["wins"] / row["count"] * 100 if row["count"] > 0 else 0
        print(f"{row['year_month']:<10} {row['count']:>6} {wr:>6.1f}% {row['avg_ret']:>9.3f}% {row['med_ret']:>9.3f}%")

    # === 2026 年单独统计 ===
    df_2026 = df.filter(pl.col("date") >= date(2026, 1, 1))
    if len(df_2026) > 0:
        total_26 = len(df_2026)
        win_26 = df_2026.filter(pl.col("ret_t5") > 0).height
        wr_26 = win_26 / total_26 * 100
        avg_26 = df_2026["ret_t5"].mean()
        print(f"\n--- 2026 年统计 ---")
        print(f"2026 胜率: {wr_26:.1f}%  ({win_26}/{total_26})")
        print(f"2026 平均 T+5 收益: {avg_26:.3f}%")

    # === 最近 30 天统计 ===
    latest_date = df["date"].max()
    df_recent = df.filter(pl.col("date") >= latest_date - timedelta(days=45))
    if len(df_recent) > 0:
        total_r = len(df_recent)
        win_r = df_recent.filter(pl.col("ret_t5") > 0).height
        wr_r = win_r / total_r * 100
        avg_r = df_recent["ret_t5"].mean()
        print(f"\n--- 最近 45 天统计 ({latest_date}) ---")
        print(f"近期胜率: {wr_r:.1f}%  ({win_r}/{total_r})")
        print(f"近期平均 T+5 收益: {avg_r:.3f}%")

    # === 按 rank 统计 (top5 vs top10 vs top20) ===
    print(f"\n--- 按 rank 分组统计 ---")
    for r_max in [5, 10, 20]:
        sub = df.filter(pl.col("rank") <= r_max)
        if len(sub) > 0:
            wr_sub = sub.filter(pl.col("ret_t5") > 0).height / len(sub) * 100
            avg_sub = sub["ret_t5"].mean()
            print(f"  Top{r_max}: 胜率 {wr_sub:.1f}%, 平均收益 {avg_sub:.3f}%  ({len(sub)} 条)")


def main():
    print("加载 raw daily 收盘价 (2024-2026)...")
    closes = load_raw_closes()
    print(f"收盘价数据: {len(closes)} 条, {closes['symbol'].n_unique()} 只股票")
    print(f"日期范围: {closes['date'].min()} ~ {closes['date'].max()}")

    # === P9 跨周期物种 ===
    p9_path = os.path.join(PROJECT_ROOT, "sandbox/experiments/cross_mp_top20.parquet")
    if os.path.exists(p9_path):
        p9 = pl.read_parquet(p9_path)
        # 统一日期类型
        if p9["date"].dtype == pl.Utf8:
            p9 = p9.with_columns(pl.col("date").str.to_date().alias("date"))
        elif p9["date"].dtype == pl.Datetime:
            p9 = p9.with_columns(pl.col("date").cast(pl.Date).alias("date"))
        calc_t5_performance(p9, closes, "P9 跨周期物种 (cross_mp)")
    else:
        print(f"P9 数据不存在: {p9_path}")

    # === Range V1.1 震荡物种 ===
    rv_path = os.path.join(PROJECT_ROOT, "sandbox/experiments/range_v11_top20.parquet")
    if os.path.exists(rv_path):
        rv = pl.read_parquet(rv_path)
        if rv["date"].dtype == pl.Utf8:
            rv = rv.with_columns(pl.col("date").str.to_date().alias("date"))
        elif rv["date"].dtype == pl.Datetime:
            rv = rv.with_columns(pl.col("date").cast(pl.Date).alias("date"))
        calc_t5_performance(rv, closes, "Range V1.1 震荡物种 (range_v11)")
    else:
        print(f"Range V1.1 数据不存在: {rv_path}")


if __name__ == "__main__":
    main()
