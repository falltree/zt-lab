"""对比修改前后的T+5收益率表现

对比维度:
  1. 总体: 天数, 行数, 平均T+5收益, 胜率, 中位数
  2. 年度: 按年份分组的平均收益
  3. 按月: 近6月的月度收益
"""
import polars as pl
from datetime import date, timedelta
from pathlib import Path
import sys

sys.path.insert(0, "/home/falltree/zt-lab")
from core.path_guard import PathGuard


def load_closes_for_symbols(symbols: set, start_date: date, end_date: date) -> pl.DataFrame:
    """从raw daily加载指定symbols的收盘价"""
    raw_base = Path("/home/falltree/tdxraw/daily")
    frames = []
    for ex in ["SH", "SZ", "BJ"]:
        for sf in raw_base.glob(f"{ex}#*.txt"):
            sym = sf.stem.split("#")[1]
            if sym not in symbols:
                continue
            try:
                df = pl.read_csv(
                    str(sf), skip_rows=2, encoding="gbk",
                    separator=r"\s+", has_header=True,
                    new_columns=["date", "open", "high", "low", "close", "volume", "amount"]
                )
                df = df.with_columns([
                    pl.lit(sym).alias("symbol"),
                    pl.col("date").str.strptime(pl.Date, "%Y/%m/%d")
                ])
                df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
                df = df.select(["date", "symbol", "close"])
                frames.append(df)
            except Exception:
                pass
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames)


def compute_t5_returns(top20_df: pl.DataFrame, closes: pl.DataFrame) -> pl.DataFrame:
    """计算每只选股的T+5收益率"""
    if top20_df.is_empty():
        return pl.DataFrame()

    # 确保date列类型一致
    if top20_df["date"].dtype != pl.Date:
        top20_df = top20_df.with_columns(pl.col("date").cast(pl.Date))

    # 获取每个symbol的交易日序列
    closes = closes.sort(["symbol", "date"])
    closes = closes.with_columns(
        pl.col("date").shift(-5).over("symbol").alias("date_t5"),
        pl.col("close").shift(-5).over("symbol").alias("close_t5"),
    )

    # join: 选股日的close和T+5的close
    result = top20_df.select(["date", "symbol", "rank"]).join(
        closes.select(["date", "symbol", "close", "date_t5", "close_t5"]),
        on=["date", "symbol"],
        how="inner"
    )

    # 计算T+5收益率
    result = result.with_columns(
        ((pl.col("close_t5") - pl.col("close")) / pl.col("close")).alias("ret_t5")
    )

    return result.filter(pl.col("ret_t5").is_not_null())


def perf_summary(returns_df: pl.DataFrame, label: str) -> None:
    """打印收益摘要"""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    if returns_df.is_empty():
        print("  无数据")
        return

    n_days = returns_df["date"].n_unique()
    n_rows = returns_df.height
    mean_ret = returns_df["ret_t5"].mean()
    median_ret = returns_df["ret_t5"].median()
    win_rate = (returns_df["ret_t5"] > 0).mean()
    up5 = (returns_df["ret_t5"] > 0.05).mean()
    dn5 = (returns_df["ret_t5"] < -0.05).mean()

    print(f"  天数: {n_days}, 选股数: {n_rows}, 日均: {n_rows/n_days:.1f}")
    print(f"  T+5均值: {mean_ret*100:+.2f}%  中位数: {median_ret*100:+.2f}%")
    print(f"  胜率: {win_rate*100:.1f}%  涨>5%: {up5*100:.1f}%  跌>5%: {dn5*100:.1f}%")

    # 年度收益
    print(f"\n  年度收益:")
    yearly = returns_df.with_columns(pl.col("date").dt.year().alias("year"))
    for yr in sorted(yearly["year"].unique().to_list()):
        sub = yearly.filter(pl.col("year") == yr)
        y_mean = sub["ret_t5"].mean()
        y_win = (sub["ret_t5"] > 0).mean()
        y_n = sub.height
        y_days = sub["date"].n_unique()
        print(f"    {yr}: {y_mean*100:+.2f}% (胜率{y_win*100:.1f}%, {y_n}只/{y_days}天)")

    # 近6月月度收益
    print(f"\n  近6月月度收益:")
    monthly = returns_df.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    )
    for ym in sorted(monthly["ym"].unique().to_list())[-6:]:
        sub = monthly.filter(pl.col("ym") == ym)
        m_mean = sub["ret_t5"].mean()
        m_win = (sub["ret_t5"] > 0).mean()
        m_n = sub.height
        print(f"    {ym}: {m_mean*100:+.2f}% (胜率{m_win*100:.1f}%, {m_n}只)")


def main():
    # 对比文件
    comparisons = [
        {
            "label": "vtype: 绝对值过滤 (旧) vs 突破逻辑 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/vtype_top20.parquet",
            "new": "sandbox/experiments/vtype_top20.parquet",
        },
        {
            "label": "reversal: 无close>3 (旧) vs 有close>3 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/reversal_top20.parquet",
            "new": "sandbox/experiments/reversal_top20.parquet",
        },
        {
            "label": "cross_mp: 无close>3 (旧) vs 有close>3 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/cross_mp_top20.parquet",
            "new": "sandbox/experiments/cross_mp_top20.parquet",
        },
        {
            "label": "range_v11: 无close>3 (旧) vs 有close>3 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/range_v11_top20.parquet",
            "new": "sandbox/experiments/range_v11_top20.parquet",
        },
        {
            "label": "v21(acos21_mp): 无close>3 (旧) vs 有close>3 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/acos21_mp_top20.parquet",
            "new": "sandbox/experiments/acos21_mp_top20.parquet",
        },
        {
            "label": "vanguard: 无close>3 (旧) vs 有close>3 (新)",
            "old": "sandbox/experiments/archive/replay_20260728_183156/vanguard_top20.parquet",
            "new": "sandbox/experiments/vanguard_top20.parquet",
        },
    ]

    # 收集所有需要加载的symbols和日期范围
    all_symbols = set()
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 27)

    for cmp in comparisons:
        for key in ["old", "new"]:
            f = cmp[key]
            if not Path(f).exists():
                continue
            df = pl.read_parquet(f, columns=["date", "symbol"])
            if df["date"].dtype != pl.Date:
                df = df.with_columns(pl.col("date").cast(pl.Date))
            all_symbols.update(df["symbol"].to_list())

    print(f"加载 {len(all_symbols)} 个symbols的收盘价 ({min_date} ~ {max_date + timedelta(days=15)})...")
    closes = load_closes_for_symbols(all_symbols, min_date, max_date + timedelta(days=15))
    print(f"收盘价数据: {closes.height} 行")

    # 逐个对比
    for cmp in comparisons:
        print(f"\n{'#'*60}")
        print(f"# {cmp['label']}")
        print(f"{'#'*60}")

        old_path = cmp["old"]
        new_path = cmp["new"]

        if not Path(old_path).exists():
            print(f"  旧数据不存在: {old_path}")
            continue
        if not Path(new_path).exists():
            print(f"  新数据不存在: {new_path}")
            continue

        old_df = pl.read_parquet(old_path)
        new_df = pl.read_parquet(new_path)

        if old_df["date"].dtype != pl.Date:
            old_df = old_df.with_columns(pl.col("date").cast(pl.Date))
        if new_df["date"].dtype != pl.Date:
            new_df = new_df.with_columns(pl.col("date").cast(pl.Date))

        old_returns = compute_t5_returns(old_df, closes)
        new_returns = compute_t5_returns(new_df, closes)

        perf_summary(old_returns, "旧版本")
        perf_summary(new_returns, "新版本")

        # 对比差异
        if not old_returns.is_empty() and not new_returns.is_empty():
            old_mean = old_returns["ret_t5"].mean()
            new_mean = new_returns["ret_t5"].mean()
            diff = new_mean - old_mean
            print(f"\n  >>> 收益变化: {diff*100:+.2f}% ({old_mean*100:+.2f}% → {new_mean*100:+.2f}%)")
            if diff > 0:
                print(f"  >>> ✅ 新版本更优")
            else:
                print(f"  >>> ❌ 新版本更差")


if __name__ == "__main__":
    main()
