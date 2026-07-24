"""ACOS 2.1-MP vs 原版各物种收益对比

对比 7 个物种在 2025-01-01 ~ 2026-07-03 的 T+N 收益:
  - acos21_mp (多周期增强版, 新)
  - acos21 (原版 4 物种融合)
  - v2 (Hunter 公式)
  - v4 (事件硬过滤 + Hunter)
  - v8 (突破前夜)
  - vanguard (先锋突破前夜)
  - range_v11 (震荡物种)

收益计算:
  对每个交易日 t, 取 top20 股票, 计算其在 t+N 的收益率 (close[t+N] / close[t] - 1)
  按日期平均后, 累计计算等权组合的收益曲线

输出:
  - 各物种 T+1/T+3/T+5/T+10 平均收益
  - 累计收益曲线 (保存 parquet 供 web 展示)
  - 月度收益热力图
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"


# ============== 数据加载 ==============

def load_species_top20(name: str, path: Path) -> pl.DataFrame:
    """加载物种 top20, 统一格式: date(Date), symbol(str), rank(int)"""
    df = pl.read_parquet(str(path))
    if "date" not in df.columns:
        return pl.DataFrame()

    # 统一 date 列为 Date 类型
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.to_date().alias("date"))
    elif df["date"].dtype == pl.Datetime:
        df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))

    # 只保留 rank <= 20
    if "rank" in df.columns:
        df = df.filter(pl.col("rank") <= 20)

    # 统一 symbol 为字符串
    if df["symbol"].dtype != pl.Utf8:
        df = df.with_columns(pl.col("symbol").cast(pl.Utf8))

    return df.select("date", "symbol", "rank") if "rank" in df.columns else df.select("date", "symbol")


def load_close_prices(start_date: date, end_date: date) -> pl.DataFrame:
    """加载 start_date ~ end_date+15天 的收盘价 (含 N 天后收益计算窗口)"""
    # 多加载 20 天用于 T+10 收益计算
    actual_end = end_date + timedelta(days=30)
    actual_start = start_date - timedelta(days=10)

    from sandbox.experiments.range_v11_species import _list_parquet_files
    files = _list_parquet_files(actual_start, actual_end, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()

    df = pl.read_parquet(files, columns=["symbol", "date", "close"])
    df = df.filter((pl.col("date") >= actual_start) & (pl.col("date") <= actual_end))
    df = df.with_columns(pl.col("symbol").cast(pl.Utf8))
    return df


# ============== 收益计算 ==============

def compute_tn_returns(top20: pl.DataFrame, closes: pl.DataFrame, n: int) -> pl.DataFrame:
    """计算 T+N 收益率

    返回: DataFrame(date, avg_return, n_stocks)
    """
    if top20.is_empty() or closes.is_empty():
        return pl.DataFrame()

    # 为每只 top20 股票找到 T+N 的收盘价
    # 用 polars: join top20 with closes on symbol, then filter date > t, take nth
    # 高效方法: 对每个 (date, symbol), 找到 close 在 date+n 的值

    # 获取交易日历 (排序后的唯一日期)
    trading_days = sorted(closes["date"].unique().to_list())
    day_to_idx = {d: i for i, d in enumerate(trading_days)}

    # 为 top20 添加 t_index
    top20 = top20.with_columns(
        pl.col("date").map_elements(lambda d: day_to_idx.get(d), return_dtype=pl.Int64).alias("t_idx")
    ).filter(pl.col("t_idx").is_not_null())

    # 为 closes 添加 date_idx
    closes = closes.with_columns(
        pl.col("date").map_elements(lambda d: day_to_idx.get(d), return_dtype=pl.Int64).alias("d_idx")
    )

    # join top20 with closes on symbol, 取 d_idx = t_idx + n
    top20 = top20.with_columns((pl.col("t_idx") + n).alias("target_idx"))
    merged = top20.join(closes, left_on=["symbol", "target_idx"], right_on=["symbol", "d_idx"], how="left")

    # 同时需要 t 日的 close
    merged = merged.join(
        closes.select("symbol", "d_idx", pl.col("close").alias("close_t")),
        left_on=["symbol", "t_idx"], right_on=["symbol", "d_idx"], how="left"
    )

    # 计算收益
    merged = merged.with_columns(
        ((pl.col("close") / pl.col("close_t")) - 1.0).alias("ret")
    )

    # 按日期平均
    daily = (
        merged.group_by("date")
        .agg([
            pl.col("ret").mean().alias("avg_return"),
            pl.col("ret").count().alias("n_stocks"),
        ])
        .sort("date")
    )

    return daily


def compute_cumulative_returns(daily_returns: pl.DataFrame) -> pl.DataFrame:
    """累计收益 = ∏(1 + daily_return) - 1"""
    if daily_returns.is_empty():
        return daily_returns
    return daily_returns.with_columns(
        (pl.col("avg_return").fill_null(0.0) + 1.0).cum_prod().alias("cum_return")
    )


# ============== 主流程 ==============

def main():
    start_date = date(2025, 1, 1)
    end_date = date(2026, 7, 3)

    print(f"\n{'='*70}")
    print(f" ACOS 2.1-MP vs 原版各物种收益对比")
    print(f" 区间: {start_date} ~ {end_date}")
    print(f"{'='*70}\n")

    # 1. 加载所有物种 top20
    sources = {
        "acos21_mp": OUTPUT_DIR / "acos21_mp_top20.parquet",
        "acos21":    PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet",
        "v2":        PROJECT_ROOT / "storage" / "predictions" / "civilization" / "top20_all.parquet",
        "v4":        OUTPUT_DIR / "hunter_v4_top20.parquet",
        "v8":        OUTPUT_DIR / "hunter_v8_top20.parquet",
        "vanguard":  OUTPUT_DIR / "vanguard_top20.parquet",
        "range_v11": OUTPUT_DIR / "range_v11_top20.parquet",
    }

    print("加载各物种 top20...")
    top20_data = {}
    for name, path in sources.items():
        if not path.exists():
            print(f"  ✗ {name}: 文件不存在 {path}")
            continue
        df = load_species_top20(name, path)
        if df.is_empty():
            print(f"  ✗ {name}: 数据为空")
            continue
        df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
        if df.is_empty():
            print(f"  ✗ {name}: 区间内无数据")
            continue
        n_days = df["date"].n_unique()
        print(f"  ✓ {name}: {len(df)} 行, {n_days} 交易日, {df['date'].min()} ~ {df['date'].max()}")
        top20_data[name] = df

    if not top20_data:
        print("\n✗ 无可用数据")
        return

    # 2. 加载收盘价
    print(f"\n加载收盘价 {start_date} ~ {end_date}+30天...")
    closes = load_close_prices(start_date, end_date)
    if closes.is_empty():
        print("✗ 收盘价加载失败")
        return
    print(f"  收盘价: {len(closes)} 行, {closes['date'].min()} ~ {closes['date'].max()}")

    # 3. 计算各物种 T+N 收益
    print(f"\n计算 T+N 收益...")
    results = {}
    for n in [1, 3, 5, 10]:
        print(f"\n  --- T+{n} ---")
        for name, top20 in top20_data.items():
            daily = compute_tn_returns(top20, closes, n)
            if daily.is_empty():
                continue
            daily = compute_cumulative_returns(daily)
            key = (name, n)
            results[key] = daily

            # 统计
            valid = daily.filter(pl.col("avg_return").is_not_null())
            if not valid.is_empty():
                avg_ret = valid["avg_return"].mean()
                win_rate = (valid["avg_return"] > 0).mean()
                cum_end = valid["cum_return"][-1] if "cum_return" in valid.columns else 0
                print(f"    {name:<12}: 平均 T+{n}={avg_ret*100:>6.3f}%  胜率={win_rate*100:>5.1f}%  累计={cum_end*100:>7.2f}%  天数={len(valid)}")

    # 4. 汇总表
    print(f"\n{'='*70}")
    print(f" 汇总: 各物种 T+N 平均收益 (2025-01-01 ~ 2026-07-03)")
    print(f"{'='*70}")
    print(f"  {'物种':<12} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'T+10':>10} {'累计T+5':>12}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")

    summary_rows = []
    for name in top20_data.keys():
        row = {"species": name}
        line = f"  {name:<12}"
        for n in [1, 3, 5, 10]:
            key = (name, n)
            if key in results:
                valid = results[key].filter(pl.col("avg_return").is_not_null())
                if not valid.is_empty():
                    avg_ret = valid["avg_return"].mean()
                    row[f"T+{n}"] = avg_ret
                    line += f" {avg_ret*100:>9.3f}%"
                else:
                    row[f"T+{n}"] = None
                    line += f" {'N/A':>10}"
            else:
                row[f"T+{n}"] = None
                line += f" {'N/A':>10}"

        # 累计 T+5
        key5 = (name, 5)
        if key5 in results:
            valid = results[key5].filter(pl.col("avg_return").is_not_null())
            if not valid.is_empty() and "cum_return" in valid.columns:
                cum = valid["cum_return"][-1]
                row["cum_T+5"] = cum
                line += f" {cum*100:>11.2f}%"
            else:
                row["cum_T+5"] = None
                line += f" {'N/A':>12}"
        else:
            row["cum_T+5"] = None
            line += f" {'N/A':>12}"

        print(line)
        summary_rows.append(row)

    # 5. 保存累计收益曲线 (T+5)
    print(f"\n保存累计收益曲线 (T+5)...")
    cum_curves = []
    for name in top20_data.keys():
        key = (name, 5)
        if key not in results:
            continue
        daily = results[key].filter(pl.col("avg_return").is_not_null())
        if daily.is_empty():
            continue
        curve = daily.select(
            pl.col("date"),
            pl.lit(name).alias("species"),
            pl.col("avg_return").alias("daily_return"),
            pl.col("cum_return"),
        )
        cum_curves.append(curve)

    if cum_curves:
        all_curves = pl.concat(cum_curves, how="diagonal_relaxed")
        out_path = OUTPUT_DIR / "acos21_mp_compare.parquet"
        all_curves.write_parquet(str(out_path))
        print(f"  保存至: {out_path}")

    # 6. 保存汇总
    if summary_rows:
        summary_df = pl.DataFrame(summary_rows)
        out_path = OUTPUT_DIR / "acos21_mp_summary.parquet"
        summary_df.write_parquet(str(out_path))
        print(f"  汇总保存至: {out_path}")

    print()


if __name__ == "__main__":
    main()
