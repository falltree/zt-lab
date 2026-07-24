"""Vanguard 2022 年 Top20 盈利分析

对 2022 年每个交易日的 top20 股票, 计算从上榜日(T)收盘买入,
持有到 T+1, T+2, T+3, T+4, T+5, T+10 收盘的收益率.

收益率 = (T+N收盘 - T收盘) / T收盘 * 100%

汇总指标:
  - 平均收益率 (mean)
  - 中位数收益率 (median)
  - 胜率 (收益率 > 0 的比例)
  - 平均正收益 / 平均负收益
  - 整体等权组合收益 (每日 top20 等权, 复合)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import os
import glob
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
VANGUARD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet"
TDX_DAILY_DIR = "/home/falltree/tdxraw/daily"
OUTPUT_REPORT = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_2022_profit_report.txt"

HOLD_DAYS = [1, 2, 3, 4, 5, 10]


def _symbol_to_filename(symbol: str) -> str:
    """股票代码 -> 通达信文件名前缀"""
    if symbol.startswith(("60", "68", "11", "13")):
        return f"SH#{symbol}.txt"
    elif symbol.startswith(("00", "30", "12")):
        return f"SZ#{symbol}.txt"
    elif symbol.startswith(("83", "87", "92", "43", "88", "9")):
        return f"BJ#{symbol}.txt"
    else:
        return f"SZ#{symbol}.txt"


def load_symbol_closes(symbol: str) -> dict:
    """加载单只股票的 日期->收盘价 映射 (前复权)"""
    fname = _symbol_to_filename(symbol)
    path = os.path.join(TDX_DAILY_DIR, fname)
    if not os.path.exists(path):
        return {}

    closes = {}
    try:
        with open(path, "r", encoding="gbk", errors="ignore") as f:
            lines = f.readlines()
        # 前2行是头信息, 第3行开始是数据
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                d_str = parts[0].replace("/", "")  # YYYYMMDD
                close = float(parts[4])
                closes[d_str] = close
            except (ValueError, IndexError):
                continue
    except Exception:
        pass
    return closes


def main():
    print("=" * 70)
    print(" Vanguard 2022 年 Top20 盈利分析")
    print("=" * 70)

    # 1. 加载 vanguard 2022 数据
    df = pl.read_parquet(str(VANGUARD_PATH))
    df = df.filter(
        (pl.col("date") >= date(2022, 1, 1)) &
        (pl.col("date") <= date(2022, 12, 31)) &
        (pl.col("rank") <= 20)
    ).sort(["date", "rank"])

    print(f"\n2022 年上榜记录: {len(df)} 行, {df['date'].n_unique()} 个交易日")
    print(f"日期范围: {df['date'].min()} ~ {df['date'].max()}")

    # 2. 收集所有 unique symbols 并加载收盘价
    symbols = df["symbol"].unique().to_list()
    print(f"涉及股票: {len(symbols)} 只")

    print("\n加载日线收盘价...")
    symbol_closes = {}
    n_found = 0
    for i, sym in enumerate(symbols):
        closes = load_symbol_closes(sym)
        if closes:
            symbol_closes[sym] = closes
            n_found += 1
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(symbols)}] 已加载 {n_found} 只")
    print(f"  完成: {n_found}/{len(symbols)} 只股票有日线数据")

    # 3. 构建交易日序列 (从所有日线数据汇总)
    all_trading_dates = set()
    for closes in symbol_closes.values():
        all_trading_dates.update(closes.keys())
    sorted_trading_dates = sorted(all_trading_dates)
    date_to_idx = {d: i for i, d in enumerate(sorted_trading_dates)}
    print(f"交易日总数: {len(sorted_trading_dates)}")

    # 4. 计算每条记录的 T+N 收益率
    records = []
    missing_count = 0
    for row in df.iter_rows(named=True):
        sym = row["symbol"]
        list_date = row["date"]
        dk = str(list_date).replace("-", "")[:8]

        if sym not in symbol_closes:
            missing_count += 1
            continue
        closes = symbol_closes[sym]
        if dk not in closes:
            missing_count += 1
            continue

        t_close = closes[dk]
        if t_close <= 0:
            missing_count += 1
            continue

        idx = date_to_idx.get(dk)
        if idx is None:
            missing_count += 1
            continue

        rec = {
            "date": list_date,
            "symbol": sym,
            "rank": row["rank"],
            "t_close": t_close,
        }

        for n in HOLD_DAYS:
            target_idx = idx + n
            if target_idx < len(sorted_trading_dates):
                target_dk = sorted_trading_dates[target_idx]
                target_close = closes.get(target_dk)
                if target_close is not None and target_close > 0:
                    ret = (target_close - t_close) / t_close * 100
                    rec[f"ret_t+{n}"] = ret
                else:
                    rec[f"ret_t+{n}"] = None
            else:
                rec[f"ret_t+{n}"] = None

        records.append(rec)

    print(f"\n有效记录: {len(records)} 条, 缺失: {missing_count} 条")

    result_df = pl.DataFrame(records)

    # 5. 统计分析
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append(" Vanguard 2022 年 Top20 盈利分析报告")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"分析期间: 2022-01-01 ~ 2022-12-31")
    report_lines.append(f"交易日数: {df['date'].n_unique()}")
    report_lines.append(f"上榜记录: {len(records)} 条 (每日 top20 等权)")
    report_lines.append(f"涉及股票: {len(symbols)} 只")
    report_lines.append(f"数据缺失: {missing_count} 条")
    report_lines.append("")
    report_lines.append("收益率定义: T 日收盘买入, T+N 日收盘卖出的收益率 (%)")
    report_lines.append("-" * 70)

    # 每个持仓周期的统计
    report_lines.append("")
    report_lines.append("【整体统计 — 所有上榜记录】")
    report_lines.append(f"{'周期':<10} {'平均收益%':>12} {'中位数%':>12} {'胜率%':>10} {'最大%':>10} {'最小%':>10} {'样本数':>10}")
    report_lines.append("-" * 70)

    stats = {}
    for n in HOLD_DAYS:
        col = f"ret_t+{n}"
        valid = result_df.filter(pl.col(col).is_not_null())
        if len(valid) == 0:
            continue
        vals = valid[col].to_list()
        mean_ret = sum(vals) / len(vals)
        sorted_vals = sorted(vals)
        median_ret = sorted_vals[len(sorted_vals) // 2]
        wins = sum(1 for v in vals if v > 0)
        win_rate = wins / len(vals) * 100
        max_ret = max(vals)
        min_ret = min(vals)

        stats[n] = {
            "mean": mean_ret,
            "median": median_ret,
            "win_rate": win_rate,
            "max": max_ret,
            "min": min_ret,
            "count": len(vals),
            "wins": wins,
        }

        report_lines.append(
            f"T+{n:<8} {mean_ret:>12.2f} {median_ret:>12.2f} {win_rate:>10.1f} {max_ret:>10.2f} {min_ret:>10.2f} {len(vals):>10}"
        )

    # 6. 按月统计
    report_lines.append("")
    report_lines.append("【按月统计 — T+5 平均收益率】")
    report_lines.append("-" * 70)
    monthly_df = result_df.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("month")
    )
    monthly_stats = (
        monthly_df.group_by("month")
        .agg([
            pl.col("ret_t+5").mean().alias("avg_ret"),
            pl.col("ret_t+5").median().alias("median_ret"),
            (pl.col("ret_t+5") > 0).mean().alias("win_rate"),
            pl.col("symbol").count().alias("count"),
        ])
        .sort("month")
    )

    report_lines.append(f"{'月份':<10} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>8}")
    report_lines.append("-" * 50)
    for row in monthly_stats.iter_rows(named=True):
        avg = row["avg_ret"] if row["avg_ret"] is not None else 0
        med = row["median_ret"] if row["median_ret"] is not None else 0
        wr = (row["win_rate"] or 0) * 100
        report_lines.append(
            f"{row['month']:<10} {avg:>10.2f} {med:>10.2f} {wr:>10.1f} {row['count']:>8}"
        )

    # 7. 每日 top20 等权组合收益 (T+5)
    report_lines.append("")
    report_lines.append("【每日 top20 等权组合 — T+5 收益率分布】")
    report_lines.append("-" * 70)
    daily_df = (
        result_df.group_by("date")
        .agg([
            pl.col("ret_t+5").mean().alias("daily_avg_ret"),
            (pl.col("ret_t+5") > 0).mean().alias("daily_win_rate"),
            pl.col("symbol").count().alias("count"),
        ])
        .sort("date")
    )

    daily_rets = daily_df["daily_avg_ret"].to_list()
    daily_rets_valid = [r for r in daily_rets if r is not None]
    if daily_rets_valid:
        avg_daily = sum(daily_rets_valid) / len(daily_rets_valid)
        sorted_d = sorted(daily_rets_valid)
        med_daily = sorted_d[len(sorted_d) // 2]
        max_daily = max(daily_rets_valid)
        min_daily = min(daily_rets_valid)
        n_pos_days = sum(1 for r in daily_rets_valid if r > 0)
        n_neg_days = sum(1 for r in daily_rets_valid if r <= 0)

        report_lines.append(f"统计天数: {len(daily_rets_valid)}")
        report_lines.append(f"日均收益: {avg_daily:.2f}%")
        report_lines.append(f"日中位数: {med_daily:.2f}%")
        report_lines.append(f"日最大: {max_daily:.2f}% (最好的一天)")
        report_lines.append(f"日最小: {min_daily:.2f}% (最差的一天)")
        report_lines.append(f"盈利天数: {n_pos_days}/{len(daily_rets_valid)} ({n_pos_days/len(daily_rets_valid)*100:.1f}%)")
        report_lines.append(f"亏损天数: {n_neg_days}/{len(daily_rets_valid)} ({n_neg_days/len(daily_rets_valid)*100:.1f}%)")

        # 累计收益 (复利)
        cum = 1.0
        for r in daily_rets_valid:
            cum *= (1 + r / 100)
        cum_ret = (cum - 1) * 100
        report_lines.append(f"\n累计复利收益 (每日 top20 等权, T+5 持有): {cum_ret:.2f}%")

    # 8. 按持仓周期的整体累计收益
    report_lines.append("")
    report_lines.append("【各持仓周期累计复利收益 (每日 top20 等权)】")
    report_lines.append("-" * 70)
    for n in HOLD_DAYS:
        col = f"ret_t+{n}"
        daily_n = (
            result_df.filter(pl.col(col).is_not_null())
            .group_by("date")
            .agg(pl.col(col).mean().alias("daily_ret"))
            .sort("date")
        )
        rets = daily_n["daily_ret"].to_list()
        rets = [r for r in rets if r is not None]
        if not rets:
            continue
        cum = 1.0
        for r in rets:
            cum *= (1 + r / 100)
        cum_ret = (cum - 1) * 100
        report_lines.append(f"T+{n}: 累计复利收益 = {cum_ret:>10.2f}%  (基于 {len(rets)} 个交易日)")

    # 9. rank 分层分析 (T+5)
    report_lines.append("")
    report_lines.append("【Rank 分层分析 — T+5 平均收益】")
    report_lines.append("-" * 70)
    rank_stats = (
        result_df.filter(pl.col("ret_t+5").is_not_null())
        .with_columns(
            pl.when(pl.col("rank") <= 5).then(1)
            .when(pl.col("rank") <= 10).then(2)
            .when(pl.col("rank") <= 15).then(3)
            .otherwise(4).alias("rank_bucket")
        )
        .group_by("rank_bucket")
        .agg([
            pl.col("ret_t+5").mean().alias("avg_ret"),
            pl.col("ret_t+5").median().alias("median_ret"),
            (pl.col("ret_t+5") > 0).mean().alias("win_rate"),
            pl.col("symbol").count().alias("count"),
        ])
        .sort("rank_bucket")
    )
    bucket_labels = {1: "Rank 1-5", 2: "Rank 6-10", 3: "Rank 11-15", 4: "Rank 16-20"}
    report_lines.append(f"{'分层':<15} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>8}")
    report_lines.append("-" * 55)
    for row in rank_stats.iter_rows(named=True):
        label = bucket_labels.get(row["rank_bucket"], str(row["rank_bucket"]))
        avg = row["avg_ret"] or 0
        med = row["median_ret"] or 0
        wr = (row["win_rate"] or 0) * 100
        report_lines.append(f"{label:<15} {avg:>10.2f} {med:>10.2f} {wr:>10.1f} {row['count']:>8}")

    # 10. 总结
    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append("【总结】")
    report_lines.append("=" * 70)
    if stats:
        s5 = stats.get(5, {})
        s1 = stats.get(1, {})
        s10 = stats.get(10, {})
        report_lines.append(f"2022 年 Vanguard Top20 策略表现 (市场下跌环境):")
        report_lines.append(f"")
        report_lines.append(f"  短期 (T+1): 平均 {s1.get('mean', 0):.2f}%, 胜率 {s1.get('win_rate', 0):.1f}%")
        report_lines.append(f"  中期 (T+5): 平均 {s5.get('mean', 0):.2f}%, 胜率 {s5.get('win_rate', 0):.1f}%")
        report_lines.append(f"  长期 (T+10): 平均 {s10.get('mean', 0):.2f}%, 胜率 {s10.get('win_rate', 0):.1f}%")
        report_lines.append(f"")
        if s5.get("mean", 0) > 0:
            report_lines.append(f"  结论: 在 2022 年下跌市场中, Vanguard T+5 仍获得 {s5['mean']:.2f}% 平均正收益,")
            report_lines.append(f"        胜率 {s5['win_rate']:.1f}%, 表现出一定的选股能力.")
        else:
            report_lines.append(f"  结论: 在 2022 年下跌市场中, Vanguard T+5 平均收益 {s5['mean']:.2f}%,")
            report_lines.append(f"        胜率 {s5['win_rate']:.1f}%, 策略在熊市中表现承压.")

    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    # 保存报告
    with open(str(OUTPUT_REPORT), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存至: {OUTPUT_REPORT}")

    # 保存明细数据
    detail_path = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_2022_profit_detail.parquet"
    result_df.write_parquet(str(detail_path))
    print(f"明细数据已保存至: {detail_path}")


if __name__ == "__main__":
    main()
