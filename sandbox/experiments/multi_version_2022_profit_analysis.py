"""多版本 2022 年 Top20 盈利分析 (v2 / v2.1 / v4 / v8)

对每个版本 2022 年每个交易日的 top20 股票, 计算从上榜日(T)收盘买入,
持有到 T+1, T+2, T+3, T+4, T+5, T+10 收盘的收益率.

收益率 = (T+N收盘 - T收盘) / T收盘 * 100%

输出:
  - 各版本对比报告
  - 各版本明细 parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import os
from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
TDX_DAILY_DIR = "/home/falltree/tdxraw/daily"
OUTPUT_REPORT = PROJECT_ROOT / "sandbox" / "experiments" / "multi_version_2022_profit_report.txt"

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


_symbol_closes_cache = {}

def load_symbol_closes(symbol: str) -> dict:
    """加载单只股票的 日期->收盘价 映射 (前复权), 带缓存"""
    if symbol in _symbol_closes_cache:
        return _symbol_closes_cache[symbol]
    fname = _symbol_to_filename(symbol)
    path = os.path.join(TDX_DAILY_DIR, fname)
    closes = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="gbk", errors="ignore") as f:
                lines = f.readlines()
            for line in lines[2:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 5:
                    continue
                try:
                    d_str = parts[0].replace("/", "")
                    close = float(parts[4])
                    closes[d_str] = close
                except (ValueError, IndexError):
                    continue
        except Exception:
            pass
    _symbol_closes_cache[symbol] = closes
    return closes


def load_v2_2022() -> pl.DataFrame:
    """加载 v2 (civilization) 2022 年 top20"""
    base = PROJECT_ROOT / "storage" / "predictions" / "civilization"
    records = []
    for d in sorted(os.listdir(str(base))):
        if not (d.startswith("2022") and len(d) == 8 and d.isdigit()):
            continue
        top20_path = base / d / "top20.parquet"
        if not top20_path.exists():
            continue
        try:
            df = pl.read_parquet(str(top20_path))
            df = df.filter(pl.col("rank") <= 20)
            date_val = date(int(d[:4]), int(d[4:6]), int(d[6:8]))
            df = df.with_columns(pl.lit(date_val).alias("date"))
            records.append(df.select(["date", "symbol", "rank", "score"]))
        except Exception:
            continue
    if not records:
        return pl.DataFrame()
    return pl.concat(records, how="diagonal_relaxed")


def load_v21_2022() -> pl.DataFrame:
    """加载 v2.1 (acos21) 2022 年 top20"""
    path = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    # date 列转 date 类型
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("date"))
    df = df.filter(
        (pl.col("date") >= date(2022, 1, 1)) &
        (pl.col("date") <= date(2022, 12, 31)) &
        (pl.col("rank") <= 20)
    )
    return df.select(["date", "symbol", "rank", "score"])


def load_exp_2022(version: str) -> pl.DataFrame:
    """加载 v4/v8 实验版本 2022 年 top20"""
    path = PROJECT_ROOT / "sandbox" / "experiments" / f"hunter_{version}_top20.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    df = df.filter(
        (pl.col("date") >= date(2022, 1, 1)) &
        (pl.col("date") <= date(2022, 12, 31)) &
        (pl.col("rank") <= 20)
    )
    return df.select(["date", "symbol", "rank", "score"])


def compute_profits(df: pl.DataFrame, version: str) -> pl.DataFrame:
    """计算上榜记录的 T+N 收益率"""
    if df.is_empty():
        return pl.DataFrame()

    symbols = df["symbol"].unique().to_list()
    print(f"  [{version}] 涉及 {len(symbols)} 只股票, 加载日线...")

    # 构建交易日序列
    all_trading_dates = set()
    symbol_closes = {}
    for i, sym in enumerate(symbols):
        closes = load_symbol_closes(sym)
        if closes:
            symbol_closes[sym] = closes
            all_trading_dates.update(closes.keys())
        if (i + 1) % 200 == 0:
            print(f"    [{i+1}/{len(symbols)}]")

    sorted_trading_dates = sorted(all_trading_dates)
    date_to_idx = {d: i for i, d in enumerate(sorted_trading_dates)}

    records = []
    missing = 0
    for row in df.iter_rows(named=True):
        sym = row["symbol"]
        list_date = row["date"]
        dk = str(list_date).replace("-", "")[:8]

        if sym not in symbol_closes:
            missing += 1
            continue
        closes = symbol_closes[sym]
        if dk not in closes:
            missing += 1
            continue
        t_close = closes[dk]
        if t_close <= 0:
            missing += 1
            continue

        idx = date_to_idx.get(dk)
        if idx is None:
            missing += 1
            continue

        rec = {"date": list_date, "symbol": sym, "rank": row["rank"], "t_close": t_close}
        for n in HOLD_DAYS:
            target_idx = idx + n
            if target_idx < len(sorted_trading_dates):
                target_dk = sorted_trading_dates[target_idx]
                target_close = closes.get(target_dk)
                if target_close is not None and target_close > 0:
                    rec[f"ret_t+{n}"] = (target_close - t_close) / t_close * 100
                else:
                    rec[f"ret_t+{n}"] = None
            else:
                rec[f"ret_t+{n}"] = None
        records.append(rec)

    print(f"  [{version}] 有效 {len(records)} 条, 缺失 {missing} 条")
    return pl.DataFrame(records)


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t+{n}"
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    return {
        "mean": sum(vals) / len(vals),
        "median": median(vals),
        "win_rate": wins / len(vals) * 100,
        "max": max(vals),
        "min": min(vals),
        "count": len(vals),
        "wins": wins,
    }


def monthly_stats(df: pl.DataFrame, n: int) -> pl.DataFrame:
    col = f"ret_t+{n}"
    mdf = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
    return (
        mdf.filter(pl.col(col).is_not_null())
        .group_by("month")
        .agg([
            pl.col(col).mean().alias("avg_ret"),
            pl.col(col).median().alias("median_ret"),
            (pl.col(col) > 0).mean().alias("win_rate"),
            pl.col("symbol").count().alias("count"),
        ])
        .sort("month")
    )


def cumulative_return(df: pl.DataFrame, n: int) -> float:
    """每日 top20 等权组合的累计复利收益"""
    col = f"ret_t+{n}"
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
    print(" 多版本 2022 年 Top20 盈利分析 (v2 / v2.1 / v4 / v8)")
    print("=" * 70)

    versions = {}
    print("\n加载数据...")

    print("\n[1/4] v2 (civilization)")
    versions["v2"] = load_v2_2022()
    print(f"  v2: {len(versions['v2'])} 行, {versions['v2']['date'].n_unique() if len(versions['v2'])>0 else 0} 天")

    print("\n[2/4] v2.1 (acos21)")
    versions["v2.1"] = load_v21_2022()
    print(f"  v2.1: {len(versions['v2.1'])} 行, {versions['v2.1']['date'].n_unique() if len(versions['v2.1'])>0 else 0} 天")

    print("\n[3/4] v4")
    versions["v4"] = load_exp_2022("v4")
    print(f"  v4: {len(versions['v4'])} 行, {versions['v4']['date'].n_unique() if len(versions['v4'])>0 else 0} 天")

    print("\n[4/4] v8")
    versions["v8"] = load_exp_2022("v8")
    print(f"  v8: {len(versions['v8'])} 行, {versions['v8']['date'].n_unique() if len(versions['v8'])>0 else 0} 天")

    # 计算各版本收益率
    print("\n计算收益率...")
    profits = {}
    for v in ["v2", "v2.1", "v4", "v8"]:
        if versions[v].is_empty():
            print(f"\n  {v}: 无数据, 跳过")
            continue
        print(f"\n  === {v} ===")
        profits[v] = compute_profits(versions[v], v)
        # 保存明细
        if not profits[v].is_empty():
            detail_path = PROJECT_ROOT / "sandbox" / "experiments" / f"{v.replace('.','')}_2022_profit_detail.parquet"
            profits[v].write_parquet(str(detail_path))
            print(f"  明细已保存: {detail_path}")

    # 生成报告
    report = []
    report.append("=" * 80)
    report.append(" 多版本 2022 年 Top20 盈利对比报告 (v2 / v2.1 / v4 / v8)")
    report.append("=" * 80)
    report.append("")
    report.append("分析期间: 2022-01-01 ~ 2022-12-31")
    report.append("收益率定义: T 日收盘买入, T+N 日收盘卖出 (%)")
    report.append("")

    # 1. 整体统计对比
    report.append("【1. 整体统计对比 — 所有上榜记录】")
    report.append("-" * 80)
    header = f"{'版本':<8} {'周期':<8} {'平均%':>10} {'中位数%':>10} {'胜率%':>8} {'最大%':>10} {'最小%':>10} {'样本':>8}"
    report.append(header)
    report.append("-" * 80)

    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            report.append(f"{v:<8} (无数据)")
            continue
        df = profits[v]
        for n in HOLD_DAYS:
            s = stats_for(df, n)
            if not s:
                continue
            report.append(
                f"{v:<8} T+{n:<6} {s['mean']:>10.2f} {s['median']:>10.2f} "
                f"{s['win_rate']:>8.1f} {s['max']:>10.2f} {s['min']:>10.2f} {s['count']:>8}"
            )
        report.append("")

    # 2. 各版本 T+5 核心指标对比
    report.append("【2. T+5 核心指标对比 (2022 年熊市表现)】")
    report.append("-" * 80)
    report.append(f"{'版本':<10} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>10} {'盈利数':>10}")
    report.append("-" * 60)
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            report.append(f"{v:<10} (无数据)")
            continue
        s = stats_for(profits[v], 5)
        if s:
            report.append(
                f"{v:<10} {s['mean']:>10.2f} {s['median']:>10.2f} "
                f"{s['win_rate']:>10.1f} {s['count']:>10} {s['wins']:>10}"
            )
    report.append("")

    # 3. 各版本 T+1 核心指标对比 (短期)
    report.append("【3. T+1 核心指标对比 (短期表现)】")
    report.append("-" * 80)
    report.append(f"{'版本':<10} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>10}")
    report.append("-" * 50)
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            continue
        s = stats_for(profits[v], 1)
        if s:
            report.append(
                f"{v:<10} {s['mean']:>10.2f} {s['median']:>10.2f} "
                f"{s['win_rate']:>10.1f} {s['count']:>10}"
            )
    report.append("")

    # 4. 各版本 T+10 核心指标对比 (中长期)
    report.append("【4. T+10 核心指标对比 (中长期表现)】")
    report.append("-" * 80)
    report.append(f"{'版本':<10} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>10}")
    report.append("-" * 50)
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            continue
        s = stats_for(profits[v], 10)
        if s:
            report.append(
                f"{v:<10} {s['mean']:>10.2f} {s['median']:>10.2f} "
                f"{s['win_rate']:>10.1f} {s['count']:>10}"
            )
    report.append("")

    # 5. 按月统计 T+5 (各版本)
    report.append("【5. 按月统计 T+5 平均收益率 — 各版本对比】")
    report.append("-" * 80)
    # 收集所有月份
    all_months = set()
    monthly_data = {}
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            continue
        ms = monthly_stats(profits[v], 5)
        monthly_data[v] = {row["month"]: row for row in ms.iter_rows(named=True)}
        all_months.update(monthly_data[v].keys())

    if all_months:
        header = f"{'月份':<10}" + "".join(f"{v:>12}" for v in ["v2", "v2.1", "v4", "v8"])
        report.append(header)
        report.append("-" * 60)
        for m in sorted(all_months):
            line = f"{m:<10}"
            for v in ["v2", "v2.1", "v4", "v8"]:
                if v in monthly_data and m in monthly_data[v]:
                    avg = monthly_data[v][m]["avg_ret"]
                    line += f"{(avg if avg else 0):>12.2f}"
                else:
                    line += f"{'--':>12}"
            report.append(line)
    report.append("")

    # 6. 累计复利收益对比
    report.append("【6. 各持仓周期累计复利收益对比 (每日 top20 等权)】")
    report.append("-" * 80)
    header = f"{'周期':<8}" + "".join(f"{v:>14}" for v in ["v2", "v2.1", "v4", "v8"])
    report.append(header)
    report.append("-" * 60)
    for n in HOLD_DAYS:
        line = f"T+{n:<6}"
        for v in ["v2", "v2.1", "v4", "v8"]:
            if v not in profits or profits[v].is_empty():
                line += f"{'--':>14}"
            else:
                cr = cumulative_return(profits[v], n)
                line += f"{cr:>13.2f}%"
        report.append(line)
    report.append("")
    report.append("注: 累计复利收益假设每日组合独立 (持仓有重叠, 仅供参考)")
    report.append("")

    # 7. Rank 分层 T+5 对比
    report.append("【7. Rank 分层 T+5 平均收益率对比】")
    report.append("-" * 80)
    bucket_labels = {1: "Rank 1-5", 2: "Rank 6-10", 3: "Rank 11-15", 4: "Rank 16-20"}
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            continue
        df = profits[v].filter(pl.col("ret_t+5").is_not_null())
        if df.is_empty():
            continue
        df = df.with_columns(
            pl.when(pl.col("rank") <= 5).then(1)
            .when(pl.col("rank") <= 10).then(2)
            .when(pl.col("rank") <= 15).then(3)
            .otherwise(4).alias("bucket")
        )
        report.append(f"  {v}:")
        report.append(f"    {'分层':<15} {'平均%':>10} {'中位数%':>10} {'胜率%':>10} {'样本':>8}")
        for b in [1, 2, 3, 4]:
            sub = df.filter(pl.col("bucket") == b)
            if sub.is_empty():
                continue
            vals = sub["ret_t+5"].to_list()
            wins = sum(1 for x in vals if x > 0)
            report.append(
                f"    {bucket_labels[b]:<15} {sum(vals)/len(vals):>10.2f} "
                f"{median(vals):>10.2f} {wins/len(vals)*100:>10.1f} {len(vals):>8}"
            )
    report.append("")

    # 8. 总结
    report.append("=" * 80)
    report.append("【总结 — 2022 年熊市各版本表现对比】")
    report.append("=" * 80)
    report.append("")
    report.append(f"{'版本':<10} {'T+1平均':>10} {'T+5平均':>10} {'T+10平均':>10} {'T+5胜率':>10} {'T+5累计':>12}")
    report.append("-" * 65)
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            report.append(f"{v:<10} (无数据)")
            continue
        s1 = stats_for(profits[v], 1)
        s5 = stats_for(profits[v], 5)
        s10 = stats_for(profits[v], 10)
        cr5 = cumulative_return(profits[v], 5)
        report.append(
            f"{v:<10} {s1.get('mean',0):>10.2f} {s5.get('mean',0):>10.2f} "
            f"{s10.get('mean',0):>10.2f} {s5.get('win_rate',0):>10.1f} {cr5:>11.2f}%"
        )

    report.append("")
    # 找出 T+5 表现最好的版本
    best_v = None
    best_mean = -999
    for v in ["v2", "v2.1", "v4", "v8"]:
        if v not in profits or profits[v].is_empty():
            continue
        s5 = stats_for(profits[v], 5)
        if s5 and s5["mean"] > best_mean:
            best_mean = s5["mean"]
            best_v = v
    if best_v:
        report.append(f"T+5 表现最佳: {best_v} (平均 {best_mean:.2f}%)")
        # 找胜率最高的
        best_wr_v = None
        best_wr = -1
        for v in ["v2", "v2.1", "v4", "v8"]:
            if v not in profits or profits[v].is_empty():
                continue
            s5 = stats_for(profits[v], 5)
            if s5 and s5["win_rate"] > best_wr:
                best_wr = s5["win_rate"]
                best_wr_v = v
        report.append(f"T+5 胜率最高: {best_wr_v} (胜率 {best_wr:.1f}%)")

    report_text = "\n".join(report)
    print("\n" + report_text)

    with open(str(OUTPUT_REPORT), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存至: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
