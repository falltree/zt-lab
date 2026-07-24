"""MP-Native Phase 5: 全量回测验证

对 Phase 4 输出的 final_top20 (每日跨物种多样性选股) 进行回测验证:

回测指标:
  - T+1, T+3, T+5 平均收益 (等权 top20)
  - 累计收益曲线
  - 胜率 (正收益天数比例)
  - 最大回撤
  - Sharpe (日收益年化)
  - 与基准对比 (全 A 等权)
  - 各物种独立表现对比

回测周期: 2025-01-02 ~ 2026-06-30 (Phase 1 试点范围, 358 交易日)

注意:
  - 这是 in-sample 回测 (Phase 1-4 都用 2025-2026 数据)
  - 真正的生产部署需要 walkforward 验证 (后续阶段)
  - 本阶段目标是验证 MP-native 物种的基本盈利能力

输入:
  - sandbox/experiments/mp_native/final_top20.parquet (Phase 4 输出)
  - sandbox/experiments/mp_native/species_top20.parquet (各物种独立 top20)
  - storage/raw/daily/ (收盘价计算收益)

输出:
  - sandbox/experiments/mp_native/backtest_results.parquet (每日收益)
  - sandbox/experiments/mp_native/backtest_summary.txt (回测报告)

用法:
  python3 sandbox/experiments/mp_native/05_mp_native_backtest.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"


def _list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_close_prices(start_date, end_date, warmup_days=10):
    """加载收盘价 (raw daily)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    df = pl.read_parquet(files, columns=["symbol", "date", "close"])
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    df = df.sort(["symbol", "date"])
    # 计算未来 N 日收益
    for n in [1, 3, 5]:
        future_close = pl.col("close").shift(-n).over("symbol")
        fwd = (future_close - pl.col("close")) / (pl.col("close") + 1e-8)
        df = df.with_columns(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}d"))
    df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    return df


def backtest_top20(top20_df: pl.DataFrame, closes: pl.DataFrame,
                   label: str = "final_top20") -> dict:
    """回测 top20 等权组合

    Returns:
        dict with metrics
    """
    # join top20 与收益
    portfolio = top20_df.join(
        closes.select(["date", "symbol", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]),
        on=["date", "symbol"], how="inner"
    )

    if portfolio.is_empty():
        return {"label": label, "n_days": 0}

    # 每日等权平均收益
    daily_ret = portfolio.group_by("date").agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
        pl.len().alias("n_stocks"),
    ]).sort("date")

    # 过滤掉未来收益为 null 的天 (最后几天没有未来数据)
    daily_ret = daily_ret.filter(pl.col("ret_1d").is_not_null())

    n_days = len(daily_ret)
    avg_1d = float(daily_ret["ret_1d"].mean())
    avg_3d = float(daily_ret["ret_3d"].mean())
    avg_5d = float(daily_ret["ret_5d"].mean())

    # 胜率
    win_1d = float((daily_ret["ret_1d"] > 0).mean())
    win_3d = float((daily_ret["ret_3d"] > 0).mean())
    win_5d = float((daily_ret["ret_5d"] > 0).mean())

    # 累计收益 (null 天用 0 填充, 不影响累计)
    daily_ret = daily_ret.with_columns(
        (1 + pl.col("ret_1d").fill_null(0)).cum_prod().alias("cum_ret_1d"),
        (1 + pl.col("ret_3d").fill_null(0)).cum_prod().alias("cum_ret_3d"),
        (1 + pl.col("ret_5d").fill_null(0)).cum_prod().alias("cum_ret_5d"),
    )
    # 取最后一个非 null ret 对应的 cum 值 (避免取到 null 填充的天)
    last_valid_1d = daily_ret.filter(pl.col("ret_1d").is_not_null())["cum_ret_1d"].tail(1).item()
    last_valid_3d = daily_ret.filter(pl.col("ret_3d").is_not_null())["cum_ret_3d"].tail(1).item()
    last_valid_5d = daily_ret.filter(pl.col("ret_5d").is_not_null())["cum_ret_5d"].tail(1).item()
    final_cum_1d = float(last_valid_1d) if last_valid_1d is not None else 1.0
    final_cum_3d = float(last_valid_3d) if last_valid_3d is not None else 1.0
    final_cum_5d = float(last_valid_5d) if last_valid_5d is not None else 1.0

    # 最大回撤 (基于 cum_ret_1d)
    cum = daily_ret["cum_ret_1d"].to_numpy()
    running_max = np.maximum.accumulate(cum)
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())

    # Sharpe (年化, 252 交易日)
    rets = daily_ret["ret_1d"].to_numpy()
    if rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(252))
    else:
        sharpe = 0.0

    return {
        "label": label,
        "n_days": n_days,
        "avg_1d": avg_1d,
        "avg_3d": avg_3d,
        "avg_5d": avg_5d,
        "win_1d": win_1d,
        "win_3d": win_3d,
        "win_5d": win_5d,
        "cum_ret_1d": final_cum_1d,
        "cum_ret_3d": final_cum_3d,
        "cum_ret_5d": final_cum_5d,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "daily_ret_df": daily_ret,
    }


def backtest_species_separately(species_top20_df: pl.DataFrame, closes: pl.DataFrame) -> dict:
    """各物种独立回测 (每物种 top20 等权)"""
    species_results = {}
    for sp_id in species_top20_df["species_id"].unique().sort().to_list():
        sp_top20 = species_top20_df.filter(pl.col("species_id") == sp_id)
        result = backtest_top20(sp_top20, closes, label=sp_id)
        species_results[sp_id] = result
    return species_results


def backtest_baseline(closes: pl.DataFrame, top20_df: pl.DataFrame) -> dict:
    """基准: 全市场等权 (随机选股)"""
    # 每日随机选 20 只 (用 closes 的所有 symbol)
    # 简化: 用每日全市场等权收益作为基准
    daily_market = closes.group_by("date").agg([
        pl.col("fwd_ret_1d").mean().alias("ret_1d"),
        pl.col("fwd_ret_3d").mean().alias("ret_3d"),
        pl.col("fwd_ret_5d").mean().alias("ret_5d"),
    ]).sort("date")

    # 只保留 top20 覆盖的日期, 且 ret_1d 不为 null
    valid_dates = set(top20_df["date"].unique().to_list())
    daily_market = daily_market.filter(pl.col("date").is_in(list(valid_dates)))
    daily_market = daily_market.filter(pl.col("ret_1d").is_not_null())

    n_days = len(daily_market)
    avg_1d = float(daily_market["ret_1d"].mean())
    avg_3d = float(daily_market["ret_3d"].mean())
    avg_5d = float(daily_market["ret_5d"].mean())

    win_1d = float((daily_market["ret_1d"] > 0).mean())
    win_5d = float((daily_market["ret_5d"] > 0).mean())

    daily_market = daily_market.with_columns(
        (1 + pl.col("ret_1d").fill_null(0)).cum_prod().alias("cum_ret_1d"),
    )
    last_valid = daily_market.filter(pl.col("ret_1d").is_not_null())["cum_ret_1d"].tail(1).item()
    final_cum_1d = float(last_valid) if last_valid is not None else 1.0

    cum = daily_market["cum_ret_1d"].to_numpy()
    running_max = np.maximum.accumulate(cum)
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())

    rets = daily_market["ret_1d"].to_numpy()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0

    return {
        "label": "baseline_market",
        "n_days": n_days,
        "avg_1d": avg_1d, "avg_3d": avg_3d, "avg_5d": avg_5d,
        "win_1d": win_1d, "win_5d": win_5d,
        "cum_ret_1d": final_cum_1d,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
    }


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 5: 全量回测验证")
    print(f"{'='*70}")

    # 1. 加载 top20
    print(f"\n[1/4] 加载 Phase 4 输出")
    final_top20 = pl.read_parquet(str(OUTPUT_DIR / "final_top20.parquet"))
    species_top20 = pl.read_parquet(str(OUTPUT_DIR / "species_top20.parquet"))
    start_date = final_top20["date"].min()
    end_date = final_top20["date"].max()
    print(f"  最终 Top20: {len(final_top20)} 行")
    print(f"  物种 Top20: {len(species_top20)} 行")
    print(f"  回测区间: {start_date} ~ {end_date}")

    # 2. 加载收盘价 + 前向收益
    print(f"\n[2/4] 加载收盘价 + 前向收益")
    closes = load_close_prices(start_date, end_date)
    print(f"  收盘价: {len(closes)} 行")

    # 3. 回测
    print(f"\n[3/4] 回测")

    # 3a. 最终 top20 (跨物种多样性选股)
    print(f"\n  [3a] 最终 Top20 (跨物种多样性):")
    final_result = backtest_top20(final_top20, closes, label="final_top20")
    print(f"    交易日: {final_result['n_days']}")
    print(f"    T+1: avg={final_result['avg_1d']*100:.3f}% win={final_result['win_1d']*100:.1f}%")
    print(f"    T+3: avg={final_result['avg_3d']*100:.3f}% win={final_result['win_3d']*100:.1f}%")
    print(f"    T+5: avg={final_result['avg_5d']*100:.3f}% win={final_result['win_5d']*100:.1f}%")
    print(f"    累计: T+1={final_result['cum_ret_1d']*100-100:.1f}% T+3={final_result['cum_ret_3d']*100-100:.1f}% T+5={final_result['cum_ret_5d']*100-100:.1f}%")
    print(f"    最大回撤: {final_result['max_drawdown']*100:.1f}%")
    print(f"    Sharpe: {final_result['sharpe']:.2f}")

    # 3b. 各物种独立 top20
    print(f"\n  [3b] 各物种独立 Top20:")
    species_results = backtest_species_separately(species_top20, closes)
    print(f"    {'species_id':<25} {'n_days':>6} {'T+1':>8} {'T+3':>8} {'T+5':>8} {'win5':>7} {'cum5':>10} {'sharpe':>7}")
    print(f"    {'-'*25} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*7} {'-'*10} {'-'*7}")
    for sp_id, r in species_results.items():
        print(f"    {sp_id:<25} {r['n_days']:>6} {r['avg_1d']*100:>7.3f}% {r['avg_3d']*100:>7.3f}% {r['avg_5d']*100:>7.3f}% {r['win_5d']*100:>6.1f}% {r['cum_ret_5d']*100-100:>9.1f}% {r['sharpe']:>7.2f}")

    # 3c. 基准 (全市场等权)
    print(f"\n  [3c] 基准 (全市场等权):")
    baseline = backtest_baseline(closes, final_top20)
    print(f"    交易日: {baseline['n_days']}")
    print(f"    T+1: avg={baseline['avg_1d']*100:.3f}% win={baseline['win_1d']*100:.1f}%")
    print(f"    T+5: avg={baseline['avg_5d']*100:.3f}% win={baseline['win_5d']*100:.1f}%")
    print(f"    累计 T+1: {baseline['cum_ret_1d']*100-100:.1f}%")
    print(f"    最大回撤: {baseline['max_drawdown']*100:.1f}%")
    print(f"    Sharpe: {baseline['sharpe']:.2f}")

    # 4. 超额收益
    print(f"\n[4/4] 超额收益 (final_top20 vs baseline)")
    excess_1d = final_result["avg_1d"] - baseline["avg_1d"]
    excess_3d = final_result["avg_3d"] - baseline["avg_3d"]
    excess_5d = final_result["avg_5d"] - baseline["avg_5d"]
    print(f"  T+1 超额: {excess_1d*100:.3f}%")
    print(f"  T+3 超额: {excess_3d*100:.3f}%")
    print(f"  T+5 超额: {excess_5d*100:.3f}%")
    print(f"  Sharpe 提升: {final_result['sharpe'] - baseline['sharpe']:.2f}")

    # 5. 保存结果
    print(f"\n{'='*70}")
    print(f" 保存结果")
    print(f"{'='*70}")

    # 每日收益
    daily_ret_path = OUTPUT_DIR / "backtest_results.parquet"
    final_result["daily_ret_df"].write_parquet(str(daily_ret_path))
    print(f"  每日收益: {daily_ret_path}")

    # 汇总报告 (用 PathGuard.write_bytes 避免直接 open)
    report_path = OUTPUT_DIR / "backtest_summary.txt"
    report_lines = []
    report_lines.append("="*70)
    report_lines.append(" MP-Native Phase 5: 全量回测验证报告")
    report_lines.append("="*70)
    report_lines.append("")
    report_lines.append(f"回测区间: {start_date} ~ {end_date} ({final_result['n_days']} 交易日)")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 1. 最终 Top20 (跨物种多样性选股)")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1: avg={final_result['avg_1d']*100:.3f}% win={final_result['win_1d']*100:.1f}%")
    report_lines.append(f"  T+3: avg={final_result['avg_3d']*100:.3f}% win={final_result['win_3d']*100:.1f}%")
    report_lines.append(f"  T+5: avg={final_result['avg_5d']*100:.3f}% win={final_result['win_5d']*100:.1f}%")
    report_lines.append(f"  累计: T+1={final_result['cum_ret_1d']*100-100:.1f}% T+5={final_result['cum_ret_5d']*100-100:.1f}%")
    report_lines.append(f"  最大回撤: {final_result['max_drawdown']*100:.1f}%  Sharpe: {final_result['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 2. 各物种独立 Top20")
    report_lines.append("-" * 70)
    report_lines.append(f"  {'species_id':<25} {'T+1':>8} {'T+3':>8} {'T+5':>8} {'win5':>7} {'cum5':>10} {'sharpe':>7}")
    for sp_id, r in species_results.items():
        report_lines.append(f"  {sp_id:<25} {r['avg_1d']*100:>7.3f}% {r['avg_3d']*100:>7.3f}% {r['avg_5d']*100:>7.3f}% {r['win_5d']*100:>6.1f}% {r['cum_ret_5d']*100-100:>9.1f}% {r['sharpe']:>7.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 3. 基准 (全市场等权)")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1: avg={baseline['avg_1d']*100:.3f}%  T+5: avg={baseline['avg_5d']*100:.3f}%")
    report_lines.append(f"  累计 T+1: {baseline['cum_ret_1d']*100-100:.1f}%  Sharpe: {baseline['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 4. 超额收益")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1 超额: {excess_1d*100:.3f}%")
    report_lines.append(f"  T+3 超额: {excess_3d*100:.3f}%")
    report_lines.append(f"  T+5 超额: {excess_5d*100:.3f}%")
    report_lines.append(f"  Sharpe 提升: {final_result['sharpe'] - baseline['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("="*70)
    report_lines.append(" 结论")
    report_lines.append("="*70)
    if excess_5d > 0:
        report_lines.append(f"  ✓ MP-native 物种 T+5 超额收益为正 ({excess_5d*100:.3f}%)")
    else:
        report_lines.append(f"  ✗ MP-native 物种 T+5 超额收益为负 ({excess_5d*100:.3f}%)")
    if final_result["sharpe"] > baseline["sharpe"]:
        report_lines.append(f"  ✓ Sharpe 优于基准 ({final_result['sharpe']:.2f} vs {baseline['sharpe']:.2f})")
    else:
        report_lines.append(f"  ✗ Sharpe 不及基准 ({final_result['sharpe']:.2f} vs {baseline['sharpe']:.2f})")
    report_lines.append("")
    report_lines.append("  注意: 这是 in-sample 回测 (2025-2026), 生产部署需 walkforward 验证")

    report_text = "\n".join(report_lines) + "\n"
    PathGuard.write_bytes(report_path, report_text.encode("utf-8"))
    print(f"  回测报告: {report_path}")

    # 打印结论
    print(f"\n{'='*70}")
    print(f" 结论")
    print(f"{'='*70}")
    if excess_5d > 0:
        print(f"  ✓ MP-native 物种 T+5 超额收益为正 ({excess_5d*100:.3f}%)")
    else:
        print(f"  ✗ MP-native 物种 T+5 超额收益为负 ({excess_5d*100:.3f}%)")
    if final_result["sharpe"] > baseline["sharpe"]:
        print(f"  ✓ Sharpe 优于基准 ({final_result['sharpe']:.2f} vs {baseline['sharpe']:.2f})")
    else:
        print(f"  ✗ Sharpe 不及基准 ({final_result['sharpe']:.2f} vs {baseline['sharpe']:.2f})")
    print(f"\n  注意: 这是 in-sample 回测 (2025-2026), 生产部署需 walkforward 验证")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
