"""MP-Native Phase 8: 跨周期物种回测验证 + 与纯60min物种对比

对 Phase 7 输出的 cross_final_top20 (每日跨物种多样性选股, 日线+60min 协同) 进行回测验证,
并与 Phase 4/5 的纯 60min 物种 (final_top20) 对比, 验证日线+60min 协同是否优于纯 60min。

回测指标:
  - T+1, T+3, T+5 平均收益 (等权 top20)
  - 累计收益曲线
  - 胜率 (正收益天数比例)
  - 最大回撤
  - Sharpe (日收益年化)
  - 与基准对比 (全 A 等权)
  - 与 Phase 4 纯 60min 物种对比
  - 各跨周期物种独立表现对比

回测周期: 2025-01-02 ~ 2026-06-30 (Phase 1 试点范围, 358 交易日)

注意:
  - 这是 in-sample 回测 (Phase 1-7 都用 2025-2026 数据)
  - 真正的生产部署需要 walkforward 验证 (后续阶段)
  - 本阶段目标是验证日线+60min 协同是否优于纯 60min

输入:
  - sandbox/experiments/mp_native/cross_final_top20.parquet (Phase 7 输出, 跨周期物种)
  - sandbox/experiments/mp_native/cross_species_top20.parquet (Phase 7, 各跨周期物种独立 top20)
  - sandbox/experiments/mp_native/final_top20.parquet (Phase 4 输出, 纯 60min 物种, 用于对比)
  - sandbox/experiments/mp_native/species_top20.parquet (Phase 4, 各纯60min物种独立 top20)
  - storage/raw/daily/ (收盘价计算收益)

输出:
  - sandbox/experiments/mp_native/cross_backtest_results.parquet (每日收益)
  - sandbox/experiments/mp_native/cross_backtest_summary.txt (回测报告)

用法:
  python3 sandbox/experiments/mp_native/08_cross_period_backtest.py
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
import importlib.util

from core.path_guard import PathGuard

# 动态导入 Phase 5 的回测函数 (复用基础回测框架)
_spec5 = importlib.util.spec_from_file_location(
    "phase5",
    str(Path(__file__).parent / "05_mp_native_backtest.py")
)
phase5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(phase5)

load_close_prices = phase5.load_close_prices
backtest_top20 = phase5.backtest_top20
backtest_species_separately = phase5.backtest_species_separately
backtest_baseline = phase5.backtest_baseline

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 8: 跨周期物种回测验证 (日线+60min 协同)")
    print(f"{'='*70}")

    # 1. 加载 top20
    print(f"\n[1/5] 加载 Phase 7 (跨周期) + Phase 4 (纯60min) 输出")
    cross_final = pl.read_parquet(str(OUTPUT_DIR / "cross_final_top20.parquet"))
    cross_species_top20 = pl.read_parquet(str(OUTPUT_DIR / "cross_species_top20.parquet"))
    pure60_final = pl.read_parquet(str(OUTPUT_DIR / "final_top20.parquet"))
    pure60_species_top20 = pl.read_parquet(str(OUTPUT_DIR / "species_top20.parquet"))

    start_date = cross_final["date"].min()
    end_date = cross_final["date"].max()
    print(f"  跨周期最终 Top20: {len(cross_final)} 行 (Phase 7)")
    print(f"  跨周期各物种 Top20: {len(cross_species_top20)} 行")
    print(f"  纯60min最终 Top20: {len(pure60_final)} 行 (Phase 4)")
    print(f"  纯60min各物种 Top20: {len(pure60_species_top20)} 行")
    print(f"  回测区间: {start_date} ~ {end_date}")

    # 2. 加载收盘价 + 前向收益
    print(f"\n[2/5] 加载收盘价 + 前向收益")
    closes = load_close_prices(start_date, end_date)
    print(f"  收盘价: {len(closes)} 行")

    # 3. 回测
    print(f"\n[3/5] 回测")

    # 3a. 跨周期物种最终 top20
    print(f"\n  [3a] 跨周期物种最终 Top20 (日线+60min 协同):")
    cross_result = backtest_top20(cross_final, closes, label="cross_period_final")
    print(f"    交易日: {cross_result['n_days']}")
    print(f"    T+1: avg={cross_result['avg_1d']*100:.3f}% win={cross_result['win_1d']*100:.1f}%")
    print(f"    T+3: avg={cross_result['avg_3d']*100:.3f}% win={cross_result['win_3d']*100:.1f}%")
    print(f"    T+5: avg={cross_result['avg_5d']*100:.3f}% win={cross_result['win_5d']*100:.1f}%")
    print(f"    累计: T+1={cross_result['cum_ret_1d']*100-100:.1f}% T+5={cross_result['cum_ret_5d']*100-100:.1f}%")
    print(f"    最大回撤: {cross_result['max_drawdown']*100:.1f}%")
    print(f"    Sharpe: {cross_result['sharpe']:.2f}")

    # 3b. 跨周期各物种独立 top20
    print(f"\n  [3b] 跨周期各物种独立 Top20:")
    cross_species_results = backtest_species_separately(cross_species_top20, closes)
    print(f"    {'species_id':<25} {'n_days':>6} {'T+1':>8} {'T+3':>8} {'T+5':>8} {'win5':>7} {'cum5':>10} {'sharpe':>7}")
    print(f"    {'-'*25} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*7} {'-'*10} {'-'*7}")
    for sp_id, r in cross_species_results.items():
        if r["n_days"] == 0:
            print(f"    {sp_id:<25} {r['n_days']:>6} (无数据)")
            continue
        print(f"    {sp_id:<25} {r['n_days']:>6} {r['avg_1d']*100:>7.3f}% {r['avg_3d']*100:>7.3f}% {r['avg_5d']*100:>7.3f}% {r['win_5d']*100:>6.1f}% {r['cum_ret_5d']*100-100:>9.1f}% {r['sharpe']:>7.2f}")

    # 3c. 纯 60min 物种最终 top20 (对比基准)
    print(f"\n  [3c] 纯 60min 物种最终 Top20 (Phase 4, 对比):")
    pure60_result = backtest_top20(pure60_final, closes, label="pure60min_final")
    print(f"    交易日: {pure60_result['n_days']}")
    print(f"    T+1: avg={pure60_result['avg_1d']*100:.3f}% win={pure60_result['win_1d']*100:.1f}%")
    print(f"    T+3: avg={pure60_result['avg_3d']*100:.3f}% win={pure60_result['win_3d']*100:.1f}%")
    print(f"    T+5: avg={pure60_result['avg_5d']*100:.3f}% win={pure60_result['win_5d']*100:.1f}%")
    print(f"    累计: T+1={pure60_result['cum_ret_1d']*100-100:.1f}% T+5={pure60_result['cum_ret_5d']*100-100:.1f}%")
    print(f"    最大回撤: {pure60_result['max_drawdown']*100:.1f}%")
    print(f"    Sharpe: {pure60_result['sharpe']:.2f}")

    # 3d. 基准 (全市场等权)
    print(f"\n  [3d] 基准 (全市场等权):")
    baseline = backtest_baseline(closes, cross_final)
    print(f"    交易日: {baseline['n_days']}")
    print(f"    T+1: avg={baseline['avg_1d']*100:.3f}% win={baseline['win_1d']*100:.1f}%")
    print(f"    T+5: avg={baseline['avg_5d']*100:.3f}% win={baseline['win_5d']*100:.1f}%")
    print(f"    累计 T+1: {baseline['cum_ret_1d']*100-100:.1f}%")
    print(f"    最大回撤: {baseline['max_drawdown']*100:.1f}%")
    print(f"    Sharpe: {baseline['sharpe']:.2f}")

    # 4. 对比分析
    print(f"\n[4/5] 对比分析 (跨周期 vs 纯60min vs 基准)")

    # 超额收益
    print(f"\n  超额收益 (vs 基准):")
    cross_excess_1d = cross_result["avg_1d"] - baseline["avg_1d"]
    cross_excess_3d = cross_result["avg_3d"] - baseline["avg_3d"]
    cross_excess_5d = cross_result["avg_5d"] - baseline["avg_5d"]
    pure60_excess_1d = pure60_result["avg_1d"] - baseline["avg_1d"]
    pure60_excess_3d = pure60_result["avg_3d"] - baseline["avg_3d"]
    pure60_excess_5d = pure60_result["avg_5d"] - baseline["avg_5d"]
    print(f"    {'方案':<20} {'T+1超额':>10} {'T+3超额':>10} {'T+5超额':>10} {'Sharpe':>8}")
    print(f"    {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    print(f"    {'跨周期(日+60min)':<20} {cross_excess_1d*100:>9.3f}% {cross_excess_3d*100:>9.3f}% {cross_excess_5d*100:>9.3f}% {cross_result['sharpe']:>8.2f}")
    print(f"    {'纯60min(Phase4)':<20} {pure60_excess_1d*100:>9.3f}% {pure60_excess_3d*100:>9.3f}% {pure60_excess_5d*100:>9.3f}% {pure60_result['sharpe']:>8.2f}")
    print(f"    {'基准(全市场)':<20} {0.0:>9.3f}% {0.0:>9.3f}% {0.0:>9.3f}% {baseline['sharpe']:>8.2f}")

    # 跨周期 vs 纯60min 直接对比
    print(f"\n  跨周期 vs 纯60min (直接对比):")
    diff_1d = cross_result["avg_1d"] - pure60_result["avg_1d"]
    diff_3d = cross_result["avg_3d"] - pure60_result["avg_3d"]
    diff_5d = cross_result["avg_5d"] - pure60_result["avg_5d"]
    diff_sharpe = cross_result["sharpe"] - pure60_result["sharpe"]
    print(f"    T+1 收益差: {diff_1d*100:+.3f}% ({'跨周期优' if diff_1d>0 else '纯60min优'})")
    print(f"    T+3 收益差: {diff_3d*100:+.3f}% ({'跨周期优' if diff_3d>0 else '纯60min优'})")
    print(f"    T+5 收益差: {diff_5d*100:+.3f}% ({'跨周期优' if diff_5d>0 else '纯60min优'})")
    print(f"    Sharpe 差: {diff_sharpe:+.2f} ({'跨周期优' if diff_sharpe>0 else '纯60min优'})")

    # 5. 保存结果
    print(f"\n[5/5] 保存结果")

    # 每日收益
    daily_ret_path = OUTPUT_DIR / "cross_backtest_results.parquet"
    cross_result["daily_ret_df"].write_parquet(str(daily_ret_path))
    print(f"  每日收益: {daily_ret_path}")

    # 汇总报告
    report_path = OUTPUT_DIR / "cross_backtest_summary.txt"
    report_lines = []
    report_lines.append("="*70)
    report_lines.append(" MP-Native Phase 8: 跨周期物种回测验证报告 (日线+60min 协同)")
    report_lines.append("="*70)
    report_lines.append("")
    report_lines.append(f"回测区间: {start_date} ~ {end_date} ({cross_result['n_days']} 交易日)")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 1. 跨周期物种最终 Top20 (日线+60min 协同, Phase 7)")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1: avg={cross_result['avg_1d']*100:.3f}% win={cross_result['win_1d']*100:.1f}%")
    report_lines.append(f"  T+3: avg={cross_result['avg_3d']*100:.3f}% win={cross_result['win_3d']*100:.1f}%")
    report_lines.append(f"  T+5: avg={cross_result['avg_5d']*100:.3f}% win={cross_result['win_5d']*100:.1f}%")
    report_lines.append(f"  累计: T+1={cross_result['cum_ret_1d']*100-100:.1f}% T+5={cross_result['cum_ret_5d']*100-100:.1f}%")
    report_lines.append(f"  最大回撤: {cross_result['max_drawdown']*100:.1f}%  Sharpe: {cross_result['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 2. 跨周期各物种独立 Top20")
    report_lines.append("-" * 70)
    report_lines.append(f"  {'species_id':<25} {'T+1':>8} {'T+3':>8} {'T+5':>8} {'win5':>7} {'cum5':>10} {'sharpe':>7}")
    for sp_id, r in cross_species_results.items():
        if r["n_days"] == 0:
            continue
        report_lines.append(f"  {sp_id:<25} {r['avg_1d']*100:>7.3f}% {r['avg_3d']*100:>7.3f}% {r['avg_5d']*100:>7.3f}% {r['win_5d']*100:>6.1f}% {r['cum_ret_5d']*100-100:>9.1f}% {r['sharpe']:>7.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 3. 对比: 纯 60min 物种 (Phase 4)")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1: avg={pure60_result['avg_1d']*100:.3f}%  T+5: avg={pure60_result['avg_5d']*100:.3f}%")
    report_lines.append(f"  累计 T+1: {pure60_result['cum_ret_1d']*100-100:.1f}%  Sharpe: {pure60_result['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 4. 基准 (全市场等权)")
    report_lines.append("-" * 70)
    report_lines.append(f"  T+1: avg={baseline['avg_1d']*100:.3f}%  T+5: avg={baseline['avg_5d']*100:.3f}%")
    report_lines.append(f"  累计 T+1: {baseline['cum_ret_1d']*100-100:.1f}%  Sharpe: {baseline['sharpe']:.2f}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 5. 对比分析")
    report_lines.append("-" * 70)
    report_lines.append(f"  超额收益 (vs 基准):")
    report_lines.append(f"    {'方案':<20} {'T+1超额':>10} {'T+3超额':>10} {'T+5超额':>10} {'Sharpe':>8}")
    report_lines.append(f"    跨周期(日+60min)    {cross_excess_1d*100:>9.3f}% {cross_excess_3d*100:>9.3f}% {cross_excess_5d*100:>9.3f}% {cross_result['sharpe']:>8.2f}")
    report_lines.append(f"    纯60min(Phase4)     {pure60_excess_1d*100:>9.3f}% {pure60_excess_3d*100:>9.3f}% {pure60_excess_5d*100:>9.3f}% {pure60_result['sharpe']:>8.2f}")
    report_lines.append(f"    基准(全市场)        {0.0:>9.3f}% {0.0:>9.3f}% {0.0:>9.3f}% {baseline['sharpe']:>8.2f}")
    report_lines.append("")
    report_lines.append(f"  跨周期 vs 纯60min (直接对比):")
    report_lines.append(f"    T+1 收益差: {diff_1d*100:+.3f}% ({'跨周期优' if diff_1d>0 else '纯60min优'})")
    report_lines.append(f"    T+3 收益差: {diff_3d*100:+.3f}% ({'跨周期优' if diff_3d>0 else '纯60min优'})")
    report_lines.append(f"    T+5 收益差: {diff_5d*100:+.3f}% ({'跨周期优' if diff_5d>0 else '纯60min优'})")
    report_lines.append(f"    Sharpe 差: {diff_sharpe:+.2f} ({'跨周期优' if diff_sharpe>0 else '纯60min优'})")
    report_lines.append("")
    report_lines.append("="*70)
    report_lines.append(" 结论")
    report_lines.append("="*70)

    # 结论判定
    cross_beats_baseline_t1 = cross_excess_1d > 0
    cross_beats_baseline_t5 = cross_excess_5d > 0
    cross_beats_pure60_t1 = diff_1d > 0
    cross_beats_pure60_t5 = diff_5d > 0
    cross_beats_pure60_sharpe = diff_sharpe > 0

    if cross_beats_baseline_t5:
        report_lines.append(f"  ✓ 跨周期物种 T+5 超额收益为正 ({cross_excess_5d*100:.3f}%)")
    else:
        report_lines.append(f"  ✗ 跨周期物种 T+5 超额收益为负 ({cross_excess_5d*100:.3f}%)")

    if cross_beats_pure60_t5:
        report_lines.append(f"  ✓ 跨周期物种 T+5 优于纯60min (差 {diff_5d*100:+.3f}%)")
    else:
        report_lines.append(f"  ✗ 跨周期物种 T+5 不及纯60min (差 {diff_5d*100:+.3f}%)")

    if cross_beats_pure60_sharpe:
        report_lines.append(f"  ✓ 跨周期物种 Sharpe 优于纯60min ({cross_result['sharpe']:.2f} vs {pure60_result['sharpe']:.2f})")
    else:
        report_lines.append(f"  ✗ 跨周期物种 Sharpe 不及纯60min ({cross_result['sharpe']:.2f} vs {pure60_result['sharpe']:.2f})")

    report_lines.append("")
    report_lines.append("  注意: 这是 in-sample 回测 (2025-2026), 生产部署需 walkforward 验证")

    report_text = "\n".join(report_lines) + "\n"
    PathGuard.write_bytes(report_path, report_text.encode("utf-8"))
    print(f"  回测报告: {report_path}")

    # 打印结论
    print(f"\n{'='*70}")
    print(f" 结论")
    print(f"{'='*70}")
    if cross_beats_baseline_t5:
        print(f"  ✓ 跨周期物种 T+5 超额收益为正 ({cross_excess_5d*100:.3f}%)")
    else:
        print(f"  ✗ 跨周期物种 T+5 超额收益为负 ({cross_excess_5d*100:.3f}%)")
    if cross_beats_pure60_t5:
        print(f"  ✓ 跨周期物种 T+5 优于纯60min (差 {diff_5d*100:+.3f}%)")
    else:
        print(f"  ✗ 跨周期物种 T+5 不及纯60min (差 {diff_5d*100:+.3f}%)")
    if cross_beats_pure60_sharpe:
        print(f"  ✓ 跨周期物种 Sharpe 优于纯60min ({cross_result['sharpe']:.2f} vs {pure60_result['sharpe']:.2f})")
    else:
        print(f"  ✗ 跨周期物种 Sharpe 不及纯60min ({cross_result['sharpe']:.2f} vs {pure60_result['sharpe']:.2f})")
    print(f"\n  注意: 这是 in-sample 回测 (2025-2026), 生产部署需 walkforward 验证")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
