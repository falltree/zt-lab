"""ACOS 2.1-MP Walkforward 生产预测模块

基于 v2 walkforward 改进 (4 项改进), 消除前瞻偏差, 用于生产预测。

v2 4 项改进:
  1. 跨窗口 IC 一致性筛选 (Cross-Window Consistency)
  2. 动态 MP_WEIGHT (Confidence-Adaptive)
  3. 低质量降级 (Quality Gating)
  4. Regime-Aware 权重

生产预测流程:
  1. 加载预计算的最近训练窗口 IC (W7: 2025-07~12)
  2. 应用 v2 的 4 项改进
  3. 对目标日期进行预测

预计算 IC 缓存:
  - 缓存路径: sandbox/experiments/acos21_mp_wf_ic_cache.parquet
  - 包含: 训练窗口 IC + 跨窗口一致性统计
  - 定期更新 (每月一次或新窗口完成后)

trainhub 命令:
  - th civilization acos21-mp-wf-predict [--date YYYY-MM-DD]
  - th civilization acos21-mp-wf-replay [--start-date 2025-01-01] [--end-date 2026-07-03]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import polars as pl
import numpy as np

from sandbox.experiments.range_v11_species import (
    load_cs_and_ohlcv,
    compute_structural_features,
    compute_trajectory_features,
    compute_m60_trajectory,
    generate_mp_events,
    load_mp_events_meta,
    WARMUP_DAYS,
    FACTOR_COLS,
    _list_parquet_files,
    CS_DAILY_DIR,
    RAW_DAILY_DIR,
)
from sandbox.experiments.acos21_mp_species import (
    predict_acos21_mp,
    _classify_mp_event_to_species,
    build_species_mp_ic_map,
    OUTPUT_PATH,
    SPECIES_ID,
    MP_WEIGHT,
)
from sandbox.experiments.acos21_mp_walkforward import (
    define_walkforward_windows,
    compute_window_mp_ic,
    screen_events,
)
from sandbox.experiments.acos21_mp_v2_walkforward import (
    compute_cross_window_consistency,
    filter_by_consistency,
    compute_dynamic_mp_weight,
    apply_regime_adjustment,
    compute_market_env_for_date,
    build_walkforward_v2_species_ic,
    CROSS_WINDOW_CONSISTENCY_THRESHOLD,
    MIN_WINDOWS_FOR_CONSISTENCY,
    MP_WEIGHT_BASE,
    MP_WEIGHT_MIN,
    MP_WEIGHT_MAX,
    IC_REFERENCE,
    STABILITY_REFERENCE,
    MIN_SCREENED_EVENTS,
    MIN_AVG_IC,
    REGIME_WEIGHT_MULTIPLIER,
)
from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
WF_PRODUCTION_OUTPUT_PATH = OUTPUT_DIR / "acos21_mp_wf_top20.parquet"
WF_IC_CACHE_PATH = OUTPUT_DIR / "acos21_mp_wf_ic_cache.parquet"
WF_CONSISTENCY_CACHE_PATH = OUTPUT_DIR / "acos21_mp_wf_consistency_cache.parquet"


def precompute_walkforward_ic_cache(latest_train_windows: int = 3) -> bool:
    """预计算最近的 walkforward IC 并缓存

    计算最近 N 个训练窗口的 IC, 用于:
      1. 选择最新训练窗口的 screened events
      2. 计算跨窗口一致性

    Args:
        latest_train_windows: 计算最近 N 个训练窗口 (默认 3, 即 W5/W6/W7)

    Returns:
        True 如果成功, False 如果失败
    """
    print(f"\n[WF IC 缓存] 预计算最近 {latest_train_windows} 个训练窗口 IC")

    windows = define_walkforward_windows()
    # 训练窗口是 W[0..n-2], 最后一个训练窗口是 W[n-2] (用于预测 W[n-1])
    # 当前是 2026-07, 最后一个预测窗口是 W8 (2026-01~06), 训练窗口是 W7 (2025-07~12)
    train_windows = windows[:-1]  # W0 ~ W7
    target_train_windows = train_windows[-latest_train_windows:]  # 最近 N 个

    window_labels = [f"W{w['idx']}" for w in target_train_windows]
    print(f"  计算窗口: {window_labels}")

    all_ic = {}
    for w in target_train_windows:
        idx = w["idx"]
        s, e = w["start"], w["end"]
        print(f"\n  [Window {idx}] {s} ~ {e} (训练)")
        t0 = time.time()
        ic_df = compute_window_mp_ic(s, e)
        elapsed = time.time() - t0
        if ic_df.is_empty():
            print(f"    ✗ 无 IC 数据 ({elapsed:.1f}s)")
            continue

        screened = screen_events(ic_df)
        n_screened = len(screened)
        avg_ic = float(screened["fused_ic"].mean()) if not screened.is_empty() else 0.0
        print(f"    筛选后: {n_screened} 事件, avg_ic={avg_ic:.4f} ({elapsed:.1f}s)")

        all_ic[idx] = ic_df
        del ic_df
        gc.collect()

    if not all_ic:
        print("\n✗ 无 IC 数据可缓存")
        return False

    # 合并所有窗口的 IC (带 window_idx 标识)
    frames = []
    for idx, ic_df in all_ic.items():
        if not ic_df.is_empty():
            df = ic_df.with_columns(pl.lit(idx).alias("window_idx"))
            frames.append(df)

    if not frames:
        print("\n✗ 无 IC 数据可缓存")
        return False

    combined_ic = pl.concat(frames, how="diagonal_relaxed")
    combined_ic.write_parquet(str(WF_IC_CACHE_PATH))
    print(f"\n  IC 缓存保存: {WF_IC_CACHE_PATH} ({len(combined_ic)} 行)")

    # 计算跨窗口一致性
    consistency_df = compute_cross_window_consistency(all_ic)
    if not consistency_df.is_empty():
        consistency_df.write_parquet(str(WF_CONSISTENCY_CACHE_PATH))
        print(f"  一致性缓存保存: {WF_CONSISTENCY_CACHE_PATH} ({len(consistency_df)} 行)")

    return True


def load_walkforward_ic_cache() -> tuple:
    """加载预计算的 walkforward IC 缓存

    Returns:
        (latest_screened_df, consistency_df)
        latest_screened_df: 最新训练窗口的筛选后事件
        consistency_df: 跨窗口一致性统计
    """
    if not WF_IC_CACHE_PATH.exists():
        print(f"✗ IC 缓存不存在: {WF_IC_CACHE_PATH}")
        print(f"  请先运行: python3 sandbox/experiments/acos21_mp_wf_species.py --precompute")
        return pl.DataFrame(), pl.DataFrame()

    cached_ic = pl.read_parquet(str(WF_IC_CACHE_PATH))
    latest_idx = cached_ic["window_idx"].max()
    print(f"  加载 IC 缓存: 最新训练窗口 W{latest_idx}")

    # 筛选最新窗口的 IC
    latest_ic = cached_ic.filter(pl.col("window_idx") == latest_idx)
    latest_screened = screen_events(latest_ic)

    # 加载一致性缓存
    consistency_df = pl.DataFrame()
    if WF_CONSISTENCY_CACHE_PATH.exists():
        consistency_df = pl.read_parquet(str(WF_CONSISTENCY_CACHE_PATH))

    return latest_screened, consistency_df


def predict_acos21_mp_wf(date_key: str, n: int = 20,
                         preloaded_df: Optional[pl.DataFrame] = None,
                         preloaded_events: Optional[pl.DataFrame] = None,
                         preloaded_mp: Optional[pl.DataFrame] = None) -> Optional[pl.DataFrame]:
    """ACOS 2.1-MP Walkforward 生产预测 (v2 4 项改进)

    Args:
        date_key: 8位日期字符串 (如 "20260702")
        n: 返回前N只 (默认20)
        preloaded_df: 预加载的 CS+OHLCV+m60 DataFrame
        preloaded_events: 预加载的 EnhancedEventEngine 事件 wide 表
        preloaded_mp: 预加载的多周期事件长表

    Returns:
        DataFrame [date, symbol, name, score, rank, regime, species_id, ...]
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # === 1. 加载预计算的 IC 缓存 ===
    latest_screened, consistency_df = load_walkforward_ic_cache()
    if latest_screened.is_empty():
        print("✗ 无可用 IC 缓存, 退化为原版 acos21_mp")
        return predict_acos21_mp(date_key, n=n, preloaded_df=preloaded_df,
                                 preloaded_events=preloaded_events, preloaded_mp=preloaded_mp)

    # === 2. 应用 v2 改进 1: 跨窗口一致性筛选 ===
    if not consistency_df.is_empty():
        final_screened = filter_by_consistency(latest_screened, consistency_df)
        n_before = len(latest_screened)
        n_after = len(final_screened)
        print(f"  v2改进1: 跨窗口一致性筛选 {n_before} → {n_after}")
    else:
        final_screened = latest_screened

    # === 3. 应用 v2 改进 2+3: 动态 MP_WEIGHT + 低质量降级 ===
    base_mp_weight = compute_dynamic_mp_weight(final_screened)
    if base_mp_weight == 0.0:
        print(f"  v2改进2+3: 低质量降级, mp_weight=0.0 (退化为原版 acos21)")
    else:
        avg_ic = float(final_screened["fused_ic"].mean())
        avg_stab = float(final_screened["stability"].mean())
        print(f"  v2改进2: 动态 MP_WEIGHT = {base_mp_weight:.3f} (avg_ic={avg_ic:.4f}, avg_stab={avg_stab:.3f})")

    # === 4. 构建 species_mp_ic ===
    species_ic = build_walkforward_v2_species_ic(final_screened)
    n_rev = len(species_ic.get("SP_REVERSAL", {}))
    n_cit = len(species_ic.get("SP_CITIZEN", {}))
    print(f"  物种事件数: REVERSAL={n_rev} CITIZEN={n_cit}")

    # === 5. 加载数据 ===
    if preloaded_df is not None:
        df = preloaded_df
    else:
        df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
        if df.is_empty():
            return None
        df = compute_structural_features(df)
        df = compute_trajectory_features(df)
        df = compute_m60_trajectory(df)

    if df.is_empty():
        return None

    if preloaded_events is not None:
        event_wide = preloaded_events
    else:
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        event_wide = EnhancedEventEngine.compute_events(df)

    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})

    if preloaded_mp is not None:
        mp_events = preloaded_mp
    else:
        mp_events = generate_mp_events(df)

    # === 6. v2 改进 4: Regime-Aware 调整 mp_weight ===
    if base_mp_weight > 0:
        env = compute_market_env_for_date(df, target_dt)
        daily_mp_weight = apply_regime_adjustment(base_mp_weight, env)
        print(f"  v2改进4: Regime-Aware (env={env}, mp_weight={daily_mp_weight:.3f})")
    else:
        daily_mp_weight = 0.0

    # === 7. 预测 ===
    result = predict_acos21_mp(
        date_key, n=n,
        preloaded_df=df,
        preloaded_events=event_wide,
        preloaded_mp=mp_events,
        species_mp_ic_override=species_ic,
        mp_weight_override=daily_mp_weight,
    )

    return result


def replay_acos21_mp_wf(start_date_str: str = "2025-01-01",
                        end_date_str: str = "2026-07-03",
                        n: int = 20) -> pl.DataFrame:
    """ACOS 2.1-MP Walkforward 全量 Replay (v2 4 项改进)

    对指定日期范围的所有交易日进行 walkforward 预测。
    使用预计算的 IC 缓存 (不随日期变化, 代表当前最新的 walkforward IC)。

    Args:
        start_date_str: 起始日期 (YYYY-MM-DD)
        end_date_str: 结束日期 (YYYY-MM-DD)
        n: TopN (默认20)

    Returns:
        全量 top20 DataFrame
    """
    from sandbox.experiments.acos21_mp_compare import load_close_prices, compute_tn_returns

    start_dt = date.fromisoformat(start_date_str)
    end_dt = date.fromisoformat(end_date_str)

    print(f"\n{'='*80}")
    print(f" ACOS 2.1-MP Walkforward Replay (v2 4项改进)")
    print(f" 日期范围: {start_dt} ~ {end_dt}")
    print(f"{'='*80}")

    # === 1. 加载预计算的 IC 缓存 ===
    print("\n[1/4] 加载 walkforward IC 缓存...")
    latest_screened, consistency_df = load_walkforward_ic_cache()
    if latest_screened.is_empty():
        print("✗ 无可用 IC 缓存, 请先运行 --precompute")
        return pl.DataFrame()

    # === 2. 应用 v2 改进 1: 跨窗口一致性筛选 ===
    if not consistency_df.is_empty():
        final_screened = filter_by_consistency(latest_screened, consistency_df)
        print(f"[2/4] v2改进1: 一致性筛选 {len(latest_screened)} → {len(final_screened)}")
    else:
        final_screened = latest_screened
        print(f"[2/4] v2改进1: 无一致性缓存, 跳过")

    # === 3. 应用 v2 改进 2+3: 动态 MP_WEIGHT + 低质量降级 ===
    base_mp_weight = compute_dynamic_mp_weight(final_screened)
    if base_mp_weight == 0.0:
        print(f"[3/4] v2改进2+3: 低质量降级, mp_weight=0.0")
    else:
        avg_ic = float(final_screened["fused_ic"].mean())
        avg_stab = float(final_screened["stability"].mean())
        print(f"[3/4] v2改进2: 动态 MP_WEIGHT = {base_mp_weight:.3f} (avg_ic={avg_ic:.4f}, avg_stab={avg_stab:.3f})")

    # === 4. 构建 species_mp_ic ===
    species_ic = build_walkforward_v2_species_ic(final_screened)
    n_rev = len(species_ic.get("SP_REVERSAL", {}))
    n_cit = len(species_ic.get("SP_CITIZEN", {}))
    print(f"[4/4] 物种事件数: REVERSAL={n_rev} CITIZEN={n_cit}")

    # === 5. 获取交易日 ===
    cs_files = _list_parquet_files(start_dt, end_dt, CS_DAILY_DIR)
    if not cs_files:
        print("✗ 无 CS 数据")
        return pl.DataFrame()

    trading_days = set()
    for f in cs_files:
        try:
            df_d = pl.read_parquet(f, columns=["date"])
            for d in df_d["date"].unique().to_list():
                if start_dt <= d <= end_dt:
                    trading_days.add(d)
        except Exception:
            continue

    trading_days = sorted(trading_days)
    print(f"\n  {len(trading_days)} 个交易日")

    # === 6. 预加载数据 ===
    print(f"  预加载数据 {start_dt} ~ {end_dt} (warmup {WARMUP_DAYS}天)...")
    chunk_df = load_cs_and_ohlcv(start_dt, end_dt, WARMUP_DAYS)
    if chunk_df.is_empty():
        print("✗ 数据为空")
        return pl.DataFrame()

    print(f"  计算特征...")
    chunk_df = compute_structural_features(chunk_df)
    chunk_df = compute_trajectory_features(chunk_df)
    chunk_df = compute_m60_trajectory(chunk_df)

    print(f"  计算事件...")
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    chunk_events = EnhancedEventEngine.compute_events(chunk_df)
    if "code" in chunk_events.columns and "symbol" not in chunk_events.columns:
        chunk_events = chunk_events.rename({"code": "symbol"})

    chunk_mp = generate_mp_events(chunk_df)
    print(f"  MP 事件: {len(chunk_mp)} 行")

    # === 7. 逐日预测 ===
    print(f"\n  开始逐日预测...")
    t0 = time.time()
    all_results = []
    regime_stats = {"strong": 0, "neutral": 0, "weak": 0}

    for j, td in enumerate(trading_days, 1):
        date_key = td.strftime("%Y%m%d")
        try:
            # v2 改进 4: Regime-Aware
            if base_mp_weight > 0:
                env = compute_market_env_for_date(chunk_df, td)
                daily_mp_weight = apply_regime_adjustment(base_mp_weight, env)
                regime_stats[env] = regime_stats.get(env, 0) + 1
            else:
                daily_mp_weight = 0.0

            result = predict_acos21_mp(
                date_key, n=n,
                preloaded_df=chunk_df,
                preloaded_events=chunk_events,
                preloaded_mp=chunk_mp,
                species_mp_ic_override=species_ic,
                mp_weight_override=daily_mp_weight,
            )
            if result is not None and not result.is_empty():
                all_results.append(result)
                if j % 30 == 0 or j == len(trading_days):
                    elapsed = time.time() - t0
                    print(f"  [{j}/{len(trading_days)}] {date_key}: {len(result)} 行 ({elapsed:.0f}s)")
        except Exception as e:
            print(f"  [{j}/{len(trading_days)}] {date_key} 错误: {e}")
            continue

    if not all_results:
        print("\n✗ 无结果")
        return pl.DataFrame()

    final = pl.concat(all_results, how="diagonal_relaxed")
    print(f"\n[完成] 总行数: {len(final)}, 交易日数: {final['date'].n_unique()}")
    print(f"  Regime 分布: strong={regime_stats['strong']}, neutral={regime_stats['neutral']}, weak={regime_stats['weak']}")

    # 保存 (增量合并: 仅替换本次 replay 日期段, 保留其余历史数据)
    from sandbox.experiments.top20_store import merge_replay_result
    final = merge_replay_result(WF_PRODUCTION_OUTPUT_PATH, final)
    final = final.sort(["date", "rank"])
    final.write_parquet(str(WF_PRODUCTION_OUTPUT_PATH))
    print(f"  保存至: {WF_PRODUCTION_OUTPUT_PATH} ({len(final)} 行, {final['date'].n_unique()} 交易日)")

    # 评估
    closes = load_close_prices(start_dt, end_dt)
    if not closes.is_empty():
        print(f"\n  {'窗口':<25} {'天数':>6} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'T+10':>10} {'胜率T+5':>10}")
        print(f"  {'-'*25} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        line = f"  {'OVERALL':<25} {final['date'].n_unique():>6}"
        for nh in [1, 3, 5, 10]:
            daily = compute_tn_returns(final, closes, nh)
            if not daily.is_empty():
                valid = daily.filter(pl.col("avg_return").is_not_null())
                if not valid.is_empty():
                    avg_ret = valid["avg_return"].mean()
                    line += f" {avg_ret*100:>9.3f}%"
                else:
                    line += f" {'N/A':>10}"
            else:
                line += f" {'N/A':>10}"
        daily5 = compute_tn_returns(final, closes, 5)
        if not daily5.is_empty():
            valid5 = daily5.filter(pl.col("avg_return").is_not_null())
            if not valid5.is_empty():
                win_rate = (valid5["avg_return"] > 0).mean()
                line += f" {win_rate*100:>9.1f}%"
        print(line)

    return final


def main():
    """命令行入口: 支持预计算 IC 缓存"""
    import argparse
    parser = argparse.ArgumentParser(description="ACOS 2.1-MP Walkforward 生产预测")
    parser.add_argument("--precompute", action="store_true", help="预计算 walkforward IC 缓存")
    parser.add_argument("--latest-windows", type=int, default=3, help="预计算最近 N 个训练窗口 (默认 3)")
    args = parser.parse_args()

    if args.precompute:
        success = precompute_walkforward_ic_cache(args.latest_windows)
        if success:
            print("\n✓ IC 缓存预计算完成")
        else:
            print("\n✗ IC 缓存预计算失败")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
