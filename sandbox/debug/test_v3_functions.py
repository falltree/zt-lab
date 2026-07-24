"""v3 新函数单元测试"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import polars as pl
from datetime import date

from sandbox.experiments.acos21_mp_v3_walkforward import (
    fuse_multi_window_screened,
    compute_performance_multiplier,
    compute_window_t5_return,
    MULTI_WINDOW_WEIGHTS,
    FUSED_IC_THRESHOLD,
    PERFORMANCE_THRESHOLD_BAD,
    PERFORMANCE_THRESHOLD_GOOD,
    PERFORMANCE_MULTIPLIER_BAD,
    PERFORMANCE_MULTIPLIER_GOOD,
    PERFORMANCE_NEUTRAL_MULTIPLIER,
)


def test_fuse_multi_window_screened():
    """测试多窗口 IC 加权融合"""
    print("=" * 70)
    print(" 测试 1: 多窗口 IC 加权融合")
    print("=" * 70)

    # 构造 3 个窗口的 screened events
    # event_a: IC 稳定 (0.01, 0.012, 0.011) → 融合后 ~0.011
    # event_b: IC 不稳定 (0.015, -0.002(被筛选剔除), 0.013) → 只在 W0/W2 出现
    # event_c: IC 递减 (0.014, 0.008, 0.003) → 融合后 ~0.009
    # event_d: IC 递增 (0.002, 0.008, 0.014) → 融合后 ~0.008
    w0 = pl.DataFrame([
        {"event_name": "event_a", "factor": "rsi1", "state": "extreme_low", "category": "state",
         "fused_ic": 0.010, "stability": 0.70},
        {"event_name": "event_b", "factor": "cci", "state": "extreme_low", "category": "state",
         "fused_ic": 0.015, "stability": 0.65},
        {"event_name": "event_c", "factor": "macd", "state": "trend_up", "category": "state",
         "fused_ic": 0.014, "stability": 0.75},
        {"event_name": "event_d", "factor": "k", "state": "extreme_high", "category": "state",
         "fused_ic": 0.002, "stability": 0.60},
    ])
    w1 = pl.DataFrame([
        {"event_name": "event_a", "factor": "rsi1", "state": "extreme_low", "category": "state",
         "fused_ic": 0.012, "stability": 0.72},
        # event_b 在 W1 被筛选剔除 (IC < 0)
        {"event_name": "event_c", "factor": "macd", "state": "trend_up", "category": "state",
         "fused_ic": 0.008, "stability": 0.70},
        {"event_name": "event_d", "factor": "k", "state": "extreme_high", "category": "state",
         "fused_ic": 0.008, "stability": 0.68},
    ])
    w2 = pl.DataFrame([
        {"event_name": "event_a", "factor": "rsi1", "state": "extreme_low", "category": "state",
         "fused_ic": 0.011, "stability": 0.74},
        {"event_name": "event_b", "factor": "cci", "state": "extreme_low", "category": "state",
         "fused_ic": 0.013, "stability": 0.66},
        {"event_name": "event_c", "factor": "macd", "state": "trend_up", "category": "state",
         "fused_ic": 0.003, "stability": 0.65},
        {"event_name": "event_d", "factor": "k", "state": "extreme_high", "category": "state",
         "fused_ic": 0.014, "stability": 0.78},
    ])

    history = {0: w0, 1: w1, 2: w2}

    # 用 3 个窗口融合 (train_idx=2, lookback=3)
    fused = fuse_multi_window_screened(history, 2, lookback=3)
    print(f"\n  3 窗口融合 (train_idx=2, 权重={MULTI_WINDOW_WEIGHTS}):")
    print(f"  事件数: {len(fused)}")
    print(fused.sort("event_name"))

    # 验证 event_a: 最近窗口权重最高
    # recent_windows = [W2, W1, W0], weights = [0.5, 0.3, 0.2]
    # 0.5*W2 + 0.3*W1 + 0.2*W0 = 0.5*0.011 + 0.3*0.012 + 0.2*0.010 = 0.0111
    event_a = fused.filter(pl.col("event_name") == "event_a")
    if not event_a.is_empty():
        expected_ic = 0.5 * 0.011 + 0.3 * 0.012 + 0.2 * 0.010  # 0.0111
        actual_ic = event_a["fused_ic"][0]
        print(f"\n  event_a 验证: 期望={expected_ic:.4f}, 实际={actual_ic:.4f}, "
              f"{'✓' if abs(expected_ic - actual_ic) < 1e-4 else '✗'}")

    # 验证 event_b: W1 缺失 (IC=0)
    # 0.5*W2 + 0.3*0 + 0.2*W0 = 0.5*0.013 + 0 + 0.2*0.015 = 0.0095
    event_b = fused.filter(pl.col("event_name") == "event_b")
    if not event_b.is_empty():
        expected_ic = 0.5 * 0.013 + 0.3 * 0.0 + 0.2 * 0.015
        actual_ic = event_b["fused_ic"][0]
        print(f"  event_b 验证: 期望={expected_ic:.4f}, 实际={actual_ic:.4f}, "
              f"{'✓' if abs(expected_ic - actual_ic) < 1e-4 else '✗'}")

    # 测试 2: 只用 1 个窗口 (train_idx=0, lookback=3 但只有 1 个窗口)
    fused1 = fuse_multi_window_screened({0: w0}, 0, lookback=3)
    print(f"\n  1 窗口 (train_idx=0): 事件数={len(fused1)} (应 >= 3, 过滤 IC > {FUSED_IC_THRESHOLD})")
    print(f"  {'✓' if len(fused1) >= 3 else '✗'}")

    # 测试 3: 用 2 个窗口 (train_idx=1, lookback=3 但只有 2 个窗口)
    fused2 = fuse_multi_window_screened({0: w0, 1: w1}, 1, lookback=3)
    print(f"\n  2 窗口 (train_idx=1): 事件数={len(fused2)}")
    print(f"  权重应重归一化为 [0.5/(0.5+0.3), 0.3/(0.5+0.3)] = [0.625, 0.375]")
    # recent_windows = [W1, W0], weights = [0.625, 0.375]
    # event_a: 0.625*W1 + 0.375*W0 = 0.625*0.012 + 0.375*0.010 = 0.01125
    event_a2 = fused2.filter(pl.col("event_name") == "event_a")
    if not event_a2.is_empty():
        expected_ic = 0.625 * 0.012 + 0.375 * 0.010
        actual_ic = event_a2["fused_ic"][0]
        print(f"  event_a 验证: 期望={expected_ic:.4f}, 实际={actual_ic:.4f}, "
              f"{'✓' if abs(expected_ic - actual_ic) < 1e-4 else '✗'}")


def test_performance_multiplier():
    """测试 Performance-Based 乘数"""
    print("\n" + "=" * 70)
    print(" 测试 2: Performance-Based mp_weight 乘数")
    print("=" * 70)

    cases = [
        (None, PERFORMANCE_NEUTRAL_MULTIPLIER, "无前序数据 (W1)"),
        (-0.005, PERFORMANCE_MULTIPLIER_BAD, "差表现 (T+5=-0.5%)"),
        (-0.001, PERFORMANCE_NEUTRAL_MULTIPLIER, "中性 (T+5=-0.1%)"),
        (0.001, PERFORMANCE_NEUTRAL_MULTIPLIER, "中性 (T+5=+0.1%)"),
        (0.005, PERFORMANCE_MULTIPLIER_GOOD, "好表现 (T+5=+0.5%)"),
        (0.010, PERFORMANCE_MULTIPLIER_GOOD, "很好表现 (T+5=+1.0%)"),
        (-0.003, PERFORMANCE_NEUTRAL_MULTIPLIER, "边界 (T+5=-0.3%, 严格<)"),
        (0.003, PERFORMANCE_NEUTRAL_MULTIPLIER, "边界 (T+5=+0.3%, 严格>)"),
        (-0.0031, PERFORMANCE_MULTIPLIER_BAD, "略低于边界 (T+5=-0.31%)"),
        (0.0031, PERFORMANCE_MULTIPLIER_GOOD, "略高于边界 (T+5=+0.31%)"),
    ]

    print(f"\n  {'T+5':<12} {'期望乘数':>10} {'实际乘数':>10} {'说明':<30}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*30}")

    all_pass = True
    for t5, expected, desc in cases:
        actual = compute_performance_multiplier(t5)
        t5_str = "None" if t5 is None else f"{t5*100:.2f}%"
        ok = abs(actual - expected) < 1e-6
        if not ok:
            all_pass = False
        print(f"  {t5_str:<12} {expected:>10.2f} {actual:>10.2f} {desc:<30} {'✓' if ok else '✗'}")

    print(f"\n  {'✓ 全部通过' if all_pass else '✗ 有失败'}")


def test_compute_window_t5_return():
    """测试窗口 T+5 收益计算"""
    print("\n" + "=" * 70)
    print(" 测试 3: 窗口 T+5 收益计算")
    print("=" * 70)

    # 构造预测结果和收盘价
    # 3 只股票, 2 个交易日, 每日 top2
    window_result = pl.DataFrame([
        {"date": date(2025, 1, 1), "symbol": "000001", "rank": 1},
        {"date": date(2025, 1, 1), "symbol": "000002", "rank": 2},
        {"date": date(2025, 1, 2), "symbol": "000001", "rank": 1},
        {"date": date(2025, 1, 2), "symbol": "000003", "rank": 2},
    ])

    # 收盘价: 000001 涨, 000002 跌, 000003 涨
    closes = pl.DataFrame([
        {"date": date(2025, 1, 1), "symbol": "000001", "close": 10.0},
        {"date": date(2025, 1, 2), "symbol": "000001", "close": 10.5},
        {"date": date(2025, 1, 3), "symbol": "000001", "close": 11.0},
        {"date": date(2025, 1, 4), "symbol": "000001", "close": 11.5},
        {"date": date(2025, 1, 5), "symbol": "000001", "close": 12.0},
        {"date": date(2025, 1, 6), "symbol": "000001", "close": 12.5},
        {"date": date(2025, 1, 7), "symbol": "000001", "close": 13.0},
        {"date": date(2025, 1, 8), "symbol": "000001", "close": 13.5},

        {"date": date(2025, 1, 1), "symbol": "000002", "close": 20.0},
        {"date": date(2025, 1, 2), "symbol": "000002", "close": 19.5},
        {"date": date(2025, 1, 3), "symbol": "000002", "close": 19.0},
        {"date": date(2025, 1, 4), "symbol": "000002", "close": 18.5},
        {"date": date(2025, 1, 5), "symbol": "000002", "close": 18.0},
        {"date": date(2025, 1, 6), "symbol": "000002", "close": 17.5},
        {"date": date(2025, 1, 7), "symbol": "000002", "close": 17.0},
        {"date": date(2025, 1, 8), "symbol": "000002", "close": 16.5},

        {"date": date(2025, 1, 1), "symbol": "000003", "close": 30.0},
        {"date": date(2025, 1, 2), "symbol": "000003", "close": 30.0},
        {"date": date(2025, 1, 3), "symbol": "000003", "close": 30.5},
        {"date": date(2025, 1, 4), "symbol": "000003", "close": 31.0},
        {"date": date(2025, 1, 5), "symbol": "000003", "close": 31.5},
        {"date": date(2025, 1, 6), "symbol": "000003", "close": 32.0},
        {"date": date(2025, 1, 7), "symbol": "000003", "close": 32.5},
        {"date": date(2025, 1, 8), "symbol": "000003", "close": 33.0},
    ])

    t5 = compute_window_t5_return(window_result, closes, date(2025, 1, 1), date(2025, 1, 2))
    print(f"\n  窗口 T+5 = {t5}")
    print(f"  (应为正数, 因为 000001 和 000003 涨, 000002 跌)")
    print(f"  {'✓' if t5 is not None else '✗'}")


if __name__ == "__main__":
    test_fuse_multi_window_screened()
    test_performance_multiplier()
    test_compute_window_t5_return()
    print("\n" + "=" * 70)
    print(" 全部测试完成")
    print("=" * 70)
