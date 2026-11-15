"""公平基线验证 — 用默认参数 replay 80天 作为真正基线, 对比最佳参数

vtype 最佳参数 (大幅放宽): pre_ret_5d=-0.035, daily_ret=0.02, pre_ret_20d=-0.06, neg_penalty=0.3
range_v11 最佳参数 (大幅严格): K=40, alpha=0.5, min_n=6, lambda=1.0, top_n=20

流程:
  1. 保存当前最佳参数 top20 (已 replay 80天)
  2. 用默认参数 replay 80天 → 评估 W20 T+5 (公平基线)
  3. 恢复最佳参数 top20 → 评估 W20 T+5
  4. 对比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import shutil
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from sandbox.experiments.species_feedback import SpeciesFeedbackEvaluator
from sandbox.experiments.species_param_store import save_active_params, get_default_params

REPLAY_DAYS = 80
END_DATE = date(2026, 7, 25)
START_DATE = END_DATE - timedelta(days=REPLAY_DAYS)

VTYPE_PROD = Path("/home/falltree/zt-lab/sandbox/experiments/vtype_top20.parquet")
VTYPE_BEST = Path("/home/falltree/zt-lab/sandbox/experiments/vtype_top20_best.parquet")
RANGE_PROD = Path("/home/falltree/zt-lab/sandbox/experiments/range_v11_top20.parquet")
RANGE_BEST = Path("/home/falltree/zt-lab/sandbox/experiments/range_v11_top20_best.parquet")

VTYPE_BEST_PARAMS = {
    "pre_ret_5d_threshold": -0.035, "daily_ret_threshold": 0.02,
    "pre_ret_20d_threshold": -0.06, "neg_penalty_scale": 0.3,
}
RANGE_BEST_PARAMS = {
    "k_value": 40, "alpha_value": 0.5, "min_n_value": 6, "lambda_value": 1.0, "top_n": 20,
}


def evaluate_w(species, windows=(5,10,20), horizons=(3,5,10)):
    ev = SpeciesFeedbackEvaluator()
    r = ev.evaluate_species(species, windows=list(windows), horizons=list(horizons))
    if "error" in r:
        return None
    out = {}
    for w in windows:
        wd = r.get("windows", {}).get(w, {})
        out[w] = {}
        for h in horizons:
            hd = wd.get("horizons", {}).get(h, {})
            if hd.get("n", 0) > 0:
                out[w][h] = hd
    return out


def print_perf(label, perf):
    print(f"\n  {label}:")
    if not perf:
        print(f"    (无数据)")
        return
    for w in sorted(perf.keys()):
        for h in sorted(perf[w].keys()):
            d = perf[w][h]
            print(f"    W{w} T+{h}: n={d['n']:>4}, mean_ret={d['mean_ret']:+.4f}, "
                  f"win_rate={d['win_rate']:.4f}, big_dn={d['big_dn_rate']:.4f}")


def replay_vtype_80(params_name, params):
    """replay vtype 80天"""
    import importlib
    import sandbox.experiments.vtype_species as v_mod

    save_active_params("vtype", params)
    importlib.reload(v_mod)

    df = v_mod.replay_vtype(start_date=START_DATE.isoformat(), end_date=END_DATE.isoformat())
    if df is None or df.is_empty():
        return None
    df = v_mod.add_listing_days(df)
    v_mod.save_top20(df)
    return df


def replay_range_80(params_name, params):
    """replay range_v11 80天"""
    import importlib
    import sandbox.experiments.range_v11_species as r_mod

    save_active_params("range_v11", params)
    importlib.reload(r_mod)

    df = r_mod.replay_range_v11(start_date=START_DATE.isoformat(), end_date=END_DATE.isoformat())
    if df is None or df.is_empty():
        return None
    df = r_mod.add_listing_days(df)
    r_mod.save_top20(df)
    return df


def main():
    print(f"\n{'='*80}")
    print(f" 公平基线验证 — 默认参数 vs 最佳参数 (replay 最近 {REPLAY_DAYS} 天)")
    print(f"{'='*80}")
    print(f"  replay 范围: {START_DATE} ~ {END_DATE}")

    # ========== vtype ==========
    print(f"\n{'='*80}")
    print(f" vtype 公平对比")
    print(f"{'='*80}")

    # 1. 保存当前最佳参数 top20
    if VTYPE_PROD.exists():
        shutil.copy2(str(VTYPE_PROD), str(VTYPE_BEST))
        print(f"\n  已保存最佳参数 top20: {VTYPE_BEST}")

    # 2. 评估最佳参数表现 (当前 top20)
    print(f"\n[1] 评估最佳参数 (大幅放宽) 表现...")
    best_perf = evaluate_w("vtype")
    print_perf("最佳参数 (大幅放宽)", best_perf)

    # 3. 用默认参数 replay 80天
    print(f"\n[2] 用默认参数 replay 80天 (公平基线)...")
    df = replay_vtype_80("默认", get_default_params("vtype"))
    if df is None:
        print(f"  ✗ Replay 失败")
    else:
        print(f"  Replay: {len(df)} 行, {df['date'].n_unique()} 天")

    # 4. 评估默认参数表现
    print(f"\n[3] 评估默认参数 (公平基线) 表现...")
    default_perf = evaluate_w("vtype")
    print_perf("默认参数 (公平基线)", default_perf)

    # 5. 恢复最佳参数 top20
    if VTYPE_BEST.exists():
        shutil.copy2(str(VTYPE_BEST), str(VTYPE_PROD))
    save_active_params("vtype", VTYPE_BEST_PARAMS)
    print(f"\n  已恢复最佳参数 top20 和激活参数")

    # ========== range_v11 ==========
    print(f"\n{'='*80}")
    print(f" range_v11 公平对比")
    print(f"{'='*80}")

    # 1. 保存当前最佳参数 top20
    if RANGE_PROD.exists():
        shutil.copy2(str(RANGE_PROD), str(RANGE_BEST))
        print(f"\n  已保存最佳参数 top20: {RANGE_BEST}")

    # 2. 评估最佳参数表现
    print(f"\n[1] 评估最佳参数 (大幅严格) 表现...")
    best_perf_r = evaluate_w("range_v11")
    print_perf("最佳参数 (大幅严格)", best_perf_r)

    # 3. 用默认参数 replay 80天
    print(f"\n[2] 用默认参数 replay 80天 (公平基线)...")
    df = replay_range_80("默认", get_default_params("range_v11"))
    if df is None:
        print(f"  ✗ Replay 失败")
    else:
        print(f"  Replay: {len(df)} 行, {df['date'].n_unique()} 天")

    # 4. 评估默认参数表现
    print(f"\n[3] 评估默认参数 (公平基线) 表现...")
    default_perf_r = evaluate_w("range_v11")
    print_perf("默认参数 (公平基线)", default_perf_r)

    # 5. 恢复最佳参数 top20
    if RANGE_BEST.exists():
        shutil.copy2(str(RANGE_BEST), str(RANGE_PROD))
    save_active_params("range_v11", RANGE_BEST_PARAMS)
    print(f"\n  已恢复最佳参数 top20 和激活参数")

    # ========== 最终汇总 ==========
    print(f"\n\n{'='*80}")
    print(f" 公平对比汇总 (默认参数 vs 最佳参数, replay 最近 {REPLAY_DAYS} 天)")
    print(f"{'='*80}")

    for sp, def_p, best_p in [("vtype", default_perf, best_perf), ("range_v11", default_perf_r, best_perf_r)]:
        print(f"\n  [{sp}]")
        print(f"  {'窗口':<10} {'默认mean':>10} {'最佳mean':>10} {'Δmean':>10} "
              f"{'默认win':>10} {'最佳win':>10} {'Δwin':>10} {'改进':>6}")
        print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")
        for w in [5, 10, 20]:
            for h in [3, 5, 10]:
                d = (def_p or {}).get(w, {}).get(h)
                b = (best_p or {}).get(w, {}).get(h)
                if not d or not b:
                    continue
                dm = b["mean_ret"] - d["mean_ret"]
                dw = b["win_rate"] - d["win_rate"]
                mark = "✓" if dm > 0 else "✗"
                print(f"  W{w} T+{h:<3} {d['mean_ret']:>+10.4f} {b['mean_ret']:>+10.4f} {dm:>+10.4f} "
                      f"{d['win_rate']:>10.4f} {b['win_rate']:>10.4f} {dw:>+10.4f} {mark:>6}")


if __name__ == "__main__":
    main()
