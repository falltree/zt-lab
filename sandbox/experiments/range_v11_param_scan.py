"""range_v11 参数扫描验证 — 尝试多个参数方向, 找到真正有改进的

range_v11 基线 W20 T+5: mean_ret=-0.0846, win_rate=0.1269, big_dn=0.6808
表现极差, 尝试多个方向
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
from sandbox.experiments.range_v11_species import (
    replay_range_v11, add_listing_days, save_top20,
)
from sandbox.experiments.range_v11_species import OUTPUT_DIR as R_DIR

REPLAY_DAYS = 80
END_DATE = date(2026, 7, 25)
START_DATE = END_DATE - timedelta(days=REPLAY_DAYS)

PROD_PATH = R_DIR / "range_v11_top20.parquet"
BASELINE_PATH = R_DIR / "range_v11_top20_baseline.parquet"

# 参数候选 (不同方向)
PARAM_CANDIDATES = [
    # 方向1: 严格共振 (提高 min_n + alpha)
    {"name": "严格共振", "params": {
        "k_value": 60, "alpha_value": 0.4, "min_n_value": 5, "lambda_value": 0.8, "top_n": 20,
    }},
    # 方向2: 宽松覆盖 (增加 K + 降低 min_n)
    {"name": "宽松覆盖", "params": {
        "k_value": 90, "alpha_value": 0.1, "min_n_value": 2, "lambda_value": 0.3, "top_n": 20,
    }},
    # 方向3: 聚焦头部 (减少 K + 提高 alpha)
    {"name": "聚焦头部", "params": {
        "k_value": 50, "alpha_value": 0.5, "min_n_value": 3, "lambda_value": 0.5, "top_n": 20,
    }},
    # 方向4: 减少输出 (top_n=10)
    {"name": "精选10", "params": {
        "k_value": 70, "alpha_value": 0.3, "min_n_value": 4, "lambda_value": 0.6, "top_n": 10,
    }},
    # 方向5: 大幅严格 (min_n=6 + K=40)
    {"name": "大幅严格", "params": {
        "k_value": 40, "alpha_value": 0.5, "min_n_value": 6, "lambda_value": 1.0, "top_n": 20,
    }},
]


def evaluate_w20_t5():
    """评估当前 top20 的 W20 T+5 表现"""
    ev = SpeciesFeedbackEvaluator()
    r = ev.evaluate_species("range_v11", windows=[20], horizons=[5])
    if "error" in r:
        return None
    hd = r.get("windows", {}).get(20, {}).get("horizons", {}).get(5, {})
    return hd if hd.get("n", 0) > 0 else None


def main():
    # 备份基线 top20
    if not BASELINE_PATH.exists():
        shutil.copy2(str(PROD_PATH), str(BASELINE_PATH))

    # 恢复基线 top20 评估基线表现
    shutil.copy2(str(BASELINE_PATH), str(PROD_PATH))
    save_active_params("range_v11", get_default_params("range_v11"))

    print(f"\n{'='*80}")
    print(f" range_v11 参数扫描验证")
    print(f"{'='*80}")
    print(f"  replay 范围: {START_DATE} ~ {END_DATE} (最近 {REPLAY_DAYS} 天)")

    baseline = evaluate_w20_t5()
    print(f"\n  基线 (默认参数): n={baseline['n']}, mean_ret={baseline['mean_ret']:+.4f}, "
          f"win_rate={baseline['win_rate']:.4f}, big_dn={baseline['big_dn_rate']:.4f}")

    # 扫描每个候选
    results = []
    for i, cand in enumerate(PARAM_CANDIDATES):
        name = cand["name"]
        params = cand["params"]
        print(f"\n[{i+1}/{len(PARAM_CANDIDATES)}] 方向: {name}")
        print(f"  参数: {params}")

        save_active_params("range_v11", params)

        try:
            import importlib
            import sandbox.experiments.range_v11_species as r_mod
            importlib.reload(r_mod)

            df = r_mod.replay_range_v11(
                start_date=START_DATE.isoformat(),
                end_date=END_DATE.isoformat(),
            )
            if df is None or df.is_empty():
                print(f"  ✗ Replay 无数据")
                results.append({"name": name, "params": params, "result": None})
                continue

            df = r_mod.add_listing_days(df)
            r_mod.save_top20(df)
            print(f"  Replay: {len(df)} 行, {df['date'].n_unique()} 天")

            perf = evaluate_w20_t5()
            if perf is None:
                print(f"  ✗ 无评估数据")
                results.append({"name": name, "params": params, "result": None})
                continue

            delta_mean = perf["mean_ret"] - baseline["mean_ret"]
            delta_win = perf["win_rate"] - baseline["win_rate"]
            improved = delta_mean > 0
            mark = "✓ 改进" if improved else "✗ 变差"
            print(f"  结果: n={perf['n']}, mean_ret={perf['mean_ret']:+.4f} (Δ{delta_mean:+.4f}), "
                  f"win_rate={perf['win_rate']:.4f} (Δ{delta_win:+.4f}) [{mark}]")

            results.append({
                "name": name, "params": params, "result": perf,
                "delta_mean": delta_mean, "delta_win": delta_win, "improved": improved,
            })
        except Exception as e:
            print(f"  ✗ 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append({"name": name, "params": params, "result": None})

    # 汇总
    print(f"\n\n{'='*80}")
    print(f" 扫描汇总")
    print(f"{'='*80}")
    print(f"  基线: mean_ret={baseline['mean_ret']:+.4f}, win_rate={baseline['win_rate']:.4f}")
    print(f"\n  {'方向':<12} {'mean_ret':>10} {'Δmean':>10} {'win_rate':>10} {'Δwin':>10} {'n':>6} {'结果':>6}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6}")
    best = None
    for r in results:
        if r.get("result") is None:
            print(f"  {r['name']:<12} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>6} {'失败':>6}")
            continue
        p = r["result"]
        mark = "✓" if r["improved"] else "✗"
        print(f"  {r['name']:<12} {p['mean_ret']:>+10.4f} {r['delta_mean']:>+10.4f} "
              f"{p['win_rate']:>10.4f} {r['delta_win']:>+10.4f} {p['n']:>6} {mark:>6}")
        if r["improved"] and (best is None or r["delta_mean"] > best["delta_mean"]):
            best = r

    if best:
        print(f"\n  ✓ 最佳改进方向: {best['name']}")
        print(f"    参数: {best['params']}")
        print(f"    改进: Δmean={best['delta_mean']:+.4f}, Δwin={best['delta_win']:+.4f}")
        save_active_params("range_v11", best["params"])
        print(f"    已保存为激活参数")
    else:
        print(f"\n  ✗ 所有方向均无改进, 恢复基线")
        shutil.copy2(str(BASELINE_PATH), str(PROD_PATH))
        save_active_params("range_v11", get_default_params("range_v11"))
        print(f"    已恢复基线")


if __name__ == "__main__":
    main()
