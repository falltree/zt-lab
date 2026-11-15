"""vtype 参数扫描验证 — 尝试多个参数方向, 找到真正有改进的

发现: 默认规则"收紧过滤"让 vtype 变差 (Δ-0.0328)
假设: vtype 样本太少 (W20 n=66), 收紧让样本更极端 → 应该放宽增加样本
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
from sandbox.experiments.vtype_species import (
    replay_vtype, add_listing_days, save_top20, OUTPUT_PATH,
)

REPLAY_DAYS = 80
END_DATE = date(2026, 7, 25)
START_DATE = END_DATE - timedelta(days=REPLAY_DAYS)

# 参数候选 (不同方向)
PARAM_CANDIDATES = [
    # 方向1: 放宽过滤 (增加样本)
    {"name": "放宽过滤", "params": {
        "pre_ret_5d_threshold": -0.04, "daily_ret_threshold": 0.025,
        "pre_ret_20d_threshold": -0.08, "neg_penalty_scale": 0.4,
    }},
    # 方向2: 大幅放宽
    {"name": "大幅放宽", "params": {
        "pre_ret_5d_threshold": -0.035, "daily_ret_threshold": 0.02,
        "pre_ret_20d_threshold": -0.06, "neg_penalty_scale": 0.3,
    }},
    # 方向3: 仅减少负信号惩罚
    {"name": "减少惩罚", "params": {
        "pre_ret_5d_threshold": -0.05, "daily_ret_threshold": 0.03,
        "pre_ret_20d_threshold": -0.10, "neg_penalty_scale": 0.3,
    }},
    # 方向4: 增加负信号惩罚 (与默认相反)
    {"name": "增加惩罚", "params": {
        "pre_ret_5d_threshold": -0.05, "daily_ret_threshold": 0.03,
        "pre_ret_20d_threshold": -0.10, "neg_penalty_scale": 0.7,
    }},
    # 方向5: 放宽5d + 严惩假反弹
    {"name": "宽进严罚", "params": {
        "pre_ret_5d_threshold": -0.04, "daily_ret_threshold": 0.025,
        "pre_ret_20d_threshold": -0.10, "neg_penalty_scale": 0.7,
    }},
]


def evaluate_w20_t5():
    """评估当前 top20 的 W20 T+5 表现"""
    ev = SpeciesFeedbackEvaluator()
    r = ev.evaluate_species("vtype", windows=[20], horizons=[5])
    if "error" in r:
        return None
    hd = r.get("windows", {}).get(20, {}).get("horizons", {}).get(5, {})
    return hd if hd.get("n", 0) > 0 else None


def main():
    # 备份基线 top20
    baseline_path = OUTPUT_PATH.parent / "vtype_top20_baseline.parquet"
    prod_path = OUTPUT_PATH
    if not baseline_path.exists():
        shutil.copy2(str(prod_path), str(baseline_path))

    # 评估基线
    print(f"\n{'='*80}")
    print(f" vtype 参数扫描验证")
    print(f"{'='*80}")
    print(f"  replay 范围: {START_DATE} ~ {END_DATE} (最近 {REPLAY_DAYS} 天)")

    # 恢复基线 top20 评估基线表现
    shutil.copy2(str(baseline_path), str(prod_path))
    save_active_params("vtype", get_default_params("vtype"))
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

        # 保存参数
        save_active_params("vtype", params)

        # replay
        try:
            # 重新加载模块以同步参数
            import importlib
            import sandbox.experiments.vtype_species as v_mod
            importlib.reload(v_mod)

            df = v_mod.replay_vtype(
                start_date=START_DATE.isoformat(),
                end_date=END_DATE.isoformat(),
            )
            if df is None or df.is_empty():
                print(f"  ✗ Replay 无数据")
                results.append({"name": name, "params": params, "result": None})
                continue

            df = v_mod.add_listing_days(df)
            v_mod.save_top20(df)
            print(f"  Replay: {len(df)} 行, {df['date'].n_unique()} 天")

            # 评估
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
        # 保存最佳参数
        save_active_params("vtype", best["params"])
        print(f"    已保存为激活参数")
    else:
        print(f"\n  ✗ 所有方向均无改进, 恢复基线")
        # 恢复基线 top20 和默认参数
        shutil.copy2(str(baseline_path), str(prod_path))
        save_active_params("vtype", get_default_params("vtype"))
        print(f"    已恢复基线")


if __name__ == "__main__":
    main()
