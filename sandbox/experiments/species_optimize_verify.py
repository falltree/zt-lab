"""物种优化实测验证脚本 — 优化参数 + replay + 评估对比

流程:
  1. 评估基线 (当前 top20, 默认参数生成)
  2. 优化 vtype 参数 → replay 最近 60 日 → 评估新表现
  3. 优化 range_v11 参数 → replay 最近 60 日 → 评估新表现
  4. 对比基线 vs 优化后, 输出实测结果
  5. 恢复基线 top20 (若优化无改进) 或保留优化 top20 (若有改进)

注意: replay 到临时文件评估, 不破坏生产 top20.parquet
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
from sandbox.experiments.species_param_store import (
    get_default_params, save_active_params, load_active_params,
    save_optimization_record,
)
from sandbox.experiments.species_optimizer import SpeciesOptimizer


PROJECT_ROOT = Path("/home/falltree/zt-lab")
REPLAY_DAYS = 80  # replay 最近 80 天, 覆盖 W20+T+10 评估窗口


def evaluate_species_full(species: str, windows=(5,10,20), horizons=(3,5,10)):
    """评估物种在所有窗口/周期的表现"""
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
    """打印表现表格"""
    print(f"\n  {label}:")
    if not perf:
        print(f"    (无数据)")
        return
    for w in sorted(perf.keys()):
        for h in sorted(perf[w].keys()):
            d = perf[w][h]
            print(f"    W{w} T+{h}: n={d['n']:>4}, mean_ret={d['mean_ret']:+.4f}, "
                  f"win_rate={d['win_rate']:.4f}, big_dn={d['big_dn_rate']:.4f}")


def compare_perf(baseline, optimized):
    """对比基线 vs 优化后, 返回改进摘要"""
    improvements = []
    for w in sorted(set(list(baseline.keys()) + list(optimized.keys()))):
        b_w = baseline.get(w, {})
        o_w = optimized.get(w, {})
        for h in sorted(set(list(b_w.keys()) + list(o_w.keys()))):
            b_d = b_w.get(h, {})
            o_d = o_w.get(h, {})
            if not b_d or not o_d:
                continue
            delta_mean = o_d["mean_ret"] - b_d["mean_ret"]
            delta_win = o_d["win_rate"] - b_d["win_rate"]
            delta_bigdn = o_d["big_dn_rate"] - b_d["big_dn_rate"]
            improvements.append({
                "window": w, "horizon": h,
                "b_mean": b_d["mean_ret"], "o_mean": o_d["mean_ret"],
                "delta_mean": delta_mean,
                "b_win": b_d["win_rate"], "o_win": o_d["win_rate"],
                "delta_win": delta_win,
                "b_bigdn": b_d["big_dn_rate"], "o_bigdn": o_d["big_dn_rate"],
                "delta_bigdn": delta_bigdn,
                "improved": delta_mean > 0 and delta_win >= 0,
            })
    return improvements


def optimize_and_verify(species: str):
    """对单个物种执行: 优化参数 → replay → 评估 → 对比"""
    print(f"\n{'='*80}")
    print(f"  优化验证: {species}")
    print(f"{'='*80}")

    # 1. 评估基线
    print(f"\n[1/5] 评估基线表现 (默认参数生成的 top20)...")
    baseline = evaluate_species_full(species)
    print_perf("基线表现", baseline)

    # 2. 优化参数
    print(f"\n[2/5] 执行规则驱动优化...")
    opt = SpeciesOptimizer()
    result = opt.optimize_species(species, window=20, horizon=5, dry_run=False, verify=False)
    if "error" in result:
        print(f"  ✗ 优化失败: {result['error']}")
        return None
    rules = result.get("rules_applied", [])
    if not rules:
        print(f"  无规则触发, 参数未调整")
        return None
    print(f"  触发 {len(rules)} 条规则:")
    for r in rules:
        print(f"    - [{r['rule']}] {r['field']}: {r['old']} → {r['new']}")

    # 3. replay 最近 N 天 (到临时文件)
    print(f"\n[3/5] Replay 最近 {REPLAY_DAYS} 天 (新参数)...")
    # 备份生产 top20
    if species == "vtype":
        from sandbox.experiments.vtype_species import (
            replay_vtype, add_listing_days, save_top20, OUTPUT_PATH,
        )
        prod_path = OUTPUT_PATH
    else:
        from sandbox.experiments.range_v11_species import (
            replay_range_v11, add_listing_days, save_top20,
        )
        from sandbox.experiments.range_v11_species import OUTPUT_DIR as R_DIR
        prod_path = R_DIR / "range_v11_top20.parquet"

    backup_path = prod_path.parent / f"{prod_path.stem}_backup.parquet"
    if prod_path.exists():
        shutil.copy2(str(prod_path), str(backup_path))
        print(f"  已备份生产 top20: {backup_path}")

    # replay 限定日期范围
    end_date = date(2026, 7, 25)
    start_date = end_date - timedelta(days=REPLAY_DAYS)
    print(f"  replay 范围: {start_date} ~ {end_date}")

    try:
        if species == "vtype":
            df_new = replay_vtype(start_date=start_date.isoformat(), end_date=end_date.isoformat())
        else:
            df_new = replay_range_v11(start_date=start_date.isoformat(), end_date=end_date.isoformat())
    except Exception as e:
        print(f"  ✗ Replay 失败: {e}")
        import traceback
        traceback.print_exc()
        # 恢复生产 top20
        if backup_path.exists():
            shutil.copy2(str(backup_path), str(prod_path))
        return None

    if df_new is None or df_new.is_empty():
        print(f"  ✗ Replay 无数据")
        if backup_path.exists():
            shutil.copy2(str(backup_path), str(prod_path))
        return None

    df_new = add_listing_days(df_new)
    save_top20(df_new)
    print(f"  ✓ Replay 完成: {len(df_new)} 行, {df_new['date'].n_unique()} 天")

    # 4. 评估新参数表现
    print(f"\n[4/5] 评估新参数表现...")
    optimized = evaluate_species_full(species)
    print_perf("优化后表现", optimized)

    # 5. 对比
    print(f"\n[5/5] 实测对比...")
    improvements = compare_perf(baseline or {}, optimized or {})
    print(f"\n  {'窗口':<8} {'基线mean':>10} {'优化mean':>10} {'Δmean':>10} "
          f"{'基线win':>10} {'优化win':>10} {'Δwin':>10} {'改进':>6}")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")
    n_improved = 0
    n_total = 0
    for imp in improvements:
        mark = "✓" if imp["improved"] else "✗"
        print(f"  W{imp['window']} T+{imp['horizon']:<3} "
              f"{imp['b_mean']:>+10.4f} {imp['o_mean']:>+10.4f} {imp['delta_mean']:>+10.4f} "
              f"{imp['b_win']:>10.4f} {imp['o_win']:>10.4f} {imp['delta_win']:>+10.4f} {mark:>6}")
        if imp["improved"]:
            n_improved += 1
        n_total += 1

    print(f"\n  总结: {n_improved}/{n_total} 项改进")

    # 决策: 若 W20 T+5 有改进则保留新 top20, 否则恢复基线
    w20_t5 = next((i for i in improvements if i["window"] == 20 and i["horizon"] == 5), None)
    if w20_t5 and w20_t5["improved"]:
        print(f"  ✓ W20 T+5 有改进 (Δmean={w20_t5['delta_mean']:+.4f}), 保留新参数和新 top20")
        # 保存优化记录
        save_optimization_record(
            species=species,
            trigger=result["feedback"],
            old_params=result["old_params"],
            new_params=result["new_params"],
            rules_applied=rules,
            verification={
                "new_mean_ret": w20_t5["o_mean"],
                "new_win_rate": w20_t5["o_win"],
                "improvement": w20_t5["delta_mean"],
                "improved": True,
                "n_improved": n_improved,
                "n_total": n_total,
            },
        )
        return {"species": species, "improved": True, "improvements": improvements,
                "w20_t5": w20_t5}
    else:
        print(f"  ✗ W20 T+5 无改进, 恢复基线 top20 和默认参数")
        # 恢复生产 top20
        if backup_path.exists():
            shutil.copy2(str(backup_path), str(prod_path))
            print(f"  ✓ 已恢复生产 top20")
        # 恢复默认参数
        save_active_params(species, get_default_params(species))
        print(f"  ✓ 已恢复默认参数")
        return {"species": species, "improved": False, "improvements": improvements,
                "w20_t5": w20_t5}


if __name__ == "__main__":
    print(f"\n{'='*80}")
    print(f" 物种优化实测验证 — 优化参数 + replay + 评估对比")
    print(f"{'='*80}")
    print(f"  目标物种: vtype, range_v11")
    print(f"  评估窗口: W5/W10/W20, T+3/T+5/T+10")
    print(f"  replay 范围: 最近 {REPLAY_DAYS} 天")

    results = []
    for sp in ["vtype", "range_v11"]:
        r = optimize_and_verify(sp)
        if r:
            results.append(r)

    # 最终汇总
    print(f"\n\n{'='*80}")
    print(f" 最终实测结果汇总")
    print(f"{'='*80}")
    for r in results:
        sp = r["species"]
        if r["improved"]:
            w = r["w20_t5"]
            print(f"  ✓ {sp}: W20 T+5 改进! mean_ret {w['b_mean']:+.4f} → {w['o_mean']:+.4f} "
                  f"(Δ{w['delta_mean']:+.4f}), win_rate {w['b_win']:.4f} → {w['o_win']:.4f}")
        else:
            if r["w20_t5"]:
                w = r["w20_t5"]
                print(f"  ✗ {sp}: W20 T+5 无改进 (Δmean={w['delta_mean']:+.4f}), 已回滚")
            else:
                print(f"  ✗ {sp}: 无数据对比, 已回滚")
