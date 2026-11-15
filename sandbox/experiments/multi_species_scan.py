"""通用物种参数扫描验证 — 对多个物种尝试不同参数方向, 找到有改进的

支持物种: cross_mp, reversal, vanguard, smart_gated
方法: 通过 trainhub subprocess replay 最近 N 天 → 评估 W20 T+5 → 对比默认参数基线

执行流程:
  1. 用默认参数 replay 作为公平基线
  2. 尝试多个参数候选方向
  3. 评估 W20 T+5 (20日窗口, T+5收益)
  4. 选择改进最大的参数, 保存为激活参数
  5. 无改进则恢复基线
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from sandbox.experiments.species_feedback import SpeciesFeedbackEvaluator
from sandbox.experiments.species_param_store import save_active_params, get_default_params

# 扫描配置: 最近 60 天 (平衡速度与样本量)
REPLAY_DAYS = 60
END_DATE = date(2026, 7, 25)
START_DATE = END_DATE - timedelta(days=REPLAY_DAYS)

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"

# trainhub replay 命令映射
SPECIES_REPLAY_CMD = {
    "cross_mp":   "cross-mp-replay",
    "reversal":   "reversal-replay",
    "vanguard":   "vanguard-replay",
    "smart_gated": "smart-gated-replay",
    "v2":         "acos21-mp-replay",
    "v4":         "v4-replay",
    "v8":         "v8-replay",
    "v21":         "v21-replay",
}

SPECIES_OUTPUT = {
    "cross_mp":    "cross_mp_top20.parquet",
    "reversal":    "reversal_top20.parquet",
    "vanguard":    "vanguard_top20.parquet",
    "smart_gated": "smart_gated_top20.parquet",
    "v2":          "acos21_mp_top20.parquet",
    "v4":          "hunter_v4_top20.parquet",
    "v8":          "hunter_v8_top20.parquet",
    "v21":         "acos21_mp_top20.parquet",
}


# ============== 参数候选 (每个物种 3-4 个方向) ==============

PARAM_CANDIDATES = {
    "cross_mp": [
        {"name": "精选15", "params": {"top_n": 15, "score_threshold": 0.000001, "listing_window": 20}},
        {"name": "高分阈值", "params": {"top_n": 20, "score_threshold": 0.0001, "listing_window": 20}},
        {"name": "高阈值+精选15", "params": {"top_n": 15, "score_threshold": 0.001, "listing_window": 20}},
        {"name": "极严筛选", "params": {"top_n": 15, "score_threshold": 0.005, "listing_window": 20}},
    ],
    "reversal": [
        {"name": "严过滤", "params": {"rp_60d_max": -0.08, "rp_5d_min": 0.01, "close_vs_smx_min": -0.5,
                                      "smx_penalty_threshold": 0.3, "smx_penalty_coef": 3.0, "top_n": 20}},
        {"name": "松过滤", "params": {"rp_60d_max": -0.03, "rp_5d_min": -0.01, "close_vs_smx_min": -2.0,
                                      "smx_penalty_threshold": 0.3, "smx_penalty_coef": 3.0, "top_n": 20}},
        {"name": "强SMX惩罚", "params": {"rp_60d_max": -0.05, "rp_5d_min": 0.0, "close_vs_smx_min": -1.0,
                                          "smx_penalty_threshold": 0.2, "smx_penalty_coef": 5.0, "top_n": 20}},
        {"name": "精选15", "params": {"rp_60d_max": -0.05, "rp_5d_min": 0.0, "close_vs_smx_min": -1.0,
                                      "smx_penalty_threshold": 0.3, "smx_penalty_coef": 3.0, "top_n": 15}},
    ],
    "vanguard": [
        {"name": "高预测权重", "params": {"bucket_b_size": 20, "bucket_b_pool_size": 100,
            "w_b_predicted": 0.6, "w_b_breadth": 0.15, "w_b_leading": 0.15,
            "momentum_lookback_short": 3, "momentum_lookback_long": 5}},
        {"name": "精选15", "params": {"bucket_b_size": 15, "bucket_b_pool_size": 80,
            "w_b_predicted": 0.40, "w_b_breadth": 0.20, "w_b_leading": 0.20,
            "momentum_lookback_short": 3, "momentum_lookback_long": 5}},
        {"name": "短动量", "params": {"bucket_b_size": 20, "bucket_b_pool_size": 100,
            "w_b_predicted": 0.40, "w_b_breadth": 0.20, "w_b_leading": 0.20,
            "momentum_lookback_short": 2, "momentum_lookback_long": 4}},
        {"name": "精选15+高预测", "params": {"bucket_b_size": 15, "bucket_b_pool_size": 80,
            "w_b_predicted": 0.55, "w_b_breadth": 0.15, "w_b_leading": 0.15,
            "momentum_lookback_short": 3, "momentum_lookback_long": 5}},
    ],
    "smart_gated": [
        {"name": "精选15", "params": {"top_n": 15, "warmup_days": 120}},
        {"name": "精选10", "params": {"top_n": 10, "warmup_days": 120}},
        {"name": "长预热", "params": {"top_n": 20, "warmup_days": 180}},
        {"name": "精选15+长预热", "params": {"top_n": 15, "warmup_days": 180}},
    ],
    "v2": [
        {"name": "精选15+高MP", "params": {"top_n": 15, "mp_weight": 0.5, "hunter_strong_w": 0.55, "reversal_weak_w": 0.30}},
        {"name": "精选10+高MP", "params": {"top_n": 10, "mp_weight": 0.5, "hunter_strong_w": 0.55, "reversal_weak_w": 0.30}},
        {"name": "精选10+极高MP", "params": {"top_n": 10, "mp_weight": 0.7, "hunter_strong_w": 0.60, "reversal_weak_w": 0.35}},
        {"name": "精选12+强Hunter", "params": {"top_n": 12, "mp_weight": 0.4, "hunter_strong_w": 0.65, "reversal_weak_w": 0.25}},
        {"name": "精选10+强Reversal", "params": {"top_n": 10, "mp_weight": 0.4, "hunter_strong_w": 0.45, "reversal_weak_w": 0.45}},
        {"name": "极精选10+高MP", "params": {"top_n": 10, "mp_weight": 0.6, "hunter_strong_w": 0.60, "reversal_weak_w": 0.40}},
    ],
    "v4": [
        {"name": "精选15+严过滤", "params": {"top_n": 15, "false_signal_max": 1, "extreme_count_min": 2, "rank_weight": 0.8}},
        {"name": "精选10+严过滤", "params": {"top_n": 10, "false_signal_max": 1, "extreme_count_min": 2, "rank_weight": 0.8}},
        {"name": "精选10+极严", "params": {"top_n": 10, "false_signal_max": 0, "extreme_count_min": 3, "rank_weight": 0.85}},
        {"name": "精选12+高rank", "params": {"top_n": 12, "false_signal_max": 1, "extreme_count_min": 2, "rank_weight": 0.9}},
        {"name": "精选10+多极强", "params": {"top_n": 10, "false_signal_max": 1, "extreme_count_min": 3, "rank_weight": 0.75}},
        {"name": "极精选10+零假信号", "params": {"top_n": 10, "false_signal_max": 0, "extreme_count_min": 2, "rank_weight": 0.85}},
    ],
    "v8": [
        {"name": "精选12+强事件0.65", "params": {"top_n": 12, "smx_slope_filter": -0.3, "factor_rank_w": 0.25, "strong_event_w": 0.65}},
        {"name": "精选10+强事件0.65", "params": {"top_n": 10, "smx_slope_filter": -0.3, "factor_rank_w": 0.25, "strong_event_w": 0.65}},
        {"name": "精选12+强事件0.70", "params": {"top_n": 12, "smx_slope_filter": -0.3, "factor_rank_w": 0.20, "strong_event_w": 0.70}},
        {"name": "精选10+强事件0.60", "params": {"top_n": 10, "smx_slope_filter": -0.3, "factor_rank_w": 0.30, "strong_event_w": 0.60}},
        {"name": "精选12+强事件+松SMX", "params": {"top_n": 12, "smx_slope_filter": -0.5, "factor_rank_w": 0.25, "strong_event_w": 0.65}},
        {"name": "精选10+强事件+默认SMX", "params": {"top_n": 10, "smx_slope_filter": -0.5, "factor_rank_w": 0.30, "strong_event_w": 0.60}},
    ],
    "v21": [
        {"name": "精选10+强Reversal", "params": {"top_n": 10, "hunter_strong_w": 0.40, "reversal_weak_w": 0.50, "citizen_neutral_w": 0.25}},
        {"name": "精选8+强Reversal", "params": {"top_n": 8, "hunter_strong_w": 0.40, "reversal_weak_w": 0.50, "citizen_neutral_w": 0.25}},
        {"name": "精选10+高Citizen", "params": {"top_n": 10, "hunter_strong_w": 0.45, "reversal_weak_w": 0.40, "citizen_neutral_w": 0.35}},
        {"name": "精选10+极强Reversal", "params": {"top_n": 10, "hunter_strong_w": 0.35, "reversal_weak_w": 0.55, "citizen_neutral_w": 0.30}},
        {"name": "精选8+高Citizen", "params": {"top_n": 8, "hunter_strong_w": 0.45, "reversal_weak_w": 0.40, "citizen_neutral_w": 0.35}},
        {"name": "精选10+均衡", "params": {"top_n": 10, "hunter_strong_w": 0.45, "reversal_weak_w": 0.45, "citizen_neutral_w": 0.30}},
    ],
}


# ============== Replay 调用 (subprocess) ==============

def run_replay(species: str) -> bool:
    """通过 trainhub subprocess 执行 replay

    Returns:
        True 如果 replay 成功
    """
    cmd = SPECIES_REPLAY_CMD.get(species)
    if not cmd:
        print(f"  ✗ 无 replay 命令: {species}")
        return False

    sd = START_DATE.strftime("%Y-%m-%d")
    ed = END_DATE.strftime("%Y-%m-%d")
    full_cmd = [
        "python3", "trainhub.py", "civilization", cmd,
        "--start-date", sd, "--end-date", ed,
    ]
    print(f"  $ {' '.join(full_cmd)}")
    try:
        result = subprocess.run(
            full_cmd, cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=3600,
        )
        if result.returncode != 0:
            print(f"  ✗ Replay 失败 (exit {result.returncode})")
            if result.stderr:
                # 只打印最后 20 行错误
                err_lines = result.stderr.strip().split("\n")[-20:]
                for line in err_lines:
                    print(f"    {line}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print(f"  ✗ Replay 超时 (60分钟)")
        return False
    except Exception as e:
        print(f"  ✗ Replay 异常: {e}")
        return False


def load_replay_result(species: str) -> pl.DataFrame:
    """加载 replay 后的 top20 parquet"""
    path = OUTPUT_DIR / SPECIES_OUTPUT[species]
    if not path.exists():
        return pl.DataFrame()
    try:
        return pl.read_parquet(str(path))
    except Exception:
        return pl.DataFrame()


# ============== 评估 ==============

def evaluate_w(species, windows=(5, 10, 20), horizons=(3, 5, 10)):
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


def get_w20_t5(perf):
    """从 perf 中提取 W20 T+5 数据"""
    if not perf:
        return None
    return perf.get(20, {}).get(5)


# ============== 扫描逻辑 ==============

def scan_species(species: str) -> dict:
    """对单个物种做参数扫描

    Returns:
        {species, improved, best/baseline}
    """
    output_path = OUTPUT_DIR / SPECIES_OUTPUT[species]
    baseline_path = OUTPUT_DIR / f"{output_path.stem}_scan_baseline.parquet"
    best_path = OUTPUT_DIR / f"{output_path.stem}_scan_best.parquet"

    print(f"\n{'='*80}")
    print(f" {species} 参数扫描验证")
    print(f"{'='*80}")
    print(f"  replay 范围: {START_DATE} ~ {END_DATE} ({REPLAY_DAYS}天)")

    # 1. 用默认参数 replay 作为公平基线
    print(f"\n[0] 用默认参数 replay (公平基线)...")
    save_active_params(species, get_default_params(species))
    if not run_replay(species):
        print(f"  ✗ 基线 Replay 失败")
        return {"species": species, "improved": False, "error": "baseline_replay_failed"}

    df = load_replay_result(species)
    if df.is_empty():
        print(f"  ✗ 基线无数据")
        return {"species": species, "improved": False, "error": "baseline_empty"}

    n_days = df["date"].n_unique() if "date" in df.columns else 0
    print(f"  基线 Replay: {len(df)} 行, {n_days} 天")

    # 备份基线 top20
    shutil.copy2(str(output_path), str(baseline_path))
    baseline_perf = evaluate_w(species)
    baseline_w20 = get_w20_t5(baseline_perf)
    if baseline_w20:
        print(f"  基线 W20 T+5: n={baseline_w20['n']}, mean_ret={baseline_w20['mean_ret']:+.4f}, "
              f"win_rate={baseline_w20['win_rate']:.4f}, big_dn={baseline_w20['big_dn_rate']:.4f}")
    else:
        print(f"  ✗ 基线无 W20 T+5 数据 (可能样本不足)")
        return {"species": species, "improved": False, "error": "no_baseline_w20"}

    # 2. 扫描每个候选
    candidates = PARAM_CANDIDATES.get(species, [])
    results = []
    for i, cand in enumerate(candidates):
        name = cand["name"]
        params = cand["params"]
        print(f"\n[{i+1}/{len(candidates)}] 方向: {name}")
        print(f"  参数: {params}")

        try:
            save_active_params(species, params)
        except ValueError as e:
            print(f"  ✗ 参数验证失败 (跳过): {e}")
            results.append({"name": name, "params": params, "result": None, "error": str(e)})
            continue
        if not run_replay(species):
            print(f"  ✗ Replay 失败")
            results.append({"name": name, "params": params, "result": None})
            continue

        df = load_replay_result(species)
        if df.is_empty():
            print(f"  ✗ Replay 无数据")
            results.append({"name": name, "params": params, "result": None})
            continue

        cand_days = df["date"].n_unique() if "date" in df.columns else 0
        print(f"  Replay: {len(df)} 行, {cand_days} 天")

        perf = evaluate_w(species)
        w20 = get_w20_t5(perf)
        if w20 is None:
            print(f"  ✗ 无 W20 T+5 数据")
            results.append({"name": name, "params": params, "result": None})
            continue

        delta_mean = w20["mean_ret"] - baseline_w20["mean_ret"]
        delta_win = w20["win_rate"] - baseline_w20["win_rate"]
        # 要求: Δmean > 0.5% 且 Δwin 不显著下降 (>-3%)
        improved = delta_mean > 0.005 and delta_win > -0.03
        mark = "✓ 改进" if improved else "✗ 变差"
        print(f"  W20 T+5: n={w20['n']}, mean_ret={w20['mean_ret']:+.4f} (Δ{delta_mean:+.4f}), "
              f"win_rate={w20['win_rate']:.4f} (Δ{delta_win:+.4f}) [{mark}]")

        results.append({
            "name": name, "params": params, "w20": w20, "perf": perf,
            "delta_mean": delta_mean, "delta_win": delta_win, "improved": improved,
        })

    # 3. 汇总
    print(f"\n{'='*80}")
    print(f" {species} 扫描汇总")
    print(f"{'='*80}")
    print(f"  基线 W20 T+5: mean_ret={baseline_w20['mean_ret']:+.4f}, win_rate={baseline_w20['win_rate']:.4f}")
    print(f"\n  {'方向':<20} {'mean_ret':>10} {'Δmean':>10} {'win_rate':>10} {'Δwin':>10} {'n':>6} {'结果':>6}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6}")
    best = None
    for r in results:
        if r.get("result") is None and "w20" not in r:
            print(f"  {r['name']:<20} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>6} {'失败':>6}")
            continue
        w = r["w20"]
        mark = "✓" if r["improved"] else "✗"
        print(f"  {r['name']:<20} {w['mean_ret']:>+10.4f} {r['delta_mean']:>+10.4f} "
              f"{w['win_rate']:>10.4f} {r['delta_win']:>+10.4f} {w['n']:>6} {mark:>6}")
        if r["improved"] and (best is None or r["delta_mean"] > best["delta_mean"]):
            best = r

    # 4. 保存最佳或恢复基线
    if best:
        print(f"\n  ✓ 最佳改进方向: {best['name']}")
        print(f"    参数: {best['params']}")
        print(f"    改进: Δmean={best['delta_mean']:+.4f}, Δwin={best['delta_win']:+.4f}")
        save_active_params(species, best["params"])
        shutil.copy2(str(output_path), str(best_path))
        print(f"    已保存最佳参数和 top20")
        return {"species": species, "improved": True, "best": best, "baseline": baseline_w20}
    else:
        print(f"\n  ✗ 所有方向均无改进, 恢复基线")
        shutil.copy2(str(baseline_path), str(output_path))
        save_active_params(species, get_default_params(species))
        print(f"    已恢复基线")
        return {"species": species, "improved": False, "baseline": baseline_w20}


def main():
    global REPLAY_DAYS, START_DATE, END_DATE
    import argparse
    parser = argparse.ArgumentParser(description="多物种参数扫描验证")
    parser.add_argument("--species", type=str, default=None,
                        help="指定物种 (逗号分隔), 默认全部")
    parser.add_argument("--days", type=int, default=REPLAY_DAYS,
                        help=f"replay 天数 (默认 {REPLAY_DAYS})")
    args = parser.parse_args()

    if args.days != REPLAY_DAYS:
        REPLAY_DAYS = args.days
        END_DATE = date(2026, 7, 25)
        START_DATE = END_DATE - timedelta(days=REPLAY_DAYS)

    if args.species:
        species_list = [s.strip() for s in args.species.split(",")]
    else:
        species_list = ["cross_mp", "reversal", "vanguard", "smart_gated"]

    print(f"\n{'='*80}")
    print(f" 物种参数扫描验证 — {' / '.join(species_list)}")
    print(f" replay 范围: {START_DATE} ~ {END_DATE} ({REPLAY_DAYS}天)")
    print(f"{'='*80}")

    all_results = []
    for sp in species_list:
        r = scan_species(sp)
        if r:
            all_results.append(r)

    # 最终汇总
    print(f"\n\n{'='*80}")
    print(f" 最终扫描汇总")
    print(f"{'='*80}")
    for r in all_results:
        sp = r["species"]
        if r.get("error"):
            print(f"  ✗ {sp}: {r['error']}")
        elif r["improved"]:
            b = r["best"]
            print(f"  ✓ {sp}: W20 T+5 改进! {r['baseline']['mean_ret']:+.4f} → {b['w20']['mean_ret']:+.4f} "
                  f"(Δ{b['delta_mean']:+.4f}) [{b['name']}]")
        else:
            print(f"  ✗ {sp}: 无改进, 已恢复基线")


if __name__ == "__main__":
    main()
