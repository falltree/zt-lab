"""通用第三轮IC分析脚本 — 支持任意物种

用法:
  python3 sandbox/experiments/generic_combo_ic_analysis.py --species vtype
  python3 sandbox/experiments/generic_combo_ic_analysis.py --species reversal
  python3 sandbox/experiments/generic_combo_ic_analysis.py --species cross_mp

三层分析:
  A. 分数分段胜率 (非线性诊断)
  B. 反向过滤事件 (触发后收益显著为负)
  C. 事件对组合 IC (正信号组合共振)
  D. 因子状态组合 IC (状态事件对)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

import argparse
from datetime import date, timedelta
from pathlib import Path
from itertools import combinations
import numpy as np
import polars as pl
from scipy.stats import ttest_ind

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
EXPERIMENT_DIR = PROJECT_ROOT / "sandbox" / "experiments"

# 物种 top20 文件映射
SPECIES_FILES = {
    "vtype":       "vtype_top20.parquet",
    "reversal":    "reversal_top20.parquet",
    "cross_mp":    "cross_mp_top20.parquet",
    "range_v11":   "range_v11_top20.parquet",
    "vanguard":    "vanguard_top20.parquet",
    "v2":          "acos21_mp_top20.parquet",
    "v4":          "hunter_v4_top20.parquet",
    "v8":          "hunter_v8_top20.parquet",
    "v21":         "acos21_mp_top20.parquet",
}

# 33 个因子
ALL_FACTORS = [
    "pdi", "mdi", "adx",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "cci", "adtm",
    "vol", "mavol5", "mavol35",
    "band_width", "bb", "ub", "lb", "mb",
    "dif", "dea", "macd",
]

NON_EVENT_COLS = set(ALL_FACTORS) | {"date", "symbol", "code", "year", "month",
                                      "ret_5d", "ret_1d", "ret_3d", "ret_10d",
                                      "score", "rank", "regime", "species_id",
                                      "species_name", "contributing_species",
                                      "name", "is_new", "consecutive_days",
                                      "total_days", "close", "open", "high", "low",
                                      "daily_ret", "norm_score", "species_score",
                                      "source", "pre_ret_5d", "pre_ret_20d",
                                      "smx_slope_5", "close_vs_smx", "rp_5d", "rp_60d"}


def load_species_top20(species_key: str):
    fname = SPECIES_FILES.get(species_key)
    if not fname:
        return None
    path = EXPERIMENT_DIR / fname
    if not path.exists():
        return None
    df = pl.read_parquet(str(path))
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    return df


def _read_partitioned_parquet(root_dir, start_date, end_date):
    months_needed = set()
    cur = date(start_date.year, start_date.month, 1)
    end_m = date(end_date.year, end_date.month, 1)
    while cur <= end_m:
        months_needed.add((cur.year, cur.month))
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)
    dfs = []
    for f in sorted(root_dir.glob("**/data.parquet")):
        try:
            parts = f.parts
            year = month = None
            for p in parts:
                if p.startswith("year="):
                    year = int(p[len("year="):])
                elif p.startswith("month="):
                    month = int(p[len("month="):])
            if (year, month) not in months_needed:
                continue
            dfs.append(pl.read_parquet(str(f)))
        except Exception:
            pass
    if not dfs:
        return None
    return pl.concat(dfs, how="diagonal_relaxed")


def load_cs_with_events(start_date, end_date):
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    cs_df = _read_partitioned_parquet(CS_DAILY_DIR, start_date, end_date)
    if cs_df is None:
        return None
    if cs_df["date"].dtype == pl.Utf8:
        cs_df = cs_df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )
    cs_df = cs_df.join(event_wide, on=["date", "symbol"], how="left")
    return cs_df


def load_close_with_returns(start_date, end_date, horizons=(5, 10)):
    extended_end = end_date + timedelta(days=20)
    close_df = _read_partitioned_parquet(RAW_DAILY_DIR, start_date, extended_end)
    if close_df is None:
        return None
    if close_df["date"].dtype == pl.Utf8:
        close_df = close_df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    close_df = close_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= extended_end))
    close_df = close_df.select(["symbol", "date", "close"]).sort(["symbol", "date"])
    for h in horizons:
        close_df = close_df.with_columns(
            pl.col("close").shift(-h).over("symbol").alias(f"_fwd_close_{h}")
        )
        close_df = close_df.with_columns(
            ((pl.col(f"_fwd_close_{h}") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"ret_{h}d")
        )
    return close_df.select(["symbol", "date"] + [f"ret_{h}d" for h in horizons])


def compute_negative_filter_events(joined, ret_col="ret_5d", min_n=20):
    """反向过滤事件: 触发后收益显著低于基线"""
    event_cols = [c for c in joined.columns if c not in NON_EVENT_COLS]
    results = []
    base_mean = float(joined[ret_col].mean())
    base_win = float((joined[ret_col].to_numpy() > 0).mean())

    for ev in event_cols:
        try:
            valid = joined.with_columns(pl.col(ev).fill_null(0.0).alias("_ev_val"))
            triggered = valid.filter(pl.col("_ev_val") > 0)
            n_trig = len(triggered)
            if n_trig < min_n:
                continue
            trig_ret = triggered[ret_col].to_numpy()
            trig_mean = float(trig_ret.mean())
            trig_win = float((trig_ret > 0).mean())
            if trig_mean > base_mean - 0.008:
                continue
            t_stat = float("nan"); p_val = float("nan")
            try:
                not_trig = valid.filter(pl.col("_ev_val") <= 0)
                if len(not_trig) > 5 and np.std(trig_ret) > 1e-10:
                    t, p = ttest_ind(trig_ret, not_trig[ret_col].to_numpy(), equal_var=False)
                    t_stat = float(t); p_val = float(p)
            except Exception:
                pass
            results.append({
                "event": ev, "n_triggered": n_trig,
                "trig_mean_ret": trig_mean, "trig_win_rate": trig_win,
                "base_mean_ret": base_mean, "base_win_rate": base_win,
                "delta_mean": trig_mean - base_mean,
                "delta_win": trig_win - base_win,
                "t_stat": t_stat, "p_val": p_val,
            })
        except Exception:
            continue
    results.sort(key=lambda x: x["delta_mean"])
    return results


def compute_event_pair_ic(joined, ret_col="ret_5d", min_n=8, top_k=30):
    """事件对组合 IC"""
    event_cols = [c for c in joined.columns if c not in NON_EVENT_COLS]
    single_ics = {}
    for ev in event_cols:
        try:
            valid = joined.with_columns(pl.col(ev).fill_null(0.0).alias("_ev_val"))
            triggered = valid.filter(pl.col("_ev_val") > 0)
            not_triggered = valid.filter(pl.col("_ev_val") <= 0)
            n_trig = len(triggered)
            if n_trig < 5:
                continue
            trig_ret = triggered[ret_col].to_numpy()
            not_trig_ret = not_triggered[ret_col].to_numpy() if len(not_triggered) > 0 else np.array([])
            trig_mean = float(trig_ret.mean())
            not_trig_mean = float(not_trig_ret.mean()) if len(not_trig_ret) > 0 else 0.0
            ic = trig_mean - not_trig_mean
            if not np.isnan(ic) and ic > 0.005:
                single_ics[ev] = (ic, n_trig, trig_mean, float((trig_ret > 0).mean()))
        except Exception:
            continue

    pos_events = sorted(single_ics.items(), key=lambda x: -x[1][0])[:top_k]
    results = []
    base_mean = float(joined[ret_col].mean())
    for (ev_a, ic_a), (ev_b, ic_b) in combinations(pos_events, 2):
        try:
            both = joined.filter(
                (pl.col(ev_a).fill_null(0.0) > 0) & (pl.col(ev_b).fill_null(0.0) > 0)
            )
            n_both = len(both)
            if n_both < min_n:
                continue
            both_ret = both[ret_col].to_numpy()
            both_mean = float(both_ret.mean())
            both_win = float((both_ret > 0).mean())
            results.append({
                "event_a": ev_a, "event_b": ev_b,
                "n_both": n_both,
                "both_mean_ret": both_mean, "both_win_rate": both_win,
                "lift_over_base": both_mean - base_mean,
                "lift_over_a": both_mean - ic_a[2],
                "lift_over_b": both_mean - ic_b[2],
                "ic_a": ic_a[0], "ic_b": ic_b[0],
            })
        except Exception:
            continue
    return results, single_ics


def compute_score_quantile_winrate(predictions, ret_col="ret_5d"):
    """分数分段胜率"""
    if "score" not in predictions.columns:
        return None
    valid = predictions.filter(pl.col(ret_col).is_not_null() & pl.col("score").is_not_null())
    if len(valid) < 50:
        return None
    q20 = valid.select(pl.col("score").quantile(0.2)).item()
    q40 = valid.select(pl.col("score").quantile(0.4)).item()
    q60 = valid.select(pl.col("score").quantile(0.6)).item()
    q80 = valid.select(pl.col("score").quantile(0.8)).item()
    bins = [
        ("Q1 最低", valid.filter(pl.col("score") <= q20)),
        ("Q2", valid.filter((pl.col("score") > q20) & (pl.col("score") <= q40))),
        ("Q3 中位", valid.filter((pl.col("score") > q40) & (pl.col("score") <= q60))),
        ("Q4", valid.filter((pl.col("score") > q60) & (pl.col("score") <= q80))),
        ("Q5 最高", valid.filter(pl.col("score") > q80)),
    ]
    results = []
    for label, sub in bins:
        if len(sub) < 5:
            continue
        rets = sub[ret_col].to_numpy()
        results.append({
            "quintile": label, "n": len(sub),
            "mean_ret": float(rets.mean()),
            "win_rate": float((rets > 0).mean()),
            "big_dn_rate": float((rets < -0.05).mean()),
        })
    return results


def analyze_species(species_key: str):
    print(f"\n{'='*80}")
    print(f"分析物种: {species_key}")
    print(f"{'='*80}")

    preds = load_species_top20(species_key)
    if preds is None:
        print(f"  无法加载 {species_key} top20")
        return None

    print(f"  top20: {len(preds)} 行, {preds['date'].n_unique()} 天")
    print(f"  日期: {preds['date'].min()} ~ {preds['date'].max()}")

    start_date = preds["date"].min()
    end_date = preds["date"].max()

    # 加载CS+事件
    cs_df = load_cs_with_events(start_date, end_date)
    if cs_df is None:
        print(f"  无法加载CS数据")
        return None

    # 加载收益
    ret_df = load_close_with_returns(start_date, end_date, horizons=(5, 10))
    cs_df = cs_df.join(ret_df, on=["date", "symbol"], how="left")

    # Join选股与CS
    preds_with_data = preds.join(cs_df, on=["date", "symbol"], how="left")

    report = {"species": species_key, "predictions": len(preds), "days": preds['date'].n_unique()}

    # A. 分数分段胜率
    print(f"\n--- A. 分数分段胜率 ---")
    for ret_col in ["ret_5d", "ret_10d"]:
        q_results = compute_score_quantile_winrate(preds_with_data, ret_col)
        if q_results:
            print(f"\n  {ret_col}:")
            for r in q_results:
                print(f"    {r['quintile']:<10} n={r['n']:>4} "
                      f"mean_ret={r['mean_ret']:+.4f} win={r['win_rate']:.4f} "
                      f"big_dn={r['big_dn_rate']:.4f}")
            report[f"quantile_{ret_col}"] = q_results

    # B. 反向过滤事件
    print(f"\n--- B. 反向过滤事件 ---")
    for ret_col in ["ret_5d", "ret_10d"]:
        valid = preds_with_data.filter(pl.col(ret_col).is_not_null())
        if len(valid) < 50:
            continue
        neg_events = compute_negative_filter_events(valid, ret_col, min_n=20)
        print(f"\n  {ret_col}: 找到 {len(neg_events)} 个反向过滤事件")
        for r in neg_events[:15]:
            p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
            print(f"    {r['event']:<38} n={r['n_triggered']:>4} "
                  f"ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
                  f"Δmean={r['delta_mean']:+.4f} p={p_str}")
        report[f"neg_events_{ret_col}"] = neg_events

    # C. 事件对组合 IC
    print(f"\n--- C. 事件对组合 IC (T+5) ---")
    valid_5d = preds_with_data.filter(pl.col("ret_5d").is_not_null())
    pair_results, single_ics = compute_event_pair_ic(valid_5d, "ret_5d", min_n=8, top_k=30)
    pair_results.sort(key=lambda x: -x["both_win_rate"])
    print(f"  组合总数: {len(pair_results)}")
    print(f"  前 15 个组合 (按 win_rate 降序):")
    for r in pair_results[:15]:
        print(f"    {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
              f"Δbase={r['lift_over_base']:+.4f}")
    # 强组合
    strong = [r for r in pair_results if r["both_win_rate"] > 0.55 and r["n_both"] >= 15]
    print(f"\n  强组合 (win > 0.55, n >= 15): {len(strong)} 个")
    for r in strong[:15]:
        print(f"    {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f}")
    report["strong_combos"] = strong
    report["neg_events_single"] = single_ics

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", type=str, required=True,
                        help="物种key: vtype/reversal/cross_mp/range_v11/v2/v4/v8/vanguard")
    parser.add_argument("--all", action="store_true", help="分析所有物种")
    args = parser.parse_args()

    if args.all:
        species_list = ["vtype", "reversal", "cross_mp", "range_v11",
                        "v2", "v4", "v8", "vanguard"]
    else:
        species_list = [args.species]

    all_reports = {}
    for sp in species_list:
        report = analyze_species(sp)
        if report:
            all_reports[sp] = report

    # 写入汇总报告
    output_path = EXPERIMENT_DIR / f"combo_ic_summary_{'all' if args.all else args.species}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write(f"第三轮组合IC分析汇总 — {', '.join(species_list)}\n")
        f.write("=" * 100 + "\n")

        for sp, report in all_reports.items():
            f.write(f"\n\n{'='*80}\n物种: {sp}\n{'='*80}\n")
            f.write(f"  样本数: {report['predictions']}, 天数: {report['days']}\n")

            for ret_col in ["ret_5d", "ret_10d"]:
                key = f"quantile_{ret_col}"
                if key in report:
                    f.write(f"\n  --- {ret_col} 分数分段胜率 ---\n")
                    for r in report[key]:
                        f.write(f"    {r['quintile']:<10} n={r['n']:>4} "
                                f"mean_ret={r['mean_ret']:+.4f} win={r['win_rate']:.4f} "
                                f"big_dn={r['big_dn_rate']:.4f}\n")

            for ret_col in ["ret_5d", "ret_10d"]:
                key = f"neg_events_{ret_col}"
                if key in report:
                    f.write(f"\n  --- {ret_col} 反向过滤事件 (前15) ---\n")
                    for r in report[key][:15]:
                        p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
                        f.write(f"    {r['event']:<38} n={r['n_triggered']:>4} "
                                f"ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
                                f"Δmean={r['delta_mean']:+.4f} p={p_str}\n")

            if "strong_combos" in report:
                f.write(f"\n  --- 强组合 (win>0.55, n>=15) ---\n")
                for r in report["strong_combos"][:20]:
                    f.write(f"    {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
                            f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
                            f"Δbase={r['lift_over_base']:+.4f}\n")

    print(f"\n报告已保存: {output_path}")


if __name__ == "__main__":
    main()
