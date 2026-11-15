"""v8 物种第三轮IC分析 — 内存优化版

v8历史数据量大 (53583行), 需要分块加载和及时释放内存
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

import gc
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
V8_TOP20_PATH = EXPERIMENT_DIR / "hunter_v8_top20.parquet"
OUTPUT_PATH = EXPERIMENT_DIR / "combo_ic_summary_v8.txt"

ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j", "cci", "adtm",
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
                                      "smx_slope_5", "close_vs_smx", "rp_5d", "rp_60d",
                                      "factor_rank", "event_score"}


def load_v8_top20():
    """加载 v8 top20 — 只取必要列"""
    df = pl.read_parquet(str(V8_TOP20_PATH), columns=["date", "symbol", "score"])
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    return df


def _read_partitioned_parquet(root_dir, start_date, end_date, columns=None):
    """按月份分区加载 parquet"""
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
            if columns:
                dfs.append(pl.read_parquet(str(f), columns=columns))
            else:
                dfs.append(pl.read_parquet(str(f)))
        except Exception:
            pass
    if not dfs:
        return None
    return pl.concat(dfs, how="diagonal_relaxed")


def load_cs_with_events_chunked(start_date, end_date):
    """分块加载CS+事件，控制内存

    策略: 按季度分块加载, 每块独立计算事件, 最后concat
    """
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    # 按季度分块
    quarters = []
    cur = date(start_date.year, (start_date.month - 1) // 3 * 3 + 1, 1)
    while cur <= end_date:
        q_end_month = cur.month + 2
        q_end_year = cur.year
        if q_end_month > 12:
            q_end_month -= 12
            q_end_year += 1
        q_end = date(q_end_year, q_end_month, 1) - timedelta(days=1)
        if q_end > end_date:
            q_end = end_date
        quarters.append((cur, q_end))
        cur = date(q_end_year, q_end_month + 1, 1) if q_end_month + 1 <= 12 else date(q_end_year + 1, 1, 1)

    print(f"  分块数: {len(quarters)} 个季度")
    all_chunks = []
    for i, (qs, qe) in enumerate(quarters):
        cs_q = _read_partitioned_parquet(CS_DAILY_DIR, qs, qe)
        if cs_q is None or len(cs_q) == 0:
            continue
        if cs_q["date"].dtype == pl.Utf8:
            cs_q = cs_q.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
        cs_q = cs_q.filter((pl.col("date") >= qs) & (pl.col("date") <= qe))
        if len(cs_q) == 0:
            continue
        # 计算事件
        ev_q = EnhancedEventEngine.compute_events(cs_q)
        if "code" in ev_q.columns and "symbol" not in ev_q.columns:
            ev_q = ev_q.rename({"code": "symbol"})
        ev_cols = [c for c in ev_q.columns if c not in ("date", "symbol")]
        ev_q = ev_q.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
        cs_q = cs_q.join(ev_q, on=["date", "symbol"], how="left")
        all_chunks.append(cs_q)
        print(f"    块{i+1}: {qs}~{qe}, {len(cs_q)}行, {len(cs_q.columns)}列")
        del ev_q
        gc.collect()

    if not all_chunks:
        return None
    return pl.concat(all_chunks, how="diagonal_relaxed")


def load_close_with_returns(start_date, end_date, horizons=(5,)):
    """只算T+5, 减少内存"""
    extended_end = end_date + timedelta(days=20)
    close_df = _read_partitioned_parquet(RAW_DAILY_DIR, start_date, extended_end,
                                          columns=["symbol", "date", "close"])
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
        close_df = close_df.drop(f"_fwd_close_{h}")
    return close_df.select(["symbol", "date"] + [f"ret_{h}d" for h in horizons])


def compute_negative_filter_events(joined, ret_col="ret_5d", min_n=20):
    """反向过滤事件"""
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
                "delta_mean": trig_mean - base_mean, "p_val": p_val,
            })
        except Exception:
            continue
    results.sort(key=lambda x: x["delta_mean"])
    return results


def compute_event_pair_ic(joined, ret_col="ret_5d", min_n=8, top_k=25):
    """事件对组合 IC — 限制 top_k 控制内存"""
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
                "n_both": n_both, "both_mean_ret": both_mean,
                "both_win_rate": both_win,
                "lift_over_base": both_mean - base_mean,
                "lift_over_a": both_mean - ic_a[2],
                "lift_over_b": both_mean - ic_b[2],
            })
        except Exception:
            continue
    return results, single_ics


def compute_score_quantile_winrate(predictions, ret_col="ret_5d"):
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


def main():
    print("=" * 80)
    print("v8 物种第三轮 IC 分析 (内存优化版)")
    print("=" * 80)

    preds = load_v8_top20()
    print(f"v8 top20: {len(preds)} 行, {preds['date'].n_unique()} 天")
    print(f"日期范围: {preds['date'].min()} ~ {preds['date'].max()}")

    start_date = preds["date"].min()
    end_date = preds["date"].max()

    # 限制分析窗口为最近半年 (控制数据量)
    if (end_date - start_date).days > 200:
        new_start = end_date - timedelta(days=180)
        preds = preds.filter(pl.col("date") >= new_start)
        start_date = preds["date"].min()
        print(f"  限制分析窗口为最近180天: {start_date} ~ {end_date}, 共{len(preds)}行")

    print(f"\n加载 CS + 事件 (分块)...")
    cs_df = load_cs_with_events_chunked(start_date, end_date)
    if cs_df is None:
        print("  无法加载CS数据")
        return
    print(f"CS+events: {len(cs_df):,} 行, {len(cs_df.columns)} 列")

    print(f"\n加载 close + T+5收益...")
    ret_df = load_close_with_returns(start_date, end_date, horizons=(5,))
    cs_df = cs_df.join(ret_df, on=["date", "symbol"], how="left")
    del ret_df; gc.collect()

    print(f"\nJoin v8 选股与CS...")
    preds_with_data = preds.join(cs_df, on=["date", "symbol"], how="left")
    del cs_df; gc.collect()
    n_valid_5d = len(preds_with_data.filter(pl.col("ret_5d").is_not_null()))
    print(f"v8 选股样本 (T+5 有效): {n_valid_5d}")

    # A. 分数分段胜率
    print(f"\n--- A. 分数分段胜率 (T+5) ---")
    q_results = compute_score_quantile_winrate(preds_with_data, "ret_5d")
    if q_results:
        for r in q_results:
            print(f"  {r['quintile']:<10} n={r['n']:>4} "
                  f"mean_ret={r['mean_ret']:+.4f} win={r['win_rate']:.4f} "
                  f"big_dn={r['big_dn_rate']:.4f}")

    # B. 反向过滤事件
    print(f"\n--- B. 反向过滤事件 (T+5) ---")
    valid_5d = preds_with_data.filter(pl.col("ret_5d").is_not_null())
    neg_events = compute_negative_filter_events(valid_5d, "ret_5d", min_n=30)
    print(f"找到 {len(neg_events)} 个反向过滤事件")
    for r in neg_events[:20]:
        p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
        print(f"  {r['event']:<38} n={r['n_triggered']:>4} "
              f"ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
              f"Δmean={r['delta_mean']:+.4f} p={p_str}")

    # C. 事件对组合 IC
    print(f"\n--- C. 事件对组合 IC (T+5) ---")
    pair_results, single_ics = compute_event_pair_ic(valid_5d, "ret_5d", min_n=10, top_k=25)
    pair_results.sort(key=lambda x: -x["both_win_rate"])
    print(f"组合总数: {len(pair_results)}")
    print(f"前 15 个组合 (按 win_rate 降序):")
    for r in pair_results[:15]:
        print(f"  {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
              f"Δbase={r['lift_over_base']:+.4f}")
    strong = [r for r in pair_results if r["both_win_rate"] > 0.55 and r["n_both"] >= 20]
    print(f"\n强组合 (win > 0.55, n >= 20): {len(strong)} 个")
    for r in strong[:15]:
        print(f"  {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f}")

    # 写入文件
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\nv8 物种第三轮 IC 分析报告 (内存优化版)\n" + "=" * 80 + "\n")
        f.write(f"\n样本: {len(preds)} 行, {preds['date'].n_unique()} 天\n")
        f.write(f"日期: {start_date} ~ {end_date}\n")

        f.write("\nA. 分数分段胜率 (T+5)\n" + "=" * 80 + "\n")
        if q_results:
            for r in q_results:
                f.write(f"  {r['quintile']:<10} n={r['n']:>4} "
                        f"mean_ret={r['mean_ret']:+.4f} win={r['win_rate']:.4f} "
                        f"big_dn={r['big_dn_rate']:.4f}\n")

        f.write("\nB. 反向过滤事件 (T+5, 前20)\n" + "=" * 80 + "\n")
        for r in neg_events[:20]:
            p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
            f.write(f"  {r['event']:<38} n={r['n_triggered']:>4} "
                    f"ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
                    f"Δmean={r['delta_mean']:+.4f} p={p_str}\n")

        f.write("\nC. 强组合 (win>0.55, n>=20)\n" + "=" * 80 + "\n")
        for r in strong[:20]:
            f.write(f"  {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>3} "
                    f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
                    f"Δbase={r['lift_over_base']:+.4f}\n")

    print(f"\n报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
