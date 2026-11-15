"""v2.1 第三轮 IC 分析 — 事件组合 / 状态变化事件共振 / 分数-胜率非线性

核心理念:
  - 单因子/单事件 IC 已挖掘两轮, 边际收益递减
  - 真正的 alpha 来自 "组合": 多事件共振 / 状态变化事件序列
  - 分数排名与胜率非线性: 高分段可能反而是低胜率区间 (假信号)
  - 反向过滤: 找出 "高分但实际亏损" 的特征, 用于排除假信号

输出报告:
  1. 事件对组合 IC: 事件A ∩ 事件B 共触发时的收益 (vs 单事件, vs 基线)
  2. 状态变化事件对组合: transition_a + transition_b 共振
  3. 分数分段胜率: fusion_score 5档的实际胜率分布
  4. 反向过滤事件: 触发后收益显著为负的事件 (用于排除)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from itertools import combinations
import numpy as np
import polars as pl
from scipy.stats import spearmanr, ttest_ind

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
V21_TOP20_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet"
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "v21_combo_ic_report.txt"

# 当前 v21 已使用的事件 (用于标记)
BREAKOUT_USED = {
    "bb_brk_0.5_up", "bb_brk_0.8_up", "rsi1_brk_70_up", "k_brk_80_up",
    "cci_brk_100_up", "macd_brk_0_up", "mavol5_x_mavol35_golden",
    "vol_x_mavol5_golden", "band_width_EXPANDING",
    "band_width_SQUEEZE_to_EXPANDING", "bb_ABOVE", "pdi_TRENDING",
    "dif_POSITIVE", "macd_POSITIVE",
    "zl1_brk_0_up", "j_EXTREME_HIGH", "adx_MODERATE",
    "adx_WEAK_to_MODERATE", "rsi2_brk_50_up", "j_brk_100_up",
}
REVERSAL_USED = {
    "rsi1_brk_20_up", "rsi1_brk_30_up", "rsi2_brk_20_up", "k_brk_20_up",
    "cci_brk_-100_up", "cci_brk_0_up", "bb_BELOW", "dif_NEGATIVE",
    "dea_NEGATIVE", "bb_BELOW_to_NEUTRAL", "dif_NEGATIVE_to_NEUTRAL",
    "macd_NEGATIVE_to_NEUTRAL", "cci_OVERSOLD_to_NEUTRAL",
    "d_OVERSOLD_to_NEUTRAL", "mavol5_RISING", "vol_x_mavol5_golden",
    "mavol35_RISING", "d_NEUTRAL",
}
USED_EVENTS = BREAKOUT_USED | REVERSAL_USED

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
                                      "daily_ret"}


def load_v21_top20():
    df = pl.read_parquet(str(V21_TOP20_PATH))
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    return df


def _read_partitioned_parquet(root_dir: Path, start_date, end_date):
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
        cs_df = cs_df.with_columns(
            pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date")
        )
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    print(f"  CS rows in window: {len(cs_df):,}, dates: {cs_df['date'].n_unique()}")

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
        close_df = close_df.with_columns(
            pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date")
        )
    close_df = close_df.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= extended_end)
    )
    close_df = close_df.select(["symbol", "date", "close"]).sort(["symbol", "date"])
    for h in horizons:
        close_df = close_df.with_columns(
            pl.col("close").shift(-h).over("symbol").alias(f"_fwd_close_{h}")
        )
        close_df = close_df.with_columns(
            ((pl.col(f"_fwd_close_{h}") / pl.col("close")) - 1.0)
            .cast(pl.Float32)
            .alias(f"ret_{h}d")
        )
    return close_df.select(["symbol", "date"] + [f"ret_{h}d" for h in horizons])


def compute_event_pair_ic(joined, ret_col="ret_5d", min_n=10, top_k=40):
    """枚举事件对组合 IC

    策略: 只筛选"单事件 IC > 0.005"的事件, 然后枚举两两组合
    避免组合爆炸 (1000+事件 → ~500k 组合)
    """
    # 获取事件列
    event_cols = [c for c in joined.columns if c not in NON_EVENT_COLS]
    print(f"  事件总数: {len(event_cols)}")

    # 第一轮: 计算单事件 IC, 筛选高IC事件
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
            if not np.isnan(ic):
                single_ics[ev] = (ic, n_trig, trig_mean)
        except Exception:
            continue

    # 筛选 IC > 0.005 的事件 (正信号)
    pos_events = sorted(
        [(ev, v) for ev, v in single_ics.items() if v[0] > 0.005],
        key=lambda x: -x[1][0]
    )[:top_k]
    print(f"  正IC事件 (>0.5%, n>=5): {len(pos_events)} 个 (取前 {top_k})")

    # 第二轮: 枚举事件对组合
    results = []
    event_names = [e[0] for e in pos_events]
    for ev_a, ev_b in combinations(event_names, 2):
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

            # 基线: 整体平均
            base_mean = float(joined[ret_col].mean())
            base_win = float((joined[ret_col].to_numpy() > 0).mean())

            # 比较: 组合 vs 单事件
            ic_a = single_ics[ev_a]
            ic_b = single_ics[ev_b]
            lift_over_a = both_mean - ic_a[2]   # 组合 vs 单A
            lift_over_b = both_mean - ic_b[2]   # 组合 vs 单B
            lift_over_base = both_mean - base_mean

            # 显著性: t检验 vs 整体
            t_stat = float("nan"); p_val = float("nan")
            try:
                base_arr = joined[ret_col].to_numpy()
                if np.std(both_ret) > 1e-10 and np.std(base_arr) > 1e-10:
                    t, p = ttest_ind(both_ret, base_arr, equal_var=False)
                    t_stat = float(t); p_val = float(p)
            except Exception:
                pass

            results.append({
                "event_a": ev_a,
                "event_b": ev_b,
                "n_both": n_both,
                "both_mean_ret": both_mean,
                "both_win_rate": both_win,
                "base_mean_ret": base_mean,
                "base_win_rate": base_win,
                "lift_over_base": lift_over_base,
                "lift_over_a": lift_over_a,
                "lift_over_b": lift_over_b,
                "ic_a": ic_a[0],
                "ic_b": ic_b[0],
                "t_stat": t_stat,
                "p_val": p_val,
                "a_used": "✓" if ev_a in USED_EVENTS else "✗",
                "b_used": "✓" if ev_b in USED_EVENTS else "✗",
            })
        except Exception:
            continue
    return results, single_ics


def compute_negative_filter_events(joined, ret_col="ret_5d", min_n=30):
    """反向过滤事件: 触发后收益显著为负的事件 (用于排除)

    这种事件不是要加分, 而是要减分: 当某股票触发该事件时, 应降低其分数
    """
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

            # 显著为负: trig_mean < base_mean - 0.01 (低于基线1%)
            if trig_mean > base_mean - 0.01:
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
                "event": ev,
                "n_triggered": n_trig,
                "trig_mean_ret": trig_mean,
                "trig_win_rate": trig_win,
                "base_mean_ret": base_mean,
                "base_win_rate": base_win,
                "delta_mean": trig_mean - base_mean,
                "delta_win": trig_win - base_win,
                "t_stat": t_stat,
                "p_val": p_val,
                "used": "✓" if ev in USED_EVENTS else "✗",
            })
        except Exception:
            continue
    results.sort(key=lambda x: x["delta_mean"])
    return results


def compute_score_quantile_winrate(predictions, ret_col="ret_5d"):
    """分数分段胜率: 把 v21 选股按 fusion_score 分5档, 看每档实际胜率

    非线性诊断: 如果分数最高的档反而胜率最低, 说明评分逻辑有严重问题
    """
    if "score" not in predictions.columns:
        return None
    valid = predictions.filter(pl.col(ret_col).is_not_null() & pl.col("score").is_not_null())
    if len(valid) < 50:
        return None
    # 5档
    q = valid.select(pl.col("score").quantile(0.2)).item()
    q40 = valid.select(pl.col("score").quantile(0.4)).item()
    q60 = valid.select(pl.col("score").quantile(0.6)).item()
    q80 = valid.select(pl.col("score").quantile(0.8)).item()

    bins = [
        ("Q1 最低分", valid.filter(pl.col("score") <= q)),
        ("Q2",        valid.filter((pl.col("score") > q) & (pl.col("score") <= q40))),
        ("Q3 中位",   valid.filter((pl.col("score") > q40) & (pl.col("score") <= q60))),
        ("Q4",        valid.filter((pl.col("score") > q60) & (pl.col("score") <= q80))),
        ("Q5 最高分", valid.filter(pl.col("score") > q80)),
    ]
    results = []
    for label, sub in bins:
        if len(sub) < 5:
            continue
        rets = sub[ret_col].to_numpy()
        results.append({
            "quintile": label,
            "n": len(sub),
            "mean_ret": float(rets.mean()),
            "win_rate": float((rets > 0).mean()),
            "big_up_rate": float((rets > 0.05).mean()),
            "big_dn_rate": float((rets < -0.05).mean()),
            "score_range": f"<= {q:.4f}" if "Q1" in label else
                          f"({q:.4f}, {q40:.4f}]" if "Q2" in label else
                          f"({q40:.4f}, {q60:.4f}]" if "Q3" in label else
                          f"({q60:.4f}, {q80:.4f}]" if "Q4" in label else
                          f"> {q80:.4f}",
        })
    return results


def compute_factor_state_combo_ic(joined, ret_col="ret_5d", min_n=15):
    """因子状态组合 IC: 检查"因子A处于状态X AND 因子B处于状态Y"时的收益

    重点: 寻找"低风险高胜率"的因子状态组合 (例如 rsi1 中性 + bb 中性)
    """
    # 选择关键因子的状态事件
    key_state_events = []
    for ev in joined.columns:
        if ev in NON_EVENT_COLS:
            continue
        # 状态类事件 (大写)
        if any(tag in ev for tag in ["_ABOVE", "_BELOW", "_NEUTRAL", "_TRENDING",
                                      "_STRONG", "_MODERATE", "_WEAK", "_RISING",
                                      "_FALLING", "_POSITIVE", "_NEGATIVE",
                                      "_OVERSOLD", "_OVERBOUGHT", "_EXTREME",
                                      "_SQUEEZE", "_EXPANDING", "_WIDE", "_DRY",
                                      "_SURGE", "_CLIMAX", "_DECLINE", "_RECOVERING",
                                      "_BULLISH", "_BEARISH", "_EXHAUSTING"]):
            key_state_events.append(ev)

    print(f"  状态事件总数: {len(key_state_events)}")

    # 先单事件 IC, 筛 IC > 0.005 的状态事件
    single_ics = {}
    for ev in key_state_events:
        try:
            valid = joined.with_columns(pl.col(ev).fill_null(0.0).alias("_ev_val"))
            triggered = valid.filter(pl.col("_ev_val") > 0)
            n_trig = len(triggered)
            if n_trig < 5:
                continue
            trig_ret = triggered[ret_col].to_numpy()
            trig_mean = float(trig_ret.mean())
            not_trig = valid.filter(pl.col("_ev_val") <= 0)
            not_trig_mean = float(not_trig[ret_col].mean()) if len(not_trig) > 0 else 0.0
            ic = trig_mean - not_trig_mean
            if not np.isnan(ic) and ic > 0.005:
                single_ics[ev] = (ic, n_trig, trig_mean, float((trig_ret > 0).mean()))
        except Exception:
            continue

    # 枚举状态事件对
    results = []
    pos_states = sorted(single_ics.items(), key=lambda x: -x[1][0])[:30]
    print(f"  正IC状态事件 (>0.5%): {len(pos_states)} 个 (取前30)")
    base_mean = float(joined[ret_col].mean())

    for (ev_a, ic_a), (ev_b, ic_b) in combinations(pos_states, 2):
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

            lift_over_a = both_mean - ic_a[2]
            lift_over_b = both_mean - ic_b[2]
            lift_over_base = both_mean - base_mean

            results.append({
                "state_a": ev_a,
                "state_b": ev_b,
                "n_both": n_both,
                "both_mean_ret": both_mean,
                "both_win_rate": both_win,
                "lift_over_base": lift_over_base,
                "lift_over_a": lift_over_a,
                "lift_over_b": lift_over_b,
                "ic_a": ic_a[0],
                "ic_b": ic_b[0],
                "a_used": "✓" if ev_a in USED_EVENTS else "✗",
                "b_used": "✓" if ev_b in USED_EVENTS else "✗",
            })
        except Exception:
            continue
    return results


def main():
    print("=" * 80)
    print("v2.1 第三轮 IC 分析 — 事件组合 / 状态变化事件共振 / 分数-胜率非线性")
    print("=" * 80)

    preds = load_v21_top20()
    print(f"v2.1 top20: {len(preds)} 行, {preds['date'].n_unique()} 天")
    print(f"日期范围: {preds['date'].min()} ~ {preds['date'].max()}")

    start_date = preds["date"].min()
    end_date = preds["date"].max()

    print(f"\n加载 CS + 事件 ({start_date} ~ {end_date})...")
    cs_df = load_cs_with_events(start_date, end_date)
    print(f"CS+events 数据: {len(cs_df):,} 行, {len(cs_df.columns)} 列")

    print(f"加载 close + 计算 T+5/T+10 收益...")
    ret_df = load_close_with_returns(start_date, end_date, horizons=(5, 10))
    cs_df = cs_df.join(ret_df, on=["date", "symbol"], how="left")

    # 把 v21 选股与 cs_df join
    preds_with_data = preds.join(cs_df, on=["date", "symbol"], how="left")
    n_valid_5d = len(preds_with_data.filter(pl.col("ret_5d").is_not_null()))
    n_valid_10d = len(preds_with_data.filter(pl.col("ret_10d").is_not_null()))
    print(f"v21 选股样本 (T+5 有效): {n_valid_5d}, (T+10 有效): {n_valid_10d}")

    # ============================================================
    # A. 分数分段胜率分析 (非线性诊断)
    # ============================================================
    print(f"\n{'='*80}")
    print(f"A. 分数分段胜率分析 (非线性诊断)")
    print(f"{'='*80}")

    for ret_col in ["ret_5d", "ret_10d"]:
        print(f"\n--- {ret_col} ---")
        quantile_results = compute_score_quantile_winrate(preds_with_data, ret_col)
        if quantile_results:
            print(f"{'分档':<12} {'score范围':<30} {'n':>6} {'mean_ret':>10} {'win_rate':>10} {'big_up':>10} {'big_dn':>10}")
            print(f"{'-'*12} {'-'*30} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
            for r in quantile_results:
                print(f"{r['quintile']:<12} {r['score_range']:<30} {r['n']:>6} "
                      f"{r['mean_ret']:>+10.4f} {r['win_rate']:>10.4f} "
                      f"{r['big_up_rate']:>10.4f} {r['big_dn_rate']:>10.4f}")
            # 非线性诊断
            if len(quantile_results) >= 4:
                q5 = quantile_results[-1]
                q1 = quantile_results[0]
                if q5["win_rate"] < q1["win_rate"]:
                    print(f"\n⚠️  非线性警告: Q5最高分档 win_rate={q5['win_rate']:.4f} "
                          f"< Q1最低分档 win_rate={q1['win_rate']:.4f}")
                    print(f"   说明当前评分逻辑在高分段是反向的, 越高分反而越容易亏损")
                elif q5["mean_ret"] < q1["mean_ret"]:
                    print(f"\n⚠️  非线性警告: Q5最高分档 mean_ret={q5['mean_ret']:+.4f} "
                          f"< Q1最低分档 mean_ret={q1['mean_ret']:+.4f}")

    # ============================================================
    # B. 反向过滤事件: 触发后收益显著为负的事件 (用于排除假信号)
    # ============================================================
    print(f"\n{'='*80}")
    print(f"B. 反向过滤事件 (触发后收益显著低于基线, 用于排除)")
    print(f"{'='*80}")

    for ret_col in ["ret_5d", "ret_10d"]:
        print(f"\n--- {ret_col} ---")
        valid = preds_with_data.filter(pl.col(ret_col).is_not_null())
        if len(valid) < 50:
            continue
        neg_events = compute_negative_filter_events(valid, ret_col, min_n=30)
        print(f"找到 {len(neg_events)} 个反向过滤事件 (n>=30, mean_ret < base-1%)")
        print(f"\n前 25 个最负向事件 (按 delta_mean 升序):")
        print(f"{'事件':<40} {'n':>6} {'trig_ret':>10} {'win':>8} {'Δmean':>10} {'Δwin':>8} {'p':>8} {'已用':>6}")
        print(f"{'-'*40} {'-'*6} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
        for r in neg_events[:25]:
            p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "  nan"
            print(f"{r['event']:<40} {r['n_triggered']:>6} {r['trig_mean_ret']:>+10.4f} "
                  f"{r['trig_win_rate']:>8.4f} {r['delta_mean']:>+10.4f} "
                  f"{r['delta_win']:>+8.4f} {p_str:>8} {r['used']:>6}")

    # ============================================================
    # C. 事件对组合 IC (T+5)
    # ============================================================
    print(f"\n{'='*80}")
    print(f"C. 事件对组合 IC (T+5, 重点找共触发时胜率>50%的组合)")
    print(f"{'='*80}")

    valid_5d = preds_with_data.filter(pl.col("ret_5d").is_not_null())
    pair_results, single_ics = compute_event_pair_ic(valid_5d, "ret_5d", min_n=10, top_k=40)
    print(f"\n组合总数 (n_both >= 10): {len(pair_results)}")

    # 排序: 按 both_win_rate 降序, 然后 lift_over_base 降序
    pair_results.sort(key=lambda x: (-x["both_win_rate"], -x["lift_over_base"]))
    print(f"\n前 30 个组合 (按 both_win_rate 降序):")
    print(f"{'event_a':<32} {'event_b':<32} {'n':>6} {'ret':>8} {'win':>8} "
          f"{'Δbase':>8} {'Δa':>8} {'Δb':>8} {'A用':>5} {'B用':>5}")
    print(f"{'-'*32} {'-'*32} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*5} {'-'*5}")
    for r in pair_results[:30]:
        print(f"{r['event_a']:<32} {r['event_b']:<32} {r['n_both']:>6} "
              f"{r['both_mean_ret']:>+8.4f} {r['both_win_rate']:>8.4f} "
              f"{r['lift_over_base']:>+8.4f} {r['lift_over_a']:>+8.4f} "
              f"{r['lift_over_b']:>+8.4f} {r['a_used']:>5} {r['b_used']:>5}")

    # 重点: win_rate > 0.55 且 n>=20 的强组合
    strong_combos = [r for r in pair_results
                     if r["both_win_rate"] > 0.55 and r["n_both"] >= 20]
    print(f"\n强组合 (win_rate > 0.55 且 n >= 20): {len(strong_combos)} 个")
    for r in strong_combos[:20]:
        print(f"  {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>4} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
              f"Δbase={r['lift_over_base']:+.4f}  A:{r['a_used']} B:{r['b_used']}")

    # 重点: lift_over_a > 0.01 (相对单A显著提升)
    synergistic = [r for r in pair_results
                   if r["lift_over_a"] > 0.01 and r["lift_over_b"] > 0.01 and r["n_both"] >= 15]
    print(f"\n协同组合 (相对单事件 lift > 1%, n >= 15): {len(synergistic)} 个")
    for r in synergistic[:20]:
        print(f"  {r['event_a']:<28} ∩ {r['event_b']:<28}  n={r['n_both']:>4} "
              f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
              f"Δa={r['lift_over_a']:+.4f} Δb={r['lift_over_b']:+.4f}")

    # ============================================================
    # D. 因子状态组合 IC
    # ============================================================
    print(f"\n{'='*80}")
    print(f"D. 因子状态组合 IC (T+5)")
    print(f"{'='*80}")

    state_combos = compute_factor_state_combo_ic(valid_5d, "ret_5d", min_n=15)
    state_combos.sort(key=lambda x: -x["both_win_rate"])
    print(f"\n状态组合总数 (n_both >= 15): {len(state_combos)}")
    print(f"\n前 25 个状态组合 (按 both_win_rate 降序):")
    print(f"{'state_a':<28} {'state_b':<28} {'n':>6} {'ret':>8} {'win':>8} "
          f"{'Δbase':>8} {'Δa':>8} {'Δb':>8} {'A用':>5} {'B用':>5}")
    print(f"{'-'*28} {'-'*28} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*5} {'-'*5}")
    for r in state_combos[:25]:
        print(f"{r['state_a']:<28} {r['state_b']:<28} {r['n_both']:>6} "
              f"{r['both_mean_ret']:>+8.4f} {r['both_win_rate']:>8.4f} "
              f"{r['lift_over_base']:>+8.4f} {r['lift_over_a']:>+8.4f} "
              f"{r['lift_over_b']:>+8.4f} {r['a_used']:>5} {r['b_used']:>5}")

    # ============================================================
    # E. 写入文件
    # ============================================================
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("v2.1 第三轮 IC 分析报告 — 事件组合 / 状态共振 / 非线性诊断\n")
        f.write("=" * 80 + "\n\n")

        # A. 分数分段胜率
        f.write("A. 分数分段胜率分析 (非线性诊断)\n")
        f.write("=" * 80 + "\n")
        for ret_col in ["ret_5d", "ret_10d"]:
            f.write(f"\n--- {ret_col} ---\n")
            quantile_results = compute_score_quantile_winrate(preds_with_data, ret_col)
            if quantile_results:
                for r in quantile_results:
                    f.write(f"  {r['quintile']:<10} n={r['n']:>4} "
                            f"score={r['score_range']:<25} "
                            f"mean_ret={r['mean_ret']:+.4f} win={r['win_rate']:.4f} "
                            f"big_up={r['big_up_rate']:.4f} big_dn={r['big_dn_rate']:.4f}\n")

        # B. 反向过滤事件
        f.write("\n\nB. 反向过滤事件 (触发后收益显著低于基线)\n")
        f.write("=" * 80 + "\n")
        for ret_col in ["ret_5d", "ret_10d"]:
            f.write(f"\n--- {ret_col} (前 25 个) ---\n")
            valid = preds_with_data.filter(pl.col(ret_col).is_not_null())
            if len(valid) < 50:
                continue
            neg_events = compute_negative_filter_events(valid, ret_col, min_n=30)
            for r in neg_events[:25]:
                p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "  nan"
                f.write(f"  {r['event']:<40} n={r['n_triggered']:>4} "
                        f"trig_ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
                        f"Δmean={r['delta_mean']:+.4f} Δwin={r['delta_win']:+.4f} "
                        f"{p_str} {r['used']}\n")

        # C. 事件对组合 IC
        f.write("\n\nC. 事件对组合 IC (T+5)\n")
        f.write("=" * 80 + "\n")
        f.write(f"\n强组合 (win_rate > 0.55 且 n >= 20): {len(strong_combos)} 个\n")
        for r in strong_combos[:30]:
            f.write(f"  {r['event_a']:<30} ∩ {r['event_b']:<30}  n={r['n_both']:>4} "
                    f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
                    f"Δbase={r['lift_over_base']:+.4f}  A:{r['a_used']} B:{r['b_used']}\n")

        f.write(f"\n协同组合 (相对单事件 lift > 1%, n >= 15): {len(synergistic)} 个\n")
        for r in synergistic[:30]:
            f.write(f"  {r['event_a']:<30} ∩ {r['event_b']:<30}  n={r['n_both']:>4} "
                    f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
                    f"Δa={r['lift_over_a']:+.4f} Δb={r['lift_over_b']:+.4f}\n")

        # D. 状态组合
        f.write("\n\nD. 因子状态组合 IC (T+5)\n")
        f.write("=" * 80 + "\n")
        f.write(f"\n状态组合总数 (n_both >= 15): {len(state_combos)}\n")
        f.write(f"\n前 30 个状态组合 (按 both_win_rate 降序):\n")
        for r in state_combos[:30]:
            f.write(f"  {r['state_a']:<28} ∩ {r['state_b']:<28}  n={r['n_both']:>4} "
                    f"win={r['both_win_rate']:.4f} ret={r['both_mean_ret']:+.4f} "
                    f"Δbase={r['lift_over_base']:+.4f} Δa={r['lift_over_a']:+.4f} "
                    f"Δb={r['lift_over_b']:+.4f} A:{r['a_used']} B:{r['b_used']}\n")

    print(f"\n报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
