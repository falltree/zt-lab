"""v2.1 因子/事件 IC 分析 — 找出未使用的高 IC 因子和事件

分析 v2.1 当前 top20 选股池中:
1. 所有 33 个因子值与 T+5 收益的 Spearman IC
2. 所有事件触发 (0/1) 与 T+5 收益的均值差异 IC
3. 找出未在 HUNTER/CITIZEN 中使用的高 IC 因子 (|IC| > 0.03)
4. 找出未在 BREAKOUT/REVERSAL 中使用的高 IC 事件 (mean_ret > 0.5%)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import spearmanr

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
V21_TOP20_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet"
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "v21_factor_ic_report_v2.txt"

# v2.1 当前已使用的因子和事件 (第二轮 IC 分析: 已加入 adtm, jzd, zl12, zl1_brk_0_up 等)
HUNTER_USED = {"ub", "bb", "band_width", "dif", "macd", "rsi1", "k", "j", "cci", "adx", "adtm"}
CITIZEN_USED = {"vol", "mavol5", "mavol35", "dif", "macd", "rsi1", "k", "cci", "qd", "sd", "zd", "jzd", "zl12"}
BREAKOUT_USED = {"bb_brk_0.5_up", "bb_brk_0.8_up", "rsi1_brk_70_up", "k_brk_80_up",
                 "cci_brk_100_up", "macd_brk_0_up", "mavol5_x_mavol35_golden",
                 "vol_x_mavol5_golden", "band_width_EXPANDING",
                 "band_width_SQUEEZE_to_EXPANDING", "bb_ABOVE", "pdi_TRENDING",
                 "dif_POSITIVE", "macd_POSITIVE",
                 # 第二轮新增
                 "zl1_brk_0_up", "j_EXTREME_HIGH", "adx_MODERATE",
                 "adx_WEAK_to_MODERATE", "rsi2_brk_50_up"}
REVERSAL_USED = {"rsi1_brk_20_up", "rsi1_brk_30_up", "rsi2_brk_20_up", "k_brk_20_up",
                 "cci_brk_-100_up", "cci_brk_0_up", "bb_BELOW", "dif_NEGATIVE",
                 "dea_NEGATIVE", "bb_BELOW_to_NEUTRAL", "dif_NEGATIVE_to_NEUTRAL",
                 "macd_NEGATIVE_to_NEUTRAL", "cci_OVERSOLD_to_NEUTRAL",
                 "d_OVERSOLD_to_NEUTRAL", "mavol5_RISING", "vol_x_mavol5_golden"}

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
                                      "total_days"}


def load_v21_top20():
    df = pl.read_parquet(str(V21_TOP20_PATH))
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    return df


def _read_partitioned_parquet(root_dir: Path, start_date, end_date):
    """按月份分区加载 parquet, 只读取相关月份"""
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
    """加载CS数据 + 事件 (只读取需要的月份分区)"""
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    cs_df = _read_partitioned_parquet(CS_DAILY_DIR, start_date, end_date)
    if cs_df is None:
        return None

    # 确保日期类型
    if cs_df["date"].dtype == pl.Utf8:
        cs_df = cs_df.with_columns(
            pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date")
        )
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))

    print(f"  CS rows in window: {len(cs_df):,}, dates: {cs_df['date'].n_unique()}")

    # 计算事件
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})

    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )

    # 合并 CS + 事件
    cs_df = cs_df.join(event_wide, on=["date", "symbol"], how="left")
    return cs_df


def load_close_with_returns(start_date, end_date, horizons=(5,)):
    """加载close并计算T+N收益"""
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


def compute_factor_ic(predictions, cs_df, ret_col="ret_5d"):
    """计算每个因子的 Spearman IC (在选股池内, 按日截面)"""
    joined = predictions.join(cs_df, on=["date", "symbol"], how="left")
    joined = joined.filter(pl.col(ret_col).is_not_null())

    results = []
    for factor in ALL_FACTORS:
        if factor not in joined.columns:
            continue
        valid = joined.filter(pl.col(factor).is_not_null()).select(
            ["date", factor, ret_col]
        )
        if len(valid) < 30:
            continue
        # 按日期分组, 每日计算 spearman IC
        ic_list = []
        for (d,), sub in valid.group_by(["date"]):
            f_arr = sub[factor].to_numpy()
            r_arr = sub[ret_col].to_numpy()
            if len(f_arr) < 5:
                continue
            if np.std(f_arr) < 1e-10 or np.std(r_arr) < 1e-10:
                continue
            try:
                rho, _ = spearmanr(f_arr, r_arr)
                if not np.isnan(rho):
                    ic_list.append(float(rho))
            except Exception:
                continue
        if not ic_list:
            continue
        ic_arr = np.array(ic_list)
        ic_mean = float(ic_arr.mean())
        ic_std = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else 0.0
        ir = ic_mean / ic_std if ic_std > 0 else 0.0
        win_rate = float((ic_arr > 0).mean())
        results.append({
            "factor": factor,
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ir": ir,
            "win_rate": win_rate,
            "n_dates": len(ic_list),
            "n_samples": len(valid),
        })
    return results


def compute_event_ic(predictions, cs_df, ret_col="ret_5d"):
    """计算每个事件的收益差异 IC

    triggered (event > 0) vs not_triggered (event == 0) 的均值收益差异
    同时计算 t 统计量以检验显著性
    """
    from scipy.stats import ttest_ind

    # 事件列 = 所有非因子、非日期/符号列
    event_cols = [c for c in cs_df.columns if c not in NON_EVENT_COLS]

    joined = predictions.join(cs_df, on=["date", "symbol"], how="left")
    joined = joined.filter(pl.col(ret_col).is_not_null())

    results = []
    for ev in event_cols:
        if ev not in joined.columns:
            continue
        valid = joined.with_columns(pl.col(ev).fill_null(0.0).alias("_ev_val"))
        triggered = valid.filter(pl.col("_ev_val") > 0)
        not_triggered = valid.filter(pl.col("_ev_val") <= 0)

        n_trig = len(triggered)
        n_not = len(not_triggered)
        if n_trig < 5:
            continue

        trig_ret = triggered[ret_col].to_numpy()
        not_trig_ret = not_triggered[ret_col].to_numpy() if n_not > 0 else np.array([])

        trig_mean = float(trig_ret.mean()) if n_trig > 0 else 0.0
        not_trig_mean = float(not_trig_ret.mean()) if n_not > 0 else 0.0
        ic = trig_mean - not_trig_mean
        trig_win = float((trig_ret > 0).mean()) if n_trig > 0 else 0.0

        # t 检验
        t_stat = float("nan")
        p_val = float("nan")
        try:
            if n_not > 5 and np.std(trig_ret) > 1e-10 and np.std(not_trig_ret) > 1e-10:
                t, p = ttest_ind(trig_ret, not_trig_ret, equal_var=False)
                t_stat = float(t)
                p_val = float(p)
        except Exception:
            pass

        results.append({
            "event": ev,
            "n_triggered": n_trig,
            "n_not_triggered": n_not,
            "trig_mean_ret": trig_mean,
            "not_trig_mean_ret": not_trig_mean,
            "ic_diff": ic,
            "trig_win_rate": trig_win,
            "t_stat": t_stat,
            "p_val": p_val,
        })
    return results


def main():
        print("=" * 80)
        print("v2.1 因子/事件 IC 分析")
        print("=" * 80)

        # 加载 v2.1 top20
        preds = load_v21_top20()
        print(f"v2.1 top20: {len(preds)} 行, {preds['date'].n_unique()} 天")
        print(f"日期范围: {preds['date'].min()} ~ {preds['date'].max()}")

        start_date = preds["date"].min()
        end_date = preds["date"].max()

        # 加载 CS + 事件
        print(f"\n加载 CS + 事件 ({start_date} ~ {end_date})...")
        cs_df = load_cs_with_events(start_date, end_date)
        print(f"CS+events 数据: {len(cs_df):,} 行, {len(cs_df.columns)} 列")

        # 加载收益
        print(f"加载 close + 计算 T+5 收益...")
        ret_df = load_close_with_returns(start_date, end_date, horizons=(5,))
        cs_df = cs_df.join(ret_df, on=["date", "symbol"], how="left")
        n_valid_ret = len(cs_df.filter(pl.col("ret_5d").is_not_null()))
        print(f"加入 ret_5d 后: {n_valid_ret:,} 有效行")

        # 因子 IC
        print(f"\n计算因子 IC (在 v2.1 选股池内)...")
        factor_ics = compute_factor_ic(preds, cs_df, "ret_5d")
        factor_ics.sort(key=lambda x: -abs(x["ic_mean"]))

        print(f"\n{'='*80}")
        print(f"因子 IC 排序 (按 |IC| 降序)")
        print(f"{'='*80}")
        print(f"{'因子':<12} {'IC':>10} {'IC_std':>10} {'IR':>10} {'胜率':>10} {'天数':>8} {'样本':>8} {'已使用':>10}")
        print(f"{'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*10}")
        used_factors = HUNTER_USED | CITIZEN_USED
        for r in factor_ics:
            used = "✓ 已用" if r["factor"] in used_factors else "✗ 未用"
            print(f"{r['factor']:<12} {r['ic_mean']:>+10.4f} {r['ic_std']:>10.4f} "
                  f"{r['ir']:>+10.4f} {r['win_rate']:>10.4f} {r['n_dates']:>8} "
                  f"{r['n_samples']:>8} {used:>10}")

        # 找出未使用的高 IC 因子 (|IC| > 0.03)
        unused_high_ic_factors = [r for r in factor_ics
                                  if r["factor"] not in used_factors and abs(r["ic_mean"]) > 0.03]
        print(f"\n未使用的高 IC 因子 (|IC| > 0.03): {len(unused_high_ic_factors)} 个")
        for r in unused_high_ic_factors:
            direction = "正向" if r["ic_mean"] > 0 else "反向"
            print(f"  {r['factor']:<12} IC={r['ic_mean']:+.4f} IR={r['ir']:+.4f} "
                  f"胜率={r['win_rate']:.4f} n={r['n_samples']} [{direction}]")

        # 事件 IC
        print(f"\n计算事件 IC...")
        event_ics = compute_event_ic(preds, cs_df, "ret_5d")
        event_ics.sort(key=lambda x: -x["ic_diff"])

        print(f"\n{'='*80}")
        print(f"事件 IC 排序 (按 trig_mean - not_trig_mean 降序, 前 30)")
        print(f"{'='*80}")
        print(f"{'事件':<38} {'n_trig':>8} {'trig_ret':>10} {'not_ret':>10} "
              f"{'IC_diff':>10} {'win':>8} {'t':>8} {'已用':>6}")
        print(f"{'-'*38} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
        used_events = BREAKOUT_USED | REVERSAL_USED
        for r in event_ics[:30]:
            used = "✓" if r["event"] in used_events else "✗"
            t_str = f"{r['t_stat']:+.2f}" if not np.isnan(r["t_stat"]) else "  nan"
            print(f"{r['event']:<38} {r['n_triggered']:>8} {r['trig_mean_ret']:>+10.4f} "
                  f"{r['not_trig_mean_ret']:>+10.4f} {r['ic_diff']:>+10.4f} "
                  f"{r['trig_win_rate']:>8.4f} {t_str:>8} {used:>6}")

        # 找出未使用的高 IC 事件 (IC_diff > 0.005 且 n_trig >= 10)
        unused_high_ic_events = [r for r in event_ics
                                 if r["event"] not in used_events
                                 and r["ic_diff"] > 0.005
                                 and r["n_triggered"] >= 10]
        print(f"\n未使用的高 IC 事件 (IC_diff > 0.5% 且 n>=10): {len(unused_high_ic_events)} 个")
        for r in unused_high_ic_events[:20]:
            p_str = f"p={r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "p=nan"
            print(f"  {r['event']:<38} IC_diff={r['ic_diff']:+.4f} "
                  f"trig_ret={r['trig_mean_ret']:+.4f} win={r['trig_win_rate']:.4f} "
                  f"n={r['n_triggered']} {p_str}")

        # 保存报告
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("v2.1 因子/事件 IC 分析报告\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"分析范围: {start_date} ~ {end_date}\n")
            f.write(f"v2.1 top20 样本: {len(preds)} 行, {preds['date'].n_unique()} 天\n")
            f.write(f"有效收益样本数: {n_valid_ret}\n\n")

            f.write("=" * 80 + "\n")
            f.write("因子 IC 排序 (按 |IC| 降序, 全部 33 个因子)\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'因子':<12} {'IC':>10} {'IC_std':>10} {'IR':>10} {'胜率':>10} "
                    f"{'天数':>8} {'样本':>8} {'方向':>8}\n")
            for r in factor_ics:
                direction = "正向" if r["ic_mean"] > 0 else "反向"
                f.write(f"{r['factor']:<12} {r['ic_mean']:>+10.4f} {r['ic_std']:>10.4f} "
                        f"{r['ir']:>+10.4f} {r['win_rate']:>10.4f} {r['n_dates']:>8} "
                        f"{r['n_samples']:>8} {direction:>8}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("未使用的高 IC 因子 (|IC| > 0.03)\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'因子':<12} {'IC':>10} {'IR':>10} {'胜率':>10} {'天数':>8} {'方向':>8}\n")
            for r in unused_high_ic_factors:
                direction = "正向" if r["ic_mean"] > 0 else "反向"
                f.write(f"{r['factor']:<12} {r['ic_mean']:>+10.4f} {r['ir']:>+10.4f} "
                        f"{r['win_rate']:>10.4f} {r['n_dates']:>8} {direction:>8}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("事件 IC 排序 (按 IC_diff 降序, 前 30)\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'事件':<38} {'n_trig':>8} {'trig_ret':>10} {'not_ret':>10} "
                    f"{'IC_diff':>10} {'win':>8} {'t':>8} {'p':>8} {'已用':>6}\n")
            for r in event_ics[:30]:
                used = "✓" if r["event"] in used_events else "✗"
                t_str = f"{r['t_stat']:+.2f}" if not np.isnan(r["t_stat"]) else "nan"
                p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
                f.write(f"{r['event']:<38} {r['n_triggered']:>8} {r['trig_mean_ret']:>+10.4f} "
                        f"{r['not_trig_mean_ret']:>+10.4f} {r['ic_diff']:>+10.4f} "
                        f"{r['trig_win_rate']:>8.4f} {t_str:>8} {p_str:>8} {used:>6}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("未使用的高 IC 事件 (IC_diff > 0.5% 且 n>=10)\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'事件':<38} {'n_trig':>8} {'trig_ret':>10} {'IC_diff':>10} "
                    f"{'win':>8} {'t':>8} {'p':>8}\n")
            for r in unused_high_ic_events[:20]:
                t_str = f"{r['t_stat']:+.2f}" if not np.isnan(r["t_stat"]) else "nan"
                p_str = f"{r['p_val']:.3f}" if not np.isnan(r["p_val"]) else "nan"
                f.write(f"{r['event']:<38} {r['n_triggered']:>8} {r['trig_mean_ret']:>+10.4f} "
                        f"{r['ic_diff']:>+10.4f} {r['trig_win_rate']:>8.4f} {t_str:>8} {p_str:>8}\n")

        print(f"\n报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
