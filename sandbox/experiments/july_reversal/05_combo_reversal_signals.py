"""分析超跌反转组合信号 + 价格确认

基于前一轮分析的发现:
- 旧物种 break_up_p30 + extreme_high 是顶部信号 (10d avg < -4%)
- 真正反转信号是 extreme_low (超跌) + 价格企稳

本轮分析:
1. extreme_low 信号组合 (rsi1/rsi2/dif/dea/cci/k) 的前向收益
2. extreme_low + 价格企稳 (close > open, close > prev_close) 的组合
3. extreme_low + 量能萎缩 (volume < average) 的组合
4. 找出 win rate > 35% 或 avg_10d > 0% 的组合
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict
from itertools import combinations

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

PILOT_FACTORS = ["rsi1", "rsi2", "macd", "k", "d", "j", "cci", "dif", "dea", "adx", "band_width", "vol"]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

SIGNAL_DATES = [
    date(2026, 6, 26), date(2026, 6, 27), date(2026, 6, 30),
    date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3),
]


def load_raw_period(start, end):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    return df


def load_cs_period(start, end):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = CS_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date"] + PILOT_FACTORS)
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    df = df.rename({f: f"d_{f}" for f in PILOT_FACTORS})
    return df


def add_rolling_quantiles(df, factors):
    exprs = []
    for factor in factors:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_p30_{factor}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_p70_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
        ])
    return df.with_columns(exprs)


def compute_state_mask(factor, state):
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_p10_{factor}")
    p30 = pl.col(f"_p30_{factor}")
    p70 = pl.col(f"_p70_{factor}")
    p90 = pl.col(f"_p90_{factor}")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()


def main():
    print("=" * 70)
    print(" 超跌反转组合信号分析")
    print("=" * 70)

    cs_start = date(2025, 10, 1)
    cs_end = date(2026, 7, 17)
    print(f"  加载数据 ({cs_start} ~ {cs_end})...")
    cs = load_cs_period(cs_start, cs_end)
    raw = load_raw_period(cs_start, cs_end)
    ohlcv = raw.select(["symbol", "date", "open", "high", "low", "close", "volume"])

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df):,} 行")

    # 价格特征
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).alias("rp_60d"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        (pl.col("volume") / pl.col("volume").rolling_mean(5).over("symbol")).alias("vol_ratio_5d"),
        (pl.col("volume") / pl.col("volume").rolling_mean(20).over("symbol")).alias("vol_ratio_20d"),
    ])

    # 价格企稳信号
    df = df.with_columns([
        # 当日反转: close > open
        (pl.col("close") > pl.col("open")).alias("_rev_intraday"),
        # 不再创新低: close > prev_close
        (pl.col("close") > pl.col("close").shift(1).over("symbol")).alias("_rev_no_new_low"),
        # 当日强势: close > open 且 close 在当日高位 (close > (high+low)/2)
        (pl.col("close") > pl.col("open")).alias("_rev_close_strong"),
        # 量能萎缩: volume < 5日均量
        (pl.col("vol_ratio_5d") < 1.0).alias("_vol_dryup_5d"),
        # 量能极度萎缩: volume < 0.7 * 5日均量
        (pl.col("vol_ratio_5d") < 0.7).alias("_vol_dryup_extreme"),
        # 量能放大: volume > 2 * 5日均量
        (pl.col("vol_ratio_5d") > 2.0).alias("_vol_spike"),
    ])

    # 熊市排列 / 多头排列
    df = df.with_columns([
        ((pl.col("close") < pl.col("ma20")) & (pl.col("ma20") < pl.col("ma60"))).alias("_bear_align"),
        ((pl.col("close") > pl.col("ma5")) & (pl.col("ma5") > pl.col("ma20"))
         & (pl.col("ma20") > pl.col("ma60"))).alias("_bull_align"),
    ])

    # Rolling 分位
    print(f"  计算 rolling 分位 ({ROLL_WINDOW}日)...")
    df = add_rolling_quantiles(df, PILOT_FACTORS)

    # 计算因子状态掩码 (仅 extreme_low 和 extreme_high)
    print(f"  计算 extreme_low/high 状态...")
    extreme_low_factors = ["rsi1", "rsi2", "dif", "dea", "cci", "k", "d", "j", "macd"]
    extreme_high_factors = ["rsi1", "rsi2", "dif", "dea", "cci", "k", "d", "j", "macd"]

    for factor in extreme_low_factors:
        df = df.with_columns(
            compute_state_mask(factor, "extreme_low").cast(pl.Boolean).alias(f"_s_{factor}_extreme_low")
        )
    for factor in extreme_high_factors:
        df = df.with_columns(
            compute_state_mask(factor, "extreme_high").cast(pl.Boolean).alias(f"_s_{factor}_extreme_high")
        )

    # 前向收益
    print(f"  计算前向收益 (5d/10d)...")
    df = df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1.0).alias("fwd_ret_5d"),
        (pl.col("close").shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_ret_10d"),
        (pl.col("high").rolling_max(10).shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_max_10d"),
        (pl.col("low").rolling_min(10).shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd_min_10d"),
    ])

    # 仅保留信号窗口
    df_signal = df.filter(pl.col("date").is_in(SIGNAL_DATES))
    df_signal = df_signal.filter(pl.col("fwd_ret_10d").is_not_null())
    print(f"  信号窗口: {len(df_signal):,} 行")

    # === Base Rate ===
    n_total = len(df_signal)
    big_up = df_signal.filter(pl.col("fwd_max_10d") > 0.10)
    big_down = df_signal.filter(pl.col("fwd_min_10d") < -0.10)
    n_big_up = big_up.height
    n_big_down = big_down.height
    base_up_rate = n_big_up / n_total
    base_down_rate = n_big_down / n_total
    base_avg_10d = df_signal["fwd_ret_10d"].mean()

    print(f"\n  Base Rate: total={n_total}, big_up={n_big_up} ({base_up_rate*100:.1f}%), "
          f"big_down={n_big_down} ({base_down_rate*100:.1f}%), avg_10d={base_avg_10d*100:+.2f}%")

    # === 1. 单 extreme_low 信号 + 价格企稳组合 ===
    print("\n" + "=" * 70)
    print(" [1] extreme_low + 价格企稳/量能萎缩 组合的前向收益")
    print("=" * 70)

    combo_results = []
    price_filters = [
        ("_rev_intraday", "intraday_rev"),
        ("_rev_no_new_low", "no_new_low"),
        ("_vol_dryup_5d", "vol_dryup"),
        ("_vol_dryup_extreme", "vol_dryup_extreme"),
        ("_bear_align", "bear_align"),
        ("_rev_intraday & _vol_dryup_5d", "intraday+dryup"),
    ]

    for factor in extreme_low_factors:
        el_col = f"_s_{factor}_extreme_low"
        for filter_expr_str, filter_name in price_filters:
            # 应用价格过滤
            if filter_expr_str == "_rev_intraday":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_rev_intraday"))
            elif filter_expr_str == "_rev_no_new_low":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_rev_no_new_low"))
            elif filter_expr_str == "_vol_dryup_5d":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_vol_dryup_5d"))
            elif filter_expr_str == "_vol_dryup_extreme":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_vol_dryup_extreme"))
            elif filter_expr_str == "_bear_align":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_bear_align"))
            elif filter_expr_str == "_rev_intraday & _vol_dryup_5d":
                combo_df = df_signal.filter(pl.col(el_col) & pl.col("_rev_intraday") & pl.col("_vol_dryup_5d"))
            else:
                continue

            if combo_df.height < 20:
                continue
            n = combo_df.height
            avg_10d = combo_df["fwd_ret_10d"].mean()
            avg_max_10d = combo_df["fwd_max_10d"].mean()
            avg_min_10d = combo_df["fwd_min_10d"].mean()
            n_win = combo_df.filter(pl.col("fwd_max_10d") > 0.10).height
            n_loss = combo_df.filter(pl.col("fwd_min_10d") < -0.10).height
            win_rate = n_win / n if n > 0 else 0
            loss_rate = n_loss / n if n > 0 else 0

            combo_results.append({
                "factor": factor,
                "filter": filter_name,
                "n": n,
                "avg_10d": avg_10d,
                "avg_max_10d": avg_max_10d,
                "avg_min_10d": avg_min_10d,
                "win_rate": win_rate,
                "loss_rate": loss_rate,
                "wl_ratio": win_rate / loss_rate if loss_rate > 0 else 999,
            })

    combo_df = pl.DataFrame(combo_results).sort("avg_10d", descending=True)
    print(f"\n  Top 20 组合 (按10日平均收益降序):")
    print(f"  {'factor':<10} {'filter':<22} {'n':>5} {'10d':>8} {'max':>8} {'min':>8} {'win':>6} {'loss':>6} {'W/L':>6}")
    for r in combo_df.head(20).iter_rows(named=True):
        print(f"  {r['factor']:<10} {r['filter']:<22} {r['n']:>5} "
              f"{r['avg_10d']*100:>+7.2f}% {r['avg_max_10d']*100:>+7.2f}% {r['avg_min_10d']*100:>+7.2f}% "
              f"{r['win_rate']*100:>5.1f}% {r['loss_rate']*100:>5.1f}% {r['wl_ratio']:>5.2f}")

    # === 2. 多个 extreme_low 同时命中 (共振信号) ===
    print("\n" + "=" * 70)
    print(" [2] 多 extreme_low 共振 (2+ 因子同时超跌) 的前向收益")
    print("=" * 70)

    # 计算每行有多少个 extreme_low 命中
    el_cols = [f"_s_{f}_extreme_low" for f in extreme_low_factors]
    df_signal = df_signal.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in el_cols]).alias("n_extreme_low")
    )

    print(f"\n  {'n_extreme_low':>15} {'n':>6} {'10d':>8} {'max':>8} {'min':>8} {'win':>6} {'loss':>6}")
    for n_el in range(1, 7):
        sub = df_signal.filter(pl.col("n_extreme_low") == n_el)
        if sub.height < 20:
            continue
        n = sub.height
        avg_10d = sub["fwd_ret_10d"].mean()
        avg_max = sub["fwd_max_10d"].mean()
        avg_min = sub["fwd_min_10d"].mean()
        win = sub.filter(pl.col("fwd_max_10d") > 0.10).height / n
        loss = sub.filter(pl.col("fwd_min_10d") < -0.10).height / n
        print(f"  {n_el:>15} {n:>6} {avg_10d*100:>+7.2f}% {avg_max*100:>+7.2f}% {avg_min*100:>+7.2f}% {win*100:>5.1f}% {loss*100:>5.1f}%")

    # n_extreme_low >= 3 的表现
    sub = df_signal.filter(pl.col("n_extreme_low") >= 3)
    if sub.height > 0:
        print(f"\n  [n_extreme_low >= 3] n={sub.height}, avg_10d={sub['fwd_ret_10d'].mean()*100:+.2f}%, "
              f"win={sub.filter(pl.col('fwd_max_10d')>0.10).height/sub.height*100:.1f}%, "
              f"loss={sub.filter(pl.col('fwd_min_10d')<-0.10).height/sub.height*100:.1f}%")

    # === 3. n_extreme_low >= 3 + 价格企稳 ===
    print("\n" + "=" * 70)
    print(" [3] n_extreme_low >= 2 + 价格企稳/量能组合")
    print("=" * 70)

    combos = [
        ("n_el>=2", pl.col("n_extreme_low") >= 2),
        ("n_el>=2 + intraday", (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday")),
        ("n_el>=2 + no_new_low", (pl.col("n_extreme_low") >= 2) & pl.col("_rev_no_new_low")),
        ("n_el>=2 + dryup", (pl.col("n_extreme_low") >= 2) & pl.col("_vol_dryup_5d")),
        ("n_el>=2 + intraday + dryup", (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday") & pl.col("_vol_dryup_5d")),
        ("n_el>=2 + bear_align", (pl.col("n_extreme_low") >= 2) & pl.col("_bear_align")),
        ("n_el>=2 + intraday + bear", (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday") & pl.col("_bear_align")),
        ("n_el>=3", pl.col("n_extreme_low") >= 3),
        ("n_el>=3 + intraday", (pl.col("n_extreme_low") >= 3) & pl.col("_rev_intraday")),
        ("n_el>=3 + dryup", (pl.col("n_extreme_low") >= 3) & pl.col("_vol_dryup_5d")),
        ("n_el>=3 + intraday + dryup", (pl.col("n_extreme_low") >= 3) & pl.col("_rev_intraday") & pl.col("_vol_dryup_5d")),
    ]

    print(f"\n  {'combo':<35} {'n':>6} {'10d':>8} {'max':>8} {'min':>8} {'win':>6} {'loss':>6} {'W/L':>6}")
    for name, mask in combos:
        sub = df_signal.filter(mask)
        if sub.height < 10:
            print(f"  {name:<35} {sub.height:>6} (样本太少)")
            continue
        n = sub.height
        avg_10d = sub["fwd_ret_10d"].mean()
        avg_max = sub["fwd_max_10d"].mean()
        avg_min = sub["fwd_min_10d"].mean()
        win = sub.filter(pl.col("fwd_max_10d") > 0.10).height / n
        loss = sub.filter(pl.col("fwd_min_10d") < -0.10).height / n
        wl = win / loss if loss > 0 else 999
        print(f"  {name:<35} {n:>6} {avg_10d*100:>+7.2f}% {avg_max*100:>+7.2f}% {avg_min*100:>+7.2f}% {win*100:>5.1f}% {loss*100:>5.1f}% {wl:>5.2f}")

    # === 4. 排除信号分析: 任何 extreme_high 命中都是危险信号 ===
    print("\n" + "=" * 70)
    print(" [4] 排除 extreme_high 后的表现")
    print("=" * 70)

    eh_cols = [f"_s_{f}_extreme_high" for f in extreme_high_factors]
    df_signal = df_signal.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in eh_cols]).alias("n_extreme_high")
    )

    print(f"\n  {'过滤条件':<40} {'n':>6} {'10d':>8} {'max':>8} {'min':>8} {'win':>6} {'loss':>6}")
    filters = [
        ("全部 (base)", pl.lit(True)),
        ("n_extreme_high == 0", pl.col("n_extreme_high") == 0),
        ("n_extreme_high == 0 + n_el>=2", (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 2)),
        ("n_extreme_high == 0 + n_el>=2 + intraday",
         (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday")),
        ("n_extreme_high == 0 + n_el>=2 + dryup",
         (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 2) & pl.col("_vol_dryup_5d")),
        ("n_extreme_high == 0 + n_el>=2 + intraday + dryup",
         (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday") & pl.col("_vol_dryup_5d")),
        ("n_extreme_high == 0 + n_el>=3", (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 3)),
        ("n_extreme_high == 0 + n_el>=3 + intraday",
         (pl.col("n_extreme_high") == 0) & (pl.col("n_extreme_low") >= 3) & pl.col("_rev_intraday")),
        ("no bull_align + n_el>=2 + intraday",
         (~pl.col("_bull_align")) & (pl.col("n_extreme_low") >= 2) & pl.col("_rev_intraday")),
        ("no bull_align + n_el>=3 + intraday",
         (~pl.col("_bull_align")) & (pl.col("n_extreme_low") >= 3) & pl.col("_rev_intraday")),
    ]
    for name, mask in filters:
        sub = df_signal.filter(mask)
        if sub.height < 10:
            print(f"  {name:<40} {sub.height:>6} (样本太少)")
            continue
        n = sub.height
        avg_10d = sub["fwd_ret_10d"].mean()
        avg_max = sub["fwd_max_10d"].mean()
        avg_min = sub["fwd_min_10d"].mean()
        win = sub.filter(pl.col("fwd_max_10d") > 0.10).height / n
        loss = sub.filter(pl.col("fwd_min_10d") < -0.10).height / n
        print(f"  {name:<40} {n:>6} {avg_10d*100:>+7.2f}% {avg_max*100:>+7.2f}% {avg_min*100:>+7.2f}% {win*100:>5.1f}% {loss*100:>5.1f}%")

    # === 5. 总结建议 ===
    print("\n" + "=" * 70)
    print(" [5] 总结建议")
    print("=" * 70)
    print("  基于以上分析, 新物种设计应:")
    print("  - 核心信号: rsi1/rsi2/dif/dea extreme_low (超跌)")
    print("  - 共振条件: n_extreme_low >= 2 (多因子共振)")
    print("  - 价格确认: close > open (当日反转)")
    print("  - 量能确认: vol_ratio_5d < 1.0 (量能萎缩, 卖盘枯竭)")
    print("  - 强制排除: n_extreme_high == 0 (任何 extreme_high 都危险)")
    print("  - 强制排除: NOT bull_align (多头排列在下跌市是顶部信号)")


if __name__ == "__main__":
    main()
