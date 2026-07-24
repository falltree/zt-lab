"""V4 物种设计 - 阈值分析与信号组合验证

核心发现 (来自 02_factor_discrimination.py):
  逆势上涨股 vs 大跌股的核心差异:
    rp_60d:  up=-9.33%  dn=+22.67%  (上涨股前期超跌, 大跌股前期涨多)
    rp_20d:  up=-4.92%  dn=+2.25%   (上涨股近期回调, 大跌股近期小涨)
    rp_5d:   up=+4.11%  dn=+0.89%   (上涨股已开始反弹!)

  V3 错误: 只过滤 rp_5d>=-8% (不暴跌), 但真正需要 rp_5d>0 (开始反弹)

任务:
  1. 分析 rp_5d / rp_20d / rp_60d 不同阈值的区分性
  2. 验证 V4 硬过滤组合的 precision/recall
  3. 设计 V4 评分公式
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_cs_and_ohlcv(start_date, end_date, warmup_days=200):
    warmup_start = start_date - timedelta(days=warmup_days)
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    return df


def add_features(df):
    exprs = []
    for factor in ALL_FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{factor}"),
        ])
    df = df.with_columns(exprs)

    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])
    df = df.with_columns(
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align")
    )
    df = df.with_columns(
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align")
    )

    # 因子状态 (只计算需要的)
    needed = ["lb", "mb", "ub", "dif", "k", "macd", "d", "cci", "j", "qd", "sd", "zd", "dea", "bb"]
    for factor in needed:
        val = pl.col(f"d_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        p90 = pl.col(f"_p90_{factor}")
        delta = pl.col(f"_delta_{factor}")
        not_null = val.is_not_null()
        df = df.with_columns([
            ((val <= p10) & not_null & p10.is_not_null()).alias(f"_el_{factor}"),
            ((val >= p90) & not_null & p90.is_not_null()).alias(f"_eh_{factor}"),
            ((delta > 0) & delta.is_not_null()).alias(f"_tup_{factor}"),
            ((delta < 0) & delta.is_not_null()).alias(f"_tdn_{factor}"),
        ])
    return df


def main():
    print("=" * 80)
    print(" V4 物种设计 - 阈值分析与信号组合验证")
    print("=" * 80)

    # 加载标签
    up_stocks = pl.read_parquet(str(OUTPUT_DIR / "up_stocks_0706_0717.parquet"))
    down_stocks = pl.read_parquet(str(OUTPUT_DIR / "down_stocks_0706_0717.parquet"))
    up_symbols = set(up_stocks["symbol"].to_list())
    down_symbols = set(down_stocks["symbol"].to_list())
    print(f"\n  逆势上涨股: {len(up_symbols)}, 大幅下跌股: {len(down_symbols)}")

    # 加载 7-6 数据
    target_date = date(2026, 7, 6)
    print(f"\n  加载 CS 因子 + OHLCV (target={target_date})...")
    df = load_cs_and_ohlcv(target_date, target_date, warmup_days=200)
    df = add_features(df)
    df_target = df.filter(pl.col("date") == target_date)

    # 添加标签
    df_target = df_target.with_columns(
        pl.when(pl.col("symbol").is_in(list(up_symbols))).then(pl.lit("up"))
        .when(pl.col("symbol").is_in(list(down_symbols))).then(pl.lit("down"))
        .otherwise(pl.lit("flat")).alias("label")
    )
    n_up = df_target.filter(pl.col("label") == "up").height
    n_down = df_target.filter(pl.col("label") == "down").height
    n_flat = df_target.filter(pl.col("label") == "flat").height
    print(f"  标签分布: up={n_up}, down={n_down}, flat={n_flat}")

    # === 1. 单一阈值分析 ===
    print(f"\n  {'='*100}")
    print(f"  1. 单一阈值分析 (precision = 选中的上涨股/总选中, recall = 选中的上涨股/所有上涨股)")
    print(f"  {'='*100}")

    def eval_filter(name, filter_expr):
        filtered = df_target.filter(filter_expr)
        n_total = len(filtered)
        if n_total == 0:
            return None
        n_up_in = filtered.filter(pl.col("label") == "up").height
        n_dn_in = filtered.filter(pl.col("label") == "down").height
        precision = n_up_in / n_total
        recall_up = n_up_in / n_up if n_up > 0 else 0
        recall_dn = n_dn_in / n_down if n_down > 0 else 0
        return {
            "name": name, "n_total": n_total, "n_up": n_up_in, "n_dn": n_dn_in,
            "precision": precision, "recall_up": recall_up, "recall_dn": recall_dn,
        }

    print(f"\n  {'filter':<40} {'n_total':>8} {'n_up':>6} {'n_dn':>6} {'precision':>10} {'recall_up':>10} {'recall_dn':>10}")
    print(f"  {'-'*40} {'-'*8} {'-'*6} {'-'*6} {'-'*10} {'-'*10} {'-'*10}")

    # rp_5d 阈值
    print(f"\n  --- rp_5d 阈值 ---")
    for thr in [-0.05, -0.02, 0.0, 0.01, 0.02, 0.03, 0.05, 0.08]:
        r = eval_filter(f"rp_5d >= {thr}", pl.col("_rp_5d") >= thr)
        if r:
            print(f"  {r['name']:<40} {r['n_total']:>8} {r['n_up']:>6} {r['n_dn']:>6} {r['precision']:>9.1%} {r['recall_up']:>9.1%} {r['recall_dn']:>9.1%}")

    # rp_60d 阈值
    print(f"\n  --- rp_60d 阈值 (前期超跌) ---")
    for thr in [-0.30, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]:
        r = eval_filter(f"rp_60d <= {thr}", pl.col("_rp_60d") <= thr)
        if r:
            print(f"  {r['name']:<40} {r['n_total']:>8} {r['n_up']:>6} {r['n_dn']:>6} {r['precision']:>9.1%} {r['recall_up']:>9.1%} {r['recall_dn']:>9.1%}")

    # rp_20d 阈值
    print(f"\n  --- rp_20d 阈值 ---")
    for thr in [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10]:
        r = eval_filter(f"rp_20d <= {thr}", pl.col("_rp_20d") <= thr)
        if r:
            print(f"  {r['name']:<40} {r['n_total']:>8} {r['n_up']:>6} {r['n_dn']:>6} {r['precision']:>9.1%} {r['recall_up']:>9.1%} {r['recall_dn']:>9.1%}")

    # === 2. 组合过滤分析 ===
    print(f"\n  {'='*100}")
    print(f"  2. 组合过滤分析")
    print(f"  {'='*100}")
    print(f"\n  {'filter':<60} {'n_total':>8} {'n_up':>6} {'n_dn':>6} {'precision':>10} {'recall_up':>10} {'recall_dn':>10}")
    print(f"  {'-'*60} {'-'*8} {'-'*6} {'-'*6} {'-'*10} {'-'*10} {'-'*10}")

    combos = [
        # 价格趋势组合
        ("rp_60d<=-0.05 + rp_5d>=0", (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0)),
        ("rp_60d<=-0.05 + rp_5d>=0.02", (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0.02)),
        ("rp_60d<=-0.10 + rp_5d>=0", (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0)),
        ("rp_60d<=-0.10 + rp_5d>=0.02", (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)),
        ("rp_60d<=-0.10 + rp_5d>=0.03", (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.03)),
        # + bear_align
        ("bear_align + rp_60d<=-0.05 + rp_5d>=0",
         pl.col("_bear_align") & (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0)),
        ("bear_align + rp_60d<=-0.10 + rp_5d>=0.02",
         pl.col("_bear_align") & (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)),
        # + 排除 bull_align
        ("rp_60d<=-0.10 + rp_5d>=0.02 + ~bull",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & (~pl.col("_bull_align"))),
        # + boll extreme_low
        ("rp_60d<=-0.05 + rp_5d>=0 + lb_el",
         (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0) & pl.col("_el_lb")),
        ("rp_60d<=-0.10 + rp_5d>=0.02 + lb_el",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_el_lb")),
        # + macd trend_up
        ("rp_60d<=-0.10 + rp_5d>=0.02 + macd_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_macd")),
        # + dif trend_up
        ("rp_60d<=-0.10 + rp_5d>=0.02 + dif_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_dif")),
        # + k trend_up
        ("rp_60d<=-0.10 + rp_5d>=0.02 + k_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_k")),
        # + cci trend_up
        ("rp_60d<=-0.10 + rp_5d>=0.02 + cci_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_cci")),
        # + 排除 dif trend_dn
        ("rp_60d<=-0.10 + rp_5d>=0.02 + ~dif_tdn",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & (~pl.col("_tdn_dif"))),
        # + 排除 macd trend_dn
        ("rp_60d<=-0.10 + rp_5d>=0.02 + ~macd_tdn",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & (~pl.col("_tdn_macd"))),
        # 综合: 超跌 + 反弹 + 趋势向上 + 排除向下
        ("rp_60d<=-0.10 + rp_5d>=0.02 + ~dif_tdn + ~macd_tdn",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & (~pl.col("_tdn_dif")) & (~pl.col("_tdn_macd"))),
        ("rp_60d<=-0.10 + rp_5d>=0.02 + dif_tup + ~macd_tdn",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & pl.col("_tup_dif") & (~pl.col("_tdn_macd"))),
        # 最强组合
        ("rp_60d<=-0.10 + rp_5d>=0.02 + lb_el + ~dif_tdn",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & pl.col("_el_lb") & (~pl.col("_tdn_dif"))),
        ("rp_60d<=-0.10 + rp_5d>=0.02 + lb_el + dif_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & pl.col("_el_lb") & pl.col("_tup_dif")),
    ]

    best_combos = []
    for name, expr in combos:
        r = eval_filter(name, expr)
        if r:
            print(f"  {r['name']:<60} {r['n_total']:>8} {r['n_up']:>6} {r['n_dn']:>6} {r['precision']:>9.1%} {r['recall_up']:>9.1%} {r['recall_dn']:>9.1%}")
            best_combos.append(r)

    # === 3. 最优组合的评分公式验证 ===
    print(f"\n  {'='*100}")
    print(f"  3. V4 评分公式验证 (在最优硬过滤基础上)")
    print(f"  {'='*100}")

    # 选出 precision 最高的硬过滤
    best_combos_sorted = sorted(best_combos, key=lambda x: x["precision"], reverse=True)
    print(f"\n  Top 5 硬过滤 (按 precision 降序):")
    for r in best_combos_sorted[:5]:
        print(f"    {r['name']:<60} precision={r['precision']:.1%} recall_up={r['recall_up']:.1%} n={r['n_total']}")


if __name__ == "__main__":
    main()
