"""V4 物种设计 - 跨日跨期验证 + 大跌率优化

核心发现 (来自 03_v4_threshold_analysis.py):
  单日 precision 提升有限 (5.5% baseline → 8.5% best)
  但大跌率 (n_dn/n_total) 显著降低:
    - 全市场大跌率 44.0%
    - rp_60d<=-0.10 + rp_5d>=0.02 + cci_tup 大跌率仅 9.8%

V4 新策略:
  1. 不要追求高 precision (在差市况里不可能)
  2. 强力过滤掉大跌股 (大跌率 < 15%)
  3. 再通过评分选最有可能上涨的股票

任务:
  1. 扫描 7-6 ~ 7-17 每个交易日的未来5日表现, 验证特征稳定性
  2. 扩展到 2022-2026 其他下跌期, 验证跨期普适性
  3. 扩展组合过滤, 找出大跌率最低且 precision 最高的组合
  4. 加入连续N日趋势特征, 看是否提升区分度
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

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
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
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
        # 量能特征
        pl.col("volume").rolling_mean(5).over("symbol").alias("_vol_ma5"),
        pl.col("volume").rolling_mean(20).over("symbol").alias("_vol_ma20"),
        # 距离20日高/低点
        pl.col("close").rolling_max(20).over("symbol").alias("_high_20"),
        pl.col("close").rolling_min(20).over("symbol").alias("_low_20"),
    ])
    df = df.with_columns([
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align"),
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align"),
        # 量比 (短期/长期)
        (pl.col("_vol_ma5") / pl.col("_vol_ma20") - 1.0).cast(pl.Float32).alias("_vol_ratio"),
        # 距离20日高/低点的位置 (0=最低, 1=最高)
        ((pl.col("close") - pl.col("_low_20")) / (pl.col("_high_20") - pl.col("_low_20") + 1e-9)).cast(pl.Float32).alias("_pos_20"),
    ])

    needed = ALL_FACTORS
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


def get_trading_dates(start, end):
    """从 raw daily 获取交易日列表"""
    files = _list_parquet_files(start, end, RAW_DAILY_DIR)
    if not files:
        return []
    df = pl.read_parquet(files, columns=["date"])
    dates = df["date"].unique().sort().to_list()
    return [d for d in dates if start <= d <= end]


def get_future_returns(raw_df, target_date, holding_days=10):
    """计算 target_date 后 holding_days 内的最大涨幅/最大跌幅/最后涨幅"""
    end_date = target_date + timedelta(days=holding_days * 2)
    future = raw_df.filter((pl.col("date") > target_date) & (pl.col("date") <= end_date))
    if future.is_empty():
        return None
    # 每只股票取前 holding_days 天
    future = future.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)
    # 取 target_date 当日 close
    target_close = raw_df.filter(pl.col("date") == target_date).select(["symbol", "close"]).rename({"close": "pick_close"})
    joined = future.join(target_close, on="symbol", how="inner")
    if joined.is_empty():
        return None
    # 先计算每行的 max_ret/min_ret/last_ret, 再聚合
    joined = joined.with_columns([
        (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max_ret"),
        (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min_ret"),
        (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last_ret"),
    ])
    stats = joined.group_by("symbol").agg([
        pl.col("row_max_ret").max().alias("max_ret"),
        pl.col("row_min_ret").min().alias("min_ret"),
        pl.col("row_last_ret").last().alias("last_ret"),
        pl.col("date").count().alias("n_days"),
    ]).filter(pl.col("n_days") >= holding_days // 2)
    return stats.select(["symbol", "max_ret", "min_ret", "last_ret"])


def evaluate_combo_on_date(df_target, label_stats, name, filter_expr):
    """评估单日组合过滤的表现"""
    filtered = df_target.filter(filter_expr)
    n_total = len(filtered)
    if n_total == 0 or label_stats is None:
        return None
    joined = filtered.join(label_stats, on="symbol", how="inner")
    if joined.is_empty():
        return None
    n_total = len(joined)
    n_up = joined.filter(pl.col("last_ret") > 0.05).height
    n_dn = joined.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = joined.filter(pl.col("min_ret") < -0.15).height
    avg_last = joined["last_ret"].mean()
    avg_min = joined["min_ret"].mean()
    return {
        "name": name,
        "n_total": n_total,
        "n_up": n_up,
        "n_dn": n_dn,
        "n_big_dn": n_big_dn,
        "precision": n_up / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "dn_rate": n_dn / n_total if n_total > 0 else 0,
        "avg_last": avg_last,
        "avg_min": avg_min,
    }


def main():
    print("=" * 80)
    print(" V4 跨日跨期验证 + 大跌率优化")
    print("=" * 80)

    # ========== 第一部分: 7月每日验证 ==========
    print(f"\n{'='*100}")
    print(f"第一部分: 7月每日验证 (7-1 ~ 7-17, holding_days=10)")
    print(f"{'='*100}")

    july_dates = get_trading_dates(date(2026, 7, 1), date(2026, 7, 17))
    print(f"  7月交易日: {july_dates}")

    # 加载7月数据 + 预热期
    print(f"\n  加载 CS 因子 + OHLCV (2026-01 ~ 2026-07)...")
    df = load_cs_and_ohlcv(date(2026, 7, 1), date(2026, 7, 17), warmup_days=200)
    df = add_features(df)
    print(f"  数据: {len(df):,} 行")

    # 加载未来收益数据 (用于评估)
    raw_future = pl.read_parquet(
        _list_parquet_files(date(2026, 7, 1), date(2026, 8, 15), RAW_DAILY_DIR),
        columns=["symbol", "date", "high", "low", "close"]
    )

    # 定义要测试的组合
    combos = [
        # 基础
        ("baseline (全部)", pl.lit(True)),
        # V3 当前
        ("V3: bear_align + ~bull + n_eh==0 + rp_5d>=-8%",
         pl.col("_bear_align") & (~pl.col("_bull_align"))
         & (pl.col("_eh_rsi1") + pl.col("_eh_rsi2") + pl.col("_eh_macd") + pl.col("_eh_cci")
            + pl.col("_eh_dif") + pl.col("_eh_dea") + pl.col("_eh_k") + pl.col("_eh_d") + pl.col("_eh_j") == 0)
         & (pl.col("_rp_5d") >= -0.08)),
        # V4 候选1: 超跌+反弹
        ("V4-a: rp_60d<=-0.10 + rp_5d>=0.02",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)),
        # V4 候选2: + cci_tup
        ("V4-b: V4-a + cci_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_cci")),
        # V4 候选3: + k_tup
        ("V4-c: V4-a + k_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_tup_k")),
        # V4 候选4: + lb_el
        ("V4-d: V4-a + lb_el",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_el_lb")),
        # V4 候选5: 多因子tup
        ("V4-e: V4-a + cci_tup + k_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & pl.col("_tup_cci") & pl.col("_tup_k")),
        # V4 候选6: 更严格反弹
        ("V4-f: rp_60d<=-0.10 + rp_5d>=0.05",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.05)),
        # V4 候选7: 超跌反弹 + 量能放大
        ("V4-g: V4-a + vol_ratio>=0.2",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & (pl.col("_vol_ratio") >= 0.2)),
        # V4 候选8: 超跌反弹 + 不在20日低点附近 (距低点5%以上)
        ("V4-h: V4-a + pos_20>=0.1",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & (pl.col("_pos_20") >= 0.1)),
        # V4 候选9: bear_align + 反弹
        ("V4-i: bear_align + rp_60d<=-0.05 + rp_5d>=0.02",
         pl.col("_bear_align") & (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0.02)),
        # V4 候选10: rp_60d<=-0.10 + rp_5d>=0.02 + ~bull + lb_el + cci_tup
        ("V4-j: V4-a + ~bull + lb_el + cci_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & (~pl.col("_bull_align")) & pl.col("_el_lb") & pl.col("_tup_cci")),
    ]

    # 每个日期, 每个组合都评估
    print(f"\n  {'date':<12} {'combo':<55} {'n':>5} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
    print(f"  {'-'*12} {'-'*55} {'-'*5} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

    # 汇总每个组合跨日表现
    combo_summary = defaultdict(lambda: {"n_total": 0, "n_up": 0, "n_dn": 0, "n_big_dn": 0,
                                          "sum_last": 0.0, "sum_min": 0.0, "n_dates_with_data": 0})

    for target_dt in july_dates:
        df_target = df.filter(pl.col("date") == target_dt)
        # 获取未来收益
        label_stats = get_future_returns(raw_future, target_dt, holding_days=10)
        if label_stats is None or label_stats.is_empty():
            print(f"  {str(target_dt):<12} 无未来数据")
            continue

        for name, expr in combos:
            r = evaluate_combo_on_date(df_target, label_stats, name, expr)
            if r is None:
                continue
            # 只在数据充足时输出
            if r["n_total"] >= 5:
                print(f"  {str(target_dt):<12} {name:<55} {r['n_total']:>5} {r['precision']:>9.1%} {r['dn_rate']:>8.1%} {r['big_dn_rate']:>7.1%} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%}")

            # 汇总
            s = combo_summary[name]
            s["n_total"] += r["n_total"]
            s["n_up"] += r["n_up"]
            s["n_dn"] += r["n_dn"]
            s["n_big_dn"] += r["n_big_dn"]
            s["sum_last"] += r["avg_last"] * r["n_total"]
            s["sum_min"] += r["avg_min"] * r["n_total"]
            s["n_dates_with_data"] += 1

    # 汇总输出
    print(f"\n  {'='*120}")
    print(f"  跨日汇总 (7月每日平均)")
    print(f"  {'='*120}")
    print(f"  {'combo':<55} {'n_days':>7} {'n_total':>8} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
    print(f"  {'-'*55} {'-'*7} {'-'*8} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

    for name, _ in combos:
        s = combo_summary[name]
        if s["n_total"] == 0:
            continue
        precision = s["n_up"] / s["n_total"]
        dn_rate = s["n_dn"] / s["n_total"]
        big_dn_rate = s["n_big_dn"] / s["n_total"]
        avg_last = s["sum_last"] / s["n_total"]
        avg_min = s["sum_min"] / s["n_total"]
        print(f"  {name:<55} {s['n_dates_with_data']:>7} {s['n_total']:>8} {precision:>9.1%} {dn_rate:>8.1%} {big_dn_rate:>7.1%} {avg_last:>+9.2%} {avg_min:>+9.2%}")


if __name__ == "__main__":
    main()
