"""52号: V型反转 相对形态 vs 绝对形态 候选覆盖研究

目标: 验证用户假设 "无论什么市场形态都存在 V 型反弹股票"。
  当前 V7 用绝对阈值 (pre_ret_5d<=-5% & daily_ret>3% & pre_ret_20d<=-10%) 定义基础形态,
  导致强势市场 (8月中旬后) 无候选。本脚本用个股相对分位定义"超跌+反弹", 验证任何
  market regime 下都有足够候选。

形态定义:
  A) 绝对形态 (当前V7): pre_ret_5d<=-5% AND daily_ret>3% AND pre_ret_20d<=-10%
  B) 相对超跌:         pre_ret_5d <= 个股自身120日p25 (处于自身历史低位)
  C) 相对超跌+反弹:    B AND daily_ret > 0 (当日止跌反弹)
  D) 相对超跌+相对反弹: B AND daily_ret > 当日全市场daily_ret中位数
  E) 相对超跌+反弹+确认: C AND close > ma5 (收盘站上5日线, 反弹确认)

输出: 分 regime (bull/bear/sideways/panic) 的日均候选数 + 2026年8月每日明细
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "52_vtype_adaptive_pool.txt"

START = date(2018, 1, 1)
END = date(2026, 8, 25)


def list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_raw():
    files = list_parquet_files(START, END, RAW_DAILY_DIR)
    raw = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= START) & (pl.col("date") <= END))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    print(f"raw: {len(raw):,} 行, {raw['symbol'].n_unique()} 股票, {raw['date'].n_unique()} 天")
    return raw


def compute_market_regime(raw):
    """每日全市场 close 中位数 → MA20/MA60 + 5日收益 → regime"""
    daily = raw.group_by("date", maintain_order=True).agg(pl.col("close").median().alias("mc"))
    daily = daily.sort("date").with_columns(
        pl.col("mc").rolling_mean(20).alias("ma20"),
        pl.col("mc").rolling_mean(60).alias("ma60"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).alias("ret5"),
    )
    regime = (pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
              .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
              .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
              .otherwise(pl.lit("sideways")))
    daily = daily.with_columns(regime.alias("regime"))
    # 全市场每日 daily_ret 中位数 (用于相对反弹)
    dr = raw.with_columns((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("dr"))
    dr_daily = dr.group_by("date").agg(pl.col("dr").median().alias("mkt_dr"))
    daily = daily.join(dr_daily, on="date")
    return daily


def add_features(raw):
    df = raw.sort(["symbol", "date"]).with_columns([
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_20d"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
        pl.col("close").rolling_mean(5).over("symbol").cast(pl.Float32).alias("ma5"),
        # 个股自身 120 日 p25 (相对超跌阈值)
        pl.col("close").rolling_quantile(0.25, window_size=120).over("symbol").cast(pl.Float32).alias("q25"),
    ])
    return df


def main():
    raw = load_raw()
    regime_df = compute_market_regime(raw)
    df = add_features(raw)

    # 相对超跌: pre_ret_5d <= (close/q25_prev5 - 1)?  简化: 用 close <= q25 作为"价格处于自身低位"
    # 更直接: 5日跌幅处于自身 120 日分布低位 → 用 rolling_quantile 于 pre_ret_5d
    df = df.with_columns(
        pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=120).over("symbol").cast(pl.Float32).alias("q25_pre5")
    )
    df = df.join(regime_df.select(["date", "regime", "mkt_dr"]), on="date", how="left")
    df = df.filter(pl.col("pre_ret_5d").is_not_null() & pl.col("q25_pre5").is_not_null())

    # 形态定义 (分两步: 先基础形态, 再依赖形态的组合)
    df = df.with_columns([
        # A 绝对形态 (当前 V7)
        ((pl.col("pre_ret_5d") <= -0.05) & (pl.col("daily_ret") > 0.03) & (pl.col("pre_ret_20d") <= -0.10)).alias("f_abs"),
        # B 相对超跌: 5日跌幅 <= 自身120日p25
        (pl.col("pre_ret_5d") <= pl.col("q25_pre5")).alias("f_rel"),
    ])
    df = df.with_columns([
        # C 相对超跌 + 当日反弹 (daily_ret > 0)
        (pl.col("f_rel") & (pl.col("daily_ret") > 0)).alias("f_rel_up"),
        # D 相对超跌 + 相对反弹 (daily_ret > 市场中位数)
        (pl.col("f_rel") & (pl.col("daily_ret") > pl.col("mkt_dr"))).alias("f_rel_relup"),
        # E 相对超跌 + 反弹 + 站上5日线
        (pl.col("f_rel") & (pl.col("daily_ret") > 0) & (pl.col("close") > pl.col("ma5"))).alias("f_rel_confirm"),
    ])

    # 分 regime × 年 统计日均候选
    print("\n===== 分 regime 日均候选数 (2018-2026) =====")
    stats = df.group_by(["regime", pl.col("date").dt.year().alias("year")]).agg([
        pl.len().alias("n_total"),
        pl.col("f_abs").sum().alias("n_abs"),
        pl.col("f_rel").sum().alias("n_rel"),
        pl.col("f_rel_up").sum().alias("n_relup"),
        pl.col("f_rel_confirm").sum().alias("n_relconf"),
        pl.col("date").n_unique().alias("n_days"),
    ]).sort(["regime", "year"])
    stats = stats.with_columns([
        (pl.col("n_abs") / pl.col("n_days")).round(1).alias("d_abs"),
        (pl.col("n_rel") / pl.col("n_days")).round(1).alias("d_rel"),
        (pl.col("n_relup") / pl.col("n_days")).round(1).alias("d_relup"),
        (pl.col("n_relconf") / pl.col("n_days")).round(1).alias("d_relconf"),
    ])
    with open(REPORT_PATH, "w") as f:
        f.write("===== 52 分 regime 日均候选数 =====\n")
        f.write(str(stats.select(['regime','year','d_abs','d_rel','d_relup','d_relconf','n_days'])) + "\n")
    print(stats.select(["regime", "year", "d_abs", "d_rel", "d_relup", "d_relconf", "n_days"]))

    # 2026年8月每日明细
    print("\n===== 2026年8月 每日候选数 =====")
    aug = df.filter((pl.col("date") >= date(2026, 8, 1)) & (pl.col("date") <= date(2026, 8, 25)))
    daily = aug.group_by(["date", "regime"]).agg([
        pl.col("f_abs").sum().alias("n_abs"),
        pl.col("f_rel").sum().alias("n_rel"),
        pl.col("f_rel_up").sum().alias("n_relup"),
        pl.col("f_rel_confirm").sum().alias("n_relconf"),
    ]).sort("date")
    with open(REPORT_PATH, "a") as f:
        f.write("\n===== 2026年8月 每日候选数 =====\n")
        f.write(str(daily) + "\n")
    print(daily)

    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
