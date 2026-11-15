"""54号: 相对形态池 + 确认条件 网格测试 (分regime收益)

目标: 找到"任何 market regime 都正收益且候选充足"的 V型反弹定义。
  候选池保持相对 (市场自适应), 用确认条件筛出真反弹。

网格维度:
  超跌强度:  p25 / p20 (个股自身120日 pre_ret_5d 分位)
  反弹强度:  daily_ret > 0 / >0.01 / >0.02
  阳线确认:  close > open
  反弹持续:  prev_ret > 0 (昨日也上涨, 反弹已2天)
  超卖确认:  至少N个 extreme_low (dif/dea/rsi3/adtm/lb/mb/rsi2)
  空头确认:  mdi_extreme_high AND adx_extreme_high
  波动确认:  band_width_extreme_high
  趋势排除:  NOT (sd_trend_dn OR d_trend_dn)
  量能:      vol_ratio > 1.0 (放量反弹)

输出: 每个组合 分regime 的 n/mean_t5/win/up5/dn5
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "54_vtype_confirm_grid.txt"

START = date(2022, 1, 1)
END = date(2026, 8, 25)
WARMUP_DAYS = 400

FACTORS = ["mdi", "adx", "rsi3", "rsi2", "rsi1", "d", "sd", "dif", "dea", "adtm", "lb", "mb", "band_width"]
Z_P10 = -1.282
Z_P90 = 1.282
ROLL_WINDOW_D = 120

EXTREME_LOW_FACTORS = ["dif", "dea", "rsi3", "adtm", "lb", "mb", "rsi2"]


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


def load_data():
    warmup_start = START - timedelta(days=WARMUP_DAYS)
    cs_files = list_parquet_files(warmup_start, END, CS_DAILY_DIR)
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= END))
    raw_files = list_parquet_files(warmup_start, END, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "close", "volume"])
    raw = raw.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= END))
    df = cs.join(raw, on=["date", "symbol"], how="inner").sort(["symbol", "date"])
    print(f"data: {len(df):,} 行")
    return df


def main():
    df = load_data()

    # 市场 regime
    daily = df.group_by("date", maintain_order=True).agg(pl.col("close").median().alias("mc"))
    daily = daily.sort("date").with_columns(
        pl.col("mc").rolling_mean(20).alias("ma20"),
        pl.col("mc").rolling_mean(60).alias("ma60"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).alias("ret5"),
    )
    regime = (pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
              .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
              .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
              .otherwise(pl.lit("sideways")))
    daily = daily.with_columns(regime.alias("regime")).select(["date", "regime"])
    df = df.join(daily, on="date", how="left")

    # 特征
    df = df.with_columns([
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
        ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("ret_2d"),
        (pl.col("close") > pl.col("open")).alias("close_gt_open"),
        pl.col("volume").rolling_mean(5).over("symbol").cast(pl.Float32).alias("vol_ma5"),
    ])
    df = df.with_columns([
        pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=ROLL_WINDOW_D).over("symbol").cast(pl.Float32).alias("q25_pre5"),
        pl.col("pre_ret_5d").rolling_quantile(0.20, window_size=ROLL_WINDOW_D).over("symbol").cast(pl.Float32).alias("q20_pre5"),
    ])
    df = df.with_columns([
        (pl.col("daily_ret") / (-pl.col("pre_ret_5d")).clip(lower_bound=1e-6)).cast(pl.Float32).alias("rebound_ratio"),
        (pl.col("volume") / pl.col("vol_ma5")).cast(pl.Float32).alias("vol_ratio"),
    ])
    # 状态列
    for f in FACTORS:
        c = pl.col(f)
        rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{f}"),
        ])
    for f in FACTORS:
        df = df.with_columns([
            ((pl.col(f) <= pl.col(f"_p10_{f}")) & pl.col(f"_p10_{f}").is_not_null()).alias(f"_el_{f}"),
            ((pl.col(f) >= pl.col(f"_p90_{f}")) & pl.col(f"_p90_{f}").is_not_null()).alias(f"_eh_{f}"),
            ((pl.col(f"_delta_{f}") < 0) & pl.col(f"_delta_{f}").is_not_null()).alias(f"_tdn_{f}"),
        ])
    df = df.with_columns(
        pl.sum_horizontal([pl.col(f"_el_{f}").cast(pl.Int8) for f in EXTREME_LOW_FACTORS]).alias("n_extreme_low")
    )

    # forward return
    df = df.with_columns(pl.col("close").shift(-5).over("symbol").alias("close_t5"))
    df = df.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    df = df.filter(pl.col("close_t5").is_not_null() & pl.col("pre_ret_5d").is_not_null())
    df = df.filter(pl.col("date") >= START)

    # ===== 网格组合 =====
    combos = {
        "基础相对池(p25,dret>0)": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0),
        "A_阳线": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open"),
        "B_阳线+反弹2天": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0),
        "C_阳线+超卖≥2": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("n_extreme_low") >= 2),
        "D_阳线+空头极端": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & pl.col("_eh_mdi") & pl.col("_eh_adx"),
        "E_阳线+排除下跌趋势": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & ~(pl.col("_tdn_sd") | pl.col("_tdn_d")),
        "F_阳线+放量": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("vol_ratio") > 1.0),
        "G_阳线+超卖≥2+空头极端": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("n_extreme_low") >= 2) & pl.col("_eh_mdi"),
        "H_阳线+反弹2天+超卖≥2": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0) & (pl.col("n_extreme_low") >= 2),
        "I_紧相对(p20)+阳线": (pl.col("pre_ret_5d") <= pl.col("q20_pre5")) & (pl.col("daily_ret") > 0.01) & pl.col("close_gt_open"),
        "J_紧相对+超卖≥2+空头极端": (pl.col("pre_ret_5d") <= pl.col("q20_pre5")) & (pl.col("daily_ret") > 0.01) & pl.col("close_gt_open") & (pl.col("n_extreme_low") >= 2) & pl.col("_eh_mdi"),
        "K_阳线+超卖≥3": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("n_extreme_low") >= 3),
    }

    with open(REPORT_PATH, "w") as f:
        f.write("===== 54 相对池+确认条件 网格 (分regime) =====\n")
        f.write(f"范围: {START} ~ {END}\n\n")

    for name, mask in combos.items():
        sub = df.filter(mask)
        g = sub.group_by("regime").agg([
            pl.len().alias("n"),
            pl.col("fwd5").mean().round(4).alias("mean_t5"),
            (pl.col("fwd5") > 0).mean().round(4).alias("win"),
            (pl.col("fwd5") > 0.05).mean().round(4).alias("up5"),
            (pl.col("fwd5") < -0.05).mean().round(4).alias("dn5"),
        ]).sort("regime")
        line = f"\n--- {name} (总样本 {sub.height}) ---\n{g}\n"
        print(line)
        with open(REPORT_PATH, "a") as f:
            f.write(line)

    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
