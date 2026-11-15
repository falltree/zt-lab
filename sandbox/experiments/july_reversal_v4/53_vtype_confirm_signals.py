"""53号: 相对形态候选池上 47号确认信号 分regime有效性研究

候选池 (市场自适应): pre_ret_5d <= 个股自身120日p25 AND daily_ret > 0
   (即"连续下跌后当日反弹"的相对形态, 任何 regime 日均136~442只, 见52号)

研究问题:
  1. 相对池本身 T+5d 收益 (分 regime) — 确认任何市场都有正收益潜力
  2. 47号真假反弹区分状态信号在相对池上的 IC (分 regime 一致性)
  3. 真反弹确认状态组合的候选数 + 收益 (分 regime) — 能否筛出 top20 级且收益为正

数据: 2022-01-01 ~ 2026-08-25, 日线CS 33因子 + raw close/volume
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "53_vtype_confirm_signals.txt"

START = date(2022, 1, 1)
END = date(2026, 8, 25)
WARMUP_DAYS = 400

ALL_DAILY_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282
ROLL_WINDOW_D = 120

# 47号发现: 真反弹偏向状态 (extreme_low/extreme_high) 与 假反弹偏向状态 (trend_dn/偏高)
TRUE_STATES = [  # (factor, state) → 真反弹占比更高
    ("dif", "extreme_low"), ("dea", "extreme_low"), ("rsi3", "extreme_low"),
    ("adtm", "extreme_low"), ("lb", "extreme_low"), ("mb", "extreme_low"),
    ("rsi2", "extreme_low"), ("mdi", "extreme_high"), ("adx", "extreme_high"),
    ("band_width", "extreme_high"), ("jsd", "extreme_high"), ("jzd", "trend_up"),
]
FAKE_STATES = [  # (factor, state) → 假反弹占比更高 (排除)
    ("sd", "trend_dn"), ("adx", "trend_dn"), ("dif", "trend_dn"), ("mdi", "trend_dn"),
    ("rsi3", "trend_up"), ("d", "trend_dn"), ("bb", "extreme_high"),
]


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
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_DAILY_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= END))
    raw_files = list_parquet_files(warmup_start, END, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= END))
    df = cs.join(raw, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"data: {len(df):,} 行, {df['symbol'].n_unique()} 股票")
    return df


def compute_regime(df):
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
    daily = daily.with_columns(regime.alias("regime"))
    return daily.select(["date", "regime"])


def add_pool_and_states(df):
    """计算相对池 + 关键状态列"""
    df = df.with_columns([
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
        ((pl.col("close") / pl.col("close").shift(20).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_20d"),
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
    ])
    # 相对超跌: 5日收益 <= 自身120日p25
    df = df.with_columns(
        pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=ROLL_WINDOW_D).over("symbol").cast(pl.Float32).alias("q25_pre5")
    )
    df = df.with_columns(
        (pl.col("pre_ret_5d") <= pl.col("q25_pre5")).alias("f_rel"),
        (pl.col("daily_ret") > 0).alias("f_up"),
        (pl.col("pre_ret_5d") <= -0.05).alias("f_abs5"),
        (pl.col("daily_ret") > 0.03).alias("f_absup"),
        (pl.col("pre_ret_20d") <= -0.10).alias("f_abs20"),
    )
    # rolling 分位阈值 (状态所需)
    for f in ALL_DAILY_FACTORS:
        c = pl.col(f)
        rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{f}"),
        ])
    # 状态列
    def state_expr(f, state):
        val = pl.col(f)
        if state == "extreme_low":
            return (val <= pl.col(f"_p10_{f}")) & pl.col(f"_p10_{f}").is_not_null() & val.is_not_null()
        if state == "extreme_high":
            return (val >= pl.col(f"_p90_{f}")) & pl.col(f"_p90_{f}").is_not_null() & val.is_not_null()
        if state == "trend_up":
            return (pl.col(f"_delta_{f}") > 0) & pl.col(f"_delta_{f}").is_not_null()
        if state == "trend_dn":
            return (pl.col(f"_delta_{f}") < 0) & pl.col(f"_delta_{f}").is_not_null()
        raise ValueError(state)

    true_expr = {}
    for f, s in TRUE_STATES:
        df = df.with_columns(state_expr(f, s).alias(f"st_true_{f}_{s}"))
    for f, s in FAKE_STATES:
        df = df.with_columns(state_expr(f, s).alias(f"st_fake_{f}_{s}"))
    return df


def main():
    df = load_data()
    regime_df = compute_regime(df)
    df = df.join(regime_df, on="date", how="left")
    df = add_pool_and_states(df)

    # forward return
    df = df.with_columns(pl.col("close").shift(-5).over("symbol").alias("close_t5"))
    df = df.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    df = df.filter(pl.col("close_t5").is_not_null() & pl.col("f_rel").is_not_null())
    df = df.filter(pl.col("date") >= START)

    with open(REPORT_PATH, "w") as f:
        f.write("===== 53 相对形态候选池 + 47号确认信号 分regime研究 =====\n")
        f.write(f"范围: {START} ~ {END}\n\n")

    # ---- 研究1: 相对池 分regime 收益 ----
    print("===== 研究1: 相对池 (超跌+反弹) 分regime收益 =====")
    pool = df.filter(pl.col("f_rel") & pl.col("f_up"))
    p1 = pool.group_by("regime").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("mean_t5"),
        pl.col("fwd5").median().round(4).alias("med_t5"),
        (pl.col("fwd5") > 0).mean().round(4).alias("win"),
        (pl.col("fwd5") > 0.05).mean().round(4).alias("up5"),
        (pl.col("fwd5") < -0.05).mean().round(4).alias("dn5"),
    ]).sort("regime")
    with open(REPORT_PATH, "a") as f:
        f.write("===== 研究1: 相对池 分regime收益 =====\n" + str(p1) + "\n\n")
    print(p1)

    # 对比: 当前V7绝对池 (预过滤)
    print("\n===== 对比: 当前V7绝对池 分regime收益 =====")
    abs_pool = df.filter(pl.col("f_abs5") & pl.col("f_absup") & pl.col("f_abs20"))
    p1b = abs_pool.group_by("regime").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("mean_t5"),
        (pl.col("fwd5") > 0).mean().round(4).alias("win"),
    ]).sort("regime")
    with open(REPORT_PATH, "a") as f:
        f.write("===== 对比: 当前V7绝对池 分regime收益 =====\n" + str(p1b) + "\n\n")
    print(p1b)

    # ---- 研究2: 47号状态信号在相对池上的 IC (分regime) ----
    print("\n===== 研究2: 状态信号 IC (相对池上, 分regime) =====")
    sig_cols = [f"st_true_{f}_{s}" for f, s in TRUE_STATES] + [f"st_fake_{f}_{s}" for f, s in FAKE_STATES]
    ic_rows = []
    for col in sig_cols:
        for reg in pool["regime"].unique().sort():
            sub = pool.filter(pl.col("regime") == reg, pl.col(col).is_not_null())
            if sub.height < 100:
                continue
            n_hit = sub.filter(pl.col(col)).height
            if n_hit < 50:
                continue
            # IC = corr(binary_signal, fwd5)
            ic = sub.select(pl.corr(pl.col(col).cast(pl.Float32), pl.col("fwd5"))).item()
            # 命中组收益
            hit_mean = sub.filter(pl.col(col)).select(pl.col("fwd5").mean()).item()
            not_mean = sub.filter(~pl.col(col)).select(pl.col("fwd5").mean()).item()
            hit_mean = hit_mean if hit_mean is not None else float("nan")
            not_mean = not_mean if not_mean is not None else float("nan")
            ic_rows.append((col, reg, n_hit, round(ic, 4), round(hit_mean, 4), round(not_mean, 4)))
    ic_df = pl.DataFrame(ic_rows, schema=["signal", "regime", "n_hit", "ic", "hit_t5", "not_t5"], orient="row")
    # 按 (signal, 全regime平均IC) 排序
    with open(REPORT_PATH, "a") as f:
        f.write("===== 研究2: 状态信号IC (相对池上分regime) =====\n" + str(ic_df) + "\n\n")
    # 只打印 IC 平均 |abs| 最高的信号
    agg = ic_df.group_by("signal").agg([
        pl.col("ic").mean().alias("ic_avg"),
        pl.col("n_hit").sum().alias("n_total"),
        pl.len().alias("n_reg"),
    ]).sort("ic_avg", descending=True)
    print(agg)

    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
