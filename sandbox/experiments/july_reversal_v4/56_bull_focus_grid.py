"""56号: bull市场聚焦 — 强势反弹收紧组合 top20 收益测试

目的: 用户选择"bull收紧为强势反弹"。bull市场下V型反弹选股收益为负 (-3.2%),
  需找到能转正的收紧组合。

54号网格已证明 (全体样本均值, 非top20):
  bull下最优组合: E_阳线+排除下跌趋势 (+0.33%, n=1046)
  但55号回测显示 v8 在bull top20 = -3.2% (评分排序选出错误股票)

本脚本测试: 在bull市场, 不同收紧组合 + 不同评分 下的每日 top20 收益。

组合 (bull强势层候选):
  B1: p25 + 阳线 + 排除下跌趋势 (54号E)
  B2: B1 + 反弹2天 (ret_2d>0)
  B3: p20 + 阳线 + 反弹2天 + 排除下跌趋势 (更紧相对)
  B4: B2 + 缩量 (vol_decline)
  B5: B2 + 超卖确认 (至少1个el: rsi3/rsi2/macd/mdi/sd/adx/cci)

评分:
  S1: V6 z-score (现有 final_score)
  S2: -pre_ret_5d + daily_ret (深度+强度)
  S3: S2 + 0.1 * n_el (加超卖确认)

输出: 每个 组合x评分 在 bull 市场的 top20 聚合 (n/mean_t5/win/up5/dn5/有候选天数)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from sandbox.experiments import vtype_species

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "56_bull_focus_grid.txt"

START = date(2022, 1, 1)
END = date(2026, 8, 25)

FORWARD_DAYS = 5
TOP_N = 20

# 超卖确认因子 (vtype DAILY_FACTORS 中可用)
EL_FACTORS = ["rsi3", "rsi2", "macd", "mdi", "sd", "adx", "cci"]


def list_raw_files(start, end):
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
    return files


def compute_regime_daily(raw):
    daily = raw.group_by("date", maintain_order=True).agg(pl.col("close").median().alias("mc")).sort("date")
    daily = daily.with_columns(
        pl.col("mc").rolling_mean(20).alias("ma20"),
        pl.col("mc").rolling_mean(60).alias("ma60"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).alias("ret5"),
    )
    regime = (pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
              .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
              .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
              .otherwise(pl.lit("sideways")))
    return daily.with_columns(regime.alias("regime")).select(["date", "regime"])


def main():
    # 扫描交易日 + regime
    cs_files = vtype_species._list_parquet_files(START, END, vtype_species.CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            for d in pl.read_parquet(f, columns=["date"])["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(d for d in all_dates if START <= d <= END)
    print(f"交易日: {len(all_dates)}  ({all_dates[0]} ~ {all_dates[-1]})")

    raw = pl.read_parquet(list_raw_files(START, END), columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= START) & (pl.col("date") <= END)).sort(["symbol", "date"])
    raw = raw.unique(subset=["symbol", "date"])
    raw = raw.with_columns(pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_t5"))
    fwd = raw.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    fwd = fwd.select(["date", "symbol", "fwd5"])
    regime_daily = compute_regime_daily(raw)
    del raw
    gc.collect()

    bull_dates = [d for d in all_dates if
                  regime_daily.filter(pl.col("date") == d)["regime"].to_list()[0] == "bull"]
    print(f"bull 交易日: {len(bull_dates)}  ({bull_dates[0]} ~ {bull_dates[-1]})")
    if not bull_dates:
        print("无 bull 日期")
        return
    bull_set = set(bull_dates)

    # 按月分块加载 (仅处理含 bull 日期的月份)
    month_to_dates = defaultdict(list)
    for d in all_dates:
        if d in bull_set:
            month_to_dates[(d.year, d.month)].append(d)

    # 组合定义函数
    def add_features(df):
        df = df.with_columns([
            ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
            ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
            ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("ret_2d"),
            (pl.col("close") > pl.col("open")).alias("close_gt_open"),
            (pl.col("d_vol") < pl.col("d_vol").shift(1).over("symbol")).alias("vol_decline"),
        ])
        df = df.with_columns([
            pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=vtype_species.ROLL_WINDOW_D).over("symbol")
            .cast(pl.Float32).alias("q25_pre5"),
            pl.col("pre_ret_5d").rolling_quantile(0.20, window_size=vtype_species.ROLL_WINDOW_D).over("symbol")
            .cast(pl.Float32).alias("q20_pre5"),
        ])
        # 排除下跌趋势 (sd/adx trend_dn)
        sd_tdn = pl.col("_d_delta_sd") < 0
        adx_tdn = pl.col("_d_delta_adx") < 0
        df = df.with_columns(
            (sd_tdn | adx_tdn).alias("trend_dn")
        )
        # 超卖确认计数
        n_el = pl.lit(0)
        for f in EL_FACTORS:
            col = f"d_{f}"
            p10 = f"_d_p10_{f}"
            if col in df.columns and p10 in df.columns:
                n_el = n_el + pl.when((pl.col(col) <= pl.col(p10)) & pl.col(p10).is_not_null()).then(1).otherwise(0)
        df = df.with_columns(n_el.cast(pl.Int8).alias("n_el"))
        return df

    # 组合
    combos = {
        "B1_p25+阳线+排除趋势": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & pl.col("close_gt_open") & ~pl.col("trend_dn"),
        "B2_+反弹2天": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & pl.col("close_gt_open") & ~pl.col("trend_dn") & (pl.col("ret_2d") > 0),
        "B3_p20+阳线+反弹2天+排除趋势": (pl.col("pre_ret_5d") <= pl.col("q20_pre5")) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0) & ~pl.col("trend_dn"),
        "B4_B2+缩量": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & pl.col("close_gt_open") & ~pl.col("trend_dn") & (pl.col("ret_2d") > 0) & pl.col("vol_decline"),
        "B5_B2+超卖≥1": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & pl.col("close_gt_open") & ~pl.col("trend_dn") & (pl.col("ret_2d") > 0) & (pl.col("n_el") >= 1),
        "B6_+当日涨>2%": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & pl.col("close_gt_open") & ~pl.col("trend_dn") & (pl.col("ret_2d") > 0) & (pl.col("daily_ret") > 0.02),
    }

    # 收集每组合的候选, 按评分分开: all_picks[name][sname] = [dfs]
    all_picks = {name: {s: [] for s in ["score_s1", "score_s2", "score_s3"]} for name in combos}
    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start = chunk_dates[0]
        chunk_end = chunk_dates[-1]
        print(f"\n[{yr}-{mo:02d}] bull {len(chunk_dates)}日", flush=True)
        df = vtype_species.load_cs_min60_close(chunk_start, chunk_end, vtype_species.WARMUP_DAYS)
        if df.is_empty():
            continue
        df = vtype_species.add_rolling_quantiles(df)
        df = add_features(df)
        # 过滤 bull 日期
        df = df.filter(pl.col("date").is_in(bull_set))
        if df.is_empty():
            del df
            gc.collect()
            continue

        # V6 z-score 评分 (S1)
        v6_features = [
            ("m_sd", 1.0), ("d_jsd", 1.0), ("m_zl1", 1.0), ("close", -0.5),
        ]
        score_expr = pl.lit(0.0)
        for col, weight in v6_features:
            if col in df.columns:
                rm = pl.col(col).rolling_mean(vtype_species.ROLL_WINDOW_D).over("symbol")
                rs = pl.col(col).rolling_std(vtype_species.ROLL_WINDOW_D).over("symbol")
                score_expr = score_expr + ((pl.col(col) - rm) / rs) * weight
        df = df.with_columns(
            score_expr.cast(pl.Float32).alias("score_s1")
        )
        # S2 / S3
        df = df.with_columns(
            (-pl.col("pre_ret_5d") + pl.col("daily_ret")).cast(pl.Float32).alias("score_s2"),
            (-pl.col("pre_ret_5d") + pl.col("daily_ret") + 0.1 * pl.col("n_el")).cast(pl.Float32).alias("score_s3"),
        )

        for name, mask in combos.items():
            sub = df.filter(mask & (pl.col("close") > 3))
            if sub.is_empty():
                continue
            for sname in ["score_s1", "score_s2", "score_s3"]:
                s = sub.sort(["date", sname], descending=[False, True])
                s = s.group_by("date", maintain_order=True).head(TOP_N)
                all_picks[name][sname].append(s.select(["date", "symbol", sname]))
        del df
        gc.collect()

    # 聚合
    lines = []
    lines.append(f"===== 56 bull 聚焦 — 强势反弹收紧 top20 分regime测试 =====\n")
    lines.append(f"范围: {START} ~ {END}, bull 交易日 {len(bull_dates)}\n")

    for name in combos:
        for sname in ["score_s1", "score_s2", "score_s3"]:
            pieces = all_picks[name][sname]
            if not pieces:
                continue
            p = pl.concat(pieces, how="diagonal_relaxed").unique(subset=["date", "symbol", sname])
            p = p.join(fwd, on=["date", "symbol"], how="left")
            p = p.filter(pl.col("fwd5").is_not_null())
            days = p["date"].n_unique()
            n = p.height
            mean_t5 = round(float(p["fwd5"].mean()), 4) if n else None
            win = round(float((p["fwd5"] > 0).mean()), 4) if n else None
            up5 = round(float((p["fwd5"] > 0.05).mean()), 4) if n else None
            dn5 = round(float((p["fwd5"] < -0.05).mean()), 4) if n else None
            lines.append(f"--- {name} [{sname}] (n={n}, 有候选{days}/{len(bull_dates)}天) ---")
            lines.append(f"  bull mean_t5={mean_t5}, win={win}, up5={up5}, dn5={dn5}")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    with open(REPORT_PATH, "w") as f:
        f.write(report + "\n")
    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
