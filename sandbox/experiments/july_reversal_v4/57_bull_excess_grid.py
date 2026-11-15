"""57号: bull市场 — 超额收益视角验证 (相对大盘强势的V型反弹)

56号结论: bull市场无论怎么收紧, top20 绝对 T+5d 收益均为负 (-4%~-9%).
原因: bull市场大盘本身上涨, 超跌反弹股绝对收益天然跑输大盘.

本脚本验证: 如果改用"相对大盘超额"标准选股 (只选当日/近5日跑赢大盘的反弹股),
  top20 的绝对收益和超额收益是否改善.

候选 (bull 相对强势 V型反弹):
  V1: 相对超跌(p25) + 当日跑赢大盘 + 阳线
  V2: V1 + 相对强度 rs5>0 (个股5日涨幅 > 大盘5日涨幅)
  V3: V1 + 反弹2天 (ret_2d>0)
  V4: V2 + 反弹2天
  V5: V1 + 排除下跌趋势 (sd/adx trend_dn)

评分:
  S1: rs5 (个股5日涨幅 - 大盘5日涨幅) 相对强度
  S2: 当日超额 (daily_ret - market_daily_ret)
  S3: S1 + 0.5*S2

输出: 每个 组合x评分 在 bull 市场的 top20 (n/mean_t5/mean_excess/win/up5/dn5/有候选天数)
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
REPORT_PATH = OUTPUT_DIR / "57_bull_excess_grid.txt"

START = date(2022, 1, 1)
END = date(2026, 8, 25)

FORWARD_DAYS = 5
TOP_N = 20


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

    # 大盘每日收益 + 未来5日收益 (中位数 close)
    market = raw.group_by("date", maintain_order=True).agg(pl.col("close").median().alias("mc")).sort("date")
    market = market.with_columns(
        (pl.col("mc") / pl.col("mc").shift(1) - 1.0).cast(pl.Float32).alias("m_dret"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).cast(pl.Float32).alias("m_ret5"),
    )
    # 大盘未来5日收益 (全市场面板, 按date排序直接shift)
    market = market.with_columns(pl.col("mc").shift(-FORWARD_DAYS).alias("mc_t5"))
    market = market.with_columns(((pl.col("mc_t5") / pl.col("mc")) - 1.0).cast(pl.Float32).alias("m_fwd5"))
    market = market.select(["date", "m_dret", "m_ret5", "m_fwd5"])
    del raw
    gc.collect()

    bull_dates = [d for d in all_dates if
                  regime_daily.filter(pl.col("date") == d)["regime"].to_list()[0] == "bull"]
    print(f"bull 交易日: {len(bull_dates)}  ({bull_dates[0]} ~ {bull_dates[-1]})")
    if not bull_dates:
        print("无 bull 日期")
        return
    bull_set = set(bull_dates)

    month_to_dates = defaultdict(list)
    for d in all_dates:
        if d in bull_set:
            month_to_dates[(d.year, d.month)].append(d)

    def add_features(df):
        df = df.with_columns([
            ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
            ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
            ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("ret_2d"),
            (pl.col("close") > pl.col("open")).alias("close_gt_open"),
        ])
        df = df.with_columns(
            pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=vtype_species.ROLL_WINDOW_D).over("symbol")
            .cast(pl.Float32).alias("q25_pre5")
        )
        sd_tdn = pl.col("_d_delta_sd") < 0
        adx_tdn = pl.col("_d_delta_adx") < 0
        df = df.with_columns((sd_tdn | adx_tdn).alias("trend_dn"))
        # 大盘收益 join (无前视)
        df = df.join(market, on="date", how="left")
        # 相对大盘: 当日超额 + 5日相对强度
        df = df.with_columns([
            (pl.col("daily_ret") - pl.col("m_dret")).cast(pl.Float32).alias("ex_dret"),
            (pl.col("pre_ret_5d") - pl.col("m_ret5")).cast(pl.Float32).alias("rs5"),
        ])
        return df

    combos = {
        "V1_超跌+当日跑赢大盘+阳线": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("ex_dret") > 0) & pl.col("close_gt_open"),
        "V2_V1+相对强度rs5>0": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("ex_dret") > 0) & pl.col("close_gt_open") & (pl.col("rs5") > 0),
        "V3_V1+反弹2天": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("ex_dret") > 0) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0),
        "V4_V2+反弹2天": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("ex_dret") > 0) & pl.col("close_gt_open") & (pl.col("rs5") > 0) & (pl.col("ret_2d") > 0),
        "V5_V1+排除下跌趋势": (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("ex_dret") > 0) & pl.col("close_gt_open") & ~pl.col("trend_dn"),
    }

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
        df = df.filter(pl.col("date").is_in(bull_set))
        if df.is_empty():
            del df
            gc.collect()
            continue
        df = df.with_columns([
            pl.col("rs5").cast(pl.Float32).alias("score_s1"),
            pl.col("ex_dret").cast(pl.Float32).alias("score_s2"),
            (pl.col("rs5") + 0.5 * pl.col("ex_dret")).cast(pl.Float32).alias("score_s3"),
        ])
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

    lines = []
    lines.append("===== 57 bull 聚焦 — 超额收益视角 (相对大盘强势 V型反弹) =====\n")
    lines.append(f"范围: {START} ~ {END}, bull 交易日 {len(bull_dates)}\n")

    for name in combos:
        for sname in ["score_s1", "score_s2", "score_s3"]:
            pieces = all_picks[name][sname]
            if not pieces:
                continue
            p = pl.concat(pieces, how="diagonal_relaxed").unique(subset=["date", "symbol", sname])
            p = p.join(fwd, on=["date", "symbol"], how="left")
            p = p.join(market, on="date", how="left")
            p = p.filter(pl.col("fwd5").is_not_null() & pl.col("m_fwd5").is_not_null())
            p = p.with_columns((pl.col("fwd5") - pl.col("m_fwd5")).cast(pl.Float32).alias("excess"))
            days = p["date"].n_unique()
            n = p.height
            mean_t5 = round(float(p["fwd5"].mean()), 4) if n else None
            mean_ex = round(float(p["excess"].mean()), 4) if n else None
            win = round(float((p["fwd5"] > 0).mean()), 4) if n else None
            up5 = round(float((p["fwd5"] > 0.05).mean()), 4) if n else None
            dn5 = round(float((p["fwd5"] < -0.05).mean()), 4) if n else None
            win_ex = round(float((p["excess"] > 0).mean()), 4) if n else None
            lines.append(f"--- {name} [{sname}] (n={n}, 有候选{days}/{len(bull_dates)}天) ---")
            lines.append(f"  bull abs_t5={mean_t5}, excess={mean_ex}, win={win}, win_ex={win_ex}, up5={up5}, dn5={dn5}")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    with open(REPORT_PATH, "w") as f:
        f.write(report + "\n")
    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
