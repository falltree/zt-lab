"""60号: reversal 差异化验证 — 跑赢大盘(抗跌) vs 现状

前提: 59号已证明 vtype+ma5 反转确认使 IoU 由28.10%降至17.88%。
本脚本仅验证 reversal 加"当日涨幅>=市场中位数涨幅"(抗跌/逆势) 的效果:
  - 覆盖是否维持 (任何市场有候选)
  - 收益是否不恶化
  - 与 vtype 现状 / vtype确认 的重合率

简化: 按月增量聚合, 中途写盘避免 OOM。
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

from sandbox.experiments import vtype_species, reversal_species

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "60_reversal_dedup.txt"
PICK_DIR = OUTPUT_DIR / "60_picks"
PICK_DIR.mkdir(exist_ok=True)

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


# 增量: 保存每月 picks 到磁盘, 末尾统一聚合
PICK_FILES = {
    "reversal_now": [],
    "reversal_opf": [],
    "vtype_now": [],
    "vtype_confirm": [],
}


def dump_picks(name, df, yr, mo, is_reversal):
    """把某月 picks 写盘"""
    if df is None or df.is_empty():
        return
    p = df.select(["date", "symbol"])
    f = PICK_DIR / f"{name}_{yr}_{mo:02d}.parquet"
    p.write_parquet(str(f))
    PICK_FILES[name].append(str(f))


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
    print(f"交易日: {len(all_dates)}", flush=True)

    raw = pl.read_parquet(list_raw_files(START, END), columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= START) & (pl.col("date") <= END)).sort(["symbol", "date"])
    raw = raw.unique(subset=["symbol", "date"])
    raw = raw.with_columns(pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_t5"))
    raw = raw.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    fwd = raw.select(["date", "symbol", "fwd5"])
    regime_daily = compute_regime_daily(raw)
    # 市场中位数日收益: 先按 symbol 算日收益, 再按日期取中位数
    mkt_mean = raw.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).alias("_dret")
    ).group_by("date", maintain_order=True).agg(
        pl.col("_dret").median().alias("m_mdret")
    ).sort("date")
    del raw
    gc.collect()

    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start = chunk_dates[0]
        chunk_end = chunk_dates[-1]
        print(f"[{yr}-{mo:02d}]", flush=True)
        # ---- reversal (慢, 需 SMX) ----
        rdf = reversal_species.load_cs_and_ohlcv(chunk_start, chunk_end, reversal_species.WARMUP_DAYS)
        if not rdf.is_empty():
            rdf = reversal_species.add_rolling_quantiles(rdf)
            rdf = reversal_species.add_smx(rdf)
            rdf = reversal_species.compute_market_regime(rdf)
            rdf = rdf.join(mkt_mean, on="date", how="left")
            rdf = rdf.with_columns([
                ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("_daily_ret"),
                ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("_ret_2d"),
            ])
            rdf = rdf.with_columns(
                pl.col("_rp_5d").rolling_quantile(0.25, window_size=reversal_species.ROLL_WINDOW).over("symbol")
                .cast(pl.Float32).alias("_rp_5d_q25")
            )
            rdf = rdf.with_columns(
                (-pl.col("_rp_60d") + pl.col("_rp_5d")).cast(pl.Float32).alias("final_score")
            )
            rel_base = (pl.col("_rp_5d") <= pl.col("_rp_5d_q25")) & (pl.col("_daily_ret") > 0) & (pl.col("_ret_2d") > 0)
            now_mask = rel_base & (pl.col("close") > 3)
            perf_mask = now_mask & (pl.col("_daily_ret") >= pl.col("m_mdret"))
            for name, mask in [("reversal_now", now_mask), ("reversal_opf", perf_mask)]:
                sub = rdf.filter(mask)
                if sub.is_empty():
                    continue
                s = sub.sort(["date", "final_score"], descending=[False, True])
                s = s.group_by("date", maintain_order=True).head(TOP_N)
                dump_picks(name, s, yr, mo, True)
            del rdf
            gc.collect()
        # ---- vtype (快) ----
        df = vtype_species.load_cs_min60_close(chunk_start, chunk_end, vtype_species.WARMUP_DAYS)
        if not df.is_empty():
            df = vtype_species.add_rolling_quantiles(df)
            df = vtype_species.compute_market_regime(df)
            df = df.with_columns([
                ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0).cast(pl.Float32).alias("pre_ret_5d"),
                ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("daily_ret"),
                ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("ret_2d"),
                (pl.col("close") > pl.col("open")).alias("close_gt_open"),
                pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
            ])
            df = df.with_columns(
                pl.col("pre_ret_5d").rolling_quantile(0.25, window_size=vtype_species.ROLL_WINDOW_D).over("symbol")
                .cast(pl.Float32).alias("q25_pre5")
            )
            v6 = [("m_sd", 1.0), ("d_jsd", 1.0), ("m_zl1", 1.0)]
            se = pl.lit(0.0)
            for col, w in v6:
                if col in df.columns:
                    rm = pl.col(col).rolling_mean(vtype_species.ROLL_WINDOW_D).over("symbol")
                    rs = pl.col(col).rolling_std(vtype_species.ROLL_WINDOW_D).over("symbol")
                    se = se + ((pl.col(col) - rm) / rs) * w
            df = df.with_columns(se.cast(pl.Float32).alias("final_score"))
            rb = (pl.col("pre_ret_5d") <= pl.col("q25_pre5")) & (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0)
            for name, mask in [("vtype_now", rb & (pl.col("close") > vtype_species.V6_CLOSE_MIN)),
                               ("vtype_confirm", rb & (pl.col("close") > vtype_species.V6_CLOSE_MIN) & (pl.col("close") > pl.col("_ma5")))]:
                sub = df.filter(mask)
                if sub.is_empty():
                    continue
                s = sub.sort(["date", "final_score"], descending=[False, True])
                s = s.group_by("date", maintain_order=True).head(TOP_N)
                dump_picks(name, s, yr, mo, False)
            del df
            gc.collect()

    print("\n===== 聚合 =====", flush=True)

    def load_all(name):
        files = [f for f in PICK_FILES[name] if Path(f).exists()]
        if not files:
            return pl.DataFrame()
        return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed").unique(subset=["date", "symbol"])

    picks = {}
    for name in PICK_FILES:
        picks[name] = load_all(name)

    def agg(name):
        p = picks[name]
        if p.is_empty():
            print(f"  [{name}]: 无候选", flush=True)
            return None
        pj = p.join(fwd, on=["date", "symbol"], how="left").join(regime_daily, on="date", how="left")
        pj = pj.filter(pl.col("fwd5").is_not_null())
        days = p["date"].n_unique()
        overall = round(float(pj["fwd5"].mean() or 0), 4)
        grp = pj.group_by("regime").agg([
            pl.len().alias("n"),
            pl.col("fwd5").mean().round(4).alias("mean_t5"),
            (pl.col("fwd5") > 0).mean().round(4).alias("win"),
        ]).sort("regime")
        print(f"  [{name}] n={p.height}, 有候选{days}/{len(all_dates)}天, 总mean_t5={overall}", flush=True)
        print(grp, flush=True)
        return pj

    agg("reversal_now")
    agg("reversal_opf")
    agg("vtype_now")
    agg("vtype_confirm")

    print("\n===== 两物种重合率 (IoU) =====", flush=True)
    pairs = [("vtype_now", "reversal_now"), ("vtype_confirm", "reversal_now"),
             ("vtype_now", "reversal_opf"), ("vtype_confirm", "reversal_opf")]
    for va, ra in pairs:
        a, b = picks.get(va), picks.get(ra)
        if a is None or a.is_empty() or b is None or b.is_empty():
            continue
        ol = a.join(b, on=["date", "symbol"]).height
        un = a.vstack(b).unique(subset=["date", "symbol"]).height
        print(f"  {va} vs {ra}: IoU={ol/un:.2%}  (ol={ol}, union={un})", flush=True)


if __name__ == "__main__":
    main()