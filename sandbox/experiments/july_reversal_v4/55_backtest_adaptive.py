"""55号: 市场自适应 (V8) 回测 — 分regime T+5d 收益 + 候选覆盖对比

目的: 验证用户原则"任何市场形态都有V型反弹股"改造后的效果:
  1. 候选覆盖: bull/sideways 不再0候选 (V8 相对层)
  2. 收益质量: 分regime T+5d 收益, V8 vs V7 对比
  3. reversal: 新两层结构 vs 旧严格层 (覆盖+收益)

流程:
  1. 按月分块重放 vtype v7/v8 + reversal (共享数据加载)
  2. 计算每只 pick 的 T+5d forward return
  3. 按 regime 聚合: n/mean_t5/win/up5/dn5 + 0候选天数
  4. 输出对比报告

输出: 55_backtest_adaptive_report.txt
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
from sandbox.experiments import reversal_species

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "55_backtest_adaptive_report.txt"

START = date(2022, 1, 1)
END = date(2026, 8, 25)

FORWARD_DAYS = 5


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
    """每日 regime (与物种一致, 无前视)"""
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
    # 支持 --agg-only: 复用已保存的 picks parquet, 跳过重放
    agg_only = "--agg-only" in sys.argv
    picks_paths = {
        "vtype_v7": OUTPUT_DIR / "55_picks_vtype_v7.parquet",
        "vtype_v8": OUTPUT_DIR / "55_picks_vtype_v8.parquet",
        "reversal": OUTPUT_DIR / "55_picks_reversal.parquet",
    }

    if agg_only and all(p.exists() for p in picks_paths.values()):
        print("聚合模式: 加载已保存 picks")
        picks = {name: [pl.read_parquet(str(p))] for name, p in picks_paths.items()}
        all_dates = [d for d in sorted(picks["vtype_v8"][0]["date"].unique().to_list())] if not picks["vtype_v8"][0].is_empty() else []
        if not all_dates:
            all_dates = sorted(picks["vtype_v7"][0]["date"].unique().to_list())
    else:
        # 扫描交易日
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

        month_to_dates = defaultdict(list)
        for d in all_dates:
            month_to_dates[(d.year, d.month)].append(d)

        picks = {"vtype_v7": [], "vtype_v8": [], "reversal": []}

        for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
            chunk_start = chunk_dates[0]
            chunk_end = chunk_dates[-1]
            print(f"\n[{yr}-{mo:02d}] {len(chunk_dates)}日", flush=True)

            # ---- vtype: 加载一次, 同时算 v7 + v8 ----
            df = vtype_species.load_cs_min60_close(chunk_start, chunk_end, vtype_species.WARMUP_DAYS)
            if df.is_empty():
                print("  vtype 无数据")
            else:
                df = vtype_species.add_rolling_quantiles(df)
                try:
                    s7 = vtype_species.compute_vtype_v7_scores(df, chunk_dates)
                    if not s7.is_empty():
                        # v7 返回全部候选, 需按 score 取每日 top20 (与 replay 一致)
                        s7 = s7.sort(["date", "final_score"], descending=[False, True])
                        s7 = s7.group_by("date", maintain_order=True).head(20)
                        picks["vtype_v7"].append(s7.select(["date", "symbol"]))
                except Exception as e:
                    print(f"  v7 ERROR: {e}")
                try:
                    s8 = vtype_species.compute_vtype_v8_scores(df, chunk_dates)
                    if not s8.is_empty():
                        picks["vtype_v8"].append(s8.select(["date", "symbol"]))
                except Exception as e:
                    print(f"  v8 ERROR: {e}")
                del df
                gc.collect()

            # ---- reversal ----
            rdf = reversal_species.load_cs_and_ohlcv(chunk_start, chunk_end, reversal_species.WARMUP_DAYS)
            if rdf.is_empty():
                print("  reversal 无数据")
            else:
                rdf = reversal_species.add_rolling_quantiles(rdf)
                rdf = reversal_species.add_smx(rdf)
                try:
                    rs = reversal_species.compute_scores(rdf, chunk_dates)
                    if not rs.is_empty():
                        picks["reversal"].append(rs.select(["date", "symbol"]))
                except Exception as e:
                    print(f"  reversal ERROR: {e}")
                del rdf
                gc.collect()

        # 持久化 picks (避免重放重跑)
        for name in ["vtype_v7", "vtype_v8", "reversal"]:
            if picks[name]:
                pl.concat(picks[name], how="diagonal_relaxed").unique(subset=["date", "symbol"]).write_parquet(str(picks_paths[name]))
                print(f"  已保存 {name} picks: {picks_paths[name]}")

    print("\n===== 加载 raw close 计算 forward return =====")
    raw = pl.read_parquet(list_raw_files(START, END), columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= START) & (pl.col("date") <= END)).sort(["symbol", "date"])
    raw = raw.unique(subset=["symbol", "date"])
    raw = raw.with_columns(pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_t5"))
    fwd = raw.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    fwd = fwd.select(["date", "symbol", "fwd5"])
    regime_daily = compute_regime_daily(raw)

    lines = []
    lines.append(f"===== 55 市场自适应回测 (V8) — 分regime T+5d =====\n范围: {START} ~ {END}, 交易日 {len(all_dates)}\n")

    for name in ["vtype_v7", "vtype_v8", "reversal"]:
        if not picks[name]:
            lines.append(f"\n--- {name}: 无候选 ---")
            continue
        p = pl.concat(picks[name], how="diagonal_relaxed").unique(subset=["date", "symbol"])
        p = p.join(fwd, on=["date", "symbol"], how="left").join(regime_daily, on="date", how="left")
        p = p.filter(pl.col("fwd5").is_not_null() & pl.col("regime").is_not_null())
        g = p.group_by("regime").agg([
            pl.len().alias("n"),
            pl.col("fwd5").mean().round(4).alias("mean_t5"),
            (pl.col("fwd5") > 0).mean().round(4).alias("win"),
            (pl.col("fwd5") > 0.05).mean().round(4).alias("up5"),
            (pl.col("fwd5") < -0.05).mean().round(4).alias("dn5"),
        ]).sort("regime")
        days_with_picks = p["date"].n_unique()
        n_zero_days = len(all_dates) - days_with_picks
        tot = round(float(p["fwd5"].mean()), 4) if p.height else None
        lines.append(f"\n--- {name} (总样本 {p.height:,}, 有候选 {days_with_picks}/{len(all_dates)} 天, 0候选 {n_zero_days} 天, 总mean_t5={tot}) ---")
        lines.append(str(g))

    report = "\n".join(lines)
    print(report)
    with open(REPORT_PATH, "w") as f:
        f.write(report + "\n")
    print(f"\n报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
