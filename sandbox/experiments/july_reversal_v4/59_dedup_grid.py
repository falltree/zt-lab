"""59号: 两个文明差异化 — 降低重合率验证

问题: vtype 与 reversal 重合率 21.14% (IoU), 同质化严重。
根因: 两者的"相对层兜底"逻辑几乎相同 (自身120日p25超跌 + 当日反弹 + 反弹2天)。

用户定位:
  - reversal(逆势): 市场下跌时发现"不跟随大盘下跌"的股票 → 核心=抗跌性(跑赢大盘)
  - vtype(反转): 任何市场找到"连续下跌→反弹→结束下跌"的股票 → 核心=自身反转确认

本脚本验证差异化改造 (只改相对层):
  - vtype: 相对超跌 + 阳线 + 反弹2天 + close>ma5 (反转确认, 站上5日线走出跌势)
  - reversal: 相对超跌 + 当日反弹 + 反弹2天 + daily_ret >= 市场中位数日收益 (抗跌/逆势)

输出: 各组合 分regime 候选数/收益 + 两物种重合率 (IoU)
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
from sandbox.experiments.july_reversal_v4 import __init__ as _  # noqa

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "59_dedup_grid.txt"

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
    print(f"交易日: {len(all_dates)}  ({all_dates[0]} ~ {all_dates[-1]})", flush=True)

    raw = pl.read_parquet(list_raw_files(START, END), columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= START) & (pl.col("date") <= END)).sort(["symbol", "date"])
    raw = raw.unique(subset=["symbol", "date"])
    raw = raw.with_columns(pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_t5"))
    fwd = raw.with_columns(((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd5"))
    fwd = fwd.select(["date", "symbol", "fwd5"])
    regime_daily = compute_regime_daily(raw)

    # 市场中位数日收益 (抗跌信号)
    mkt_mean = raw.group_by("date", maintain_order=True).agg(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).median().alias("m_mdret")
    ).sort("date")
    del raw
    gc.collect()

    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    # picks: 每种方案一组
    v_picks = {"vtype_now": [], "vtype_strict_confirm": []}
    r_picks = {"reversal_now": [], "reversal_outperform": []}

    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start = chunk_dates[0]
        chunk_end = chunk_dates[-1]
        print(f"\n[{yr}-{mo:02d}] {len(chunk_dates)}日", flush=True)

        # ---- vtype ----
        df = vtype_species.load_cs_min60_close(chunk_start, chunk_end, vtype_species.WARMUP_DAYS)
        if df.is_empty():
            print("  vtype 无数据", flush=True)
        else:
            df = vtype_species.add_rolling_quantiles(df)
            # 市场 regime + 反转确认信号 (ma5)
            df = vtype_species.compute_market_regime(df)
            df = df.with_columns(
                pl.col("close").rolling_mean(5).over("symbol").alias("_ma5")
            )
            # 基础过滤特征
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
            rel_base = ((pl.col("pre_ret_5d") <= pl.col("q25_pre5")) &
                        (pl.col("daily_ret") > 0) & pl.col("close_gt_open") & (pl.col("ret_2d") > 0))
            # 简单评分 (与 V8 一致的 z-score 结构, 用于排序)
            v6_features = [("m_sd", 1.0), ("d_jsd", 1.0), ("m_zl1", 1.0)]
            score_expr = pl.lit(0.0)
            for col, weight in v6_features:
                if col in df.columns:
                    rm = pl.col(col).rolling_mean(vtype_species.ROLL_WINDOW_D).over("symbol")
                    rs = pl.col(col).rolling_std(vtype_species.ROLL_WINDOW_D).over("symbol")
                    score_expr = score_expr + ((pl.col(col) - rm) / rs) * weight
            df = df.with_columns(score_expr.cast(pl.Float32).alias("final_score"))
            # 现状相对层 (vtype_now): 完全等同 V8 相对层
            now_mask = rel_base & (pl.col("close") > vtype_species.V6_CLOSE_MIN)
            # 差异化: 加 close>ma5 反转确认
            confirm_mask = now_mask & (pl.col("close") > pl.col("_ma5"))
            for name, mask in [("vtype_now", now_mask), ("vtype_strict_confirm", confirm_mask)]:
                sub = df.filter(mask)
                if sub.is_empty():
                    continue
                s = sub.sort(["date", "final_score"], descending=[False, True])
                s = s.group_by("date", maintain_order=True).head(TOP_N)
                v_picks[name].append(s.select(["date", "symbol"]))
            del df
            gc.collect()

        # ---- reversal ----
        rdf = reversal_species.load_cs_and_ohlcv(chunk_start, chunk_end, reversal_species.WARMUP_DAYS)
        if rdf.is_empty():
            print("  reversal 无数据", flush=True)
        else:
            rdf = reversal_species.add_rolling_quantiles(rdf)
            rdf = reversal_species.add_smx(rdf)
            rdf = reversal_species.compute_market_regime(rdf)
            rdf = rdf.with_columns([
                ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0).cast(pl.Float32).alias("_daily_ret"),
                ((pl.col("close") / pl.col("close").shift(2).over("symbol")) - 1.0).cast(pl.Float32).alias("_ret_2d"),
            ])
            rdf = rdf.with_columns(
                pl.col("_rp_5d").rolling_quantile(0.25, window_size=reversal_species.ROLL_WINDOW).over("symbol")
                .cast(pl.Float32).alias("_rp_5d_q25")
            )
            # 抗跌信号: 市场中位数日收益
            rdf = rdf.join(mkt_mean, on="date", how="left")
            rel_base = ((pl.col("_rp_5d") <= pl.col("_rp_5d_q25")) &
                        (pl.col("_daily_ret") > 0) & (pl.col("_ret_2d") > 0))
            now_mask = rel_base & (pl.col("close") > 3)
            perf_mask = now_mask & (pl.col("_daily_ret") >= pl.col("m_mdret"))
            # 评分排序 (不要求 score>0, 与相对层兜底行为一致)
            rdf = rdf.with_columns(
                (-pl.col("_rp_60d") + pl.col("_rp_5d")).cast(pl.Float32).alias("final_score")
            )
            for name, mask in [("reversal_now", now_mask), ("reversal_outperform", perf_mask)]:
                sub = rdf.filter(mask)
                if sub.is_empty():
                    continue
                s = sub.sort(["date", "final_score"], descending=[False, True])
                s = s.group_by("date", maintain_order=True).head(TOP_N)
                r_picks[name].append(s.select(["date", "symbol"]))
            del rdf
            gc.collect()

    # 简单聚合(本项目仅打印重合率预览, 完整版见下)
    def agg(pieces, name, tag):
        if not pieces:
            return
        p = pl.concat(pieces, how="diagonal_relaxed").unique(subset=["date", "symbol"])
        p = p.join(fwd, on=["date", "symbol"], how="left")
        p = p.filter(pl.col("fwd5").is_not_null())
        days = p["date"].n_unique()
        n = p.height
        mean_t5 = round(float(p["fwd5"].mean() or 0), 4)
        win = round(float((p["fwd5"] > 0).mean() or 0), 4)
        print(f"  [{name}] {tag}: n={n}, 有候选{days}/{len(all_dates)}天, mean_t5={mean_t5}, win={win}", flush=True)
        globals()[name] = p.select(["date", "symbol"])

    agg(v_picks["vtype_now"], "vtype_now", "现状")
    agg(v_picks["vtype_strict_confirm"], "vtype_confirm", "vtype+ma5反转确认")
    agg(r_picks["reversal_now"], "reversal_now", "现状")
    agg(r_picks["reversal_outperform"], "reversal_opf", "reversal+跑赢大盘")

    # 重合率
    for va, vb, ra, rb in [("vtype_now", "vtype_confirm", "reversal_now", "reversal_opf")]:
        pass
    print("\n===== 各方案重合率 (IoU with 对应物种) =====")
    pairs = [("vtype_now", "reversal_now"), ("vtype_now", "reversal_opf"),
             ("vtype_confirm", "reversal_now"), ("vtype_confirm", "reversal_opf")]
    for va, ra in pairs:
        a = globals().get(va); b = globals().get(ra)
        if a is None or b is None:
            continue
        ol = a.join(b, on=["date", "symbol"]).height
        un = a.vstack(b).unique(subset=["date", "symbol"]).height
        print(f"  {va} vs {ra}: IoU={ol/un:.2%}  (ol={ol}, union={un})", flush=True)


if __name__ == "__main__":
    main()