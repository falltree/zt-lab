"""对比: 买入候选来源 — 上榜池 vs 全市场 (2026-01~08)

目的: 判断"从各文明Top20上榜股票中挑选" 与 "从全市场挑选" 哪种买入信号
      胜率/盈利更高.

方法: 对两个股票池各自重放形态判定 (同一套 add_pattern_features/compute_*/
      classify_patterns), 加 T+5/T+10 前视收益 (基准=当日全市场 ret 中位数),
      应用与生产一致的买入门控 (行业势能≥0.5 + 高位降权 + 市场动量门控),
      对比 buy 组合的 T+10 / 胜率 / 超额.

用法: python3 sandbox/experiments/bt_pool_compare.py [--start 2026-01-01] [--end 2026-08-31]
"""
import sys, time, argparse
sys.path.insert(0, "/home/falltree/zt-lab")
import polars as pl
from datetime import date

from sandbox.experiments.pattern_advisor import (
    replay, build_listed_universe, _add_forward_returns,
)
from sandbox.experiments.board_context import board_daily_report


def _full_market_universe(start: date, end: date) -> pl.DataFrame:
    """全市场池: 2026 窗口 cs_daily 全量 (date, symbol) 去重"""
    import glob
    fs = sorted(glob.glob("/home/falltree/zt-lab/storage/cs/daily/**/*.parquet", recursive=True))
    dfs = []
    for f in fs:
        try:
            dfs.append(pl.scan_parquet(f).select(["date", "symbol"]))
        except Exception:
            continue
    if not dfs:
        return pl.DataFrame()
    u = pl.concat(dfs, how="diagonal_relaxed").filter(
        (pl.col("date") >= start) & (pl.col("date") <= end)).unique(subset=["date", "symbol"]).collect()
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-08-31")
    args = ap.parse_args()
    s = date(*[int(x) for x in args.start.split("-")])
    e = date(*[int(x) for x in args.end.split("-")])

    print(f"=== 股票池对比回测 {args.start} ~ {args.end} ===")

    # 1) 上榜池 (默认)
    t0 = time.time()
    listed = replay(s.strftime("%Y%m%d"), e.strftime("%Y%m%d"))
    listed = _add_forward_returns(listed, s, e)
    print(f"上榜池: {listed.height} 行, {listed['date'].n_unique()} 天, 股票 {listed['symbol'].n_unique()} (耗时 {round(time.time()-t0,1)}s)")
    listed.write_parquet("/home/falltree/zt-lab/sandbox/experiments/pool_listed_2026.parquet")

    # 2) 全市场池
    t0 = time.time()
    uni = _full_market_universe(s, e)
    print(f"全市场池: {uni.height} 行, 股票 {uni['symbol'].n_unique()} (构建耗时 {round(time.time()-t0,1)}s)")
    full = replay(s.strftime("%Y%m%d"), e.strftime("%Y%m%d"), universe_df=uni)
    full = _add_forward_returns(full, s, e)
    print(f"全市场: {full.height} 行, {full['date'].n_unique()} 天, 股票 {full['symbol'].n_unique()} (耗时 {round(time.time()-t0,1)}s)")
    full.write_parquet("/home/falltree/zt-lab/sandbox/experiments/pool_full_2026.parquet")

    # 3) 统一门控 (与生产一致, 逐日取市场动量 idx_ret5)
    def _gate(df: pl.DataFrame):
        """行业势能≥0.5 准入 + 高位(当日≥6%)降权 + 市场近5日动量门控 (全部与生产一致)"""
        out = df.filter(pl.col("action") == "buy")
        if out.is_empty():
            return out
        out = out.filter(pl.col("ind_q").cast(pl.Float64, strict=False) >= 0.5)
        out = out.with_columns(
            (pl.col("ind_q").cast(pl.Float64, strict=False) * 0.6
             + pl.col("con_q").cast(pl.Float64, strict=False) * 0.4).alias("_score")
        )
        # 当日涨幅≥6% → 高位降权×0.7
        out = out.with_columns(
            pl.when(pl.col("daily_ret").cast(pl.Float64, strict=False) >= 0.06)
            .then(pl.col("_score") * 0.7).otherwise(pl.col("_score")).alias("_score")
        )
        # 市场近5日动量门控 (逐日: 5日走弱→×0.5; 恐慌超跌→仅留超跌反弹)
        dates = sorted(out["date"].unique().to_list())
        ret5 = {d: None for d in dates}
        for d in dates:
            try:
                r = board_daily_report(d, None)
                ret5[d] = r["index_ret5"]
            except Exception:
                ret5[d] = None
        out = out.with_columns(
            pl.struct(["date"]).map_elements(
                lambda r: ret5.get(r["date"]), return_dtype=pl.Float64).alias("_idx_ret5")
        )
        out = out.with_columns(
            pl.when((pl.col("_idx_ret5").is_not_null()) & (pl.col("_idx_ret5") < -0.06))
            .then(pl.lit("panic"))
            .when((pl.col("_idx_ret5").is_not_null()) & (pl.col("_idx_ret5") < 0))
            .then(pl.lit("weak"))
            .otherwise(pl.lit("ok")).alias("_mkt")
        )
        # 恐慌: 仅保留超跌反弹, ×0.8; 走弱: 全候选×0.5
        out = out.with_columns(
            (pl.col("_score") *
             pl.when(pl.col("_mkt") == "panic").then(0.8)
             .when(pl.col("_mkt") == "weak").then(0.5)
             .otherwise(1.0)).alias("_score")
        )
        if "panic" in set(out["_mkt"].to_list()):
            out = out.filter((pl.col("_mkt") != "panic") | (pl.col("pattern") == "PT_OVERSOLD_BOUNCE"))
        return out

    for name, df in (("上榜池", listed), ("全市场", full)):
        g = _gate(df)
        g = g.filter(pl.col("ret_10d").is_not_null())
        print(f"\n===== {name} 买入组合 =====")
        if g.is_empty():
            print("无样本")
            continue
        g = g.with_columns((pl.col("ret_10d") - pl.col("bench_10d")).alias("excess_10d"))
        print(g.group_by(pl.lit(name).alias("pool")).agg([
            pl.len().alias("n"),
            pl.col("ret_5d").mean().round(4).alias("t5"),
            pl.col("ret_10d").mean().round(4).alias("t10"),
            (pl.col("ret_10d") > 0).mean().round(3).alias("win10"),
            pl.col("excess_10d").mean().round(4).alias("excess10"),
            (pl.col("excess_10d") > 0).mean().round(3).alias("win_excess"),
        ]))
        # 按形态拆分
        print("--- 按形态 ---")
        print(g.group_by("pattern").agg([
            pl.len().alias("n"),
            pl.col("ret_10d").mean().round(4).alias("t10"),
            (pl.col("ret_10d") > 0).mean().round(3).alias("win10"),
            pl.col("excess_10d").mean().round(4).alias("excess10"),
        ]).sort("n", descending=True))
        # 按月度
        print("--- 按月份 ---")
        print(g.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
              .group_by("month").agg([
                  pl.len().alias("n"),
                  pl.col("ret_10d").mean().round(4).alias("t10"),
                  (pl.col("ret_10d") > 0).mean().round(3).alias("win10"),
              ]).sort("month"))


if __name__ == "__main__":
    main()
