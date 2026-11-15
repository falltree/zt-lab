"""验证: 板块/指数 33因子趋势评分 与未来收益的关系

目的: 确认 trend_score/trend_dir 有预测力, 供 regime 不可靠时自下而上选股.

1) 板块层: 行业 + 概念, 每日 trend_score 分桶 × trend_dir, 对比未来5/10日收益
2) 指数层: 16 指数趋势评分与未来收益
3) 选股层: regime=sideways(不可靠) 时, 强势板块个股 vs 弱势板块个股 未来收益

用法: python3 sandbox/experiments/bt_board_trend.py
"""
import sys, time
sys.path.insert(0, "/home/falltree/zt-lab")
import polars as pl
from sandbox.experiments import board_factors as bf

START = pl.date(2022, 1, 1)
END = pl.date(2026, 9, 4)


def _fwd(df: pl.DataFrame, code_col: str) -> pl.DataFrame:
    """加未来 5/10 日收益 (按 code 分组 shift 无前视)"""
    g = pl.col(code_col)
    return df.sort([code_col, "date"]).with_columns([
        (pl.col("close").shift(-5).over(g) / pl.col("close") - 1.0).alias("fwd5"),
        (pl.col("close").shift(-10).over(g) / pl.col("close") - 1.0).alias("fwd10"),
    ])


def board_validation(kind: str):
    t0 = time.time()
    fac = bf.compute_board_factors(kind)
    # 只保留有效窗口 (ma60 后)
    fac = _fwd(fac, "board_code").filter(
        (pl.col("date") >= START) & (pl.col("date") <= END) & pl.col("ma60").is_not_null())
    sc = bf.board_trend_score(kind).filter((pl.col("date") >= START) & (pl.col("date") <= END))
    df = fac.select([code := "board_code", "date", "fwd5", "fwd10"]).join(
        sc.select([code, "date", "trend_score", "trend_dir"]), on=[code, "date"], how="inner")
    # 分桶: 按 trend_score 5 档
    df = df.with_columns(pl.col("trend_score").cut([0.2, 0.4, 0.6, 0.8], left_closed=True)
                         .alias("bucket")).with_columns(
        pl.col("bucket").cast(pl.Utf8).str.replace_all(r'\(|\)|\[|\]|,', ' ').str.strip_chars().alias("bucket"))
    print(f"\n===== {kind} 板块趋势评分 vs 未来收益 ({df.height} 样本) =====")
    print("--- 按 trend_dir ---")
    print(df.group_by("trend_dir").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("fwd5"),
        pl.col("fwd10").mean().round(4).alias("fwd10"),
        (pl.col("fwd10") > 0).mean().round(3).alias("win10"),
    ]).sort("fwd10", descending=True))
    print("--- 按 trend_score 分桶 ---")
    print(df.group_by("bucket").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("fwd5"),
        pl.col("fwd10").mean().round(4).alias("fwd10"),
    ]).sort("fwd10", descending=True))
    print(f"(耗时 {round(time.time()-t0,1)}s)")
    return df


def index_validation():
    t0 = time.time()
    idx = bf.index_trend_score()
    idx = _fwd(idx, "index_code").filter(
        (pl.col("date") >= START) & (pl.col("date") <= END) & pl.col("close").is_not_null())
    print(f"\n===== 16指数 趋势评分 vs 未来收益 ({idx.height} 样本) =====")
    print(idx.group_by("trend_dir").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("fwd5"),
        pl.col("fwd10").mean().round(4).alias("fwd10"),
        (pl.col("fwd10") > 0).mean().round(3).alias("win10"),
    ]).sort("fwd10", descending=True))
    print(f"(耗时 {round(time.time()-t0,1)}s)")


def stock_selection_validation():
    """regime 不可靠 (sideways) 时: 强势板块个股 vs 弱势板块个股 未来收益"""
    t0 = time.time()
    from sandbox.experiments import board_context as bc
    # 板块势能 → 个股: 用 raw daily 的全体个股
    raw_files = []
    for y in range(2022, 2027):
        for m in range(1, 13):
            f = f"/home/falltree/zt-lab/storage/raw/daily/year={y}/month={m:02d}/data.parquet"
            import os
            if os.path.exists(f):
                raw_files.append(f)
    raw = pl.scan_parquet(raw_files).select(["date", "symbol", "close"]) \
        .filter((pl.col("date") >= START) & (pl.col("date") <= END)).collect()
    raw = raw.unique(subset=["symbol", "date"], maintain_order=True)
    # 未来收益 (个股)
    raw = raw.sort(["symbol", "date"]).with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1.0).alias("fwd5"),
        (pl.col("close").shift(-10).over("symbol") / pl.col("close") - 1.0).alias("fwd10"),
    ])
    # regime
    reg = bc.compute_index_regime(START, END)
    raw = raw.join(reg, on="date", how="left")
    # 板块趋势 (行业): 个股 → 所属行业 (取最强)
    members = bc.load_members("industry")
    sc = bf.board_trend_score("industry").filter((pl.col("date") >= START) & (pl.col("date") <= END))
    m = members.select(["board_code", "symbol"]).unique()
    joined = sc.join(m, on="board_code", how="inner") \
        .sort(["symbol", "date", "trend_score"], descending=[False, False, True]) \
        .group_by(["symbol", "date"], maintain_order=True).agg(
            pl.first("trend_score").alias("ind_trend"),
            pl.first("trend_dir").alias("ind_dir"))
    raw = raw.with_columns(pl.col("symbol").str.split("#").list.last().str.slice(0, 6).alias("_s"))
    raw = raw.join(joined, left_on=["_s", "date"], right_on=["symbol", "date"], how="left")
    # 只看 regime 不可靠 (sideways/unknown)
    unreliable = raw.filter(pl.col("regime").is_in(["sideways", "unknown"]) & pl.col("ind_dir").is_not_null())
    print(f"\n===== regime 不可靠时 板块趋势 vs 个股未来收益 ({unreliable.height} 样本) =====")
    print(unreliable.group_by("ind_dir").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("fwd5"),
        pl.col("fwd10").mean().round(4).alias("fwd10"),
        (pl.col("fwd10") > 0).mean().round(3).alias("win10"),
    ]).sort("fwd10", descending=True))
    # 分桶
    b2 = unreliable.with_columns(pl.col("ind_trend").cut([0.2, 0.4, 0.6, 0.8], left_closed=True).alias("bucket")) \
        .with_columns(pl.col("bucket").cast(pl.Utf8).str.replace_all(r'\(|\)|\[|\]|,', ' ').str.strip_chars().alias("bucket"))
    print("--- 按行业 trend_score 分桶 ---")
    print(b2.group_by("bucket").agg([
        pl.len().alias("n"),
        pl.col("fwd5").mean().round(4).alias("fwd5"),
        pl.col("fwd10").mean().round(4).alias("fwd10"),
    ]).sort("fwd10", descending=True))
    print(f"(耗时 {round(time.time()-t0,1)}s)")


if __name__ == "__main__":
    board_validation("industry")
    board_validation("concept")
    index_validation()
    stock_selection_validation()
