"""
ACOS物种年度统计 2015-2021
- V2 (SP_HUNTER) / V21 (4物种) T+3, T+5, T+10 收益
- 回调买入信号年度收益
- 卖出守卫物种年度收益
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard

YEAR_START = 2015
YEAR_END = 2021
PRICE_YEAR_END = 2022

# 物种中文名映射
SPECIES_CN = {
    "SP_HUNTER": "猎手因子",
    "SP_BREAKOUT": "突破先锋",
    "SP_REVERSAL": "反转猎手",
    "SP_CITIZEN": "量价公民",
    "SP_SELL_ACCEL": "加速度衰减",
    "SP_SELL_VOLUME": "量价背离",
    "SP_SELL_DIVERGE": "多因子共振",
}


def _clean_ret_expr(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_finite())
        .then(pl.col(col_name))
        .otherwise(None)
        .alias(col_name)
    )


def _sp_label(sp_id: str) -> str:
    cn = SPECIES_CN.get(sp_id, "")
    return f"{sp_id}({cn})" if cn else sp_id


def load_raw_daily_close() -> pl.DataFrame:
    print("加载日线收盘价...")
    raw_base = PathGuard.get_raw_path("daily")
    dfs = []
    for year in range(YEAR_START, PRICE_YEAR_END + 1):
        year_dir = raw_base / f"year={year}"
        if not year_dir.exists():
            continue
        for month_dir in sorted(year_dir.glob("month=*")):
            for f in month_dir.glob("*.parquet"):
                try:
                    df = PathGuard.read_parquet(str(f))
                    dfs.append(df.select(["symbol", "date", "close"]))
                except Exception:
                    pass

    raw = pl.concat(dfs).unique(subset=["date", "symbol"])
    raw = raw.sort(["symbol", "date"])
    raw = raw.filter(pl.col("close") > 0)
    print(f"  价格数据: {len(raw)} rows, {raw['date'].min()} ~ {raw['date'].max()}")
    return raw


def compute_forward_returns(raw: pl.DataFrame) -> pl.DataFrame:
    print("计算远期收益...")
    raw = raw.with_columns([
        pl.col("close").shift(-3).over("symbol").alias("close_t3"),
        pl.col("close").shift(-5).over("symbol").alias("close_t5"),
        pl.col("close").shift(-10).over("symbol").alias("close_t10"),
    ])
    raw = raw.with_columns([
        (pl.col("close_t3") / pl.col("close") - 1).alias("t3_ret"),
        (pl.col("close_t5") / pl.col("close") - 1).alias("t5_ret"),
        (pl.col("close_t10") / pl.col("close") - 1).alias("t10_ret"),
    ])
    raw = raw.with_columns([
        _clean_ret_expr("t3_ret"),
        _clean_ret_expr("t5_ret"),
        _clean_ret_expr("t10_ret"),
    ])
    raw = raw.select(["symbol", "date", "close", "t3_ret", "t5_ret", "t10_ret"])
    return raw


def load_top20_with_species(source: str) -> pl.DataFrame:
    if source == "v21":
        path = PathGuard.get_predictions_path("acos21", "top20_all.parquet")
    else:
        path = PathGuard.get_predictions_path("civilization", "top20_all.parquet")

    if not PathGuard.exists(path):
        print(f"  文件不存在: {path}")
        return None

    df = PathGuard.read_parquet(str(path))
    df = df.with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d").alias("date")
    )
    df = df.filter(
        (pl.col("date").dt.year() >= YEAR_START) &
        (pl.col("date").dt.year() <= YEAR_END)
    )
    df = df.with_columns(pl.col("date").dt.year().alias("year"))
    print(f"  {source} top20: {len(df)} rows, species={df['species_id'].unique().to_list()}")
    return df


def _print_yearly_table(stats: pl.DataFrame, sp_col: str = "species_id",
                         is_sell: bool = False):
    """通用年度统计表打印"""
    for sp in sorted(stats[sp_col].unique().to_list()):
        sp_data = stats.filter(pl.col(sp_col) == sp)
        label = _sp_label(sp)
        print(f"\n  --- {label} ---")

        if is_sell:
            print(f"  {'年份':>6}  {'N':>6}  {'T+3均值%':>9}  {'T+3准确%':>9}  {'T+5均值%':>9}  {'T+5准确%':>9}  {'T+10均值%':>10}  {'T+10准确%':>10}")
        else:
            print(f"  {'年份':>6}  {'N':>6}  {'T+3均值%':>9}  {'T+3胜率%':>9}  {'T+5均值%':>9}  {'T+5胜率%':>9}  {'T+10均值%':>10}  {'T+10胜率%':>10}")
        print(f"  {'-'*80}")

        for row in sp_data.iter_rows(named=True):
            n = row.get("n", row.get("t3_count", 0))
            if is_sell:
                print(
                    f"  {row['year']:>6}  {n:>6}  "
                    f"{row['t3_mean']:>9.2f}  {row['t3_acc']:>9.1f}  "
                    f"{row['t5_mean']:>9.2f}  {row['t5_acc']:>9.1f}  "
                    f"{row['t10_mean']:>10.2f}  {row['t10_acc']:>10.1f}"
                )
            else:
                print(
                    f"  {row['year']:>6}  {n:>6}  "
                    f"{row['t3_mean']*100:>9.2f}  {row['t3_wr']:>9.1f}  "
                    f"{row['t5_mean']*100:>9.2f}  {row['t5_wr']:>9.1f}  "
                    f"{row['t10_mean']*100:>10.2f}  {row['t10_wr']:>10.1f}"
                )


def species_stats(top20: pl.DataFrame, prices: pl.DataFrame, label: str):
    joined = top20.join(prices, on=["date", "symbol"], how="inner")
    if len(joined) == 0:
        print(f"\n{'='*80}")
        print(f"  {label}: 无匹配数据")
        return

    # 按year, species_id分组统计
    stats = joined.group_by(["year", "species_id"]).agg([
        pl.len().alias("n"),
        pl.col("t3_ret").mean().alias("t3_mean"),
        pl.col("t3_ret").filter(pl.col("t3_ret") > 0).len().alias("t3_win"),
        pl.col("t3_ret").drop_nulls().len().alias("t3_count"),

        pl.col("t5_ret").mean().alias("t5_mean"),
        pl.col("t5_ret").filter(pl.col("t5_ret") > 0).len().alias("t5_win"),
        pl.col("t5_ret").drop_nulls().len().alias("t5_count"),

        pl.col("t10_ret").mean().alias("t10_mean"),
        pl.col("t10_ret").filter(pl.col("t10_ret") > 0).len().alias("t10_win"),
        pl.col("t10_ret").drop_nulls().len().alias("t10_count"),
    ]).sort(["species_id", "year"])

    stats = stats.with_columns([
        (pl.col("t3_win") / pl.col("t3_count") * 100).alias("t3_wr"),
        (pl.col("t5_win") / pl.col("t5_count") * 100).alias("t5_wr"),
        (pl.col("t10_win") / pl.col("t10_count") * 100).alias("t10_wr"),
    ])

    print(f"\n{'='*80}")
    print(f"  {label} 年度物种收益统计 ({YEAR_START}-{YEAR_END})")
    print(f"{'='*80}")

    _print_yearly_table(stats, is_sell=False)

    # 汇总
    overall = joined.group_by("species_id").agg([
        pl.len().alias("n"),
        pl.col("t3_ret").mean().alias("t3_mean"),
        pl.col("t3_ret").filter(pl.col("t3_ret") > 0).len().alias("t3_win"),
        pl.col("t3_ret").drop_nulls().len().alias("t3_count"),
        pl.col("t5_ret").mean().alias("t5_mean"),
        pl.col("t5_ret").filter(pl.col("t5_ret") > 0).len().alias("t5_win"),
        pl.col("t5_ret").drop_nulls().len().alias("t5_count"),
        pl.col("t10_ret").mean().alias("t10_mean"),
        pl.col("t10_ret").filter(pl.col("t10_ret") > 0).len().alias("t10_win"),
        pl.col("t10_ret").drop_nulls().len().alias("t10_count"),
    ]).sort("species_id")

    overall = overall.with_columns([
        (pl.col("t3_win") / pl.col("t3_count") * 100).alias("t3_wr"),
        (pl.col("t5_win") / pl.col("t5_count") * 100).alias("t5_wr"),
        (pl.col("t10_win") / pl.col("t10_count") * 100).alias("t10_wr"),
    ])

    print(f"\n  --- 汇总 ---")
    print(f"  {'物种':>22}  {'N':>6}  {'T+3均值%':>9}  {'T+3胜率%':>9}  {'T+5均值%':>9}  {'T+5胜率%':>9}  {'T+10均值%':>10}  {'T+10胜率%':>10}")
    print(f"  {'-'*90}")
    for row in overall.iter_rows(named=True):
        print(
            f"  {_sp_label(row['species_id']):>22}  {row['n']:>6}  "
            f"{row['t3_mean']*100:>9.2f}  {row['t3_wr']:>9.1f}  "
            f"{row['t5_mean']*100:>9.2f}  {row['t5_wr']:>9.1f}  "
            f"{row['t10_mean']*100:>10.2f}  {row['t10_wr']:>10.1f}"
        )


def _clean_pct_df(df: pl.DataFrame, ret_cols: list) -> pl.DataFrame:
    exprs = [_clean_ret_expr(c) for c in ret_cols]
    return df.with_columns(exprs)


def pullback_stats():
    print(f"\n{'='*80}")
    print(f"  回调买入信号年度收益统计 ({YEAR_START}-{YEAR_END})")
    print(f"{'='*80}")

    paths = [
        PathGuard.get_predictions_path("pullback", "sp_pullback_backtest_v2.parquet"),
        PathGuard.get_sandbox_path("debug", "sp_pullback_backtest_v2.parquet"),
    ]
    path = None
    for p in paths:
        if PathGuard.exists(p):
            path = p
            break

    if path is None:
        print("  无数据（pullback文件不存在）")
        return

    df = PathGuard.read_parquet(str(path))

    # 确定日期列
    date_col = None
    for col in ["buy_date", "date", "signal_date"]:
        if col in df.columns:
            date_col = col
            break
    if date_col is None:
        print("  找不到日期列 (buy_date/date/signal_date)")
        return

    # 转换日期并过滤
    if df[date_col].dtype == pl.String:
        df = df.with_columns(
            pl.col(date_col).str.strptime(pl.Date, "%Y-%m-%d").alias("date_parsed")
        )
    elif df[date_col].dtype == pl.Date:
        df = df.with_columns(pl.col(date_col).alias("date_parsed"))
    else:
        print(f"  日期列类型不支持: {df[date_col].dtype}")
        return

    df = df.filter(
        (pl.col("date_parsed").dt.year() >= YEAR_START) &
        (pl.col("date_parsed").dt.year() <= YEAR_END)
    )

    if len(df) == 0:
        print("  无数据")
        return

    df = df.with_columns(pl.col("date_parsed").dt.year().alias("year"))

    # 检查收益列
    ret_cols = [c for c in ["t3_ret", "t5_ret", "t10_ret"] if c in df.columns]
    if not ret_cols:
        print("  无收益列 (t3_ret/t5_ret/t10_ret)")
        return

    df = _clean_pct_df(df, ret_cols)

    # 按信号类型分组
    signal_col = None
    for col in ["signal_type", "signal_name", "signal"]:
        if col in df.columns:
            signal_col = col
            break

    if signal_col is not None:
        # 按年份+信号类型统计
        stats = df.group_by(["year", signal_col]).agg([
            pl.len().alias("n"),
        ] + [
            pl.col(c).mean().alias(f"{c}_mean") for c in ret_cols
        ] + [
            pl.col(c).filter(pl.col(c) > 0).len().alias(f"{c}_win") for c in ret_cols
        ] + [
            pl.col(c).drop_nulls().len().alias(f"{c}_count") for c in ret_cols
        ]).sort([signal_col, "year"])

        for c in ret_cols:
            stats = stats.with_columns(
                (pl.col(f"{c}_win") / pl.col(f"{c}_count") * 100).alias(f"{c}_wr")
            )

        for sig in sorted(stats[signal_col].unique().to_list()):
            sig_data = stats.filter(pl.col(signal_col) == sig)
            print(f"\n  --- {sig} ---")
            print(f"  {'年份':>6}  {'N':>6}  {'T+3均值%':>9}  {'T+3胜率%':>9}  {'T+5均值%':>9}  {'T+5胜率%':>9}  {'T+10均值%':>10}  {'T+10胜率%':>10}")
            print(f"  {'-'*80}")
            for row in sig_data.iter_rows(named=True):
                line = f"  {row['year']:>6}  {row['n']:>6}"
                for c in ret_cols:
                    line += f"  {row[f'{c}_mean']:>9.2f}  {row[f'{c}_wr']:>9.1f}"
                print(line)

    # 汇总（不区分信号类型）
    overall = df.group_by("year").agg([
        pl.len().alias("n"),
    ] + [
        pl.col(c).mean().alias(f"{c}_mean") for c in ret_cols
    ] + [
        pl.col(c).filter(pl.col(c) > 0).len().alias(f"{c}_win") for c in ret_cols
    ] + [
        pl.col(c).drop_nulls().len().alias(f"{c}_count") for c in ret_cols
    ]).sort("year")

    for c in ret_cols:
        overall = overall.with_columns(
            (pl.col(f"{c}_win") / pl.col(f"{c}_count") * 100).alias(f"{c}_wr")
        )

    print(f"\n  --- 全部信号汇总 ---")
    print(f"  {'年份':>6}  {'N':>6}  {'T+3均值%':>9}  {'T+3胜率%':>9}  {'T+5均值%':>9}  {'T+5胜率%':>9}  {'T+10均值%':>10}  {'T+10胜率%':>10}")
    print(f"  {'-'*80}")
    for row in overall.iter_rows(named=True):
        line = f"  {row['year']:>6}  {row['n']:>6}"
        for c in ret_cols:
            line += f"  {row[f'{c}_mean']:>9.2f}  {row[f'{c}_wr']:>9.1f}"
        print(line)

    # 总汇总
    total_agg = [pl.len().alias("n")] + [
        pl.col(c).mean().alias(f"{c}_mean") for c in ret_cols
    ] + [
        pl.col(c).filter(pl.col(c) > 0).len().alias(f"{c}_win") for c in ret_cols
    ] + [
        pl.col(c).drop_nulls().len().alias(f"{c}_count") for c in ret_cols
    ]
    total = df.select(total_agg)
    for c in ret_cols:
        total = total.with_columns(
            (pl.col(f"{c}_win") / pl.col(f"{c}_count") * 100).alias(f"{c}_wr")
        )
    line = f"  {'总计':>6}  {total['n'][0]:>6}"
    for c in ret_cols:
        line += f"  {total[f'{c}_mean'][0]:>9.2f}  {total[f'{c}_wr'][0]:>9.1f}"
    print(f"  {'-'*80}")
    print(line)


def sellguard_stats():
    print(f"\n{'='*80}")
    print(f"  卖出守卫物种年度收益统计 ({YEAR_START}-{YEAR_END})")
    print(f"{'='*80}")

    path = PathGuard.get_predictions_path("sellguard", "sell_signals.parquet")
    if not PathGuard.exists(path):
        print("  无数据（sell_signals文件不存在）")
        return

    df = PathGuard.read_parquet(str(path))

    if df["sell_date"].dtype == pl.String:
        df = df.with_columns(
            pl.col("sell_date").str.strptime(pl.Date, "%Y-%m-%d").alias("date_parsed")
        )
    elif df["sell_date"].dtype == pl.Date:
        df = df.with_columns(pl.col("sell_date").alias("date_parsed"))
    else:
        print(f"  sell_date类型不支持: {df['sell_date'].dtype}")
        return

    df = df.filter(
        (pl.col("date_parsed").dt.year() >= YEAR_START) &
        (pl.col("date_parsed").dt.year() <= YEAR_END)
    )

    if len(df) == 0:
        print("  无数据")
        return

    df = df.with_columns(pl.col("date_parsed").dt.year().alias("year"))

    ret_cols = ["t3_ret", "t5_ret", "t10_ret"]
    df = _clean_pct_df(df, ret_cols)

    # 按year, species_id分组
    stats = df.group_by(["year", "species_id"]).agg([
        pl.len().alias("n"),
        pl.col("t3_ret").mean().alias("t3_mean"),
        pl.col("t3_ret").filter(pl.col("t3_ret") < 0).len().alias("t3_correct"),
        pl.col("t3_ret").drop_nulls().len().alias("t3_count"),
        pl.col("t5_ret").mean().alias("t5_mean"),
        pl.col("t5_ret").filter(pl.col("t5_ret") < 0).len().alias("t5_correct"),
        pl.col("t5_ret").drop_nulls().len().alias("t5_count"),
        pl.col("t10_ret").mean().alias("t10_mean"),
        pl.col("t10_ret").filter(pl.col("t10_ret") < 0).len().alias("t10_correct"),
        pl.col("t10_ret").drop_nulls().len().alias("t10_count"),
    ]).sort(["species_id", "year"])

    stats = stats.with_columns([
        (pl.col("t3_correct") / pl.col("t3_count") * 100).alias("t3_acc"),
        (pl.col("t5_correct") / pl.col("t5_count") * 100).alias("t5_acc"),
        (pl.col("t10_correct") / pl.col("t10_count") * 100).alias("t10_acc"),
    ])

    _print_yearly_table(stats, is_sell=True)

    # 汇总
    overall = df.group_by("species_id").agg([
        pl.len().alias("n"),
        pl.col("t3_ret").mean().alias("t3_mean"),
        pl.col("t3_ret").filter(pl.col("t3_ret") < 0).len().alias("t3_correct"),
        pl.col("t3_ret").drop_nulls().len().alias("t3_count"),
        pl.col("t5_ret").mean().alias("t5_mean"),
        pl.col("t5_ret").filter(pl.col("t5_ret") < 0).len().alias("t5_correct"),
        pl.col("t5_ret").drop_nulls().len().alias("t5_count"),
        pl.col("t10_ret").mean().alias("t10_mean"),
        pl.col("t10_ret").filter(pl.col("t10_ret") < 0).len().alias("t10_correct"),
        pl.col("t10_ret").drop_nulls().len().alias("t10_count"),
    ]).sort("species_id")

    overall = overall.with_columns([
        (pl.col("t3_correct") / pl.col("t3_count") * 100).alias("t3_acc"),
        (pl.col("t5_correct") / pl.col("t5_count") * 100).alias("t5_acc"),
        (pl.col("t10_correct") / pl.col("t10_count") * 100).alias("t10_acc"),
    ])

    print(f"\n  --- 汇总 ---")
    print(f"  {'物种':>22}  {'N':>6}  {'T+3均值%':>9}  {'T+3准确%':>9}  {'T+5均值%':>9}  {'T+5准确%':>9}  {'T+10均值%':>10}  {'T+10准确%':>10}")
    print(f"  {'-'*90}")
    for row in overall.iter_rows(named=True):
        print(
            f"  {_sp_label(row['species_id']):>22}  {row['n']:>6}  "
            f"{row['t3_mean']:>9.2f}  {row['t3_acc']:>9.1f}  "
            f"{row['t5_mean']:>9.2f}  {row['t5_acc']:>9.1f}  "
            f"{row['t10_mean']:>10.2f}  {row['t10_acc']:>10.1f}"
        )


def main():
    with ExecutionGuard.enter("replay_stats"):
        raw = load_raw_daily_close()
        prices = compute_forward_returns(raw)

        # V2 (SP_HUNTER only)
        print("\n加载V2 (Civilization) top20...")
        v2_top20 = load_top20_with_species("v2")
        if v2_top20 is not None and len(v2_top20) > 0:
            species_stats(v2_top20, prices, "ACOS V2 (猎手因子)")
        else:
            print("  V2无数据")

        # V21 (4物种)
        print("\n加载V21 (ACOS 2.1) top20...")
        v21_top20 = load_top20_with_species("v21")
        if v21_top20 is not None and len(v21_top20) > 0:
            species_stats(v21_top20, prices, "ACOS 2.1 (4物种)")
        else:
            print("  V21无数据")

        # 回调买入信号
        pullback_stats()

        # 卖出守卫
        sellguard_stats()

        print(f"\n{'='*80}")
        print("  统计完成")
        print(f"{'='*80}")


if __name__ == "__main__":
    main()
