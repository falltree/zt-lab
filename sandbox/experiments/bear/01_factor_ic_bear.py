"""阶段1: 因子预测力分析

在熊市段内计算33个因子的:
  - 日 Spearman IC (因子值 vs T+1/T+5 收益)
  - decile 多空收益 (top10% - bottom10% 的 T+1/T+5 均值)
输出 bear_factor_ic_report.txt, 找出熊市正IC因子.
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import glob
from datetime import date
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

# 33个因子列
FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

HOLD_DAYS = [1, 5]

# 熊市段定义 (seg_id, year_start, year_end_or_quarter)
BEAR_SEGS = [
    ("bear_2018", [(2018, range(1, 13))]),
    ("bear_2022", [(2022, range(1, 13))]),
    ("bear_2023", [(2023, range(1, 13))]),
    ("bear_2015q3", [(2015, [7, 8, 9])]),
    ("bear_2022q1", [(2022, [1, 2, 3])]),
    ("bear_2022q3", [(2022, [7, 8, 9])]),
    ("bear_2018q2", [(2018, [4, 5, 6])]),
]


def load_close_matrix() -> pl.DataFrame:
    """加载close矩阵"""
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_bear_cs(seg_id: str) -> pl.DataFrame:
    """加载熊段的CS数据(33因子)"""
    seg_def = next(s for s in BEAR_SEGS if s[0] == seg_id)
    files = []
    for year, months in seg_def[1]:
        for m in months:
            f = CS_DAILY_DIR / f"year={year}" / f"month={m:02d}" / "data.parquet"
            if f.exists():
                files.append(str(f))
    if not files:
        return pl.DataFrame()
    cols = ["symbol", "date"] + FACTOR_COLS
    df = pl.read_parquet(files, columns=cols)
    return df


def compute_forward_returns(cs_df: pl.DataFrame, close_df: pl.DataFrame, hold_days: list) -> pl.DataFrame:
    """计算T+N前向收益, join到CS数据"""
    # 获取交易日序列
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    # 为close矩阵添加date_idx
    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("date_idx")
    )

    # join当日close
    df = cs_df.join(
        close_with_idx.select(["symbol", "date", "close", "date_idx"]),
        on=["symbol", "date"],
        how="inner",
    )

    # 为每个hold_days计算T+N收益
    for n in hold_days:
        # 构建T+N的映射: date_idx -> target_date
        target_map = []
        for d, idx in date_to_idx.items():
            target_idx = idx + n
            if target_idx < len(trading_dates):
                target_map.append({"date_idx": idx, "target_idx": target_idx, "target_date": trading_dates[target_idx]})
        target_df = pl.DataFrame(target_map)

        # join target_date
        df = df.join(target_df, on="date_idx", how="left")
        # join T+N的close
        df = df.join(
            close_with_idx.select(["symbol", "date", "close"]).rename({"date": "target_date", "close": f"close_t+{n}"}),
            left_on=["symbol", "target_date"],
            right_on=["symbol", "target_date"],
            how="left",
        )
        # 计算收益
        df = df.with_columns(
            ((pl.col(f"close_t+{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}")
        )
        # 清理临时列
        df = df.drop(["target_idx", "target_date", f"close_t+{n}"])

    return df.drop(["close", "date_idx"])


def compute_ic(df: pl.DataFrame, factor: str, ret_col: str) -> dict:
    """计算单因子的日Spearman IC"""
    valid = df.filter(pl.col(factor).is_not_null() & pl.col(ret_col).is_not_null())
    if len(valid) == 0:
        return {"ic_mean": None, "ic_ir": None, "n_days": 0}

    # 按date分组计算Spearman IC
    ic_df = (
        valid.group_by("date")
        .agg(
            pl.corr(factor, ret_col, method="spearman").alias("ic")
        )
        .filter(pl.col("ic").is_not_null())
    )
    ics = ic_df["ic"].to_list()
    if len(ics) == 0:
        return {"ic_mean": None, "ic_ir": None, "n_days": 0}

    ic_mean = sum(ics) / len(ics)
    ic_std = np.std(ics)
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0
    return {"ic_mean": ic_mean, "ic_ir": ic_ir, "n_days": len(ics)}


def compute_decile_ls(df: pl.DataFrame, factor: str, ret_col: str) -> dict:
    """计算decile多空收益 (top10% - bottom10%)"""
    valid = df.filter(pl.col(factor).is_not_null() & pl.col(ret_col).is_not_null())
    if len(valid) == 0:
        return {"ls": None, "top_ret": None, "bottom_ret": None}

    # 按date分组,计算每日的十分位
    daily_ls = []
    for (d,), group in valid.group_by(["date"]):
        n = len(group)
        if n < 20:
            continue
        sorted_g = group.sort(factor)
        bot_n = max(1, n // 10)
        top_n = max(1, n // 10)
        bottom = sorted_g.head(bot_n)[ret_col].to_list()
        top = sorted_g.tail(top_n)[ret_col].to_list()
        bot_mean = sum(bottom) / len(bottom) if bottom else 0
        top_mean = sum(top) / len(top) if top else 0
        daily_ls.append(top_mean - bot_mean)

    if not daily_ls:
        return {"ls": None, "top_ret": None, "bottom_ret": None}
    return {
        "ls": sum(daily_ls) / len(daily_ls),
        "top_ret": None,
        "bottom_ret": None,
    }


def main():
    print("=" * 70)
    print(" 阶段1: 因子预测力分析 (熊市段)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    all_results = {}

    for seg_id, _ in BEAR_SEGS:
        print(f"\n{'='*50}")
        print(f"  熊段: {seg_id}")
        print(f"{'='*50}")

        cs_df = load_bear_cs(seg_id)
        if cs_df.is_empty():
            print(f"  无CS数据, 跳过")
            continue
        print(f"  CS数据: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

        # 计算前向收益
        print(f"  计算前向收益 T+{HOLD_DAYS}...")
        df = compute_forward_returns(cs_df, close_df, HOLD_DAYS)
        print(f"  带收益数据: {len(df)} 行")

        # 对每个因子计算IC和decile
        seg_results = {}
        for factor in FACTOR_COLS:
            seg_results[factor] = {}
            for n in HOLD_DAYS:
                ret_col = f"ret_t+{n}"
                ic = compute_ic(df, factor, ret_col)
                ls = compute_decile_ls(df, factor, ret_col)
                seg_results[factor][f"t+{n}"] = {
                    "ic_mean": ic["ic_mean"],
                    "ic_ir": ic["ic_ir"],
                    "ic_days": ic["n_days"],
                    "ls": ls["ls"],
                }

        all_results[seg_id] = seg_results

        # 打印该段TOP因子
        print(f"\n  --- {seg_id} T+5 IC TOP 10 (正IC) ---")
        t5_sorted = sorted(
            [(f, seg_results[f]["t+5"]) for f in FACTOR_COLS if seg_results[f]["t+5"]["ic_mean"] is not None],
            key=lambda x: x[1]["ic_mean"],
            reverse=True,
        )
        print(f"  {'因子':<14} {'IC_mean':>10} {'IC_IR':>8} {'多空%':>8}")
        for f, s in t5_sorted[:10]:
            ls_str = f"{s['ls']:.3f}" if s['ls'] is not None else "--"
            print(f"  {f:<14} {s['ic_mean']:>10.4f} {s['ic_ir']:>8.2f} {ls_str:>8}")

        print(f"\n  --- {seg_id} T+5 IC BOTTOM 5 (负IC) ---")
        for f, s in t5_sorted[-5:]:
            ls_str = f"{s['ls']:.3f}" if s['ls'] is not None else "--"
            print(f"  {f:<14} {s['ic_mean']:>10.4f} {s['ic_ir']:>8.2f} {ls_str:>8}")

    # 汇总报告: 跨熊段平均IC
    print("\n\n" + "=" * 70)
    print(" 汇总: 跨熊段平均 IC (T+1 / T+5)")
    print("=" * 70)

    report = []
    report.append("=" * 80)
    report.append(" 熊市因子预测力分析报告")
    report.append("=" * 80)
    report.append("")
    report.append(f"熊市段: {[s[0] for s in BEAR_SEGS]}")
    report.append(f"因子数: {len(FACTOR_COLS)}")
    report.append("")

    # 跨段平均
    report.append("【跨熊段平均 T+1 IC 排序】")
    report.append("-" * 60)
    report.append(f"{'因子':<14} {'avg_IC':>10} {'avg_IR':>8} {'正IC段数':>10}")
    report.append("-" * 45)

    t1_summary = []
    for factor in FACTOR_COLS:
        ics = []
        irs = []
        pos_count = 0
        for seg_id in all_results:
            if factor in all_results[seg_id]:
                s = all_results[seg_id][factor]["t+1"]
                if s["ic_mean"] is not None:
                    ics.append(s["ic_mean"])
                    irs.append(s["ic_ir"])
                    if s["ic_mean"] > 0:
                        pos_count += 1
        if ics:
            t1_summary.append((factor, sum(ics)/len(ics), sum(irs)/len(irs), pos_count, len(ics)))

    t1_summary.sort(key=lambda x: x[1], reverse=True)
    for f, avg_ic, avg_ir, pos, total in t1_summary:
        report.append(f"{f:<14} {avg_ic:>10.4f} {avg_ir:>8.2f} {pos}/{total}")

    report.append("")
    report.append("【跨熊段平均 T+5 IC 排序】")
    report.append("-" * 60)
    report.append(f"{'因子':<14} {'avg_IC':>10} {'avg_IR':>8} {'正IC段数':>10}")
    report.append("-" * 45)

    t5_summary = []
    for factor in FACTOR_COLS:
        ics = []
        irs = []
        pos_count = 0
        for seg_id in all_results:
            if factor in all_results[seg_id]:
                s = all_results[seg_id][factor]["t+5"]
                if s["ic_mean"] is not None:
                    ics.append(s["ic_mean"])
                    irs.append(s["ic_ir"])
                    if s["ic_mean"] > 0:
                        pos_count += 1
        if ics:
            t5_summary.append((factor, sum(ics)/len(ics), sum(irs)/len(irs), pos_count, len(ics)))

    t5_summary.sort(key=lambda x: x[1], reverse=True)
    for f, avg_ic, avg_ir, pos, total in t5_summary:
        report.append(f"{f:<14} {avg_ic:>10.4f} {avg_ir:>8.2f} {pos}/{total}")

    # 各熊段详细TOP因子
    report.append("")
    report.append("【各熊段 T+5 IC TOP 5 正预测力因子】")
    report.append("-" * 60)
    for seg_id in all_results:
        report.append(f"  {seg_id}:")
        t5_sorted = sorted(
            [(f, all_results[seg_id][f]["t+5"]) for f in FACTOR_COLS if all_results[seg_id][f]["t+5"]["ic_mean"] is not None],
            key=lambda x: x[1]["ic_mean"],
            reverse=True,
        )
        for f, s in t5_sorted[:5]:
            report.append(f"    {f:<14} IC={s['ic_mean']:.4f} IR={s['ic_ir']:.2f} LS={s['ls']:.3f}" if s['ls'] else f"    {f:<14} IC={s['ic_mean']:.4f} IR={s['ic_ir']:.2f}")

    # 跨段多空收益
    report.append("")
    report.append("【跨熊段平均 T+5 多空收益 (top10% - bottom10%)】")
    report.append("-" * 60)
    report.append(f"{'因子':<14} {'avg_LS%':>10}")
    report.append("-" * 28)
    ls_summary = []
    for factor in FACTOR_COLS:
        lss = []
        for seg_id in all_results:
            if factor in all_results[seg_id]:
                s = all_results[seg_id][factor]["t+5"]
                if s["ls"] is not None:
                    lss.append(s["ls"])
        if lss:
            ls_summary.append((factor, sum(lss)/len(lss)))
    ls_summary.sort(key=lambda x: x[1], reverse=True)
    for f, avg_ls in ls_summary:
        report.append(f"{f:<14} {avg_ls:>10.3f}")

    report.append("")
    report.append("=" * 80)
    report.append("【结论】")
    report.append("=" * 80)
    # 找跨段正IC因子
    pos_factors = [(f, ic, ir, pos, total) for f, ic, ir, pos, total in t5_summary if ic > 0]
    if pos_factors:
        report.append(f"T+5 跨熊段正IC因子 ({len(pos_factors)} 个):")
        for f, ic, ir, pos, total in pos_factors[:10]:
            report.append(f"  {f}: IC={ic:.4f} IR={ir:.2f} ({pos}/{total}段为正)")
    else:
        report.append("无跨熊段正IC因子")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "bear_factor_ic_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
