"""bt_buy_recommend_2026 — 2026年1-8月 每日买入推荐策略回测

对每个交易日应用当前买入推荐逻辑:
  准入: 行业势能 q∈[0.5,0.9] (潜力区)
  排序: score = (ind_q×0.6 + con_q×0.4)
  追高: 当日涨幅≥6% 且 非(panic 或 超跌反弹形态) → ⚠️谨慎追高, score×0.7
每日取 topN 作为"买入推荐", 评估 T+5/T+10 等权组合表现 (相对全市场基准超额).

对比:
  A 全部 buy 信号 (不筛选)
  B 潜力区准入 (不排序取全部)
  C 潜力区 + 每日 top10 (排序)
  D 完整逻辑 top5 / top10 / top20

用法: python3 sandbox/experiments/bt_buy_recommend_2026.py [topN]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import polars as pl
from pathlib import Path

BT_PATH = Path("/home/falltree/zt-lab/sandbox/experiments/pattern_advisor_backtest.parquet")
OUT_PATH = Path("/home/falltree/zt-lab/sandbox/experiments/bt_buy_recommend_2026_report.txt")


def load():
    bt = pl.read_parquet(BT_PATH)
    print(f"回测样本: {bt.height} 行, {bt['date'].min()} ~ {bt['date'].max()}")
    return bt


def apply_logic(buy: pl.DataFrame) -> pl.DataFrame:
    """应用当前买入推荐逻辑 (2026-09-06 v2: 强势行业准入 q>=0.5, 高位统一谨慎追高),
    返回带 _final 分 + 判定列的 buy 样本
    """
    ind_q = pl.col("ind_q").cast(pl.Float64, strict=False)
    con_q = pl.col("con_q").cast(pl.Float64, strict=False)
    dr = pl.col("daily_ret").cast(pl.Float64, strict=False)
    return buy.with_columns([
        (ind_q >= 0.5).fill_null(False).alias("_pot"),     # 强势行业准入 (潜力区+过热, 排除弱势)
        (dr >= 0.06).fill_null(False).alias("_hi"),
        (ind_q * 0.6 + con_q * 0.4).fill_null(0.0).alias("_score"),
    ]).with_columns([
        pl.when(pl.col("_hi")).then(0.7).otherwise(1.0).alias("_w"),  # 高位统一谨慎追高降权
    ]).with_columns([
        (pl.col("_score") * pl.col("_w")).alias("_final"),
        pl.when(pl.col("_hi")).then(pl.lit("谨慎追高")).otherwise(pl.lit("正常")).alias("_tag"),
    ])


def daily_top(df: pl.DataFrame, n: int) -> pl.DataFrame:
    """每日按 _final 降序取 topN"""
    return (df.sort(["_final", "confidence"], descending=True)
              .group_by("date", maintain_order=True)
              .head(n))


def eval_group(df: pl.DataFrame, tag: str, out):
    d = df.filter(pl.col("ret_10d").is_not_null())
    n = d.height
    if n == 0:
        out.append(f"{tag}: n=0")
        return None
    t5 = d["ret_5d"].mean()
    t10 = d["ret_10d"].mean()
    ex5 = (d["ret_5d"] - d["bench_5d"]).mean()
    ex10 = (d["ret_10d"] - d["bench_10d"]).mean()
    win10 = (d["ret_10d"] > 0).mean()
    # 每日组合均值 (等权组合视角)
    dg = d.group_by("date").agg([
        pl.col("ret_10d").mean().alias("p10"),
        (pl.col("ret_10d") - pl.col("bench_10d")).mean().alias("px"),
    ])
    port10 = dg["p10"].mean()
    portx = dg["px"].mean()
    port_win = (dg["px"] > 0).mean()
    days = dg.height
    out.append(
        f"{tag:40s} n={n:6d} 天={days:3d} | 个股T5={t5:+.2%} T10={t10:+.2%} 超额10={ex10:+.2%} "
        f"胜率10={win10:.1%} | 组合T10={port10:+.2%} 组合超额={portx:+.2%} 正超额天数={port_win:.1%}"
    )
    return dg


def main():
    topn = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    bt = load()
    buy = bt.filter((pl.col("action") == "buy") & pl.col("ret_10d").is_not_null())
    buy = apply_logic(buy)
    print(f"buy 样本: {buy.height}, 潜力区占比: {(buy['_pot'].sum() / buy.height):.1%}, "
          f"高位占比: {(buy['_hi'].sum() / buy.height):.1%}")

    out = []
    out.append("=" * 100)
    out.append(f"2026年1-8月 每日买入推荐回测 (top{topn})")
    out.append("=" * 100)
    out.append("")

    # A 全部 buy
    eval_group(buy, "A 全部buy信号(不筛选)", out)
    # B 潜力区准入
    eval_group(buy.filter(pl.col("_pot")), "B 潜力区准入(全取)", out)
    # C 潜力区 + topN
    eval_group(daily_top(buy.filter(pl.col("_pot")), topn), f"C 潜力区+每日top{topn}", out)
    # D 完整逻辑(含追高降权) + topN
    eval_group(daily_top(buy.filter(pl.col("_pot")), topn), f"D 完整逻辑+每日top{topn}", out)
    # E 全市场基准参考
    eval_group(bt.filter(pl.col("ret_10d").is_not_null()), "E 全市场(基准)", out)

    out.append("")
    out.append("-" * 100)
    out.append("月度分解 (D: 潜力区+完整逻辑 topN)")
    out.append("-" * 100)
    dtop = daily_top(buy.filter(pl.col("_pot")), topn)
    for m in range(1, 9):
        sub = dtop.filter(pl.col("date").dt.month() == m)
        if sub.height:
            eval_group(sub, f"  2026-{m:02d}月", out)

    out.append("")
    out.append("-" * 100)
    out.append("条件分档 (buy 信号内部)")
    out.append("-" * 100)
    eval_group(buy.filter(pl.col("_pot")), "  潜力区(行业q0.5-0.9)", out)
    eval_group(buy.filter(pl.col("ind_q").cast(pl.Float64) > 0.9), "  过热行业(q>0.9)", out)
    eval_group(buy.filter(pl.col("ind_q").cast(pl.Float64) < 0.5), "  弱势行业(q<0.5)", out)
    eval_group(buy.filter(pl.col("_tag") == "强势延续"), "  高位·强势延续", out)
    eval_group(buy.filter(pl.col("_tag") == "谨慎追高"), "  高位·谨慎追高", out)
    eval_group(buy.filter(pl.col("_tag") == "正常"), "  非高位·正常", out)
    for p in ["PT_OVERSOLD_BOUNCE", "PT_RANGE_LAUNCH", "PT_V_REVERSAL", "PT_CONTRARIAN", "PT_VOL_BREAKOUT"]:
        eval_group(buy.filter(pl.col("pattern") == p), f"  形态 {p}", out)

    out.append("")
    out.append("-" * 100)
    out.append("regime 分档 (潜力区 buy)")
    out.append("-" * 100)
    pot = buy.filter(pl.col("_pot"))
    for rg in ["bull", "sideways", "bear", "panic"]:
        eval_group(pot.filter(pl.col("regime") == rg), f"  {rg}", out)

    report = "\n".join(out)
    print()
    print(report)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(f"\n报告: {OUT_PATH}")


if __name__ == "__main__":
    main()
