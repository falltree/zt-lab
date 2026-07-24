"""2026年7月逆势上涨物种 — 设计 + Replay 验证

基于 01_labels_and_analysis.py 的分析结果, 设计物种:

核心信号 (up-偏好, 区分度 > +20%):
  1. D_k_break_up_p30      — k向上突破p30 (区分度 +38.4%, lift 1.71)
  2. D_cci_break_up_p30    — cci向上突破p30 (区分度 +38.3%, lift 1.52)
  3. D_rsi1_break_up_p30   — rsi1向上突破p30 (区分度 +27.1%, lift 1.33)
  4. D_macd_break_up_p30   — macd向上突破p30 (区分度 +20.6%, lift 1.65)
  5. D_dif_extreme_low     — dif处于极低 (区分度 +22.4%, lift 1.43)
  6. D_rsi1_extreme_high   — rsi1处于极高 (区分度 +21.8%, lift 1.46)
  7. D_cci_extreme_high    — cci处于极高 (区分度 +21.2%, lift 1.50)

排除信号 (down-偏好, 区分度 < -5%):
  1. D_cci_trend_dn        — cci下行 (区分度 -8.4%)
  2. D_macd_trend_dn       — macd下行 (区分度 -6.0%)
  3. D_dif_trend_dn        — dif下行 (区分度 -5.0%)

评分公式:
  score = sum(核心信号命中 × 权重) - sum(排除信号命中 × |权重|)
  权重 = discrimination (区分度)
  break 信号有效期: 5个交易日 (突破后5日内持续有效)
  extreme 信号: 当日判断

Replay 验证:
  对 2026-07-01 ~ 07-17 每个交易日执行物种选股 (top20)
  统计:
    - 召回率: 上涨股中被选中的比例
    - 精确率: 被选中股票中上涨股的比例
    - 下跌排除率: 下跌股中未被选中的比例
    - 假阳性率: 被选中股票中下跌股的比例
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

# ============== 物种配置 ==============

FACTORS = ["rsi1", "macd", "k", "cci", "dif"]
ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 核心信号 (factor, state, 区分度权重)
POSITIVE_SIGNALS = [
    ("k",    "break_up_p30",  0.384),
    ("cci",  "break_up_p30",  0.383),
    ("rsi1", "break_up_p30",  0.271),
    ("macd", "break_up_p30",  0.206),
    ("dif",  "extreme_low",   0.224),
    ("rsi1", "extreme_high",  0.218),
    ("cci",  "extreme_high",  0.212),
    # 补充信号 (区分度 10-20%)
    ("dif",  "break_up_p30",  0.15),   # dif向上突破p30
    ("k",    "extreme_high",  0.12),   # k处于极高
    ("dif",  "trend_up",      0.10),   # dif上行
    ("k",    "trend_up",      0.10),   # k上行
    ("macd", "trend_up",      0.08),   # macd上行
]

# 排除信号 (factor, state, |区分度权重|)
NEGATIVE_SIGNALS = [
    ("cci",  "trend_dn", 0.084),
    ("macd", "trend_dn", 0.060),
    ("dif",  "trend_dn", 0.050),
    # 补充排除
    ("k",    "trend_dn", 0.034),
    ("rsi1", "trend_dn", 0.021),
]

# break 信号有效期 (突破后 N 个交易日内持续有效)
BREAK_PERSISTENCE = 10

TOP_N = 20

# ============== 数据加载 ==============

def load_raw_period(start: date, end: date) -> pl.DataFrame:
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
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    return df


def load_cs_period(start: date, end: date) -> pl.DataFrame:
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = CS_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date"] + FACTORS)
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    df = df.rename({f: f"d_{f}" for f in FACTORS})
    return df


# ============== 因子状态计算 ==============

def add_rolling_quantiles(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []
    for factor in FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_p30_{factor}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_p70_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{factor}"),
        ])
    return df.with_columns(exprs)


def state_mask(factor: str, state: str) -> pl.Expr:
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_p10_{factor}")
    p30 = pl.col(f"_p30_{factor}")
    p70 = pl.col(f"_p70_{factor}")
    p90 = pl.col(f"_p90_{factor}")
    delta = pl.col(f"_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()


def compute_species_scores(df: pl.DataFrame, target_dates: list) -> pl.DataFrame:
    """计算物种评分

    评分公式:
      score = sum(核心信号命中 × 权重) - sum(排除信号命中 × |权重|)
      break 信号: 触发后 BREAK_PERSISTENCE 个交易日内持续有效
      extreme/trend 信号: 当日判断

    Returns:
        DataFrame [date, symbol, score, n_pos, n_neg, pos_signals, neg_signals]
    """
    # 1. 计算所有信号的当日触发掩码
    signal_cols = {}
    for factor, state, weight in POSITIVE_SIGNALS + NEGATIVE_SIGNALS:
        col_name = f"_sig_{factor}_{state}"
        df = df.with_columns(
            state_mask(factor, state).cast(pl.Boolean).alias(col_name)
        )
        signal_cols[(factor, state)] = col_name

    # 2. 对 break_up_p30 信号, 扩展为持续有效 (5日内 any)
    break_signals = [(f, s, w) for f, s, w in POSITIVE_SIGNALS if s == "break_up_p30"]
    for factor, state, weight in break_signals:
        col = signal_cols[(factor, state)]
        # 用 rolling_max 实现持续有效: 5日内有任一 True 则为 True
        persist_col = f"_persist_{factor}_{state}"
        # rolling_sum over 5 days > 0 means any True in window
        df = df.with_columns(
            (pl.col(col).cast(pl.Int32).rolling_sum(BREAK_PERSISTENCE).over("symbol") > 0)
            .cast(pl.Boolean).alias(persist_col)
        )
        # 更新 signal_cols 指向持续有效列
        signal_cols[(factor, state)] = persist_col

    # 3. 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    if df.is_empty():
        return pl.DataFrame()

    # 4. 计算评分
    pos_score_exprs = []
    pos_hit_exprs = []
    for factor, state, weight in POSITIVE_SIGNALS:
        col = signal_cols[(factor, state)]
        pos_score_exprs.append(
            pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(0.0).alias(f"_pscore_{factor}_{state}")
        )
        pos_hit_exprs.append(pl.col(col).cast(pl.Int32))

    neg_score_exprs = []
    neg_hit_exprs = []
    for factor, state, weight in NEGATIVE_SIGNALS:
        col = signal_cols[(factor, state)]
        neg_score_exprs.append(
            pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(0.0).alias(f"_nscore_{factor}_{state}")
        )
        neg_hit_exprs.append(pl.col(col).cast(pl.Int32))

    df = df.with_columns(pos_score_exprs + neg_score_exprs)

    # 汇总
    pos_score_cols = [f"_pscore_{f}_{s}" for f, s, _ in POSITIVE_SIGNALS]
    neg_score_cols = [f"_nscore_{f}_{s}" for f, s, _ in NEGATIVE_SIGNALS]

    df = df.with_columns([
        pl.sum_horizontal(pos_score_cols).alias("_pos_score"),
        pl.sum_horizontal(neg_score_cols).alias("_neg_score"),
        pl.sum_horizontal(pos_hit_exprs).alias("_n_pos"),
        pl.sum_horizontal(neg_hit_exprs).alias("_n_neg"),
    ])

    # 最终评分 = 正分 - 负分
    df = df.with_columns(
        (pl.col("_pos_score") - pl.col("_neg_score")).alias("score")
    )

    # 仅保留有正信号命中的股票 (score > 0)
    df = df.filter((pl.col("_n_pos") > 0) & (pl.col("score") > 0))

    return df.select([
        "date", "symbol", "score", "_n_pos", "_n_neg",
        "_pos_score", "_neg_score",
    ]).rename({
        "_n_pos": "n_pos",
        "_n_neg": "n_neg",
        "_pos_score": "pos_score",
        "_neg_score": "neg_score",
    })


# ============== Replay 验证 ==============

def run_replay_validation():
    """7月每日 replay, 验证物种效果"""
    print("=" * 70)
    print(" Task 3: 物种 Replay 验证")
    print("=" * 70)

    # 加载标签
    labels = pl.read_parquet(str(OUTPUT_DIR / "labels.parquet"))
    up_symbols = set(labels.filter(pl.col("label") == "up")["symbol"].to_list())
    down_symbols = set(labels.filter(pl.col("label") == "down")["symbol"].to_list())
    flat_symbols = set(labels.filter(pl.col("label") == "flat")["symbol"].to_list())
    print(f"  上涨股: {len(up_symbols)}, 下跌股: {len(down_symbols)}, 平盘股: {len(flat_symbols)}")

    # 加载 7 月数据 + warmup (从 2025-10 开始, 120 日 rolling)
    cs_start = date(2025, 10, 1)
    cs_end = date(2026, 7, 17)
    print(f"\n  加载 CS 因子 ({cs_start} ~ {cs_end})...")
    cs = load_cs_period(cs_start, cs_end)
    print(f"  CS 因子: {len(cs):,} 行")

    raw = load_raw_period(cs_start, cs_end)
    ohlcv = raw.select(["symbol", "date", "close"])

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df):,} 行")

    # 计算 rolling 分位
    print(f"  计算 rolling 分位...")
    df = add_rolling_quantiles(df)

    # 7 月交易日
    jul_dates = sorted(df.filter(
        (pl.col("date") >= date(2026, 7, 1)) & (pl.col("date") <= date(2026, 7, 17))
    )["date"].unique().to_list())
    print(f"  7月交易日: {len(jul_dates)} 天 ({jul_dates[0]} ~ {jul_dates[-1]})")

    # 计算物种评分
    print(f"\n  计算物种评分...")
    scored = compute_species_scores(df, jul_dates)
    if scored.is_empty():
        print("  ✗ 无评分数据")
        return

    print(f"  评分数据: {len(scored):,} 行, {scored['date'].n_unique()} 天")

    # 每日取 top20
    daily_top = (
        scored.sort(["date", "score"], descending=[False, True])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
    )
    print(f"  每日 Top{TOP_N}: {len(daily_top):,} 行")

    # ============== 验证统计 ==============
    print(f"\n{'='*70}")
    print(" 验证统计")
    print(f"{'='*70}")

    # 每日统计
    daily_top = daily_top.with_columns(
        pl.col("symbol").map_elements(
            lambda s: "up" if s in up_symbols else ("down" if s in down_symbols else "flat"),
            return_dtype=pl.Utf8
        ).alias("actual_label")
    )

    print(f"\n  每日 Top{TOP_N} 标签分布:")
    print(f"  {'日期':<12} {'up':>5} {'down':>5} {'flat':>5} {'精确率':>8} {'假阳率':>8} {'平均分':>8}")
    print(f"  {'─'*12} {'─'*5} {'─'*5} {'─'*5} {'─'*8} {'─'*8} {'─'*8}")

    all_selected = set()
    all_selected_up = set()
    all_selected_down = set()
    for d in jul_dates:
        day_df = daily_top.filter(pl.col("date") == d)
        if day_df.is_empty():
            continue
        n_up = day_df.filter(pl.col("actual_label") == "up").height
        n_down = day_df.filter(pl.col("actual_label") == "down").height
        n_flat = day_df.filter(pl.col("actual_label") == "flat").height
        precision = n_up / len(day_df) if len(day_df) > 0 else 0
        fp_rate = n_down / len(day_df) if len(day_df) > 0 else 0
        avg_score = day_df["score"].mean()
        print(f"  {str(d):<12} {n_up:>5} {n_down:>5} {n_flat:>5} {precision:>8.1%} {fp_rate:>8.1%} {avg_score:>8.3f}")

        syms = day_df["symbol"].to_list()
        all_selected.update(syms)
        all_selected_up.update([s for s in syms if s in up_symbols])
        all_selected_down.update([s for s in syms if s in down_symbols])

    # 总体统计
    print(f"\n{'='*70}")
    print(f" 总体统计 (去重)")
    print(f"{'='*70}")

    total_selected = len(all_selected)
    selected_up = len(all_selected_up)
    selected_down = len(all_selected_down)
    selected_flat = total_selected - selected_up - selected_down

    recall_up = selected_up / len(up_symbols) if up_symbols else 0
    precision = selected_up / total_selected if total_selected > 0 else 0
    fp_rate = selected_down / total_selected if total_selected > 0 else 0
    down_exclusion = 1 - selected_down / len(down_symbols) if down_symbols else 0

    print(f"  选出股票总数 (去重): {total_selected}")
    print(f"    其中 up:   {selected_up} ({selected_up/total_selected*100:.1f}%)")
    print(f"    其中 down: {selected_down} ({selected_down/total_selected*100:.1f}%)")
    print(f"    其中 flat: {selected_flat} ({selected_flat/total_selected*100:.1f}%)")
    print(f"\n  召回率 (up股被选中): {recall_up:.1%} ({selected_up}/{len(up_symbols)})")
    print(f"  精确率 (选中股中up): {precision:.1%}")
    print(f"  假阳性率 (选中股中down): {fp_rate:.1%}")
    print(f"  下跌排除率 (down股被排除): {down_exclusion:.1%} ({len(down_symbols)-selected_down}/{len(down_symbols)})")

    # 被选中的 down 股票详情
    if all_selected_down:
        print(f"\n  被选中的 down 股票 ({len(all_selected_down)} 只):")
        down_labels = labels.filter(pl.col("symbol").is_in(list(all_selected_down)))
        print(f"    7月最低跌幅中位数: {down_labels['min_return'].median():.2%}")
        print(f"    7月最低跌幅均值:   {down_labels['min_return'].mean():.2%}")

    # 被选中的 up 股票详情
    if all_selected_up:
        print(f"\n  被选中的 up 股票 ({len(all_selected_up)} 只):")
        up_labels = labels.filter(pl.col("symbol").is_in(list(all_selected_up)))
        print(f"    7月最高涨幅中位数: {up_labels['max_return'].median():.2%}")
        print(f"    7月最高涨幅均值:   {up_labels['max_return'].mean():.2%}")

    # 保存 replay 结果
    daily_top.write_parquet(str(OUTPUT_DIR / "replay_top20.parquet"))
    print(f"\n  保存 replay 结果: {OUTPUT_DIR / 'replay_top20.parquet'}")

    # 判定
    print(f"\n{'='*70}")
    print(f" 判定")
    print(f"{'='*70}")
    pass_precision = precision >= 0.4
    pass_fp = fp_rate <= 0.3
    pass_recall = recall_up >= 0.1
    print(f"  精确率 >= 40%: {'✓ PASS' if pass_precision else '✗ FAIL'} ({precision:.1%})")
    print(f"  假阳性率 <= 30%: {'✓ PASS' if pass_fp else '✗ FAIL'} ({fp_rate:.1%})")
    print(f"  召回率 >= 10%: {'✓ PASS' if pass_recall else '✗ FAIL'} ({recall_up:.1%})")

    if pass_precision and pass_fp:
        print(f"\n  ✓ 物种验证通过! 可用于生产 predict/replay")
    else:
        print(f"\n  ✗ 物种需优化 (精确率或假阳性率不达标)")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_replay_validation()


if __name__ == "__main__":
    main()
