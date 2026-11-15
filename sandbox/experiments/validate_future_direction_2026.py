"""验证「个股未来10日走势方向预测」在 2026年1-8月 的准确度

前视分离:
  - 先验(prediction): 2022-01-01 ~ 2025-12-31, 按 (pattern, regime) 聚合:
      用超额(ret_10d - bench_10d) clip ±3% 分 涨/横/跌三档, 主方向=占比最高档
  - 测试(validation): 2026-01-01 ~ 2026-08-31, 每样本按其 (pattern, regime) 取先验主方向为预测,
      与实际方向(同阈值)对比, 评估命中率

判定标准与 Web `_pattern_future` 完全一致:
  涨(跑赢) = excess>+3%; 横(跟随)=|excess|<=3%; 跌(跑输)=excess<-3%
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
from collections import defaultdict
from datetime import date

import polars as pl

BT = "sandbox/experiments/pattern_advisor_backtest.parquet"
PRIOR_START = date(2022, 1, 1)
PRIOR_END = date(2025, 12, 31)
TEST_START = date(2026, 1, 1)
TEST_END = date(2026, 8, 31)
TH = 0.03  # ±3% 显著阈值
MIN_N = 30  # 先验最小样本

DIR_ZH = {"up": "涨", "flat": "横", "down": "跌"}


def classify(exc: pl.Series, th: float):
    up = float((exc > th).mean())
    down = float((exc < -th).mean())
    flat = 1.0 - up - down
    if up >= down and up >= flat:
        return up, flat, down, "up"
    if down >= up and down >= flat:
        return up, flat, down, "down"
    return up, flat, down, "flat"


def main():
    df = pl.read_parquet(BT)
    df = df.filter(pl.col("ret_10d").is_not_null() & pl.col("bench_10d").is_not_null())
    df = df.with_columns([
        (pl.col("ret_10d") - pl.col("bench_10d")).alias("excess"),
        pl.col("date").cast(pl.Date).alias("dt"),
    ])

    prior = df.filter((pl.col("dt") >= PRIOR_START) & (pl.col("dt") <= PRIOR_END))
    test = df.filter((pl.col("dt") >= TEST_START) & (pl.col("dt") <= TEST_END))

    # ---- 先验: (pattern, regime) -> 主方向 ----
    prior_idx = defaultdict(dict)  # (pattern,regime) -> {'dir','n','up','flat','down'}
    for row in prior.select(["pattern", "regime", "excess"]).group_by(["pattern", "regime"]).agg(
        pl.col("excess")
    ).iter_rows(named=True):
        pat, reg = row["pattern"], row["regime"]
        exc = pl.Series(row["excess"])
        if exc.len() < MIN_N:
            continue
        up, flat, down, d = classify(exc, TH)
        prior_idx[(pat, reg)] = {"dir": d, "n": exc.len(), "up": up, "flat": flat, "down": down}

    # ---- 测试: 应用先验预测 ----
    rows_out = []
    covered = prior_covered = 0
    for (pat, reg, dt, exc) in test.select(["pattern", "regime", "dt", "excess"]).iter_rows():
        key = (pat, reg)
        if key not in prior_idx:
            continue
        pred = prior_idx[key]["dir"]
        # 实际方向
        if exc > TH:
            actual = "up"
        elif exc < -TH:
            actual = "down"
        else:
            actual = "flat"
        rows_out.append((pat, reg, pred, actual))
        covered += 1
    prior_covered = covered

    if not rows_out:
        print("无匹配样本")
        return

    out = pl.DataFrame(
        rows_out, schema=["pattern", "regime", "pred", "actual"], orient="row"
    )
    total = out.height
    n_dir = out.filter(pl.col("pred") == pl.col("actual")).height
    acc = n_dir / total

    # 三分类方向命中 (含次要两种也算对 = 因为预测是主方向, 命中=实际=主方向)
    # 按主方向分组的实际分布
    print("=" * 72)
    print("个股未来10日走势方向预测 — 2026年1-8月验证")
    print(f"先验窗口: {PRIOR_START} ~ {PRIOR_END} | 验证窗口: {TEST_START} ~ {TEST_END}")
    print(f"覆盖样本: {total:,} (先验样本层 {len(prior_idx)})")
    print(f"\n【整体】主方向命中率 = {n_dir:,}/{total:,} = {acc:.2%}")
    # 随机基线: 每个预测方向的实际基准概率
    print("\n各预测方向的准确率 (预测=实际主方向):")
    g = out.group_by("pred").agg(
        pl.len().alias("n_total"),
        (pl.col("actual") == pl.col("pred")).mean().alias("hit"),
    ).sort("pred")
    for r in g.iter_rows(named=True):
        print(f"  predict[{DIR_ZH[r['pred']]}]: 命中率 {r['hit']:.2%}  (n={r['n_total']:,})")

    # 按 regime
    print("\n按 regime:")
    g2 = out.group_by("regime").agg(
        pl.len().alias("n"),
        (pl.col("actual") == pl.col("pred")).mean().alias("hit"),
    ).sort("regime")
    for r in g2.iter_rows(named=True):
        print(f"  {r['regime']:9s}: 命中率 {r['hit']:.2%}  (n={r['n']:,})")

    # 按 pattern
    print("\n按形态(样本>=500):")
    g3 = out.with_columns((pl.col("actual") == pl.col("pred")).alias("hit")).group_by(
        "pattern"
    ).agg(pl.len().alias("n"), pl.col("hit").mean().alias("hit")).filter(
        pl.col("n") >= 500
    ).sort("n", descending=True)
    for r in g3.iter_rows(named=True):
        print(f"  {r['pattern']:22s}: 命中率 {r['hit']:.2%}  (n={r['n']:,})")

    # 混淆关注: 预测上涨但实际下跌的比例(风险)
    print("\n关键风险检验 (预测偏涨但实际走弱):")
    g4 = out.group_by("pred").agg(
        pl.len().alias("n"),
        (pl.col("actual") == "down").mean().alias("actual_down"),
        (pl.col("actual") == "up").mean().alias("actual_up"),
    ).sort("pred")
    for r in g4.iter_rows(named=True):
        print(f"  predict[{DIR_ZH[r['pred']]}]: 实际下跌 {r['actual_down']:.2%} / 实际上涨 {r['actual_up']:.2%}  (n={r['n']:,})")

    # ---- 对照: 2026年段自身主方向(事后最优)作为基线 ----
    # 若先验命中率显著低于"用验证期自身主方向"的命中, 说明形状-方向关系已漂移
    test_idx = defaultdict(dict)
    for row in test.select(["pattern", "regime", "excess"]).group_by(["pattern", "regime"]).agg(
        pl.col("excess")
    ).iter_rows(named=True):
        pat, reg = row["pattern"], row["regime"]
        exc = pl.Series(row["excess"])
        if exc.len() < MIN_N:
            continue
        up, flat, down, d = classify(exc, TH)
        test_idx[(pat, reg)] = {"dir": d, "n": exc.len()}

    rows_base = []
    for (pat, reg, pred, actual) in out.select(["pattern", "regime", "pred", "actual"]).iter_rows():
        key = (pat, reg)
        if key not in test_idx:
            continue
        # '事后最优'=验证期该(pat,regime)实际主方向
        baseline = test_idx[key]["dir"]
        rows_base.append((pat, reg, pred, actual, baseline))
    out_b = pl.DataFrame(
        rows_base, schema=["pattern", "regime", "pred", "actual", "baseline"], orient="row"
    )
    n_b = out_b.height
    hit_prior = (out_b["actual"] == out_b["pred"]).mean()
    hit_base = (out_b["actual"] == out_b["baseline"]).mean()
    print("\n" + "=" * 72)
    print("对照: 先验预测 vs 验证期自身主方向(事后最优上限)")
    print(f"  先验预测命中率 : {hit_prior:.2%}")
    print(f"  事后最优上限   : {hit_base:.2%}  (用2026实际主方向, 供参考上限)")
    print(f"  样本 n = {n_b:,}")

    # 随机基线: 全样本实际方向众数占比 (多数类基线)
    maj = max(
        (out["actual"] == "up").mean(),
        (out["actual"] == "flat").mean(),
        (out["actual"] == "down").mean(),
    )
    print(f"  多数类基线(全猜最频繁方向): {maj:.2%}")

    # 汇总写入报告
    report = (f"【个股未来10日方向预测 2026年1-8月验证】\n"
              f"先验窗口: {PRIOR_START} ~ {PRIOR_END}, 验证窗口: {TEST_START} ~ {TEST_END}\n"
              f"覆盖样本: {total:,}\n\n"
              f"整体主方向命中率     : {acc:.2%}\n"
              f"多数类基线(猜最频方向): {maj:.2%}\n"
              f"事后最优上限(2026自身): {hit_base:.2%}\n\n"
              f"结论: 先验命中率 vs 多数类基线 / 事后上限 的差距, 反映历史(2022-2025)形态/方向关系对2026的预测力")
    with open("sandbox/experiments/validate_future_direction_2026_report.txt", "w") as f:
        f.write(report + "\n")
    print("\n报告已写入 sandbox/experiments/validate_future_direction_2026_report.txt")


if __name__ == "__main__":
    main()