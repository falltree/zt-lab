"""诊断2: 用「分组区分度」评估方向预测器 (对三分类命中率更敏感)

核心: 预测器把样本分成 涨/跌 两档 (丢弃不明确的横盘), 检查两档未来的
  mean excess 是否显著分离 (涨档 excess 应 > 跌档). 这才是方向预测的决策价值.

指标:
  - up_cut_mean: 预测涨档的 mean excess ( >0 且显著高于 dn 档 才有用 )
  - dn_cut_mean: 预测跌档的 mean excess ( <0 才有风控价值 )
  - spread = up_mean - dn_mean (越大越好)
  - 同时报 涨档/跌档 的样本占比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
from datetime import date

import polars as pl

BT = "sandbox/experiments/pattern_advisor_backtest.parquet"
PRIOR_START, PRIOR_END = date(2022, 1, 1), date(2025, 12, 31)
TEST_START, TEST_END = date(2026, 1, 1), date(2026, 8, 31)
TH = 0.03
MIN_N = 50

from sandbox.experiments.board_context import load_index_series


def main():
    df = pl.read_parquet(BT)
    df = df.filter(pl.col("ret_10d").is_not_null() & pl.col("bench_10d").is_not_null())
    df = df.with_columns([
        (pl.col("ret_10d") - pl.col("bench_10d")).alias("excess"),
        pl.col("date").cast(pl.Date).alias("dt"),
    ])

    idx = load_index_series(date(2021, 12, 1), date(2026, 9, 5))
    sh = idx.filter(pl.col("index_code") == "999999").sort("date").with_columns([
        (pl.col("close") / pl.col("close").shift(5) - 1.0).alias("mkt_ret5"),
    ]).select(["date", "mkt_ret5"])
    df = df.join(sh, on="date", how="left")

    df = df.with_columns([
        pl.when(pl.col("ind_q").is_not_null())
          .then(pl.col("ind_q").qcut(4, labels=["q0", "q1", "q2", "q3"]))
          .otherwise(pl.lit("na")).alias("ind_q_b"),
        pl.when(pl.col("ind_trend_score").is_not_null())
          .then(pl.col("ind_trend_score").qcut(3, labels=["t0", "t1", "t2"]))
          .otherwise(pl.lit("na")).alias("ind_t_b"),
        pl.when(pl.col("daily_ret").is_not_null())
          .then(pl.col("daily_ret").qcut(5, labels=["r0", "r1", "r2", "r3", "r4"]))
          .otherwise(pl.lit("na")).alias("dayr_b"),
        pl.when(pl.col("mkt_ret5").is_not_null() & (pl.col("mkt_ret5") > 0.0)).then(pl.lit("up"))
          .when(pl.col("mkt_ret5").is_not_null() & (pl.col("mkt_ret5") < 0.0)).then(pl.lit("dn"))
          .otherwise(pl.lit("na")).alias("mkt5_b"),
    ])

    prior = df.filter((pl.col("dt") >= PRIOR_START) & (pl.col("dt") <= PRIOR_END))
    test = df.filter((pl.col("dt") >= TEST_START) & (pl.col("dt") <= TEST_END)) \
             .filter(pl.col("excess").is_not_null())

    candidates = [
        ("A 形态×regime", ["pattern", "regime"]),
        ("B +行业趋势", ["pattern", "regime", "ind_t_b"]),
        ("C +行业势能", ["pattern", "regime", "ind_q_b"]),
        ("D +当日动量", ["pattern", "regime", "dayr_b"]),
        ("E +市场动量", ["pattern", "regime", "mkt5_b"]),
        ("F 全局分类", []),
    ]

    def fit_map(train, feats):
        m = {}
        for row in train.group_by(feats).agg(pl.col("excess")).iter_rows(named=True):
            key = tuple(row[f] for f in feats)
            exc = pl.Series(row["excess"])
            if exc.len() < MIN_N:
                continue
            m[key] = float(exc.mean())
        return m

    def apply_pred(testp, feats, mp, thr=0.01):
        """预测涨档=cell均值超+thr, 跌档=cell均值低于-thr, 其余=横(弃)"""
        preds, keep = [], []
        for row in testp.iter_rows(named=True):
            key = tuple(row[f] for f in feats)
            mu = mp.get(key, 0.0)
            if mu > thr:
                preds.append("up"); keep.append(True)
            elif mu < -thr:
                preds.append("dn"); keep.append(True)
            else:
                preds.append("fl"); keep.append(False)
        return preds, keep

    print("=" * 78)
    print("方向预测器分组区分度 (2026-01~08)  — 预测涨档 vs 跌档 未来excess分离")
    print(f"{'候选':20s} {'涨档excess':>10s} {'跌档excess':>10s} {'价差spread':>10s} {'涨/跌样本占比':>14s}")
    print("-" * 78)

    for name, feats in candidates:
        if feats:
            mp = fit_map(prior, feats)
            # 逐行预测 (对齐 test 全样本)
            preds = [mp.get(tuple(r[f] for f in feats), 0.0) for r in test.iter_rows(named=True)]
            preds = pl.Series(preds)
            keep = preds.map_elements(lambda x: ("up" if x > 0.01 else ("dn" if x < -0.01 else "fl")),
                                      return_dtype=pl.Utf8)
        else:
            preds = pl.Series([float(prior["excess"].mean())] * test.height)
            keep = pl.Series(["up"] * test.height)
        # 统一对齐掩码
        keep_bool = keep.is_in(["up", "dn"])
        t = test.filter(keep_bool)
        k = keep.filter(keep_bool)
        n_up = int((k == "up").sum()); n_dn = int((k == "dn").sum())
        up_m = float(t.filter(k == "up")["excess"].mean()) if n_up else float("nan")
        dn_m = float(t.filter(k == "dn")["excess"].mean()) if n_dn else float("nan")
        spread = up_m - dn_m
        up_ok = float((t.filter(k == "up")["excess"] > 0).mean()) if n_up else float("nan")
        dn_ok = float((t.filter(k == "dn")["excess"] < 0).mean()) if n_dn else float("nan")
        tag = f"{n_up/test.height:.0%}/{n_dn/test.height:.0%}"
        extra = f"  [涨档>0率{up_ok:.0%} 跌档<0率{dn_ok:.0%}]"
        print(f"{name:20s} {up_m:+10.3f} {dn_m:+10.3f} {spread:10.3f} {tag}{extra}")


if __name__ == "__main__":
    main()