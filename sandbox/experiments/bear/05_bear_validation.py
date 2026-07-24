"""阶段5: 2023 样外验证

训练段: 2018+2022 (阶段3 genome 基于此发现)
测试段: 2023 (样外, genome 发现时未用)

检验项:
  1. 2023 段 bear_species T+5 均值 vs v4
  2. 2023 段 T+5 胜率是否 > 45%
  3. genome TOP 组合事件在 2023 段的 IC (重新计算, 检验是否仍正)
  4. 训练段 vs 测试段 T+5 差值 (过拟合判定: 差值 < 0.3% 为稳健)
  5. 若未达标: 精简 genome (stability > 0.6) 重测

输出: bear_validation_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

HOLD_DAYS = [1, 3, 5, 10]


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_genome(stability_threshold: float = 0.0) -> pl.DataFrame:
    path = BEAR_DIR / "bear_combo_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0)
    if stability_threshold > 0:
        genome = genome.filter(pl.col("stability") >= stability_threshold)
    return genome.sort("fitness", descending=True)


def load_cs_year_with_warmup(year: int) -> pl.DataFrame:
    warmup_year = year - 1
    files = []
    for m in [11, 12]:
        f = CS_DAILY_DIR / f"year={warmup_year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    for m in range(1, 13):
        f = CS_DAILY_DIR / f"year={year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    if not files:
        return pl.DataFrame()
    cols = ["symbol", "date"] + FACTOR_COLS
    return pl.read_parquet(files, columns=cols)


def compute_profits_from_close(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    if top20_df.is_empty():
        return pl.DataFrame()

    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )

    df = top20_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )

    for n in HOLD_DAYS:
        target_map = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        df = df.join(target_map, on="didx", how="left")
        df = df.join(
            close_with_idx.select(["symbol", "date", "close"]).rename(
                {"date": "tdate", "close": f"cl_t{n}"}
            ),
            left_on=["symbol", "tdate"], right_on=["symbol", "tdate"], how="left",
        )
        df = df.with_columns(
            ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}")
        )
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])

    return df.drop(["close", "didx"])


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t+{n}"
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0, "win_rate": 0, "count": 0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    return {
        "mean": sum(vals) / len(vals),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


def recompute_genome_ic_2023(genome: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    """在 2023 段重新计算 genome TOP 组合事件的 IC"""
    from trainer.genome.combo_event_engine import ComboEventEngine
    from trainer.genome.single_event_engine import SingleEventEngine, FACTOR_STATES, _ORDERED_FACTORS
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    from trainer.genome.critical_event_engine import CriticalEventEngine

    print("  加载 2023 CS 数据...")
    cs_df = load_cs_year_with_warmup(2023)
    if cs_df.is_empty():
        return pl.DataFrame()

    cs_df = cs_df.filter(
        (pl.col("date") >= date(2023, 1, 1)) & (pl.col("date") <= date(2023, 12, 31))
    )
    print(f"  2023 CS: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    print("  join close + fwd_ret_5d...")
    cs_df = cs_df.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns(
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d")
    )
    cs_df = cs_df.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  有效 fwd_ret_5d: {len(cs_df)} 行")

    # 提取 genome 组件事件
    component_events = set()
    for sig in genome["event_signature"].to_list():
        for part in sig.split("+"):
            component_events.add(part.strip())

    # 计算 3 层事件
    print("  计算 3 层事件...")
    parts = []

    # Layer 1
    single_events = SingleEventEngine.compute_events(cs_df)
    if not single_events.is_empty():
        decoder = {}
        for fid, fname in enumerate(_ORDERED_FACTORS):
            for sidx, sname in enumerate(FACTOR_STATES[fname]):
                sid = fid * 16 + sidx
                decoder[int(sid)] = f"{fname}_{sname}"
        decoder_df = pl.DataFrame([
            {"state_id": k, "event_name": v} for k, v in decoder.items()
        ])
        l1 = single_events.join(decoder_df, on="state_id", how="left")
        l1 = l1.select([pl.col("date"), pl.col("code"), pl.col("event_name")]).unique()
        l1 = l1.filter(pl.col("event_name").is_in(list(component_events)))
        if not l1.is_empty():
            parts.append(l1)
    del single_events
    gc.collect()

    # Layer 2
    enh = EnhancedEventEngine.compute_events(cs_df)
    if not enh.is_empty():
        if "code" in enh.columns and "symbol" not in enh.columns:
            enh = enh.rename({"code": "symbol"})
        event_cols = [c for c in enh.columns if c not in ("date", "symbol")]
        action_cols = [c for c in event_cols if "_to_" in c or "_brk_" in c or "_x_" in c]
        if action_cols:
            long_df = enh.select(["date", "symbol"] + action_cols).melt(
                id_vars=["date", "symbol"], value_vars=action_cols,
                variable_name="event_name", value_name="intensity",
            )
            long_df = long_df.filter(pl.col("intensity") > 0)
            l2 = long_df.select([
                pl.col("date"), pl.col("symbol").alias("code"), pl.col("event_name"),
            ]).unique()
            l2 = l2.filter(pl.col("event_name").is_in(list(component_events)))
            if not l2.is_empty():
                parts.append(l2)
    del enh
    gc.collect()

    # Layer 3
    crit = CriticalEventEngine.compute_events(cs_df)
    if not crit.is_empty():
        l3 = crit.with_columns(
            ("L3_" + pl.col("event_name")).alias("event_name_l3")
        ).select([
            pl.col("date"), pl.col("code"), pl.col("event_name_l3").alias("event_name"),
        ]).unique()
        l3 = l3.filter(pl.col("event_name").is_in(list(component_events)))
        if not l3.is_empty():
            parts.append(l3)
    del crit
    gc.collect()

    if not parts:
        return pl.DataFrame()

    all_events = pl.concat(parts, how="diagonal_relaxed")
    print(f"  2023 事件: {len(all_events)} 行")
    del parts
    gc.collect()

    # Pivot
    events_unique = all_events.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")
    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    # Join fwd_ret_5d
    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"), "date", "fwd_ret_5d",
    ])
    joined = pivoted.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

    # 对每个 genome combo 重新计算 IC
    engine = ComboEventEngine()
    results = []

    for row in genome.iter_rows(named=True):
        sig = row["event_signature"]
        parts_list = [p.strip() for p in sig.split("+")]

        if not all(p in joined.columns for p in parts_list):
            results.append({
                "event_signature": sig,
                "train_ic": row["ic"],
                "test_ic_2023": None,
                "train_fitness": row["fitness"],
                "test_n_support": 0,
            })
            continue

        # 计算 combo AND
        and_expr = pl.lit(True)
        for p in parts_list:
            and_expr = and_expr & pl.col(p)

        joined = joined.with_columns(and_expr.alias("_combo_active"))

        mean_ic, stability, support = engine._compute_rank_ic_with_stability(
            joined, "_combo_active", "fwd_ret_5d"
        )

        results.append({
            "event_signature": sig,
            "train_ic": row["ic"],
            "test_ic_2023": mean_ic,
            "train_fitness": row["fitness"],
            "test_n_support": support,
        })

        joined = joined.drop("_combo_active")

    return pl.DataFrame(results)


def main():
    print("=" * 70)
    print(" 阶段5: 2023 样外验证")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    # 加载 bear_top20 各段
    bear_2018 = pl.read_parquet(str(BEAR_DIR / "bear_top20_bear_2018.parquet")) if (BEAR_DIR / "bear_top20_bear_2018.parquet").exists() else pl.DataFrame()
    bear_2022 = pl.read_parquet(str(BEAR_DIR / "bear_top20_bear_2022.parquet")) if (BEAR_DIR / "bear_top20_bear_2022.parquet").exists() else pl.DataFrame()
    bear_2023 = pl.read_parquet(str(BEAR_DIR / "bear_top20_bear_2023.parquet")) if (BEAR_DIR / "bear_top20_bear_2023.parquet").exists() else pl.DataFrame()

    print(f"bear_2018: {len(bear_2018)} 行")
    print(f"bear_2022: {len(bear_2022)} 行")
    print(f"bear_2023: {len(bear_2023)} 行")

    # 加载 v4 2023 作为基准
    v4_path = PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet"
    v4_2023 = pl.DataFrame()
    if v4_path.exists():
        v4_2023 = pl.read_parquet(str(v4_path)).filter(
            (pl.col("date") >= date(2023, 1, 1)) &
            (pl.col("date") <= date(2023, 12, 31)) &
            (pl.col("rank") <= 20)
        ).select(["date", "symbol", "rank"])
    print(f"v4_2023: {len(v4_2023)} 行")

    # 计算各段 T+N 收益
    print("\n计算 T+N 收益...")
    bear_2023_profit = compute_profits_from_close(bear_2023, close_df)
    v4_2023_profit = compute_profits_from_close(v4_2023, close_df)

    # 训练段 2022 (2018 没有对比基准, 用 2022 代表训练段)
    bear_2022_profit = compute_profits_from_close(bear_2022, close_df)

    # 检验项
    report = []
    report.append("=" * 90)
    report.append(" 熊市物种 2023 样外验证报告")
    report.append("=" * 90)
    report.append("")
    report.append("训练段: 2018+2022 (genome 发现基础)")
    report.append("测试段: 2023 (样外)")
    report.append("")

    # 1. 2023 T+5 均值 vs v4
    report.append("【检验1: 2023 段 T+5 均值 vs v4】")
    bear_s5 = stats_for(bear_2023_profit, 5)
    v4_s5 = stats_for(v4_2023_profit, 5)
    report.append(f"  bear_species T+5: 均值={bear_s5['mean']:.3f}% 胜率={bear_s5['win_rate']:.1f}% 样本={bear_s5['count']}")
    report.append(f"  v4           T+5: 均值={v4_s5['mean']:.3f}% 胜率={v4_s5['win_rate']:.1f}% 样本={v4_s5['count']}")
    excess = bear_s5["mean"] - v4_s5["mean"]
    report.append(f"  超额: {excess:+.3f}%")
    check1_pass = excess > 0
    report.append(f"  检验结果: {'PASS' if check1_pass else 'FAIL'} (bear > v4)")
    report.append("")

    # 2. 2023 T+5 胜率 > 45%
    report.append("【检验2: 2023 段 T+5 胜率 > 45%】")
    check2_pass = bear_s5["win_rate"] > 45
    report.append(f"  bear_species T+5 胜率: {bear_s5['win_rate']:.1f}%")
    report.append(f"  检验结果: {'PASS' if check2_pass else 'FAIL'} (> 45%)")
    report.append("")

    # 3. genome TOP 组合事件 2023 IC
    report.append("【检验3: genome TOP 组合事件 2023 IC】")
    genome = load_genome()
    report.append(f"  Genome: {len(genome)} 个组合事件")

    print("\n重新计算 2023 段 genome IC...")
    ic_results = recompute_genome_ic_2023(genome.head(30), close_df)

    if not ic_results.is_empty():
        valid_ic = ic_results.filter(pl.col("test_ic_2023").is_not_null())
        report.append(f"  可计算 IC 的组合事件: {len(valid_ic)} / {len(ic_results)}")

        positive_ic = valid_ic.filter(pl.col("test_ic_2023") > 0)
        report.append(f"  2023 IC 仍为正: {len(positive_ic)} / {len(valid_ic)} ({len(positive_ic)/len(valid_ic)*100:.1f}%)")

        report.append(f"\n  TOP 15 组合事件 IC 对比 (训练 vs 2023):")
        report.append(f"  {'event_signature':<55} {'train_ic':>10} {'2023_ic':>10} {'方向':>6}")
        report.append(f"  {'-'*55} {'-'*10} {'-'*10} {'-'*6}")
        for row in valid_ic.sort("train_fitness", descending=True).head(15).iter_rows(named=True):
            direction = "一致" if (row["train_ic"] > 0) == (row["test_ic_2023"] > 0) else "反转"
            report.append(f"  {row['event_signature'][:54]:<55} {row['train_ic']:>10.4f} {row['test_ic_2023']:>10.4f} {direction:>6}")

        check3_pass = len(positive_ic) / len(valid_ic) > 0.5
        report.append(f"\n  检验结果: {'PASS' if check3_pass else 'FAIL'} (> 50% 组合事件 IC 仍为正)")
    else:
        report.append("  无法计算 2023 IC (无有效事件)")
        check3_pass = False
    report.append("")

    # 4. 过拟合判定
    report.append("【检验4: 过拟合判定 (训练段 vs 测试段 T+5 差值)】")
    train_s5 = stats_for(bear_2022_profit, 5)
    test_s5 = bear_s5
    diff = abs(train_s5["mean"] - test_s5["mean"])
    report.append(f"  训练段 (2022) T+5: {train_s5['mean']:.3f}%")
    report.append(f"  测试段 (2023) T+5: {test_s5['mean']:.3f}%")
    report.append(f"  差值: {diff:.3f}%")
    check4_pass = diff < 0.3
    report.append(f"  检验结果: {'PASS' if check4_pass else 'FAIL'} (差值 < 0.3% 为稳健)")
    report.append("")

    # 5. 精简 genome 重测 (若未达标)
    all_pass = check1_pass and check2_pass and check3_pass and check4_pass
    if not all_pass:
        report.append("【检验5: 精简 genome (stability > 0.6) 重测】")
        report.append("  原 genome 未全部通过检验, 尝试精简...")
        strict_genome = load_genome(stability_threshold=0.6)
        report.append(f"  精简后 genome: {len(strict_genome)} 个组合事件 (原 {len(genome)})")

        if len(strict_genome) > 0 and not strict_genome.equals(genome):
            report.append(f"  建议: 使用精简 genome 重新运行阶段4a/4b 以验证改善效果")
        else:
            report.append(f"  精简后 genome 为空或与原 genome 相同, 无法进一步优化")
    else:
        report.append("【检验5: 全部检验通过, 无需精简 genome】")

    report.append("")
    report.append("=" * 90)
    report.append("  总结")
    report.append("=" * 90)
    report.append(f"  检验1 (2023 T+5 > v4):       {'PASS' if check1_pass else 'FAIL'}")
    report.append(f"  检验2 (2023 T+5 胜率 > 45%):  {'PASS' if check2_pass else 'FAIL'}")
    report.append(f"  检验3 (>50% IC 仍为正):       {'PASS' if check3_pass else 'FAIL'}")
    report.append(f"  检验4 (过拟合差值 < 0.3%):    {'PASS' if check4_pass else 'FAIL'}")
    report.append(f"  总体: {'全部通过' if all_pass else '部分未通过'}")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "bear_validation_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
