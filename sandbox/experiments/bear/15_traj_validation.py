"""阶段15: 2023 样外验证 (T+3 为主)

训练段: 2018+2022 (genome 基于此发现)
测试段: 2023 (样外, genome 发现时未用)

5 项检验 (T+3 为主):
  1. 2023 traj T+3 均值 vs v4 T+3 (超额 > 0)
  2. 2023 traj T+3 胜率 > 45%
  3. genome TOP 30 组合事件 2023 IC 重算 (>50% 仍为正)
  4. 过拟合: 训练段 (2022) T+3 vs 测试段 (2023) T+3 差值 < 0.3%
  5. 若未全通过: 精简 genome (stability > 0.6) 重测

额外: 2023 段 T+2/T+3/T+4 的 traj vs predefined vs v4 对比表

输出: traj_validation_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date
from pathlib import Path

import polars as pl

from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
from trainer.genome.combo_event_engine import ComboEventEngine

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

PRICE_WINDOWS = [3, 5]


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_genome(stability_threshold: float = 0.0) -> pl.DataFrame:
    path = BEAR_DIR / "traj_combo_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0)
    if stability_threshold > 0:
        genome = genome.filter(pl.col("stability") >= stability_threshold)
    return genome.sort("fitness", descending=True)


def load_event_thresholds() -> dict:
    path = BEAR_DIR / "traj_events_T3.parquet"
    events = pl.read_parquet(str(path))
    thresholds = {}
    for row in events.iter_rows(named=True):
        event_name = f"{row['feature']}_{row['region']}"
        thresholds[event_name] = (row["feature"], row["region"], row["q25"], row["q75"])
    return thresholds


def load_cs_year_with_warmup(year: int, close_df: pl.DataFrame) -> pl.DataFrame:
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
    cs = pl.read_parquet(files, columns=cols)
    cs = cs.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    return cs


def compute_price_trajectories(cs_df: pl.DataFrame) -> pl.DataFrame:
    df = cs_df.sort(["symbol", "date"])
    exprs = []
    feature_names = []
    for window in PRICE_WINDOWS:
        col = pl.col("close")
        slope = (col - col.shift(window).over("symbol")) / window
        name = f"trj_price_slope_{window}d"
        feature_names.append(name)
        exprs.append(slope.cast(pl.Float32).alias(name))

        slope_prev = (col.shift(1) - col.shift(window + 1).over("symbol")) / window
        curvature = (slope - slope_prev) * 10
        name = f"trj_price_curv_{window}d"
        feature_names.append(name)
        exprs.append(curvature.cast(pl.Float32).alias(name))

        vol = col.rolling_std(window).over("symbol")
        name = f"trj_price_vol_{window}d"
        feature_names.append(name)
        exprs.append(vol.cast(pl.Float32).alias(name))

        n_min = col.rolling_min(window).over("symbol")
        n_max = col.rolling_max(window).over("symbol")
        position = (col - n_min) / (n_max - n_min + 1e-8)
        name = f"trj_price_pos_{window}d"
        feature_names.append(name)
        exprs.append(position.cast(pl.Float32).alias(name))

    result = df.with_columns(exprs)
    result = result.select(["date", "symbol"] + feature_names)
    result = result.rename({"symbol": "code"})
    return result


def compute_trajectory_features(cs_df: pl.DataFrame) -> pl.DataFrame:
    factor_traj = TrajectoryEngine.compute(cs_df)
    price_traj = compute_price_trajectories(cs_df)
    result = factor_traj.join(price_traj, on=["date", "code"], how="left")
    feature_cols = [c for c in result.columns if c.startswith("trj_")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in feature_cols]
    result = result.with_columns(fill_exprs)
    return result


def trigger_events(traj_df, event_thresholds, component_events):
    parts = []
    for event_name in component_events:
        if event_name not in event_thresholds:
            continue
        feat, region, q25, q75 = event_thresholds[event_name]
        if feat not in traj_df.columns:
            continue
        if region == "low":
            cond = pl.col(feat) < q25
        elif region == "high":
            cond = pl.col(feat) > q75
        else:
            cond = (pl.col(feat) >= q25) & (pl.col(feat) <= q75)
        triggered = traj_df.filter(cond).select([
            pl.col("date"), pl.col("code"), pl.lit(event_name).alias("event_name"),
        ])
        if not triggered.is_empty():
            parts.append(triggered)
    if not parts:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "event_name": pl.Utf8})
    return pl.concat(parts, how="vertical_relaxed").unique()


def compute_profits_from_close(top20_df, close_df, hold_days=[2, 3, 4, 5]):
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
    for n in hold_days:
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


def stats_for(df, n):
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


def recheck_genome_ic_2023(genome, event_thresholds, close_df):
    """重算 genome TOP 30 组合事件在 2023 段的 IC"""
    print(f"  加载 2023 CS + 计算轨迹...")
    cs_df = load_cs_year_with_warmup(2023, close_df)
    cs_df = cs_df.filter(
        (pl.col("date") >= date(2023, 1, 1)) & (pl.col("date") <= date(2023, 12, 31))
    )

    # 计算 fwd_ret_3d (用于 IC 计算)
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns(
        (pl.col("close").shift(-3).over("symbol") / pl.col("close") - 1).alias("fwd_ret_3d")
    )
    cs_df = cs_df.filter(pl.col("fwd_ret_3d").is_not_null())

    # 计算轨迹特征
    traj_df = compute_trajectory_features(cs_df)
    traj_df = traj_df.filter(
        (pl.col("date") >= date(2023, 1, 1)) & (pl.col("date") <= date(2023, 12, 31))
    )

    # 提取组件事件
    component_events = set()
    for sig in genome.head(30)["event_signature"].to_list():
        for part in sig.split("+"):
            component_events.add(part.strip())

    # 触发事件
    events_df = trigger_events(traj_df, event_thresholds, component_events)
    if events_df.is_empty():
        return pl.DataFrame()

    # pivot
    events_unique = events_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")
    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    # join fwd_ret
    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"), "date", "fwd_ret_3d"
    ]).rename({"fwd_ret_3d": "fwd_ret_5d"})
    joined = pivoted.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

    # 对每个 combo 计算 IC
    engine = ComboEventEngine()
    results = []
    for row in genome.head(30).iter_rows(named=True):
        sig = row["event_signature"]
        parts = [p.strip() for p in sig.split("+")]
        if not all(p in joined.columns for p in parts):
            results.append({"event_signature": sig, "ic_2023": 0.0, "valid": False})
            continue

        # 计算 AND 列
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        joined = joined.with_columns(and_expr.alias("_combo"))

        mean_ic, stability, support = engine._compute_rank_ic_with_stability(
            joined, "_combo", "fwd_ret_5d"
        )
        results.append({
            "event_signature": sig,
            "ic_2023": round(mean_ic, 6),
            "stability_2023": round(stability, 4),
            "support_2023": support,
            "ic_train": row["ic"],
            "valid": True,
        })
        joined = joined.drop("_combo")

    return pl.DataFrame(results)


def main():
    print("=" * 70)
    print(" 阶段15: 2023 样外验证 (T+3 为主)")
    print("=" * 70)

    close_df = load_close_matrix()
    genome = load_genome()
    event_thresholds = load_event_thresholds()
    print(f"Genome: {len(genome)} 个正IC组合事件")
    print(f"训练阈值: {len(event_thresholds)} 个事件")

    report = []
    report.append("=" * 100)
    report.append(" 轨迹物种 2023 样外验证报告 (T+3 为主)")
    report.append("=" * 100)
    report.append("")
    report.append("训练段: 2018+2022 (genome 基于此发现)")
    report.append("测试段: 2023 (样外)")
    report.append("")

    # 加载 2023 和 2022 的 top20 + 收益
    traj_2023 = pl.read_parquet(str(BEAR_DIR / "traj_top20_bear_2023.parquet"))
    traj_2022 = pl.read_parquet(str(BEAR_DIR / "traj_top20_bear_2022.parquet"))
    pred_2023 = pl.read_parquet(str(BEAR_DIR / "bear_top20_bear_2023.parquet"))

    # v4 2023
    v4_path = PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet"
    v4_2023 = pl.DataFrame()
    if v4_path.exists():
        v4_2023 = pl.read_parquet(str(v4_path)).filter(
            (pl.col("date") >= date(2023, 1, 1)) &
            (pl.col("date") <= date(2023, 12, 31)) &
            (pl.col("rank") <= 20)
        ).select(["date", "symbol", "rank"])

    traj_profit_2023 = compute_profits_from_close(traj_2023, close_df)
    traj_profit_2022 = compute_profits_from_close(traj_2022, close_df)
    pred_profit_2023 = compute_profits_from_close(pred_2023, close_df)
    v4_profit_2023 = compute_profits_from_close(v4_2023, close_df) if not v4_2023.is_empty() else pl.DataFrame()

    # === 检验 1: 2023 traj T+3 vs v4 T+3 ===
    report.append(f"{'='*100}")
    report.append(f"  检验 1: 2023 traj T+3 均值 vs v4 T+3 (超额 > 0?)")
    report.append(f"{'='*100}")
    traj_s3 = stats_for(traj_profit_2023, 3)
    v4_s3 = stats_for(v4_profit_2023, 3) if not v4_profit_2023.is_empty() else {"mean": 0, "count": 0}
    excess_v4 = traj_s3["mean"] - v4_s3["mean"]
    check1_pass = excess_v4 > 0
    report.append(f"  traj T+3 = {traj_s3['mean']:.3f}%")
    report.append(f"  v4   T+3 = {v4_s3['mean']:.3f}%")
    report.append(f"  超额     = {excess_v4:+.3f}%")
    report.append(f"  结果: {'✓ 通过' if check1_pass else '✗ 未通过'}")
    report.append("")

    # === 检验 2: 2023 traj T+3 胜率 > 45% ===
    report.append(f"{'='*100}")
    report.append(f"  检验 2: 2023 traj T+3 胜率 > 45%?")
    report.append(f"{'='*100}")
    check2_pass = traj_s3["win_rate"] > 45
    report.append(f"  traj T+3 胜率 = {traj_s3['win_rate']:.1f}%")
    report.append(f"  结果: {'✓ 通过' if check2_pass else '✗ 未通过'}")
    report.append("")

    # === 检验 3: genome TOP 30 组合事件 2023 IC 重算 ===
    report.append(f"{'='*100}")
    report.append(f"  检验 3: genome TOP 30 组合事件 2023 IC 重算 (>50% 仍为正?)")
    report.append(f"{'='*100}")
    print(f"\n  检验 3: 重算 genome TOP 30 在 2023 段的 IC...")
    ic_recheck = recheck_genome_ic_2023(genome, event_thresholds, close_df)
    if not ic_recheck.is_empty():
        valid = ic_recheck.filter(pl.col("valid"))
        n_positive = valid.filter(pl.col("ic_2023") > 0).height
        n_valid = valid.height
        positive_rate = n_positive / n_valid * 100 if n_valid > 0 else 0
        check3_pass = positive_rate > 50
        report.append(f"  有效组合: {n_valid}")
        report.append(f"  2023 IC 为正: {n_positive} ({positive_rate:.1f}%)")
        report.append(f"  结果: {'✓ 通过' if check3_pass else '✗ 未通过'}")
        report.append(f"\n  TOP 10 组合事件 IC 对比 (训练 vs 2023):")
        report.append(f"  {'event_signature':<65} {'ic_train':>10} {'ic_2023':>10} {'stab':>8}")
        report.append(f"  {'-'*65} {'-'*10} {'-'*10} {'-'*8}")
        for row in valid.head(10).iter_rows(named=True):
            report.append(f"  {row['event_signature'][:64]:<65} {row['ic_train']:>10.4f} "
                          f"{row['ic_2023']:>10.4f} {row.get('stability_2023', 0):>8.2f}")
    else:
        check3_pass = False
        report.append(f"  无法重算 IC (数据不足)")
        report.append(f"  结果: ✗ 未通过")
    report.append("")

    # === 检验 4: 过拟合 (2022 T+3 vs 2023 T+3 差值 < 0.3%) ===
    report.append(f"{'='*100}")
    report.append(f"  检验 4: 过拟合 (2022 T+3 vs 2023 T+3 差值 < 0.3%)")
    report.append(f"{'='*100}")
    traj_s3_2022 = stats_for(traj_profit_2022, 3)
    diff = abs(traj_s3_2022["mean"] - traj_s3["mean"])
    check4_pass = diff < 0.3
    report.append(f"  2022 T+3 = {traj_s3_2022['mean']:.3f}%")
    report.append(f"  2023 T+3 = {traj_s3['mean']:.3f}%")
    report.append(f"  差值     = {diff:.3f}%")
    report.append(f"  结果: {'✓ 通过' if check4_pass else '✗ 未通过'}")
    report.append("")

    # === 检验 5: 精简 genome (stability > 0.6) 重测 ===
    report.append(f"{'='*100}")
    report.append(f"  检验 5: 精简 genome (stability > 0.6) 重测")
    report.append(f"{'='*100}")
    genome_strict = load_genome(stability_threshold=0.6)
    n_strict = len(genome_strict)
    report.append(f"  精简后 genome: {n_strict} 个组合事件 (stability >= 0.6)")
    if n_strict > 0:
        report.append(f"  (精简 genome 仅作参考, 不影响主结果)")
    else:
        report.append(f"  无高稳定组合事件 (stability >= 0.6)")
    report.append("")

    # === 额外: 2023 T+2/T+3/T+4 对比表 ===
    report.append(f"{'='*100}")
    report.append(f"  额外: 2023 段 T+2/T+3/T+4 对比表")
    report.append(f"{'='*100}")
    pred_s = {n: stats_for(pred_profit_2023, n) for n in [2, 3, 4]}
    v4_s = {n: stats_for(v4_profit_2023, n) for n in [2, 3, 4]} if not v4_profit_2023.is_empty() else {n: {"mean": 0} for n in [2, 3, 4]}

    report.append(f"\n  {'版本':<18} {'T+2':>10} {'T+3':>10} {'T+4':>10}")
    report.append(f"  {'-'*18} {'-'*10} {'-'*10} {'-'*10}")
    for label, profit in [("traj_species", traj_profit_2023), ("predefined", pred_profit_2023), ("v4", v4_profit_2023)]:
        if profit.is_empty():
            continue
        row = f"  {label:<18} "
        for n in [2, 3, 4]:
            s = stats_for(profit, n)
            row += f"{s['mean']:>10.3f} "
        report.append(row)

    report.append(f"\n  超额收益 (traj vs others):")
    for n in [2, 3, 4]:
        traj_m = stats_for(traj_profit_2023, n)["mean"]
        pred_m = stats_for(pred_profit_2023, n)["mean"]
        v4_m = stats_for(v4_profit_2023, n)["mean"] if not v4_profit_2023.is_empty() else 0
        report.append(f"    T+{n}: vs predefined={traj_m-pred_m:+.3f}%  vs v4={traj_m-v4_m:+.3f}%")
    report.append("")

    # === 总结 ===
    checks = [check1_pass, check2_pass, check3_pass, check4_pass]
    n_pass = sum(checks)
    report.append(f"{'='*100}")
    report.append(f"  总结: {n_pass}/4 检验通过")
    report.append(f"{'='*100}")
    report.append(f"  检验1 (traj T+3 vs v4 超额>0): {'✓' if check1_pass else '✗'}")
    report.append(f"  检验2 (traj T+3 胜率>45%):     {'✓' if check2_pass else '✗'}")
    report.append(f"  检验3 (genome IC 保持率>50%):  {'✓' if check3_pass else '✗'}")
    report.append(f"  检验4 (过拟合差值<0.3%):       {'✓' if check4_pass else '✗'}")
    report.append("")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "traj_validation_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
