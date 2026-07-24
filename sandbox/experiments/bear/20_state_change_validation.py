"""阶段20: 状态改变物种 2023 OOS 验证 (V2)

5 项检验 (T+3 为主):
  1. 超额检验: 2023 V2 T+3 均值 vs v4 T+3 → 超额 > 0
  2. 胜率检验: 2023 V2 T+3 胜率 > 45%
  3. IC 保持检验: genome TOP 30 组合事件 2023 IC 重算 → > 50% 仍为正
  4. 过拟合检验: 训练段 (2022) T+3 vs 测试段 (2023) T+3 差值 < 0.3%
  5. 精简回退: 若未全通过, stability > 0.6 精简 genome 重测 2023

额外: 2023 段 T+2/T+3/T+4 完整对比表 (V2 vs V1 vs V0 vs v4)

输出: sc_validation_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import importlib.util
from datetime import date
from pathlib import Path

import polars as pl

from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine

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

HOLD_DAYS = [2, 3, 4]
PRIMARY_N = 3
TOP_N = 20
PRICE_WINDOWS = [3, 5]

SEG_2022 = (date(2022, 1, 1), date(2022, 12, 31))
SEG_2023 = (date(2023, 1, 1), date(2023, 12, 31))


def load_module(script_name: str):
    spec = importlib.util.spec_from_file_location(
        script_name.replace(".py", "_mod"),
        str(BEAR_DIR / script_name),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def load_genome() -> pl.DataFrame:
    path = BEAR_DIR / "state_change_combo_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    return genome


def load_top20(version: str, seg_id: str) -> pl.DataFrame:
    path_map = {
        "sc": BEAR_DIR / f"sc_top20_{seg_id}.parquet",
        "traj": BEAR_DIR / f"traj_top20_{seg_id}.parquet",
        "predefined": BEAR_DIR / f"bear_top20_{seg_id}.parquet",
    }
    path = path_map.get(version)
    if path is None or not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path)).select(["date", "symbol", "rank"])


def load_baseline_top20(version: str, seg_start: date, seg_end: date) -> pl.DataFrame:
    path_map = {
        "v4": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
        "v8": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    }
    path = path_map.get(version)
    if path is None or not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    df = df.filter(
        (pl.col("date") >= seg_start) &
        (pl.col("date") <= seg_end) &
        (pl.col("rank") <= 20)
    )
    return df.select(["date", "symbol", "rank"])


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
    if col not in df.columns:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    vals_sorted = sorted(vals)
    mid = len(vals_sorted) // 2
    median = vals_sorted[mid] if len(vals_sorted) % 2 == 1 else (vals_sorted[mid - 1] + vals_sorted[mid]) / 2
    return {
        "mean": sum(vals) / len(vals),
        "median": median,
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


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


def compute_fwd_ret(close_df: pl.DataFrame, n: int, seg_start: date, seg_end: date) -> pl.DataFrame:
    """计算 fwd_ret_n: T 日收盘买入, T+N 日收盘卖出的收益率 (%)"""
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    df = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    target_map = pl.DataFrame([
        {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
        for idx in range(len(trading_dates) - n)
    ])
    df = df.join(target_map, on="didx", how="left")
    df = df.join(
        close_df.select(["symbol", "date", "close"]).rename({"date": "tdate", "close": "cl_t"}),
        on=["symbol", "tdate"], how="left",
    )
    df = df.with_columns(
        ((pl.col("cl_t") - pl.col("close")) / pl.col("close")).alias(f"fwd_ret_{n}d")
    )
    df = df.filter((pl.col("date") >= seg_start) & (pl.col("date") <= seg_end))
    return df.select(["date", "symbol", f"fwd_ret_{n}d"]).rename({"symbol": "code"})


def compute_combo_ic_retention(
    genome: pl.DataFrame,
    traj_2023_df: pl.DataFrame,
    fwd_ret_3d: pl.DataFrame,
    compute_state_change_events_fn,
    top_k: int = 30,
) -> dict:
    """检验 3: genome TOP K 组合事件在 2023 段的 IC 保持率

    对每个 combo: AND 组件事件 → boolean 列 → daily spearman IC vs fwd_ret_3d
    """
    print(f"  计算 2023 段状态改变 boolean 事件列...")
    events_df, event_meta = compute_state_change_events_fn(traj_2023_df)
    print(f"    事件 DataFrame: {len(events_df):,} 行 × {len(events_df.columns)} 列")

    print(f"  join fwd_ret_3d...")
    events_with_ret = events_df.join(fwd_ret_3d, on=["date", "code"], how="inner")
    print(f"    join 后: {len(events_with_ret):,} 行")

    if events_with_ret.is_empty():
        return {"pass": False, "total": 0, "positive": 0, "retention_rate": 0.0, "details": []}

    top_genome = genome.head(top_k)
    print(f"  对 TOP {len(top_genome)} 组合事件重算 IC...")

    details = []
    positive_count = 0

    for i, row in enumerate(top_genome.iter_rows(named=True)):
        sig = row["event_signature"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in events_with_ret.columns]
        if missing:
            print(f"    {i+1}/{len(top_genome)} {sig[:60]:<60} SKIP (missing: {missing[:2]})")
            continue

        combo_col = f"_combo_{i}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        events_with_ret = events_with_ret.with_columns(
            and_expr.cast(pl.Boolean).alias(combo_col)
        )

        valid = events_with_ret.filter(
            pl.col(combo_col).is_not_null()
            & pl.col("fwd_ret_3d").is_not_null()
            & pl.col("fwd_ret_3d").is_finite()
        )
        if valid.height == 0:
            continue

        daily = (
            valid.group_by("date")
            .agg([
                pl.corr(
                    pl.col(combo_col).cast(pl.Float64),
                    pl.col("fwd_ret_3d").cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                pl.len().alias("_n_total"),
                pl.col(combo_col).sum().alias("_n_triggered"),
            ])
            .filter(
                (pl.col("_n_total") >= 30)
                & (pl.col("_n_triggered") >= 5)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        if daily.height < 5:
            continue

        mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
        stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)

        is_positive = mean_ic > 0
        if is_positive:
            positive_count += 1

        details.append({
            "combo_id": row.get("combo_event_id", i),
            "signature": sig,
            "train_ic": row.get("ic", 0),
            "train_fitness": row.get("fitness", 0),
            "oos_ic": round(mean_ic, 6),
            "oos_stability": round(stability, 4),
            "oos_support": daily.height,
            "positive": is_positive,
        })

        events_with_ret = events_with_ret.drop(combo_col)

        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(top_genome)} 完成, 正IC: {positive_count}")

    total = len(details)
    retention_rate = positive_count / total if total > 0 else 0.0
    print(f"  IC 保持率: {positive_count}/{total} = {retention_rate:.1%}")

    return {
        "pass": retention_rate > 0.5,
        "total": total,
        "positive": positive_count,
        "retention_rate": retention_rate,
        "details": details,
    }


def score_stocks_simple(
    traj_df: pl.DataFrame,
    genome: pl.DataFrame,
    compute_state_change_events_fn,
) -> pl.DataFrame:
    """精简版评分: 用指定 genome 对 traj_df 评分 → top20 per day"""
    events_df, _ = compute_state_change_events_fn(traj_df)

    component_events = set()
    for sig in genome["event_signature"].to_list():
        for part in sig.split("+"):
            component_events.add(part.strip())

    available = [c for c in events_df.columns if c in component_events]
    if not available:
        return pl.DataFrame()

    long_df = events_df.select(["date", "code"] + available).melt(
        id_vars=["date", "code"],
        value_vars=available,
        variable_name="event_name",
        value_name="triggered",
    )
    long_df = long_df.filter(pl.col("triggered"))
    long_df = long_df.select(["date", "code", "event_name"]).unique()

    if long_df.is_empty():
        return pl.DataFrame()

    events_unique = long_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    total_fitness = float(genome["fitness"].sum())
    if total_fitness <= 0:
        return pl.DataFrame()

    combo_exprs = []
    combo_labels = []
    for i, row in enumerate(genome.iter_rows(named=True)):
        sig = row["event_signature"]
        fitness = row["fitness"]
        parts = [p.strip() for p in sig.split("+")]
        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue
        label = f"_combo_{i}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        combo_exprs.append((and_expr.cast(pl.Float32) * fitness).alias(label))
        combo_labels.append(label)

    if not combo_exprs:
        return pl.DataFrame()

    pivoted = pivoted.with_columns(combo_exprs)
    score_expr = pl.sum_horizontal([pl.col(label) for label in combo_labels]).alias("_raw_score")
    pivoted = pivoted.with_columns(score_expr)
    pivoted = pivoted.with_columns(
        (pl.col("_raw_score") / total_fitness * 100.0).alias("score")
    )

    scored = pivoted.select([
        pl.col("date"),
        pl.col("code").alias("symbol"),
        pl.col("score"),
    ])

    scored = scored.sort(["date", "score"], descending=[False, True])
    scored = scored.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
    )
    top20 = scored.filter(pl.col("rank") <= TOP_N)
    return top20.select(["date", "symbol", "rank", "score"])


def main():
    print("=" * 70)
    print(" 阶段20: 状态改变物种 2023 OOS 验证 (V2)")
    print("=" * 70)

    mod16 = load_module("16_state_change_events.py")
    compute_state_change_events_fn = mod16.compute_state_change_events

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行, 日期 {close_df['date'].min()} ~ {close_df['date'].max()}")

    genome = load_genome()
    print(f"Genome: {len(genome)} 个正IC组合事件")

    report = []
    report.append("=" * 100)
    report.append(" 状态改变物种 2023 OOS 验证报告 (V2)")
    report.append("=" * 100)
    report.append("")
    report.append(f"Genome 组合事件数: {len(genome)}")
    report.append(f"主验证周期: T+{PRIMARY_N}")
    report.append("")

    # ==================================================================
    # 检验 1/2/4: 收益率与胜率 (基于 sc_top20 parquet)
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  检验 1/2/4: 收益率与胜率")
    print(f"{'='*60}")

    sc_2022 = load_top20("sc", "bear_2022")
    sc_2023 = load_top20("sc", "bear_2023")
    v4_2023 = load_baseline_top20("v4", *SEG_2023)

    print(f"  sc 2022: {len(sc_2022)} 行, sc 2023: {len(sc_2023)} 行, v4 2023: {len(v4_2023)} 行")

    sc_2022_profit = compute_profits_from_close(sc_2022, close_df) if not sc_2022.is_empty() else pl.DataFrame()
    sc_2023_profit = compute_profits_from_close(sc_2023, close_df) if not sc_2023.is_empty() else pl.DataFrame()
    v4_2023_profit = compute_profits_from_close(v4_2023, close_df) if not v4_2023.is_empty() else pl.DataFrame()

    sc_2022_s3 = stats_for(sc_2022_profit, PRIMARY_N)
    sc_2023_s3 = stats_for(sc_2023_profit, PRIMARY_N)
    v4_2023_s3 = stats_for(v4_2023_profit, PRIMARY_N)

    # 检验 1: 超额
    excess = sc_2023_s3["mean"] - v4_2023_s3["mean"]
    check1_pass = excess > 0
    print(f"  检验1 超额: sc T+3={sc_2023_s3['mean']:.3f}% vs v4 T+3={v4_2023_s3['mean']:.3f}% → 超额={excess:+.3f}% {'PASS' if check1_pass else 'FAIL'}")

    # 检验 2: 胜率
    check2_pass = sc_2023_s3["win_rate"] > 45
    print(f"  检验2 胜率: sc T+3 胜率={sc_2023_s3['win_rate']:.1f}% (>45%) {'PASS' if check2_pass else 'FAIL'}")

    # 检验 4: 过拟合
    overfit_diff = sc_2022_s3["mean"] - sc_2023_s3["mean"]
    check4_pass = abs(overfit_diff) < 0.3
    print(f"  检验4 过拟合: 2022 T+3={sc_2022_s3['mean']:.3f}% vs 2023 T+3={sc_2023_s3['mean']:.3f}% → 差值={overfit_diff:+.3f}% (<0.3%) {'PASS' if check4_pass else 'FAIL'}")

    # ==================================================================
    # 检验 3: IC 保持率 (重算 2023 段 genome TOP 30 IC)
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  检验 3: IC 保持率 (2023 段重算)")
    print(f"{'='*60}")

    print(f"  加载 2023 CS (含前2月预热)...")
    cs_2023 = load_cs_year_with_warmup(2023, close_df)
    print(f"    CS(含预热): {len(cs_2023):,} 行, {cs_2023['date'].n_unique()} 天")

    print(f"  计算轨迹特征...")
    traj_2023_all = compute_trajectory_features(cs_2023)
    del cs_2023
    gc.collect()

    traj_2023 = traj_2023_all.filter(
        (pl.col("date") >= SEG_2023[0]) & (pl.col("date") <= SEG_2023[1])
    )
    print(f"    2023 段轨迹: {len(traj_2023):,} 行, {traj_2023['date'].n_unique()} 天")

    print(f"  计算 fwd_ret_3d (2023)...")
    fwd_ret_3d = compute_fwd_ret(close_df, PRIMARY_N, SEG_2023[0], SEG_2023[1])
    print(f"    fwd_ret_3d: {len(fwd_ret_3d):,} 行")

    ic_result = compute_combo_ic_retention(
        genome, traj_2023, fwd_ret_3d, compute_state_change_events_fn, top_k=30,
    )
    check3_pass = ic_result["pass"]
    print(f"  检验3 IC保持: {ic_result['positive']}/{ic_result['total']} = {ic_result['retention_rate']:.1%} (>50%) {'PASS' if check3_pass else 'FAIL'}")

    # ==================================================================
    # 2023 T+2/T+3/T+4 完整对比表
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  2023 段 T+2/T+3/T+4 完整对比")
    print(f"{'='*60}")

    traj_2023_top = load_top20("traj", "bear_2023")
    pred_2023_top = load_top20("predefined", "bear_2023")

    traj_2023_profit = compute_profits_from_close(traj_2023_top, close_df) if not traj_2023_top.is_empty() else pl.DataFrame()
    pred_2023_profit = compute_profits_from_close(pred_2023_top, close_df) if not pred_2023_top.is_empty() else pl.DataFrame()

    version_profits = {
        "sc (V2)": sc_2023_profit,
        "traj (V1)": traj_2023_profit,
        "predefined (V0)": pred_2023_profit,
        "v4": v4_2023_profit,
    }

    # ==================================================================
    # 检验 5: 精简回退 (若有检验未通过)
    # ==================================================================
    all_pass = check1_pass and check2_pass and check3_pass and check4_pass
    check5_result = None

    if not all_pass:
        print(f"\n{'='*60}")
        print(f"  检验 5: 精简回退 (stability > 0.6)")
        print(f"{'='*60}")

        strict_genome = genome.filter(pl.col("stability") > 0.6)
        print(f"  精简 genome: {len(strict_genome)} (原 {len(genome)}, stability>0.6)")

        if not strict_genome.is_empty():
            print(f"  用精简 genome 重跑 2023 段选股...")
            sc_2023_strict = score_stocks_simple(
                traj_2023_all, strict_genome, compute_state_change_events_fn,
            )
            if not sc_2023_strict.is_empty():
                sc_2023_strict = sc_2023_strict.filter(
                    (pl.col("date") >= SEG_2023[0]) & (pl.col("date") <= SEG_2023[1])
                )
                print(f"    精简版 top20: {len(sc_2023_strict)} 行, {sc_2023_strict['date'].n_unique()} 天")

                sc_2023_strict_profit = compute_profits_from_close(
                    sc_2023_strict.select(["date", "symbol", "rank"]), close_df,
                )
                strict_s3 = stats_for(sc_2023_strict_profit, PRIMARY_N)
                strict_excess = strict_s3["mean"] - v4_2023_s3["mean"]

                check5_result = {
                    "n_genome": len(strict_genome),
                    "mean_t3": strict_s3["mean"],
                    "win_rate_t3": strict_s3["win_rate"],
                    "excess_vs_v4": strict_excess,
                    "profit_df": sc_2023_strict_profit,
                }
                print(f"    精简版 T+3: 均值={strict_s3['mean']:.3f}% 胜率={strict_s3['win_rate']:.1f}% 超额v4={strict_excess:+.3f}%")
            else:
                print(f"    精简版无选股结果")
                check5_result = {"n_genome": len(strict_genome), "mean_t3": 0, "win_rate_t3": 0, "excess_vs_v4": 0}
        else:
            print(f"  精简 genome 为空, 无法回退")
            check5_result = {"n_genome": 0, "mean_t3": 0, "win_rate_t3": 0, "excess_vs_v4": 0}

    del traj_2023_all, traj_2023
    gc.collect()

    # ==================================================================
    # 生成报告
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  生成验证报告")
    print(f"{'='*60}")

    report.append("=" * 100)
    report.append(" 5 项检验结果 (T+3 为主)")
    report.append("=" * 100)
    report.append("")

    checks = [
        ("检验1 超额", f"2023 sc T+3={sc_2023_s3['mean']:.3f}% vs v4 T+3={v4_2023_s3['mean']:.3f}% → 超额={excess:+.3f}%",
         "超额 > 0", check1_pass),
        ("检验2 胜率", f"2023 sc T+3 胜率={sc_2023_s3['win_rate']:.1f}%",
         "胜率 > 45%", check2_pass),
        ("检验3 IC保持", f"TOP 30 组合 2023 IC 保持率={ic_result['retention_rate']:.1%} ({ic_result['positive']}/{ic_result['total']})",
         "保持率 > 50%", check3_pass),
        ("检验4 过拟合", f"2022 T+3={sc_2022_s3['mean']:.3f}% vs 2023 T+3={sc_2023_s3['mean']:.3f}% → 差值={overfit_diff:+.3f}%",
         "|差值| < 0.3%", check4_pass),
    ]

    for name, result, criteria, passed in checks:
        status = "PASS" if passed else "FAIL"
        report.append(f"  [{status}] {name}: {result}")
        report.append(f"         标准: {criteria}")
        report.append("")

    passed_count = sum(1 for _, _, _, p in checks if p)
    report.append(f"  检验通过: {passed_count}/4")
    report.append("")

    if check5_result is not None:
        report.append(f"  [回退] 检验5 精简genome (stability>0.6): {check5_result['n_genome']} 个组合事件")
        report.append(f"         精简版 2023 T+3: 均值={check5_result['mean_t3']:.3f}% "
                      f"胜率={check5_result['win_rate_t3']:.1f}% "
                      f"超额v4={check5_result['excess_vs_v4']:+.3f}%")
        report.append("")

    # IC 保持详情
    report.append("=" * 100)
    report.append(" 检验3 详情: genome TOP 30 组合事件 2023 IC")
    report.append("=" * 100)
    report.append(f"  {'combo_id':<10} {'signature':<70} {'train_ic':>10} {'oos_ic':>10} {'oos_stab':>9} {'oos_sup':>8} {'正IC':>6}")
    report.append(f"  {'-'*10} {'-'*70} {'-'*10} {'-'*10} {'-'*9} {'-'*8} {'-'*6}")
    for d in ic_result["details"]:
        report.append(f"  {str(d['combo_id']):<10} {d['signature'][:69]:<70} "
                      f"{d['train_ic']:>10.4f} {d['oos_ic']:>10.4f} "
                      f"{d['oos_stability']:>9.2f} {d['oos_support']:>8} {'YES' if d['positive'] else 'NO':>6}")
    report.append("")

    # 2023 T+2/T+3/T+4 对比表
    report.append("=" * 100)
    report.append(" 2023 段 T+2/T+3/T+4 完整对比 (V2 vs V1 vs V0 vs v4)")
    report.append("=" * 100)
    report.append("")

    report.append(f"  【T+N 平均收益率 (%)】")
    report.append(f"  {'版本':<18} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS) + f" {'样本':>8}")
    report.append(f"  {'-'*18} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS) + f" {'-'*8}")
    for v, df in version_profits.items():
        if df.is_empty():
            continue
        row = f"  {v:<18} "
        for n in HOLD_DAYS:
            s = stats_for(df, n)
            row += f"{s['mean']:>10.3f} "
        s3 = stats_for(df, PRIMARY_N)
        row += f"{s3['count']:>8}"
        report.append(row)

    report.append(f"\n  【T+N 胜率 (%)】")
    report.append(f"  {'版本':<18} " + " ".join(f"{'T+'+str(n):>10}" for n in HOLD_DAYS))
    report.append(f"  {'-'*18} " + " ".join(f"{'-'*10}" for n in HOLD_DAYS))
    for v, df in version_profits.items():
        if df.is_empty():
            continue
        row = f"  {v:<18} "
        for n in HOLD_DAYS:
            s = stats_for(df, n)
            row += f"{s['win_rate']:>10.1f} "
        report.append(row)

    report.append(f"\n  【V2 (sc) 超额收益 (T+N均值差, %)】")
    for n in HOLD_DAYS:
        sc_s = stats_for(version_profits.get("sc (V2)", pl.DataFrame()), n)
        traj_s = stats_for(version_profits.get("traj (V1)", pl.DataFrame()), n)
        pred_s = stats_for(version_profits.get("predefined (V0)", pl.DataFrame()), n)
        v4_s = stats_for(version_profits.get("v4", pl.DataFrame()), n)
        report.append(f"    T+{n}: sc={sc_s['mean']:.3f}% "
                      f"vs traj={traj_s['mean']:.3f}% (Δ={sc_s['mean']-traj_s['mean']:+.3f}%) "
                      f"vs pred={pred_s['mean']:.3f}% (Δ={sc_s['mean']-pred_s['mean']:+.3f}%) "
                      f"vs v4={v4_s['mean']:.3f}% (Δ={sc_s['mean']-v4_s['mean']:+.3f}%)")
    report.append("")

    # 总结
    report.append("=" * 100)
    report.append(" 总结")
    report.append("=" * 100)
    report.append(f"  检验通过: {passed_count}/4")
    if check5_result is not None:
        report.append(f"  精简回退: stability>0.6 → {check5_result['n_genome']} 组合, "
                      f"T+3 均值={check5_result['mean_t3']:.3f}%, 胜率={check5_result['win_rate_t3']:.1f}%")
    report.append("")
    report.append(f"  2023 T+3 关键指标:")
    report.append(f"    V2 sc:     均值={sc_2023_s3['mean']:.3f}%  胜率={sc_2023_s3['win_rate']:.1f}%  样本={sc_2023_s3['count']}")
    report.append(f"    V1 traj:   均值={stats_for(traj_2023_profit, PRIMARY_N)['mean']:.3f}%  胜率={stats_for(traj_2023_profit, PRIMARY_N)['win_rate']:.1f}%")
    report.append(f"    V0 pred:   均值={stats_for(pred_2023_profit, PRIMARY_N)['mean']:.3f}%  胜率={stats_for(pred_2023_profit, PRIMARY_N)['win_rate']:.1f}%")
    report.append(f"    v4:        均值={v4_2023_s3['mean']:.3f}%  胜率={v4_2023_s3['win_rate']:.1f}%")
    report.append(f"    V2 超额 v4: {excess:+.3f}%")
    report.append(f"    IC 保持率: {ic_result['retention_rate']:.1%} ({ic_result['positive']}/{ic_result['total']})")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "sc_validation_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
