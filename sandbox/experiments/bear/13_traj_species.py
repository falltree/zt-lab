"""阶段13: 轨迹物种选股 (T+3 genome)

Genome = traj_combo_genome.parquet 中 20 个正IC轨迹组合事件.
每日选股逻辑:
  1. 加载熊段 CS 数据 (含前2月预热, 供轨迹窗口计算)
  2. 计算因子轨迹 (TrajectoryEngine) + 股价轨迹
  3. 用训练阈值 (traj_events_T3.parquet) 触发组件事件
  4. 对每个 combo signature: 检查所有组件事件是否同时触发 (AND)
  5. score = Σ(triggered_combo × fitness) / Σ(all_combo_fitness) × 100
  6. 按 score 降序取 top20

训练阈值复用: Q25/Q75 从训练段 (2018+2022) 计算, 2023 OOS 段复用同一阈值.

输出: traj_top20_bear_2018/2022/2023.parquet
  [date, symbol, rank, score]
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

BEAR_SEGS = [
    ("bear_2018", 2018, date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", 2022, date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", 2023, date(2023, 1, 1), date(2023, 12, 31)),
]

TOP_N = 20
PRICE_WINDOWS = [3, 5]


def load_genome() -> pl.DataFrame:
    path = BEAR_DIR / "traj_combo_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    print(f"Genome: {len(genome)} 个组合事件")
    return genome


def load_event_thresholds() -> dict:
    """加载训练段 T+3 事件阈值 → {event_name: (feature, region, q25, q75)}"""
    path = BEAR_DIR / "traj_events_T3.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Event thresholds not found: {path}")
    events = pl.read_parquet(str(path))
    thresholds = {}
    for row in events.iter_rows(named=True):
        event_name = f"{row['feature']}_{row['region']}"
        thresholds[event_name] = (row["feature"], row["region"], row["q25"], row["q75"])
    print(f"训练阈值: {len(thresholds)} 个事件")
    return thresholds


def extract_component_events(genome: pl.DataFrame) -> set:
    components = set()
    for sig in genome["event_signature"].to_list():
        for part in sig.split("+"):
            components.add(part.strip())
    print(f"Genome 组件事件: {len(components)} 种")
    return components


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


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
    # join close
    cs = cs.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    return cs


def compute_price_trajectories(cs_df: pl.DataFrame) -> pl.DataFrame:
    """股价轨迹 (复用 10_traj_features.py 公式)"""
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
    """因子轨迹 (TrajectoryEngine) + 股价轨迹 → [date, code, trj_*]"""
    print(f"  计算因子轨迹 (TrajectoryEngine)...")
    factor_traj = TrajectoryEngine.compute(cs_df)
    print(f"    因子轨迹: {len(factor_traj)} 行, {len(factor_traj.columns)-2} 特征")

    print(f"  计算股价轨迹...")
    price_traj = compute_price_trajectories(cs_df)
    print(f"    股价轨迹: {len(price_traj)} 行, {len(price_traj.columns)-2} 特征")

    result = factor_traj.join(price_traj, on=["date", "code"], how="left")
    feature_cols = [c for c in result.columns if c.startswith("trj_")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in feature_cols]
    result = result.with_columns(fill_exprs)
    print(f"  合并轨迹: {len(result)} 行, {len(feature_cols)} 特征")
    return result


def trigger_trajectory_events(
    traj_df: pl.DataFrame,
    event_thresholds: dict,
    component_events: set,
) -> pl.DataFrame:
    """用训练阈值触发组件事件 → [date, code, event_name]"""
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
            pl.col("date"),
            pl.col("code"),
            pl.lit(event_name).alias("event_name"),
        ])
        if not triggered.is_empty():
            parts.append(triggered)

    if not parts:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "event_name": pl.Utf8})
    return pl.concat(parts, how="vertical_relaxed").unique()


def score_stocks(events_df: pl.DataFrame, genome: pl.DataFrame) -> pl.DataFrame:
    """根据 genome 对每日每只股票评分

    score = Σ(triggered_combo × fitness) / Σ(all_combo_fitness) × 100
    """
    if events_df.is_empty():
        return pl.DataFrame()

    print(f"  Pivot 事件为宽表...")
    events_unique = events_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)
    print(f"  Pivot: {len(pivoted)} 行 × {len(event_cols)} 事件列")

    total_fitness = float(genome["fitness"].sum())
    if total_fitness <= 0:
        print(f"  WARNING: total_fitness={total_fitness}")
        return pl.DataFrame()

    print(f"  计算 combo 触发评分 (total_fitness={total_fitness:.4f})...")

    combo_exprs = []
    combo_labels = []

    for row in genome.iter_rows(named=True):
        sig = row["event_signature"]
        fitness = row["fitness"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue

        label = f"_combo_{abs(hash(sig)) % 100000}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        combo_exprs.append((and_expr.cast(pl.Float32) * fitness).alias(label))
        combo_labels.append((sig, fitness, label))

    if not combo_exprs:
        print(f"  WARNING: 无可计算的 combo")
        return pl.DataFrame()

    print(f"  可计算 combo: {len(combo_exprs)} / {len(genome)}")

    pivoted = pivoted.with_columns(combo_exprs)

    score_expr = pl.sum_horizontal([pl.col(label) for _, _, label in combo_labels]).alias("_raw_score")
    pivoted = pivoted.with_columns(score_expr)
    pivoted = pivoted.with_columns(
        (pl.col("_raw_score") / total_fitness * 100.0).alias("score")
    )

    return pivoted.select([
        pl.col("date"),
        pl.col("code").alias("symbol"),
        pl.col("score"),
    ])


def predict_top20_per_day(scored: pl.DataFrame) -> pl.DataFrame:
    if scored.is_empty():
        return pl.DataFrame()

    scored = scored.sort(["date", "score"], descending=[False, True])
    scored = scored.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
    )
    top20 = scored.filter(pl.col("rank") <= TOP_N)
    return top20.select(["date", "symbol", "rank", "score"])


def process_segment(
    seg_id: str, year: int, seg_start: date, seg_end: date,
    genome: pl.DataFrame, component_events: set,
    event_thresholds: dict, close_df: pl.DataFrame,
) -> pl.DataFrame:
    print(f"\n{'='*60}")
    print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
    print(f"{'='*60}")

    print(f"  加载 CS 数据(含前2月预热)...")
    cs_df = load_cs_year_with_warmup(year, close_df)
    if cs_df.is_empty():
        print(f"  无CS数据, 跳过")
        return pl.DataFrame()
    print(f"  CS数据(含预热): {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    print(f"  计算轨迹特征 (含预热数据)...")
    traj_df = compute_trajectory_features(cs_df)
    del cs_df
    gc.collect()

    # 过滤到熊段日期 (轨迹已含预热信息)
    traj_df = traj_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    print(f"  熊段内轨迹: {len(traj_df)} 行, {traj_df['date'].n_unique()} 天")

    print(f"  触发轨迹事件 (训练阈值)...")
    events_df = trigger_trajectory_events(traj_df, event_thresholds, component_events)
    print(f"  触发事件: {len(events_df)} 行, {events_df['event_name'].n_unique()} 种")

    del traj_df
    gc.collect()

    if events_df.is_empty():
        print(f"  无事件, 跳过")
        return pl.DataFrame()

    print(f"  评分...")
    scored = score_stocks(events_df, genome)
    del events_df
    gc.collect()

    if scored.is_empty():
        print(f"  无评分结果, 跳过")
        return pl.DataFrame()

    print(f"  评分股票: {len(scored)} 行, {scored['date'].n_unique()} 天")

    print(f"  每日 top20...")
    top20 = predict_top20_per_day(scored)
    print(f"  top20: {len(top20)} 行, {top20['date'].n_unique()} 天")

    return top20


def main():
    print("=" * 70)
    print(" 阶段13: 轨迹物种选股 (T+3 genome)")
    print("=" * 70)

    genome = load_genome()
    component_events = extract_component_events(genome)
    event_thresholds = load_event_thresholds()
    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    for seg_id, year, seg_start, seg_end in BEAR_SEGS:
        top20 = process_segment(
            seg_id, year, seg_start, seg_end,
            genome, component_events, event_thresholds, close_df,
        )

        if top20.is_empty():
            print(f"  {seg_id}: 无选股结果!")
            continue

        output_path = BEAR_DIR / f"traj_top20_{seg_id}.parquet"
        top20.write_parquet(str(output_path))
        print(f"  已保存: {output_path} ({len(top20)} 行)")

        avg_score = float(top20["score"].mean())
        n_unique_scores = top20["score"].n_unique()
        n_days = top20["date"].n_unique()
        print(f"  平均得分: {avg_score:.4f}, 唯一分值: {n_unique_scores}, 交易日: {n_days}")

        print(f"\n  {seg_id} 前5日选股示例:")
        for d in sorted(top20["date"].unique().to_list())[:5]:
            day_data = top20.filter(pl.col("date") == d).head(5)
            print(f"    {d}:")
            for row in day_data.iter_rows(named=True):
                print(f"      rank={row['rank']:2d}  {row['symbol']}  score={row['score']:.4f}")

        gc.collect()

    print(f"\n{'='*70}")
    print(f" 阶段13 完成")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
