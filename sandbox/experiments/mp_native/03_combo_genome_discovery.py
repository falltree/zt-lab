"""MP-Native Phase 3: 跨周期 combo genome 发现

将 Phase 2 筛选的 38 个日内事件进行配对组合, 发现高 fitness 的 combo genome。

核心逻辑 (复用 trainer/genome/combo_event_engine.py 的 3 阶段发现框架):
  Stage 1: 单事件筛选 (已完成, Phase 2 输出 38 个事件)
  Stage 2: 配对发现 (本脚本)
    - 枚举 C(38, 2) = 703 个配对
    - mask = mask_i & mask_j
    - 计算 IC + stability + support + lift
    - fitness = 0.35·|IC| + 0.25·stab + 0.20·support_norm + 0.20·lift_norm
  Stage 3: 三元发现 (本脚本, 从 top 配对扩展)
    - 从 top 50 配对扩展第三个事件
    - 同样的 IC/lift/fitness 计算

输入: sandbox/experiments/mp_native/intraday_event_screened.parquet (38 事件)
输出: sandbox/experiments/mp_native/combo_genome.parquet

用法:
  python3 sandbox/experiments/mp_native/03_combo_genome_discovery.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date
from itertools import combinations

import polars as pl
import numpy as np
import importlib.util

# 动态导入 Phase 2 模块 (文件名以数字开头, 不能直接 import)
_spec = importlib.util.spec_from_file_location(
    "phase2",
    str(Path(__file__).parent / "02_intraday_event_ic.py")
)
phase2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase2)

# 复用 Phase 2 的核心函数
load_close_prices = phase2.load_close_prices
add_feature_quantiles = phase2.add_feature_quantiles
drop_feature_quantiles = phase2.drop_feature_quantiles
make_state_mask = phase2.make_state_mask
compute_ic_from_mask = phase2.compute_ic_from_mask
IC_PERIODS = phase2.IC_PERIODS

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"

# Combo 发现参数 (复用 combo_event_engine.py 的常量)
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
SUPPORT_MIN = 30
MAX_PAIRS = 300
MAX_TRIPLES = 150
MAX_PAIRS_FOR_TRIPLES = 0  # 先跳过三元, 专注配对

# Fitness 权重
W_IC = 0.35
W_STAB = 0.25
W_SUPPORT = 0.20
W_LIFT = 0.20

# IC 融合权重 (与 Phase 2 一致)
FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
MIN_ACTIVE_PER_DAY = 5
MIN_SAMPLE_COUNT = 30


def compute_ic_from_mask_fast(df: pl.DataFrame, mask_expr: pl.Expr) -> dict:
    """快速 IC 计算, 直接在 df 上操作, 避免 join

    与 Phase 2 的 compute_ic_from_mask 逻辑一致, 但省去了 ev DataFrame 的创建和 join,
    直接在原 df 上用 with_columns 计算 _ev_active 和 _ra。
    """
    work = df.with_columns([
        mask_expr.cast(pl.Int8).alias("_ev_active")
    ]).with_columns([
        pl.col("_ev_active").rank(method="average").over("date").alias("_ra")
    ])

    n_total = int(work["_ev_active"].sum())
    if n_total < MIN_SAMPLE_COUNT:
        return None

    period_ics = {}
    monthly_data = {}

    for n in IC_PERIODS:
        ret_col = f"fwd_ret_{n}d"
        rr_col = f"_rr_{n}d"

        daily = work.filter(pl.col(ret_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col("_ev_active").sum().alias("na"),
            (pl.col("_ra") * pl.col(rr_col)).mean().alias("ear"),
            pl.col("_ra").mean().alias("ea"),
            pl.col(rr_col).mean().alias("er"),
            (pl.col("_ra") ** 2).mean().alias("ea2"),
            (pl.col(rr_col) ** 2).mean().alias("er2"),
        ])

        daily = daily.with_columns([
            (pl.col("ea2") - pl.col("ea") ** 2).alias("va"),
            (pl.col("er2") - pl.col("er") ** 2).alias("vr"),
        ])

        daily = daily.filter(
            (pl.col("na") >= MIN_ACTIVE_PER_DAY)
            & (pl.col("n") >= 10)
            & (pl.col("va") > 1e-8)
            & (pl.col("vr") > 1e-8)
        )

        if daily.is_empty():
            period_ics[n] = 0.0
            monthly_data[n] = []
            continue

        daily = daily.with_columns(
            ((pl.col("ear") - pl.col("ea") * pl.col("er")) /
             (pl.col("va").sqrt() * pl.col("vr").sqrt())).alias("dic")
        )

        period_ics[n] = float(daily["dic"].mean())

        monthly = daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym")
        ).group_by("ym").agg(pl.col("dic").mean().alias("mic"))
        monthly_data[n] = monthly["mic"].to_list()

    fused = (
        FUSION_WEIGHTS["t1"] * period_ics[1]
        + FUSION_WEIGHTS["t3"] * period_ics[3]
        + FUSION_WEIGHTS["t5"] * period_ics[5]
    )

    t3_monthly = monthly_data.get(3, [])
    stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0
    monthly_mean = sum(t3_monthly) / len(t3_monthly) if t3_monthly else 0.0

    return {
        "fused_ic": float(fused),
        "ic_t1": float(period_ics[1]),
        "ic_t3": float(period_ics[3]),
        "ic_t5": float(period_ics[5]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": int(n_total),
        "n_months": len(t3_monthly),
    }


def generate_event_masks(df: pl.DataFrame, events_df: pl.DataFrame) -> pl.DataFrame:
    """为所有筛选事件生成 boolean mask 列

    Args:
        df: 含日内特征 + 前向收益的 DataFrame
        events_df: 筛选后的事件表 (含 feature, state, event_name)

    Returns:
        df 新增 {event_name}_mask 列 (boolean)
    """
    # 收集每个 feature 需要的分位
    feature_set = set(events_df["feature"].unique().to_list())
    print(f"  需要计算分位的特征数: {len(feature_set)}")

    # 为每个特征添加分位列
    for feature in feature_set:
        df = add_feature_quantiles(df, feature)

    # 为每个事件生成 mask 列
    print(f"  生成 {len(events_df)} 个事件的 mask 列...")
    for r in events_df.iter_rows(named=True):
        event_name = r["event_name"]
        feature = r["feature"]
        state = r["state"]
        mask_expr = make_state_mask(feature, state)
        df = df.with_columns(mask_expr.cast(pl.Boolean).alias(f"_mask_{event_name}"))

    # 删除分位列 (mask 已生成)
    for feature in feature_set:
        df = drop_feature_quantiles(df, feature)

    return df


def compute_combo_ic(df: pl.DataFrame, mask_col_a: str, mask_col_b: str,
                     single_ic_a: float, single_ic_b: float) -> dict:
    """计算两个事件 AND 组合的 IC (使用 fast 版本避免 join)"""
    mask = pl.col(mask_col_a) & pl.col(mask_col_b)
    ic_data = compute_ic_from_mask_fast(df, mask)
    if ic_data is None:
        return None

    # lift = |combo_ic| / avg(|single_ic_a|, |single_ic_b|)
    avg_single_ic = (abs(single_ic_a) + abs(single_ic_b)) / 2
    lift = abs(ic_data["fused_ic"]) / avg_single_ic if avg_single_ic > 1e-8 else 0.0

    ic_data["lift"] = float(lift)
    ic_data["single_ic_a"] = float(single_ic_a)
    ic_data["single_ic_b"] = float(single_ic_b)
    return ic_data


def compute_fitness(ic_data: dict, max_support: int) -> float:
    """计算 fitness 分数"""
    ic_norm = min(abs(ic_data["fused_ic"]) / 0.02, 1.0)  # IC 归一化到 [0, 1], 0.02 为上限
    stab_norm = ic_data["stability"]
    support_norm = min(ic_data["support"] / max_support, 1.0) if max_support > 0 else 0.0
    lift_norm = min(ic_data.get("lift", 0.0) / 2.0, 1.0)  # lift 归一化到 [0, 1], 2.0 为上限

    fitness = (W_IC * ic_norm + W_STAB * stab_norm +
               W_SUPPORT * support_norm + W_LIFT * lift_norm)
    return float(fitness)


def discover_pairs(df: pl.DataFrame, events_df: pl.DataFrame) -> pl.DataFrame:
    """Stage 2: 配对发现

    Returns:
        DataFrame [pair_id, event_a, event_b, fused_ic, stability, support, lift, fitness, ...]
    """
    print(f"\n[Stage 2] 配对发现: C({len(events_df)}, 2) = {len(events_df)*(len(events_df)-1)//2} 个候选")

    # 构建 event_name -> single_ic 映射
    single_ic_map = {r["event_name"]: r["fused_ic"] for r in events_df.iter_rows(named=True)}
    event_names = events_df["event_name"].to_list()

    # 找最大 support 用于归一化
    max_support = max(events_df["support"].max(), 1)

    results = []
    t0 = time.time()
    n_pairs = 0
    n_total = len(event_names) * (len(event_names) - 1) // 2
    n_checked = 0

    for ea, eb in combinations(event_names, 2):
        n_checked += 1
        ic_data = compute_combo_ic(
            df, f"_mask_{ea}", f"_mask_{eb}",
            single_ic_map[ea], single_ic_map[eb]
        )
        if ic_data is None:
            if n_checked % 100 == 0:
                elapsed = time.time() - t0
                print(f"    进度: {n_checked}/{n_total} ({n_pairs} 有效, {elapsed:.1f}s)")
            continue

        ic_data["event_a"] = ea
        ic_data["event_b"] = eb
        ic_data["pair_signature"] = f"{ea}+{eb}"
        ic_data["fitness"] = compute_fitness(ic_data, max_support)
        results.append(ic_data)
        n_pairs += 1

        if n_checked % 50 == 0:
            elapsed = time.time() - t0
            print(f"    进度: {n_checked}/{n_total} ({n_pairs} 有效, {elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"  有效配对: {n_pairs}/{n_total} ({elapsed:.1f}s)")

    if not results:
        return pl.DataFrame()

    pairs_df = pl.DataFrame(results)

    # 筛选: |IC|>IC_THRESHOLD, stability>STABILITY_THRESHOLD, support>=SUPPORT_MIN
    screened = pairs_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    )
    print(f"  筛选后 (|IC|>{IC_THRESHOLD}, stab>{STABILITY_THRESHOLD}, support>={SUPPORT_MIN}): {len(screened)} 个配对")

    # 按 fitness 降序, 取 top MAX_PAIRS
    screened = screened.sort("fitness", descending=True).head(MAX_PAIRS)
    print(f"  Top {len(screened)} 配对 (按 fitness 排序)")

    return screened


def discover_triples(df: pl.DataFrame, pairs_df: pl.DataFrame,
                     events_df: pl.DataFrame) -> pl.DataFrame:
    """Stage 3: 三元发现 (从 top 配对扩展第三个事件)"""
    if pairs_df.is_empty():
        return pl.DataFrame()

    top_pairs = pairs_df.head(MAX_PAIRS_FOR_TRIPLES)
    print(f"\n[Stage 3] 三元发现: 从 top {len(top_pairs)} 配对扩展")

    single_ic_map = {r["event_name"]: r["fused_ic"] for r in events_df.iter_rows(named=True)}
    event_names = events_df["event_name"].to_list()
    max_support = max(events_df["support"].max(), 1)

    results = []
    t0 = time.time()
    n_triples = 0

    for pair_r in top_pairs.iter_rows(named=True):
        ea = pair_r["event_a"]
        eb = pair_r["event_b"]
        pair_ic = pair_r["fused_ic"]

        for ec in event_names:
            if ec in (ea, eb):
                continue

            mask = (pl.col(f"_mask_{ea}") & pl.col(f"_mask_{eb}") & pl.col(f"_mask_{ec}"))
            ic_data = compute_ic_from_mask_fast(df, mask)
            if ic_data is None:
                continue

            # lift = |triple_ic| / avg(|pair_ic|, |single_ic_c|)
            avg_base = (abs(pair_ic) + abs(single_ic_map[ec])) / 2
            lift = abs(ic_data["fused_ic"]) / avg_base if avg_base > 1e-8 else 0.0
            ic_data["lift"] = float(lift)
            ic_data["event_a"] = ea
            ic_data["event_b"] = eb
            ic_data["event_c"] = ec
            ic_data["triple_signature"] = f"{ea}+{eb}+{ec}"
            ic_data["fitness"] = compute_fitness(ic_data, max_support)
            results.append(ic_data)
            n_triples += 1

    elapsed = time.time() - t0
    print(f"  有效三元: {n_triples} ({elapsed:.1f}s)")

    if not results:
        return pl.DataFrame()

    triples_df = pl.DataFrame(results)

    screened = triples_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    )
    print(f"  筛选后: {len(screened)} 个三元")

    screened = screened.sort("fitness", descending=True).head(MAX_TRIPLES)
    print(f"  Top {len(screened)} 三元 (按 fitness 排序)")

    return screened


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 3: 跨周期 combo genome 发现")
    print(f"{'='*70}")

    # 1. 加载筛选后的事件
    events_path = OUTPUT_DIR / "intraday_event_screened.parquet"
    print(f"\n[1/5] 加载筛选事件: {events_path}")
    events_df = pl.read_parquet(str(events_path))
    print(f"  {len(events_df)} 个单事件")

    # 2. 加载日内特征 + 收益
    features_path = OUTPUT_DIR / "intraday_features_pilot.parquet"
    print(f"\n[2/5] 加载日内特征: {features_path}")
    features = pl.read_parquet(str(features_path))
    start_date = features["date"].min()
    end_date = features["date"].max()

    print(f"  加载收盘价 + 前向收益 ({start_date} ~ {end_date})...")
    closes = load_close_prices(start_date, end_date)

    df = features.join(closes.select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ), on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df)} 行")

    # 3. 生成事件 mask 列
    print(f"\n[3/5] 生成事件 mask 列...")
    df = generate_event_masks(df, events_df)
    mask_cols = [c for c in df.columns if c.startswith("_mask_")]
    print(f"  生成 {len(mask_cols)} 个 mask 列")

    # 4. Stage 2: 配对发现
    print(f"\n[4/5] Stage 2: 配对发现")
    pairs_df = discover_pairs(df, events_df)

    # 5. Stage 3: 三元发现
    print(f"\n[5/5] Stage 3: 三元发现")
    triples_df = discover_triples(df, pairs_df, events_df)

    # 保存结果
    print(f"\n{'='*70}")
    print(f" 保存结果")
    print(f"{'='*70}")

    if not pairs_df.is_empty():
        pairs_path = OUTPUT_DIR / "combo_pairs.parquet"
        pairs_df.write_parquet(str(pairs_path))
        print(f"  配对: {pairs_path} ({len(pairs_df)} 行)")

    if not triples_df.is_empty():
        triples_path = OUTPUT_DIR / "combo_triples.parquet"
        triples_df.write_parquet(str(triples_path))
        print(f"  三元: {triples_path} ({len(triples_df)} 行)")

    # 合并 genome
    genome_frames = []
    if not pairs_df.is_empty():
        genome_frames.append(
            pairs_df.select([
                pl.col("pair_signature").alias("event_signature"),
                pl.col("fused_ic"), pl.col("stability"), pl.col("support"),
                pl.col("lift"), pl.col("fitness"),
                pl.col("ic_t1"), pl.col("ic_t3"), pl.col("ic_t5"),
            ]).with_columns(pl.lit("pair").alias("combo_type"))
        )
    if not triples_df.is_empty():
        genome_frames.append(
            triples_df.select([
                pl.col("triple_signature").alias("event_signature"),
                pl.col("fused_ic"), pl.col("stability"), pl.col("support"),
                pl.col("lift"), pl.col("fitness"),
                pl.col("ic_t1"), pl.col("ic_t3"), pl.col("ic_t5"),
            ]).with_columns(pl.lit("triple").alias("combo_type"))
        )

    if genome_frames:
        genome_df = pl.concat(genome_frames, how="diagonal_relaxed")
        genome_df = genome_df.sort("fitness", descending=True)
        genome_path = OUTPUT_DIR / "combo_genome.parquet"
        genome_df.write_parquet(str(genome_path))
        print(f"  Genome: {genome_path} ({len(genome_df)} 行)")

    # 打印 top combo
    if not pairs_df.is_empty():
        print(f"\n{'='*100}")
        print(f" Top 15 配对 (按 fitness 排序)")
        print(f"{'='*100}")
        print(f"  {'pair_signature':<70} {'fused_ic':>9} {'stab':>6} {'lift':>6} {'fitness':>8} {'support':>8}")
        print(f"  {'-'*70} {'-'*9} {'-'*6} {'-'*6} {'-'*8} {'-'*8}")
        for r in pairs_df.head(15).iter_rows(named=True):
            sig = r["pair_signature"]
            if len(sig) > 70:
                sig = sig[:67] + "..."
            print(f"  {sig:<70} {r['fused_ic']:>9.4f} {r['stability']:>6.2f} {r['lift']:>6.2f} {r['fitness']:>8.4f} {r['support']:>8}")

    if not triples_df.is_empty():
        print(f"\n{'='*100}")
        print(f" Top 10 三元 (按 fitness 排序)")
        print(f"{'='*100}")
        print(f"  {'triple_signature':<80} {'fused_ic':>9} {'stab':>6} {'lift':>6} {'fitness':>8}")
        print(f"  {'-'*80} {'-'*9} {'-'*6} {'-'*6} {'-'*8}")
        for r in triples_df.head(10).iter_rows(named=True):
            sig = r["triple_signature"]
            if len(sig) > 80:
                sig = sig[:77] + "..."
            print(f"  {sig:<80} {r['fused_ic']:>9.4f} {r['stability']:>6.2f} {r['lift']:>6.2f} {r['fitness']:>8.4f}")

    # 统计: lift 分布
    if not pairs_df.is_empty():
        print(f"\n{'='*60}")
        print(f" 配对 lift 分布 (lift > 1.0 表示组合有协同效应)")
        print(f"{'='*60}")
        pairs_df = pairs_df.with_columns(
            pl.when(pl.col("lift") < 0.5).then(pl.lit("<0.5"))
            .when(pl.col("lift") < 0.8).then(pl.lit("0.5-0.8"))
            .when(pl.col("lift") < 1.0).then(pl.lit("0.8-1.0"))
            .when(pl.col("lift") < 1.2).then(pl.lit("1.0-1.2"))
            .when(pl.col("lift") < 1.5).then(pl.lit("1.2-1.5"))
            .when(pl.col("lift") < 2.0).then(pl.lit("1.5-2.0"))
            .otherwise(pl.lit(">=2.0"))
            .alias("lift_bin")
        )
        lift_stats = pairs_df.group_by("lift_bin").agg(
            pl.len().alias("n_pairs"),
            pl.col("fused_ic").mean().alias("avg_ic"),
            pl.col("fitness").mean().alias("avg_fitness"),
        ).sort("lift_bin")
        print(lift_stats)

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
