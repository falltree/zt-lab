"""MP-Native Phase 4: MP-native 物种构建 (全新物种, 不复用 HUNTER/BREAKOUT/REVERSAL/CITIZEN)

基于 Phase 2 (38 单事件) + Phase 3 (300 combo) 的物理意义聚类, 构建 4 个全新物种:

物种设计 (基于日内事件的物理意义, 而非旧版的日线逻辑):
  1. SP_INTRADAY_DAMPING (日内衰减物种):
     - 物理意义: 日内动量/斜率走弱 (trend_dn) → 短期反转效应
     - 核心事件: afternoon_mom_trend_dn, intraday_slope_trend_dn, intraday_mom_trend_dn
     - 日线无法捕捉: 旧版只看日线 close, 看不到日内 4 bar 的动量衰减

  2. SP_LUNCH_TRANSITION (午休切换物种):
     - 物理意义: 午休前后 (bar2→bar3) 资金切换, lunch_shift 突破 → 趋势延续
     - 核心事件: lunch_shift_break_down_p70, lunch_shift_trend_up, lunch_shift_break_up_p30
     - 日线无法捕捉: 旧版看不到午休前后的资金流向切换

  3. SP_VOL_PRICE_SYNC (量价共振物种):
     - 物理意义: vol 因子日内变化 + 价格类因子 (k/rsi1) 同向 → 量价共振
     - 核心配对: vol+k (lift=1.54), vol+rsi1
     - 日线无法捕捉: 旧版无法识别日内量能与价格的同步关系

  4. SP_EXTREME_REVERSAL (极端反转物种):
     - 物理意义: 日内因子触及极端低位 (extreme_low) → 超跌反弹
     - 核心事件: intraday_mom_extreme_low, afternoon_mom_extreme_low, close_position_extreme_low
     - 日线无法捕捉: 旧版只能看日线级别的超卖, 看不到日内极端低位

物种评分逻辑 (全新, 不复用旧版 enhanced_score):
  - 每个物种定义其事件集合 (单事件 + combo 配对)
  - 对每只股票, 计算其触发了哪些事件
  - 物种得分 = Σ(触发事件的 fused_ic × lift) / Σ(lift)  — IC 加权, lift 作为权重
  - 单事件 lift = 1.0 (无协同)
  - 最终选股: 每个物种选 top 20, 跨物种去重后输出

输入:
  - sandbox/experiments/mp_native/intraday_features_pilot.parquet (Phase 1)
  - sandbox/experiments/mp_native/intraday_event_screened.parquet (Phase 2, 38 单事件)
  - sandbox/experiments/mp_native/combo_pairs.parquet (Phase 3, 300 combo)

输出:
  - sandbox/experiments/mp_native/species_scores.parquet (每日每股票每物种得分)
  - sandbox/experiments/mp_native/species_top20.parquet (每日每物种 top20)
  - sandbox/experiments/mp_native/species_definition.parquet (物种定义: 事件 → 物种映射)

用法:
  python3 sandbox/experiments/mp_native/04_mp_native_species.py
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

# 动态导入 Phase 2
_spec = importlib.util.spec_from_file_location(
    "phase2",
    str(Path(__file__).parent / "02_intraday_event_ic.py")
)
phase2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase2)

load_close_prices = phase2.load_close_prices
add_feature_quantiles = phase2.add_feature_quantiles
drop_feature_quantiles = phase2.drop_feature_quantiles
make_state_mask = phase2.make_state_mask
compute_ic_from_mask_fast = None  # 从 phase3 导入
IC_PERIODS = phase2.IC_PERIODS

# 动态导入 Phase 3 的 fast IC
_spec3 = importlib.util.spec_from_file_location(
    "phase3",
    str(Path(__file__).parent / "03_combo_genome_discovery.py")
)
phase3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(phase3)
compute_ic_from_mask_fast = phase3.compute_ic_from_mask_fast

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"


# ============== 物种定义 ==============

# 4 个全新物种 (基于日内事件的物理意义聚类)
SPECIES_DEFINITIONS = {
    "SP_INTRADAY_DAMPING": {
        "description": "日内衰减物种: 日内动量/斜率走弱 → 短期反转",
        "feature_keywords": ["afternoon_mom", "intraday_slope", "intraday_mom"],
        "state_keywords": ["trend_dn"],
        "factor_keywords": ["rsi1", "macd", "k", "cci", "vol"],  # 全部因子
    },
    "SP_LUNCH_TRANSITION": {
        "description": "午休切换物种: 午休前后资金切换 → 趋势延续",
        "feature_keywords": ["lunch_shift"],
        "state_keywords": ["trend_up", "break_up_p30", "break_down_p70", "trend_dn"],
        "factor_keywords": ["rsi1", "macd", "k", "cci", "vol"],
    },
    "SP_VOL_PRICE_SYNC": {
        "description": "量价共振物种: vol 因子 + 价格类因子同向 → 量价共振",
        "feature_keywords": ["intraday_mom", "intraday_slope", "afternoon_mom", "lunch_shift"],
        "state_keywords": ["trend_up", "break_up_p30", "break_down_p70", "trend_dn", "extreme_low"],
        "factor_keywords": ["vol"],  # vol 必须出现在配对中
        "pair_only": True,  # 只用 combo, 不用单事件
        "pair_partner_factors": ["k", "rsi1"],  # vol 的配对伙伴必须是价格类
    },
    "SP_EXTREME_REVERSAL": {
        "description": "极端反转物种: 日内因子触及极端低位 → 超跌反弹",
        "feature_keywords": ["intraday_mom", "afternoon_mom", "close_position", "intraday_cv"],
        "state_keywords": ["extreme_low"],
        "factor_keywords": ["rsi1", "macd", "k", "cci", "vol"],
    },
}


def classify_event_to_species(event_name: str, factor: str, feature: str, state: str) -> list:
    """将单事件分类到物种 (一个事件可属于多个物种)

    Returns:
        物种 ID 列表
    """
    species_list = []
    for sp_id, sp_def in SPECIES_DEFINITIONS.items():
        if sp_def.get("pair_only", False):
            continue  # pair_only 物种不用单事件
        if factor not in sp_def["factor_keywords"]:
            continue
        if feature not in sp_def["feature_keywords"]:
            continue
        if state not in sp_def["state_keywords"]:
            continue
        species_list.append(sp_id)
    return species_list


def classify_pair_to_species(event_a: str, event_b: str,
                              fa: str, fta: str, sa: str,
                              fb: str, ftb: str, sb: str) -> list:
    """将 combo 配对分类到物种

    Returns:
        物种 ID 列表 (一个配对可属于多个物种)
    """
    species_list = []
    factors = {fa, fb}
    features = {fta, ftb}
    states = {sa, sb}

    for sp_id, sp_def in SPECIES_DEFINITIONS.items():
        # factor 检查: 至少一个因子在关键词中
        if not (factors & set(sp_def["factor_keywords"])):
            continue

        # pair_only 物种: vol 必须出现, 且伙伴必须是价格类
        if sp_def.get("pair_only", False):
            if "vol" not in factors:
                continue
            partner_factors = sp_def.get("pair_partner_factors", [])
            non_vol = factors - {"vol"}
            if not non_vol:  # vol+vol 不算
                continue
            if not (non_vol & set(partner_factors)):
                continue
        else:
            # 非 pair_only: 至少一个 feature 在关键词中
            if not (features & set(sp_def["feature_keywords"])):
                continue

        # state 检查: 至少一个状态在关键词中
        if not (states & set(sp_def["state_keywords"])):
            continue

        species_list.append(sp_id)
    return species_list


# ============== 事件解析 ==============

FEATURES = ['intraday_mom', 'morning_mom', 'afternoon_mom', 'lunch_shift',
            'intraday_cv', 'intraday_slope', 'close_position']
FACTORS = ['rsi1', 'macd', 'k', 'vol', 'cci']
STATES = ['extreme_low', 'extreme_high', 'break_up_p30', 'break_down_p70', 'trend_up', 'trend_dn']


def parse_event(name: str) -> tuple:
    """解析事件名: INTRA_{factor}_{feature}_{state} → (factor, feature, state)"""
    factor = ''
    for f in FACTORS:
        if name.startswith(f'INTRA_{f}_'):
            factor = f
            break
    feature = ''
    for ft in FEATURES:
        if f'_{ft}_' in name:
            feature = ft
            break
    state = ''
    for s in STATES:
        if name.endswith('_' + s):
            state = s
            break
    return factor, feature, state


# ============== 物种事件映射构建 ==============

def build_species_event_map(single_df: pl.DataFrame, pairs_df: pl.DataFrame) -> pl.DataFrame:
    """构建 物种 → 事件/combo 映射表

    Returns:
        DataFrame [species_id, source_type, event_signature, factor, feature, state,
                   fused_ic, lift, weight]
        weight = fused_ic * lift (用于物种得分加权)
    """
    rows = []

    # 1. 单事件分类
    print("  分类单事件到物种...")
    for r in single_df.iter_rows(named=True):
        ev = r["event_name"]
        f, ft, s = parse_event(ev)
        sp_list = classify_event_to_species(ev, f, ft, s)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "source_type": "single",
                "event_signature": ev,
                "factor_a": f, "feature_a": ft, "state_a": s,
                "factor_b": "", "feature_b": "", "state_b": "",
                "fused_ic": r["fused_ic"],
                "lift": 1.0,  # 单事件 lift=1.0
                "weight": abs(r["fused_ic"]) * 1.0,
            })

    # 2. combo 配对分类
    print("  分类 combo 配对到物种...")
    for r in pairs_df.iter_rows(named=True):
        ea, eb = r["event_a"], r["event_b"]
        fa, fta, sa = parse_event(ea)
        fb, ftb, sb = parse_event(eb)
        sp_list = classify_pair_to_species(ea, eb, fa, fta, sa, fb, ftb, sb)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "source_type": "pair",
                "event_signature": r["pair_signature"],
                "factor_a": fa, "feature_a": fta, "state_a": sa,
                "factor_b": fb, "feature_b": ftb, "state_b": sb,
                "fused_ic": r["fused_ic"],
                "lift": r["lift"],
                "weight": abs(r["fused_ic"]) * r["lift"],
            })

    return pl.DataFrame(rows)


# ============== 物种得分计算 ==============

def compute_species_scores(df: pl.DataFrame, species_event_map: pl.DataFrame,
                            events_df: pl.DataFrame) -> pl.DataFrame:
    """对每只股票每个交易日, 计算各物种得分

    物种得分 = Σ(触发事件的 weight) / Σ(所有事件的 weight)
              × sign(物种平均 IC)  — 保留 IC 方向

    Args:
        df: 含 mask 列的 DataFrame
        species_event_map: 物种 → 事件映射
        events_df: 38 个单事件 (含 event_name)

    Returns:
        DataFrame [date, symbol, species_id, species_score, n_triggered, n_total]
    """
    print("\n  计算物种得分...")

    # 为每个物种收集其事件列表和权重
    species_events = {}
    for r in species_event_map.iter_rows(named=True):
        sp_id = r["species_id"]
        if sp_id not in species_events:
            species_events[sp_id] = {
                "events": [],  # [(event_signature, mask_col, weight, fused_ic)]
                "total_weight": 0.0,
                "sum_ic": 0.0,
                "n_events": 0,
            }
        # 确定 mask 列名
        sig = r["event_signature"]
        if r["source_type"] == "single":
            mask_col = f"_mask_{sig}"
        else:
            # combo: mask = mask_a & mask_b
            # 解析 pair_signature: event_a+event_b
            parts = sig.split("+")
            if len(parts) == 2:
                mask_col = (f"_mask_{parts[0]}", f"_mask_{parts[1]}")
            else:
                continue

        species_events[sp_id]["events"].append({
            "signature": sig,
            "mask_col": mask_col,
            "weight": r["weight"],
            "fused_ic": r["fused_ic"],
        })
        species_events[sp_id]["total_weight"] += r["weight"]
        species_events[sp_id]["sum_ic"] += r["fused_ic"]
        species_events[sp_id]["n_events"] += 1

    # 打印物种事件分布
    print(f"\n  物种事件分布:")
    print(f"  {'species_id':<25} {'n_events':>10} {'total_weight':>14} {'avg_ic':>10} {'ic_dir':>8}")
    print(f"  {'-'*25} {'-'*10} {'-'*14} {'-'*10} {'-'*8}")
    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_dir = "+" if avg_ic > 0 else "-"
        print(f"  {sp_id:<25} {info['n_events']:>10} {info['total_weight']:>14.4f} {avg_ic:>10.4f} {ic_dir:>8}")

    # 对每个物种计算得分
    # 物种得分逻辑:
    #   对每行 (date, symbol), 检查触发了哪些事件
    #   score = Σ(触发事件的 weight) / total_weight × sign(avg_ic)
    #   这样 score ∈ [-1, 1], 保留 IC 方向

    all_scores = []
    t0 = time.time()

    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_sign = 1.0 if avg_ic > 0 else -1.0
        total_weight = info["total_weight"]

        if total_weight <= 0:
            continue

        print(f"\n  计算 {sp_id} 得分 ({info['n_events']} 事件, avg_ic={avg_ic:.4f}, sign={ic_sign})...")

        # 为每个事件计算触发权重
        # 触发权重 = weight × mask (boolean → 0/1)
        trigger_cols = []
        for i, ev in enumerate(info["events"]):
            col_name = f"_trig_{sp_id}_{i}"
            mask_col = ev["mask_col"]
            if isinstance(mask_col, tuple):
                # combo: mask_a & mask_b
                mask_expr = pl.col(mask_col[0]) & pl.col(mask_col[1])
            else:
                mask_expr = pl.col(mask_col)
            df = df.with_columns(
                (mask_expr.cast(pl.Float32) * float(ev["weight"])).alias(col_name)
            )
            trigger_cols.append(col_name)

        # 物种得分 = sum(trigger_cols) / total_weight × ic_sign
        score_expr = sum(pl.col(c) for c in trigger_cols) / float(total_weight) * ic_sign
        df = df.with_columns(score_expr.cast(pl.Float32).alias(f"_score_{sp_id}"))

        # 删除临时触发列
        df = df.drop(trigger_cols)

        # 收集得分
        sp_scores = df.select([
            "date", "symbol",
            pl.col(f"_score_{sp_id}").alias("species_score"),
            pl.lit(sp_id).alias("species_id"),
        ]).filter(pl.col("species_score").abs() > 1e-6)
        all_scores.append(sp_scores)

        elapsed = time.time() - t0
        n_active = len(sp_scores)
        print(f"    有效得分行: {n_active} ({elapsed:.1f}s)")

    if not all_scores:
        return pl.DataFrame()

    scores_df = pl.concat(all_scores, how="diagonal_relaxed")
    return scores_df


# ============== Top20 选股 ==============

def select_top20_per_species(scores_df: pl.DataFrame, top_n: int = 20) -> pl.DataFrame:
    """每个物种每日选 top_n (按 species_score 降序)

    Returns:
        DataFrame [date, species_id, rank, symbol, species_score, norm_score]
        norm_score: 物种内截面 rank 归一化到 [0, 1], 用于跨物种可比
    """
    if scores_df.is_empty():
        return pl.DataFrame()

    # 物种内截面 rank 归一化 (每日每物种, rank / n)
    # 这样各物种得分在同一 [0, 1] 尺度上可比
    n_per_day_species = scores_df.group_by(["date", "species_id"]).len().rename({"len": "n_total"})
    scores_df = scores_df.join(n_per_day_species, on=["date", "species_id"], how="left")
    scores_df = scores_df.with_columns(
        (pl.col("species_score").rank(method="average", descending=True).over(["date", "species_id"])
         / pl.col("n_total")).alias("norm_score")
    )

    # 按 (date, species_id) 分组, 取 score 降序 top_n
    top20 = scores_df.with_columns(
        pl.col("species_score").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("rank")
    ).filter(pl.col("rank") <= top_n).sort(["date", "species_id", "rank"])

    return top20


def select_final_top20_diverse(top20_df: pl.DataFrame, n_species: int = 4,
                                top_n: int = 20) -> pl.DataFrame:
    """跨物种多样性选股: 每个物种等额配额 (top_n // n_species), 去重后补足

    1. 每个物种每日选 top (top_n // n_species) 只, 用 norm_score 跨物种可比
    2. 同一股票被多物种选中时, 归到 norm_score 最高的物种
    3. 若去重后不足 top_n, 从各物种剩余 top 中按 norm_score 补足

    Returns:
        DataFrame [date, final_rank, species_id, symbol, species_score, norm_score]
    """
    if top20_df.is_empty():
        return pl.DataFrame()

    quota = max(top_n // n_species, 1)  # 每物种配额
    print(f"  每物种配额: {quota} (共 {n_species} 物种, 目标 {top_n})")

    # Step 1: 每物种每日取 top `quota` (按 norm_score 降序)
    candidates = top20_df.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("sp_rank")
    ).filter(pl.col("sp_rank") <= quota)

    # Step 2: 同一股票 (date, symbol) 被多物种选中, 保留 norm_score 最高的
    candidates = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "symbol"]).alias("_sym_rank")
    ).filter(pl.col("_sym_rank") == 1).drop("_sym_rank")

    # Step 3: 按 (date, norm_score 降序) 排序, 取 top_n
    final = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("final_rank")
    ).filter(pl.col("final_rank") <= top_n)

    # Step 4: 若不足 top_n, 从各物种剩余 top 中按 norm_score 补足
    # 收集已选 (date, symbol)
    selected_keys = final.select(["date", "symbol"]).unique()

    # 候选补足池: top20 中未入选的, 按 norm_score 降序
    pool = top20_df.join(
        selected_keys, on=["date", "symbol"], how="anti"
    ).sort(["date", "norm_score"], descending=[False, True])

    # 已有数量
    n_have = final.group_by("date").len().rename({"len": "n_have"})
    needed_map = n_have.with_columns((top_n - pl.col("n_have")).alias("n_need")).filter(pl.col("n_need") > 0)

    # 为每个 date 补足
    pool = pool.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("_pool_rank")
    )
    # join needed (含 n_need) 和 n_have
    pool = pool.join(needed_map.select(["date", "n_need"]), on="date", how="inner")
    pool = pool.join(n_have, on="date", how="left")
    supplement = pool.filter(pl.col("_pool_rank") <= pl.col("n_need"))

    # 为补足的赋 final_rank (从 n_have+1 开始)
    supplement = supplement.with_columns(
        (pl.col("n_have") + pl.col("_pool_rank")).alias("final_rank")
    ).drop(["n_need", "_pool_rank", "n_have"])

    # 合并
    final_cols = ["date", "final_rank", "species_id", "symbol", "species_score", "norm_score"]
    final = final.select(final_cols)
    supplement = supplement.select(final_cols)
    final_all = pl.concat([final, supplement], how="diagonal_relaxed").sort(["date", "final_rank"])

    return final_all


# ============== 主流程 ==============

def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 4: MP-native 物种构建")
    print(f"{'='*70}")

    # 1. 加载单事件 + combo
    print(f"\n[1/5] 加载事件数据")
    single_df = pl.read_parquet(str(OUTPUT_DIR / "intraday_event_screened.parquet"))
    pairs_df = pl.read_parquet(str(OUTPUT_DIR / "combo_pairs.parquet"))
    print(f"  单事件: {len(single_df)} 个")
    print(f"  combo 配对: {len(pairs_df)} 个")

    # 2. 构建物种 → 事件映射
    print(f"\n[2/5] 构建物种 → 事件映射")
    species_event_map = build_species_event_map(single_df, pairs_df)
    print(f"  总映射: {len(species_event_map)} 条")

    # 按物种统计
    sp_stats = species_event_map.group_by("species_id").agg(
        pl.len().alias("n_events"),
        pl.col("source_type").filter(pl.col("source_type") == "single").count().alias("n_single"),
        pl.col("source_type").filter(pl.col("source_type") == "pair").count().alias("n_pair"),
        pl.col("fused_ic").mean().alias("avg_ic"),
        pl.col("lift").mean().alias("avg_lift"),
        pl.col("weight").sum().alias("total_weight"),
    ).sort("species_id")
    print(f"\n  物种统计:")
    print(sp_stats)

    # 保存物种定义
    sp_def_path = OUTPUT_DIR / "species_definition.parquet"
    species_event_map.write_parquet(str(sp_def_path))
    print(f"\n  物种定义保存: {sp_def_path}")

    # 3. 加载日内特征 + 收益 + 生成 mask
    print(f"\n[3/5] 加载日内特征 + 生成 mask")
    features = pl.read_parquet(str(OUTPUT_DIR / "intraday_features_pilot.parquet"))
    start_date = features["date"].min()
    end_date = features["date"].max()
    print(f"  特征: {start_date} ~ {end_date}, {len(features)} 行")

    print(f"  加载收盘价 + 前向收益...")
    closes = load_close_prices(start_date, end_date)
    df = features.join(closes.select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ), on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df)} 行")

    # 生成所有事件的 mask 列
    print(f"  生成事件 mask 列...")
    feature_set = set(single_df["feature"].unique().to_list())
    for feature in feature_set:
        df = add_feature_quantiles(df, feature)

    # 单事件 mask
    for r in single_df.iter_rows(named=True):
        ev = r["event_name"]
        mask_expr = make_state_mask(r["feature"], r["state"])
        df = df.with_columns(mask_expr.cast(pl.Boolean).alias(f"_mask_{ev}"))

    # 删除分位列
    for feature in feature_set:
        df = drop_feature_quantiles(df, feature)

    n_masks = len([c for c in df.columns if c.startswith("_mask_")])
    print(f"  生成 {n_masks} 个 mask 列")

    # 4. 计算物种得分
    print(f"\n[4/5] 计算物种得分")
    scores_df = compute_species_scores(df, species_event_map, single_df)

    if scores_df.is_empty():
        print("  ✗ 无有效得分")
        return

    # 保存得分
    scores_path = OUTPUT_DIR / "species_scores.parquet"
    scores_df.write_parquet(str(scores_path))
    print(f"\n  得分保存: {scores_path} ({len(scores_df)} 行)")

    # 得分分布
    print(f"\n  物种得分分布:")
    score_stats = scores_df.group_by("species_id").agg(
        pl.len().alias("n_rows"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("species_score").std().alias("std_score"),
        pl.col("species_score").min().alias("min_score"),
        pl.col("species_score").max().alias("max_score"),
        pl.col("species_score").quantile(0.95).alias("p95_score"),
    ).sort("species_id")
    print(score_stats)

    # 5. 选 top20
    print(f"\n[5/5] 每日每物种选 Top20 (物种内 rank 归一化)")
    top20_df = select_top20_per_species(scores_df, top_n=20)
    top20_path = OUTPUT_DIR / "species_top20.parquet"
    top20_df.write_parquet(str(top20_path))
    print(f"  Top20 保存: {top20_path} ({len(top20_df)} 行)")

    # Top20 统计
    n_dates = top20_df["date"].n_unique()
    n_species = top20_df["species_id"].n_unique()
    print(f"  覆盖: {n_dates} 个交易日 × {n_species} 个物种")

    # 物种 top20 数量分布
    print(f"\n  各物种 top20 数量 (按原始 species_score):")
    sp_top20_stats = top20_df.group_by("species_id").agg(
        pl.len().alias("n_top20"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("norm_score").mean().alias("avg_norm_score"),
    ).sort("species_id")
    print(sp_top20_stats)

    # 跨物种多样性选股 (每物种等额配额, 去重后补足)
    print(f"\n  跨物种多样性选股 (每物种配额 5, 去重后补足):")
    n_sp = top20_df["species_id"].n_unique()
    final_top20 = select_final_top20_diverse(top20_df, n_species=n_sp, top_n=20)

    final_path = OUTPUT_DIR / "final_top20.parquet"
    final_top20.write_parquet(str(final_path))
    print(f"  最终 Top20 保存: {final_path} ({len(final_top20)} 行)")

    # 最终 top20 的物种分布
    print(f"\n  最终 Top20 物种分布 (多样性保证):")
    final_sp_dist = final_top20.group_by("species_id").agg(
        pl.len().alias("n"),
        pl.col("species_score").mean().alias("avg_score"),
        pl.col("norm_score").mean().alias("avg_norm_score"),
    ).sort("n", descending=True)
    print(final_sp_dist)

    # 6. 样本预览: 最新交易日的 top20
    latest_date = final_top20["date"].max()
    print(f"\n{'='*80}")
    print(f" 最新交易日 ({latest_date}) 最终 Top20")
    print(f"{'='*80}")
    print(f"  {'rank':>4} {'symbol':>10} {'species_id':<25} {'score':>10} {'norm':>8}")
    print(f"  {'-'*4} {'-'*10} {'-'*25} {'-'*10} {'-'*8}")
    latest = final_top20.filter(pl.col("date") == latest_date).head(20)
    for r in latest.iter_rows(named=True):
        print(f"  {r['final_rank']:>4} {r['symbol']:>10} {r['species_id']:<25} {r['species_score']:>10.4f} {r['norm_score']:>8.4f}")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
