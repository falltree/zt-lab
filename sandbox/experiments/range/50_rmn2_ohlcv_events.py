"""阶段50: RMN v2 结构特征事件发现 — 从未使用的 18 个结构特征生成新事件

背景:
  现有 346 个事件全部基于 33 个技术因子 (pdi/mdi/adx/.../cci)
  features parquet 中有 18 个结构特征 NEVER 用于事件生成:
    - rp_20d/rp_60d/rp_120d: 滚动百分位 [0,1] (价格在 N 日区间中的位置)
    - z_20d/z_60d: z-score (价格偏离度)
    - range_narrow_60d/range_compress_20d: 区间压缩度
    - fb_down_20d/fb_down_60d/fb_up_20d: 旗形突破标记 (0/1)
    - vol_ratio_5d/vol_ratio_35d/mavol5_ratio: 量比
    - vol_spike_low: 低位放量标记 (0/1, 极稀有 1747/580k)
    - cs_pct_rp_20d/cs_pct_z_20d/cs_pct_rsi1/cs_pct_band_width: 截面分位 [0,1]

  这些特征与 33 个技术因子正交, 是新的 Alpha 源

方法:
  Phase A: 用 6 种模板生成结构事件 (S_ 前缀, 与 L3_/ext_/brk_ 区分)
    - S_ext_X_low/high: 极端区 (Type A: [0,1] 用 0.1/0.9, Type B: z 用 ±1.282)
    - S_brk_X_up/dn: 中带突破 (Type A: 0.3↔0.7)
    - S_rev_X_bull/bear: 一阶导反转
    - S_decel_X_bull/bear: 临界减速
    - S_accel_X_bull/bear: 临界加速
    - S_flag_X: 二值旗形/放量事件 (直接触发)

  Phase B: 计算每段×每事件 IC (复现 Script 33 inner-join 方法论)
    - 4 周期 IC: t2/t3/t4/t5
    - 融合: t3dom (0.2*t2 + 0.5*t3 + 0.2*t4 + 0.1*t5)

  Phase C: 筛选 (仅 train 段统计)
    - 融合 IC > 0.005
    - 稳定性 stability >= 0.3 (正 IC 段占比)
    - 支持度 support >= 30

  Phase D: 物种测试 — 添加新事件 vs 仅原有事件
    - 冠军配置: K=70, alpha=0.2, min_n=3, lambda=0.5, TOP-N=10, t3dom
    - Regime 过滤: hs300_vol_20 >= 13.5
    - 比较 OOS T+5

输出:
  range_rmn2_struct_events_train.parquet  — 结构事件 (train)
  range_rmn2_struct_events_oos.parquet    — 结构事件 (oos)
  range_rmn2_struct_ic_matrix.parquet     — 结构事件 IC 矩阵
  range_rmn2_struct_screened.parquet      — 筛选后事件
  range_rmn2_ohlcv_events_report.txt      — 报告
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

# IC 计算常量 (与 Script 33 一致)
IC_PERIODS = [2, 3, 4, 5]
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5
MIN_VALID_DAYS = 10

# 特征分类
# Type A: [0,1] 百分位 — 用固定阈值
TYPE_A_COLS = [
    "rp_20d", "rp_60d", "rp_120d",
    "cs_pct_rp_20d", "cs_pct_z_20d", "cs_pct_rsi1", "cs_pct_band_width",
]
# Type B: z-score — 用 ±1.282 (p10/p90), ±0.524 (p30/p70)
TYPE_B_COLS = ["z_20d", "z_60d"]
# Type C: 连续比率 — 用滚动分位 (像 Script 12 一样)
TYPE_C_COLS = [
    "range_narrow_60d", "range_compress_20d",
    "vol_ratio_5d", "vol_ratio_35d", "mavol5_ratio",
]
# Type D: 二值标记 — 直接作为事件
TYPE_D_COLS = ["fb_down_20d", "fb_down_60d", "fb_up_20d", "vol_spike_low"]

ALL_STRUCT_COLS = TYPE_A_COLS + TYPE_B_COLS + TYPE_C_COLS + TYPE_D_COLS

# 滚动分位近似系数 (Type C 用)
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

ROLL_WINDOW = 120  # 与 Script 12 一致

# 冠军配置 (与 Script 49 一致)
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 10
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5  # hs300_vol_20

TDX_INDEX_DIR = Path("/home/falltree/tdxraw/index_daily")


# ============== 数据加载 ==============

def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "split": row["split"],
        })
    return segs


def load_features(split: str) -> pl.DataFrame:
    """加载 features parquet (含 18 个结构特征 + fwd_ret)"""
    path = RANGE_DIR / f"range_rmn_features_{split}.parquet"
    cols = ["symbol", "date", "close"] + ALL_STRUCT_COLS + [
        "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d", "seg_id", "split"
    ]
    df = pl.read_parquet(str(path), columns=cols)
    return df


def load_existing_events(seg_id: str, split: str) -> pl.DataFrame:
    """加载已有事件 (来自 Script 12)"""
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_existing_ic_matrix() -> pl.DataFrame:
    """加载现有 100 事件的 IC 矩阵 (来自 Script 33)"""
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))


def load_screened_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


# ============== Phase A: 结构事件生成 ==============

def _make_event_df(df: pl.DataFrame, mask: pl.Expr, event_name: str,
                   intensity_expr=None) -> pl.DataFrame:
    """从 df + mask 生成事件长表行"""
    if intensity_expr is None:
        intensity_expr = pl.lit(1.0, dtype=pl.Float32)
    return df.filter(mask).select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.lit(event_name).alias("event_name"),
        intensity_expr.cast(pl.Float32).alias("intensity"),
    ])


def generate_type_a_events(df: pl.DataFrame) -> pl.DataFrame:
    """Type A: [0,1] 百分位特征 — 用固定阈值 0.1/0.3/0.7/0.9

    7 特征 × 4 模板 = ~28 事件
    - S_ext_X_low: X <= 0.1 (极端低位)
    - S_ext_X_high: X >= 0.9 (极端高位)
    - S_brk_X_up: prev < 0.3 AND now >= 0.7 (中带向上突破)
    - S_brk_X_dn: prev > 0.7 AND now <= 0.3 (中带向下跌破)
    """
    fragments = []
    for col in TYPE_A_COLS:
        c = pl.col(col)
        c_prev = c.shift(1).over("symbol")

        # extreme low/high
        fragments.append(_make_event_df(
            df, (c <= 0.1) & c.is_not_null(), f"S_ext_{col}_low"
        ))
        fragments.append(_make_event_df(
            df, (c >= 0.9) & c.is_not_null(), f"S_ext_{col}_high"
        ))
        # breakout up/dn
        fragments.append(_make_event_df(
            df, (c_prev < 0.3) & (c >= 0.7) & c.is_not_null() & c_prev.is_not_null(),
            f"S_brk_{col}_up"
        ))
        fragments.append(_make_event_df(
            df, (c_prev > 0.7) & (c <= 0.3) & c.is_not_null() & c_prev.is_not_null(),
            f"S_brk_{col}_dn"
        ))
    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_type_b_events(df: pl.DataFrame) -> pl.DataFrame:
    """Type B: z-score 特征 — 用 ±1.282/±0.524

    2 特征 × 4 模板 = 8 事件
    - S_ext_X_low: z <= -1.282
    - S_ext_X_high: z >= 1.282
    - S_brk_X_up: prev < -0.524 AND now >= 0.524
    - S_brk_X_dn: prev > 0.524 AND now <= -0.524
    """
    fragments = []
    for col in TYPE_B_COLS:
        c = pl.col(col)
        c_prev = c.shift(1).over("symbol")

        fragments.append(_make_event_df(
            df, (c <= Z_P10) & c.is_not_null(), f"S_ext_{col}_low"
        ))
        fragments.append(_make_event_df(
            df, (c >= Z_P90) & c.is_not_null(), f"S_ext_{col}_high"
        ))
        fragments.append(_make_event_df(
            df, (c_prev < Z_P30) & (c >= Z_P70) & c.is_not_null() & c_prev.is_not_null(),
            f"S_brk_{col}_up"
        ))
        fragments.append(_make_event_df(
            df, (c_prev > Z_P70) & (c <= Z_P30) & c.is_not_null() & c_prev.is_not_null(),
            f"S_brk_{col}_dn"
        ))
    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def _add_rolling_quantiles(df: pl.DataFrame, cols: list) -> pl.DataFrame:
    """为 Type C 特征添加滚动分位 (mean ± z*std, 120d 窗口)"""
    exprs = []
    for col in cols:
        c = pl.col(col)
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.append(rm.alias(f"_rm_{col}"))
        exprs.append(rs.alias(f"_rs_{col}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_p90_{col}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_p70_{col}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_p30_{col}"))
        exprs.append((rm + Z_P10 * rs).alias(f"_p10_{col}"))
        # 一阶/二阶导
        delta = c.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{col}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_accel_{col}"))
    return df.with_columns(exprs)


def generate_type_c_events(df: pl.DataFrame) -> pl.DataFrame:
    """Type C: 连续比率特征 — 用滚动分位 (与 Script 12 同方法论)

    5 特征 × 6 模板 = 30 事件
    - S_ext_X_low/high: 滚动 p10/p90 极端
    - S_rev_X_bull/bear: 一阶导符号改变
    - S_decel_X_bull/bear: 临界减速
    - S_accel_X_bull/bear: 临界加速
    """
    df = _add_rolling_quantiles(df, TYPE_C_COLS)
    fragments = []

    for col in TYPE_C_COLS:
        c = pl.col(col)
        p10 = pl.col(f"_p10_{col}")
        p90 = pl.col(f"_p90_{col}")
        p30 = pl.col(f"_p30_{col}")
        p70 = pl.col(f"_p70_{col}")
        delta = pl.col(f"_delta_{col}")
        accel = pl.col(f"_accel_{col}")
        delta_prev = delta.shift(1).over("symbol")

        # extreme low/high
        fragments.append(_make_event_df(
            df, (c <= p10) & p10.is_not_null(), f"S_ext_{col}_low",
            intensity_expr=c
        ))
        fragments.append(_make_event_df(
            df, (c >= p90) & p90.is_not_null(), f"S_ext_{col}_high",
            intensity_expr=c
        ))
        # reversal: 一阶导符号改变
        bull_rev = (delta_prev < 0) & (delta > 0)
        bear_rev = (delta_prev > 0) & (delta < 0)
        fragments.append(_make_event_df(
            df, bull_rev, f"S_rev_{col}_bull", intensity_expr=delta
        ))
        fragments.append(_make_event_df(
            df, bear_rev, f"S_rev_{col}_bear", intensity_expr=(-delta)
        ))
        # deceleration: 低位+下降+减速 / 高位+上升+减速
        bull_decel = (c < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
        bear_decel = (c > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(
            df, bull_decel, f"S_decel_{col}_bull", intensity_expr=accel
        ))
        fragments.append(_make_event_df(
            df, bear_decel, f"S_decel_{col}_bear", intensity_expr=(-accel)
        ))
        # acceleration: 低位+上升+加速 / 高位+下降+加速
        bull_accel = (c < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
        bear_accel = (c > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(
            df, bull_accel, f"S_accel_{col}_bull", intensity_expr=accel
        ))
        fragments.append(_make_event_df(
            df, bear_accel, f"S_accel_{col}_bear", intensity_expr=(-accel)
        ))

    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_type_d_events(df: pl.DataFrame) -> pl.DataFrame:
    """Type D: 二值标记 — 直接作为事件触发

    4 特征 × 1 模板 = 4 事件
    - S_flag_fb_down_20d: 20 日下跌旗形触发
    - S_flag_fb_down_60d: 60 日下跌旗形触发
    - S_flag_fb_up_20d: 20 日上涨旗形触发
    - S_flag_vol_spike_low: 低位放量 (极稀有, 强反转信号)
    """
    fragments = []
    for col in TYPE_D_COLS:
        c = pl.col(col)
        fragments.append(_make_event_df(
            df, (c >= 1.0) & c.is_not_null(), f"S_flag_{col}"
        ))
    return pl.concat(fragments, how="diagonal_relaxed") if fragments else pl.DataFrame()


def generate_struct_events_for_segment(seg_feats: pl.DataFrame) -> pl.DataFrame:
    """为单段生成所有结构事件"""
    df = seg_feats.sort(["symbol", "date"])

    parts = [
        generate_type_a_events(df),
        generate_type_b_events(df),
        generate_type_c_events(df),
        generate_type_d_events(df),
    ]
    parts = [p for p in parts if not p.is_empty()]
    if not parts:
        return pl.DataFrame()
    events = pl.concat(parts, how="diagonal_relaxed")
    return events.unique(subset=["date", "code", "event_name"])


def generate_all_struct_events():
    """Phase A: 为所有段生成结构事件, 保存"""
    segs = load_segments()
    train_parts = []
    oos_parts = []

    # 按 split 一次性加载, 避免重复 IO
    feats_cache = {}
    for split in ["train", "oos"]:
        feats_cache[split] = load_features(split)
        print(f"  加载 {split} features: {len(feats_cache[split]):,} 行")

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        print(f"[{seg_id}] 生成结构事件...")

        seg_feats = feats_cache[split].filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        )
        if seg_feats.is_empty():
            print(f"  [{seg_id}] 无数据, 跳过")
            continue

        events = generate_struct_events_for_segment(seg_feats)
        if events.is_empty():
            print(f"  [{seg_id}] 无事件")
            continue

        events = events.with_columns([
            pl.lit(seg_id).alias("seg_id"),
            pl.lit(split).alias("split"),
        ])
        print(f"  [{seg_id}] 事件数: {len(events)}, 唯一事件: {events['event_name'].n_unique()}")

        if split == "train":
            train_parts.append(events)
        else:
            oos_parts.append(events)

        del seg_feats
        gc.collect()

    # 释放缓存
    del feats_cache
    gc.collect()

    train_df = pl.concat(train_parts, how="diagonal_relaxed") if train_parts else pl.DataFrame()
    oos_df = pl.concat(oos_parts, how="diagonal_relaxed") if oos_parts else pl.DataFrame()

    train_path = RANGE_DIR / "range_rmn2_struct_events_train.parquet"
    oos_path = RANGE_DIR / "range_rmn2_struct_events_oos.parquet"
    train_df.write_parquet(str(train_path))
    oos_df.write_parquet(str(oos_path))

    print(f"\nPhase A 完成:")
    print(f"  Train 事件: {len(train_df):,} 行, {train_df['event_name'].n_unique()} 唯一事件")
    print(f"  OOS 事件:   {len(oos_df):,} 行, {oos_df['event_name'].n_unique()} 唯一事件")
    return train_df, oos_df


# ============== Phase B: IC 计算 (复现 Script 33) ==============

def compute_ic_inner_join(events_seg: pl.DataFrame, seg_feats: pl.DataFrame,
                           event_name: str, n: int) -> float:
    """复现 Script 33 的 IC 计算方法论 (inner-join)"""
    from trainer.genome.combo_event_engine import ComboEventEngine
    engine = ComboEventEngine()

    ret_col = f"fwd_ret_{n}d"

    ev = events_seg.filter(pl.col("event_name") == event_name)
    if ev.is_empty():
        return 0.0

    ev = ev.with_columns(pl.lit(True).alias("_active"))
    pivoted = ev.pivot(on="event_name", index=["date", "code"], values="_active")
    if event_name not in pivoted.columns:
        return 0.0
    pivoted = pivoted.with_columns(pl.col(event_name).fill_null(False))
    pivoted = pivoted.with_columns(pl.col(event_name).cast(pl.Int8).alias("_ev_active"))

    cs = seg_feats.select(["symbol", "date", ret_col]).rename({"symbol": "code"})
    cs = cs.filter(pl.col(ret_col).is_not_null())

    joined = pivoted.join(cs, on=["date", "code"], how="inner")
    if joined.is_empty() or joined["_ev_active"].sum() == 0:
        return 0.0

    return engine._compute_rank_ic_polars(joined, "_ev_active", ret_col)


def compute_struct_ic_matrix(struct_events_train: pl.DataFrame,
                              struct_events_oos: pl.DataFrame) -> pl.DataFrame:
    """Phase B: 计算 4 周期 IC 矩阵"""
    segs = load_segments()

    train_feats = load_features("train")
    oos_feats = load_features("oos")

    # 取所有结构事件名
    all_events = set(struct_events_train["event_name"].unique().to_list())
    if not struct_events_oos.is_empty():
        all_events.update(struct_events_oos["event_name"].unique().to_list())
    event_names = sorted(all_events)
    print(f"\nPhase B: 计算 {len(event_names)} 个结构事件的 4 周期 IC...")

    results = []
    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]

        # 加载段特征
        feats_all = train_feats if split == "train" else oos_feats
        seg_feats = feats_all.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"])

        # 加载段事件
        events_all = struct_events_train if split == "train" else struct_events_oos
        events_seg = events_all.filter(pl.col("seg_id") == seg_id)
        if events_seg.is_empty():
            print(f"  [{seg_id}] 无事件, 跳过")
            continue
        events_seg = events_seg.select(["date", "code", "event_name"]).unique()

        # 计算每事件 IC
        seg_event_names = events_seg["event_name"].unique().to_list()
        for event_name in seg_event_names:
            ic_values = {}
            for n in IC_PERIODS:
                ic_values[f"ic_t{n}"] = compute_ic_inner_join(
                    events_seg, seg_feats, event_name, n
                )
            results.append({
                "event_name": event_name, "seg_id": seg_id,
                "ic_t2": ic_values["ic_t2"], "ic_t3": ic_values["ic_t3"],
                "ic_t4": ic_values["ic_t4"], "ic_t5": ic_values["ic_t5"],
            })

        print(f"  [{seg_id}] {len(seg_event_names)} events done")

    ic_df = pl.DataFrame(results)
    ic_df.write_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))
    print(f"Phase B 完成: IC 矩阵 {len(ic_df)} 行")
    return ic_df


# ============== Phase C: 筛选 (pooled train IC, 与原始方法论一致) ==============

def fuse_ic(ic_dict: dict) -> float:
    return (FUSION_WEIGHTS["t2"] * ic_dict["ic_t2"]
            + FUSION_WEIGHTS["t3"] * ic_dict["ic_t3"]
            + FUSION_WEIGHTS["t4"] * ic_dict["ic_t4"]
            + FUSION_WEIGHTS["t5"] * ic_dict["ic_t5"])


def compute_pooled_train_ic(struct_events_train: pl.DataFrame,
                             train_feats: pl.DataFrame,
                             event_names: list) -> pl.DataFrame:
    """计算 pooled train IC (所有 train 段天数合并)

    与原始 _screen_single_events 方法论一致:
    - 将所有 train 段的事件 + 特征合并
    - 用 _compute_rank_ic_with_stability 计算 (mean_ic, stability, support)
    - support = 有效天数 (n_total >= 30 AND n_active >= 5)
    """
    from trainer.genome.combo_event_engine import ComboEventEngine
    engine = ComboEventEngine()

    # pooled features (仅 train 段日期)
    segs = load_segments()
    train_segs = [s for s in segs if s["split"] == "train"]
    train_dates_mask = pl.lit(False)
    for seg in train_segs:
        train_dates_mask = train_dates_mask | (
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        )
    pooled_feats = train_feats.filter(train_dates_mask).select([
        "symbol", "date", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"
    ])

    # pooled events (仅 train 段)
    pooled_events = struct_events_train.select(["date", "code", "event_name"]).unique()

    print(f"  Pooled train: {len(pooled_feats):,} 特征行, {len(pooled_events):,} 事件行")

    results = []
    for event_name in event_names:
        ev = pooled_events.filter(pl.col("event_name") == event_name)
        if ev.is_empty():
            continue

        # 计算 4 周期 pooled IC
        ic_dict = {}
        for n in IC_PERIODS:
            ret_col = f"fwd_ret_{n}d"
            ev_active = ev.with_columns(pl.lit(True).alias("_active"))
            pivoted = ev_active.pivot(on="event_name", index=["date", "code"], values="_active")
            if event_name not in pivoted.columns:
                ic_dict[f"ic_t{n}"] = (0.0, 0.0, 0)
                continue
            pivoted = pivoted.with_columns(pl.col(event_name).fill_null(False))
            pivoted = pivoted.with_columns(pl.col(event_name).cast(pl.Int8).alias("_ev_active"))

            cs = pooled_feats.select(["symbol", "date", ret_col]).rename({"symbol": "code"})
            cs = cs.filter(pl.col(ret_col).is_not_null())
            joined = pivoted.join(cs, on=["date", "code"], how="inner")
            if joined.is_empty() or joined["_ev_active"].sum() == 0:
                ic_dict[f"ic_t{n}"] = (0.0, 0.0, 0)
                continue

            mean_ic, stability, support = engine._compute_rank_ic_with_stability(
                joined, "_ev_active", ret_col
            )
            ic_dict[f"ic_t{n}"] = (mean_ic, stability, support)

        # 融合 IC (用 mean_ic)
        fused_ic = sum(
            FUSION_WEIGHTS[f"t{n}"] * ic_dict[f"ic_t{n}"][0]
            for n in IC_PERIODS
        )
        # 融合 stability (用 t3 stability 为主)
        t3_stability = ic_dict["ic_t3"][1]
        t3_support = ic_dict["ic_t3"][2]

        results.append({
            "event_name": event_name,
            "avg_fused_ic": fused_ic,
            "ic_t3": ic_dict["ic_t3"][0],
            "stability": t3_stability,
            "support": t3_support,
        })

    return pl.DataFrame(results)


def screen_struct_events(ic_matrix: pl.DataFrame, segs: list,
                          struct_events_train: pl.DataFrame = None,
                          train_feats: pl.DataFrame = None) -> pl.DataFrame:
    """Phase C: 筛选结构事件

    方法论 (与原始 _screen_single_events 一致):
      - pooled train IC: 所有 train 段天数合并计算
      - support = 有效天数 (n_total >= 30 AND n_active >= 5)
      - 筛选: abs(fused_ic) > 0.005, stability > 0.3, support >= 10
    """
    # 取所有结构事件名
    event_names = sorted(ic_matrix["event_name"].unique().to_list())

    if struct_events_train is not None and train_feats is not None:
        print(f"\n  计算 pooled train IC ({len(event_names)} 事件)...")
        stats_df = compute_pooled_train_ic(struct_events_train, train_feats, event_names)
    else:
        # 回退: 用段平均 (不推荐, 仅作 backup)
        print(f"\n  警告: 使用段平均 IC (backup 方法, support 不可靠)")
        train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
        ic_lookup = {}
        for row in ic_matrix.iter_rows(named=True):
            ev = row["event_name"]
            sid = row["seg_id"]
            if ev not in ic_lookup:
                ic_lookup[ev] = {}
            ic_lookup[ev][sid] = {
                "ic_t2": row["ic_t2"], "ic_t3": row["ic_t3"],
                "ic_t4": row["ic_t4"], "ic_t5": row["ic_t5"],
            }
        stats = []
        for ev, seg_dict in ic_lookup.items():
            fused_list = [fuse_ic(seg_dict[s]) for s in train_seg_ids if s in seg_dict]
            if not fused_list:
                continue
            avg_fused = sum(fused_list) / len(fused_list)
            pos_count = sum(1 for f in fused_list if f > 0)
            stats.append({
                "event_name": ev,
                "avg_fused_ic": avg_fused,
                "ic_t3": sum(seg_dict[s]["ic_t3"] for s in train_seg_ids if s in seg_dict) / len(fused_list),
                "stability": pos_count / len(fused_list),
                "support": len(fused_list) * 15,  # 粗略估计
            })
        stats_df = pl.DataFrame(stats)

    # 筛选条件 (与原始一致: abs(ic) > 0.005, stability > 0.3, support >= 10)
    screened = stats_df.filter(
        (pl.col("avg_fused_ic").abs() > 0.005)
        & (pl.col("stability") > 0.3)
        & (pl.col("support") >= 10)
    ).sort("avg_fused_ic", descending=True)

    screened.write_parquet(str(RANGE_DIR / "range_rmn2_struct_screened.parquet"))

    print(f"\nPhase C 完成: 筛选后 {len(screened)} / {len(stats_df)} 事件")
    print(f"  筛选条件: abs(fused_ic) > 0.005, stability > 0.3, support >= 10")
    if not screened.is_empty():
        print(f"  Top 15:")
        for row in screened.head(15).iter_rows(named=True):
            print(f"    {row['event_name']:40s}  IC={row['avg_fused_ic']:+.4f}  "
                  f"t3={row['ic_t3']:+.4f}  stab={row['stability']:.2f}  sup={row['support']}")
    return screened


# ============== Phase D: 物种测试 ==============

def load_index_close(symbol_file: str) -> pl.DataFrame:
    path = TDX_INDEX_DIR / symbol_file
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            d_str = parts[0].replace("/", "")
            d = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
            close = float(parts[4])
            rows.append({"date": d, "close": close})
        except (ValueError, IndexError):
            continue
    df = pl.DataFrame(rows).sort("date")
    df = df.unique(subset=["date"], keep="last").sort("date")
    return df


def compute_hs300_vol_20(target_date: date) -> float:
    hs300 = load_index_close("SH#000300.txt")
    pre_data = hs300.filter(pl.col("date") < target_date).tail(60)
    if len(pre_data) < 20:
        return 0.0
    closes = pre_data["close"].to_list()
    rets = np.diff(closes) / closes[:-1]
    if len(rets) < 20:
        return 0.0
    return float(np.std(rets[-20:]) * np.sqrt(252) * 100)


def build_ic_lookup(ic_matrix: pl.DataFrame) -> dict:
    ic_lookup = {}
    for row in ic_matrix.iter_rows(named=True):
        ev = row["event_name"]
        sid = row["seg_id"]
        if ev not in ic_lookup:
            ic_lookup[ev] = {}
        ic_lookup[ev][sid] = {
            "ic_t2": row["ic_t2"], "ic_t3": row["ic_t3"],
            "ic_t4": row["ic_t4"], "ic_t5": row["ic_t5"],
        }
    return ic_lookup


def compute_avg_ic_train(ic_lookup: dict, event_names: list, train_seg_ids: list) -> dict:
    avg_ic_train = {}
    for ev in event_names:
        avg_ic_train[ev] = {}
        for key in ["ic_t2", "ic_t3", "ic_t4", "ic_t5"]:
            vals = []
            for sid in train_seg_ids:
                if sid in ic_lookup.get(ev, {}):
                    vals.append(ic_lookup[ev][sid][key])
            avg_ic_train[ev][key] = sum(vals) / len(vals) if vals else 0.0
    return avg_ic_train


def build_walkforward_ic(segs: list, ic_lookup: dict, event_names: list) -> dict:
    """构建 walkforward IC (前段融合 IC)"""
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = fuse_ic(avg_ic_train[ev])
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                if ev in ic_lookup and prev_seg in ic_lookup[ev]:
                    fused = fuse_ic(ic_lookup[ev][prev_seg])
                    if abs(fused) < 1e-8:
                        fused = fuse_ic(avg_ic_train[ev])
                else:
                    fused = fuse_ic(avg_ic_train[ev])
                wf[ev] = fused
        walkforward_ic[seg_id] = wf
    return walkforward_ic


def compute_ic_alpha_weights(ic_map: dict, top_k_events: list, alpha: float) -> dict:
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


def compute_alpha_score(events_df: pl.DataFrame, weight_map: dict,
                        min_n: int, lam: float) -> pl.DataFrame:
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "final_score": pl.Float64, "n_events": pl.Int32}
    if not weight_map or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    pos_events = list(weight_map.keys())
    events_filtered = events_df.filter(pl.col("event_name").is_in(pos_events))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weight_df = pl.DataFrame({
        "event_name": pos_events,
        "_weight": [weight_map[e] for e in pos_events],
    })
    contrib = events_filtered.join(weight_df, on="event_name", how="inner")
    if contrib.is_empty():
        return pl.DataFrame(schema=schema)

    alpha = contrib.group_by(["date", "code"]).agg(
        pl.col("_weight").sum().alias("alpha_score"),
        pl.len().alias("n_events"),
    )

    n_f = pl.col("n_events").cast(pl.Float64)
    boost_factor = 1.0 + lam * n_f.log() / math.log(2)
    alpha = alpha.with_columns(
        (pl.col("alpha_score") * boost_factor).alias("final_score")
    )
    alpha = alpha.filter(pl.col("n_events") >= min_n)
    return alpha.select(["date", "code", "alpha_score", "final_score", "n_events"])


def build_close_lookup(close_matrix: pl.DataFrame):
    """构建 close + didx + target_date map (复现 Script 49)"""
    trading_dates = sorted(close_matrix["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_matrix.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    target_maps = {}
    close_lookups = {}
    for n in [2, 3, 4, 5]:
        target_maps[n] = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        close_lookups[n] = close_with_idx.select(["symbol", "date", "close"]).rename(
            {"date": "tdate", "close": f"cl_t{n}"}
        )
    return close_with_idx, trading_dates, target_maps, close_lookups


def compute_profits_fast(topn_df: pl.DataFrame, close_with_idx: pl.DataFrame,
                          trading_dates: list, target_maps: dict,
                          close_lookups: dict) -> pl.DataFrame:
    """计算 T+5 收益 (复现 Script 49, topn_df 已含 symbol 列)"""
    if topn_df.is_empty():
        return pl.DataFrame()
    n = 5
    df = topn_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )
    if df.is_empty():
        return pl.DataFrame()
    df = df.join(target_maps[n], on="didx", how="left")
    df = df.join(close_lookups[n], on=["symbol", "tdate"], how="left")
    df = df.with_columns(
        ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias("ret_t5")
    )
    return df.filter(pl.col("ret_t5").is_not_null())


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int) -> pl.DataFrame:
    """确定性 TOP-N 选择 (按 final_score 降序, code 升序; 返回含 symbol 列)"""
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "final_score"]), on=["date", "code"], how="left"
    ).fill_null(0)
    candidates = alpha_full.filter(pl.col("final_score") > 0)
    if candidates.is_empty():
        return pl.DataFrame()
    return (
        candidates
        .sort(["date", "final_score", "code"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .rename({"code": "symbol"})
        .select(["date", "symbol", "final_score"])
    )


def get_all_pairs(close_with_idx: pl.DataFrame, segs: list) -> pl.DataFrame:
    """获取所有 (date, code) 对 (用于 join)"""
    parts = []
    for seg in segs:
        s = close_with_idx.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["symbol", "date"]).rename({"symbol": "code"})
        parts.append(s.with_columns(pl.lit(seg["seg_id"]).alias("seg_id")))
    return pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code"])


def backtest_species(segs: list, event_names: list, ic_lookup: dict,
                     close_with_idx: pl.DataFrame, trading_dates: list,
                     target_maps: dict, close_lookups: dict,
                     all_pairs: pl.DataFrame,
                     struct_events_train: pl.DataFrame,
                     struct_events_oos: pl.DataFrame,
                     existing_events_lookup: dict) -> dict:
    """回测物种: walkforward + regime + TOP-N"""
    walkforward_ic = build_walkforward_ic(segs, ic_lookup, event_names)

    seg_results = []
    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]

        # regime 检测
        hs300_vol = compute_hs300_vol_20(seg["start"])
        regime_active = hs300_vol >= REGIME_THRESHOLD

        if not regime_active:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": False, "hs300_vol": hs300_vol,
                "t3_mean": 0.0, "t5_mean": 0.0,
                "win_t5": 0.0, "count": 0, "cum_t5": 0.0,
            })
            continue

        # 加载事件 (existing + struct)
        existing_ev = existing_events_lookup.get(seg_id, pl.DataFrame())
        struct_ev_all = struct_events_train if split == "train" else struct_events_oos
        struct_ev = struct_ev_all.filter(pl.col("seg_id") == seg_id)
        if not struct_ev.is_empty():
            struct_ev = struct_ev.select(["date", "code", "event_name"]).unique()

        if existing_ev.is_empty() and struct_ev.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "t3_mean": 0.0, "t5_mean": 0.0,
                "win_t5": 0.0, "count": 0, "cum_t5": 0.0,
            })
            continue

        # 合并事件
        ev_parts = []
        if not existing_ev.is_empty():
            ev_parts.append(existing_ev.select(["date", "code", "event_name"]))
        if not struct_ev.is_empty():
            ev_parts.append(struct_ev)
        events = pl.concat(ev_parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

        # walkforward IC 排序, 取 top-K
        ic_map = walkforward_ic[seg_id]
        ranked = sorted(event_names, key=lambda e: ic_map.get(e, 0), reverse=True)
        top_k_events = ranked[:K_VALUE]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)

        if not weight_map:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "t3_mean": 0.0, "t5_mean": 0.0,
                "win_t5": 0.0, "count": 0, "cum_t5": 0.0,
            })
            continue

        alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
        if alpha_df.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "t3_mean": 0.0, "t5_mean": 0.0,
                "win_t5": 0.0, "count": 0, "cum_t5": 0.0,
            })
            continue

        seg_pairs = all_pairs.filter(pl.col("seg_id") == seg_id)
        topn_df = select_top_n(alpha_df, seg_pairs, TOP_N)
        profits = compute_profits_fast(topn_df, close_with_idx, trading_dates,
                                        target_maps, close_lookups)
        if profits.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "t3_mean": 0.0, "t5_mean": 0.0,
                "win_t5": 0.0, "count": 0, "cum_t5": 0.0,
            })
            continue

        t5_mean = float(profits["ret_t5"].mean())
        win_t5 = float((profits["ret_t5"] > 0).mean()) * 100
        count = profits.height
        # cum_t5: 按日均值复利 (与 Script 49 一致)
        daily = profits.group_by("date").agg(pl.col("ret_t5").mean().alias("dr")).sort("date")
        cum = 1.0
        for r in daily["dr"].to_list():
            cum *= (1.0 + r / 100.0)
        cum_t5 = (cum - 1.0) * 100.0

        seg_results.append({
            "seg_id": seg_id, "split": split,
            "regime_active": True, "hs300_vol": hs300_vol,
            "t5_mean": t5_mean, "win_t5": win_t5,
            "count": count, "cum_t5": float(cum_t5),
        })
        print(f"  [{seg_id}] vol={hs300_vol:.2f}% T+5={t5_mean:+.3f}% win={win_t5:.1f}% n={count}")

    return {"segments": seg_results}


def test_species_with_struct(segs: list, screened_struct_events: list,
                              struct_events_train: pl.DataFrame,
                              struct_events_oos: pl.DataFrame) -> dict:
    """Phase D: 测试 species + struct events vs 仅原有事件"""
    print(f"\nPhase D: 物种对比测试")
    print(f"  原有事件: 100 (来自 Script 12)")
    print(f"  新增结构事件: {len(screened_struct_events)}")

    # 加载 close + 现有 IC
    close_matrix = load_close_matrix()
    close_with_idx, trading_dates, target_maps, close_lookups = build_close_lookup(close_matrix)
    all_pairs = get_all_pairs(close_with_idx, segs)

    # 加载 existing events (按段缓存)
    existing_events_lookup = {}
    for seg in segs:
        existing_events_lookup[seg["seg_id"]] = load_existing_events(seg["seg_id"], seg["split"])

    # 原有事件 IC (来自 Script 33)
    existing_ic_matrix = load_existing_ic_matrix()
    existing_events = load_screened_events()
    existing_ic_lookup = build_ic_lookup(existing_ic_matrix)

    # === Baseline: 仅原有事件 ===
    print(f"\n  [Baseline] 仅原有 100 事件...")
    baseline = backtest_species(
        segs, existing_events, existing_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups, all_pairs,
        struct_events_train, struct_events_oos, existing_events_lookup
    )

    # === Combined: 原有 + 结构 ===
    # 合并 IC matrix
    struct_ic_matrix = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))
    combined_ic_matrix = pl.concat([existing_ic_matrix, struct_ic_matrix], how="diagonal_relaxed")
    combined_ic_lookup = build_ic_lookup(combined_ic_matrix)
    combined_events = existing_events + screened_struct_events

    print(f"\n  [Combined] 原有 + {len(screened_struct_events)} 结构事件...")
    combined = backtest_species(
        segs, combined_events, combined_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups, all_pairs,
        struct_events_train, struct_events_oos, existing_events_lookup
    )

    return {"baseline": baseline, "combined": combined}


# ============== 报告 ==============

def write_report(struct_events_train, struct_events_oos, ic_matrix,
                 screened, test_results):
    report_path = RANGE_DIR / "range_rmn2_ohlcv_events_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" 阶段50: 结构特征事件发现报告 (OHLCV Structural Events)\n")
        fh.write("=" * 110 + "\n\n")

        fh.write("一、背景\n")
        fh.write("-" * 80 + "\n")
        fh.write("  现有 346 个事件全部基于 33 个技术因子 (pdi/mdi/.../cci)\n")
        fh.write("  features parquet 中有 18 个结构特征 NEVER 用于事件生成\n")
        fh.write("  本阶段从这些正交特征生成新事件, 测试是否改善物种表现\n\n")

        fh.write("二、结构特征分类\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  Type A [0,1] 百分位 (固定阈值 0.1/0.3/0.7/0.9): {len(TYPE_A_COLS)} 个\n")
        for c in TYPE_A_COLS:
            fh.write(f"    - {c}\n")
        fh.write(f"  Type B z-score (±1.282/±0.524): {len(TYPE_B_COLS)} 个\n")
        for c in TYPE_B_COLS:
            fh.write(f"    - {c}\n")
        fh.write(f"  Type C 连续比率 (滚动 120d 分位): {len(TYPE_C_COLS)} 个\n")
        for c in TYPE_C_COLS:
            fh.write(f"    - {c}\n")
        fh.write(f"  Type D 二值标记 (直接触发): {len(TYPE_D_COLS)} 个\n")
        for c in TYPE_D_COLS:
            fh.write(f"    - {c}\n")
        fh.write(f"  总计: {len(ALL_STRUCT_COLS)} 个结构特征\n\n")

        fh.write("三、Phase A: 事件生成\n")
        fh.write("-" * 80 + "\n")
        n_train = len(struct_events_train) if not struct_events_train.is_empty() else 0
        n_oos = len(struct_events_oos) if not struct_events_oos.is_empty() else 0
        u_train = struct_events_train["event_name"].n_unique() if not struct_events_train.is_empty() else 0
        u_oos = struct_events_oos["event_name"].n_unique() if not struct_events_oos.is_empty() else 0
        fh.write(f"  Train 事件: {n_train:,} 行, {u_train} 唯一事件\n")
        fh.write(f"  OOS 事件:   {n_oos:,} 行, {u_oos} 唯一事件\n\n")

        # 事件模板统计
        if not struct_events_train.is_empty():
            ev_names = struct_events_train["event_name"].unique().to_list()
            templates = {}
            for name in ev_names:
                # 提取模板前缀 (S_ext_, S_brk_, S_rev_, S_decel_, S_accel_, S_flag_)
                for prefix in ["S_ext_", "S_brk_", "S_rev_", "S_decel_", "S_accel_", "S_flag_"]:
                    if name.startswith(prefix):
                        templates[prefix] = templates.get(prefix, 0) + 1
                        break
            fh.write("  事件模板统计:\n")
            for prefix, count in sorted(templates.items()):
                fh.write(f"    {prefix:15s}: {count} 事件\n")
        fh.write("\n")

        fh.write("四、Phase B: IC 计算结果\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  IC 矩阵: {len(ic_matrix)} 行 (event × segment)\n")
        if not ic_matrix.is_empty():
            # 统计 ic_t3 分布
            ic_t3_vals = ic_matrix["ic_t3"].to_list()
            pos_count = sum(1 for x in ic_t3_vals if x > 0)
            fh.write(f"  ic_t3 > 0: {pos_count} / {len(ic_t3_vals)} ({pos_count/len(ic_t3_vals)*100:.1f}%)\n")
            fh.write(f"  ic_t3 mean: {sum(ic_t3_vals)/len(ic_t3_vals):+.4f}\n")
            fh.write(f"  ic_t3 max:  {max(ic_t3_vals):+.4f}\n")
            fh.write(f"  ic_t3 min:  {min(ic_t3_vals):+.4f}\n")
        fh.write("\n")

        fh.write("五、Phase C: 筛选结果\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  筛选条件: abs(fused_ic) > 0.005, stability > 0.3, support >= 10\n")
        fh.write(f"  筛选后: {len(screened)} 事件\n\n")
        if not screened.is_empty():
            fh.write("  Top 20 筛选事件:\n")
            fh.write(f"    {'event_name':40s}  {'avg_ic':>8s}  {'t3':>8s}  {'stab':>6s}  {'sup':>5s}\n")
            fh.write("    " + "-" * 75 + "\n")
            for row in screened.head(20).iter_rows(named=True):
                pos_str = f"{row['stability']*row['support']:.0f}" if 'support' in row else "N/A"
                fh.write(f"    {row['event_name']:40s}  {row['avg_fused_ic']:+.4f}  "
                         f"{row.get('ic_t3', 0):+.4f}  {row['stability']:.2f}  {row['support']:5d}\n")
        fh.write("\n")

        fh.write("六、Phase D: 物种对比测试\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  配置: K={K_VALUE}, alpha={ALPHA_VALUE}, min_n={MIN_N_VALUE}, "
                 f"lambda={LAMBDA_VALUE}, TOP-N={TOP_N}, t3dom\n")
        fh.write(f"  Regime: hs300_vol_20 >= {REGIME_THRESHOLD}\n\n")

        for label, result in [("Baseline (仅原有事件)", test_results["baseline"]),
                               ("Combined (原有+结构事件)", test_results["combined"])]:
            fh.write(f"  [{label}]\n")
            seg_results = result["segments"]
            # OOS 段 (regime_active=True)
            oos_segs = [s for s in seg_results if s["split"] == "oos" and s["regime_active"]]
            excluded_oos = [s for s in seg_results if s["split"] == "oos" and not s["regime_active"]]

            fh.write(f"    seg_id               regime     vol        T+5   win_T5     cum_T5    count\n")
            fh.write("    " + "-" * 75 + "\n")
            for s in seg_results:
                if s["split"] == "oos":
                    reg = "ON " if s["regime_active"] else "OFF"
                    fh.write(f"    {s['seg_id']:20s}  {reg}  {s['hs300_vol']:7.2f}%  "
                             f"{s['t5_mean']:+.3f}%  {s['win_t5']:5.1f}%  "
                             f"{s['cum_t5']:+9.3f}%  {s['count']:6d}\n")
            fh.write("\n")

            if oos_segs:
                oos_t5 = [s["t5_mean"] for s in oos_segs]
                oos_pos = sum(1 for x in oos_t5 if x > 0)
                oos_mean = sum(oos_t5) / len(oos_t5)
                fh.write(f"    OOS (regime ON): T+5 均值 = {oos_mean:+.3f}%, "
                         f"正段 = {oos_pos}/{len(oos_segs)}\n")
            if excluded_oos:
                fh.write(f"    OOS (regime OFF, 排除): {len(excluded_oos)} 段\n")
            fh.write("\n")

        # 改善对比
        base_oos = [s for s in test_results["baseline"]["segments"]
                    if s["split"] == "oos" and s["regime_active"]]
        comb_oos = [s for s in test_results["combined"]["segments"]
                    if s["split"] == "oos" and s["regime_active"]]
        if base_oos and comb_oos:
            base_mean = sum(s["t5_mean"] for s in base_oos) / len(base_oos)
            comb_mean = sum(s["t5_mean"] for s in comb_oos) / len(comb_oos)
            delta = comb_mean - base_mean
            fh.write(f"  改善: Combined - Baseline = {comb_mean:+.3f}% - {base_mean:+.3f}% = {delta:+.3f}%\n")
            if delta > 0:
                fh.write(f"  结论: 结构事件改善 OOS 表现 ✓\n")
            else:
                fh.write(f"  结论: 结构事件未改善 OOS 表现 ✗\n")

        fh.write("\n" + "=" * 110 + "\n")
        fh.write(" 报告结束\n")
        fh.write("=" * 110 + "\n")

    print(f"\n报告已写入: {report_path}")


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print("阶段50: 结构特征事件发现 (OHLCV Structural Events)")
    print("=" * 80)

    train_path = RANGE_DIR / "range_rmn2_struct_events_train.parquet"
    oos_path = RANGE_DIR / "range_rmn2_struct_events_oos.parquet"
    ic_path = RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"

    # Phase A: 生成结构事件 (跳过如已存在)
    if train_path.exists() and oos_path.exists():
        print("\n>>> Phase A: 已存在, 跳过 (加载)")
        struct_events_train = pl.read_parquet(str(train_path))
        struct_events_oos = pl.read_parquet(str(oos_path))
        print(f"  Train 事件: {len(struct_events_train):,} 行, "
              f"{struct_events_train['event_name'].n_unique()} 唯一事件")
        print(f"  OOS 事件:   {len(struct_events_oos):,} 行, "
              f"{struct_events_oos['event_name'].n_unique()} 唯一事件")
    else:
        print("\n>>> Phase A: 生成结构事件...")
        struct_events_train, struct_events_oos = generate_all_struct_events()

    # Phase B: 计算 IC (跳过如已存在)
    if ic_path.exists():
        print("\n>>> Phase B: 已存在, 跳过 (加载)")
        ic_matrix = pl.read_parquet(str(ic_path))
        print(f"  IC 矩阵: {len(ic_matrix)} 行")
    else:
        print("\n>>> Phase B: 计算 IC...")
        ic_matrix = compute_struct_ic_matrix(struct_events_train, struct_events_oos)

    # Phase C: 筛选 (pooled train IC)
    print("\n>>> Phase C: 筛选 (pooled train IC)...")
    segs = load_segments()
    train_feats = load_features("train")
    screened = screen_struct_events(ic_matrix, segs, struct_events_train, train_feats)

    del train_feats
    gc.collect()

    if screened.is_empty():
        print("\n警告: 无事件通过筛选, 跳过 Phase D")
        write_report(struct_events_train, struct_events_oos, ic_matrix,
                     screened, {"baseline": {"segments": []}, "combined": {"segments": []}})
        return

    # Phase D: 物种对比测试
    print("\n>>> Phase D: 物种对比测试...")
    screened_events = screened["event_name"].to_list()
    test_results = test_species_with_struct(
        segs, screened_events, struct_events_train, struct_events_oos
    )

    # 报告
    print("\n>>> 写报告...")
    write_report(struct_events_train, struct_events_oos, ic_matrix,
                 screened, test_results)

    print("\n" + "=" * 80)
    print("阶段50 完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
