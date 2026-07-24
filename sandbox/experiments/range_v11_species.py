"""Range V1.1 震荡物种 — 单日预测 + 全量 Replay 模块

支持:
  1. predict_range_v11(date_key, n=20) — 单日预测 (用于 trainhub range-v11-predict)
  2. replay_range_v11(start_date, end_date) — 全量 replay (用于 trainhub range-v11-replay)

事件生成 (on-the-fly from CS + raw OHLCV):
  - 100 技术事件 (7 模板扫描 33 CS 因子轨迹, 来自 Script 12)
  - 18 结构事件 (6 模板扫描 18 OHLCV 结构特征, 来自 Script 50)
  - 共 118 事件, K=70 walkforward IC 排序

冠军配置 (Locked):
  K=70, alpha=0.2, min_n=3, lambda=0.5, TOP-N=20, t3dom
  Regime: hs300_vol_20 >= 13.5

Walkforward IC 策略:
  使用 range_202510 的 walkforward IC (基于 range_202306 的 IC) 作为所有日期的生产 IC。
  这是最新的 IC 估计, 用于生产预测和全量 replay。
  (注: 对早期日期存在 look-ahead bias, 但 replay 目的是展示生产模型在历史日期的输出,
   不是严格 walkforward 回测。严格 walkforward 回测结果见 Script 52。)

输出格式 (与 v4/v8 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import math
import os
import gc
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from engines.cs.cs_ranker import CSRanker
from engines.universe.symbol_name_map import SymbolNameMap

# 共享 Regime 检测器 (基于 ZZ1000)
from sandbox.experiments.regime_detector import RegimeDetector

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# ============== 物种配置 ==============

SPECIES_ID = "SP_RANGE_V11"
SOURCE = "range_v11"

K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 20
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5
WARMUP_DAYS = 200

# Regime 过滤开关 (2026-07-08 关闭)
# 用户明确要求: "我从来没有要求输出预测有regime限制, 不管什么市场都要输出.
#   训练过程是用震荡市场训练, 但是输出预测没有任何限制.
#   而且问题是当前regime下跌, 不代表不是震荡!"
# Regime 检测仅用于展示市场状态, 不阻断预测输出.
# Replay 也必须使用全部 2022-2026 交易日数据, 不限于震荡时间段.
REGIME_FILTER_ENABLED = False

# 33 CS 因子
FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

CROSS_PAIRS = [
    ("pdi", "mdi"), ("qd", "sd"), ("k", "d"),
    ("dif", "dea"), ("mavol5", "mavol35"),
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# 多周期事件配置 (日线+60min, 来自 Script 55 数据驱动发现)
# Script 55 全面探索 33因子 × 2周期 × 6状态 + 6跨周期模式 + 4跨因子模式
# 替代 Script 54 的 2 模板 × 10 因子 = 60 候选 (12 有效)
M60_ROLL_WINDOW = 20  # m60轨迹窗口 (15:00 bar按日频, 20日)

# 6 状态类型 (单因子事件)
MP_STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# 6 跨周期模式 (同因子, 日线+m60组合)
MP_CROSS_PERIOD_PATTERNS = {
    "dbl_bot":      ("extreme_low",    "extreme_low"),     # 双底共振
    "dbl_top":      ("extreme_high",   "extreme_high"),    # 双顶共振
    "d_low_m_rev":  ("extreme_low",    "trend_up"),        # 日线超卖+60min恢复
    "d_high_m_dec": ("extreme_high",   "trend_dn"),        # 日线超买+60min减速
    "dbl_brk_up":   ("break_up_p30",   "break_up_p30"),    # 双周期回升
    "dbl_brk_dn":   ("break_down_p70", "break_down_p70"),  # 双周期回落
}

# 4 跨因子模式 (不同因子同期或跨期组合)
MP_CROSS_FACTOR_PATTERNS = {
    "both_low":     ("extreme_low",    "extreme_low"),
    "both_recover": ("break_up_p30",   "break_up_p30"),
    "both_high":    ("extreme_high",   "extreme_high"),
    "both_decline": ("break_down_p70", "break_down_p70"),
}

# 18 结构特征分类 (来自 Script 50)
TYPE_A_COLS = [
    "rp_20d", "rp_60d", "rp_120d",
    "cs_pct_rp_20d", "cs_pct_z_20d", "cs_pct_rsi1", "cs_pct_band_width",
]
TYPE_B_COLS = ["z_20d", "z_60d"]
TYPE_C_COLS = [
    "range_narrow_60d", "range_compress_20d",
    "vol_ratio_5d", "vol_ratio_35d", "mavol5_ratio",
]
TYPE_D_COLS = ["fb_down_20d", "fb_down_60d", "fb_up_20d", "vol_spike_low"]
ALL_STRUCT_COLS = TYPE_A_COLS + TYPE_B_COLS + TYPE_C_COLS + TYPE_D_COLS


# ============== 配置加载 ==============

def load_screened_tech_events() -> list:
    """100 技术事件"""
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_screened_struct_events() -> list:
    """18 结构事件"""
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_screened.parquet"))
    return df.select("event_name").to_series().to_list()


def _load_mp_screened_parquet() -> pl.DataFrame:
    """加载 MP 事件筛选表 (优先 Script 55, 回退 Script 54)"""
    # Script 55: 数据驱动发现 (33因子 × 6状态 + 6跨周期 + 4跨因子)
    path55 = RANGE_DIR / "range_mp55_screened.parquet"
    if path55.exists():
        return pl.read_parquet(str(path55))
    # Script 54: 模板探索 (回退)
    path54 = RANGE_DIR / "range_mp_screened.parquet"
    if path54.exists():
        return pl.read_parquet(str(path54))
    return pl.DataFrame()


def load_screened_mp_events() -> list:
    """多周期事件名列表 (日线+60min, 来自 Script 55/54)"""
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return []
    return df.select("event_name").to_series().to_list()


def load_mp_events_meta() -> pl.DataFrame:
    """加载 MP 事件完整元数据 (event_name, category, factor, period, state, fused_ic)

    Script 55 格式: 包含 category/factor/period/state 列
    Script 54 格式: 仅 event_name/fused_ic, 需从 event_name 解析元数据
    """
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return df

    # Script 55 已有元数据列
    if "category" in df.columns:
        return df.select(["event_name", "category", "factor", "period", "state", "fused_ic"])

    # Script 54 回退: 从 event_name 解析
    # 格式: MP_dLow_m60Rev_{factor} 或 MP_bot_align_{factor}
    rows = []
    for r in df.iter_rows(named=True):
        ev = r["event_name"]
        if ev.startswith("MP_dLow_m60Rev_"):
            factor = ev.replace("MP_dLow_m60Rev_", "")
            rows.append({"event_name": ev, "category": "cross_period",
                         "factor": factor, "period": "cross", "state": "d_low_m_rev",
                         "fused_ic": r["fused_ic"]})
        elif ev.startswith("MP_bot_align_"):
            factor = ev.replace("MP_bot_align_", "")
            rows.append({"event_name": ev, "category": "cross_period",
                         "factor": factor, "period": "cross", "state": "dbl_bot",
                         "fused_ic": r["fused_ic"]})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def load_mp_ic_map() -> dict:
    """加载多周期事件的 fused IC"""
    df = _load_mp_screened_parquet()
    if df.is_empty():
        return {}
    return {row["event_name"]: row["fused_ic"] for row in df.iter_rows(named=True)}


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


def _fuse_ic(ic_dict: dict) -> float:
    return (FUSION_WEIGHTS["t2"] * ic_dict["ic_t2"]
            + FUSION_WEIGHTS["t3"] * ic_dict["ic_t3"]
            + FUSION_WEIGHTS["t4"] * ic_dict["ic_t4"]
            + FUSION_WEIGHTS["t5"] * ic_dict["ic_t5"])


def _build_ic_lookup(ic_matrix: pl.DataFrame) -> dict:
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


def _compute_avg_ic_train(ic_lookup: dict, event_names: list, train_seg_ids: list) -> dict:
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


def build_production_ic() -> dict:
    """构建生产 IC — 使用 range_202510 的 walkforward IC

    walkforward 链: range_202510 ← range_202306 (前一段)
    即: 用 range_202306 的实际 IC 融合后作为 range_202510 的预测 IC
    """
    tech_ic = pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))
    struct_ic = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))
    combined_ic = pl.concat([tech_ic, struct_ic], how="diagonal_relaxed")
    ic_lookup = _build_ic_lookup(combined_ic)

    segs = load_segments()
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]

    # 所有事件名
    tech_events = load_screened_tech_events()
    struct_events = load_screened_struct_events()
    mp_events = load_screened_mp_events()
    all_events = tech_events + struct_events + mp_events

    avg_ic_train = _compute_avg_ic_train(ic_lookup, all_events, train_seg_ids)

    # range_202510 是最后一个 segment, 其 walkforward IC = range_202306 的 IC
    last_seg_idx = len(segs) - 1
    last_seg_id = seg_order[last_seg_idx]
    prev_seg_id = seg_order[last_seg_idx - 1]

    prod_ic = {}
    for ev in all_events:
        if ev in ic_lookup and prev_seg_id in ic_lookup[ev]:
            fused = _fuse_ic(ic_lookup[ev][prev_seg_id])
            if abs(fused) < 1e-8:
                fused = _fuse_ic(avg_ic_train[ev])
        else:
            fused = _fuse_ic(avg_ic_train[ev])
        prod_ic[ev] = fused

    # 多周期事件: 使用月度IC (更稳健, 不依赖segment walkforward)
    mp_ic_map = load_mp_ic_map()
    for ev, ic_val in mp_ic_map.items():
        prod_ic[ev] = ic_val

    return prod_ic


# ============== 数据加载 ==============

def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_min60_eod(start_date: date, end_date: date,
                   warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载60min CS数据, 仅提取15:00 bar (end-of-day intraday state)

    返回: symbol, date, m60_{factor} for each of 33 factors
    若无60min数据 (2022年前), 返回空DataFrame
    """
    from datetime import time as dtime
    warmup_start = start_date - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    if not files:
        return pl.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pl.read_parquet(f, columns=["symbol", "datetime"] + FACTOR_COLS)
            df = df.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if df.is_empty():
                continue
            df = df.with_columns(pl.col("datetime").dt.date().alias("date"))
            df = df.drop("datetime")
            rename_map = {fc: f"m60_{fc}" for fc in FACTOR_COLS}
            df = df.rename(rename_map)
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return pl.DataFrame()

    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    return df


def load_cs_and_ohlcv(start_date: date, end_date: date,
                      warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载 CS + OHLCV + 60minCS (含 warmup), inner join on symbol+date

    60min数据仅2022+可用, 若无则m60_列为null (MP事件不触发)
    """
    warmup_start = start_date - timedelta(days=warmup_days)

    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + FACTOR_COLS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs

    # 加载60min CS (15:00 bar), left join (无60min的日期m60_为null)
    m60 = load_min60_eod(start_date, end_date, warmup_days)
    if not m60.is_empty():
        df = df.join(m60, on=["symbol", "date"], how="left")
    del m60
    gc.collect()
    return df


# ============== 特征计算 ==============

def compute_structural_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 18 结构特征 (来自 Script 07 compute_rmn_features)

    包括 cs_pct_* (需 CSRanker 横截面排名)
    """
    df = df.sort(["symbol", "date"])
    exprs = []

    # Family 1: Range Position
    for w in [20, 60, 120]:
        rolling_min = pl.col("close").rolling_min(w).over("symbol")
        rolling_max = pl.col("close").rolling_max(w).over("symbol")
        rp = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
        exprs.append(rp.cast(pl.Float32).alias(f"rp_{w}d"))

    # Family 2: Mean Reversion (z-score)
    for w in [20, 60]:
        mean = pl.col("close").rolling_mean(w).over("symbol")
        std = pl.col("close").rolling_std(w).over("symbol")
        z = (pl.col("close") - mean) / (std + 1e-8)
        exprs.append(z.cast(pl.Float32).alias(f"z_{w}d"))

    # Family 3: Range Stability
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    exprs.append((pl.col("band_width") / (bw_mean_60 + 1e-8)).cast(pl.Float32).alias("range_narrow_60d"))

    std_20 = pl.col("close").rolling_std(20).over("symbol")
    std_60 = pl.col("close").rolling_std(60).over("symbol")
    exprs.append((std_20 / (std_60 + 1e-8)).cast(pl.Float32).alias("range_compress_20d"))

    # Family 4: False Breakout
    for w in [20, 60]:
        low_min_prev = pl.col("low").rolling_min(w).over("symbol").shift(1)
        broke_down_today = pl.col("low") < low_min_prev
        recovered = pl.col("close") > low_min_prev
        exprs.append((broke_down_today & recovered).cast(pl.Float32).alias(f"fb_down_{w}d"))

    high_max_prev = pl.col("high").rolling_max(20).over("symbol").shift(1)
    broke_up_today = pl.col("high") > high_max_prev
    fell_back = pl.col("close") < high_max_prev
    exprs.append((broke_up_today & fell_back).cast(pl.Float32).alias("fb_up_20d"))

    # Family 5: Volume-Price
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("vol_ratio_5d"))
    exprs.append((pl.col("vol") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("vol_ratio_35d"))
    exprs.append((pl.col("mavol5") / (pl.col("mavol35") + 1e-8)).cast(pl.Float32).alias("mavol5_ratio"))

    df = df.with_columns(exprs)

    # vol_spike_low (needs rp_20d)
    df = df.with_columns(
        ((pl.col("vol_ratio_5d") > 2.0) & (pl.col("rp_20d") < 0.3))
        .cast(pl.Float32).alias("vol_spike_low")
    )

    # Family 6: Cross-Sectional Rank
    df = CSRanker.rank(
        df,
        ["rp_20d", "z_20d", "rsi1", "band_width"],
        method="percent",
    )
    df = df.rename({
        "rp_20d_pct": "cs_pct_rp_20d",
        "z_20d_pct": "cs_pct_z_20d",
        "rsi1_pct": "cs_pct_rsi1",
        "band_width_pct": "cs_pct_band_width",
    })

    return df


def compute_trajectory_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算轨迹特征: delta, accel, rolling p10/p30/p70/p90 (来自 Script 12)"""
    df = df.sort(["symbol", "date"])
    exprs = []

    for factor in FACTOR_COLS:
        col = pl.col(factor)
        roll_mean = col.rolling_mean(ROLL_WINDOW).over("symbol")
        roll_std = col.rolling_std(ROLL_WINDOW).over("symbol")

        exprs.append(roll_mean.alias(f"_rm_{factor}"))
        exprs.append(roll_std.alias(f"_rs_{factor}"))
        exprs.append((roll_mean + Z_P90 * roll_std).alias(f"_p90_{factor}"))
        exprs.append((roll_mean + Z_P70 * roll_std).alias(f"_p70_{factor}"))
        exprs.append((roll_mean + Z_P30 * roll_std).alias(f"_p30_{factor}"))
        exprs.append((roll_mean + Z_P10 * roll_std).alias(f"_p10_{factor}"))

        delta = col.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{factor}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_accel_{factor}"))

    # Range position 20d (for range-specific events)
    rolling_min = pl.col("close").rolling_min(20).over("symbol")
    rolling_max = pl.col("close").rolling_max(20).over("symbol")
    rp_20d = (pl.col("close") - rolling_min) / (rolling_max - rolling_min + 1e-8)
    exprs.append(rp_20d.cast(pl.Float32).alias("_rp_20d"))

    # band_width 5d slope
    bw_prev = pl.col("band_width").shift(5).over("symbol")
    bw_slope_5d = (pl.col("band_width") - bw_prev) / 5
    exprs.append(bw_slope_5d.cast(pl.Float32).alias("_bw_slope_5d"))

    # vol/mavol5 ratio
    exprs.append((pl.col("vol") / (pl.col("mavol5") + 1e-8)).cast(pl.Float32).alias("_vol_ratio"))

    df = df.with_columns(exprs)
    return df


def get_mp_needed_factors() -> list:
    """从 MP 筛选事件元数据中提取所需的因子列表 (日线+m60)

    Script 55 事件覆盖 33 因子, 但只有出现在筛选集中的因子需要计算 m60 轨迹
    """
    meta = load_mp_events_meta()
    if meta.is_empty():
        # 回退: 无元数据时使用空列表 (MP 事件不会触发)
        return []
    needed = set()
    for row in meta.iter_rows(named=True):
        factor_field = row.get("factor", "")
        if not factor_field:
            continue
        # factor 字段格式: "dea" (单因子) 或 "dea+rsi3" (跨因子)
        for f in factor_field.split("+"):
            f = f.strip()
            if f in FACTOR_COLS:
                needed.add(f)
    return sorted(needed)


def compute_m60_trajectory(df: pl.DataFrame) -> pl.DataFrame:
    """计算m60因子轨迹 (20日窗口, 覆盖 MP 事件所需的所有因子)

    m60因子是15:00 bar的值, 按日频计算轨迹:
      _m_p10_{f}, _m_p30_{f}, _m_p70_{f}, _m_p90_{f}: 滚动分位
      _m_delta_{f}: 当日vs前一日变化
    """
    # 检查是否有m60列 (2022+才有)
    m60_cols = [c for c in df.columns if c.startswith("m60_")]
    if not m60_cols:
        return df

    # 动态获取所需因子 (Script 55 数据驱动)
    needed_factors = get_mp_needed_factors()
    if not needed_factors:
        return df

    df = df.sort(["symbol", "date"])
    exprs = []
    for factor in needed_factors:
        m60_col = f"m60_{factor}"
        if m60_col not in df.columns:
            continue
        c = pl.col(m60_col)
        rm = c.rolling_mean(M60_ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(M60_ROLL_WINDOW).over("symbol")
        exprs.append((rm + Z_P10 * rs).alias(f"_m_p10_{factor}"))
        exprs.append((rm + Z_P30 * rs).alias(f"_m_p30_{factor}"))
        exprs.append((rm + Z_P70 * rs).alias(f"_m_p70_{factor}"))
        exprs.append((rm + Z_P90 * rs).alias(f"_m_p90_{factor}"))
        exprs.append(c.diff().over("symbol").alias(f"_m_delta_{factor}"))

    return df.with_columns(exprs)


def _add_rolling_quantiles_struct(df: pl.DataFrame, cols: list) -> pl.DataFrame:
    """为 Type C 结构特征添加滚动分位 (来自 Script 50)"""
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
        delta = c.diff().over("symbol")
        exprs.append(delta.alias(f"_delta_{col}"))
        delta_prev = delta.shift(1).over("symbol")
        exprs.append((delta - delta_prev).alias(f"_accel_{col}"))
    return df.with_columns(exprs)


# ============== 事件生成 (技术事件, 来自 Script 12) ==============

def _make_event_df(df: pl.DataFrame, mask: pl.Expr, event_name: str,
                   intensity_expr=None) -> pl.DataFrame:
    if intensity_expr is None:
        intensity_expr = pl.lit(1.0, dtype=pl.Float32)
    return df.filter(mask).select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.lit(event_name).alias("event_name"),
        intensity_expr.cast(pl.Float32).alias("intensity"),
    ])


def generate_tech_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成 346 技术事件 (7 模板, 来自 Script 12)"""
    fragments = []

    # L2 Breakout (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        prev_col = col.shift(1).over("symbol")
        prev_p90 = p90.shift(1).over("symbol")
        prev_p10 = p10.shift(1).over("symbol")

        up_active = (prev_col < prev_p90) & (col >= p90) & p90.is_not_null()
        fragments.append(_make_event_df(df, up_active, f"brk_{factor}_p90_up"))
        dn_active = (prev_col > prev_p10) & (col <= p10) & p10.is_not_null()
        fragments.append(_make_event_df(df, dn_active, f"brk_{factor}_p10_dn"))

    # L2 Cross (10)
    for a, b in CROSS_PAIRS:
        if a not in df.columns or b not in df.columns:
            continue
        col_a, col_b = pl.col(a), pl.col(b)
        prev_a = col_a.shift(1).over("symbol")
        prev_b = col_b.shift(1).over("symbol")
        golden = (prev_a < prev_b) & (col_a >= col_b)
        fragments.append(_make_event_df(df, golden, f"cross_{a}_{b}_golden"))
        death = (prev_a >= prev_b) & (col_a < col_b)
        fragments.append(_make_event_df(df, death, f"cross_{a}_{b}_death"))

    # L2 Extreme (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        p90 = pl.col(f"_p90_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        high_active = (col >= p90) & p90.is_not_null()
        fragments.append(_make_event_df(df, high_active, f"ext_{factor}_high"))
        low_active = (col <= p10) & p10.is_not_null()
        fragments.append(_make_event_df(df, low_active, f"ext_{factor}_low"))

    # L3 Deceleration (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        bull = (col < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
        fragments.append(_make_event_df(df, bull, f"L3_decel_{factor}_bull", accel))
        bear = (col > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(df, bear, f"L3_decel_{factor}_bear", -accel))

    # L3 Acceleration (66)
    for factor in FACTOR_COLS:
        col = pl.col(factor)
        delta = pl.col(f"_delta_{factor}")
        accel = pl.col(f"_accel_{factor}")
        p30 = pl.col(f"_p30_{factor}")
        p70 = pl.col(f"_p70_{factor}")
        bull = (col < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
        fragments.append(_make_event_df(df, bull, f"L3_accel_{factor}_bull", accel))
        bear = (col > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
        fragments.append(_make_event_df(df, bear, f"L3_accel_{factor}_bear", -accel))

    # L3 Reversal (66)
    for factor in FACTOR_COLS:
        delta = pl.col(f"_delta_{factor}")
        delta_prev = delta.shift(1).over("symbol")
        bull = (delta_prev < 0) & (delta > 0)
        fragments.append(_make_event_df(df, bull, f"L3_rev_{factor}_bull", delta))
        bear = (delta_prev > 0) & (delta < 0)
        fragments.append(_make_event_df(df, bear, f"L3_rev_{factor}_bear", -delta))

    # L3 Range Specific (6)
    bw_mean_60 = pl.col("band_width").rolling_mean(60).over("symbol")
    bw_p15 = bw_mean_60 + Z_P10 * pl.col("band_width").rolling_std(60).over("symbol") * 0.7
    compress = (pl.col("band_width") < bw_p15) & (pl.col("_bw_slope_5d") < 0)
    fragments.append(_make_event_df(df, compress, "L3_range_compress", -pl.col("_bw_slope_5d")))

    rp = pl.col("_rp_20d")
    rp_prev1 = rp.shift(1).over("symbol")
    rp_prev2 = rp.shift(2).over("symbol")
    drift_up = (rp > rp_prev1) & (rp_prev1 > rp_prev2) & (rp < 0.7)
    fragments.append(_make_event_df(df, drift_up, "L3_range_drift_up"))
    drift_dn = (rp < rp_prev1) & (rp_prev1 > rp_prev2) & (rp > 0.3)
    fragments.append(_make_event_df(df, drift_dn, "L3_range_drift_dn"))

    vr = pl.col("_vol_ratio")
    vr_prev = vr.shift(1).over("symbol")
    vol_sync = (vr_prev < 0.8) & (vr > 1.0) & (rp < 0.3)
    fragments.append(_make_event_df(df, vol_sync, "L3_range_vol_sync", vr))

    squeeze = (pl.col("bb") < 0.15) & (pl.col("_bw_slope_5d") < 0) & (pl.col("adx") < 20)
    fragments.append(_make_event_df(df, squeeze, "L3_range_bb_squeeze"))

    low_20 = pl.col("close").rolling_min(20).over("symbol")
    rsi_now = pl.col("rsi1")
    rsi_prev3 = pl.col("rsi1").shift(3).over("symbol")
    price_div = (pl.col("close") <= low_20) & (rsi_now > rsi_prev3)
    fragments.append(_make_event_df(df, price_div, "L3_range_price_div", rsi_now - rsi_prev3))

    parts = [f for f in fragments if not f.is_empty()]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


# ============== 事件生成 (结构事件, 来自 Script 50) ==============

def generate_struct_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成 50 结构事件 (6 模板, 来自 Script 50)

    前置: df 已含 18 结构特征 (compute_structural_features 已调用)
    """
    df = df.sort(["symbol", "date"])
    fragments = []

    # Type A: [0,1] 百分位 (固定阈值)
    for col_name in TYPE_A_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        c_prev = c.shift(1).over("symbol")
        fragments.append(_make_event_df(df, (c <= 0.1) & c.is_not_null(), f"S_ext_{col_name}_low"))
        fragments.append(_make_event_df(df, (c >= 0.9) & c.is_not_null(), f"S_ext_{col_name}_high"))
        fragments.append(_make_event_df(df, (c_prev < 0.3) & (c >= 0.7) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_up"))
        fragments.append(_make_event_df(df, (c_prev > 0.7) & (c <= 0.3) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_dn"))

    # Type B: z-score
    for col_name in TYPE_B_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        c_prev = c.shift(1).over("symbol")
        fragments.append(_make_event_df(df, (c <= Z_P10) & c.is_not_null(), f"S_ext_{col_name}_low"))
        fragments.append(_make_event_df(df, (c >= Z_P90) & c.is_not_null(), f"S_ext_{col_name}_high"))
        fragments.append(_make_event_df(df, (c_prev < Z_P30) & (c >= Z_P70) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_up"))
        fragments.append(_make_event_df(df, (c_prev > Z_P70) & (c <= Z_P30) & c.is_not_null() & c_prev.is_not_null(), f"S_brk_{col_name}_dn"))

    # Type C: 连续比率 (需滚动分位)
    type_c_available = [c for c in TYPE_C_COLS if c in df.columns]
    if type_c_available:
        df = _add_rolling_quantiles_struct(df, type_c_available)
        for col_name in type_c_available:
            c = pl.col(col_name)
            p10 = pl.col(f"_p10_{col_name}")
            p90 = pl.col(f"_p90_{col_name}")
            p30 = pl.col(f"_p30_{col_name}")
            p70 = pl.col(f"_p70_{col_name}")
            delta = pl.col(f"_delta_{col_name}")
            accel = pl.col(f"_accel_{col_name}")
            delta_prev = delta.shift(1).over("symbol")

            fragments.append(_make_event_df(df, (c <= p10) & p10.is_not_null(), f"S_ext_{col_name}_low", c))
            fragments.append(_make_event_df(df, (c >= p90) & p90.is_not_null(), f"S_ext_{col_name}_high", c))
            fragments.append(_make_event_df(df, (delta_prev < 0) & (delta > 0), f"S_rev_{col_name}_bull", delta))
            fragments.append(_make_event_df(df, (delta_prev > 0) & (delta < 0), f"S_rev_{col_name}_bear", -delta))
            bull_decel = (c < p30) & (delta < 0) & (accel > 0) & p30.is_not_null()
            fragments.append(_make_event_df(df, bull_decel, f"S_decel_{col_name}_bull", accel))
            bear_decel = (c > p70) & (delta > 0) & (accel < 0) & p70.is_not_null()
            fragments.append(_make_event_df(df, bear_decel, f"S_decel_{col_name}_bear", -accel))
            bull_accel = (c < p30) & (delta > 0) & (accel > 0) & p30.is_not_null()
            fragments.append(_make_event_df(df, bull_accel, f"S_accel_{col_name}_bull", accel))
            bear_accel = (c > p70) & (delta < 0) & (accel < 0) & p70.is_not_null()
            fragments.append(_make_event_df(df, bear_accel, f"S_accel_{col_name}_bear", -accel))

    # Type D: 二值标记
    for col_name in TYPE_D_COLS:
        if col_name not in df.columns:
            continue
        c = pl.col(col_name)
        fragments.append(_make_event_df(df, (c >= 1.0) & c.is_not_null(), f"S_flag_{col_name}"))

    parts = [f for f in fragments if not f.is_empty()]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


# ============== 多周期事件生成 (日线+60min, 来自 Script 55 数据驱动) ==============

def _mp_state_mask(factor: str, period: str, state: str) -> Optional[pl.Expr]:
    """生成单因子状态掩码表达式

    Args:
        factor: 因子名 (如 "dea", "rsi3")
        period: "daily" 或 "m60"
        state: 状态类型 (extreme_low, extreme_high, break_up_p30, break_down_p70, trend_up, trend_dn)

    Returns:
        pl.Expr 或 None (所需列不存在时)
    """
    if period == "daily":
        val_col = factor
        p10, p30, p70, p90 = f"_p10_{factor}", f"_p30_{factor}", f"_p70_{factor}", f"_p90_{factor}"
        delta_col = f"_delta_{factor}"
    else:  # m60
        val_col = f"m60_{factor}"
        p10, p30, p70, p90 = f"_m_p10_{factor}", f"_m_p30_{factor}", f"_m_p70_{factor}", f"_m_p90_{factor}"
        delta_col = f"_m_delta_{factor}"

    val = pl.col(val_col)
    delta = pl.col(delta_col)
    prev_val = val.shift(1).over("symbol")
    not_null = val.is_not_null()

    if state == "extreme_low":
        return (val <= pl.col(p10)) & not_null & pl.col(p10).is_not_null()
    elif state == "extreme_high":
        return (val >= pl.col(p90)) & not_null & pl.col(p90).is_not_null()
    elif state == "break_up_p30":
        return ((prev_val < pl.col(p30)) & (val >= pl.col(p30))
                & not_null & pl.col(p30).is_not_null() & prev_val.is_not_null())
    elif state == "break_down_p70":
        return ((prev_val > pl.col(p70)) & (val <= pl.col(p70))
                & not_null & pl.col(p70).is_not_null() & prev_val.is_not_null())
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()
    return None


def generate_mp_events(df: pl.DataFrame) -> pl.DataFrame:
    """生成多周期事件 (日线+60min因子轨迹共振, Script 55 数据驱动发现)

    支持三类事件:
      1. single (单因子状态): MP_{d|m}_{factor}_{state}
         - 33因子 × 2周期 × 6状态 = 396 候选
         - 6状态: extreme_low, extreme_high, break_up_p30, break_down_p70, trend_up, trend_dn

      2. cross_period (跨周期同因子): MP_{factor}_{pattern}
         - 33因子 × 6模式 = 198 候选
         - 6模式: dbl_bot, dbl_top, d_low_m_rev, d_high_m_dec, dbl_brk_up, dbl_brk_dn

      3. cross_factor (跨因子组合): MP_{fx}_{fy}_{d|m|dm}_{pattern}
         - Top15因子 × 4模式 × 同期+跨期 = ~1680 候选
         - 4模式: both_low, both_recover, both_high, both_decline

    仅生成已筛选通过的事件 (来自 range_mp55_screened.parquet)
    """
    # 检查是否有m60列
    m60_cols = [c for c in df.columns if c.startswith("m60_")]
    if not m60_cols:
        return pl.DataFrame()

    # 加载 MP 事件元数据
    meta = load_mp_events_meta()
    if meta.is_empty():
        return pl.DataFrame()

    # 已筛选事件名集合 (用于兼容 Script 54 旧名称)
    screened_mp = set(load_screened_mp_events())

    fragments = []

    for row in meta.iter_rows(named=True):
        ev_name = row["event_name"]
        category = row.get("category", "")
        factor_field = row.get("factor", "")
        period = row.get("period", "")
        state = row.get("state", "")

        # ========== Script 54 兼容: 旧模板名称 ==========
        # MP_dLow_m60Rev_{f}: 日线f在p30以下 AND m60f当日上升
        if ev_name.startswith("MP_dLow_m60Rev_") and ev_name in screened_mp:
            factor = ev_name.replace("MP_dLow_m60Rev_", "")
            if f"m60_{factor}" not in df.columns:
                continue
            d = pl.col(factor)
            d_p30 = pl.col(f"_p30_{factor}")
            m_delta = pl.col(f"_m_delta_{factor}")
            mask = (d <= d_p30) & (m_delta > 0) & d.is_not_null() & d_p30.is_not_null()
            fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # MP_bot_align_{f}: 日线f在p10以下 AND m60f在p10以下
        if ev_name.startswith("MP_bot_align_") and ev_name in screened_mp:
            factor = ev_name.replace("MP_bot_align_", "")
            if f"m60_{factor}" not in df.columns:
                continue
            d = pl.col(factor)
            m = pl.col(f"m60_{factor}")
            d_p10 = pl.col(f"_p10_{factor}")
            m_p10 = pl.col(f"_m_p10_{factor}")
            mask = ((d <= d_p10) & (m <= m_p10) & d.is_not_null() & m.is_not_null()
                    & d_p10.is_not_null() & m_p10.is_not_null())
            fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # ========== Script 55: 数据驱动事件 ==========

        # 1. 单因子状态事件: MP_{d|m}_{factor}_{state}
        if category == "single":
            factor = factor_field
            if factor not in FACTOR_COLS:
                continue
            # period: "daily" → "daily", "m60" → "m60"
            if period == "m60" and f"m60_{factor}" not in df.columns:
                continue
            mask = _mp_state_mask(factor, period, state)
            if mask is not None:
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # 2. 跨周期同因子组合: MP_{factor}_{pattern}
        if category == "cross_period":
            factor = factor_field
            if factor not in FACTOR_COLS:
                continue
            if f"m60_{factor}" not in df.columns:
                continue
            pattern = state  # state 字段存储 pattern 名
            if pattern not in MP_CROSS_PERIOD_PATTERNS:
                continue
            d_state, m_state = MP_CROSS_PERIOD_PATTERNS[pattern]
            d_mask = _mp_state_mask(factor, "daily", d_state)
            m_mask = _mp_state_mask(factor, "m60", m_state)
            if d_mask is not None and m_mask is not None:
                mask = d_mask & m_mask
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

        # 3. 跨因子组合: MP_{fx}_{fy}_{d|m|dm}_{pattern}
        if category in ("cross_factor_same_period", "cross_factor_cross_period"):
            # factor_field 格式: "fx+fy"
            factors = factor_field.split("+")
            if len(factors) != 2:
                continue
            fx, fy = factors[0].strip(), factors[1].strip()
            if fx not in FACTOR_COLS or fy not in FACTOR_COLS:
                continue
            if f"m60_{fx}" not in df.columns or f"m60_{fy}" not in df.columns:
                continue

            pattern = state  # both_low / both_recover / both_high / both_decline
            if pattern not in MP_CROSS_FACTOR_PATTERNS:
                continue
            s1, s2 = MP_CROSS_FACTOR_PATTERNS[pattern]

            if category == "cross_factor_same_period":
                # period: "daily" 或 "m60"
                p = period
                mask_x = _mp_state_mask(fx, p, s1)
                mask_y = _mp_state_mask(fy, p, s2)
            else:
                # cross_factor_cross_period: daily_X_s1 AND m60_Y_s2
                mask_x = _mp_state_mask(fx, "daily", s1)
                mask_y = _mp_state_mask(fy, "m60", s2)

            if mask_x is not None and mask_y is not None:
                mask = mask_x & mask_y
                fragments.append(_make_event_df(df, mask, ev_name))
            continue

    parts = [f for f in fragments if not f.is_empty()]
    if not parts:
        return pl.DataFrame()
    events = pl.concat(parts, how="diagonal_relaxed")
    return events.unique(subset=["date", "code", "event_name"])


# ============== IC + Alpha 评分 ==============

def compute_ic_alpha_weights(ic_map: dict, alpha: float) -> dict:
    """计算 IC^alpha 权重 (仅正 IC 事件)"""
    pos_events = [e for e in ic_map if ic_map[e] > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


def compute_alpha_score(events_df: pl.DataFrame, weight_map: dict,
                        min_n: int, lam: float) -> pl.DataFrame:
    """Alpha 评分: alpha_score = Σ(weight), alpha_boosted = alpha_score × (1 + λ × log2(n))"""
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "alpha_boosted": pl.Float64, "n_events": pl.Int32}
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
        (pl.col("alpha_score") * boost_factor).alias("alpha_boosted")
    )
    alpha = alpha.filter(pl.col("n_events") >= min_n)
    return alpha.select(["date", "code", "alpha_score", "alpha_boosted", "n_events"])


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int = TOP_N) -> pl.DataFrame:
    """TOP-N 选择 (按 alpha_boosted 降序)"""
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "alpha_boosted"]).rename({"alpha_boosted": "final_score"}),
        on=["date", "code"], how="left"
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


# ============== Regime 检测 ==============

_hs300_cache = None

def _load_hs300() -> pl.DataFrame:
    global _hs300_cache
    if _hs300_cache is not None:
        return _hs300_cache
    path = os.path.join(TDX_INDEX_DIR, "SH#000300.txt")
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
    _hs300_cache = df
    return df


def compute_hs300_vol_20(target_date: date) -> float:
    """计算 target_date 前 20 日的 HS300 年化波动率"""
    hs300 = _load_hs300()
    pre_data = hs300.filter(pl.col("date") < target_date).tail(60)
    if len(pre_data) < 20:
        return 0.0
    closes = pre_data["close"].to_list()
    rets = np.diff(closes) / closes[:-1]
    if len(rets) < 20:
        return 0.0
    return float(np.std(rets[-20:]) * np.sqrt(252) * 100)


def compute_hs300_vol_20_batch(target_dates: list) -> dict:
    """批量计算多个日期的 HS300 波动率 (高效版)"""
    hs300 = _load_hs300()
    closes = hs300["close"].to_list()
    dates_list = hs300["date"].to_list()
    date_to_idx = {d: i for i, d in enumerate(dates_list)}

    result = {}
    for target_date in target_dates:
        idx = date_to_idx.get(target_date)
        if idx is None:
            # 找最近的前一个交易日
            before = [d for d in dates_list if d < target_date]
            if not before:
                result[target_date] = 0.0
                continue
            idx = date_to_idx[before[-1]]

        if idx < 20:
            result[target_date] = 0.0
            continue
        window_closes = closes[idx - 20:idx + 1]
        rets = np.diff(window_closes) / window_closes[:-1]
        if len(rets) < 20:
            result[target_date] = 0.0
            continue
        result[target_date] = float(np.std(rets[-20:]) * np.sqrt(252) * 100)

    return result


# ============== 核心预测逻辑 ==============

def _score_events_for_dates(events: pl.DataFrame, prod_ic: dict,
                             target_dates: list) -> pl.DataFrame:
    """对给定事件应用生产 IC + alpha 评分 + TOP-N 选择

    Args:
        events: 长表 [date, code, event_name, intensity]
        prod_ic: 生产 IC dict {event_name: fused_ic}
        target_dates: 需要评分的日期列表

    Returns:
        DataFrame [date, symbol, final_score]
    """
    if events.is_empty():
        return pl.DataFrame()

    # 过滤到目标日期
    events = events.filter(pl.col("date").is_in(target_dates))
    if events.is_empty():
        return pl.DataFrame()

    # IC 排序, 取 top-K
    ranked = sorted(prod_ic.keys(), key=lambda e: prod_ic[e], reverse=True)
    top_k_events = ranked[:K_VALUE]

    # IC^alpha 权重 (仅 top-K 中正 IC 事件)
    weight_map = {}
    for e in top_k_events:
        ic_val = prod_ic.get(e, 0)
        if ic_val > 0:
            weight_map[e] = ic_val ** ALPHA_VALUE

    if not weight_map:
        return pl.DataFrame()

    # Alpha 评分
    alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
    if alpha_df.is_empty():
        return pl.DataFrame()

    # 构建 all_pairs (所有 date×code 组合, 用于 join)
    all_pairs = events.select(["date", "code"]).unique()

    # TOP-N 选择
    topn = select_top_n(alpha_df, all_pairs, TOP_N)
    return topn


def _format_top20(topn_df: pl.DataFrame) -> pl.DataFrame:
    """格式化为 web 显示格式 (与 v4/v8 一致)"""
    if topn_df.is_empty():
        return pl.DataFrame()

    name_map = SymbolNameMap.get_name_map()
    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )
    topn_df = topn_df.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    ])
    topn_df = topn_df.rename({"final_score": "score"})
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


# ============== 单日预测 ==============

def predict_range_v11(date_key: str, n: int = 20) -> Optional[pl.DataFrame]:
    """Range V1.1 单日预测

    Args:
        date_key: 8位日期字符串 (如 "20260702")
        n: 返回前N只 (默认20)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
        如果无事件或无候选, 返回 None

    Regime (2026-07-08 修正):
        Regime 过滤已关闭. 无论市场状态如何 (range/down/up) 都正常输出预测.
        用户明确要求: "我从来没有要求输出预测有regime限制, 不管什么市场都要输出."
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # Regime 过滤已关闭 (2026-07-08): 无论 regime 如何都执行预测

    # 加载 200 天 warmup + target date
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None

    # 计算结构特征
    df = compute_structural_features(df)

    # 计算轨迹特征
    df = compute_trajectory_features(df)
    df = compute_m60_trajectory(df)

    # 生成事件
    tech_events = generate_tech_events(df)
    struct_events = generate_struct_events(df)
    mp_events = generate_mp_events(df)

    parts = []
    if not tech_events.is_empty():
        parts.append(tech_events)
    if not struct_events.is_empty():
        parts.append(struct_events)
    if not mp_events.is_empty():
        parts.append(mp_events)
    if not parts:
        return None

    events = pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

    # 过滤到 target date
    events = events.filter(pl.col("date") == target_dt)
    if events.is_empty():
        return None

    del df
    gc.collect()

    # 生产 IC
    prod_ic = build_production_ic()

    # 评分
    topn = _score_events_for_dates(events, prod_ic, [target_dt])
    if topn.is_empty():
        return None

    # 格式化
    result = _format_top20(topn)
    if n > 0 and len(result) > n:
        result = result.head(n)

    return result


# ============== 全量 Replay ==============

def replay_range_v11(start_date: str = None, end_date: str = None,
                     chunk_months: int = 3) -> pl.DataFrame:
    """Range V1.1 全量 Replay

    对 start_date ~ end_date 的交易日进行预测:
      - Regime 过滤 (2026-07-07 启用): 仅在 range 市场生成 top20
      - 非 range 市场跳过 (不输出), 避免在下跌/恐慌市场输出无效信号

    按 chunk_months 分块处理 (控制内存), 每块带 200 天 warmup

    Args:
        start_date: 起始日期 (YYYY-MM-DD, 默认 2022-01-01)
        end_date: 结束日期 (YYYY-MM-DD, 默认最新交易日)
        chunk_months: 分块大小 (月, 默认3)

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source]
    """
    # 确定日期范围
    cs_files = _list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df = pl.read_parquet(f, columns=["date"])
            for d in df["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass

    all_dates = sorted(all_dates)
    if start_date:
        sd = date.fromisoformat(start_date)
        all_dates = [d for d in all_dates if d >= sd]
    if end_date:
        ed = date.fromisoformat(end_date)
        all_dates = [d for d in all_dates if d <= ed]

    if not all_dates:
        return pl.DataFrame()

    print(f"  Replay 范围: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} 交易日")

    # Regime 统计 (仅展示, 不过滤 — 用户要求不管什么市场都输出)
    if REGIME_FILTER_ENABLED:
        regime_map = RegimeDetector.classify_batch(all_dates)
        range_dates = [d for d in all_dates if regime_map[d] == "range"]
        regime_dist = {}
        for d in all_dates:
            r = regime_map[d]
            regime_dist[r] = regime_dist.get(r, 0) + 1
        print(f"  [Regime 过滤] {len(range_dates)}/{len(all_dates)} 天为 range 市场")
        print(f"    分布: {regime_dist}")
        if not range_dates:
            print(f"  无 range 市场日期, 返回空")
            return pl.DataFrame()
        all_dates = range_dates
    else:
        # Regime 过滤已关闭: 展示分布但不过滤, 处理全部交易日
        try:
            regime_map = RegimeDetector.classify_batch(all_dates)
            regime_dist = {}
            for d in all_dates:
                r = regime_map[d]
                regime_dist[r] = regime_dist.get(r, 0) + 1
            print(f"  [Regime 展示] 全部 {len(all_dates)} 天均参与 replay (不过滤)")
            print(f"    分布: {regime_dist}")
        except Exception as e:
            print(f"  [Regime 展示] 检测失败 ({e}), 继续处理全部日期")

    # 生产 IC
    print(f"  构建生产 IC (range_202510 walkforward)...")
    prod_ic = build_production_ic()
    print(f"  生产 IC: {len(prod_ic)} 事件")

    # 分块处理: 按月分块 (只处理含 range 天的月份, 避免跨月加载海量数据导致 OOM)
    # range 日期分散 (53天跨11个月), 若按 chunk_months*21 个 range 日分块,
    # 单个 chunk 的 start~end 会跨越数月, load_cs_and_ohlcv 会加载数月数据 → OOM.
    # 改为按自然月分块, 每月最多31天数据 + warmup, 内存可控.
    from collections import defaultdict as _dd
    month_to_range_dates = _dd(list)
    for d in all_dates:
        month_to_range_dates[(d.year, d.month)].append(d)

    all_topn = []
    chunk_num = 0
    for (yr, mo) in sorted(month_to_range_dates.keys()):
        chunk_dates = month_to_range_dates[(yr, mo)]
        chunk_start_dt = date(yr, mo, 1)
        # 月末
        if mo == 12:
            chunk_end_dt = date(yr, 12, 31)
        else:
            chunk_end_dt = date(yr, mo + 1, 1) - timedelta(days=1)

        chunk_num += 1
        print(f"\n  [Chunk {chunk_num}] {yr}-{mo:02d} ({len(chunk_dates)} range 天)")

        # 加载数据 (带 warmup, 仅本月)
        df = load_cs_and_ohlcv(chunk_start_dt, chunk_end_dt, WARMUP_DAYS)
        if df.is_empty():
            print(f"    无数据, 跳过")
            continue

        # 计算特征
        df = compute_structural_features(df)
        df = compute_trajectory_features(df)
        df = compute_m60_trajectory(df)

        # 生成事件
        tech_events = generate_tech_events(df)
        struct_events = generate_struct_events(df)
        mp_events = generate_mp_events(df)

        parts = []
        if not tech_events.is_empty():
            parts.append(tech_events)
        if not struct_events.is_empty():
            parts.append(struct_events)
        if not mp_events.is_empty():
            parts.append(mp_events)

        if parts:
            events = pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])
            # 过滤到 chunk 日期 (仅 range 天)
            events = events.filter(pl.col("date").is_in(chunk_dates))

            if not events.is_empty():
                topn = _score_events_for_dates(events, prod_ic, chunk_dates)
                if not topn.is_empty():
                    all_topn.append(topn)
                    n_days = topn["date"].n_unique()
                    print(f"    事件: {len(events):,}, TOP-20: {len(topn)} 行 ({n_days} 天)")

        del df
        if 'events' in dir():
            del events
        gc.collect()

    if not all_topn:
        print("\n  无 TOP-20 数据生成")
        return pl.DataFrame()

    # 合并
    topn_all = pl.concat(all_topn, how="diagonal_relaxed")
    print(f"\n  总 TOP-20: {len(topn_all):,} 行, {topn_all['date'].n_unique()} 天")

    # 格式化
    result = _format_top20(topn_all)
    return result


# ============== 上榜天数统计 ==============

def add_listing_days(df: pl.DataFrame) -> pl.DataFrame:
    """补充 is_new / consecutive_days / total_days 列"""
    if df.is_empty():
        return df

    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])

    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)

    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}

    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]

        hist = history.get(sym, {dk})
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
            if x in hist:
                consecutive += 1
            else:
                break

        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })

    # 删除旧列 (如果存在)
    for col in ("is_new", "consecutive_days", "total_days"):
        if col in df.columns:
            df = df.drop(col)

    df = df.join(listing_df, on=["symbol", "date"], how="left")
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])
    return df


# ============== 保存 ==============

def save_top20(topn_df: pl.DataFrame, output_path: Path = None):
    """保存 top20 到 parquet (与 v4/v8 格式一致)"""
    if output_path is None:
        output_path = OUTPUT_DIR / "range_v11_top20.parquet"

    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    # 测试: 单日预测
    import sys
    if len(sys.argv) > 1:
        date_key = sys.argv[1].replace("-", "")
        print(f"测试 predict_range_v11({date_key})...")
        result = predict_range_v11(date_key, n=20)
        if result is not None:
            print(result)
        else:
            print("无输出 (regime OFF 或无事件)")
