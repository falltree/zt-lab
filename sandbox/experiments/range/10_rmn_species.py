"""阶段10: RMN 物种选股 — 12 段 × 5 变体, 每日 top20

5 个变体:
  rmn_full_lgb     LightGBM LambdaRank, 全部 73 特征
  rmn_full_lin     IC 加权线性聚合, 7 个通过 Stage 1 的事件
  rmn_best_family  IC 线性, 仅 F2_MeanReversion 族 (z_20d_low, rsi_oversold, cci_oversold)
  rmn_ew           等权基线, 每日随机 20 只 (seed=hash(date))
  rmn_random       随机基线, 每日随机 20 只 (seed=42)

输出: 60 个 top20 parquet
  rmn_{variant}_top20_{seg_id}.parquet [date, symbol, rank, score]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

TOP_N = 20
MIN_POOL = 100  # 股票池 < 100 时取 TOP 10

# 22 事件定义 (与 09 一致)
EVENT_DEFS = [
    ("rp_20d_low",      "rp_20d",            0.2,  "lt"),
    ("rp_60d_low",      "rp_60d",            0.2,  "lt"),
    ("rp_120d_low",     "rp_120d",           0.2,  "lt"),
    ("bb_low",          "bb",                0.2,  "lt"),
    ("z_20d_low",       "z_20d",            -1.0,  "lt"),
    ("z_60d_low",       "z_60d",            -1.0,  "lt"),
    ("rsi_oversold",    "rsi1",              30.0, "lt"),
    ("cci_oversold",    "cci",              -100.0,"lt"),
    ("adx_low",         "adx",               20.0, "lt"),
    ("range_narrow",    "range_narrow_60d",  0.8,  "lt"),
    ("range_compress",  "range_compress_20d",0.8,  "lt"),
    ("fb_down_20d",     "fb_down_20d",       0.5,  "gt"),
    ("fb_down_60d",     "fb_down_60d",       0.5,  "gt"),
    ("fb_up_20d",       "fb_up_20d",         0.5,  "gt"),
    ("vol_dry_5d",      "vol_ratio_5d",      0.6,  "lt"),
    ("vol_dry_35d",     "vol_ratio_35d",     0.6,  "lt"),
    ("mavol5_low",      "mavol5_ratio",      0.8,  "lt"),
    ("vol_spike_low",   "vol_spike_low",     0.5,  "gt"),
    ("cs_bottom_rp",    "cs_pct_rp_20d",     0.2,  "lt"),
    ("cs_bottom_dev",   "cs_pct_z_20d",      0.2,  "lt"),
    ("cs_bottom_rsi",   "cs_pct_rsi1",       0.2,  "lt"),
    ("cs_top_bw",       "cs_pct_band_width", 0.8,  "gt"),
]

# rmn_best_family: 仅 F2_MeanReversion 族通过 Stage 1 的事件
BEST_FAMILY_EVENTS = ["z_20d_low", "rsi_oversold", "cci_oversold"]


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


def compute_event_booleans(df: pl.DataFrame) -> pl.DataFrame:
    """计算 22 个事件布尔列"""
    exprs = []
    for event_name, feature_col, threshold, direction in EVENT_DEFS:
        if feature_col not in df.columns:
            continue
        if direction == "lt":
            expr = (pl.col(feature_col) < threshold).cast(pl.Float32).alias(f"evt_{event_name}")
        else:
            expr = (pl.col(feature_col) > threshold).cast(pl.Float32).alias(f"evt_{event_name}")
        exprs.append(expr)
    return df.with_columns(exprs)


def get_lgb_features(df: pl.DataFrame) -> list:
    """获取 LightGBM 特征列 (与 09 一致)"""
    evt_cols = [f"evt_{name}" for name, _, _, _ in EVENT_DEFS if f"evt_{name}" in df.columns]
    raw_cols = [
        "rp_20d", "rp_60d", "rp_120d", "z_20d", "z_60d",
        "range_narrow_60d", "range_compress_20d",
        "fb_down_20d", "fb_down_60d", "fb_up_20d",
        "vol_ratio_5d", "vol_ratio_35d", "mavol5_ratio", "vol_spike_low",
        "cs_pct_rp_20d", "cs_pct_z_20d", "cs_pct_rsi1", "cs_pct_band_width",
    ]
    cs_cols = [
        "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
        "zl1", "zl2", "zl3", "zl6", "zl12",
        "rsi1", "rsi2", "rsi3", "k", "d", "j",
        "vol", "mavol5", "mavol35", "adtm",
        "mb", "ub", "lb", "bb", "band_width",
        "dif", "dea", "macd", "cci",
    ]
    return evt_cols + [c for c in raw_cols if c in df.columns] + [c for c in cs_cols if c in df.columns]


def top_n_per_date(df: pl.DataFrame, score_col: str, n: int = TOP_N) -> pl.DataFrame:
    """按 date 分组取 score 最高的 n 只"""
    pool_size = df.group_by("date").agg(pl.len().alias("n")).sort("n")
    min_pool = pool_size["n"].min()
    actual_n = n if min_pool >= MIN_POOL else max(5, min_pool // 2)

    df = df.with_columns(
        pl.col(score_col).rank(method="ordinal", descending=True).over("date").alias("rank")
    )
    return df.filter(pl.col("rank") <= actual_n).select(["date", "symbol", "rank", score_col]).rename({score_col: "score"})


def random_top_n(df: pl.DataFrame, n: int = TOP_N, seed_base: int = 42) -> pl.DataFrame:
    """每日随机选 n 只 (确定性 seed)"""
    dates = sorted(df["date"].unique().to_list())
    parts = []
    rng = np.random.default_rng(seed_base)
    for d in dates:
        day_df = df.filter(pl.col("date") == d)
        syms = day_df["symbol"].to_list()
        actual_n = min(n, len(syms))
        if actual_n == 0:
            continue
        chosen = rng.choice(syms, size=actual_n, replace=False)
        for i, s in enumerate(chosen):
            parts.append({"date": d, "symbol": str(s), "rank": i + 1, "score": 0.0})
    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


def score_full_lgb(df: pl.DataFrame, model_path: Path) -> pl.DataFrame:
    """rmn_full_lgb: LightGBM 预测"""
    df = compute_event_booleans(df)
    features = get_lgb_features(df)
    model = lgb.Booster(model_file=str(model_path))

    df = df.sort("date")
    X = df.select(features).fill_null(0.0).to_numpy()
    preds = model.predict(X)
    df = df.with_columns(pl.Series("rmn_lgb_score", preds))
    return top_n_per_date(df, "rmn_lgb_score")


def score_full_lin(df: pl.DataFrame, weights_path: Path) -> pl.DataFrame:
    """rmn_full_lin: IC 加权线性聚合 (7 事件)"""
    df = compute_event_booleans(df)
    weights = pl.read_parquet(str(weights_path))

    score_expr = pl.lit(0.0)
    for row in weights.iter_rows(named=True):
        evt_col = f"evt_{row['event_name']}"
        if evt_col in df.columns:
            score_expr = score_expr + pl.col(evt_col) * row["final_weight"]
    df = df.with_columns(score_expr.alias("rmn_lin_score"))
    return top_n_per_date(df, "rmn_lin_score")


def score_best_family(df: pl.DataFrame) -> pl.DataFrame:
    """rmn_best_family: IC 线性, 仅 F2_MeanReversion 族"""
    df = compute_event_booleans(df)

    # 为 best family 的 3 个事件计算 IC 权重 (L1 归一化)
    # 从 screened_events 加载 IC
    screened = pl.read_parquet(str(RANGE_DIR / "range_rmn_screened_events.parquet"))
    passed = screened.filter(
        pl.col("passed") & pl.col("event_name").is_in(BEST_FAMILY_EVENTS)
    )
    total_ic = passed["ic"].sum()
    weights = {row["event_name"]: row["ic"] / total_ic for row in passed.iter_rows(named=True)}

    score_expr = pl.lit(0.0)
    for evt_name, w in weights.items():
        evt_col = f"evt_{evt_name}"
        if evt_col in df.columns:
            score_expr = score_expr + pl.col(evt_col) * w
    df = df.with_columns(score_expr.alias("rmn_bf_score"))
    return top_n_per_date(df, "rmn_bf_score")


def score_ew(df: pl.DataFrame) -> pl.DataFrame:
    """rmn_ew: 等权基线 (每日随机 20, seed=hash(date))"""
    dates = sorted(df["date"].unique().to_list())
    parts = []
    for d in dates:
        day_df = df.filter(pl.col("date") == d)
        syms = day_df["symbol"].to_list()
        actual_n = min(TOP_N, len(syms))
        if actual_n == 0:
            continue
        seed = int(hashlib.md5(str(d).encode()).hexdigest()[:8], 16) % (2**32)
        rng = np.random.default_rng(seed)
        chosen = rng.choice(syms, size=actual_n, replace=False)
        for i, s in enumerate(chosen):
            parts.append({"date": d, "symbol": str(s), "rank": i + 1, "score": 0.0})
    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


def score_random(df: pl.DataFrame) -> pl.DataFrame:
    """rmn_random: 随机基线 (seed=42)"""
    return random_top_n(df, TOP_N, seed_base=42)


def process_segment(seg: dict, lgb_model_path: Path, ic_weights_path: Path):
    seg_id = seg["seg_id"]
    split = seg["split"]

    feature_path = RANGE_DIR / f"range_rmn_features_{split}.parquet"
    df = pl.read_parquet(str(feature_path))
    df = df.filter(pl.col("seg_id") == seg_id)

    if df.is_empty() or df["symbol"].n_unique() < 10:
        print(f"  [{seg_id}] 跳过 (数据不足)")
        return

    print(f"  [{seg_id}] {len(df)} rows, {df['symbol'].n_unique()} symbols, {df['date'].n_unique()} days")

    variants = {
        "rmn_full_lgb": lambda: score_full_lgb(df, lgb_model_path),
        "rmn_full_lin": lambda: score_full_lin(df, ic_weights_path),
        "rmn_best_family": lambda: score_best_family(df),
        "rmn_ew": lambda: score_ew(df),
        "rmn_random": lambda: score_random(df),
    }

    for variant, fn in variants.items():
        try:
            top20 = fn()
            out_path = RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"
            if not top20.is_empty():
                top20.write_parquet(str(out_path))
                print(f"    {variant}: {len(top20)} rows → {out_path.name}")
            else:
                print(f"    {variant}: 空")
        except Exception as e:
            print(f"    {variant}: ERROR {e}")


def main():
    print("=" * 70)
    print(" 阶段10: RMN 物种选股 (12 段 × 5 变体)")
    print("=" * 70)

    lgb_model_path = RANGE_DIR / "range_rmn_lgb_model.txt"
    ic_weights_path = RANGE_DIR / "range_rmn_ic_weights.parquet"

    if not lgb_model_path.exists():
        print(f"ERROR: LightGBM 模型不存在: {lgb_model_path}")
        return
    if not ic_weights_path.exists():
        print(f"ERROR: IC 权重不存在: {ic_weights_path}")
        return

    segs = load_segments()
    print(f"段数: {len(segs)}")

    for seg in segs:
        process_segment(seg, lgb_model_path, ic_weights_path)
        gc.collect()

    # 统计生成的文件
    print("\n" + "=" * 60)
    print(" 生成的 top20 文件:")
    print("=" * 60)
    variants = ["rmn_full_lgb", "rmn_full_lin", "rmn_best_family", "rmn_ew", "rmn_random"]
    for v in variants:
        files = list(RANGE_DIR.glob(f"{v}_top20_*.parquet"))
        print(f"  {v}: {len(files)} 个文件")

    print("\n" + "=" * 70)
    print(" 阶段10完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
