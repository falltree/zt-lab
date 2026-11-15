"""物种特征级反馈存储 — 自动进化的数据基础

核心职责:
  1. 记录每次预测的 (date, symbol, species, features, future_ret_5d, future_ret_10d, reversal_quality)
  2. 提供滚动窗口查询 (最近 N 天的反馈)
  3. 计算特征对真反转的 AUC (供自动权重调整使用)
  4. 计算特征对收益的 IC (Spearman 相关性)

存储路径:
  storage/species_feedback/
    └── {species}.parquet   # 每个物种一个反馈文件, 按月分区

记录格式 (每行一条预测反馈):
  date           : 预测日期
  symbol         : 股票代码
  species        : 物种 id (vtype / range_v11 / ...)
  features       : struct of {feature_name: value}  (预测时的特征值快照)
  score          : 物种评分 (predict 时的得分)
  rank           : 当日排名 (1..top_n)
  future_ret_5d  : T+5 真实收益 (5 个交易日后)
  future_ret_10d : T+10 真实收益
  is_true_reversal : bool (future_ret_5d > 0.03 AND future_ret_10d > future_ret_5d)
  is_dead_cat    : bool (future_ret_5d > 0.02 AND future_ret_10d < 0)
  is_continue_down : bool (future_ret_5d < -0.03)
  is_strong_up   : bool (future_ret_5d > 0.05 AND future_ret_10d > 0.05)  # 持续强势上涨
  feedback_date  : 反馈计算日期 (T+10 后)
  updated_at     : 记录更新时间戳

查询接口:
  load_feedback(species, start_date, end_date) -> DataFrame
  compute_feature_auc(species, features, lookback_days=60) -> {feature: auc}
  compute_feature_ic(species, features, lookback_days=60, target="future_ret_5d") -> {feature: ic}
  update_feedback(species, lookback_days=30) -> int  # 扫描 top20.parquet, 补全缺失 future_ret
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
FEEDBACK_ROOT = PROJECT_ROOT / "storage" / "species_feedback"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
EXPERIMENT_DIR = PROJECT_ROOT / "sandbox" / "experiments"


# ============== 路径管理 ==============

def _feedback_path(species: str) -> Path:
    """物种反馈 parquet 路径 (单一文件, 全量覆盖式写入)"""
    return FEEDBACK_ROOT / f"{species}.parquet"


def _ensure_feedback_dir() -> None:
    PathGuard.ensure_dir(FEEDBACK_ROOT)


# ============== 反馈计算 ==============

def _list_raw_parquet_files(start: date, end: date) -> list:
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = RAW_DAILY_DIR / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def _load_raw_close(start_date: date, end_date: date) -> pl.DataFrame:
    """加载 raw close 用于计算 future_ret"""
    extended_end = end_date + timedelta(days=30)  # T+10 缓冲
    files = _list_raw_parquet_files(start_date, extended_end)
    if not files:
        return pl.DataFrame()
    df = pl.read_parquet(files, columns=["symbol", "date", "close"])
    df = df.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= extended_end)
    )
    return df


def _classify_reversal_quality(df: pl.DataFrame) -> pl.DataFrame:
    """分类反转质量
    - true_reversal: 5d涨>3% 且 10d>5d (真反转, 持续上涨)
    - dead_cat: 5d涨>2% 但 10d<0 (反弹后继续下跌)
    - continue_down: 5d跌>3% (无反弹)
    - neutral: 其他
    """
    return df.with_columns([
        ((pl.col("future_ret_5d") > 0.03) & (pl.col("future_ret_10d") > pl.col("future_ret_5d")))
        .alias("is_true_reversal"),
        ((pl.col("future_ret_5d") > 0.02) & (pl.col("future_ret_10d") < 0))
        .alias("is_dead_cat"),
        (pl.col("future_ret_5d") < -0.03).alias("is_continue_down"),
        ((pl.col("future_ret_5d") > 0.05) & (pl.col("future_ret_10d") > 0.05))
        .alias("is_strong_up"),
    ])


def _compute_future_returns(picks: pl.DataFrame, close_df: pl.DataFrame,
                            horizons: List[int] = [5, 10]) -> pl.DataFrame:
    """为预测记录计算 T+N 收益"""
    if picks.is_empty() or close_df.is_empty():
        return picks

    close_df = close_df.sort(["symbol", "date"])
    for h in horizons:
        col_name = f"future_ret_{h}d"
        if col_name in close_df.columns:
            close_df = close_df.drop(col_name)
        close_df = close_df.with_columns(
            ((pl.col("close").shift(-h).over("symbol") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(col_name)
        )

    cols = ["symbol", "date"] + [f"future_ret_{h}d" for h in horizons]
    return picks.join(close_df.select(cols), on=["symbol", "date"], how="left")


# ============== 反馈更新 ==============

def _load_existing_feedback(species: str) -> pl.DataFrame:
    """加载已有反馈 (空则返回空 DataFrame)"""
    path = _feedback_path(species)
    if not path.exists():
        return pl.DataFrame()
    try:
        return pl.read_parquet(str(path))
    except Exception:
        return pl.DataFrame()


def _find_species_top20_file(species: str) -> Optional[Path]:
    """根据物种 id 找到对应的 top20 parquet 文件"""
    # 物种 -> parquet 文件名映射
    mapping = {
        "vtype": "vtype_top20.parquet",
        "range_v11": "range_v11_top20.parquet",
        "range_v11_v2": "range_v11_v2_top20.parquet",
        "reversal": "reversal_top20.parquet",
        "cross_mp": "cross_mp_top20.parquet",
        "smart_gated": "smart_gated_top20.parquet",
        "vanguard": "vanguard_top20.parquet",
        "v2": "acos21_mp_top20.parquet",
        "v4": "hunter_v4_top20.parquet",
        "v8": "hunter_v8_top20.parquet",
        "v21": "acos21_mp_top20.parquet",  # v21 = acos21-mp 别名, 统一文件
        "acos21_mp": "acos21_mp_top20.parquet",
    }
    filename = mapping.get(species)
    if not filename:
        return None
    p = EXPERIMENT_DIR / filename
    return p if p.exists() else None


def update_feedback(species: str, lookback_days: int = 90) -> int:
    """扫描物种 top20, 补全/更新 future_ret 反馈

    Args:
        species: 物种 id
        lookback_days: 回看天数 (默认 90 自然日)

    Returns:
        更新的记录数
    """
    _ensure_feedback_dir()

    top20_path = _find_species_top20_file(species)
    if top20_path is None:
        return 0

    picks = pl.read_parquet(str(top20_path))
    if picks.is_empty():
        return 0

    if "date" in picks.columns and picks["date"].dtype == pl.String:
        picks = picks.with_columns(
            pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date")
        )

    # 只更新最近 lookback_days 天的记录
    cutoff_date = date.today() - timedelta(days=lookback_days)
    picks = picks.filter(pl.col("date") >= cutoff_date)
    if picks.is_empty():
        return 0

    # 加载 raw close (覆盖 picks 范围 + 15天缓冲)
    min_date = picks["date"].min()
    max_date = picks["date"].max()
    close_df = _load_raw_close(min_date, max_date)
    if close_df.is_empty():
        return 0

    # 计算 future_ret
    picks_with_ret = _compute_future_returns(picks, close_df, horizons=[5, 10])
    picks_with_ret = _classify_reversal_quality(picks_with_ret)

    # 添加物种标记和更新时间
    if "species" not in picks_with_ret.columns:
        picks_with_ret = picks_with_ret.with_columns(pl.lit(species).alias("species"))
    picks_with_ret = picks_with_ret.with_columns(
        pl.lit(datetime.now().isoformat()).alias("updated_at")
    )

    # 合并已有反馈 (相同 species+date+symbol 用新记录覆盖)
    existing = _load_existing_feedback(species)
    if existing.is_empty():
        merged = picks_with_ret
    else:
        # 删除 existing 中与新记录冲突的行
        new_keys = picks_with_ret.select(["date", "symbol"]).unique()
        existing = existing.join(new_keys, on=["date", "symbol"], how="anti")
        # 对齐列
        new_cols = picks_with_ret.columns
        for c in new_cols:
            if c not in existing.columns:
                existing = existing.with_columns(pl.lit(None).cast(picks_with_ret[c].dtype).alias(c))
        existing = existing.select(new_cols)
        merged = pl.concat([existing, picks_with_ret], how="diagonal_relaxed")

    # 写回 (覆盖式)
    path = _feedback_path(species)
    PathGuard.write_parquet(merged, path)
    return len(picks_with_ret)


# ============== 查询接口 ==============

def load_feedback(species: str,
                  start_date: Optional[date] = None,
                  end_date: Optional[date] = None) -> pl.DataFrame:
    """加载物种反馈记录"""
    df = _load_existing_feedback(species)
    if df.is_empty():
        return df
    if start_date is not None:
        df = df.filter(pl.col("date") >= start_date)
    if end_date is not None:
        df = df.filter(pl.col("date") <= end_date)
    return df


def load_recent_feedback(species: str, lookback_days: int = 60) -> pl.DataFrame:
    """加载最近 N 天的反馈记录 (用于滚动权重更新)"""
    cutoff = date.today() - timedelta(days=lookback_days)
    return load_feedback(species, start_date=cutoff)


# ============== 特征 AUC/IC 计算 ==============

def _safe_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 AUC (自动处理 NaN 和常数)"""
    mask = ~(np.isnan(y_pred) | np.isnan(y_true) | np.isinf(y_pred))
    y_pred = y_pred[mask]
    y_true = y_true[mask]
    if len(y_pred) < 50:
        return 0.5
    if np.std(y_pred) < 1e-9:
        return 0.5
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_pred)
        # AUC < 0.5 表示反向预测, 取 max(auc, 1-auc) 作为绝对预测能力
        return float(max(auc, 1 - auc))
    except Exception:
        return 0.5


def _safe_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 Spearman IC"""
    mask = ~(np.isnan(y_pred) | np.isnan(y_true) | np.isinf(y_pred))
    y_pred = y_pred[mask]
    y_true = y_true[mask]
    if len(y_pred) < 50:
        return 0.0
    if np.std(y_pred) < 1e-9 or np.std(y_true) < 1e-9:
        return 0.0
    try:
        from scipy.stats import spearmanr
        r, _ = spearmanr(y_pred, y_true)
        return float(r) if not np.isnan(r) else 0.0
    except Exception:
        return 0.0


def compute_feature_auc(species: str, features: List[str],
                        lookback_days: int = 60,
                        target: str = "is_true_reversal") -> Dict[str, float]:
    """计算特征对真反转的 AUC (用于滚动权重更新)

    Args:
        species: 物种 id
        features: 特征名列表
        lookback_days: 滚动窗口天数
        target: 目标列 (默认 is_true_reversal)

    Returns:
        {feature_name: auc_value}
    """
    df = load_recent_feedback(species, lookback_days=lookback_days)
    if df.is_empty():
        return {f: 0.5 for f in features}

    if target not in df.columns:
        return {f: 0.5 for f in features}

    y_true = df[target].to_numpy().astype(float)

    results = {}
    for feat in features:
        if feat not in df.columns:
            results[feat] = 0.5
            continue
        y_pred = df[feat].to_numpy().astype(float)
        results[feat] = _safe_auc(y_true, y_pred)
    return results


def compute_feature_ic(species: str, features: List[str],
                       lookback_days: int = 60,
                       target: str = "future_ret_5d") -> Dict[str, float]:
    """计算特征对 T+N 收益的 Spearman IC"""
    df = load_recent_feedback(species, lookback_days=lookback_days)
    if df.is_empty():
        return {f: 0.0 for f in features}

    if target not in df.columns:
        return {f: 0.0 for f in features}

    y_true = df[target].to_numpy().astype(float)

    results = {}
    for feat in features:
        if feat not in df.columns:
            results[feat] = 0.0
            continue
        y_pred = df[feat].to_numpy().astype(float)
        results[feat] = _safe_ic(y_true, y_pred)
    return results


def compute_strong_up_auc(species: str, features: List[str],
                          lookback_days: int = 60) -> Dict[str, float]:
    """计算特征对"持续强势上涨"的 AUC (range_v11 物种用)"""
    return compute_feature_auc(species, features, lookback_days, target="is_strong_up")


def compute_reversal_quality_stats(species: str,
                                    lookback_days: int = 60) -> Dict[str, Any]:
    """计算反转质量统计 (供物种自我评估)"""
    df = load_recent_feedback(species, lookback_days=lookback_days)
    if df.is_empty():
        return {"n": 0, "true_reversal_rate": 0, "dead_cat_rate": 0,
                "continue_down_rate": 0, "strong_up_rate": 0,
                "mean_ret_5d": 0, "mean_ret_10d": 0}

    n = len(df)
    return {
        "n": n,
        "days": df["date"].n_unique() if "date" in df.columns else 0,
        "true_reversal_rate": float(df["is_true_reversal"].sum()) / n if "is_true_reversal" in df.columns else 0,
        "dead_cat_rate": float(df["is_dead_cat"].sum()) / n if "is_dead_cat" in df.columns else 0,
        "continue_down_rate": float(df["is_continue_down"].sum()) / n if "is_continue_down" in df.columns else 0,
        "strong_up_rate": float(df["is_strong_up"].sum()) / n if "is_strong_up" in df.columns else 0,
        "mean_ret_5d": float(df["future_ret_5d"].mean()) if "future_ret_5d" in df.columns else 0,
        "mean_ret_10d": float(df["future_ret_10d"].mean()) if "future_ret_10d" in df.columns else 0,
    }


def print_feedback_summary(species: str, lookback_days: int = 60):
    """打印反馈摘要 (CLI 友好)"""
    stats = compute_reversal_quality_stats(species, lookback_days)
    print(f"\n{'='*70}")
    print(f" [{species}] 反馈摘要 (最近 {lookback_days} 天)")
    print(f"{'='*70}")
    if stats["n"] == 0:
        print("  (无反馈数据)")
        return
    print(f"  样本数: {stats['n']}")
    print(f"  覆盖天数: {stats.get('days', 0)}")
    print(f"  5d 均值收益: {stats['mean_ret_5d']*100:+.2f}%")
    print(f"  10d 均值收益: {stats['mean_ret_10d']*100:+.2f}%")
    print(f"  真反转率: {stats['true_reversal_rate']*100:.1f}%")
    print(f"  死猫反弹率: {stats['dead_cat_rate']*100:.1f}%")
    print(f"  继续下跌率: {stats['continue_down_rate']*100:.1f}%")
    print(f"  强势上涨率: {stats['strong_up_rate']*100:.1f}%")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="物种反馈存储")
    parser.add_argument("action", choices=["update", "summary", "show"],
                        help="操作: update=更新反馈, summary=打印摘要, show=显示数据")
    parser.add_argument("--species", type=str, required=True, help="物种 id")
    parser.add_argument("--lookback", type=int, default=90, help="回看天数")
    args = parser.parse_args()

    if args.action == "update":
        n = update_feedback(args.species, args.lookback)
        print(f"  ✓ {args.species}: 更新 {n} 条反馈记录")
    elif args.action == "summary":
        print_feedback_summary(args.species, args.lookback)
    elif args.action == "show":
        df = load_recent_feedback(args.species, args.lookback)
        if df.is_empty():
            print("  (无反馈数据)")
        else:
            print(df.head(20))
