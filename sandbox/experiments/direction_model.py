"""direction_model — LightGBM 三分类方向预测（个股未来10日 涨/横/跌）

标签口径（与训练/验证完全一致, 绝对收益）:
  ret_10d >  +3%  → 2 (up / 涨)
  ret_10d <  -3%  → 0 (down / 跌)
  否则            → 1 (flat / 横盘)

特征: pattern_advisor.add_pattern_features 产出的全量数值特征 (~426列,
机动 33因子 d_/m_ + 滚动分位 + MA/return + 板块/行业趋势 + board 上下文)。
训练/推理共用同一特征列契约: meta["feature_cols"] 为唯一列序, 缺失列填 0。

模型文件:
  storage/models/direction_pred/model.txt + model.meta.json (PathGuard)

用法:
  from sandbox.experiments.direction_model import predict_direction, available
  out = predict_direction(feature_row_dict)   # {'up','flat','down','dir','dir_p'} 或 None
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import json
from pathlib import Path

import polars as pl

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")

MODEL_DIR = "direction_pred"
MODEL_NAME = "model.txt"
META_NAME = "model.meta.json"

TH = 0.03  # ±3% 显著阈值

CLASSES = ["down", "flat", "up"]  # direction code: down=0, flat=1, up=2

# 非预测/元数据列名（进入特征选择时排除）
FEATURE_EXCLUDE = {
    "date", "symbol", "name", "pattern", "sub_pattern", "action", "evidence",
    "regime", "score", "close", "open", "high", "low", "volume", "amount",
    "ret_5d", "ret_10d", "bench_5d", "bench_10d", "y", "dt",
    "ind_trend_dir", "con_trend_dir",
}


def select_numeric_features(df: pl.DataFrame) -> list:
    """从 add_pattern_features 输出中选择特征列（浮点/整数, 排除掩码与元数据）.

    返回列序即单选特征契约, 供训练落盘到 meta['feature_cols'].
    """
    out = []
    for c in df.columns:
        if c in FEATURE_EXCLUDE:
            continue
        if c.startswith("_pt_") or c.startswith("_conf_") or c.startswith("_mask"):
            continue
        if df[c].dtype.is_float() or df[c].dtype.is_integer():
            out.append(c)
    return out


def canonical_feature_cols() -> list:
    """在最近完整月份上运行 add_pattern_features, 得到稳定的特征列契约 (~426)."""
    from datetime import date, timedelta
    from sandbox.experiments import pattern_advisor as pa
    sample_month = date(2026, 7, 1)  # 近期有完整数据的月份, 仅用于取列名
    month_end = (sample_month + timedelta(days=40)).replace(day=1) - timedelta(days=1)
    uni = pa.build_listed_universe(sample_month, month_end)
    syms = uni["symbol"].unique().to_list()[:8] if (uni is not None and not uni.is_empty()) else None
    df = pa.load_cs_min60_close(sample_month, month_end, pa.WARMUP_DAYS, symbols=syms)
    if df.is_empty():
        return []
    df = pa.add_pattern_features(df)
    return select_numeric_features(df)


class _ModelCache:
    model = None
    meta = None
    sig = None
    _failed = False


def _sig():
    mp = PathGuard.get_model_path(MODEL_DIR, MODEL_NAME)
    ep = PathGuard.get_model_path(MODEL_DIR, META_NAME)
    try:
        m = mp.stat().st_mtime_ns if mp.exists() else 0
        e = ep.stat().st_mtime_ns if ep.exists() else 0
        return (m, e)
    except OSError:
        return (0, 0)


def _load():
    sig = _sig()
    if _ModelCache.model is not None and _ModelCache.sig == sig and not _ModelCache._failed:
        return _ModelCache.model, _ModelCache.meta
    mp = PathGuard.get_model_path(MODEL_DIR, MODEL_NAME)
    ep = PathGuard.get_model_path(MODEL_DIR, META_NAME)
    if not PathGuard.exists(mp):
        _ModelCache._failed = True
        return None, None
    try:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(mp))
        meta = {}
        if PathGuard.exists(ep):
            meta = json.loads(PathGuard.read_bytes(ep).decode("utf-8"))
        _ModelCache.model = model
        _ModelCache.meta = meta
        _ModelCache.sig = sig
        _ModelCache._failed = False
        return model, meta
    except Exception as e:
        print(f"[direction_model] 加载失败: {e}", file=sys.stderr)
        _ModelCache._failed = True
        return None, None


def available() -> bool:
    model, _ = _load()
    return model is not None


def _model_feature_cols():
    """返回模型所用特征列序（取自 meta['feature_cols']），缺失时 None."""
    _, meta = _load()
    cols = (meta or {}).get("feature_cols")
    if isinstance(cols, list) and len(cols) >= 3:
        return list(cols)
    return None


def feature_column_count() -> int:
    cols = _model_feature_cols()
    return len(cols) if cols else 0


def extract_feature_vector(row: dict, feature_cols) -> list:
    """按给定 feature_cols 列序把单行 dict 转成数值向量（缺失填 0.0）."""
    vec = []
    for f in feature_cols:
        v = row.get(f)
        try:
            vec.append(float(v) if v is not None else 0.0)
        except (TypeError, ValueError):
            vec.append(0.0)
    return vec


def predict_direction(row: dict):
    """返回 {up, flat, down, dir, dir_p} 或 None（模型不可用/预测失败）."""
    out = predict_direction_batch([row])
    return out[0] if out else None


def predict_direction_batch(rows: list) -> list:
    """批量预测多个特征行 → 每日预计算 (单次模型前向, 减少加载开销)

    Args:
        rows: add_pattern_features 输出的行 dict 列表 (每行含 date/symbol + 全量特征列)

    Returns:
        与 rows 等长的列表, 每项 {up, flat, down, dir, dir_p} 或 None (整批失败时全 None)
    """
    if not rows:
        return []
    model, meta = _load()
    if model is None:
        return [None] * len(rows)
    cols = _model_feature_cols()
    if not cols:
        return [None] * len(rows)
    try:
        import numpy as np
        X = np.asarray([extract_feature_vector(r, cols) for r in rows], dtype=np.float32)
        probs = model.predict(X)  # 顺序 = meta['classes']（默认 down,flat,up）
        order = ["down", "flat", "up"]
        order_meta = (meta or {}).get("classes")
        if isinstance(order_meta, list) and len(order_meta) == 3:
            order = list(order_meta)
        out = []
        for p in probs:
            lookup = {c: float(p[i]) for i, c in enumerate(order)}
            p_up = lookup.get("up", p[2])
            p_flat = lookup.get("flat", p[1])
            p_down = lookup.get("down", p[0])
            vals = {"up": p_up, "flat": p_flat, "down": p_down}
            d = max(vals, key=vals.get)
            out.append({"up": vals["up"], "flat": vals["flat"], "down": vals["down"],
                        "dir": d, "dir_p": vals[d]})
        return out
    except Exception as e:
        print(f"[direction_model] 批量预测失败: {e}", file=sys.stderr)
        return [None] * len(rows)