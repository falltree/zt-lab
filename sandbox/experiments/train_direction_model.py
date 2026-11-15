"""train_direction_model — 训练 LightGBM 三分类方向预测 (个股未来10日 涨/横/跌)

数据: storage/cache/direction_train/year={y}/data.parquet (由 export_direction_training.py 生成)
前视分离:
  train = 2022-01-01 ~ 2025-12-31
  valid = 2026-01-01 ~ 2026-08-31  (只验证/早停, 不参与训练)
标签口径 (绝对收益): ret_10d> +3%→2(up) / <-3%→0(down) / 否则1(flat)
特征: add_pattern_features 全量数值列 (~426), 列序 = meta['feature_cols']
模型: LightGBM multiclass softmax (针对426特征收紧, 防过拟合), valid 早停.

落盘 (PathGuard):
  storage/models/direction_pred/model.txt + model.meta.json
报告: sandbox/experiments/direction_model_report.txt

用法:
  cd /home/falltree/zt-lab && python3 sandbox/experiments/train_direction_model.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from core.path_guard import PathGuard
from sandbox.experiments.direction_model import (
    canonical_feature_cols, CLASSES, TH, MODEL_DIR, MODEL_NAME, META_NAME,
)

PROJECT_ROOT = Path("/home/falltree/zt-lab")
REPORT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "direction_model_report.txt"
TRAIN_ROOT = PathGuard.get_cache_path() / "direction_train"

TRAIN_L, TRAIN_R = date(2022, 1, 1), date(2025, 12, 31)
VALID_L, VALID_R = date(2026, 1, 1), date(2026, 8, 31)

# 针对 426 特征防过拟合 (相对 12 薄特征模型更严)
LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "max_depth": 5,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l1": 1.0,
    "lambda_l2": 5.0,
    "max_bin": 255,
    "verbosity": -1,
}
NUM_ROUNDS = 2000
EARLY_STOP = 150


def _load_unified() -> pl.DataFrame:
    """读全部年份 chunk, 统一列契约到 canonical_feature_cols (缺失填 0)."""
    files = sorted(TRAIN_ROOT.glob("year=*/data.parquet"))
    if not files:
        raise SystemExit(f"✗ 缺少训练数据: {TRAIN_ROOT} (先运行 export_direction_training.py)")
    feats = canonical_feature_cols()
    lf = pl.scan_parquet([str(f) for f in files])
    df = lf.collect()
    for c in feats:
        if c not in df.columns:
            df = df.with_columns(pl.lit(0.0, dtype=pl.Float32).alias(c))
    # 只保留契约特征列 (顺序=feats) + 元数据
    keep = ["date", "symbol", "ret_10d", "dir_label"] + feats
    df = df.select([c for c in keep if c in df.columns])
    df = df.filter(pl.col("ret_10d").is_not_null())
    return df, feats


def main():
    import lightgbm as lgb
    df, feats = _load_unified()
    print(f"loaded rows={df.height:,} feature_cols={len(feats)}")
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("dt"))

    train = df.filter((pl.col("dt") >= TRAIN_L) & (pl.col("dt") <= TRAIN_R))
    valid = df.filter((pl.col("dt") >= VALID_L) & (pl.col("dt") <= VALID_R))
    m_tr = max(float((train["dir_label"] == c).mean()) for c in range(3))

    X_tr = train.select(feats).to_numpy().astype(np.float32)
    y_tr = train["dir_label"].to_numpy().astype(np.int32)
    X_va = valid.select(feats).to_numpy().astype(np.float32)
    y_va = valid["dir_label"].to_numpy().astype(np.int32)
    print(f"train={train.height:,} valid={valid.height:,} (train majority base {m_tr:.3f})")

    d_tr = lgb.Dataset(X_tr, label=y_tr)
    d_va = lgb.Dataset(X_va, label=y_va, reference=d_tr)
    model = lgb.train(
        LGB_PARAMS, d_tr, num_boost_round=NUM_ROUNDS,
        valid_sets=[d_tr, d_va], valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(EARLY_STOP), lgb.log_evaluation(period=200)],
    )

    probs = model.predict(X_va, num_iteration=model.best_iteration)
    pred = probs.argmax(axis=1)
    acc = float((pred == y_va).mean())
    maj = max(float((y_va == c).mean()) for c in range(3))

    lines = []
    lines.append("=" * 78)
    lines.append("LightGBM 三分类方向预测 — 2026-01~08 前视验证 (绝对收益 ±3%)")
    lines.append(f"特征数={len(feats)}  train={train.height:,} ({TRAIN_L}~{TRAIN_R})  valid={valid.height:,} ({VALID_L}~{VALID_R})")
    lines.append(f"best_iteration={model.best_iteration}")
    lines.append(f"\n整体准确率   : {acc:.2%}")
    lines.append(f"多数类基线   : {maj:.2%}")
    lines.append(f"对照提升     : {acc - maj:+.2%}pp")
    lines.append("\n每类命中率 (预测=实际):")
    for ci, cname in enumerate(CLASSES):
        n_p = int((pred == ci).sum())
        hit = float(((pred == ci) & (y_va == ci)).sum() / n_p) if n_p else float("nan")
        lines.append(f"  predict[{cname:4s}]: 命中率 {hit:6.2%}  (n={n_p:,})")

    ret_va = valid["ret_10d"].to_numpy().astype(np.float64)
    up_m = float(ret_va[pred == 2].mean()) if (pred == 2).any() else float("nan")
    dn_m = float(ret_va[pred == 0].mean()) if (pred == 0).any() else float("nan")
    spread = up_m - dn_m
    up_gt0 = float((ret_va[pred == 2] > 0).mean()) if (pred == 2).any() else float("nan")
    dn_lt0 = float((ret_va[pred == 0] < 0).mean()) if (pred == 0).any() else float("nan")
    lines.append("\n涨/跌档收益价差 (决策价值):")
    lines.append(f"  预测up档 mean ret10d = {up_m:+.3f}  (>0率 {up_gt0:.0%})")
    lines.append(f"  预测dn档 mean ret10d = {dn_m:+.3f}  (<0率 {dn_lt0:.0%})")
    lines.append(f"  spread (up - dn)     = {spread:+.3f}")

    n_up = int((pred == 2).sum()); n_dn = int((pred == 0).sum())
    d_up_down = float(((pred == 2) & (y_va == 0)).sum() / n_up) if n_up else float("nan")
    d_dn_up = float(((pred == 0) & (y_va == 2)).sum() / n_dn) if n_dn else float("nan")
    lines.append("\n风险检验:")
    lines.append(f"  预测涨但实际跌 (假阳) : {d_up_down:.2%}  (n_up={n_up:,})")
    lines.append(f"  预测跌但实际涨 (假阴) : {d_dn_up:.2%}  (n_dn={n_dn:,})")

    report = "\n".join(lines)
    print("\n" + report)

    meta = {
        "feature_cols": feats,
        "classes": CLASSES,
        "th": TH,
        "lgb_params": {**LGB_PARAMS, "num_boost_round": NUM_ROUNDS, "early_stopping_rounds": EARLY_STOP},
        "best_iteration": int(model.best_iteration),
        "train_range": [str(TRAIN_L), str(TRAIN_R)],
        "valid_range": [str(VALID_L), str(VALID_R)],
        "accuracy": round(float(acc), 4),
        "majority_baseline": round(float(maj), 4),
        "spread": round(float(spread), 4),
        "n_features": len(feats),
        "feature_importance_gain": None,
    }
    try:
        imp = dict(zip(feats, model.feature_importance(importance_type="gain")))
        top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:20]
        meta["feature_importance_gain"] = [{"feature": k, "gain": float(v)} for k, v in top]
    except Exception:
        pass

    PathGuard.ensure_dir(PathGuard.get_model_path(MODEL_DIR))
    model_path = PathGuard.get_model_path(MODEL_DIR, MODEL_NAME)
    model.save_model(str(model_path))
    PathGuard.write_bytes(PathGuard.get_model_path(MODEL_DIR, META_NAME),
                          json.dumps(meta, ensure_ascii=False).encode("utf-8"))
    with open(REPORT_PATH, "w") as f:
        f.write(report + "\n")
    print(f"\n✓ 模型已保存: {model_path}")
    print(f"✓ 元数据已保存: {model_path.with_suffix('.meta.json')}")
    print(f"✓ 报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()