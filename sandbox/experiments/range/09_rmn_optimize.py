"""阶段09: RMN Stage 2 组合优化 — 双路并行

Path A: LightGBM LambdaRank (私募常用排序模型)
  - 特征: 22 事件布尔 + 18 原始连续特征 + 33 CS 因子 = 73 特征
  - 目标: fwd_ret_3d (连续 relevance)
  - 分组: date (每日为一组)
  - 训练: 前 6 段训练, 后 2 段验证早停

Path B: IC 加权线性聚合 (Barra 风格)
  - 对 7 个通过 Stage 1 的事件, 按 IC L1 归一化加权
  - 风格平衡: 子风格权重上限 40%, 超出部分按比例重新分配

输出:
  range_rmn_lgb_model.txt
  range_rmn_ic_weights.parquet
  range_rmn_optimize_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import polars as pl

import lightgbm as lgb

from engines.exposure.exposure_engine import FACTOR_SUBSTYLE_MAP

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

PRIMARY_HORIZON = 3
MIN_SEG_SYMBOLS = 100

# 22 事件定义 (与 08 一致): (event_name, feature_col, threshold, direction)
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

# 事件 → 子风格映射 (用于风格平衡)
# 基于事件底层因子在 FACTOR_SUBSTYLE_MAP 中的归属
EVENT_SUBSTYLE_MAP = {
    "rp_20d_low":      "mean_reversion",   # 价格区间位置 = 均值回归
    "rp_60d_low":      "mean_reversion",
    "rp_120d_low":     "mean_reversion",
    "bb_low":          "mean_reversion",   # BOLL bb
    "z_20d_low":       "mean_reversion",   # z-score
    "z_60d_low":       "mean_reversion",
    "rsi_oversold":    "reversal",         # RSI
    "cci_oversold":    "reversal",         # CCI
    "adx_low":         "trend_following",  # ADX
    "range_narrow":    "mean_reversion",   # band_width
    "range_compress":  "mean_reversion",   # 波动率压缩
    "fb_down_20d":     "reversal",         # 假突破反转
    "fb_down_60d":     "reversal",
    "fb_up_20d":       "reversal",
    "vol_dry_5d":      "liquidity",        # 成交量
    "vol_dry_35d":     "liquidity",
    "mavol5_low":      "liquidity",
    "vol_spike_low":   "liquidity",
    "cs_bottom_rp":    "mean_reversion",   # 横截面区间位置
    "cs_bottom_dev":   "mean_reversion",   # 横截面 z-score
    "cs_bottom_rsi":   "reversal",         # 横截面 RSI
    "cs_top_bw":       "mean_reversion",   # 横截面 band_width
}

# LightGBM 超参 (私募常用稳健配置)
LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10, 20],
    "n_estimators": 300,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "force_col_wise": True,
    "label_gain": [0, 1, 3, 7, 15],
}
EARLY_STOPPING_ROUNDS = 50
FWD_RET_CLIP = 0.5  # 裁剪 |fwd_ret| > 50% (数据异常值)

# 训练/验证段划分 (按时间排序, 前6后2)
TRAIN_SEGS = ["range_201710", "range_201801", "range_201910", "range_201911",
              "range_202011", "range_202105"]
VALID_SEGS = ["range_202106", "range_202211"]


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
    """获取 LightGBM 特征列: 22 事件布尔 + 18 原始特征 + 33 CS 因子"""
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
    features = evt_cols + [c for c in raw_cols if c in df.columns] + [c for c in cs_cols if c in df.columns]
    return features


def path_a_lightgbm(df: pl.DataFrame) -> dict:
    """Path A: LightGBM LambdaRank"""
    print("\n" + "=" * 60)
    print(" Path A: LightGBM LambdaRank")
    print("=" * 60)

    df = compute_event_booleans(df)
    features = get_lgb_features(df)
    print(f"特征数: {len(features)}")
    print(f"  事件布尔: {sum(1 for c in features if c.startswith('evt_'))}")
    print(f"  原始特征: {sum(1 for c in features if c in ['rp_20d','rp_60d','rp_120d','z_20d','z_60d','range_narrow_60d','range_compress_20d','fb_down_20d','fb_down_60d','fb_up_20d','vol_ratio_5d','vol_ratio_35d','mavol5_ratio','vol_spike_low','cs_pct_rp_20d','cs_pct_z_20d','cs_pct_rsi1','cs_pct_band_width'])}")
    print(f"  CS 因子: {sum(1 for c in features if c in ['pdi','mdi','adx','qd','sd','zd','jqd','jsd','jzd','zl1','zl2','zl3','zl6','zl12','rsi1','rsi2','rsi3','k','d','j','vol','mavol5','mavol35','adtm','mb','ub','lb','bb','band_width','dif','dea','macd','cci'])}")

    target = f"fwd_ret_{PRIMARY_HORIZON}d"

    train_df = df.filter(pl.col("seg_id").is_in(TRAIN_SEGS))
    valid_df = df.filter(pl.col("seg_id").is_in(VALID_SEGS))
    print(f"训练: {len(train_df)} rows ({TRAIN_SEGS})")
    print(f"验证: {len(valid_df)} rows ({VALID_SEGS})")

    def prepare_lgb_dataset(data: pl.DataFrame):
        data = data.sort("date")
        # 裁剪 fwd_ret 异常值, 转为 per-date 五分位整数 (0-4) 作为 lambdarank relevance
        data = data.with_columns(
            pl.col(target).clip(-FWD_RET_CLIP, FWD_RET_CLIP).alias("fwd_ret_clipped")
        )
        data = data.with_columns(
            (pl.col("fwd_ret_clipped").rank(method="ordinal").over("date") - 1).alias("rank_idx")
        )
        n_per_date = data.group_by("date").agg(pl.len().alias("n")).with_columns(
            (pl.col("n") / 5).alias("bin_size")
        )
        data = data.join(n_per_date, on="date", how="left")
        data = data.with_columns(
            (pl.col("rank_idx") / pl.col("bin_size")).cast(pl.Int32).clip(0, 4).alias("label")
        )
        X = data.select(features).fill_null(0.0).to_numpy()
        y = data.select("label").to_numpy().ravel().astype(np.int32)
        raw_y = data.select("fwd_ret_clipped").to_numpy().ravel()
        dates = data["date"].to_list()
        group_sizes = []
        cur_date = None
        count = 0
        for d in dates:
            if cur_date is None:
                cur_date = d
                count = 1
            elif d == cur_date:
                count += 1
            else:
                group_sizes.append(count)
                cur_date = d
                count = 1
        if count > 0:
            group_sizes.append(count)
        return X, y, raw_y, np.array(group_sizes, dtype=np.int32)

    X_train, y_train, _, group_train = prepare_lgb_dataset(train_df)
    X_valid, y_valid, raw_y_valid, group_valid = prepare_lgb_dataset(valid_df)

    print(f"训练: X={X_train.shape}, groups={len(group_train)}, label range=[{y_train.min()}, {y_train.max()}]")
    print(f"验证: X={X_valid.shape}, groups={len(group_valid)}")

    train_set = lgb.Dataset(X_train, label=y_train, group=group_train)
    valid_set = lgb.Dataset(X_valid, label=y_valid, group=group_valid, reference=train_set)

    print("\n训练 LightGBM...")
    model = lgb.train(
        LGB_PARAMS,
        train_set,
        num_boost_round=LGB_PARAMS["n_estimators"],
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True),
            lgb.log_evaluation(50),
        ],
    )

    model_path = RANGE_DIR / "range_rmn_lgb_model.txt"
    model.save_model(str(model_path))
    print(f"\n模型已保存: {model_path}")
    print(f"最佳迭代: {model.best_iteration}")

    importance_gain = model.feature_importance(importance_type="gain")
    importance_split = model.feature_importance(importance_type="split")
    feat_imp = pl.DataFrame({
        "feature": features,
        "gain": importance_gain,
        "split": importance_split,
    }).sort("gain", descending=True)

    print(f"\nTOP 20 重要特征 (gain):")
    for row in feat_imp.head(20).iter_rows(named=True):
        print(f"  {row['feature']:<25} gain={row['gain']:>10.1f} split={row['split']:>6}")

    valid_pred = model.predict(X_valid)
    daily_pred = pl.DataFrame({
        "pred": valid_pred,
        "y": raw_y_valid,
    })
    # 用验证集日期分组 (需要从 valid_df 获取, 排序后与 X_valid 对齐)
    valid_dates = valid_df.sort("date")["date"].to_list()
    daily_pred = daily_pred.with_columns(pl.Series("date", valid_dates))
    daily_ic = (
        daily_pred
        .group_by("date")
        .agg([pl.corr("pred", "y", method="spearman").alias("ic")])
        .filter(pl.col("ic").is_not_null())
    )
    valid_ic = float(daily_ic["ic"].mean())
    print(f"\n验证集 IC (Spearman, raw fwd_ret): {valid_ic:.4f}")

    return {
        "model": model,
        "features": features,
        "feat_imp": feat_imp,
        "best_iteration": model.best_iteration,
        "valid_ic": valid_ic,
    }


def path_b_ic_linear(df: pl.DataFrame, screened: pl.DataFrame) -> pl.DataFrame:
    """Path B: IC 加权线性聚合 (Barra 风格 + 子风格平衡)"""
    print("\n" + "=" * 60)
    print(" Path B: IC 加权线性聚合")
    print("=" * 60)

    passed = screened.filter(pl.col("passed"))
    print(f"通过 Stage 1 的事件: {len(passed)}")

    weights_rows = []
    for row in passed.iter_rows(named=True):
        event_name = row["event_name"]
        ic = row["ic"]
        substyle = EVENT_SUBSTYLE_MAP.get(event_name, "other")
        weights_rows.append({
            "event_name": event_name,
            "family": row["family"],
            "feature_col": row["feature_col"],
            "threshold": row["threshold"],
            "direction": row["direction"],
            "ic": ic,
            "substyle": substyle,
        })

    weights_df = pl.DataFrame(weights_rows)

    # L1 归一化
    total_ic_abs = sum(abs(r["ic"]) for r in weights_rows)
    raw_weights = []
    for r in weights_rows:
        w = r["ic"] / total_ic_abs if total_ic_abs > 0 else 0.0
        raw_weights.append(w)
    weights_df = weights_df.with_columns(pl.Series("raw_weight", raw_weights))

    print(f"\n原始 IC 权重:")
    for row in weights_df.iter_rows(named=True):
        print(f"  {row['event_name']:<20} family={row['family']:<22} substyle={row['substyle']:<18} "
              f"ic={row['ic']:.4f} weight={row['raw_weight']:.4f}")

    # 子风格平衡: 每子风格权重上限 40%
    SUBSTYLE_CAP = 0.40
    substyle_totals = {}
    for row in weights_df.iter_rows(named=True):
        s = row["substyle"]
        substyle_totals[s] = substyle_totals.get(s, 0.0) + row["raw_weight"]

    print(f"\n子风格原始权重:")
    for s, w in sorted(substyle_totals.items()):
        print(f"  {s:<20} {w:.4f} {'(超出上限)' if w > SUBSTYLE_CAP else ''}")

    # 缩放超出上限的子风格, 重新分配
    final_weights = []
    substyle_scale = {}
    for s, w in substyle_totals.items():
        if w > SUBSTYLE_CAP:
            substyle_scale[s] = SUBSTYLE_CAP / w
        else:
            substyle_scale[s] = 1.0

    for row in weights_df.iter_rows(named=True):
        s = row["substyle"]
        fw = row["raw_weight"] * substyle_scale[s]
        final_weights.append(fw)

    # 最终归一化 (确保 sum = 1)
    total_final = sum(final_weights)
    if total_final > 0:
        final_weights = [w / total_final for w in final_weights]

    weights_df = weights_df.with_columns(pl.Series("final_weight", final_weights))

    print(f"\n最终权重 (子风格平衡后):")
    for row in weights_df.iter_rows(named=True):
        print(f"  {row['event_name']:<20} substyle={row['substyle']:<18} "
              f"raw={row['raw_weight']:.4f} → final={row['final_weight']:.4f}")

    final_substyle = (
        weights_df
        .group_by("substyle")
        .agg(pl.col("final_weight").sum().alias("total"))
        .sort("substyle")
    )
    print(f"\n最终子风格权重:")
    print(final_substyle)

    # 在训练集上评估 IC-linear score 的 IC
    print(f"\n评估 IC-linear score 在训练集上的 IC...")
    df = compute_event_booleans(df)
    score_expr = pl.lit(0.0)
    for row in weights_df.iter_rows(named=True):
        evt_col = f"evt_{row['event_name']}"
        if evt_col in df.columns:
            score_expr = score_expr + pl.col(evt_col) * row["final_weight"]
    df = df.with_columns(score_expr.alias("rmn_lin_score"))

    train_df = df.filter(pl.col("seg_id").is_in(TRAIN_SEGS))
    valid_df = df.filter(pl.col("seg_id").is_in(VALID_SEGS))

    def compute_score_ic(data: pl.DataFrame) -> float:
        target = f"fwd_ret_{PRIMARY_HORIZON}d"
        ranked = data.with_columns([
            pl.col("rmn_lin_score").rank().over("date").alias("rank_score"),
            pl.col(target).rank().over("date").alias("rank_ret"),
        ])
        daily_ic = (
            ranked
            .group_by("date")
            .agg([pl.corr("rank_score", "rank_ret", method="pearson").alias("ic")])
            .filter(pl.col("ic").is_not_null())
        )
        if daily_ic.is_empty():
            return 0.0
        return float(daily_ic["ic"].mean())

    train_ic = compute_score_ic(train_df)
    valid_ic = compute_score_ic(valid_df)
    print(f"  训练集 IC: {train_ic:.4f}")
    print(f"  验证集 IC: {valid_ic:.4f}")

    weights_df = weights_df.with_columns([
        pl.lit(train_ic).alias("train_ic"),
        pl.lit(valid_ic).alias("valid_ic"),
    ])

    return weights_df


def main():
    print("=" * 70)
    print(" 阶段09: RMN Stage 2 组合优化 (LightGBM + IC 线性)")
    print("=" * 70)

    train_path = RANGE_DIR / "range_rmn_features_train.parquet"
    df = pl.read_parquet(str(train_path))
    print(f"加载 train 特征: {len(df)} rows")

    # 过滤小段
    seg_sym_count = df.group_by("seg_id").agg(pl.col("symbol").n_unique().alias("n_sym"))
    valid_segs = seg_sym_count.filter(pl.col("n_sym") >= MIN_SEG_SYMBOLS)["seg_id"].to_list()
    df = df.filter(pl.col("seg_id").is_in(valid_segs))
    df = df.filter(pl.col(f"fwd_ret_{PRIMARY_HORIZON}d").is_not_null())
    print(f"过滤后: {len(df)} rows, 段: {sorted(df['seg_id'].unique().to_list())}")

    # 加载 Stage 1 筛选结果
    screened_path = RANGE_DIR / "range_rmn_screened_events.parquet"
    screened = pl.read_parquet(str(screened_path))
    print(f"Stage 1 筛选结果: {len(screened)} 事件")

    # Path A: LightGBM
    lgb_result = path_a_lightgbm(df)

    # Path B: IC 线性
    ic_weights = path_b_ic_linear(df, screened)

    # 保存 IC 权重
    ic_path = RANGE_DIR / "range_rmn_ic_weights.parquet"
    ic_weights.write_parquet(str(ic_path))
    print(f"\nIC 权重已保存: {ic_path}")

    # 生成报告
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append(" RMN Stage 2 组合优化报告")
    report_lines.append("=" * 100)
    report_lines.append("")

    report_lines.append("1. Path A: LightGBM LambdaRank")
    report_lines.append("-" * 80)
    report_lines.append(f"  特征数: {len(lgb_result['features'])}")
    report_lines.append(f"  最佳迭代: {lgb_result['best_iteration']}")
    report_lines.append(f"  验证集 IC: {lgb_result['valid_ic']:.4f}")
    report_lines.append(f"  训练段: {TRAIN_SEGS}")
    report_lines.append(f"  验证段: {VALID_SEGS}")
    report_lines.append("")
    report_lines.append("  TOP 20 重要特征 (gain):")
    for row in lgb_result["feat_imp"].head(20).iter_rows(named=True):
        report_lines.append(f"    {row['feature']:<25} gain={row['gain']:>10.1f} split={row['split']:>6}")

    report_lines.append("")
    report_lines.append("2. Path B: IC 加权线性聚合")
    report_lines.append("-" * 80)
    report_lines.append(f"  通过 Stage 1 事件数: {len(ic_weights)}")
    report_lines.append(f"  训练集 IC: {ic_weights['train_ic'][0]:.4f}")
    report_lines.append(f"  验证集 IC: {ic_weights['valid_ic'][0]:.4f}")
    report_lines.append("")
    report_lines.append("  事件权重表:")
    report_lines.append(f"    {'event_name':<20} {'family':<22} {'substyle':<18} {'ic':>10} {'raw_w':>10} {'final_w':>10}")
    for row in ic_weights.iter_rows(named=True):
        report_lines.append(
            f"    {row['event_name']:<20} {row['family']:<22} {row['substyle']:<18} "
            f"{row['ic']:>10.4f} {row['raw_weight']:>10.4f} {row['final_weight']:>10.4f}"
        )

    report_lines.append("")
    report_lines.append("3. 对比")
    report_lines.append("-" * 60)
    report_lines.append(f"  LightGBM 验证 IC: {lgb_result['valid_ic']:.4f}")
    report_lines.append(f"  IC 线性  验证 IC: {ic_weights['valid_ic'][0]:.4f}")
    winner = "LightGBM" if lgb_result["valid_ic"] > ic_weights["valid_ic"][0] else "IC 线性"
    report_lines.append(f"  训练段优势: {winner}")

    report_path = RANGE_DIR / "range_rmn_optimize_report.txt"
    with open(str(report_path), "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n报告已保存: {report_path}")

    print("\n" + "=" * 70)
    print(" 阶段09完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
