"""阶段35: Path B — RMN2 震荡物种 ML增强 (LightGBM事件交互挖掘)

目标:
  在Path A基础上, 用LightGBM挖掘100事件的非线性交互
  对比Path A基线 (+0.339% OOS T+3)

设计:
  特征矩阵 (103维):
    - 100个事件trigger (0/1) — 原始事件信号
    - alpha_score — Path A的walkforward IC加权分数 (线性组合)
    - n_events — 事件密度
    - cs_rank_alpha — alpha_score日内截面排名

  目标: fwd_ret_3d (T+3前向收益)

  Walkforward:
    训练: train段 (range_201710 ~ range_202211, 8段)
    预测: OOS段 (range_202302 ~ range_202510, 4段)
    注: alpha_score使用walkforward IC (与Path A一致, 公平对比)

  模型: LightGBM regression
    - objective: rmse
    - num_leaves: 31, max_depth: 6
    - learning_rate: 0.05, n_estimators: 200
    - min_child_samples: 100 (防过拟合)
    - subsample: 0.8, colsample_bytree: 0.8

  选股: 预测fwd_ret_3d → 日内排名 → TOP-20

  对比:
    Path A (t3dom + log boost): +0.339% OOS T+3
    Path B (LightGBM):          ?
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

# 导入Path A核心函数
sys.path.insert(0, str(RANGE_DIR))
from importlib import import_module
spec = import_module("34_rmn2_species_path_a")

load_segments = spec.load_segments
load_close_matrix = spec.load_close_matrix
load_screened_events = spec.load_screened_events
load_events_for_segment = spec.load_events_for_segment
build_ic_lookup = spec.build_ic_lookup
build_walkforward_ic_t3dom = spec.build_walkforward_ic_t3dom
compute_alpha = spec.compute_alpha
select_top_n = spec.select_top_n
precompute_close_idx = spec.precompute_close_idx
compute_profits_fast = spec.compute_profits_fast
stats_for = spec.stats_for
fmt_pct = spec.fmt_pct

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
}


# ============== 特征工程 ==============

def load_features_with_fwd() -> pl.DataFrame:
    """加载 features parquet (train+oos), 含 fwd_ret_2d/3d/4d/5d"""
    train = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_train.parquet"))
    oos = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_oos.parquet"))
    feats = pl.concat([train, oos], how="diagonal_relaxed")
    return feats.select(["symbol", "date", "fwd_ret_3d"])


def build_event_trigger_wide(events: pl.DataFrame, event_names: list) -> pl.DataFrame:
    """将事件长表转为宽表: (date, code) × 100 event columns (0/1)

    每个事件名变成一列, 触发=1, 未触发=0
    """
    if events.is_empty():
        return pl.DataFrame()

    # 添加trigger标记
    ev_with_flag = events.with_columns(pl.lit(1).cast(pl.Int8).alias("_trigger"))

    # pivot: 长表 → 宽表
    wide = ev_with_flag.pivot(
        on="event_name",
        index=["date", "code"],
        values="_trigger",
        aggregate_function="first",
    )

    # 填充null为0 (未触发)
    for ev_name in event_names:
        if ev_name in wide.columns:
            wide = wide.with_columns(pl.col(ev_name).fill_null(0).cast(pl.Int8))

    return wide


def compute_cs_rank_alpha(alpha_df: pl.DataFrame) -> pl.DataFrame:
    """计算alpha_score的日内截面排名 (归一化到0-1)"""
    if alpha_df.is_empty():
        return alpha_df
    return alpha_df.with_columns(
        (pl.col("alpha_score").rank().over("date") / pl.len().over("date")).alias("cs_rank_alpha")
    )


def build_feature_matrix(seg, events, event_names, walkforward_ic,
                          close_df, feats_df, lam=1.0, min_n=3):
    """构建单段特征矩阵

    返回: (date, symbol) × [100 events + alpha_score + n_events + cs_rank_alpha + fwd_ret_3d]
    """
    seg_id = seg["seg_id"]

    # 全universe
    all_pairs = close_df.filter(
        (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
    ).select(["date", "symbol"]).unique()

    # 事件trigger宽表
    ev_wide = build_event_trigger_wide(events, event_names)
    if ev_wide.is_empty():
        # 无事件, 全0
        for ev_name in event_names:
            all_pairs = all_pairs.with_columns(pl.lit(0).cast(pl.Int8).alias(ev_name))
        all_pairs = all_pairs.with_columns([
            pl.lit(0.0).cast(pl.Float64).alias("alpha_score"),
            pl.lit(0).cast(pl.Int32).alias("n_events"),
            pl.lit(0.0).cast(pl.Float64).alias("cs_rank_alpha"),
        ])
    else:
        # join到全universe
        all_pairs = all_pairs.rename({"symbol": "code"})
        all_pairs = all_pairs.join(ev_wide, on=["date", "code"], how="left")
        # 填充未触发的event为0
        for ev_name in event_names:
            if ev_name in all_pairs.columns:
                all_pairs = all_pairs.with_columns(pl.col(ev_name).fill_null(0).cast(pl.Int8))
        all_pairs = all_pairs.rename({"code": "symbol"})

        # 计算alpha_score (Path A walkforward IC)
        ic_map = walkforward_ic.get(seg_id, {})
        alpha = compute_alpha(events, event_names, ic_map, min_n=min_n, lam=lam)
        if not alpha.is_empty():
            alpha = alpha.rename({"code": "symbol"})
            alpha = compute_cs_rank_alpha(alpha)
            all_pairs = all_pairs.join(
                alpha.select(["date", "symbol", "alpha_score", "n_events", "cs_rank_alpha"]),
                on=["date", "symbol"], how="left",
            ).with_columns([
                pl.col("alpha_score").fill_null(0.0),
                pl.col("n_events").fill_null(0),
                pl.col("cs_rank_alpha").fill_null(0.0),
            ])
        else:
            all_pairs = all_pairs.with_columns([
                pl.lit(0.0).cast(pl.Float64).alias("alpha_score"),
                pl.lit(0).cast(pl.Int32).alias("n_events"),
                pl.lit(0.0).cast(pl.Float64).alias("cs_rank_alpha"),
            ])

    # join target
    all_pairs = all_pairs.join(
        feats_df.select(["symbol", "date", "fwd_ret_3d"]),
        on=["symbol", "date"], how="left",
    )

    return all_pairs


# ============== LightGBM 训练 ==============

def train_lgb(train_df: pl.DataFrame, feature_cols: list, target_col: str = "fwd_ret_3d"):
    """训练LightGBM回归模型"""
    valid = train_df.filter(pl.col(target_col).is_not_null())
    if valid.is_empty():
        return None

    X = valid.select(feature_cols).to_numpy()
    y = valid[target_col].to_numpy()

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X, y)

    return model


def predict_lgb(model, df: pl.DataFrame, feature_cols: list) -> pl.DataFrame:
    """用模型预测, 返回带pred的DataFrame"""
    if model is None or df.is_empty():
        return df.with_columns(pl.lit(0.0).alias("pred"))
    X = df.select(feature_cols).to_numpy()
    pred = model.predict(X)
    return df.with_columns(pl.Series("pred", pred))


def select_top20_from_pred(pred_df: pl.DataFrame, top_n: int = 20) -> pl.DataFrame:
    """从预测分数选TOP-20"""
    if pred_df.is_empty():
        return pl.DataFrame()
    return (
        pred_df
        .sort(["date", "pred", "symbol"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .with_columns(pl.int_range(1, pl.len() + 1).over("date").alias("rank"))
        .select(["date", "symbol", "rank", "pred"])
    )


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段35: Path B — RMN2 震荡物种 ML增强 (LightGBM)")
    print("=" * 70)

    # 加载数据
    print("\n[1] 加载数据...")
    segs = load_segments()
    close_df = load_close_matrix()
    event_names = load_screened_events()
    feats_df = load_features_with_fwd()
    ic_matrix_v2 = pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))
    print(f"  事件数: {len(event_names)}, 段数: {len(segs)}")
    print(f"  close: {close_df.height:,}, features: {feats_df.height:,}")

    # 构建walkforward IC
    print("\n[2] 构建walkforward IC (t3dom)...")
    ic_lookup = build_ic_lookup(ic_matrix_v2)
    walkforward_ic = build_walkforward_ic_t3dom(segs, ic_lookup, event_names)
    print(f"  {len(walkforward_ic)} 段")

    # 构建特征矩阵
    print("\n[3] 构建特征矩阵...")
    feature_cols = event_names + ["alpha_score", "n_events", "cs_rank_alpha"]
    train_dfs = []
    oos_dfs = {}

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        if seg_id in ["range_201402", "range_201406"]:
            # 2014段无IC, 跳过
            continue

        events = load_events_for_segment(seg_id, split)
        if events.is_empty():
            print(f"  {seg_id}: 无事件, 跳过")
            continue

        fm = build_feature_matrix(seg, events, event_names, walkforward_ic,
                                   close_df, feats_df)
        valid_count = fm.filter(pl.col("fwd_ret_3d").is_not_null()).height
        print(f"  {seg_id}: {fm.height:,} rows, {valid_count:,} valid target")

        if split == "train":
            train_dfs.append(fm)
        else:
            oos_dfs[seg_id] = fm

        del events, fm
        gc.collect()

    train_df = pl.concat(train_dfs, how="diagonal_relaxed")
    train_valid = train_df.filter(pl.col("fwd_ret_3d").is_not_null())
    print(f"\n  训练集: {train_valid.height:,} rows × {len(feature_cols)} features")

    # 训练LightGBM
    print("\n[4] 训练LightGBM...")
    model = train_lgb(train_df, feature_cols, "fwd_ret_3d")
    if model is None:
        print("  训练失败!")
        return

    # 特征重要性
    importance = pl.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort("importance", descending=True)
    print("\n  特征重要性 TOP-15:")
    for row in importance.head(15).iter_rows(named=True):
        print(f"    {row['feature']:<40} {row['importance']:>8}")

    # 保存模型
    model_path = RANGE_DIR / "rmn2_species_path_b_lgb_model.txt"
    model.booster_.save_model(str(model_path))
    print(f"\n  模型保存: {model_path}")

    # 预测OOS
    print("\n[5] 预测OOS段...")
    oos_top20s = {}
    for seg in segs:
        if seg["split"] != "oos":
            continue
        seg_id = seg["seg_id"]
        fm = oos_dfs.get(seg_id)
        if fm is None:
            continue

        pred_df = predict_lgb(model, fm, feature_cols)
        top20 = select_top20_from_pred(pred_df, TOP_N)
        oos_top20s[seg_id] = top20
        if not top20.is_empty():
            top20.write_parquet(str(RANGE_DIR / f"rmn2_species_path_b_top20_{seg_id}.parquet"))
        print(f"  {seg_id}: {len(top20)} rows")

    # 回测
    print("\n[6] 回测Path B...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)

    results_b = {}
    for seg in segs:
        if seg["split"] != "oos":
            continue
        seg_id = seg["seg_id"]
        top20 = oos_top20s.get(seg_id, pl.DataFrame())
        if top20.is_empty():
            results_b[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS}
            continue
        profits = compute_profits_fast(top20, close_with_idx, trading_dates, target_maps, close_lookups)
        seg_stats = {}
        for n in HOLD_DAYS:
            seg_stats[n] = stats_for(profits, n)
        results_b[seg_id] = seg_stats
        print(f"  {seg_id}: T+3={fmt_pct(seg_stats[PRIMARY_N]['mean'])} "
              f"win={seg_stats[PRIMARY_N]['win_rate']:.1f}% n={seg_stats[PRIMARY_N]['count']}")

    # 同时加载Path A结果对比
    print("\n[7] 加载Path A结果对比...")
    results_a = {}
    for seg in segs:
        if seg["split"] != "oos":
            continue
        seg_id = seg["seg_id"]
        path_a_top20 = RANGE_DIR / f"rmn2_species_top20_{seg_id}.parquet"
        if not path_a_top20.exists():
            # 用Script 34的v2文件
            path_a_top20 = RANGE_DIR / f"rmn2_log_min_n3_multi_t3dom_v2_top20_{seg_id}.parquet"
        if path_a_top20.exists():
            top20_a = pl.read_parquet(str(path_a_top20))
            if "date" in top20_a.columns and "symbol" in top20_a.columns:
                profits_a = compute_profits_fast(top20_a, close_with_idx, trading_dates, target_maps, close_lookups)
                seg_stats_a = {}
                for n in HOLD_DAYS:
                    seg_stats_a[n] = stats_for(profits_a, n)
                results_a[seg_id] = seg_stats_a
                print(f"  Path A {seg_id}: T+3={fmt_pct(seg_stats_a[PRIMARY_N]['mean'])}")

    # 写报告
    print("\n[8] 写报告...")
    write_report(results_a, results_b, importance, [s for s in segs if s["split"] == "oos"])

    # 汇总
    oos_segs = [s for s in segs if s["split"] == "oos"]
    b_t3 = np.mean([results_b[s["seg_id"]][PRIMARY_N]["mean"] for s in oos_segs])
    b_win = np.mean([results_b[s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
    a_t3 = np.mean([results_a[s["seg_id"]][PRIMARY_N]["mean"] for s in oos_segs]) if results_a else 0.339

    print(f"\n{'='*70}")
    print(f" Path A: OOS T+3 = {fmt_pct(a_t3)}")
    print(f" Path B: OOS T+3 = {fmt_pct(b_t3)}, win = {b_win:.2f}%")
    diff = b_t3 - a_t3
    print(f" 差异: {fmt_pct(diff)} ({'Path B更优' if diff > 0 else 'Path A更优'})")
    print(f"{'='*70}")


def write_report(results_a: dict, results_b: dict, importance: pl.DataFrame, oos_segs: list):
    report_path = RANGE_DIR / "range_rmn2_species_path_b_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN2 震荡物种 — Path B ML增强报告\n")
        fh.write(" LightGBM事件交互挖掘 vs Path A基线\n")
        fh.write("=" * 100 + "\n\n")

        fh.write("=" * 100 + "\n")
        fh.write(" Part A: OOS 段对比 (T+2/T+3/T+4/T+5)\n")
        fh.write("=" * 100 + "\n\n")

        fh.write("-" * 100 + "\n")
        fh.write(" Path A (t3dom + log boost, 无ML)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'seg_id':<20} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'win%':>8} {'count':>8}\n")
        fh.write("-" * 100 + "\n")
        for seg in oos_segs:
            sid = seg["seg_id"]
            if sid not in results_a:
                continue
            s = results_a[sid]
            fh.write(f"{sid:<20} {fmt_pct(s[2]['mean']):>10} {fmt_pct(s[3]['mean']):>10} "
                     f"{fmt_pct(s[4]['mean']):>10} {fmt_pct(s[5]['mean']):>10} "
                     f"{s[3]['win_rate']:>7.2f}% {s[3]['count']:>8}\n")
        a_means = [np.mean([results_a[s["seg_id"]][n]["mean"] for s in oos_segs if s["seg_id"] in results_a]) for n in HOLD_DAYS]
        a_win = np.mean([results_a[s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs if s["seg_id"] in results_a])
        fh.write("-" * 100 + "\n")
        fh.write(f"{'Path A AVG':<20} {fmt_pct(a_means[0]):>10} {fmt_pct(a_means[1]):>10} "
                 f"{fmt_pct(a_means[2]):>10} {fmt_pct(a_means[3]):>10} {a_win:>7.2f}%\n\n")

        fh.write("-" * 100 + "\n")
        fh.write(" Path B (LightGBM, 103 features)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'seg_id':<20} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'win%':>8} {'count':>8}\n")
        fh.write("-" * 100 + "\n")
        for seg in oos_segs:
            sid = seg["seg_id"]
            if sid not in results_b:
                continue
            s = results_b[sid]
            fh.write(f"{sid:<20} {fmt_pct(s[2]['mean']):>10} {fmt_pct(s[3]['mean']):>10} "
                     f"{fmt_pct(s[4]['mean']):>10} {fmt_pct(s[5]['mean']):>10} "
                     f"{s[3]['win_rate']:>7.2f}% {s[3]['count']:>8}\n")
        b_means = [np.mean([results_b[s["seg_id"]][n]["mean"] for s in oos_segs if s["seg_id"] in results_b]) for n in HOLD_DAYS]
        b_win = np.mean([results_b[s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs if s["seg_id"] in results_b])
        fh.write("-" * 100 + "\n")
        fh.write(f"{'Path B AVG':<20} {fmt_pct(b_means[0]):>10} {fmt_pct(b_means[1]):>10} "
                 f"{fmt_pct(b_means[2]):>10} {fmt_pct(b_means[3]):>10} {b_win:>7.2f}%\n\n")

        # 对比
        fh.write("=" * 100 + "\n")
        fh.write(" Part B: 核心对比\n")
        fh.write("=" * 100 + "\n\n")
        fh.write(f"{'':<20} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'win%':>8}\n")
        fh.write("-" * 70 + "\n")
        fh.write(f"{'Path A (无ML)':<20} {fmt_pct(a_means[0]):>10} {fmt_pct(a_means[1]):>10} "
                 f"{fmt_pct(a_means[2]):>10} {fmt_pct(a_means[3]):>10} {a_win:>7.2f}%\n")
        fh.write(f"{'Path B (LightGBM)':<20} {fmt_pct(b_means[0]):>10} {fmt_pct(b_means[1]):>10} "
                 f"{fmt_pct(b_means[2]):>10} {fmt_pct(b_means[3]):>10} {b_win:>7.2f}%\n")
        diff_t3 = b_means[1] - a_means[1]
        fh.write(f"{'差异 (B-A)':<20} {fmt_pct(b_means[0]-a_means[0]):>10} {fmt_pct(diff_t3):>10} "
                 f"{fmt_pct(b_means[2]-a_means[2]):>10} {fmt_pct(b_means[3]-a_means[3]):>10} "
                 f"{b_win-a_win:>7.2f}%\n\n")

        # 特征重要性
        fh.write("=" * 100 + "\n")
        fh.write(" Part C: LightGBM 特征重要性 TOP-20\n")
        fh.write("=" * 100 + "\n\n")
        fh.write(f"{'rank':<6} {'feature':<40} {'importance':>10}\n")
        fh.write("-" * 60 + "\n")
        for i, row in enumerate(importance.head(20).iter_rows(named=True), 1):
            fh.write(f"{i:<6} {row['feature']:<40} {row['importance']:>10}\n")
        fh.write("\n")

        # 结论
        fh.write("=" * 100 + "\n")
        fh.write(" Part D: 结论\n")
        fh.write("=" * 100 + "\n\n")
        winner = "Path B" if diff_t3 > 0 else "Path A"
        fh.write(f"  Path A OOS T+3: {fmt_pct(a_means[1])}\n")
        fh.write(f"  Path B OOS T+3: {fmt_pct(b_means[1])}\n")
        fh.write(f"  差异: {fmt_pct(diff_t3)} → {winner} 更优\n\n")

        if diff_t3 > 0:
            fh.write(f"  ✓ ML增强有效! LightGBM挖掘到了事件间的非线性交互\n")
            fh.write(f"  → Path B ({fmt_pct(b_means[1])}) 成为新的生产最优\n")
        else:
            fh.write(f"  ✗ ML增强未改善. 可能原因:\n")
            fh.write(f"    1. 100事件的线性组合(soft scoring)已充分挖掘信号\n")
            fh.write(f"    2. 事件间非线性交互较弱或过拟合\n")
            fh.write(f"    3. 特征工程可进一步改进 (如事件pair features, 因子值)\n")
            fh.write(f"  → Path A ({fmt_pct(a_means[1])}) 仍是生产最优\n")

    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
