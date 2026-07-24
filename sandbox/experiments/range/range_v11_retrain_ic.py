"""Range V1.1 IC 重训练脚本

用新 RegimeDetector 重新识别 range 段, 重新计算技术事件和结构事件的 IC 矩阵.

核心改进:
1. 用新 RegimeDetector (range 为默认分类, ~78% 天数) 重新识别震荡段
2. 用标准截面 IC (0/1 事件标记 × 收益排名 Spearman 相关) 重新计算 IC
3. 段从 14 段 (323天) 扩大到 52 段 (2068天), 覆盖更多市场环境

工作流程:
1. 用新 RegimeDetector 识别 range 段 (52段)
2. 保存新 range_segments.parquet
3. 对每个段:
   a. 加载 CS + OHLCV 数据 (带 warmup + 段后 15 天, 用于前向收益)
   b. 计算结构特征 + 轨迹特征
   c. 计算前向收益 (fwd_ret_2d/3d/4d/5d)
   d. 生成技术事件 + 结构事件 (只在段内日期)
   e. 用高效公式批量计算标准截面 IC
4. 生成新 IC 矩阵
5. 保存为 range_rmn2_multi_ic_matrix_v2.parquet 和 range_rmn2_struct_ic_matrix.parquet

IC 计算公式 (标准截面 Spearman IC, 向量化批量计算):
  对于 0/1 事件标记 X 和收益排名 rank(Y):
  Spearman(X, Y) = Pearson(rank(X), rank(Y))
  由于 rank(X) 只有两个值 (0 和 1), 可推导出:
  IC = sqrt(n1/n0) * (mean_rank_triggered - mean_rank_all) / std_rank_all
  其中 n1=触发数, n0=未触发数, mean_rank_all=(n+1)/2, std_rank_all=sqrt((n^2-1)/12)

  这只需 1 次 join + 几次 group_by 即可批量计算所有事件的 IC.

用法:
   python3 sandbox/experiments/range/range_v11_retrain_ic.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

# 导入 range_v11_species.py 的函数 (复用事件生成逻辑)
from sandbox.experiments.range_v11_species import (
    load_cs_and_ohlcv,
    compute_structural_features,
    compute_trajectory_features,
    generate_tech_events,
    generate_struct_events,
    FUSION_WEIGHTS,
    WARMUP_DAYS,
)
from sandbox.experiments.regime_detector import RegimeDetector

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

# 段识别参数
MAX_GAP_DAYS = 3
MIN_DAYS = 15
OOS_CUTOFF = date(2024, 1, 1)
FWD_DAYS = 15  # 段后加载天数 (用于前向收益计算)

# IC 计算参数
IC_PERIODS = [2, 3, 4, 5]
MIN_SAMPLE_COUNT = 30   # 每天最少样本数
MIN_ACTIVE_PER_DAY = 5  # 每天最少触发数
MIN_VALID_DAYS = 10     # 每段最少有效天数


def identify_range_segments():
    """用新 RegimeDetector 识别 range 段

    Returns:
        list of dict: [{seg_id, start, end, split, dates}, ...]
    """
    start = date(2014, 1, 1)
    end = date(2026, 7, 7)
    all_dates = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            all_dates.append(d)
        d += timedelta(days=1)

    regime_map = RegimeDetector.classify_batch(all_dates)
    range_dates = sorted([d for d in all_dates if regime_map[d] == "range"])

    if not range_dates:
        return []

    # 按连续天数分组 (gap <= MAX_GAP_DAYS)
    segments = []
    current = [range_dates[0]]
    for i in range(1, len(range_dates)):
        gap = (range_dates[i] - range_dates[i - 1]).days
        if gap <= MAX_GAP_DAYS:
            current.append(range_dates[i])
        else:
            segments.append(current)
            current = [range_dates[i]]
    segments.append(current)

    # 过滤 >= MIN_DAYS
    filtered = [s for s in segments if len(s) >= MIN_DAYS]

    # 构建段定义
    seg_defs = []
    for seg in filtered:
        split = "train" if seg[0] < OOS_CUTOFF else "oos"
        seg_id = f"range_{seg[0].strftime('%Y%m')}"
        seg_defs.append({
            "seg_id": seg_id,
            "start": seg[0],
            "end": seg[-1],
            "split": split,
            "dates": set(seg),
        })

    return seg_defs


def save_segments(seg_defs):
    """保存段定义到 range_segments.parquet"""
    rows = []
    for seg in seg_defs:
        rows.append({
            "seg_id": seg["seg_id"],
            "start": str(seg["start"]),
            "end": str(seg["end"]),
            "n_days": len(seg["dates"]),
            "split": seg["split"],
            "hs300_ret": 0.0,
            "csi1000_ret": 0.0,
            "validated": "N/A",
        })
    df = pl.DataFrame(rows)
    df.write_parquet(str(RANGE_DIR / "range_segments.parquet"))
    n_train = df.filter(pl.col("split") == "train").height
    n_oos = df.filter(pl.col("split") == "oos").height
    print(f"  段定义已保存: {RANGE_DIR / 'range_segments.parquet'}")
    print(f"  总段数: {len(df)} (train: {n_train}, oos: {n_oos})")
    print(f"  总天数: {df['n_days'].sum()}")


def compute_fwd_returns(df):
    """计算前向收益 fwd_ret_{n}d (基于 close 价格)

    数据按 (symbol, date) 排序, 只含交易日, 所以 shift(-n) 是 n 个交易日后的收益.
    """
    df = df.sort(["symbol", "date"])
    exprs = []
    for n in IC_PERIODS:
        exprs.append(
            ((pl.col("close").shift(-n) - pl.col("close")) / pl.col("close"))
            .cast(pl.Float32)
            .alias(f"fwd_ret_{n}d")
        )
    return df.with_columns(exprs)


def compute_batch_ic(full_df, events, seg_id):
    """批量计算事件 IC (向量化, 无需逐事件循环)

    用高效公式: IC = sqrt(n1/n0) * (mean_rank_triggered - mean_rank_all) / std_rank_all

    对每个周期 n:
      1. 全量数据按日期分组, 计算 rank(fwd_ret) 和日期统计量
      2. 事件触发表 join 全量数据 → 按 (date, event_name) 分组, 计算触发组统计量
      3. 计算 IC_daily, 过滤后取均值

    Returns:
        DataFrame [event_name, seg_id, ic_t2, ic_t3, ic_t4, ic_t5]
    """
    ic_results = {}

    for n in IC_PERIODS:
        ret_col = f"fwd_ret_{n}d"

        # 全量数据: date, code, fwd_ret
        full = full_df.select(["date", "symbol", ret_col]).rename({"symbol": "code"})
        full = full.filter(pl.col(ret_col).is_not_null())

        if full.is_empty():
            continue

        # 按日期分组, 计算收益排名
        full = full.with_columns(
            pl.col(ret_col).rank(method="ordinal").over("date").alias("_rank")
        )

        # 日期统计量: n_total, mean_rank, std_rank
        # rank 的标准差 = sqrt((n^2 - 1) / 12) (1~n 排列的标准差)
        day_stats = full.group_by("date").agg([
            pl.len().alias("n_total"),
            pl.col("_rank").mean().alias("mean_rank"),
        ]).with_columns(
            ((pl.col("n_total") ** 2 - 1) / 12).sqrt().alias("std_rank")
        )

        # 事件触发表 join 全量数据
        ev = events.select(["date", "code", "event_name"]).unique()
        joined = ev.join(full, on=["date", "code"], how="inner")

        if joined.is_empty():
            continue

        # 按 (date, event_name) 分组, 计算触发组统计量
        ev_stats = joined.group_by(["date", "event_name"]).agg([
            pl.len().alias("n_triggered"),
            pl.col("_rank").mean().alias("mean_rank_triggered"),
        ])

        # join 日期统计量
        ev_stats = ev_stats.join(day_stats, on="date", how="inner")

        # 计算 IC_daily
        # IC = sqrt(n1/n0) * (mean_rank_triggered - mean_rank) / std_rank
        ev_stats = ev_stats.with_columns(
            (pl.col("n_total") - pl.col("n_triggered")).alias("n_not_triggered")
        ).with_columns(
            (
                (pl.col("n_triggered") / pl.col("n_not_triggered")).sqrt()
                * (pl.col("mean_rank_triggered") - pl.col("mean_rank"))
                / pl.col("std_rank")
            ).alias("ic_daily")
        )

        # 过滤: n_total >= 30, n_triggered >= 5, ic_daily 有效
        ev_stats = ev_stats.filter(
            (pl.col("n_total") >= MIN_SAMPLE_COUNT)
            & (pl.col("n_triggered") >= MIN_ACTIVE_PER_DAY)
            & pl.col("ic_daily").is_not_null()
            & pl.col("ic_daily").is_finite()
        )

        # 按事件分组, 计算均值 IC
        ic_result = ev_stats.group_by("event_name").agg([
            pl.col("ic_daily").mean().alias(f"ic_t{n}"),
            pl.len().alias(f"_n_days_t{n}"),
        ]).filter(pl.col(f"_n_days_t{n}") >= MIN_VALID_DAYS)

        ic_results[n] = ic_result

    if not ic_results:
        return pl.DataFrame()

    # 合并 4 个周期的 IC (用 left join 避免外连接的 _right 列冲突)
    all_event_names = set()
    for n in IC_PERIODS:
        if n in ic_results:
            all_event_names.update(ic_results[n]["event_name"].to_list())

    if not all_event_names:
        return pl.DataFrame()

    merged = pl.DataFrame({"event_name": sorted(all_event_names)})

    for n in IC_PERIODS:
        col = f"ic_t{n}"
        if n not in ic_results:
            merged = merged.with_columns(pl.lit(0.0).alias(col))
        else:
            df_n = ic_results[n]
            drop_cols = [c for c in df_n.columns if c.startswith("_n_days")]
            df_n = df_n.drop(drop_cols) if drop_cols else df_n
            merged = merged.join(df_n, on="event_name", how="left")
            merged = merged.with_columns(pl.col(col).fill_null(0.0))

    # 添加 seg_id
    merged = merged.with_columns(pl.lit(seg_id).alias("seg_id"))

    # 选择输出列
    return merged.select(["event_name", "seg_id", "ic_t2", "ic_t3", "ic_t4", "ic_t5"])


def compute_segment_ic(seg):
    """对单个段计算 IC

    Returns:
        (tech_ic, struct_ic): 技术事件 IC 和结构事件 IC 的 DataFrame
    """
    seg_id = seg["seg_id"]
    seg_start = seg["start"]
    seg_end = seg["end"]
    seg_dates = seg["dates"]

    # 加载数据 (带 warmup + 段后 15 天, 用于前向收益)
    load_start = seg_start
    load_end = seg_end + timedelta(days=FWD_DAYS)

    df = load_cs_and_ohlcv(load_start, load_end, WARMUP_DAYS)
    if df.is_empty():
        print(f"    {seg_id}: 无数据, 跳过")
        return None, None

    # 计算特征
    df = compute_structural_features(df)
    df = compute_trajectory_features(df)

    # 计算前向收益
    df = compute_fwd_returns(df)

    # 生成事件 (全量)
    tech_events = generate_tech_events(df)
    struct_events = generate_struct_events(df)

    # 过滤到段内日期
    seg_date_list = list(seg_dates)
    if not tech_events.is_empty():
        tech_events = tech_events.filter(pl.col("date").is_in(seg_date_list))
    if not struct_events.is_empty():
        struct_events = struct_events.filter(pl.col("date").is_in(seg_date_list))

    # 计算 IC
    tech_ic = pl.DataFrame()
    struct_ic = pl.DataFrame()

    if not tech_events.is_empty():
        tech_ic = compute_batch_ic(df, tech_events, seg_id)
    if not struct_events.is_empty():
        struct_ic = compute_batch_ic(df, struct_events, seg_id)

    # 释放内存
    del df, tech_events, struct_events
    gc.collect()

    return tech_ic, struct_ic


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" Range V1.1 IC 重训练")
    print(f"{'='*70}")

    # 1. 识别 range 段
    print(f"\n[1/4] 用新 RegimeDetector 识别 range 段...")
    seg_defs = identify_range_segments()
    n_train = sum(1 for s in seg_defs if s["split"] == "train")
    n_oos = sum(1 for s in seg_defs if s["split"] == "oos")
    total_days = sum(len(s["dates"]) for s in seg_defs)
    print(f"  识别 {len(seg_defs)} 段 (train: {n_train}, oos: {n_oos})")
    print(f"  总天数: {total_days}")

    # 2. 保存段定义
    print(f"\n[2/4] 保存段定义...")
    save_segments(seg_defs)

    # 3. 按段计算 IC
    print(f"\n[3/4] 按段计算 IC...")
    all_tech_ic = []
    all_struct_ic = []

    for i, seg in enumerate(seg_defs):
        seg_id = seg["seg_id"]
        n_days = len(seg["dates"])
        print(f"\n  [{i+1}/{len(seg_defs)}] {seg_id} ({seg['start']} ~ {seg['end']}, {n_days}天, {seg['split']})")

        t_seg = time.time()
        tech_ic, struct_ic = compute_segment_ic(seg)

        if tech_ic is not None and not tech_ic.is_empty():
            all_tech_ic.append(tech_ic)
            print(f"    技术事件 IC: {len(tech_ic)} 事件")
        if struct_ic is not None and not struct_ic.is_empty():
            all_struct_ic.append(struct_ic)
            print(f"    结构事件 IC: {len(struct_ic)} 事件")

        elapsed = time.time() - t_seg
        print(f"    耗时: {elapsed:.1f}s")

    # 4. 保存 IC 矩阵
    print(f"\n[4/4] 保存 IC 矩阵...")

    if all_tech_ic:
        tech_ic_df = pl.concat(all_tech_ic, how="diagonal_relaxed")
        tech_path = RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"
        tech_ic_df.write_parquet(str(tech_path))
        print(f"  技术事件 IC: {len(tech_ic_df)} 行, {tech_ic_df['seg_id'].n_unique()} 段")
        print(f"  保存至: {tech_path}")

    if all_struct_ic:
        struct_ic_df = pl.concat(all_struct_ic, how="diagonal_relaxed")
        struct_path = RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"
        struct_ic_df.write_parquet(str(struct_path))
        print(f"  结构事件 IC: {len(struct_ic_df)} 行, {struct_ic_df['seg_id'].n_unique()} 段")
        print(f"  保存至: {struct_path}")

    # 验证: 检查 build_production_ic 能否正常工作
    print(f"\n[验证] 测试 build_production_ic...")
    try:
        from sandbox.experiments.range_v11_species import build_production_ic
        prod_ic = build_production_ic()
        print(f"  生产 IC: {len(prod_ic)} 事件")
        # 统计 IC 分布
        ic_vals = list(prod_ic.values())
        ic_arr = np.array([v for v in ic_vals if v != 0])
        if len(ic_arr) > 0:
            print(f"  IC 分布: mean={ic_arr.mean():.4f}, std={ic_arr.std():.4f}, "
                  f"min={ic_arr.min():.4f}, max={ic_arr.max():.4f}")
            print(f"  正 IC: {(ic_arr > 0).sum()} ({(ic_arr > 0).mean()*100:.1f}%), "
                  f"负 IC: {(ic_arr < 0).sum()} ({(ic_arr < 0).mean()*100:.1f}%)")
    except Exception as e:
        print(f"  ✗ build_production_ic 失败: {e}")

    print(f"\n{'='*70}")
    print(f" 重训练完成! 总耗时: {time.time() - t0:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
