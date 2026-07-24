"""
v2 提前预测可行性诊断
=====================

核心问题: v2 在 D 日选中的 top20 股票, 在 D-1/D-2/D-3 日的 Hunter rank 是多少?
- 如果 D-3 时 rank 已经在 top20, 说明 v2 没有提前空间
- 如果 D-3 时 rank 在 top100-500, 说明有 3 天的提前空间
- 如果 D-3 时 rank 在 top500+, 说明有很大提前空间

通过此分析可以确定:
1. 真正的"提前预测"理论上限 (有多少 v2 top20 股票是从 top100+ 升上来的)
2. 哪些信号能识别这些"rising stars"
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from datetime import date as date_type, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_PATH = PROJECT_ROOT / "storage" / "cs" / "daily"
V2_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"

# Hunter 因子权重 (与 v2 完全相同)
HUNTER_WEIGHTS = {
    "ub": 2.5, "bb": 2.0, "band_width": 1.0,
    "dif": 0.5, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 2.5, "cci": 3.0, "adx": 1.0,
}


def compute_hunter_rank(cs_day: pl.DataFrame) -> pl.DataFrame:
    """计算单日 Hunter 排名, 返回 [symbol, hunter_rank] (0-1, 1=最强)"""
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_day.columns}
    if not avail:
        return pl.DataFrame()
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
        else:
            rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    return cs_day.select([
        pl.col("symbol"),
        (pl.sum_horizontal(rank_exprs) / sum(w_list)).alias("hunter_rank"),
    ])


def load_cs_window(target_date: date_type, lookback_days: int = 5) -> pl.DataFrame:
    """加载 target_date 前 lookback_days 天到 target_date 的 CS 数据"""
    start = target_date - timedelta(days=lookback_days * 2 + 5)  # 多加载以覆盖周末
    dfs = []
    for f in sorted(CS_DAILY_PATH.glob("**/data.parquet")):
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
            if p.startswith("month="):
                month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        if date_type(year_val, month_val, 1) < date_type(start.year, start.month, 1):
            continue
        try:
            dfs.append(pl.read_parquet(str(f)))
        except Exception:
            pass
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    return df.filter((pl.col("date") >= start) & (pl.col("date") <= target_date))


def load_v2_top20(target_date: date_type) -> set:
    """加载 v2 在 target_date 的 top20 股票"""
    dk = target_date.strftime("%Y%m%d")
    top20_path = V2_DIR / dk / "top20.parquet"
    if not top20_path.exists():
        return set()
    try:
        df = pl.read_parquet(str(top20_path), columns=["symbol"])
        return set(df["symbol"].to_list()[:20])
    except Exception:
        return set()


def main():
    print("=" * 80)
    print("v2 提前预测可行性诊断")
    print("=" * 80)

    # 取 2025-01 ~ 2026-06 的样本 (近 1.5 年, 数据稳定)
    # 每周采样一次以减少计算量
    sample_dates = []
    cs_files_dates = set()
    for f in sorted(CS_DAILY_PATH.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            for d in df["date"].unique().to_list():
                cs_files_dates.add(d)
        except Exception:
            pass

    all_dates = sorted([d for d in cs_files_dates if isinstance(d, date_type) or hasattr(d, 'year')])
    # 转换为 date_type
    all_dates = [d if isinstance(d, date_type) else date_type(d.year, d.month, d.day) for d in all_dates]
    all_dates = sorted(set(all_dates))

    # 取 2025-01-01 ~ 2026-06-26 的日期, 每隔 3 天采样
    sample_range = [d for d in all_dates if date_type(2025, 1, 1) <= d <= date_type(2026, 6, 26)]
    sample_dates = sample_range[::3]  # 每 3 个交易日采样一次
    print(f"\n样本: {len(sample_dates)} 天 (2025-01-01 ~ 2026-06-26, 每3天采样)")

    # 统计: v2 top20 股票在 D-1/D-2/D-3 的 hunter_rank 分布
    rank_buckets = {
        "top20": 0,        # rank <= 20 (已经在 top20)
        "top21-50": 0,     # 接近 top20
        "top51-100": 0,    # 中段
        "top101-300": 0,   # 中后段
        "top301-500": 0,   # 后段
        "top500+": 0,      # 边缘
        "missing": 0,      # 当日不在 CS 数据中 (新股/停牌)
    }

    bucket_by_lag = {1: defaultdict(int), 2: defaultdict(int), 3: defaultdict(int)}
    total_v2_stocks = 0

    for i, d in enumerate(sample_dates):
        if i + 3 >= len(all_dates):
            break

        # 找 d 在 all_dates 中的位置
        try:
            d_idx = all_dates.index(d)
        except ValueError:
            continue

        # 取 D-1, D-2, D-3 的日期
        past_dates = {}
        for lag in [1, 2, 3]:
            if d_idx - lag >= 0:
                past_dates[lag] = all_dates[d_idx - lag]

        if not past_dates:
            continue

        # 加载 v2 top20
        v2_top20 = load_v2_top20(d)
        if not v2_top20:
            continue

        # 加载历史 CS 数据并计算各 lag 的 hunter rank
        # 找最早需要的日期
        earliest = min(past_dates.values())
        cs_window = load_cs_window(d, lookback_days=5)
        if cs_window.is_empty():
            continue

        # 计算每个 lag 的 hunter rank
        lag_ranks = {}
        for lag, lag_d in past_dates.items():
            cs_lag = cs_window.filter(pl.col("date") == lag_d)
            if cs_lag.is_empty():
                continue
            lag_ranks[lag] = compute_hunter_rank(cs_lag)

        if not lag_ranks:
            continue

        # 对每个 v2 top20 股票, 查询其 D-lag 的 hunter rank
        for sym in v2_top20:
            total_v2_stocks += 1
            for lag, ranks_df in lag_ranks.items():
                row = ranks_df.filter(pl.col("symbol") == sym)
                if row.is_empty():
                    bucket_by_lag[lag]["missing"] += 1
                    continue
                rank_val = row["hunter_rank"][0]
                # 转换为排名 (rank_val 是 0-1, 1=最强, 我们要计算实际排名)
                # 通过比较 rank_val 在当日的位置
                n_total = ranks_df.height
                # rank 1 = 最强 (rank_val 最高)
                n_better = ranks_df.filter(pl.col("hunter_rank") > rank_val).height
                actual_rank = n_better + 1

                if actual_rank <= 20:
                    bucket_by_lag[lag]["top20"] += 1
                elif actual_rank <= 50:
                    bucket_by_lag[lag]["top21-50"] += 1
                elif actual_rank <= 100:
                    bucket_by_lag[lag]["top51-100"] += 1
                elif actual_rank <= 300:
                    bucket_by_lag[lag]["top101-300"] += 1
                elif actual_rank <= 500:
                    bucket_by_lag[lag]["top301-500"] += 1
                else:
                    bucket_by_lag[lag]["top500+"] += 1

        if (i + 1) % 50 == 0:
            print(f"  处理进度: {i+1}/{len(sample_dates)} 天")

    # 输出结果
    print("\n" + "=" * 80)
    print("结果: v2 top20 股票在 D-N 日的 Hunter rank 分布")
    print("=" * 80)

    for lag in [1, 2, 3]:
        b = bucket_by_lag[lag]
        total = sum(b.values())
        print(f"\n  D-{lag} (即 v2 选中前 {lag} 个交易日):")
        print(f"    {'区间':<15} {'数量':<10} {'占比%':<10}")
        print(f"    {'─'*15} {'─'*10} {'─'*10}")
        for bucket in ["top20", "top21-50", "top51-100", "top101-300", "top301-500", "top500+", "missing"]:
            n = b[bucket]
            pct = n / total * 100 if total > 0 else 0
            print(f"    {bucket:<15} {n:<10} {pct:<10.1f}")

        # 提前预测空间 = top21-500 的占比 (即不在 top20 但有上升潜力)
        lead_potential = b["top21-50"] + b["top51-100"] + b["top101-300"] + b["top301-500"] + b["top500+"]
        lead_pct = lead_potential / total * 100 if total > 0 else 0
        print(f"    → 提前预测空间 (top21+): {lead_potential}/{total} = {lead_pct:.1f}%")


if __name__ == "__main__":
    main()
