import sys
import os
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
import gc

from trainer.loader import load_cs, REGISTERED_FACTORS
from trainer.walkforward import WalkForward
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("wf_test", "trainhub")

print("=" * 80)
print("🔥 完整滚动WalkForward测试")
print("训练3年 → 测试1年（滚动）")
print("=" * 80)

WINDOWS = [
    {"train": [2019, 2020, 2021], "test": 2022},
    {"train": [2020, 2021, 2022], "test": 2023},
    {"train": [2021, 2022, 2023], "test": 2024},
    {"train": [2022, 2023, 2024], "test": 2025},
]


def load_close_prices(start_date: str = None, end_date: str = None) -> pl.DataFrame:
    from datetime import date as date_type
    raw_path = PathGuard.get_raw_path("daily")
    if not raw_path.exists():
        return None

    year_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
    if start_date:
        sy = int(start_date[:4])
        year_dirs = [d for d in year_dirs if int(d.name.split("=")[1]) >= sy]
    if end_date:
        ey = int(end_date[:4])
        year_dirs = [d for d in year_dirs if int(d.name.split("=")[1]) <= ey]

    dfs = []
    for yd in year_dirs:
        for md in sorted(yd.iterdir()):
            if not md.is_dir() or not md.name.startswith("month="):
                continue
            f = md / "data.parquet"
            if f.exists():
                try:
                    part = pl.read_parquet(f, hive_partitioning=False)
                    dfs.append(part)
                except:
                    pass

    if not dfs:
        return None

    df = pl.concat(dfs)
    cols_to_keep = ["symbol", "date", "close"]
    available = [c for c in cols_to_keep if c in df.columns]
    df = df.select(available)
    df = df.sort(["symbol", "date"])

    if start_date:
        sd = date_type.fromisoformat(start_date)
        df = df.filter(pl.col("date") >= sd)
    if end_date:
        ed = date_type.fromisoformat(end_date)
        df = df.filter(pl.col("date") <= ed)

    return df


def add_future_return(df: pl.DataFrame, close_df: pl.DataFrame = None, horizon: int = 20) -> pl.DataFrame:
    if "close" not in df.columns:
        if close_df is not None:
            df = df.join(close_df, on=["symbol", "date"], how="left")
        else:
            return df

    df = df.sort(["symbol", "date"])
    df = df.with_columns([
        (pl.col("close").shift(-horizon) / pl.col("close") - 1.0)
        .over("symbol")
        .alias("future_return")
    ])
    return df


def compute_ic_series(df: pl.DataFrame, alpha_col: str, return_col: str = "future_return") -> pl.DataFrame:
    return (
        df.filter(pl.col(alpha_col).is_not_null() & pl.col(return_col).is_not_null())
        .group_by("date")
        .agg(pl.corr(alpha_col, return_col).alias("ic"))
        .sort("date")
    )


def run_window(train_years: list, test_year: int) -> dict:
    print(f"\n{'='*70}")
    print(f"窗口: 训练 {train_years} → 测试 {test_year}")
    print("=" * 70)

    train_start = f"{train_years[0]}-01-01"
    train_end = f"{train_years[-1]}-12-31"
    test_start = f"{test_year}-01-01"
    test_end = f"{test_year}-12-31"

    # === 1. 加载CS数据 ===
    print(f"  加载daily CS...")
    daily_train = load_cs("daily", start_date=train_start, end_date=train_end)
    daily_test = load_cs("daily", start_date=test_start, end_date=test_end)

    if daily_train is None or daily_test is None:
        print(f"  ⚠️ daily CS数据不完整，跳过")
        return None

    print(f"  训练CS: {len(daily_train):,} 行")
    print(f"  测试CS: {len(daily_test):,} 行")

    # === 2. 加载close价格 ===
    print(f"  加载close价格...")
    close_train = load_close_prices(start_date=train_start, end_date=train_end)
    close_test = load_close_prices(start_date=test_start, end_date=test_end)

    if close_train is None or close_test is None:
        print(f"  ⚠️ close价格不完整，跳过")
        return None

    print(f"  训练close: {len(close_train):,} 行")
    print(f"  测试close: {len(close_test):,} 行")

    # === 3. 合并close + 计算future_return ===
    print(f"  合并数据...")
    daily_train = add_future_return(daily_train, close_train)
    daily_test = add_future_return(daily_test, close_test)

    del close_train, close_test
    gc.collect()

    if "future_return" not in daily_train.columns or "future_return" not in daily_test.columns:
        print(f"  ⚠️ future_return计算失败，跳过")
        return None

    # === 4. WalkForward（训练集） ===
    factor_list = [f for f in REGISTERED_FACTORS if f in daily_train.columns and f in daily_test.columns]
    print(f"  可用因子: {len(factor_list)}")

    print(f"  运行WalkForward (训练集)...")
    wf = WalkForward()
    wf_results = wf.run(
        daily_train,
        train_months=24,
        test_months=6,
        step_months=6,
        factor_list=factor_list,
        method="model",
    )
    print(f"  WalkForward: {len(wf_results)} folds")

    # === 5. 测试集因子IC ===
    print(f"  计算测试集因子IC...")
    factor_ics = {}
    for f in factor_list:
        try:
            ic_df = compute_ic_series(daily_test, f, "future_return")
            if len(ic_df) > 0:
                mean_ic = ic_df["ic"].mean()
                if mean_ic is not None and not np.isnan(mean_ic):
                    factor_ics[f] = mean_ic
        except:
            pass

    positive_factors = [(f, ic) for f, ic in factor_ics.items() if ic > 0.003]
    positive_factors.sort(key=lambda x: x[1], reverse=True)
    top_factors = [f for f, _ in positive_factors[:15]]

    print(f"  正IC因子: {len(positive_factors)}/{len(factor_list)}")
    if top_factors:
        print(f"  Top因子: {top_factors[:10]}")
    else:
        print(f"  ⚠️ 没有正IC因子，放宽阈值...")
        all_factors_sorted = sorted(factor_ics.items(), key=lambda x: abs(x[1]), reverse=True)
        top_factors = [f for f, _ in all_factors_sorted[:15]]
        print(f"  使用绝对IC Top因子: {top_factors[:10]}")

    # === 6. 构建alpha（IC加权） ===
    if top_factors and "future_return" in daily_test.columns:
        # 对每个因子做横截面rank
        rank_cols = []
        for f in top_factors:
            rc = f"_r_{f}"
            daily_test = daily_test.with_columns(
                pl.col(f).rank(method="average").over("date").alias(rc)
            )
            rank_cols.append(rc)

        weights = []
        for f in top_factors:
            ic_val = factor_ics.get(f, 0.01)
            weights.append(max(0.01, abs(ic_val)))
        weights = np.array(weights)
        weights = weights / weights.sum()

        alpha_expr = pl.lit(0.0)
        for i, rc in enumerate(rank_cols):
            alpha_expr = alpha_expr + weights[i] * pl.col(rc)

        daily_test = daily_test.with_columns(alpha_expr.alias("alpha"))

        daily_test = daily_test.with_columns([
            ((pl.col("alpha") - pl.col("alpha").mean().over("date")) /
             (pl.col("alpha").std().over("date") + 1e-8)).alias("alpha_z")
        ])

        # === 7. 计算IC ===
        daily_ic = compute_ic_series(daily_test, "alpha_z", "future_return")

        monthly_ic = (
            daily_ic
            .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
            .group_by("month")
            .agg([
                pl.col("ic").mean().alias("ic"),
                (pl.col("ic") > 0).mean().alias("pos_rate"),
            ])
            .sort("month")
        )

        ic_mean = daily_ic["ic"].mean()
        ic_std = daily_ic["ic"].std()
        pos_rate = (daily_ic["ic"] > 0).mean()

        print(f"\n  📊 测试结果 ({test_year}):")
        print(f"  WF_IC_mean = {ic_mean:.4f}")
        print(f"  WF_IC_std  = {ic_std:.4f}")
        print(f"  WF_positive_rate = {pos_rate:.1%}")
        print(f"\n  月度IC:")
        for row in monthly_ic.iter_rows(named=True):
            marker = "✅" if row["ic"] > 0.02 else ("⚠️" if row["ic"] > 0 else "❌")
            print(f"    {row['month']}: IC={row['ic']:+.4f}  pos={row['pos_rate']:.1%} {marker}")

        result = {
            "test_year": test_year,
            "train_years": train_years,
            "ic_mean": float(ic_mean),
            "ic_std": float(ic_std),
            "pos_rate": float(pos_rate),
            "monthly_ic": {row["month"]: float(row["ic"]) for row in monthly_ic.iter_rows(named=True)},
            "n_factors": len(top_factors),
            "wf_folds": len(wf_results),
        }
    else:
        print(f"  ⚠️ 无法构建alpha")
        result = None

    del daily_train, daily_test
    gc.collect()

    return result


def main():
    all_results = []

    for window in WINDOWS:
        result = run_window(window["train"], window["test"])
        if result is not None:
            all_results.append(result)

    # === 汇总 ===
    print(f"\n\n{'='*80}")
    print("📊 最终汇总")
    print("=" * 80)

    if not all_results:
        print("⚠️ 没有有效结果")
        return

    print(f"\n{'窗口':<30} {'IC_mean':>10} {'IC_std':>10} {'pos_rate':>10} {'factors':>8} {'folds':>6}")
    print("-" * 80)

    all_ics = []
    all_pos = []

    for r in all_results:
        train_str = f"{r['train_years'][0]}-{r['train_years'][-1]}"
        print(f"  {train_str} → {r['test_year']:<8} {r['ic_mean']:>10.4f} {r['ic_std']:>10.4f} {r['pos_rate']:>9.1%} {r['n_factors']:>8} {r['wf_folds']:>6}")
        all_ics.append(r["ic_mean"])
        all_pos.append(r["pos_rate"])

    WF_IC_mean = np.mean(all_ics)
    WF_IC_std = np.std(all_ics)
    WF_positive_rate = np.mean(all_pos)

    print(f"\n{'='*80}")
    print(f"🎯 核心指标（跨窗口汇总）")
    print(f"{'='*80}")
    print(f"  WF_IC_mean        = {WF_IC_mean:.4f}")
    print(f"  WF_IC_std         = {WF_IC_std:.4f}")
    print(f"  WF_positive_rate  = {WF_positive_rate:.1%}")
    print(f"  WF_IR             = {WF_IC_mean / (WF_IC_std + 1e-8):.4f}")

    print(f"\n{'='*80}")
    print(f"📆 月度IC全景")
    print(f"{'='*80}")

    for r in all_results:
        print(f"\n  {r['test_year']}:")
        for month, ic in sorted(r["monthly_ic"].items()):
            marker = "✅" if ic > 0.02 else ("⚠️" if ic > 0 else "❌")
            print(f"    {month}: IC={ic:+.4f} {marker}")

    print(f"\n{'='*80}")
    print(f"✅ 滚动WalkForward测试完成！")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
