"""阶段56: Script 55 结果最终筛选 + 集成准备

在 Script 55 完成后运行,对 Phase B+C+D 的全部事件进行严格筛选:
  - IC > 0.004 (略高于 Script 55 默认的 0.003)
  - stability >= 0.55 (略高于默认 0.5)
  - support >= 500 (确保统计可靠性)
  - support < 2,500,000 (排除过宽事件, 避免信号稀释)

输出:
  range_mp55_screened.parquet — 覆盖 Script 55 默认筛选, 用于 range_v11_species.py 集成
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import polars as pl

RANGE_DIR = Path("/home/falltree/zt-lab/sandbox/experiments/range")

# 严格筛选标准
IC_THRESHOLD = 0.004
STABILITY_THRESHOLD = 0.55
SUPPORT_MIN = 500
SUPPORT_MAX = 2_500_000  # 排除 > 50% 的事件 (总行数 ~5M)


def main():
    print("=" * 70)
    print("Script 56: MP 事件最终筛选")
    print("=" * 70)

    # 加载 Script 55 的全部结果
    single_path = RANGE_DIR / "range_mp55_single_ic.parquet"
    cross_period_path = RANGE_DIR / "range_mp55_cross_period_ic.parquet"
    cross_factor_path = RANGE_DIR / "range_mp55_cross_factor_ic.parquet"

    parts = []
    if single_path.exists():
        df = pl.read_parquet(str(single_path))
        print(f"  Phase B 单因子: {len(df)} 事件")
        parts.append(df)
    if cross_period_path.exists():
        df = pl.read_parquet(str(cross_period_path))
        print(f"  Phase C 跨周期: {len(df)} 事件")
        parts.append(df)
    if cross_factor_path.exists():
        df = pl.read_parquet(str(cross_factor_path))
        print(f"  Phase D 跨因子: {len(df)} 事件")
        parts.append(df)

    if not parts:
        print("  ❌ 无 Script 55 结果文件!")
        return

    all_ic = pl.concat(parts, how="diagonal_relaxed")
    print(f"\n  总计: {len(all_ic)} 候选事件")

    # 严格筛选
    screened = all_ic.filter(
        (pl.col("fused_ic") > IC_THRESHOLD)
        & (pl.col("stability") >= STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
        & (pl.col("support") < SUPPORT_MAX)
    ).sort("fused_ic", descending=True)

    print(f"\n  严格筛选 (IC>{IC_THRESHOLD}, stab>={STABILITY_THRESHOLD}, "
          f"{SUPPORT_MIN}<=support<{SUPPORT_MAX:,}):")
    print(f"  ✅ {len(screened)} 事件通过筛选")

    # 类别分布
    if not screened.is_empty():
        print(f"\n  按类别分布:")
        cat_counts = screened.group_by("category").agg(
            pl.len().alias("n"),
            pl.col("fused_ic").mean().alias("avg_ic"),
            pl.col("fused_ic").max().alias("best_ic"),
            pl.col("support").mean().alias("avg_support"),
        ).sort("n", descending=True)
        print(cat_counts)

        print(f"\n  Top 30 事件:")
        print(screened.head(30).select([
            "event_name", "category", "factor", "period", "state",
            "fused_ic", "stability", "support"
        ]))

    # 保存 (覆盖 Script 55 默认筛选)
    screened.write_parquet(str(RANGE_DIR / "range_mp55_screened.parquet"))
    print(f"\n  已保存: range_mp55_screened.parquet ({len(screened)} 事件)")

    # 因子统计
    if not screened.is_empty():
        all_factors = set()
        for row in screened.iter_rows(named=True):
            for f in row["factor"].split("+"):
                f = f.strip()
                if f:
                    all_factors.add(f)
        print(f"  所需因子数: {len(all_factors)}")
        print(f"  因子列表: {sorted(all_factors)}")

    print("\n" + "=" * 70)
    print("完成 — 可执行 replay 验证")
    print("=" * 70)


if __name__ == "__main__":
    main()
