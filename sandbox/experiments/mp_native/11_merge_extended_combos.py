"""合并 Phase 10 Part A+B+C 结果并分析"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import polars as pl
from pathlib import Path

OUTPUT_DIR = Path("/home/falltree/zt-lab/sandbox/experiments/mp_native")

# 1. 加载 A+B 备份 + C 结果
print("=" * 70)
print(" 合并 Phase 10 Part A+B+C 结果")
print("=" * 70)

ab_ic = pl.read_parquet(str(OUTPUT_DIR / "extended_combo_ic_ab.parquet"))
c_ic = pl.read_parquet(str(OUTPUT_DIR / "extended_combo_ic.parquet"))
ab_screened = pl.read_parquet(str(OUTPUT_DIR / "extended_combo_screened_ab.parquet"))
c_screened = pl.read_parquet(str(OUTPUT_DIR / "extended_combo_screened.parquet"))

print(f"  A+B 全量 IC: {len(ab_ic)} 行")
print(f"  C   全量 IC: {len(c_ic)} 行")
print(f"  A+B 筛选后: {len(ab_screened)} 行")
print(f"  C   筛选后: {len(c_screened)} 行")

# 2. 合并
all_ic = pl.concat([ab_ic, c_ic], how="diagonal_relaxed")
all_screened = pl.concat([ab_screened, c_screened], how="diagonal_relaxed")
print(f"\n  合并全量 IC: {len(all_ic)} 行")
print(f"  合并筛选后: {len(all_screened)} 行")

# 3. 保存合并结果
all_ic.write_parquet(str(OUTPUT_DIR / "extended_combo_ic_all.parquet"))
all_screened.write_parquet(str(OUTPUT_DIR / "extended_combo_screened_all.parquet"))
print(f"\n  保存: extended_combo_ic_all.parquet ({len(all_ic)} 行)")
print(f"  保存: extended_combo_screened_all.parquet ({len(all_screened)} 行)")

# 4. 按 combo_type 统计
print(f"\n{'='*70}")
print(" 按 combo 类型统计")
print(f"{'='*70}")
type_stats = all_screened.group_by("combo_type").agg([
    pl.len().alias("n"),
    pl.col("fused_ic").mean().alias("avg_ic"),
    pl.col("stability").mean().alias("avg_stab"),
    pl.col("support").mean().alias("avg_support"),
    pl.col("fused_ic").abs().max().alias("max_abs_ic"),
]).sort("n", descending=True)
print(type_stats)

# 5. Top 50 combo
print(f"\n{'='*70}")
print(" Top 50 扩展 combo (按 |fused_ic| 排序)")
print(f"{'='*70}")
top50 = all_screened.with_columns(
    pl.col("fused_ic").abs().alias("abs_ic")
).sort("abs_ic", descending=True).head(50)

print(f"  {'event_signature':<58} {'fused_ic':>9} {'stab':>5} {'support':>8} {'type'}")
print(f"  {'-'*58} {'-'*9} {'-'*5} {'-'*8} {'-'*30}")
for r in top50.iter_rows(named=True):
    sig = r["event_signature"][:58]
    print(f"  {sig:<58} {r['fused_ic']:>9.4f} {r['stability']:>5.2f} {r['support']:>8} {r['combo_type']}")

# 6. 按 combo_type 的 Top 5
print(f"\n{'='*70}")
print(" 各类型 Top 5 combo")
print(f"{'='*70}")
for ct in type_stats["combo_type"].to_list():
    ct_top = all_screened.filter(pl.col("combo_type") == ct).with_columns(
        pl.col("fused_ic").abs().alias("abs_ic")
    ).sort("abs_ic", descending=True).head(5)
    print(f"\n  [{ct}]")
    for r in ct_top.iter_rows(named=True):
        print(f"    {r['event_signature']:<55} IC={r['fused_ic']:.4f} stab={r['stability']:.2f} sup={r['support']}")

# 7. 高质量 combo 统计 (IC > 0.05 AND stability > 0.7)
print(f"\n{'='*70}")
print(" 高质量 combo 统计")
print(f"{'='*70}")
high_quality = all_screened.filter(
    (pl.col("fused_ic").abs() > 0.05) & (pl.col("stability") > 0.7)
)
print(f"  |IC| > 0.05 AND stab > 0.7: {len(high_quality)} combos")
hq_by_type = high_quality.group_by("combo_type").agg([
    pl.len().alias("n"),
    pl.col("fused_ic").mean().alias("avg_ic"),
    pl.col("support").mean().alias("avg_support"),
]).sort("n", descending=True)
print(hq_by_type)

# 8. 因子出现频率 (在 Top 200 中)
print(f"\n{'='*70}")
print(" Top 200 combo 中因子出现频率")
print(f"{'='*70}")
top200 = all_screened.with_columns(
    pl.col("fused_ic").abs().alias("abs_ic")
).sort("abs_ic", descending=True).head(200)

# 提取 factor_a
factor_counts = top200.group_by("factor_a").agg([
    pl.len().alias("count"),
    pl.col("fused_ic").abs().mean().alias("avg_abs_ic"),
]).sort("count", descending=True)
print("  factor_a 出现频率:")
for r in factor_counts.iter_rows(named=True):
    print(f"    {r['factor_a']:<15} {r['count']:>3} 次  avg|IC|={r['avg_abs_ic']:.4f}")

# 9. 状态组合频率
print(f"\n  state_a × state_b 频率 (Top 200):")
state_pairs = top200.group_by(["state_a", "state_b"]).agg([
    pl.len().alias("count"),
]).sort("count", descending=True)
for r in state_pairs.iter_rows(named=True):
    print(f"    {r['state_a']:<20} × {r['state_b']:<20} {r['count']:>3} 次")

print(f"\n{'='*70}")
print(f" 合并完成: {len(all_screened)} 有效 combo (A+B+C)")
print(f"{'='*70}")
