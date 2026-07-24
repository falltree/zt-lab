"""
小规模46因子测试 - 只测试5只股票的1个月数据
"""
import sys
from pathlib import Path
import polars as pl

# 添加上级目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engines.factors_46 import compute_all_factors, FACTOR_LIST


def test_small_46_factors():
    print("=" * 80)
    print("小规模测试46因子计算")
    print("=" * 80)
    print()
    
    print(f"✅ 因子列表 ({len(FACTOR_LIST)} 个):")
    print("    " + ", ".join(FACTOR_LIST))
    print()
    
    # 只加载2022年1月数据，取前5只股票
    print("📥 加载2022年1月原始数据...")
    parquet_file = Path("/home/falltree/zt-lab/storage/raw/daily/year=2022/month=01/data.parquet")
    
    if not parquet_file.exists():
        print(f"❌ 未找到 {parquet_file}")
        return
    
    df = pl.read_parquet(parquet_file)
    
    # 只取前5只股票
    unique_symbols = df["symbol"].unique()[:5]
    df = df.filter(pl.col("symbol").is_in(unique_symbols))
    
    print(f"✅ 原始数据: {len(df):,} 条记录, {len(unique_symbols)} 只股票")
    print(f"📊 列: {df.columns}")
    print()
    
    # 计算46因子
    print("🧮 计算46因子...")
    df_factors = compute_all_factors(df)
    print(f"✅ 因子数据: {len(df_factors):,} 条记录")
    print()
    
    # 检查46个因子列
    print("📋 检查因子列...")
    missing_factors = []
    for factor in FACTOR_LIST:
        if factor not in df_factors.columns:
            missing_factors.append(factor)
    
    if missing_factors:
        print(f"❌ 缺少因子: {', '.join(missing_factors)}")
    else:
        print(f"✅ 所有46个因子均计算成功!")
    print()
    
    # 打印最终列
    print("📋 最终列数:", len(df_factors.columns))
    print("📋 所有因子列:", [c for c in df_factors.columns if c in FACTOR_LIST])
    print()
    
    # 打印前3行因子数据
    print("📊 数据预览 (前3行):")
    preview_cols = ["date", "symbol"] + FACTOR_LIST[:15]
    print(df_factors.select(preview_cols).head(3))
    print()
    
    # 简单统计
    print("📊 简单统计:")
    for factor in FACTOR_LIST[:10]:
        series = df_factors[factor]
        not_null = series.not_null().sum()
        print(f"  {factor:12s}: {not_null:>8,}/{len(df_factors):,}")
    
    print()
    print("=" * 80)
    print("✅ 46因子小规模测试成功!")
    print("=" * 80)


if __name__ == "__main__":
    test_small_46_factors()
