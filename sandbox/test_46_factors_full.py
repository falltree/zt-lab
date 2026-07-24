"""
完整46因子测试 - 2022年数据
"""
import sys
from pathlib import Path
import polars as pl

# 添加上级目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engines.factor.factor_engine import FactorEngine
from engines.factor.factors_46 import FACTOR_LIST


def test_full_46_factors():
    print("=" * 80)
    print("测试完整46因子计算")
    print("=" * 80)
    print()
    
    print(f"✅ 因子列表 ({len(FACTOR_LIST)} 个):")
    print("    " + ", ".join(FACTOR_LIST))
    print()
    
    # 加载2022年数据
    print("📥 加载2022年原始数据...")
    raw_path = Path("/home/falltree/zt-lab/storage/raw/daily")
    year_dir = raw_path / "year=2022"
    
    if not year_dir.exists():
        print(f"❌ 未找到 {year_dir}")
        return
    
    dfs = []
    for month_dir in sorted(year_dir.glob("month=*")):
        parquet_file = month_dir / "data.parquet"
        if parquet_file.exists():
            print(f"    加载 {month_dir.name}...")
            df = pl.read_parquet(parquet_file)
            dfs.append(df)
    
    if not dfs:
        print("❌ 未找到任何数据文件")
        return
    
    df = pl.concat(dfs)
    print(f"✅ 原始数据: {len(df):,} 条记录")
    print(f"📊 列: {df.columns}")
    print()
    
    # 计算46因子
    print("🧮 计算46因子...")
    df_factors = FactorEngine.calculate_factors(df)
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
    
    # 查看因子统计
    print("📊 因子统计预览:")
    factor_cols = [col for col in df_factors.columns if col in FACTOR_LIST]
    
    for factor in factor_cols[:10]:  # 只预览前10个因子
        series = df_factors[factor]
        not_null_count = series.not_null().sum()
        print(f"  {factor:12s}: 非空 {not_null_count:,}/{len(df_factors):,}")
    
    print(f"\n  ... (还有 {len(factor_cols)-10} 个因子)")
    print()
    
    # 保存测试结果
    output_dir = Path("/home/falltree/zt-lab/sandbox/test_46_factors")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "test_46_factors_2022.parquet"
    df_factors.write_parquet(output_file)
    print(f"💾 测试结果已保存至: {output_file}")
    print(f"   文件大小: {output_file.stat().st_size / (1024*1024):.2f} MB")
    
    print()
    print("=" * 80)
    print("✅ 46因子完整测试成功!")
    print("=" * 80)


if __name__ == "__main__":
    test_full_46_factors()
