"""
检查测试数据质量
"""
import sys
from pathlib import Path
import polars as pl
import numpy as np

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_test_data():
    print("=" * 80)
    print("检查测试数据质量")
    print("=" * 80)
    print()

    test_dir = PROJECT_ROOT / "sandbox" / "test_min60_quick"

    if not test_dir.exists():
        print("❌ 测试目录不存在!")
        return False

    print(f"📂 测试目录: {test_dir}")
    print()

    # 1. Check min60 data
    print("-" * 80)
    print("1️⃣  检查 min60 原始数据")
    print("-" * 80)

    min60_file = test_dir / "min60_2022.parquet"
    if min60_file.exists():
        min60_df = pl.read_parquet(min60_file)
        print(f"✅ 文件: {min60_file.name}")
        print(f"   记录数: {len(min60_df):,}")
        print(f"   列: {min60_df.columns}")
        print(f"   股票数: {min60_df['symbol'].n_unique():,}")
        print(f"   时间段数: {min60_df['session'].n_unique()}")
        print(f"   时间段: {sorted(min60_df['session'].unique())}")
        print(f"   日期范围: {min60_df['date'].min()} 到 {min60_df['date'].max()}")
    else:
        print("❌ min60 文件不存在!")

    # 2. Check factors data
    print()
    print("-" * 80)
    print("2️⃣  检查 factors 因子数据")
    print("-" * 80)

    factors_file = test_dir / "min60_factors_2022.parquet"
    if factors_file.exists():
        factors_df = pl.read_parquet(factors_file)
        print(f"✅ 文件: {factors_file.name}")
        print(f"   记录数: {len(factors_df):,}")
        print(f"   总列数: {len(factors_df.columns)}")
        print()
        print("📊 所有列:")
        for i, col in enumerate(factors_df.columns):
            print(f"   {i+1:2d}. {col}")

        # 识别因子列
        basic_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount', 'datetime', 'session', 'year', 'month']
        factor_cols = [col for col in factors_df.columns if col not in basic_cols]
        print()
        print(f"🎯 因子列: {len(factor_cols)} 个")
        for i, col in enumerate(factor_cols):
            print(f"   {i+1:2d}. {col}")

        print()
        print(f"   因子总数 (用户询问): {len(factor_cols)}")
        print()

        # 检查数据质量
        print("📈 数据质量检查:")
        print(f"   股票数: {factors_df['symbol'].n_unique():,}")
        print(f"   时间段数: {factors_df['session'].n_unique()}")
        print(f"   日期范围: {factors_df['date'].min()} 到 {factors_df['date'].max()}")

        # 检查每个因子的数据完整性
        print()
        print("🔍 每个因子的数据统计:")
        for col in factor_cols:
            if col in factors_df.columns:
                data = factors_df[col]
                has_nan = data.is_null().sum()
                min_val = data.min()
                max_val = data.max()
                mean_val = data.mean()
                std_val = data.std()
                print(f"   {col:10s}: 缺失 {has_nan:6d} | 范围 [{min_val:10.4f}, {max_val:10.4f}] | 平均 {mean_val:10.4f}")
    else:
        print("❌ factors 文件不存在!")

    # 3. Check CS data
    print()
    print("-" * 80)
    print("3️⃣  检查 CS 标准化数据")
    print("-" * 80)

    cs_file = test_dir / "min60_cs_2022.parquet"
    if cs_file.exists():
        cs_df = pl.read_parquet(cs_file)
        print(f"✅ 文件: {cs_file.name}")
        print(f"   记录数: {len(cs_df):,}")
        print(f"   总列数: {len(cs_df.columns)}")

        # 识别因子列
        basic_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount', 'datetime', 'session', 'year', 'month']
        cs_factor_cols = [col for col in cs_df.columns if col not in basic_cols]
        print()
        print(f"🎯 CS处理后的列: {len(cs_factor_cols)} 个")
        for i, col in enumerate(cs_factor_cols):
            print(f"   {i+1:2d}. {col}")

        # 检查标准化后的 rank 值
        print()
        print("🔍 Rank 标准化结果检查 (理论范围 [0, 1]):")
        for col in cs_factor_cols:
            if col.endswith('_rank'):
                data = cs_df[col]
                min_val = data.min()
                max_val = data.max()
                print(f"   {col:15s}: 范围 [{min_val:.4f}, {max_val:.4f}]")
    else:
        print("❌ CS 文件不存在!")

    print()
    print("=" * 80)
    print("✅ 检查完成!")
    print("=" * 80)

    return True


if __name__ == "__main__":
    check_test_data()
