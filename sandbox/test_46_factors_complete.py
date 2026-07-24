"""
完整测试：原始数据 -> 46因子 -> CS标准化
"""
import sys
from pathlib import Path
import polars as pl

# 添加上级目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engines.raw.raw_engine import RawEngine
from engines.factor.factor_engine import FactorEngine
from engines.cs.cs_engine import CSEngine
from core.path_guard import PathGuard


def test_46_factors_complete():
    print("=" * 80)
    print("完整测试：原始数据 -> 46因子 -> CS标准化")
    print("=" * 80)
    print()

    # 步骤1：读取测试数据（2022年）
    print("步骤1：读取原始数据")
    print("-" * 80)

    raw_path = PathGuard.get_raw_path("daily")
    year = 2022
    year_dir = raw_path / f"year={year}"

    if not year_dir.exists():
        print(f"❌ 2022年数据不存在: {year_dir}")
        return

    print(f"✅ 找到2022年数据目录")

    dfs = []
    for month_dir in sorted(year_dir.glob("month=*")):
        parquet_file = month_dir / "data.parquet"
        if parquet_file.exists():
            print(f"  读取 {month_dir.name}")
            df = pl.read_parquet(parquet_file)
            dfs.append(df)

    if not dfs:
        print("❌ 未找到数据文件")
        return

    combined_raw = pl.concat(dfs)
    print(f"✅ 加载原始数据: {len(combined_raw)} 条记录")
    print(f"  列: {combined_raw.columns}")

    # 取前10只股票测试，加快速度
    test_symbols = combined_raw['symbol'].unique()[:10]
    test_df = combined_raw.filter(pl.col('symbol').is_in(test_symbols))
    print(f"📊 测试子集: {len(test_df)} 条, {len(test_symbols)} 只股票")
    print()

    # 步骤2：计算46因子
    print("步骤2：计算46因子")
    print("-" * 80)

    try:
        factor_df = FactorEngine.calculate_factors(test_df)
        print(f"✅ 计算46因子完成: {len(factor_df)} 条")
        print(f"📊 列数: {len(factor_df.columns)}")
        print()
        print("📋 完整因子列表:")
        for i, col in enumerate(factor_df.columns):
            print(f"  {i+1:2d}. {col}")

        # 统计因子列
        basic_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
        factor_cols = [col for col in factor_df.columns if col not in basic_cols]
        print(f"\n📊 基础列: {len(basic_cols)}, 因子列: {len(factor_cols)}")
        print(f"📋 因子列: {', '.join(factor_cols)}")

    except Exception as e:
        print(f"❌ 计算因子失败: {e}")
        import traceback
        traceback.print_exc()
        return

    print()

    # 步骤3：CS标准化
    print("步骤3：横截面标准化")
    print("-" * 80)

    try:
        cs_df = CSEngine.cross_sectional_normalize(factor_df)
        print(f"✅ CS标准化完成: {len(cs_df)} 条")
        print(f"📊 最终列数: {len(cs_df.columns)}")
        print()
        print("📋 最终完整列列表:")
        for i, col in enumerate(cs_df.columns):
            print(f"  {i+1:2d}. {col}")

    except Exception as e:
        print(f"❌ CS标准化失败: {e}")
        import traceback
        traceback.print_exc()
        return

    print()
    print("=" * 80)
    print("✅ 完整测试成功！")
    print("=" * 80)


if __name__ == "__main__":
    test_46_factors_complete()
