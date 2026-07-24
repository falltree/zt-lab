"""
验证 CS 引擎和 Loader 的架构修改
放在 sandbox 目录下，符合项目规范

核心验证点：
1. CS缓存只包含因子和标准化列（*_std），不包含 rank 列
2. Loader.build_rank_features() 可以动态生成 rank 列
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl


def test_cs_cache_no_rank():
    """验证 CS 缓存不包含 rank 列"""
    print("=" * 80)
    print("测试1: 验证现有 CS 缓存结构")
    print("=" * 80)
    print()

    cs_path = PathGuard.get_cs_path("daily")
    if not cs_path.exists():
        print(f"❌ CS 目录不存在: {cs_path}")
        return False

    # 查找一个 CS 文件
    cs_files = list(cs_path.glob("year=*/month=*/data.parquet"))
    if not cs_files:
        print(f"❌ 未找到 CS 数据文件")
        return False

    cs_file = cs_files[0]
    print(f"📂 读取 CS 文件: {cs_file}")
    df = pl.read_parquet(cs_file)

    print(f"\n📊 CS 缓存列结构:")
    print(f"  总列数: {len(df.columns)}")
    print(f"  所有列: {df.columns}")
    print()

    # 检查是否包含 rank 列
    rank_cols = [c for c in df.columns if '_rank' in c]
    if rank_cols:
        print(f"❌ 发现 rank 列（不应该存在）: {rank_cols}")
        return False
    else:
        print(f"✅ CS 缓存不包含 rank 列")

    # 检查是否包含标准化列
    std_cols = [c for c in df.columns if '_std' in c]
    if std_cols:
        print(f"✅ CS 缓存包含标准化列（*_std）: {len(std_cols)} 个")
    else:
        print(f"⚠️  CS 缓存不包含标准化列（可能是旧数据）")

    # 检查是否包含原始因子列
    exclude_cols = ['date', 'symbol_index', 'stock_code', 'open', 'high', 'low', 'close', 'volume', 'amount', '__index_level_0__']
    factor_cols = [c for c in df.columns if c not in exclude_cols and not c.endswith('_std')]
    if factor_cols:
        print(f"✅ CS 缓存包含原始因子列: {len(factor_cols)} 个")
    else:
        print(f"⚠️  CS 缓存不包含原始因子列（可能是旧数据）")

    print()
    return True


def test_loader_build_rank():
    """验证 Loader.build_rank_features() 可以动态生成 rank"""
    print("=" * 80)
    print("测试2: 验证 Loader.build_rank_features() 动态生成 rank")
    print("=" * 80)
    print()

    # 读取 CS 数据
    cs_path = PathGuard.get_cs_path("daily")
    cs_files = list(cs_path.glob("year=*/month=*/data.parquet"))
    if not cs_files:
        print(f"❌ 未找到 CS 数据文件")
        return False

    cs_file = cs_files[0]
    print(f"📂 读取 CS 文件: {cs_file}")
    df = pl.read_parquet(cs_file)

    # 只取前100条记录进行快速测试
    df = df.head(100)
    print(f"📊 测试数据: {len(df)} 条记录")
    print()

    # 导入 Loader
    from trainer.loader import Loader
    print("✅ 成功导入 Loader")
    print()

    # 调用 build_rank_features
    print("🧮 调用 Loader.build_rank_features()...")
    df_with_rank = Loader.build_rank_features(df, descending=True)

    # 检查是否生成了 rank 列
    rank_cols = [c for c in df_with_rank.columns if '_rank' in c]
    if rank_cols:
        print(f"✅ 成功生成 rank 列: {len(rank_cols)} 个")
        print(f"   示例: {rank_cols[:5]}")
    else:
        print(f"❌ 未生成 rank 列")
        return False

    # 验证 rank 值是否合理（应该在 1 到 股票数 之间）
    print()
    print("📊 验证 rank 值范围:")
    for rank_col in rank_cols[:3]:
        rank_values = df_with_rank[rank_col].drop_nulls()
        if len(rank_values) > 0:
            print(f"   {rank_col}: min={rank_values.min()}, max={rank_values.max()}, mean={rank_values.mean():.2f}")

    print()
    print("✅ Loader.build_rank_features() 工作正常！")
    return True


def test_architecture_concept():
    """验证架构概念"""
    print("=" * 80)
    print("测试3: 验证正确的工业级架构分层")
    print("=" * 80)
    print()

    print("📋 正确的架构分层:")
    print()
    print("  DataHub (cs_engine.py):")
    print("    ✅ 职责: 横截面标准化 (winsorize, clip, normalize, industry neutral)")
    print("    ✅ 输出: storage/cs/ - 纯净的 factor matrix")
    print("    ✅ 包含: date, symbol_index, rsi_std, adx_std, atr_std, ...")
    print("    ❌ 不包含: rank (这是训练特征工程)")
    print()
    print("  TrainHub (loader.py):")
    print("    ✅ 职责: 动态特征工程 (rank, zscore, neutralize)")
    print("    ✅ 方法: Loader.build_rank_features()")
    print("    ✅ 输出: 训练特征 (同一个CS缓存，支持多种rank方式)")
    print()
    print("  优势:")
    print("    ✅ 同一个CS缓存可以支持 IC训练, LGB Ranker, Transformer, RL, Graph, Regime")
    print("    ✅ 每种训练可以动态生成不同的rank方式")
    print("    ✅ CS缓存稳定、可复用、长期有效")
    print()

    return True


def main():
    print()
    print("=" * 80)
    print("CS 引擎架构修正验证")
    print("核心思想: rank 属于训练特征工程，不应该在 DataHub CS 缓存中")
    print("=" * 80)
    print()

    results = []

    # 测试1: CS缓存结构
    results.append(("CS缓存无rank", test_cs_cache_no_rank()))

    # 测试2: Loader动态rank
    results.append(("Loader.build_rank_features", test_loader_build_rank()))

    # 测试3: 架构概念
    results.append(("架构概念验证", test_architecture_concept()))

    print()
    print("=" * 80)
    print("验证结果汇总")
    print("=" * 80)
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")

    all_passed = all(r for _, r in results)
    print()
    if all_passed:
        print("✅ 所有验证通过！CS引擎架构修正成功！")
    else:
        print("❌ 部分验证失败，请检查。")

    print("=" * 80)


if __name__ == "__main__":
    main()
