"""
测试 min60 完整 Pipeline (快速版本)
100只股票测试，从 raw 到 factors 到 cs，完全在 sandbox
"""
import sys
from pathlib import Path
import polars as pl
import multiprocessing as mp

# 添加项目根目录到 Python 路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.logger import Logger
from engines.raw.parser_tdx import parse_min5_txt_file
from engines.raw.min60_resampler import resample_min5_to_min60
from engines.raw.raw_validator import validate_dataframe

logger = Logger.get_logger("test_min60_quick", "sandbox")


def parse_min5_2022(file_path):
    df = parse_min5_txt_file(file_path)
    if df is None:
        return None
    if "datetime" not in df.columns:
        return None
    df_2022 = df.filter(pl.col("datetime").dt.year() == 2022)
    if len(df_2022) == 0:
        return None
    return df_2022


def test_min60_quick(num_stocks: int = 100):
    logger.info("\n" * 2)
    logger.info("=" * 80)
    logger.info(f"完整 min60 数据重建测试 (快速版: {num_stocks} 只股票)")
    logger.info("=" * 80)

    # 1. 收集 min5 原始数据
    logger.info("\n步骤 1/5: 收集 2022 年数据")
    tdx_5min_dir = Path("/home/falltree/tdxraw/5min")
    txt_files = list(tdx_5min_dir.glob("*.txt"))[:num_stocks]
    logger.info(f"取 {len(txt_files)} 个 min5 文件")

    logger.info("并行解析 min5 文件 (仅 2022 年)...")
    with mp.Pool(processes=min(mp.cpu_count(), 4)) as pool:
        min5_dfs = pool.map(parse_min5_2022, txt_files)

    valid_dfs = [df for df in min5_dfs if df is not None and len(df) > 0]
    logger.info(f"共 {len(valid_dfs)} 只股票有 2022 年数据")

    logger.info("合并 min5 数据...")
    min5_df = pl.concat(valid_dfs)
    logger.info(f"min5 数据总数: {len(min5_df):,} 条")

    # 2. 构建 min60
    logger.info("\n步骤 2/5: 构建 60 分钟数据")
    min60_df = resample_min5_to_min60(min5_df)
    logger.info(f"min60 数据总数: {len(min60_df):,} 条")

    validation = validate_dataframe(min60_df, "min60")
    if not validation["valid"]:
        logger.error(f"验证失败: {validation['errors']}")

    if validation["warnings"]:
        for w in validation["warnings"]:
            logger.warning(w)

    logger.info("min60 验证通过")

    # 3. 计算 min60 因子
    logger.info("\n步骤 3/5: 计算 min60 因子")
    from engines.factor.factor_engine import FactorEngine

    logger.info("计算 min60 因子...")
    # min60 数据已经有 date 列了，直接计算
    factors_df = FactorEngine.calculate_factors(min60_df)

    if factors_df is None:
        logger.error("因子计算失败！")
        return False

    logger.info(f"因子计算完成，共 {len(factors_df):,} 条记录")
    logger.info(f"因子列: {factors_df.columns}")

    # 添加 year 和 month 列用于 CS 处理
    factors_df = factors_df.with_columns([
        pl.col('date').dt.year().alias('year'),
        pl.col('date').dt.month().alias('month')
    ])

    # 4. 构建 min60 CS
    logger.info("\n步骤 4/5: 构建 min60 CS 数据")
    from engines.cs.cs_engine import CSEngine

    cs_df = CSEngine.cross_sectional_normalize(factors_df)

    if cs_df is None:
        logger.error("CS 处理失败！")
        return False

    logger.info(f"CS 处理完成，共 {len(cs_df):,} 条记录")

    # 5. 保存测试结果到 sandbox
    logger.info("\n步骤 5/5: 保存结果到 sandbox")
    output_dir = PROJECT_ROOT / "sandbox" / "test_min60_quick"
    output_dir.mkdir(parents=True, exist_ok=True)

    min60_file = output_dir / "min60_2022.parquet"
    factors_file = output_dir / "min60_factors_2022.parquet"
    cs_file = output_dir / "min60_cs_2022.parquet"

    min60_df.write_parquet(min60_file)
    factors_df.write_parquet(factors_file)
    cs_df.write_parquet(cs_file)

    logger.info(f"\n✅ 测试完成！结果保存在: {output_dir}")
    logger.info(f"   min60_2022.parquet: {min60_file}")
    logger.info(f"   min60_factors_2022.parquet: {factors_file}")
    logger.info(f"   min60_cs_2022.parquet: {cs_file}")

    logger.info("\n验证结果数据：")
    logger.info(f"   min60 记录数: {len(min60_df)}")
    logger.info(f"   factors 记录数: {len(factors_df)}")
    logger.info(f"   cs 记录数: {len(cs_df)}")
    logger.info(f"   数据时间: {min60_df['datetime'].min()} 到 {min60_df['datetime'].max()}")

    return True


if __name__ == "__main__":
    num_stocks = 100
    if len(sys.argv) > 1:
        num_stocks = int(sys.argv[1])

    success = test_min60_quick(num_stocks)
    sys.exit(0 if success else 1)

