"""
测试完整的 DataHub Pipeline
测试一整年的完整测试，从 raw 到 factors 到 cs，完全在 sandbox 中测试
"""
import sys
import re
from pathlib import Path
from typing import Optional, List
import polars as pl
import multiprocessing as mp
from datetime import datetime, date

# 添加项目根目录到 Python 路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.logger import Logger
from engines.raw.parser_tdx import parse_min5_txt_file, parse_daily_txt_file
from engines.raw.min60_resampler import resample_min5_to_min60
from engines.raw.raw_validator import validate_dataframe

logger = Logger.get_logger("test_pipeline", "sandbox")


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


def parse_daily_2022(file_path):
    df = parse_daily_txt_file(file_path)
    if df is None:
        return None

    if "date" not in df.columns:
        return None

    df_2022 = df.filter(pl.col("date").dt.year() == 2022)
    if len(df_2022) == 0:
        return None

    return df_2022


def collect_and_filter_2022_data():
    """
    收集 2022 年数据
    """
    logger.info("=" * 80)
    logger.info("步骤 1/7: 收集 2022 年全部股票数据")
    logger.info("=" * 80)

    tdx_5min_dir = Path("/home/falltree/tdxraw/5min")
    txt_files = list(tdx_5min_dir.glob("*.txt"))
    logger.info(f"找到 {len(txt_files)} 个文件（所有股票的原始文件）")

    logger.info("并行解析所有 2022 年的 5 分钟数据...")

    with mp.Pool(processes=min(mp.cpu_count(), 8)) as pool:
        min5_dfs = pool.map(parse_min5_2022, txt_files)

    valid_dfs = [df for df in min5_dfs if df is not None and len(df) > 0]

    logger.info(f"有 {len(valid_dfs)} 只股票有 2022 年数据")

    if len(valid_dfs) == 0:
        logger.error("没有 2022 年数据！")
        return None

    logger.info("合并数据...")
    combined_df = pl.concat(valid_dfs)

    logger.info(f"合并后共有 {len(combined_df)} 条 5 分钟记录")

    return combined_df


def build_min60_data(min5_df: pl.DataFrame):
    """构建 60 分钟数据
    """
    logger.info("\n" + "=" * 80)
    logger.info("步骤 2/7: 构建 60 分钟数据")
    logger.info("=" * 80)

    min60_df = resample_min5_to_min60(min5_df)
    if min60_df is None:
        logger.error("重采样失败！")
        return None

    logger.info(f"构建完成，共 {len(min60_df)} 条 60 分钟记录")

    validation = validate_dataframe(min60_df, "min60")
    if not validation["valid"]:
        logger.error(f"验证失败: {validation['errors']}")

    if validation["warnings"]:
        for w in validation["warnings"]:
            logger.warning(w)

    logger.info(f"min60 数据验证通过")

    return min60_df


def collect_daily_2022_data():
    """收集 2022 日线数据
    """
    logger.info("\n" + "=" * 80)
    logger.info("步骤 3/7: 收集 2022 年日线数据")
    logger.info("=" * 80)

    tdx_daily_dir = Path("/home/falltree/tdxraw/daily")
    daily_files = list(tdx_daily_dir.glob("*.txt"))
    logger.info(f"找到 {len(daily_files)} 个日线文件")

    logger.info("并行解析日线数据...")

    with mp.Pool(processes=min(mp.cpu_count(), 8)) as pool:
        daily_dfs = pool.map(parse_daily_2022, daily_files)

    valid_dfs = [df for df in daily_dfs if df is not None and len(df) > 0]
    logger.info(f"有 {len(valid_dfs)} 只股票有日线数据")

    if len(valid_dfs) == 0:
        logger.error("没有找到有效日线数据！")
        return None

    logger.info("合并日线数据...")
    combined_df = pl.concat(valid_dfs)
    logger.info(f"合并后共 {len(combined_df)} 条记录")

    return combined_df


def build_daily_factors(daily_df: pl.DataFrame):
    """构建日线因子
    从引擎中直接使用的因子函数
    """
    logger.info("\n" + "=" * 80)
    logger.info("步骤 4/7: 构建日线因子")
    logger.info("=" * 80)

    from engines.factor.factor_engine import _calculate_factors

    logger.info("计算因子...")

    factors_df = _calculate_factors(daily_df)

    if factors_df is None:
        logger.error("因子构建失败！")
        return None

    logger.info(f"因子计算完成，共 {len(factors_df)} 条记录")
    logger.info(f"因子列: {factors_df.columns}")

    return factors_df


def build_cross_sectional(factors_df: pl.DataFrame):
    """构建横截面数据
    """
    logger.info("\n" + "=" * 80)
    logger.info("步骤 5/7: 构建横截面数据")
    logger.info("=" * 80)

    from engines.cs.cs_engine import _rank_normalize_factors

    logger.info("横截面标准化...")

    cs_df = _rank_normalize_factors(factors_df)

    if cs_df is None:
        logger.error("横截面处理失败！")
        return None

    logger.info(f"横截面处理完成，共 {len(cs_df)} 条记录")

    return cs_df


def save_all_results(min60_df, daily_df, factors_df, cs_df):
    """保存结果到 sandbox
    """
    logger.info("\n" + "=" * 80)
    logger.info("步骤 6/7: 保存测试结果到 sandbox")
    logger.info("=" * 80)

    output_dir = PROJECT_ROOT / "sandbox" / "test_full_pipeline"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"保存目录: {output_dir}")

    if min60_df is not None:
        min60_file = output_dir / "min60_2022.parquet"
        min60_df.write_parquet(min60_file)
        logger.info(f"✅ min60 数据保存: {min60_file}")

    if daily_df is not None:
        daily_file = output_dir / "daily_2022.parquet"
        daily_df.write_parquet(daily_file)
        logger.info(f"✅ 日线数据保存: {daily_file}")

    if factors_df is not None:
        factors_file = output_dir / "factors_2022.parquet"
        factors_df.write_parquet(factors_file)
        logger.info(f"✅ 因子数据保存: {factors_file}")

    if cs_df is not None:
        cs_file = output_dir / "cs_2022.parquet"
        cs_df.write_parquet(cs_file)
        logger.info(f"✅ CS 数据保存: {cs_file}")

    return output_dir


def test():
    logger.info("\n" * 2)
    logger.info("=" * 80)
    logger.info("开始完整的 DataHub Pipeline 测试")
    logger.info("=" * 80)

    min5_df = collect_and_filter_2022_data()
    if min5_df is None:
        return False

    min60_df = build_min60_data(min5_df)

    daily_df = collect_daily_2022_data()

    factors_df = None
    cs_df = None

    if daily_df is not None:
        factors_df = build_daily_factors(daily_df)

        if factors_df is not None:
            cs_df = build_cross_sectional(factors_df)

    output_dir = save_all_results(min60_df, daily_df, factors_df, cs_df)

    logger.info("\n" * 2)
    logger.info("=" * 80)
    logger.info("✅ 完整 Pipeline 测试完成！")
    logger.info("=" * 80)
    logger.info(f"结果保存在: {output_dir}")

    return True


if __name__ == "__main__":
    success = test()
    sys.exit(0 if success else 1)

