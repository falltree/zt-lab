"""
测试 60 分钟数据重建
完全在 sandbox 目录下运行，不影响 production storage
"""
import sys
from pathlib import Path
from typing import Optional
import polars as pl
import multiprocessing as mp
from datetime import datetime

# 添加项目根目录到 Python 路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 重写 PathGuard，让它指向 sandbox
from core import path_guard

# 保存原始的路径
_original_get_project_root = path_guard.PathGuard.get_project_root

def _sandbox_project_root():
    return PROJECT_ROOT / "sandbox" / "test_storage"

# 重写路径
path_guard.PathGuard.get_project_root = _sandbox_project_root

from core.logger import Logger
from core.state_manager import StateManager
from engines.raw.parser_tdx import parse_min5_txt_file
from engines.raw.min60_resampler import resample_min5_to_min60
from engines.raw.raw_validator import validate_dataframe

# 重设 logger
logger = Logger.get_logger("test_min60", "sandbox")


def test_min60_rebuild(num_files: int = 20):
    """
    测试 min60 数据重建
    
    Args:
        num_files: 测试的文件数量
    """
    logger.info("=" * 60)
    logger.info("测试 min60 数据重建")
    logger.info("=" * 60)
    
    # 获取源文件
    tdx_5min_dir = Path("/home/falltree/tdxraw/5min")
    txt_files = list(tdx_5min_dir.glob("*.txt"))[:num_files]
    
    logger.info(f"找到 {len(txt_files)} 个 min5 文件进行测试")
    
    if len(txt_files) == 0:
        logger.error("没有找到测试文件")
        return False
    
    # 测试单个文件解析
    logger.info("\n步骤 1/5: 解析 min5 文件...")
    test_df = parse_min5_txt_file(txt_files[0])
    
    if test_df is None:
        logger.error("无法解析测试文件")
        return False
    
    logger.info(f"单个文件解析成功，共 {len(test_df)} 条记录")
    
    # 并行处理
    logger.info("\n步骤 2/5: 并行解析多个文件...")
    with mp.Pool(processes=min(mp.cpu_count(), 4)) as pool:
        min5_dfs = pool.map(parse_min5_txt_file, txt_files)
    
    valid_dfs = [df for df in min5_dfs if df is not None and len(df) > 0]
    logger.info(f"成功处理 {len(valid_dfs)} 个文件")
    
    if len(valid_dfs) == 0:
        logger.error("没有有效数据")
        return False
    
    # 合并
    logger.info("\n步骤 3/5: 合并数据...")
    combined_df = pl.concat(valid_dfs)
    logger.info(f"合并后共 {len(combined_df)} 条记录")
    
    # 重采样
    logger.info("\n步骤 4/5: 重采样为 60 分钟数据...")
    min60_df = resample_min5_to_min60(combined_df)
    
    if min60_df is None or len(min60_df) == 0:
        logger.error("重采样失败")
        return False
    
    logger.info(f"重采样成功，共 {len(min60_df)} 条 60 分钟记录")
    
    # 验证
    logger.info("\n步骤 5/5: 验证数据...")
    validation = validate_dataframe(min60_df, "min60")
    if not validation["valid"]:
        logger.error(f"验证失败: {validation['errors']}")
        return False
    
    if validation["warnings"]:
        for w in validation["warnings"]:
            logger.warning(w)
    
    logger.info("验证通过")
    
    # 查看数据范围
    if "datetime" in min60_df.columns:
        min_date = min60_df["datetime"].min()
        max_date = min60_df["datetime"].max()
        logger.info(f"\n数据时间范围: {min_date} 到 {max_date}")
        logger.info(f"股票数量: {min60_df['symbol'].n_unique()}")
    
    # 保存测试结果到 sandbox
    test_output = PROJECT_ROOT / "sandbox" / "test_output"
    test_output.mkdir(parents=True, exist_ok=True)
    
    output_file = test_output / "test_min60_data.parquet"
    min60_df.write_parquet(output_file)
    
    logger.info(f"\n测试结果已保存到: {output_file}")
    logger.info(f"\n✅ 测试成功完成！")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试 min60 数据重建")
    parser.add_argument("--num-files", type=int, default=20, help="测试文件数量")
    
    args = parser.parse_args()
    
    success = test_min60_rebuild(args.num_files)
    sys.exit(0 if success else 1)
