"""
测试 2022 年 60 分钟数据重建功能
只处理小部分股票，只筛选 2022 年数据
"""
import sys
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import polars as pl
import multiprocessing as mp

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from core.logger import Logger
from core.snapshot import Snapshot
from core.state_manager import StateManager
from engines.raw.min60_resampler import resample_min5_to_min60
from engines.raw.raw_validator import validate_dataframe

logger = Logger.get_logger("test_min60_rebuild", "sandbox")


def parse_min5_txt_file_2022(file_path: Path) -> Optional[pl.DataFrame]:
    """
    解析5分钟TXT文件，并只保留2022年的数据
    
    Args:
        file_path: 文件路径
    
    Returns:
        Polars DataFrame
    """
    return parse_min5_txt_file_filtered(file_path, 2022)


def parse_min5_txt_file_filtered(file_path: Path, target_year: int) -> Optional[pl.DataFrame]:
    """
    解析5分钟TXT文件，并只保留目标年份的数据
    
    Args:
        file_path: 文件路径
        target_year: 目标年份
    
    Returns:
        Polars DataFrame
    """
    try:
        with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        if len(lines) < 3:
            return None
        
        first_line = lines[0].strip()
        code_match = re.search(r'(\d{6})', first_line)
        if not code_match:
            return None
        
        stock_code = code_match.group(1)
        
        data = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            
            fields = line.split()
            if len(fields) < 8:
                continue
            
            try:
                date_str = fields[0]
                time_str = fields[1]
                
                date_parts = date_str.split('/')
                if len(date_parts) != 3:
                    continue
                
                year = int(date_parts[0])
                if year != target_year:
                    continue
                
                month = int(date_parts[1])
                day = int(date_parts[2])
                
                if len(time_str) == 4:
                    hour = int(time_str[:2])
                    minute = int(time_str[2:])
                elif ':' in time_str:
                    time_parts = time_str.split(':')
                    hour = int(time_parts[0])
                    minute = int(time_parts[1])
                else:
                    continue
                
                dt = datetime(year, month, day, hour, minute)
                
                open_price = float(fields[2])
                high_price = float(fields[3])
                low_price = float(fields[4])
                close_price = float(fields[5])
                volume = int(fields[6]) * 100
                amount = float(fields[7])
                
                data.append({
                    'datetime': dt,
                    'symbol': stock_code,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            except (ValueError, IndexError):
                continue
        
        if not data:
            return None
        
        return pl.DataFrame(data)
    
    except Exception as e:
        logger.error(f"Error parsing min5 TXT file {file_path}: {e}")
        return None


def test_rebuild_min60_2022(num_stocks: int = 10):
    """
    测试重建2022年60分钟数据
    
    Args:
        num_stocks: 处理的股票数量
    """
    logger.info(f"开始测试2022年60分钟数据重建，处理 {num_stocks} 只股票")
    
    with ExecutionGuard.enter("test"):
        try:
            # 获取源文件
            source_path = PathGuard.get_tdx_raw_path("5min")
            txt_files = list(Path(source_path).glob("*.txt"))
            txt_files = txt_files[:num_stocks]  # 只处理前n个文件，快速测试
            logger.info(f"找到 {len(txt_files)} 个5分钟文件")
            
            if len(txt_files) == 0:
                logger.warning("没有找到TXT文件")
                return False
            
            # 并行处理5分钟数据
            logger.info("开始解析5分钟数据...")
            with mp.Pool(processes=min(mp.cpu_count(), 4)) as pool:
                min5_dfs = pool.map(parse_min5_txt_file_2022, txt_files)
            
            # 合并有效数据
            valid_min5_dfs = [df for df in min5_dfs if df is not None and len(df) > 0]
            logger.info(f"成功处理 {len(valid_min5_dfs)} 个文件")
            
            if len(valid_min5_dfs) == 0:
                logger.error("没有处理到有效数据")
                return False
            
            # 合并5分钟数据
            logger.info("合并数据...")
            combined_min5_df = pl.concat(valid_min5_dfs)
            logger.info(f"合并后5分钟数据共 {len(combined_min5_df)} 条")
            
            # 重采样为60分钟
            logger.info("重采样为60分钟数据...")
            min60_df = resample_min5_to_min60(combined_min5_df)
            
            if min60_df is None or len(min60_df) == 0:
                logger.error("没有生成60分钟数据")
                return False
            
            logger.info(f"重采样后60分钟数据共 {len(min60_df)} 条")
            
            # 验证
            logger.info("验证数据...")
            validation_result = validate_dataframe(min60_df, "min60")
            if not validation_result["valid"]:
                logger.error(f"验证失败: {validation_result['errors']}")
                return False
            
            if validation_result["warnings"]:
                for warning in validation_result["warnings"]:
                    logger.warning(warning)
            
            # 临时保存到sandbox目录
            logger.info("保存测试数据到sandbox目录...")
            output_path = PathGuard.get_project_root() / "sandbox" / "test_output" / "min60_2022"
            PathGuard.ensure_dir(output_path)
            
            min60_df = min60_df.with_columns([
                pl.col('date').dt.year().alias('year'),
                pl.col('date').dt.month().alias('month')
            ])
            
            for (year, month), group in min60_df.group_by(['year', 'month']):
                partition_path = output_path / f"year={year}" / f"month={month:02d}"
                PathGuard.ensure_dir(partition_path)
                group.write_parquet(partition_path / "data.parquet")
            
            logger.info("测试成功！")
            return True
            
        except Exception as e:
            logger.error(f"测试失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False


if __name__ == "__main__":
    print("=" * 80)
    print("测试2022年60分钟数据重建")
    print("=" * 80)
    success = test_rebuild_min60_2022(num_stocks=20)
    print()
    if success:
        print("✅ 测试成功完成！")
    else:
        print("❌ 测试失败")
    print()
