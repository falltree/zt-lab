"""
Raw Validator - 原始数据验证器
验证原始数据的完整性和质量
"""
from pathlib import Path
from typing import Dict, List, Optional
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("raw_validator", "datahub")


def validate_dataframe(df: pl.DataFrame, freq: str = "daily") -> Dict:
    """
    验证DataFrame数据质量
    
    Args:
        df: 数据DataFrame
        freq: 频率
        
    Returns:
        验证结果字典
    """
    result = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }
    
    if df is None or len(df) == 0:
        result["valid"] = False
        result["errors"].append("DataFrame is empty")
        return result
    
    # 检查必需列
    date_col = 'date' if freq == 'daily' else 'datetime'
    required_cols = [date_col, 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
    
    for col in required_cols:
        if col not in df.columns:
            result["valid"] = False
            result["errors"].append(f"Missing required column: {col}")
    
    if not result["valid"]:
        return result
    
    # 统计信息
    result["stats"]["row_count"] = len(df)
    result["stats"]["symbol_count"] = df['symbol'].n_unique()
    
    # 检查价格合理性
    price_cols = ['open', 'high', 'low', 'close']
    for col in price_cols:
        null_count = df[col].null_count()
        if null_count > 0:
            result["warnings"].append(f"Column {col} has {null_count} null values")
        
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            result["warnings"].append(f"Column {col} has {neg_count} negative values")
    
    # 检查OHLC逻辑
    invalid_ohlc = (
        (df['high'] < df['low']) |
        (df['high'] < df['open']) |
        (df['high'] < df['close']) |
        (df['low'] > df['open']) |
        (df['low'] > df['close'])
    ).sum()
    
    if invalid_ohlc > 0:
        result["warnings"].append(f"Found {invalid_ohlc} invalid OHLC records")
    
    # 检查成交量
    zero_volume = (df['volume'] == 0).sum()
    if zero_volume > 0:
        result["warnings"].append(f"Found {zero_volume} zero volume records")
    
    # 检查日期排序
    if freq == 'daily':
        sorted_df = df.sort(['symbol', 'date'])
        if not df.equals(sorted_df):
            result["warnings"].append("DataFrame is not sorted by symbol and date")
    else:
        sorted_df = df.sort(['symbol', 'datetime'])
        if not df.equals(sorted_df):
            result["warnings"].append("DataFrame is not sorted by symbol and datetime")
    
    return result


def validate_storage(freq: str = "daily") -> Dict:
    """
    验证存储中的数据
    
    Args:
        freq: 频率
        
    Returns:
        验证结果
    """
    result = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "files_checked": 0
    }
    
    try:
        storage_path = PathGuard.get_raw_path(freq)
        parquet_files = list(Path(storage_path).glob("**/*.parquet"))
        
        result["files_checked"] = len(parquet_files)
        
        if len(parquet_files) == 0:
            result["warnings"].append("No parquet files found")
        
        # 检查每个文件
        for file in parquet_files[:5]:  # 只检查前5个文件
            try:
                df = pl.read_parquet(file)
                file_result = validate_dataframe(df, freq)
                result["errors"].extend([f"{file.name}: {e}" for e in file_result["errors"]])
                result["warnings"].extend([f"{file.name}: {w}" for w in file_result["warnings"]])
                if not file_result["valid"]:
                    result["valid"] = False
            except Exception as e:
                result["warnings"].append(f"Error reading {file.name}: {e}")
        
        if result["errors"]:
            result["valid"] = False
        
        return result
    
    except Exception as e:
        logger.error(f"Error validating storage: {e}")
        result["valid"] = False
        result["errors"].append(str(e))
        return result
