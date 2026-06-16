"""
CS Validator - 横截面数据验证器
验证横截面数据的质量和完整性
"""
from typing import Dict, List, Optional, Any
import polars as pl
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("cs_validator", "datahub")


class CSValidator:
    """
    横截面数据验证器
    """
    
    @staticmethod
    def validate_storage(freq: str = "daily") -> Dict[str, Any]:
        """
        验证存储中的横截面数据
        
        Args:
            freq: 频率
            
        Returns:
            验证结果
        """
        logger.info(f"Validating {freq} CS storage...")
        
        result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "stats": {}
        }
        
        try:
            cs_path = PathGuard.get_cs_path(freq)
            
            if not cs_path.exists():
                result["valid"] = False
                result["errors"].append(f"CS directory not found: {cs_path}")
                return result
            
            # 检查分区目录
            partitions = sorted(cs_path.glob("year=*/month=*"))
            if not partitions:
                result["warnings"].append("No CS partitions found")
                return result
            
            total_files = 0
            total_records = 0
            sample_columns = None
            
            for i, partition in enumerate(partitions[:10]):  # 只检查前10个分区
                parquet_files = list(partition.glob("*.parquet"))
                total_files += len(parquet_files)
                
                for file in parquet_files:
                    try:
                        df = pl.read_parquet(file)
                        total_records += len(df)
                        
                        if sample_columns is None:
                            sample_columns = df.columns
                            # 检查必要列
                            required_cols = ['symbol']
                            if freq == 'daily':
                                required_cols.append('date')
                            else:
                                required_cols.append('datetime')
                                required_cols.append('session')
                            
                            missing_cols = [col for col in required_cols if col not in sample_columns]
                            if missing_cols:
                                result["warnings"].append(f"Missing columns in {file.name}: {missing_cols}")
                    
                    except Exception as e:
                        result["warnings"].append(f"Error reading {file}: {str(e)}")
            
            result["stats"]["partitions"] = len(partitions)
            result["stats"]["files"] = total_files
            result["stats"]["records"] = total_records
            
            if total_records == 0:
                result["valid"] = False
                result["errors"].append("No CS records found")
            
            if result["valid"]:
                logger.info(f"✅ {freq} CS validation passed: {total_records} records in {len(partitions)} partitions")
            else:
                logger.warning(f"⚠️ {freq} CS validation issues found")
            
        except Exception as e:
            result["valid"] = False
            result["errors"].append(f"Validation error: {str(e)}")
            logger.error(f"CS validation error: {str(e)}")
        
        return result
    
    @staticmethod
    def validate(df: pl.DataFrame) -> Dict:
        """
        验证横截面数据
        
        Args:
            df: 横截面数据
            
        Returns:
            验证结果字典
        """
        result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }
        
        if df is None or len(df) == 0:
            result['valid'] = False
            result['errors'].append("DataFrame is empty")
            return result
        
        # 基本信息
        result['stats']['row_count'] = len(df)
        result['stats']['symbol_count'] = df['symbol'].n_unique() if 'symbol' in df.columns else 0
        result['stats']['columns'] = df.columns
        
        # 检查必需列
        required_cols = ['date', 'symbol']
        for col in required_cols:
            if col not in df.columns:
                result['valid'] = False
                result['errors'].append(f"Missing required column: {col}")
        
        if not result['valid']:
            return result
        
        # 检查因子列
        factor_cols = [c for c in df.columns if c not in required_cols + ['year', 'month']]
        if not factor_cols:
            result['warnings'].append("No factor columns found")
        
        # 检查缺失值
        for col in factor_cols[:10]:  # 只检查前10个
            null_count = df[col].null_count()
            if null_count > 0:
                pct = null_count / len(df) * 100
                if pct > 50:
                    result['warnings'].append(f"Column {col} has {pct:.1f}% null values")
        
        # 检查异常值
        for col in factor_cols[:5]:  # 只检查前5个
            if df[col].dtype in [pl.Float64, pl.Float32]:
                inf_count = df.filter(pl.col(col).is_infinite()).height
                if inf_count > 0:
                    result['warnings'].append(f"Column {col} has {inf_count} infinite values")
        
        return result
    
    @staticmethod
    def validate_by_date(df: pl.DataFrame, date_col: str = 'date') -> Dict:
        """
        按日期验证
        
        Args:
            df: 横截面数据
            date_col: 日期列名
            
        Returns:
            验证结果
        """
        result = {
            'valid': True,
            'warnings': [],
            'dates': []
        }
        
        dates = df[date_col].unique().sort()
        result['dates'] = dates.to_list()
        
        # 检查每天的股票数量
        for d in dates[:5]:  # 只检查前5天
            count = df.filter(pl.col(date_col) == d).height
            if count < 100:
                result['warnings'].append(f"Date {d} has only {count} symbols")
        
        return result
