"""
Factor Validator - 因子验证器
验证因子数据的完整性和质量
"""
from typing import Dict, List, Optional, Any
import polars as pl
from pathlib import Path
from datetime import date

from core.path_guard import PathGuard
from core.logger import Logger


class FactorValidator:
    """
    因子数据验证器
    检查因子数据的完整性、质量和一致性
    """
    
    def __init__(self):
        self.logger = Logger.get_logger("factor_validator", "datahub")
    
    @staticmethod
    def validate_storage(freq: str = "daily") -> Dict[str, Any]:
        """
        验证存储中的因子数据
        
        Args:
            freq: 频率
            
        Returns:
            验证结果
        """
        logger = Logger.get_logger("factor_validator", "datahub")
        logger.info(f"Validating {freq} factor storage...")
        
        result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "stats": {}
        }
        
        try:
            factor_path = PathGuard.get_factor_path(freq)
            
            if not factor_path.exists():
                result["valid"] = False
                result["errors"].append(f"Factor directory not found: {factor_path}")
                return result
            
            # 检查分区目录
            partitions = sorted(factor_path.glob("year=*/month=*"))
            if not partitions:
                result["warnings"].append("No factor partitions found")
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
                result["errors"].append("No factor records found")
            
            if result["valid"]:
                logger.info(f"✅ {freq} factor validation passed: {total_records} records in {len(partitions)} partitions")
            else:
                logger.warning(f"⚠️ {freq} factor validation issues found")
            
        except Exception as e:
            result["valid"] = False
            result["errors"].append(f"Validation error: {str(e)}")
            logger.error(f"Factor validation error: {str(e)}")
        
        return result
    
    def validate_daily(self, start_date: Optional[date] = None, end_date: Optional[date] = None) -> Dict[str, Any]:
        """
        验证日线因子数据
        """
        self.logger.info("Validating daily factors...")
        
        results = {
            "passed": True,
            "issues": [],
            "stats": {}
        }
        
        try:
            # 检查数据文件是否存在
            factor_path = PathGuard.get_factor_path("daily")
            
            if not factor_path.exists():
                results["passed"] = False
                results["issues"].append(f"Factor directory not found: {factor_path}")
                return results
            
            # 检查分区目录
            partitions = list(factor_path.glob("year=*/month=*"))
            if not partitions:
                results["passed"] = False
                results["issues"].append("No factor partitions found")
                return results
            
            # 统计文件数量
            total_files = 0
            total_records = 0
            
            for partition in partitions:
                parquet_files = list(partition.glob("*.parquet"))
                total_files += len(parquet_files)
                
                for file in parquet_files:
                    try:
                        df = PathGuard.read_parquet(file)
                        total_records += len(df)
                    except Exception as e:
                        results["issues"].append(f"Error reading {file}: {str(e)}")
            
            results["stats"]["partitions"] = len(partitions)
            results["stats"]["files"] = total_files
            results["stats"]["records"] = total_records
            
            # 检查必要列
            if total_records > 0:
                # 读取第一个有效文件检查列
                for partition in partitions:
                    for file in partition.glob("*.parquet"):
                        try:
                            df = PathGuard.read_parquet(file)
                            required_columns = ["symbol", "date", "close"]
                            missing_columns = [col for col in required_columns if col not in df.columns]
                            
                            if missing_columns:
                                results["passed"] = False
                                results["issues"].append(f"Missing required columns: {missing_columns}")
                            
                            break
                        except:
                            continue
                    break
            
            if results["passed"]:
                self.logger.info(f"Daily factors validated: {total_records} records")
            else:
                self.logger.warning(f"Daily factor validation failed: {results['issues']}")
                
        except Exception as e:
            results["passed"] = False
            results["issues"].append(f"Validation error: {str(e)}")
            self.logger.error(f"Factor validation error: {str(e)}")
        
        return results
    
    def validate_min60(self, start_date: Optional[date] = None, end_date: Optional[date] = None) -> Dict[str, Any]:
        """
        验证60分钟因子数据
        """
        self.logger.info("Validating min60 factors...")
        
        results = {
            "passed": True,
            "issues": [],
            "stats": {}
        }
        
        try:
            factor_path = PathGuard.get_factor_path("min60")
            
            if not factor_path.exists():
                results["issues"].append(f"Min60 factor directory not found: {factor_path}")
                results["passed"] = True  # 分钟数据可选
                return results
            
            # 检查分区
            partitions = list(factor_path.glob("year=*/month=*"))
            total_files = 0
            total_records = 0
            
            for partition in partitions:
                parquet_files = list(partition.glob("*.parquet"))
                total_files += len(parquet_files)
                for file in parquet_files:
                    try:
                        df = PathGuard.read_parquet(file)
                        total_records += len(df)
                    except Exception as e:
                        results["issues"].append(f"Error reading {file}: {str(e)}")
            
            results["stats"]["partitions"] = len(partitions)
            results["stats"]["files"] = total_files
            results["stats"]["records"] = total_records
            
            self.logger.info(f"Min60 factors validated: {total_records} records")
            
        except Exception as e:
            results["issues"].append(f"Min60 validation error: {str(e)}")
        
        return results
    
    def validate_factor(self, factor_name: str, freq: str = "daily") -> Dict[str, Any]:
        """
        验证特定因子
        """
        self.logger.info(f"Validating factor: {factor_name} ({freq})")
        
        results = {
            "passed": True,
            "factor": factor_name,
            "issues": []
        }
        
        # 检查因子是否已注册
        if not FactorRegistry.validate(factor_name):
            results["passed"] = False
            results["issues"].append(f"Factor not registered: {factor_name}")
            return results
        
        # 检查数据文件中是否有该因子
        try:
            factor_path = PathGuard.get_factor_path(freq)
            partitions = list(factor_path.glob("year=*/month=*"))
            
            found = False
            for partition in partitions:
                for file in partition.glob("*.parquet"):
                    try:
                        df = PathGuard.read_parquet(file)
                        if factor_name in df.columns:
                            found = True
                            break
                    except:
                        continue
                if found:
                    break
            
            if not found:
                results["issues"].append(f"Factor {factor_name} not found in data")
        
        except Exception as e:
            results["passed"] = False
            results["issues"].append(f"Validation error: {str(e)}")
        
        return results
