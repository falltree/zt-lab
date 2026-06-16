#!/usr/bin/env python3
"""检查各数据类型的实际最新日期"""
import sys
from pathlib import Path
import polars as pl
from datetime import date

sys.path.insert(0, str(Path(__file__).parent))

from core.path_guard import PathGuard


def get_daily_latest_date(data_type: str) -> date:
    """检查日线数据的最新日期"""
    if data_type == "raw":
        path = PathGuard.get_raw_path("daily")
        time_col = "date"
    elif data_type == "factor":
        path = PathGuard.get_factor_path("daily")
        time_col = "date"
    elif data_type == "cs":
        path = PathGuard.get_cs_path("daily")
        time_col = "date"
    else:
        return None

    latest_date = None

    # 检查最新的年份
    for year_dir in sorted(path.glob("year=*"), reverse=True):
        for month_dir in sorted(year_dir.glob("month=*"), reverse=True):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    df = pl.read_parquet(data_file, columns=[time_col])
                    if len(df) > 0:
                        col_data = df[time_col]
                        # 处理不同类型的日期
                        if hasattr(col_data.dtype, "is_date") and col_data.dtype.is_date():
                            max_date = col_data.max()
                        elif hasattr(col_data.dtype, "is_datetime") and col_data.dtype.is_datetime():
                            max_date = col_data.dt.date().max()
                        else:
                            # 尝试字符串转日期
                            max_date = col_data.max()
                        
                        if max_date:
                            if isinstance(max_date, str):
                                max_date = date.fromisoformat(max_date)
                            if isinstance(max_date, datetime):
                                max_date = max_date.date()
                            
                            latest_date = max_date
                            return latest_date
                except Exception as e:
                    continue

    return latest_date


def get_min60_latest_date(data_type: str) -> date:
    """检查60分钟数据的最新日期"""
    if data_type == "raw":
        path = PathGuard.get_raw_path("min60")
        time_col = "datetime"
    elif data_type == "factor":
        path = PathGuard.get_factor_path("min60")
        time_col = "datetime"
    elif data_type == "cs":
        path = PathGuard.get_cs_path("min60")
        time_col = "datetime"
    else:
        return None

    latest_date = None

    # 检查最新的年份
    for year_dir in sorted(path.glob("year=*"), reverse=True):
        for month_dir in sorted(year_dir.glob("month=*"), reverse=True):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    df = pl.read_parquet(data_file, columns=[time_col])
                    if len(df) > 0:
                        col_data = df[time_col]
                        if hasattr(col_data.dtype, "is_datetime") and col_data.dtype.is_datetime():
                            max_datetime = col_data.max()
                            if max_datetime:
                                latest_date = max_datetime.date()
                                return latest_date
                except Exception as e:
                    continue

    return latest_date


print("=== 检查各数据类型最新日期 ===")

raw_daily_date = get_daily_latest_date("raw")
factor_daily_date = get_daily_latest_date("factor")
cs_daily_date = get_daily_latest_date("cs")

raw_min60_date = get_min60_latest_date("raw")
factor_min60_date = get_min60_latest_date("factor")
cs_min60_date = get_min60_latest_date("cs")

print(f"raw_daily:    {raw_daily_date}")
print(f"factor_daily: {factor_daily_date}")
print(f"cs_daily:     {cs_daily_date}")
print(f"raw_min60:    {raw_min60_date}")
print(f"factor_min60: {factor_min60_date}")
print(f"cs_min60:     {cs_min60_date}")
