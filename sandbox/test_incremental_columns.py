#!/usr/bin/env python3
"""检查增量加载代码生成的数据列"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl
from datetime import datetime, date
from engines.raw.incremental_loader import parse_txt_file
import os

# 解析一个小的示例文件看看
txt_path = "/home/falltree/tdxraw/daily/sz000001.txt"
if os.path.exists(txt_path):
    df = parse_txt_file(txt_path, "000001")
    print("parse_txt_file 生成的列:")
    print(df.columns)
    print("")
    # 添加 year 和 month
    time_col = "date"
    df = df.with_columns([
        pl.col(time_col).dt.year().alias("year"),
        pl.col(time_col).dt.month().alias("month")
    ])
    print("添加 year 和 month 后的列:")
    print(df.columns)
    print("")
