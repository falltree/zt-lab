#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从已保存的parquet加载CS数据
"""
import os
import polars as pl
from engines.raw_modules.config_loader import get_config


def register():
    return {
        "name": "cs_loader",
        "priority": 5,
        "run": run
    }


def run(config=None):
    """从parquet加载CS数据"""
    if config is None:
        config = get_config()
    
    cs_path = os.path.join(config['storage']['raw_path'], '..', 'cs', 'daily')
    
    if not os.path.exists(cs_path):
        print("[CS_LOADER] No CS data found")
        return None
    
    # 查找所有parquet文件
    parquet_files = []
    for root, dirs, files in os.walk(cs_path):
        for file in files:
            if file.endswith('.parquet'):
                parquet_files.append(os.path.join(root, file))
    
    if not parquet_files:
        print("[CS_LOADER] No parquet files found")
        return None
    
    # 加载所有文件
    dfs = []
    for file in sorted(parquet_files):
        try:
            df = pl.read_parquet(file)
            dfs.append(df)
        except Exception as e:
            print(f"[CS_LOADER] Error reading {file}: {e}")
    
    if dfs:
        df = pl.concat(dfs)
        print(f"[CS_LOADER] Loaded {len(df)} records from {len(dfs)} files")
        return df
    else:
        return None
