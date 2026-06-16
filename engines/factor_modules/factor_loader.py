#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从已保存的parquet加载因子数据
"""
import os
import polars as pl
from engines.raw_modules.config_loader import get_config


def register():
    return {
        "name": "factor_loader",
        "priority": 5,
        "run": run
    }


def run(config=None):
    """从parquet加载因子数据"""
    if config is None:
        config = get_config()
    
    factors_path = os.path.join(config['storage']['raw_path'], '..', 'factors', 'daily')
    
    if not os.path.exists(factors_path):
        print("[FACTOR_LOADER] No factor data found")
        return None
    
    # 查找所有parquet文件
    parquet_files = []
    for root, dirs, files in os.walk(factors_path):
        for file in files:
            if file.endswith('.parquet'):
                parquet_files.append(os.path.join(root, file))
    
    if not parquet_files:
        print("[FACTOR_LOADER] No parquet files found")
        return None
    
    # 加载所有文件
    dfs = []
    for file in sorted(parquet_files):
        try:
            df = pl.read_parquet(file)
            dfs.append(df)
        except Exception as e:
            print(f"[FACTOR_LOADER] Error reading {file}: {e}")
    
    if dfs:
        df = pl.concat(dfs)
        print(f"[FACTOR_LOADER] Loaded {len(df)} records from {len(dfs)} files")
        return df
    else:
        return None
