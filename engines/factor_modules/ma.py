#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
移动平均线因子模块
"""
import polars as pl


def register():
    return {
        "name": "ma",
        "priority": 50,
        "run": run
    }


def run(df):
    """计算MA因子"""
    if df is None:
        return None
    
    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol_index").alias("a_ma5"),
        pl.col("close").rolling_mean(10).over("symbol_index").alias("a_ma10"),
        pl.col("close").rolling_mean(20).over("symbol_index").alias("a_ma20"),
        pl.col("close").rolling_mean(60).over("symbol_index").alias("a_ma60"),
        pl.col("close").rolling_mean(120).over("symbol_index").alias("a_ma120"),
    ])
    
    print("[FACTOR_MA] Calculated MA factors")
    return df
