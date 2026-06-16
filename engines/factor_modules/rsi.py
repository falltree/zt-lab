#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RSI因子模块
"""
import polars as pl


def register():
    return {
        "name": "rsi",
        "priority": 50,
        "run": run
    }


def run(df):
    """计算RSI因子"""
    if df is None:
        return None
    
    # 计算价格变化
    df = df.with_columns([
        pl.col("close").diff().over("symbol_index").alias("price_change")
    ])
    
    # 计算涨跌
    df = df.with_columns([
        pl.when(pl.col("price_change") > 0).then(pl.col("price_change")).otherwise(0).alias("gain"),
        pl.when(pl.col("price_change") < 0).then(-pl.col("price_change")).otherwise(0).alias("loss"),
    ])
    
    # 计算平均涨跌
    df = df.with_columns([
        pl.col("gain").rolling_mean(14).over("symbol_index").alias("avg_gain"),
        pl.col("loss").rolling_mean(14).over("symbol_index").alias("avg_loss"),
    ])
    
    # 计算RSI
    df = df.with_columns([
        (100 - (100 / (1 + pl.col("avg_gain") / pl.col("avg_loss")))).alias("a_rsi")
    ])
    
    # 清理临时列
    df = df.drop(["price_change", "gain", "loss", "avg_gain", "avg_loss"])
    
    print("[FACTOR_RSI] Calculated RSI factor")
    return df
