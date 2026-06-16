#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
横截面排序模块
"""
import polars as pl


def register():
    return {
        "name": "cs_rank",
        "priority": 80,
        "run": run
    }


def run(df):
    """计算横截面排序"""
    if df is None:
        return None
    
    # 获取所有a_开头的因子列
    factor_cols = [col for col in df.columns if col.startswith('a_')]
    
    rank_exprs = []
    for col in factor_cols:
        rank_exprs.append(
            pl.col(col).rank().over("date").alias(f"{col}_rank")
        )
    
    if rank_exprs:
        df = df.with_columns(rank_exprs)
        print(f"[CS_RANK] Calculated ranks for {len(rank_exprs)} factors")
    
    return df
