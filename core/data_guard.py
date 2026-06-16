#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据校验系统 - 自动检测数据异常
"""

import polars as pl


class DataGuard:
    def validate(self, df: pl.DataFrame):
        if df.height < 100000:
            raise Exception(f"数据量异常: {df.height} 条，预期大于 100000")

        # 检查RSI范围
        if "a_rsi" in df.columns:
            rmin = df.select(pl.col("a_rsi").min()).item()
            rmax = df.select(pl.col("a_rsi").max()).item()

            if rmin < 0 or rmax > 100:
                raise Exception(f"RSI异常: [{rmin}, {rmax}]，预期 [0, 100]")

        # 检查每个交易日的股票数量
        if "date" in df.columns:
            counts = df.group_by("date").len()
            min_count = counts.select(pl.col("len").min()).item()

            if min_count < 3000:
                raise Exception(f"股票数量异常: 最小 {min_count}，预期大于 3000")

        print("[GUARD] ✅ 数据正常")
