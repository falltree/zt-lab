"""
测试 MACD 语法
"""
import polars as pl

# 创建测试数据
df = pl.DataFrame({
    'close': [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
})

print("原始数据:")
print(df)

# 测试 EMA
df = df.with_columns([
    pl.col("close").ewm_mean(span=12).alias("ema12"),
    pl.col("close").ewm_mean(span=26).alias("ema26"),
])
print("\n添加 EMA:")
print(df)

# 添加 DIF
df = df.with_columns([
    (pl.col("ema12") - pl.col("ema26")).alias("dif"),
])
print("\n添加 DIF:")
print(df)

# 添加 DEA
df = df.with_columns([
    pl.col("dif").ewm_mean(span=9).alias("dea"),
])
print("\n添加 DEA:")
print(df)

# 添加 MACD
df = df.with_columns([
    (2 * (pl.col("dif") - pl.col("dea"))).alias("macd"),
])
print("\n添加 MACD:")
print(df)
