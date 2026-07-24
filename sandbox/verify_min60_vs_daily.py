#!/usr/bin/env python3
"""
验证生成的min60数据和通达信日线源数据的一致性
检查内容：
- 日线开盘价 == 当天第一根60分钟K线开盘价
- 日线收盘价 == 当天最后一根60分钟K线收盘价
- 日线最高价 == 当天所有60分钟K线最高价的最大值
- 日线最低价 == 当天所有60分钟K线最低价的最小值
"""
import os
import glob
import polars as pl
from pathlib import Path

# 配置
TDX_DAILY_PATH = Path("/home/falltree/tdxraw/daily")
MIN60_TEST_OUTPUT = Path("/home/falltree/zt-lab/sandbox/test_min60_correct")

def read_tdx_daily(symbol):
    """从通达信源读取日线数据"""
    # 找对应的txt文件
    txt_files = list(TDX_DAILY_PATH.glob(f"*{symbol}.txt"))
    if not txt_files:
        # 试试另一种格式
        txt_files = list(TDX_DAILY_PATH.glob(f"*{symbol}*.txt"))
    if not txt_files:
        return None
    
    txt_file = txt_files[0]
    
    try:
        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        if not data_lines:
            return None
        
        dates = []
        opens = []
        highs = []
        lows = []
        closes = []
        
        for line in data_lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) >= 7:
                try:
                    dates.append(parts[0])
                    opens.append(float(parts[1]))
                    highs.append(float(parts[2]))
                    lows.append(float(parts[3]))
                    closes.append(float(parts[4]))
                except:
                    continue
        
        df = pl.DataFrame({
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes
        })
        
        # 转换日期
        df = df.with_columns([
            pl.col("date").str.to_date("%Y/%m/%d")
        ])
        
        return df
    
    except Exception as e:
        print(f"⚠️  读取 {symbol} 日线失败: {e}")
        return None

def read_min60_data(symbol):
    """读取生成的min60数据"""
    # 读取所有分区文件
    all_dfs = []
    for year_dir in sorted(MIN60_TEST_OUTPUT.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            parquet_file = month_dir / "data.parquet"
            if parquet_file.exists():
                df = pl.read_parquet(parquet_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    # 合并
    df = pl.concat(all_dfs).sort("datetime")
    return df

def verify_single_stock(symbol):
    """验证单只股票"""
    print(f"\n{'='*80}")
    print(f"🔍 验证股票: {symbol}")
    print(f"{'='*80}")
    
    # 读取日线数据
    daily_df = read_tdx_daily(symbol)
    if daily_df is None or len(daily_df) == 0:
        print(f"❌ 无法读取 {symbol} 的日线数据")
        return False
    
    # 读取60分钟数据
    min60_df = read_min60_data(symbol)
    if min60_df is None or len(min60_df) == 0:
        print(f"❌ 无法读取 {symbol} 的60分钟数据")
        return False
    
    print(f"✅ 日线数据行数: {len(daily_df):,}")
    print(f"✅ 60分钟数据行数: {len(min60_df):,}")
    
    # 统计每天的60分钟数据
    min60_df = min60_df.with_columns([
        pl.col("datetime").dt.date().alias("date")
    ])
    
    # 按天聚合min60
    daily_from_min60 = min60_df.group_by("date").agg([
        pl.col("open").first().alias("min60_open"),
        pl.col("high").max().alias("min60_high"),
        pl.col("low").min().alias("min60_low"),
        pl.col("close").last().alias("min60_close")
    ]).sort("date")
    
    # 合并日线数据和从min60聚合的数据
    merged = daily_df.join(daily_from_min60, on="date", how="inner")
    
    if len(merged) == 0:
        print(f"❌ 没有交集的日期")
        return False
    
    print(f"📊 有数据交集的交易日数: {len(merged):,}")
    
    # 计算差异
    merged = merged.with_columns([
        (pl.col("open") - pl.col("min60_open")).abs().alias("diff_open"),
        (pl.col("high") - pl.col("min60_high")).abs().alias("diff_high"),
        (pl.col("low") - pl.col("min60_low")).abs().alias("diff_low"),
        (pl.col("close") - pl.col("min60_close")).abs().alias("diff_close")
    ])
    
    # 统计错误数量
    tolerance = 0.01  # 1分钱容错
    
    errors_open = len(merged.filter(pl.col("diff_open") > tolerance))
    errors_high = len(merged.filter(pl.col("diff_high") > tolerance))
    errors_low = len(merged.filter(pl.col("diff_low") > tolerance))
    errors_close = len(merged.filter(pl.col("diff_close") > tolerance))
    
    total_errors = errors_open + errors_high + errors_low + errors_close
    
    print(f"\n📈 一致性检查:")
    print(f"  开盘价不一致天数: {errors_open}/{len(merged)}")
    print(f"  最高价不一致天数: {errors_high}/{len(merged)}")
    print(f"  最低价不一致天数: {errors_low}/{len(merged)}")
    print(f"  收盘价不一致天数: {errors_close}/{len(merged)}")
    
    if total_errors == 0:
        print(f"\n✅✅✅ {symbol} 完全通过一致性检验！")
        return True
    else:
        print(f"\n❌❌❌ {symbol} 有 {total_errors} 个不一致的情况！")
        
        # 打印几个例子
        print("\n📝 不一致的例子（前5个）:")
        example_errors = merged.filter(
            (pl.col("diff_open") > tolerance) | 
            (pl.col("diff_high") > tolerance) | 
            (pl.col("diff_low") > tolerance) | 
            (pl.col("diff_close") > tolerance)
        ).head(5)
        
        for row in example_errors.iter_rows(named=True):
            print(f"  {row['date']}:")
            print(f"    日线:   O={row['open']}, H={row['high']}, L={row['low']}, C={row['close']}")
            print(f"    60分钟: O={row['min60_open']}, H={row['min60_high']}, L={row['min60_low']}, C={row['min60_close']}")
        
        return False

def main():
    """主验证函数"""
    print("="*80)
    print("验证60分钟数据和通达信日线源数据的一致性")
    print("="*80)
    
    # 读取所有有min60数据的股票
    all_symbols = set()
    for year_dir in sorted(MIN60_TEST_OUTPUT.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            parquet_file = month_dir / "data.parquet"
            if parquet_file.exists():
                df = pl.read_parquet(parquet_file)
                all_symbols.update(df["symbol"].unique().to_list())
    
    all_symbols = sorted(list(all_symbols))
    print(f"\n📊 共有 {len(all_symbols)} 只股票有60分钟数据")
    
    # 抽样验证
    sample_count = min(20, len(all_symbols))
    print(f"\n🎯 抽样验证 {sample_count} 只股票\n")
    
    passed = 0
    failed = 0
    
    for symbol in all_symbols[:sample_count]:
        success = verify_single_stock(symbol)
        if success:
            passed += 1
        else:
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"📊 汇总结果:")
    print(f"   通过: {passed} 只")
    print(f"   失败: {failed} 只")
    
    if failed == 0:
        print(f"\n✅✅✅ 所有抽样验证通过！")
        return True
    else:
        print(f"\n❌❌❌ 有 {failed} 只股票验证失败！")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
