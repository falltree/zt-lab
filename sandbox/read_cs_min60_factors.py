#!/usr/bin/env python3
"""
从60分钟CS缓存中随机选择2个股票（上海、深圳各一个），显示它们在2026-05-22的4根60分钟K线的33个因子数据
"""
import random
import sys
from datetime import date
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import polars as pl

# 33个因子列表（分组）
FACTOR_GROUPS = {
    "DMI": ["pdi", "mdi", "adx"],
    "DXQR": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
    "ZLCC": ["zl1", "zl2", "zl3", "zl6", "zl12"],
    "RSI": ["rsi1", "rsi2", "rsi3"],
    "KDJ": ["k", "d", "j"],
    "VOL": ["vol", "mavol5", "mavol35"],
    "ADTM": ["adtm"],
    "BOLL": ["ub", "lb", "mb", "bb", "band_width"],
    "MACD": ["dif", "dea", "macd"],
    "CCI": ["cci"],
}


def read_cs_min60_data(target_date: date):
    """从60分钟CS缓存读取指定日期的数据"""
    cs_path = project_root / "storage" / "cs" / "min60" / f"year={target_date.year}" / f"month={target_date.month:02d}" / "data.parquet"
    
    if not cs_path.exists():
        raise FileNotFoundError(f"CS数据不存在: {cs_path}")
    
    df = pl.read_parquet(cs_path)
    df = df.filter(pl.col("date").dt.date() == target_date)
    
    return df


def select_stocks(df: pl.DataFrame):
    """随机选择上海和深圳各一个股票"""
    symbols = df["symbol"].unique().to_list()
    
    # 分开上海和深圳股票
    sh_symbols = [s for s in symbols if s.startswith("6") and len(s) == 6]
    sz_symbols = [s for s in symbols if s.startswith("0") or s.startswith("3") and len(s) == 6]
    
    # 随机选择
    random.shuffle(sh_symbols)
    random.shuffle(sz_symbols)
    
    sh_stock = sh_symbols[0] if sh_symbols else None
    sz_stock = sz_symbols[0] if sz_symbols else None
    
    return sh_stock, sz_stock


def get_time_labels(df: pl.DataFrame, symbol: str):
    """获取股票的4个60分钟K线时间标签"""
    stock_df = df.filter(pl.col("symbol") == symbol)
    times = stock_df.select(pl.col("date").dt.time().alias("time")).sort("time")["time"].to_list()
    return [str(t)[:5] for t in times]


def display_factor_table(df: pl.DataFrame, symbol: str, time_labels: list):
    """显示单个股票的因子表格"""
    print("=" * 120)
    print(f"📊 2026-05-22 60分钟因子数据 - {symbol}")
    print("=" * 120)
    
    # 获取股票数据
    stock_df = df.filter(pl.col("symbol") == symbol).sort("date")
    
    # 获取因子数据
    factor_rows = []
    for group_name, factors in FACTOR_GROUPS.items():
        factor_rows.append((group_name, None, None, None, None))  # 分组标题
        for factor in factors:
            values = stock_df.select(factor).to_numpy().flatten()
            factor_rows.append((factor, values[0], values[1], values[2], values[3]))
    
    # 打印表格
    print(f"\n| {'因子':<15} | {time_labels[0]:<15} | {time_labels[1]:<15} | {time_labels[2]:<15} | {time_labels[3]:<15} |")
    print(f"|{'-'*17}|{'-'*17}|{'-'*17}|{'-'*17}|{'-'*17}|")
    
    for row in factor_rows:
        factor_name = row[0]
        if row[1] is None:
            # 分组标题
            print(f"| {factor_name:<15} | {' ':<15} | {' ':<15} | {' ':<15} | {' ':<15} |")
        else:
            # 因子数据
            def format_val(v):
                if isinstance(v, float):
                    if abs(v) < 0.0001:
                        return f"{v:.6f}"
                    elif abs(v) < 100:
                        return f"{v:.6f}"
                    else:
                        return f"{v:.2f}"
                return str(v)
            
            print(f"| {factor_name:<15} | {format_val(row[1]):<15} | {format_val(row[2]):<15} | {format_val(row[3]):<15} | {format_val(row[4]):<15} |")
    
    print("\n" + "=" * 120)


if __name__ == "__main__":
    target_date = date(2026, 5, 22)
    
    print("🔍 从60分钟CS缓存读取数据...")
    df = read_cs_min60_data(target_date)
    print(f"✅ 数据读取完成，共 {len(df)} 条记录\n")
    
    print("🎯 随机选择上海、深圳各一个股票...")
    sh_stock, sz_stock = select_stocks(df)
    
    if not sh_stock or not sz_stock:
        print("❌ 找不到足够的股票")
        sys.exit(1)
    
    print(f"✅ 选择完成 - 上海: {sh_stock}, 深圳: {sz_stock}\n")
    
    # 显示上海股票的因子表
    print(f"📈 上海股票 {sh_stock}:")
    sh_times = get_time_labels(df, sh_stock)
    display_factor_table(df, sh_stock, sh_times)
    
    print("\n" + "="*120)
    print(" "*50 + "分割线")
    print("="*120 + "\n")
    
    # 显示深圳股票的因子表
    print(f"📈 深圳股票 {sz_stock}:")
    sz_times = get_time_labels(df, sz_stock)
    display_factor_table(df, sz_stock, sz_times)
