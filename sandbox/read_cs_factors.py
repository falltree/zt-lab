#!/usr/bin/env python3
"""
从日线CS缓存中随机选择2个股票（上海、深圳各一个），读取它们在2026-05-22的33个因子数据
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


def read_cs_data(target_date: date):
    """从CS缓存读取指定日期的数据"""
    cs_path = project_root / "storage" / "cs" / "daily" / f"year={target_date.year}" / f"month={target_date.month:02d}" / "data.parquet"
    
    if not cs_path.exists():
        raise FileNotFoundError(f"CS数据不存在: {cs_path}")
    
    df = pl.read_parquet(cs_path)
    df = df.filter(pl.col("date") == target_date)
    
    return df


def select_stocks(df: pl.DataFrame):
    """随机选择上海和深圳各一个股票"""
    # 筛选有完整数据的股票
    valid_df = df.filter(pl.col("symbol").is_not_null())
    symbols = valid_df["symbol"].to_list()
    
    # 分开上海和深圳股票
    sh_symbols = [s for s in symbols if s.startswith("6") and len(s) == 6]
    sz_symbols = [s for s in symbols if s.startswith("0") or s.startswith("3") and len(s) == 6]
    
    # 随机选择
    random.shuffle(sh_symbols)
    random.shuffle(sz_symbols)
    
    sh_stock = sh_symbols[0] if sh_symbols else None
    sz_stock = sz_symbols[0] if sz_symbols else None
    
    return sh_stock, sz_stock


def display_factors(df: pl.DataFrame, sh_stock: str, sz_stock: str):
    """显示33个因子的对比表格"""
    print("=" * 100)
    print(f"📊 2026-05-22 因子对比 - 上海 {sh_stock} vs 深圳 {sz_stock}")
    print("=" * 100)
    
    # 获取两只股票的数据
    sh_df = df.filter(pl.col("symbol") == sh_stock).to_dicts()[0]
    sz_df = df.filter(pl.col("symbol") == sz_stock).to_dicts()[0]
    
    print(f"\n| {'因子':<15} | 上海 {sh_stock:<10} | 深圳 {sz_stock:<10} |")
    print(f"|{'-'*17}|{'-'*17}|{'-'*17}|")
    
    # 按因子组显示
    for group_name, factors in FACTOR_GROUPS.items():
        print(f"\n| {group_name:<15} | {' ':<15} | {' ':<15} |")
        
        for factor in factors:
            sh_value = sh_df.get(factor, "N/A")
            sz_value = sz_df.get(factor, "N/A")
            
            # 格式化数值
            def format_val(v):
                if isinstance(v, float):
                    if abs(v) < 0.0001:
                        return f"{v:.6f}"
                    elif abs(v) < 100:
                        return f"{v:.6f}"
                    else:
                        return f"{v:.2f}"
                return str(v)
            
            print(f"| {factor:<15} | {format_val(sh_value):<15} | {format_val(sz_value):<15} |")
    
    print("\n" + "=" * 100)


if __name__ == "__main__":
    target_date = date(2026, 5, 22)
    
    print("🔍 从CS缓存读取数据...")
    df = read_cs_data(target_date)
    print(f"✅ 数据读取完成，共 {len(df)} 只股票\n")
    
    print("🎯 随机选择上海、深圳各一个股票...")
    sh_stock, sz_stock = select_stocks(df)
    
    if not sh_stock or not sz_stock:
        print("❌ 找不到足够的股票")
        sys.exit(1)
    
    print(f"✅ 选择完成 - 上海: {sh_stock}, 深圳: {sz_stock}\n")
    
    display_factors(df, sh_stock, sz_stock)
