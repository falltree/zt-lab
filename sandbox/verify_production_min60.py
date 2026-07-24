#!/usr/bin/env python3
"""
验证正式存储路径中的min60数据是否与5分钟源100%一致
"""
import os
import glob
import polars as pl
from pathlib import Path

from core.config_loader import ConfigLoader
cfg = ConfigLoader.load('paths')
TDX_MIN5_PATH = Path(cfg['tdx_raw']['min5'])
MIN60_STORAGE_PATH = Path(cfg['storage']['raw']['min60'])

def read_min5_data(txt_file):
    """读取5分钟数据"""
    try:
        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        if not data_lines:
            return None
        
        datetimes = []
        opens = []
        highs = []
        lows = []
        closes = []
        volumes = []
        amounts = []
        
        for line in data_lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) >= 8:
                try:
                    date_str = parts[0]
                    time_str = parts[1].strip().zfill(4)
                    hour = int(time_str[:2])
                    minute = int(time_str[2:4])
                    datetime_str = f"{date_str} {hour:02d}:{minute:02d}:00"
                    
                    datetimes.append(datetime_str)
                    opens.append(float(parts[2]))
                    highs.append(float(parts[3]))
                    lows.append(float(parts[4]))
                    closes.append(float(parts[5]))
                    volumes.append(int(parts[6]))
                    amounts.append(float(parts[7]))
                except:
                    continue
        
        if not datetimes:
            return None
        
        df = pl.DataFrame({
            "datetime": datetimes,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts
        })
        
        df = df.with_columns([
            pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
        ])
        
        df = df.sort("datetime")
        return df
    
    except Exception:
        return None

def manually_resample(min5_df):
    """手动按照规则重采样"""
    return min5_df.group_by_dynamic(
        "datetime",
        every="60m",
        start_by="datapoint"
    ).agg([
        pl.first("open").alias("expected_open"),
        pl.max("high").alias("expected_high"),
        pl.min("low").alias("expected_low"),
        pl.last("close").alias("expected_close"),
        pl.sum("volume").alias("expected_volume"),
        pl.sum("amount").alias("expected_amount")
    ])

def verify_single_stock(txt_file):
    """验证单只股票"""
    basename = os.path.basename(txt_file).replace(".txt", "")
    if "#" in basename:
        symbol = basename.split("#")[1]
    else:
        symbol = basename
    
    print(f"\n{'='*80}")
    print(f"🔍 验证股票: {symbol}")
    print(f"{'='*80}")
    
    min5_df = read_min5_data(txt_file)
    if min5_df is None or len(min5_df) == 0:
        print(f"❌ 无法读取5分钟数据")
        return False
    
    print(f"✅ 5分钟数据行数: {len(min5_df):,}")
    
    expected = manually_resample(min5_df)
    print(f"✅ 预期60分钟行数: {len(expected):,}")
    
    # 读取我们生成的
    actual_dfs = []
    for year_dir in sorted(MIN60_STORAGE_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            parquet_file = month_dir / "data.parquet"
            if parquet_file.exists():
                df = pl.read_parquet(parquet_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    actual_dfs.append(df)
    
    if not actual_dfs:
        print(f"❌ 没有找到该股票数据")
        return False
    
    actual = pl.concat(actual_dfs).sort("datetime")
    print(f"✅ 实际60分钟行数: {len(actual):,}")
    
    if len(expected) != len(actual):
        print(f"❌❌❌ 行数不匹配!")
        return False
    
    compare = expected.join(actual, on="datetime", how="inner")
    
    if len(compare) != len(expected):
        print(f"❌❌❌ datetime不匹配!")
        return False
    
    tolerance = 0.00001
    
    errors_open = len(compare.filter((pl.col("open") - pl.col("expected_open")).abs() > tolerance))
    errors_high = len(compare.filter((pl.col("high") - pl.col("expected_high")).abs() > tolerance))
    errors_low = len(compare.filter((pl.col("low") - pl.col("expected_low")).abs() > tolerance))
    errors_close = len(compare.filter((pl.col("close") - pl.col("expected_close")).abs() > tolerance))
    errors_volume = len(compare.filter(pl.col("volume") != pl.col("expected_volume")))
    
    total_errors = errors_open + errors_high + errors_low + errors_close + errors_volume
    
    print(f"\n📈 一致性检查:")
    print(f"  开盘不一致: {errors_open}/{len(compare)}")
    print(f"  最高不一致: {errors_high}/{len(compare)}")
    print(f"  最低不一致: {errors_low}/{len(compare)}")
    print(f"  收盘不一致: {errors_close}/{len(compare)}")
    print(f"  成交量不一致: {errors_volume}/{len(compare)}")
    
    if total_errors == 0:
        print(f"\n✅✅✅ {symbol} 100%一致!")
        return True
    else:
        print(f"\n❌❌❌ {symbol} 有错误!")
        return False

def main():
    print("="*80)
    print("正式存储min60数据 vs 5分钟源数据 100%一致性验证")
    print("="*80)
    
    txt_files = sorted(glob.glob(str(TDX_MIN5_PATH / "*.txt")))
    test_count = 50
    processed = 0
    passed = 0
    failed = 0
    
    print(f"\n🎯 验证前{test_count}个股票\n")
    
    for txt_file in txt_files:
        if processed >= test_count:
            break
        
        # 先检查是否有该股票数据
        basename = os.path.basename(txt_file).replace(".txt", "")
        if "#" in basename:
            symbol = basename.split("#")[1]
        else:
            symbol = basename
        
        has_data = False
        for year_dir in sorted(MIN60_STORAGE_PATH.glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                parquet_file = month_dir / "data.parquet"
                if parquet_file.exists():
                    df = pl.read_parquet(parquet_file, columns=["symbol"])
                    if symbol in df["symbol"].unique().to_list():
                        has_data = True
                        break
            if has_data:
                break
        
        if not has_data:
            continue
        
        success = verify_single_stock(txt_file)
        if success:
            passed += 1
        else:
            failed += 1
        
        processed += 1
    
    print(f"\n" + "="*80)
    print(f"📊 验证结果:")
    print(f"  验证数: {processed}")
    print(f"  通过: {passed}")
    print(f"  失败: {failed}")
    
    if failed == 0:
        print(f"\n✅✅✅ 所有验证100%通过!")
        return 0
    else:
        return 1

if __name__ == "__main__":
    exit(main())
