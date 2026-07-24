#!/usr/bin/env python3
"""
检查通达信源数据与系统raw数据的最新日期差异
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from pathlib import Path
import polars as pl
from datetime import datetime, date
from core.path_guard import PathGuard
from core.config_loader import ConfigLoader

def get_tdx_path(data_type: str) -> Path:
    """获取通达信源数据路径"""
    cfg = ConfigLoader.load('paths')
    if data_type == "daily":
        return Path(cfg['tdx_raw']['daily'])
    elif data_type == "min5":
        return Path(cfg['tdx_raw']['min5'])
    return None

def find_tdx_latest_date(tdx_path: Path, data_type: str) -> date:
    """
    查找通达信源数据中的最新日期
    
    Args:
        tdx_path: 通达信数据目录
        data_type: "daily" 或 "min5"
    
    Returns:
        最新日期
    """
    txt_files = sorted(tdx_path.glob("*.txt"))
    if not txt_files:
        return None
    
    latest_date = None
    
    for txt_file in txt_files[:5]:  # 只检查前5个文件以提高速度
        try:
            with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                continue
            
            # 最后一行通常是最新的数据
            for line in reversed(lines[2:]):  # 从底部往上找有效数据行
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 1:
                    try:
                        date_str = parts[0]
                        current_date = datetime.strptime(date_str, "%Y/%m/%d").date()
                        if latest_date is None or current_date > latest_date:
                            latest_date = current_date
                        break  # 找到该文件的最新日期后跳出
                    except:
                        continue
        except Exception as e:
            print(f"Error reading {txt_file.name}: {e}")
            continue
    
    return latest_date

def find_raw_latest_date(freq: str) -> date:
    """
    查找系统raw数据中的最新日期
    
    Args:
        freq: "daily" 或 "min60"
    
    Returns:
        最新日期
    """
    raw_path = PathGuard.get_raw_path(freq)
    
    if not raw_path.exists():
        return None
    
    year_dirs = sorted(raw_path.glob("year=*"), reverse=True)
    if not year_dirs:
        return None
    
    for year_dir in year_dirs:
        month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    df = pl.read_parquet(data_file)
                    if "datetime" in df.columns:
                        latest_datetime = df['datetime'].max()
                        return latest_datetime.date()
                    elif "date" in df.columns:
                        latest_date = df['date'].max()
                        return latest_date
                except Exception as e:
                    print(f"Error reading {data_file}: {e}")
                    continue
    
    return None

def main():
    print("=" * 80)
    print("检查通达信源数据与系统raw数据的最新日期差异")
    print("=" * 80)
    
    # 检查日线数据
    print("\n【日线数据检查】")
    tdx_daily_path = get_tdx_path("daily")
    tdx_daily_latest = find_tdx_latest_date(tdx_daily_path, "daily")
    raw_daily_latest = find_raw_latest_date("daily")
    
    print(f"  通达信源数据最新日期: {tdx_daily_latest}")
    print(f"  系统raw数据最新日期: {raw_daily_latest}")
    
    if tdx_daily_latest and raw_daily_latest:
        delta = (tdx_daily_latest - raw_daily_latest).days
        if delta > 0:
            print(f"  ⚠️  系统数据落后 {delta} 天")
        elif delta < 0:
            print(f"  ⚠️  系统数据超前 {-delta} 天（异常）")
        else:
            print(f"  ✅ 系统数据已是最新")
    else:
        print(f"  ⚠️  无法确定日期差异")
    
    # 检查60分钟数据（来自5分钟源）
    print("\n【60分钟数据检查】")
    tdx_min5_path = get_tdx_path("min5")
    tdx_min5_latest = find_tdx_latest_date(tdx_min5_path, "min5")
    raw_min60_latest = find_raw_latest_date("min60")
    
    print(f"  通达信源数据(5min)最新日期: {tdx_min5_latest}")
    print(f"  系统raw数据(min60)最新日期: {raw_min60_latest}")
    
    if tdx_min5_latest and raw_min60_latest:
        delta = (tdx_min5_latest - raw_min60_latest).days
        if delta > 0:
            print(f"  ⚠️  系统数据落后 {delta} 天")
        elif delta < 0:
            print(f"  ⚠️  系统数据超前 {-delta} 天（异常）")
        else:
            print(f"  ✅ 系统数据已是最新")
    else:
        print(f"  ⚠️  无法确定日期差异")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
