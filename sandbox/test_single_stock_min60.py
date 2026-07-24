"""
测试单支股票的60分钟因子计算
找一支有2025-01-02数据的股票，计算所有因子并显示
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import polars as pl
import random
from datetime import datetime, date
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator

def find_stock_with_date(target_date: date = date(2025, 1, 2)):
    """找到一支有指定日期数据的股票"""
    symbols = set()
    raw_path = PathGuard.get_raw_path("min60")
    
    if not raw_path.exists():
        print(f"警告：min60原始数据目录不存在: {raw_path}")
        return None
    
    # 遍历2025年1月的分区
    year = target_date.year
    month = target_date.month
    target_dir = raw_path / f"year={year}" / f"month={month:02d}"
    data_file = target_dir / "data.parquet"
    
    if not data_file.exists():
        print(f"找不到分区: {target_dir}")
        print(f"寻找最近的可用日期...")
        
        # 找最近的可用分区
        all_partitions = []
        for y_dir in sorted(raw_path.glob("year=*"), reverse=True):
            for m_dir in sorted(y_dir.glob("month=*"), reverse=True):
                data_p = m_dir / "data.parquet"
                if data_p.exists():
                    y = int(y_dir.name.split("=")[1])
                    m = int(m_dir.name.split("=")[1])
                    all_partitions.append((y, m, data_p))
                    if len(all_partitions) >= 5:
                        break
            if len(all_partitions) >= 5:
                break
        
        if all_partitions:
            print(f"可用分区（最近的5个）:")
            for y, m, p in all_partitions:
                df_tmp = pl.read_parquet(p, columns=["datetime"])
                dates = df_tmp["datetime"].dt.date().unique().sort().to_list()
                print(f"  {y}-{m:02d}: 日期范围 {dates[0]} 到 {dates[-1]}")
        return None
    
    df = pl.read_parquet(data_file)
    df_target = df.filter(pl.col("datetime").dt.date() == target_date)
    
    if len(df_target) == 0:
        print(f"没有找到 {target_date} 的数据")
        
        # 显示可用的日期
        all_dates = df["datetime"].dt.date().unique().sort().to_list()
        print(f"当前分区可用日期: {all_dates[0]} 到 {all_dates[-1]}")
        return None
    
    # 找到有数据的股票
    available_symbols = df_target["symbol"].unique().to_list()
    print(f"✅ {target_date} 有 {len(available_symbols)} 支股票有数据")
    
    return available_symbols[0] if available_symbols else None

def load_stock_data_min60(symbol: str):
    """加载单个股票的min60数据（连续时间序列）"""
    all_data = []
    raw_path = PathGuard.get_raw_path("min60")
    
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    df = pl.read_parquet(data_file)
                    df = df.filter(pl.col("symbol") == symbol)
                    if len(df) > 0:
                        all_data.append(df)
                except Exception as e:
                    print(f"读取 {data_file} 时出错: {e}")
    
    if not all_data:
        return pl.DataFrame()
    
    df_combined = pl.concat(all_data, rechunk=True)
    df_combined = df_combined.sort(["symbol", "datetime"])
    
    return df_combined

def main():
    print("=" * 100)
    print("📊 60分钟单股票因子测试")
    print("=" * 100)
    
    # 1. 找一支有2025-01-02数据的股票
    print("\n1. 寻找有2025-01-02数据的股票...")
    target_date = date(2025, 1, 2)
    target_symbol = find_stock_with_date(target_date)
    
    if target_symbol is None:
        print(f"\n未找到2025-01-02的数据，让我们找一支有数据的股票...")
        # 随便找一支有数据的股票
        raw_path = PathGuard.get_raw_path("min60")
        
        # 找到第一个有数据的分区
        symbols = None
        for y_dir in sorted(raw_path.glob("year=*")):
            for m_dir in sorted(y_dir.glob("month=*")):
                data_p = m_dir / "data.parquet"
                if data_p.exists():
                    df_tmp = pl.read_parquet(data_p, columns=["symbol"])
                    symbols = df_tmp["symbol"].unique().to_list()
                    if symbols:
                        target_symbol = symbols[0]
                        # 看看这支股票的数据范围
                        df_full = load_stock_data_min60(target_symbol)
                        if len(df_full) > 0:
                            all_dates = df_full["datetime"].dt.date().unique().sort().to_list()
                            print(f"选中股票: {target_symbol}")
                            print(f"数据范围: {all_dates[0]} 到 {all_dates[-1]}")
                            target_date = all_dates[len(all_dates)//2]  # 选中位数的日期
                            break
            if target_symbol:
                break
    else:
        print(f"✅ 选中股票: {target_symbol}")
    
    if not target_symbol:
        print("❌ 没有找到可用的股票")
        return
    
    # 2. 加载股票数据
    print(f"\n2. 加载股票 {target_symbol} 的min60数据...")
    df_stock = load_stock_data_min60(target_symbol)
    
    if len(df_stock) == 0:
        print(f"❌ 没有找到股票 {target_symbol} 的数据")
        return
    
    print(f"✅ 加载到 {len(df_stock):,} 条记录")
    print(f"   数据范围: {df_stock['datetime'].min()} 到 {df_stock['datetime'].max()}")
    
    # 3. 初始化因子计算器
    print(f"\n3. 初始化因子计算器...")
    calculator = get_calculator()
    all_factors = calculator.get_all_factor_names()
    print(f"✅ 可用因子: {len(all_factors)} 个")
    print(f"   {all_factors[:10]}...")
    
    # 4. 计算因子
    print(f"\n4. 开始计算因子...")
    df_factors = calculator.compute_all_factors(df_stock)
    
    if len(df_factors) == 0:
        print(f"❌ 因子计算失败")
        return
    
    print(f"✅ 因子计算完成，{len(df_factors):,} 条记录")
    
    # 5. 筛选目标日期的数据
    target_date_str = target_date.isoformat()
    print(f"\n5. 筛选 {target_date_str} 的数据...")
    
    # 获取当天的所有时间点
    df_target = df_factors.filter(
        pl.col("datetime").dt.date() == target_date
    )
    
    if len(df_target) == 0:
        print(f"❌ 没有找到 {target_date_str} 的数据")
        
        # 显示可用的最近日期
        all_dates = df_factors["datetime"].dt.date().unique().sort().to_list()
        print(f"📅 可用日期范围: {all_dates[0]} 到 {all_dates[-1]}")
        return
    
    print(f"✅ 找到 {len(df_target)} 条 {target_date_str} 的记录")
    
    # 6. 显示结果
    print(f"\n{'-' * 100}")
    print(f"📊 股票 {target_symbol} 在 {target_date_str} 的因子数据")
    print(f"{'-' * 100}\n")
    
    # 获取因子列（排除原始数据列）
    original_cols = ['symbol', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount', 'year', 'month']
    factor_cols = [c for c in df_target.columns if c not in original_cols]
    
    # 按时间点显示
    for row in df_target.to_dicts():
        dt = row["datetime"]
        print(f"\n⏰ {dt}")
        print("-" * 60)
        
        # 先显示原始数据
        print("原始数据:")
        print(f"  open: {row.get('open', '-'):,.2f}")
        print(f"  high: {row.get('high', '-'):,.2f}")
        print(f"  low: {row.get('low', '-'):,.2f}")
        print(f"  close: {row.get('close', '-'):,.2f}")
        print(f"  volume: {row.get('volume', '-'):,.0f}")
        print(f"  amount: {row.get('amount', '-'):,.0f}")
        
        # 显示因子，分3列
        print("\n因子数据:")
        n_cols = 3
        for i in range(0, len(factor_cols), n_cols):
            line_parts = []
            for j in range(n_cols):
                idx = i + j
                if idx < len(factor_cols):
                    factor_name = factor_cols[idx]
                    factor_val = row.get(factor_name, None)
                    if factor_val is not None:
                        if isinstance(factor_val, float):
                            val_str = f"{factor_val:10.4f}"
                        else:
                            val_str = str(factor_val)
                        line_parts.append(f"{factor_name:15s} = {val_str}")
                    else:
                        line_parts.append(f"{factor_name:15s} = {'-':>10}")
            if line_parts:
                print("  " + " | ".join(line_parts))
    
    print("\n" + "=" * 100)
    print("✅ 测试完成")
    print("=" * 100)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️ 用户中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
