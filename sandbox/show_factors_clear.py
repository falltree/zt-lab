"""
清晰显示因子数值
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import polars as pl
from datetime import date
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator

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
    print("=" * 120)
    print("📊 股票 002481 (双塔食品) 2025-01-02 因子数据")
    print("=" * 120)
    
    target_symbol = "002481"
    target_date = date(2025, 1, 2)
    
    # 1. 加载股票数据
    print(f"\n1. 加载股票 {target_symbol} 的数据...")
    df_stock = load_stock_data_min60(target_symbol)
    print(f"   ✅ 加载到 {len(df_stock):,} 条记录")
    
    # 2. 计算因子
    print(f"\n2. 计算所有因子...")
    calculator = get_calculator()
    df_factors = calculator.compute_all_factors(df_stock)
    print(f"   ✅ 计算完成")
    
    # 3. 筛选目标日期
    df_target = df_factors.filter(
        pl.col("datetime").dt.date() == target_date
    )
    
    # 获取因子列
    original_cols = ['symbol', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount', 'year', 'month']
    factor_cols = [c for c in df_target.columns if c not in original_cols]
    
    # 按时间点显示因子
    for i, row in enumerate(df_target.to_dicts()):
        dt = row["datetime"]
        print(f"\n{'=' * 120}")
        print(f"⏰ 时间点 {i+1}: {dt}")
        print('=' * 120)
        
        # 先显示原始行情数据
        print("\n📈 原始行情数据:")
        print("-" * 120)
        print(f"  {'Open':<10} {'High':<10} {'Low':<10} {'Close':<10} {'Volume':<15} {'Amount':<10}")
        print("-" * 120)
        print(f"  {row['open']:<10.2f} {row['high']:<10.2f} {row['low']:<10.2f} {row['close']:<10.2f} {row['volume']:<15.0f} {row['amount']:<10.0f}")
        
        # 显示因子数据 - 分组显示
        print("\n📊 因子数据（按组）:")
        print("-" * 120)
        
        factor_groups = {
            "DMI (趋势指标)": ["pdi", "mdi", "adx"],
            "DXQR (强弱指标)": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
            "ZLCC (资金流向)": ["zl1", "zl2", "zl3", "zl6", "zl12"],
            "RSI (相对强弱)": ["rsi1", "rsi2", "rsi3"],
            "KDJ (随机指标)": ["k", "d", "j"],
            "VOL (成交量)": ["vol", "mavol5", "mavol35"],
            "ADTM (动态买卖)": ["adtm"],
            "BOLL (布林带)": ["ub", "lb", "mb", "band_width", "bb"],
            "MACD (指数平滑)": ["dif", "dea", "macd"],
            "CCI (顺势指标)": ["cci"]
        }
        
        for group_name, factors in factor_groups.items():
            print(f"\n  📌 {group_name}")
            print("  " + "-" * 50)
            
            # 显示该组的因子
            line = []
            for factor in factors:
                val = row.get(factor, "-")
                if isinstance(val, float):
                    val_str = f"{val:>10.4f}"
                else:
                    val_str = str(val)
                line.append(f"{factor:>8}={val_str}")
            
            # 分成两行显示如果太长
            if len(line) > 4:
                print("  " + "  ".join(line[:4]))
                print("  " + "  ".join(line[4:]))
            else:
                print("  " + "  ".join(line))
    
    print("\n" + "=" * 120)
    print(f"✅ 显示完成！共 {len(df_target)} 个时间点，{len(factor_cols)} 个因子")
    print("=" * 120)

if __name__ == "__main__":
    try:
        import warnings
        warnings.filterwarnings("ignore")
        main()
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
