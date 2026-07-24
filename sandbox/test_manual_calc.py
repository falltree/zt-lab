
import polars as pl
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator

# 步骤1：加载两个股票的完整历史 raw 数据（daily）
symbols = ['000603', '000963']
freq = 'daily'
raw_path = PathGuard.get_raw_path(freq)

all_data = []
for year_dir in sorted(raw_path.glob('year=*')):
    for month_dir in sorted(year_dir.glob('month=*')):
        parquet_file = month_dir / 'data.parquet'
        if parquet_file.exists():
            try:
                df_month = pl.read_parquet(parquet_file)
                df_filtered = df_month.filter(pl.col('symbol').is_in(symbols))
                if len(df_filtered) > 0:
                    all_data.append(df_filtered)
            except Exception as e:
                pass

if all_data:
    df_raw = pl.concat(all_data)
    df_raw = df_raw.sort(['symbol', 'date'])
    
    print(f"加载数据完成：{len(df_raw)} 行，股票数：{len(df_raw['symbol'].unique())}")
    
    # 步骤2：计算因子
    calc = get_calculator()
    df_factor = calc.compute_all_factors(df_raw)
    print(f"计算因子完成：{len(df_factor)} 行")
    
    # 步骤3：查看结果
    for symbol in symbols:
        print(f"\n=== {symbol} 全部日期 ===")
        result = df_factor.filter(pl.col('symbol') == symbol).tail(10)
        print(result.select(['symbol', 'date', 'pdi', 'mdi', 'adx', 'dif', 'dea', 'macd']))
    
    # 保存测试结果
    df_test_path = PathGuard.get_raw_path(freq).parent.parent / 'test_factor.parquet'
    df_factor.write_parquet(df_test_path)
    print(f"\n测试数据已保存到: {df_test_path}")
