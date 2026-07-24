
import polars as pl
from datetime import datetime

# 目标股票
sh_stock = '600172'  # 上海，2022年以前上市
sz_stock = '002991'  # 深圳，2022年以前上市

# 目标日期时间
target_dates = ['2024-07-01', '2026-01-05']
target_times = ['10:30:00', '11:30:00', '14:00:00', '15:00:00']

all_data = []

for date_str in target_dates:
    year = int(date_str[:4])
    month = int(date_str[5:7])
    
    file_path = f'storage/factors/min60/year={year}/month={month:02d}/data.parquet'
    df = pl.read_parquet(file_path)
    
    for time_str in target_times:
        dt_str = f'{date_str} {time_str}'
        target_dt = datetime.fromisoformat(dt_str)
        
        # 获取上海股票数据
        sh_data = df.filter((pl.col('symbol') == sh_stock) & (pl.col('datetime') == target_dt))
        if len(sh_data) > 0:
            all_data.append(('上海', sh_stock, dt_str, sh_data))
        
        # 获取深圳股票数据
        sz_data = df.filter((pl.col('symbol') == sz_stock) & (pl.col('datetime') == target_dt))
        if len(sz_data) > 0:
            all_data.append(('深圳', sz_stock, dt_str, sz_data))

# 打印表格
print('=' * 100)
print('60分钟因子数据（2022年以前上市股票）')
print('=' * 100)

for exchange, symbol, dt_str, data in all_data:
    print(f'\n📅 {dt_str} | {exchange} | {symbol}')
    print('-' * 100)
    
    factor_data = data.drop(['symbol', 'datetime', 'year', 'month'])
    
    # 打印因子表格
    cols = list(factor_data.columns)
    values = factor_data.to_dicts()[0]
    
    print(f'{"因子":<15} {"值":<20} {"因子":<15} {"值":<20} {"因子":<15} {"值":<20}')
    print('-' * 100)
    
    for i in range(0, len(cols), 3):
        row = []
        for j in range(3):
            idx = i + j
            if idx < len(cols):
                factor = cols[idx]
                val = values[factor]
                row.append(f'{factor:<15} {val:<20.4f}')
            else:
                row.append('' * 35)
        print(' '.join(row))

print('\n' + '=' * 100)
print(f'✅ 共显示 {len(all_data)} 条数据')
print('=' * 100)
