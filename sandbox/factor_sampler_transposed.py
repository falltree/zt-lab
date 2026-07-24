
import polars as pl
from pathlib import Path
from datetime import date, datetime

FACTOR_COLS = [
    'pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 'rsi1', 'rsi2', 'rsi3',
    'k', 'd', 'j', 'vol', 'mavol5', 'mavol35', 'adtm', 'mb',
    'ub', 'lb', 'bb', 'band_width', 'dif', 'dea', 'macd', 'cci'
]

MIN60_TIMEPOINTS = ['10:30:00', '11:30:00', '14:00:00', '15:00:00']

def read_daily_factor(symbol, date_str):
    year = date_str[:4]
    month = date_str[5:7]
    path = Path(f'storage/factors/daily/year={year}/month={month}/data.parquet')
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    target_date = date.fromisoformat(date_str)
    result = df.filter((pl.col('symbol') == symbol) & (pl.col('date') == target_date))
    if result.height == 0:
        return None
    return result.select(FACTOR_COLS).to_dict(as_series=False)

def read_min60_factor(symbol, date_str, time_str):
    datetime_str = f'{date_str} {time_str}'
    year = date_str[:4]
    month = date_str[5:7]
    path = Path(f'storage/factors/min60/year={year}/month={month}/data.parquet')
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    target_dt = datetime.fromisoformat(datetime_str)
    result = df.filter((pl.col('symbol') == symbol) & (pl.col('datetime') == target_dt))
    if result.height == 0:
        return None
    return result.select(FACTOR_COLS).to_dict(as_series=False)

def main():
    columns = {}
    
    daily_stocks = [
        {'symbol': '601398', 'name': '工商银行', 'market': '上海', 'frequency': 'daily'},
        {'symbol': '001216', 'name': '华瓷股份', 'market': '深圳', 'frequency': 'daily'},
    ]
    
    daily_dates = ['2023-01-03', '2026-01-05']
    
    for stock in daily_stocks:
        for dt in daily_dates:
            col_name = f"{stock['symbol']}_{stock['name']}_{dt}"
            factor_data = read_daily_factor(stock['symbol'], dt)
            if factor_data:
                columns[col_name] = {k: v[0] for k, v in factor_data.items()}
    
    min60_stocks = [
        {'symbol': '603883', 'name': '老百姓', 'market': '上海', 'frequency': 'min60'},
        {'symbol': '002368', 'name': '太极股份', 'market': '深圳', 'frequency': 'min60'},
    ]
    
    min60_dates = ['2022-01-04', '2025-01-02']
    
    for stock in min60_stocks:
        for dt in min60_dates:
            for time in MIN60_TIMEPOINTS:
                col_name = f"{stock['symbol']}_{stock['name']}_{dt}_{time}"
                factor_data = read_min60_factor(stock['symbol'], dt, time)
                if factor_data:
                    columns[col_name] = {k: v[0] for k, v in factor_data.items()}
    
    header = ['因子名称'] + list(columns.keys())
    
    with open('output/factor_sample_report.csv', 'w', encoding='utf-8') as f:
        f.write(','.join(header) + '\n')
        for factor in FACTOR_COLS:
            row = [factor]
            for col_name in columns.keys():
                val = columns[col_name].get(factor, '')
                if isinstance(val, float):
                    row.append(f'{val:.4f}')
                else:
                    row.append(str(val))
            f.write(','.join(row) + '\n')
    
    print(f'Report generated: output/factor_sample_report.csv')
    print(f'Total rows (factors): {len(FACTOR_COLS)}')
    print(f'Total columns (stock-date combinations): {len(columns)}')

if __name__ == '__main__':
    main()
