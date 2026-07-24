
import polars as pl
from pathlib import Path
from datetime import date, datetime

FACTOR_COLS = [
    'pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 'rsi1', 'rsi2', 'rsi3',
    'k', 'd', 'j', 'vol', 'mavol5', 'mavol35', 'adtm', 'mb',
    'ub', 'lb', 'bb', 'band_width', 'dif', 'dea', 'macd', 'cci'
]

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

def read_min60_factor(symbol, datetime_str):
    year = datetime_str[:4]
    month = datetime_str[5:7]
    path = Path(f'storage/factors/min60/year={year}/month={month}/data.parquet')
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    target_dt = datetime.fromisoformat(datetime_str)
    result = df.filter((pl.col('symbol') == symbol) & (pl.col('datetime') == target_dt))
    if result.height == 0:
        return None
    return result.select(FACTOR_COLS).to_dict(as_series=False)

def format_value(val):
    if val is None:
        return '-'
    if isinstance(val, float):
        return f'{val:.4f}'
    return str(val)

def main():
    daily_data = {
        '601398_20230103': read_daily_factor('601398', '2023-01-03'),
        '601398_20260105': read_daily_factor('601398', '2026-01-05'),
        '001216_20230103': read_daily_factor('001216', '2023-01-03'),
        '001216_20260105': read_daily_factor('001216', '2026-01-05'),
    }

    min60_data = {
        '603883_20220104': read_min60_factor('603883', '2022-01-04 15:00:00'),
        '603883_20250102': read_min60_factor('603883', '2025-01-02 15:00:00'),
        '002368_20220104': read_min60_factor('002368', '2022-01-04 15:00:00'),
        '002368_20250102': read_min60_factor('002368', '2025-01-02 15:00:00'),
    }

    all_data = {**daily_data, **min60_data}

    rows = []
    for factor in FACTOR_COLS:
        row = [factor]
        for key in ['601398_20230103', '601398_20260105', '001216_20230103', '001216_20260105',
                    '603883_20220104', '603883_20250102', '002368_20220104', '002368_20250102']:
            data = all_data.get(key)
            if data and factor in data:
                vals = data[factor]
                val = vals[0] if vals else None
            else:
                val = None
            row.append(format_value(val))
        rows.append('| ' + ' | '.join(row) + ' |')

    header = """# 因子数据抽样报告

## 报告概览

本报告展示了从日线和60分钟因子缓存中抽样的股票因子数据，所有股票均未参与过之前的验证测试。

---

## 一、日线因子数据（Daily Factors）

### 股票选择
- **上海股票**: 601398 (工商银行) - 601开头，未参与验证
- **深圳股票**: 001216 (华瓷股份) - 001开头，未参与验证

### 数据时间点
- 2023年1月3日
- 2026年1月5日

---

## 二、60分钟因子数据（Min60 Factors）

### 股票选择
- **上海股票**: 603883 (老百姓) - 603开头，未参与验证
- **深圳股票**: 002368 (太极股份) - 002开头，未参与验证

### 数据时间点
- 2022年1月4日 15:00:00（收盘）
- 2025年1月2日 15:00:00（收盘）

---

## 三、因子数据表格

| 因子名称 | 601398_20230103 | 601398_20260105 | 001216_20230103 | 001216_20260105 | 603883_20220104 | 603883_20250102 | 002368_20220104 | 002368_20250102 |
|---------|-----------------|-----------------|-----------------|-----------------|-----------------|-----------------|-----------------|-----------------|
"""

    footer = f"""
---

## 四、统计信息

| 项目 | 值 |
|------|-----|
| 因子总数 | {len(FACTOR_COLS)} |
| 日线股票数 | 2 |
| 60分钟股票数 | 2 |
| 时间点总数 | 8 |
| 报告生成时间 | 2026-05-11 |
"""

    content = header + '\n'.join(rows) + footer

    output_path = Path('output/factor_sample_report.md')
    output_path.write_text(content, encoding='utf-8')
    print(f'Report generated: {output_path}')

if __name__ == '__main__':
    main()
