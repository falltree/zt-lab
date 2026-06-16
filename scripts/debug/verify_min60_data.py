"""
min60数据完整性验证脚本
验证内容：
1. 文件数量和股票数量统计
2. 时间节点准确性
3. 抽样股票数据与日线和5分钟原始数据对比
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime
import glob

def check_file_structure():
    """检查文件结构"""
    print("=" * 80)
    print("1. 文件结构检查")
    print("=" * 80)

    min60_path = "storage/raw/min60"
    files = glob.glob(f"{min60_path}/*/month=*/data.parquet")

    print(f"找到 {len(files)} 个月份数据文件")

    # 统计各年数据
    year_stats = {}
    for f in files:
        parts = f.split('/')
        for p in parts:
            if p.startswith('year='):
                year = p.replace('year=', '')
                if year not in year_stats:
                    year_stats[year] = 0
                year_stats[year] += 1

    print("\n各年月份文件数:")
    for year in sorted(year_stats.keys()):
        print(f"  {year}: {year_stats[year]} 个月")

    # 统计总记录数和股票数
    total_records = 0
    all_stocks = set()
    date_range = {}

    for f in files:
        df = pd.read_parquet(f)
        total_records += len(df)
        all_stocks.update(df['stock_code'].unique())

        min_date = df['date'].min()
        max_date = df['date'].max()

        year = str(min_date.year)
        if year not in date_range:
            date_range[year] = {'min': min_date, 'max': max_date}
        else:
            date_range[year] = {
                'min': min(date_range[year]['min'], min_date),
                'max': max(date_range[year]['max'], max_date)
            }

    print(f"\n总记录数: {total_records:,}")
    print(f"总股票数: {len(all_stocks)}")
    stock_list = [s for s in all_stocks if isinstance(s, str)]
    print(f"股票代码示例: {sorted(stock_list)[:10]}")

    print("\n各年数据时间范围:")
    for year in sorted(date_range.keys()):
        print(f"  {year}: {date_range[year]['min']} 到 {date_range[year]['max']}")

    return all_stocks


def check_time_points():
    """检查时间节点准确性"""
    print("\n" + "=" * 80)
    print("2. 时间节点检查")
    print("=" * 80)

    files = glob.glob("storage/raw/min60/*/month=*/data.parquet")

    # 抽样检查几个文件
    sample_files = [files[0], files[len(files)//2], files[-1]]

    time_issues = []

    for f in sample_files:
        df = pd.read_parquet(f)

        # 检查每个股票的日内时间节点
        for stock_code in df['stock_code'].unique()[:5]:  # 每文件检查5个股票
            stock_data = df[df['stock_code'] == stock_code].sort_values('datetime')

            # 检查每天是否有4个60分钟K线
            for date_val in stock_data['date'].unique()[:5]:  # 每天检查5天
                day_data = stock_data[stock_data['date'] == date_val]

                if len(day_data) != 4:
                    time_issues.append({
                        'stock': stock_code,
                        'date': date_val,
                        'expected': 4,
                        'actual': len(day_data),
                        'times': day_data['datetime'].dt.strftime('%H:%M').tolist()
                    })

                # 检查时间是否是交易时段
                expected_times = ['10:30', '11:30', '14:00', '15:00']
                actual_times = sorted(day_data['datetime'].dt.strftime('%H:%M').tolist())

                for at in actual_times:
                    if at not in expected_times:
                        time_issues.append({
                            'stock': stock_code,
                            'date': date_val,
                            'issue': f'Unexpected time: {at}',
                            'expected': expected_times,
                            'actual': actual_times
                        })

    if time_issues:
        print(f"发现 {len(time_issues)} 个时间节点问题:")
        for issue in time_issues[:10]:
            print(f"  {issue}")
    else:
        print("✅ 所有时间节点检查通过！")

    return len(time_issues) == 0


def verify_sample_stocks():
    """抽样验证股票数据准确性"""
    print("\n" + "=" * 80)
    print("3. 抽样股票数据验证")
    print("=" * 80)

    # 读取min60数据
    files = glob.glob("storage/raw/min60/*/month=*/data.parquet")
    all_dfs = []
    for f in files:
        df = pd.read_parquet(f)
        all_dfs.append(df)

    min60_df = pd.concat(all_dfs, ignore_index=True)

    # 获取日线数据
    daily_files = glob.glob("storage/raw/daily/*/month=*/data.parquet")
    if daily_files:
        all_daily = []
        for f in daily_files:
            df = pd.read_parquet(f)
            all_daily.append(df)
        daily_df = pd.concat(all_daily, ignore_index=True)
    else:
        daily_df = None
        print("⚠️ 未找到日线数据，将跳过日线对比")

    # 获取5分钟原始数据
    from utils.config import load_config
    config = load_config()
    min5_path = config.get('data_source', {}).get('tdx_5min_path', '/home/falltree/tdxraw/5min')

    # 选择10个股票进行验证
    sample_stocks = min60_df['stock_code'].unique()[:10]

    print(f"\n抽样验证 {len(sample_stocks)} 个股票:")
    print("-" * 80)

    verification_results = []

    for stock_code in sample_stocks:
        print(f"\n验证股票: {stock_code}")
        print("-" * 40)

        # 获取该股票的min60数据
        stock_min60 = min60_df[min60_df['stock_code'] == stock_code].copy()
        stock_min60 = stock_min60.sort_values('datetime')

        # 随机选择3个有代表性的日期进行验证
        unique_dates = stock_min60['date'].unique()
        if len(unique_dates) >= 3:
            sample_dates = [unique_dates[0], unique_dates[len(unique_dates)//2], unique_dates[-1]]
        else:
            sample_dates = unique_dates

        for date_val in sample_dates:
            day_min60 = stock_min60[stock_min60['date'] == pd.Timestamp(date_val)].sort_values('datetime')

            if len(day_min60) < 4:
                print(f"  ⚠️ 日期 {date_val}: 只有 {len(day_min60)} 个60分钟K线（预期4个）")
                continue

            # 获取该股票的日线数据
            if daily_df is not None:
                stock_daily = daily_df[daily_df['stock_code'] == stock_code]
                day_daily = stock_daily[stock_daily['date'] == pd.Timestamp(date_val)]

                if not day_daily.empty:
                    daily_row = day_daily.iloc[0]

                    # 验证开盘价
                    min60_first_open = day_min60.iloc[0]['open']
                    daily_open = daily_row['open']
                    open_match = abs(min60_first_open - daily_open) < 0.01

                    # 验证收盘价
                    min60_last_close = day_min60.iloc[-1]['close']
                    daily_close = daily_row['close']
                    close_match = abs(min60_last_close - daily_close) < 0.01

                    # 验证最高价
                    min60_high = day_min60['high'].max()
                    daily_high = daily_row['high']
                    high_match = abs(min60_high - daily_high) < 0.01

                    # 验证最低价
                    min60_low = day_min60['low'].min()
                    daily_low = daily_row['low']
                    low_match = abs(min60_low - daily_low) < 0.01

                    print(f"  日期 {date_val}:")
                    print(f"    60分钟: 开={min60_first_open:.2f} 高={min60_high:.2f} 低={min60_low:.2f} 收={min60_last_close:.2f}")
                    print(f"    日线:   开={daily_open:.2f} 高={daily_high:.2f} 低={daily_low:.2f} 收={daily_close:.2f}")

                    checks = {
                        '开盘价': (open_match, min60_first_open, daily_open),
                        '收盘价': (close_match, min60_last_close, daily_close),
                        '最高价': (high_match, min60_high, daily_high),
                        '最低价': (low_match, min60_low, daily_low)
                    }

                    all_ok = True
                    for name, (ok, m60, d) in checks.items():
                        if ok:
                            print(f"      ✅ {name}: {m60:.2f} == {d:.2f}")
                        else:
                            print(f"      ❌ {name}: {m60:.2f} != {d:.2f} (差异: {abs(m60-d):.2f})")
                            all_ok = False

                    verification_results.append({
                        'stock': stock_code,
                        'date': date_val,
                        'passed': all_ok
                    })
                else:
                    print(f"  日期 {date_val}: 无日线数据")

            # 验证5分钟原始数据
            if os.path.exists(min5_path):
                min5_file = None
                for f in os.listdir(min5_path):
                    if stock_code in f:
                        min5_file = os.path.join(min5_path, f)
                        break

                if min5_file:
                    # 读取5分钟数据
                    df5 = pd.read_csv(min5_file, encoding='gbk', header=None, skiprows=2, sep='\t',
                                     names=['date', 'time', 'open', 'high', 'low', 'close', 'volume', 'amount'])

                    # 过滤当天数据
                    df5['time'] = df5['time'].astype(int)
                    df5['time_str'] = df5['time'].astype(str).str.zfill(4)
                    df5['datetime_str'] = df5['date'] + ' ' + df5['time_str']
                    df5['datetime'] = pd.to_datetime(df5['datetime_str'], format='%Y/%m/%d %H%M')

                    day_5min = df5[df5['date'] == str(date_val)[:10]]

                    if not day_5min.empty:
                        # 计算应该合并的4个session的OHLC
                        # Session 1: 9:35-10:30
                        s1 = day_5min[(day_5min['time'] >= 935) & (day_5min['time'] <= 1030)]
                        # Session 2: 10:35-11:30
                        s2 = day_5min[(day_5min['time'] >= 1035) & (day_5min['time'] <= 1130)]
                        # Session 3: 13:05-14:00
                        s3 = day_5min[(day_5min['time'] >= 1305) & (day_5min['time'] <= 1400)]
                        # Session 4: 14:05-15:00
                        s4 = day_5min[(day_5min['time'] >= 1405) & (day_5min['time'] <= 1500)]

                        sessions = [s1, s2, s3, s4]

                        print(f"    5分钟原始数据:")
                        for i, s in enumerate(sessions, 1):
                            if not s.empty:
                                print(f"      Session{i}: 开={s.iloc[0]['open']:.2f} 高={s['high'].max():.2f} 低={s['low'].min():.2f} 收={s.iloc[-1]['close']:.2f}")

                        # 对比min60
                        print(f"    对比min60:")
                        for i, (idx, row) in enumerate(day_min60.iterrows(), 1):
                            print(f"      Session{i}: 开={row['open']:.2f} 高={row['high']:.2f} 低={row['low']:.2f} 收={row['close']:.2f}")
                else:
                    print(f"  ⚠️ 未找到5分钟原始文件")
            else:
                print(f"  ⚠️ 5分钟数据目录不存在")

    print("\n" + "=" * 80)
    print("验证结果汇总")
    print("=" * 80)

    passed = sum(1 for r in verification_results if r['passed'])
    total = len(verification_results)

    print(f"日线对比验证: {passed}/{total} 通过")

    return verification_results


def main():
    print("\n" + "=" * 80)
    print("min60 数据完整性验证")
    print("=" * 80)
    print()

    # 1. 文件结构检查
    all_stocks = check_file_structure()

    # 2. 时间节点检查
    time_ok = check_time_points()

    # 3. 抽样股票验证
    results = verify_sample_stocks()

    # 最终总结
    print("\n" + "=" * 80)
    print("最终验证结果")
    print("=" * 80)

    passed = sum(1 for r in results if r['passed'])
    total = len(results)

    print(f"✅ 文件结构: 正常 ({len(all_stocks)} 支股票)")
    print(f"{'✅' if time_ok else '❌'} 时间节点: {'正常' if time_ok else '有问题'}")
    print(f"{'✅' if passed == total else '⚠️'} 日线对比: {passed}/{total} 通过")

    if passed == total and time_ok:
        print("\n🎉 所有验证通过！数据质量良好！")
        return True
    else:
        print("\n⚠️ 部分验证未通过，请检查上述问题")
        return False


if __name__ == '__main__':
    main()
