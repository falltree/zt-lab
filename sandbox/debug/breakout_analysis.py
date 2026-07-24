#!/usr/bin/env python3
"""
真突破vs假突破分析

1. 从V2+2.1的replay数据中提取真突破/假突破股票池
2. 定位突破临界点（上榜日前的大幅拉升拐点）
3. 分析临界点前后的事件差异
4. 回测关键事件的区分能力
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
import gc
from pathlib import Path
from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from datetime import date as date_type, timedelta

OUTPUT_DIR = Path('/home/falltree/zt-lab/sandbox/debug')

# ================================================================
# 1. 加载replay数据 + 价格数据
# ================================================================
def load_replay_top20():
    """加载V2+2.1的replay top20数据"""
    dfs = []
    # V2
    v2_path = PathGuard.get_predictions_path('civilization', 'top20_all.parquet')
    if PathGuard.exists(v2_path):
        df = PathGuard.read_parquet(str(v2_path))
        df = df.with_columns(pl.lit('v2').alias('source'))
        dfs.append(df)
        print(f"  V2: {len(df)} rows")
    # V21
    v21_path = PathGuard.get_predictions_path('acos21', 'top20_all.parquet')
    if PathGuard.exists(v21_path):
        df = PathGuard.read_parquet(str(v21_path))
        df = df.with_columns(pl.lit('v21').alias('source'))
        dfs.append(df)
        print(f"  V21: {len(df)} rows")
    
    if not dfs:
        return None
    
    top20 = pl.concat(dfs, how='diagonal_relaxed')
    # 统一日期格式
    if top20['date'].dtype == pl.String:
        top20 = top20.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    
    # 只保留2022-2026
    top20 = top20.filter(
        (pl.col('date').dt.year() >= 2022) & (pl.col('date').dt.year() <= 2026)
    )
    # 只保留SP_HUNTER
    if 'species_id' in top20.columns:
        top20 = top20.filter(pl.col('species_id') == 'SP_HUNTER')
    
    print(f"  合计SP_HUNTER: {len(top20)} rows ({top20['date'].min()} ~ {top20['date'].max()})")
    return top20


def load_prices(start_year=2021, end_year=2026):
    """加载日线收盘价"""
    print('加载日线价格...')
    raw_base = PathGuard.get_raw_path('daily')
    dfs = []
    for year in range(start_year, end_year + 1):
        year_dir = raw_base / f'year={year}'
        if not year_dir.exists():
            continue
        for month_dir in sorted(year_dir.glob('month=*')):
            for f in month_dir.glob('*.parquet'):
                try:
                    df = PathGuard.read_parquet(str(f))
                    dfs.append(df.select(['symbol', 'date', 'close', 'high', 'low', 'volume']))
                except:
                    pass
    raw = pl.concat(dfs).unique(subset=['date', 'symbol']).sort(['symbol', 'date'])
    raw = raw.filter(pl.col('close') > 0)
    print(f"  价格: {len(raw)} rows")
    return raw


def compute_forward_returns(prices):
    """计算前向收益"""
    prices = prices.with_columns([
        pl.col('close').shift(-3).over('symbol').alias('c3'),
        pl.col('close').shift(-5).over('symbol').alias('c5'),
        pl.col('close').shift(-10).over('symbol').alias('c10'),
    ]).with_columns([
        (pl.col('c3') / pl.col('close') - 1).alias('t3_ret'),
        (pl.col('c5') / pl.col('close') - 1).alias('t5_ret'),
        (pl.col('c10') / pl.col('close') - 1).alias('t10_ret'),
    ])
    # 清理inf
    for c in ['t3_ret', 't5_ret', 't10_ret']:
        prices = prices.with_columns(
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
        )
    return prices


# ================================================================
# 2. 分类真突破/假突破
# ================================================================
def classify_breakout(top20, prices):
    """分类真突破和假突破"""
    # join top20 with prices to get forward returns
    joined = top20.select(['symbol', 'date', 'source', 'species_id']).join(
        prices.select(['symbol', 'date', 'close', 't3_ret', 't5_ret', 't10_ret']),
        on=['symbol', 'date'], how='inner'
    )
    print(f"  join后: {len(joined)} rows")
    
    # 真突破: T+5 > 10%
    true_breakout = joined.filter(pl.col('t5_ret') > 0.10).with_columns(
        pl.lit('true_breakout').alias('category')
    )
    # 假突破: T+3 < 3% AND T+5 < 0 AND T+10 < 0
    false_breakout = joined.filter(
        (pl.col('t3_ret') < 0.03) & (pl.col('t5_ret') < 0) & (pl.col('t10_ret') < 0)
    ).with_columns(pl.lit('false_breakout').alias('category'))
    
    print(f"  真突破(T+5>10%): {len(true_breakout)} ({len(true_breakout)/len(joined)*100:.1f}%)")
    print(f"  假突破(T+3<3% & T+5<0 & T+10<0): {len(false_breakout)} ({len(false_breakout)/len(joined)*100:.1f}%)")
    
    return true_breakout, false_breakout


# ================================================================
# 3. 定位突破临界点
# ================================================================
def find_breakout_pivot(prices, top20_records, lookback=15):
    """
    对每只上榜股票，在上榜日前lookback个交易日内找到股价大幅拉升的拐点
    拐点定义: 日涨幅最大的那天（且涨幅>5%）
    """
    pivots = []
    
    # 获取所有需要的(symbol, date)组合
    for rec in top20_records:
        symbol = rec['symbol']
        list_date = rec['date']
        category = rec['category']
        
        # 获取该股票上榜日前lookback天的价格
        stock_prices = prices.filter(
            (pl.col('symbol') == symbol) &
            (pl.col('date') <= list_date) &
            (pl.col('date') >= list_date - timedelta(days=lookback * 2))  # 日历天
        ).sort('date').tail(lookback + 1)
        
        if len(stock_prices) < 5:
            continue
        
        # 计算日收益率
        stock_prices = stock_prices.with_columns(
            (pl.col('close') / pl.col('close').shift(1) - 1).alias('daily_ret')
        ).filter(pl.col('daily_ret').is_not_null())
        
        if len(stock_prices) == 0:
            continue
        
        # 找最大涨幅日
        max_ret_row = stock_prices.sort('daily_ret', descending=True).head(1)
        if len(max_ret_row) == 0:
            continue
        
        max_ret = max_ret_row['daily_ret'][0]
        pivot_date = max_ret_row['date'][0]
        
        # 只保留涨幅>3%的拐点
        if max_ret < 0.03:
            continue
        
        pivots.append({
            'symbol': symbol,
            'list_date': list_date,
            'pivot_date': pivot_date,
            'pivot_ret': max_ret,
            'category': category,
        })
    
    return pl.DataFrame(pivots) if pivots else None


# ================================================================
# 4. 加载CS数据 + 计算事件
# ================================================================
def load_cs_with_events(start_date, end_date):
    """加载CS数据并计算增强事件"""
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
            if p.startswith("month="): month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1) and \
           file_date <= date_type(end_date.year, end_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f)))
            except:
                pass
    if not dfs:
        return None
    
    cs_df = pl.concat(dfs, how='diagonal_relaxed')
    cs_df = cs_df.filter((pl.col('date') >= start_date) & (pl.col('date') <= end_date))
    
    # 计算事件
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if 'code' in event_wide.columns and 'symbol' not in event_wide.columns:
        event_wide = event_wide.rename({'code': 'symbol'})
    ev_cols = [c for c in event_wide.columns if c not in ('date', 'symbol')]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )
    
    # 合并事件到CS
    cs_df = cs_df.join(event_wide, on=['symbol', 'date'], how='left')
    
    return cs_df


# ================================================================
# 5. 分析临界点前后事件差异
# ================================================================
def analyze_pivot_events(pivots, cs_df, window=1):
    """
    分析临界点前window天、当天、后window天的事件
    """
    # 为每个pivot获取临界点前1天、当天、后1天的CS+事件数据
    all_events = []
    
    event_cols = [c for c in cs_df.columns if c not in 
                  ['symbol', 'date', 'name', 'close', 'open', 'high', 'low', 'volume', 'amount',
                   'pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
                   'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 'rsi1', 'rsi2', 'rsi3',
                   'k', 'd', 'j', 'vol', 'mavol5', 'mavol35', 'adtm',
                   'mb', 'ub', 'lb', 'bb', 'band_width', 'dif', 'dea', 'macd', 'cci',
                   'year', 'month']]
    
    print(f"  事件列数: {len(event_cols)}")
    
    for pivot in pivots.iter_rows(named=True):
        symbol = pivot['symbol']
        pivot_date = pivot['pivot_date']
        category = pivot['category']
        
        # 获取pivot_date-1, pivot_date, pivot_date+1的数据
        for offset, label in [(-1, 'before'), (0, 'pivot'), (1, 'after')]:
            target_date = pivot_date + timedelta(days=offset)
            row = cs_df.filter(
                (pl.col('symbol') == symbol) & (pl.col('date') == target_date)
            )
            if len(row) == 0:
                continue
            
            event_data = {'symbol': symbol, 'category': category, 'offset': label,
                         'pivot_date': pivot_date, 'target_date': target_date}
            for col in event_cols:
                if col in row.columns:
                    event_data[col] = row[col][0]
                else:
                    event_data[col] = 0.0
            all_events.append(event_data)
    
    if not all_events:
        return None
    
    events_df = pl.DataFrame(all_events)
    return events_df, event_cols


def compare_events(events_df, event_cols):
    """比较真突破vs假突破的事件触发率"""
    results = []
    
    for offset in ['before', 'pivot', 'after']:
        subset = events_df.filter(pl.col('offset') == offset)
        if len(subset) == 0:
            continue
        
        true_df = subset.filter(pl.col('category') == 'true_breakout')
        false_df = subset.filter(pl.col('category') == 'false_breakout')
        
        n_true = len(true_df)
        n_false = len(false_df)
        
        if n_true == 0 or n_false == 0:
            continue
        
        for col in event_cols:
            true_rate = true_df[col].filter(true_df[col] > 0).len() / n_true
            false_rate = false_df[col].filter(false_df[col] > 0).len() / n_false
            diff = true_rate - false_rate
            
            if true_rate > 0.02 or false_rate > 0.02:  # 至少2%触发率
                results.append({
                    'event': col,
                    'offset': offset,
                    'true_rate': true_rate,
                    'false_rate': false_rate,
                    'diff': diff,
                    'n_true': n_true,
                    'n_false': n_false,
                })
    
    return pl.DataFrame(results) if results else None


# ================================================================
# Main
# ================================================================
def main():
    with ExecutionGuard.enter('breakout_analysis'):
        # 1. 加载数据
        print("=" * 80)
        print("1. 加载replay数据")
        print("=" * 80)
        top20 = load_replay_top20()
        if top20 is None:
            print("无replay数据")
            return
        
        prices = load_prices()
        prices = compute_forward_returns(prices)
        
        # 2. 分类
        print("\n" + "=" * 80)
        print("2. 分类真突破/假突破")
        print("=" * 80)
        true_brk, false_brk = classify_breakout(top20, prices)
        
        # 合并
        all_brk = pl.concat([true_brk, false_brk], how='diagonal_relaxed')
        print(f"  总计: {len(all_brk)} (真突破{len(true_brk)} + 假突破{len(false_brk)})")
        
        # 3. 定位临界点
        print("\n" + "=" * 80)
        print("3. 定位突破临界点")
        print("=" * 80)
        # 采样以加速（真突破和假突破各取2000个）
        import random
        random.seed(42)
        true_sample = true_brk.sample(min(2000, len(true_brk)))
        false_sample = false_brk.sample(min(2000, len(false_brk)))
        sample = pl.concat([true_sample, false_sample], how='diagonal_relaxed')
        
        pivots = find_breakout_pivot(prices, sample.to_dicts())
        if pivots is None or len(pivots) == 0:
            print("  无有效临界点")
            return
        
        print(f"  临界点: {len(pivots)} (真突破{len(pivots.filter(pl.col('category')=='true_breakout'))} + 假突破{len(pivots.filter(pl.col('category')=='false_breakout'))})")
        print(f"  临界点平均涨幅: {pivots['pivot_ret'].mean()*100:.2f}%")
        
        # 4. 加载CS+事件
        print("\n" + "=" * 80)
        print("4. 加载CS数据+计算事件")
        print("=" * 80)
        min_date = pivots['pivot_date'].min() - timedelta(days=10)
        max_date = pivots['pivot_date'].max() + timedelta(days=10)
        cs_df = load_cs_with_events(min_date, max_date)
        if cs_df is None:
            print("  无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        # 5. 分析事件差异
        print("\n" + "=" * 80)
        print("5. 分析临界点前后事件差异")
        print("=" * 80)
        result = analyze_pivot_events(pivots, cs_df)
        if result is None:
            print("  无事件数据")
            return
        
        events_df, event_cols = result
        comparison = compare_events(events_df, event_cols)
        if comparison is None:
            print("  无比较结果")
            return
        
        # 排序显示
        comparison = comparison.sort(['offset', 'diff'], descending=[False, True])
        
        print("\n--- 真突破>假突破的事件 (diff>0, 按diff降序) ---")
        for offset in ['before', 'pivot', 'after']:
            print(f"\n  [{offset}]")
            sub = comparison.filter(
                (pl.col('offset') == offset) & (pl.col('diff') > 0.03)
            ).head(20)
            if len(sub) == 0:
                print("    无显著差异事件")
                continue
            print(f"  {'event':<40} {'true%':>8} {'false%':>8} {'diff':>8}")
            print(f"  {'-'*70}")
            for r in sub.iter_rows(named=True):
                print(f"  {r['event']:<40} {r['true_rate']*100:>8.1f} {r['false_rate']*100:>8.1f} {r['diff']*100:>8.1f}")
        
        print("\n--- 假突破>真突破的事件 (diff<0, 按diff升序) ---")
        for offset in ['before', 'pivot', 'after']:
            print(f"\n  [{offset}]")
            sub = comparison.filter(
                (pl.col('offset') == offset) & (pl.col('diff') < -0.03)
            ).sort('diff').head(20)
            if len(sub) == 0:
                print("    无显著差异事件")
                continue
            print(f"  {'event':<40} {'true%':>8} {'false%':>8} {'diff':>8}")
            print(f"  {'-'*70}")
            for r in sub.iter_rows(named=True):
                print(f"  {r['event']:<40} {r['true_rate']*100:>8.1f} {r['false_rate']*100:>8.1f} {r['diff']*100:>8.1f}")
        
        # 保存结果
        PathGuard.ensure_dir(OUTPUT_DIR)
        comparison.write_parquet(str(OUTPUT_DIR / 'breakout_event_comparison.parquet'))
        pivots.write_parquet(str(OUTPUT_DIR / 'breakout_pivots.parquet'))
        print(f"\n结果已保存到 {OUTPUT_DIR}/breakout_event_comparison.parquet")


if __name__ == '__main__':
    main()
