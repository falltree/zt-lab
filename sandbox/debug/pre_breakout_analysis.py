#!/usr/bin/env python3
"""
提前预测分析：找到"将要强势突破"的股票

核心思路：
1. 不分析pivot日，而是分析pivot日前3-5天（突破前夜）
2. 找到真突破股票在突破前夜的因子/事件特征
3. 这些特征应该是"蓄势待发"而非"已经强势"
4. 用突破前夜特征构建新猎手因子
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


def load_replay_top20():
    dfs = []
    v2_path = PathGuard.get_predictions_path('civilization', 'top20_all.parquet')
    if PathGuard.exists(v2_path):
        df = PathGuard.read_parquet(str(v2_path))
        df = df.with_columns(pl.lit('v2').alias('source'))
        dfs.append(df)
    v21_path = PathGuard.get_predictions_path('acos21', 'top20_all.parquet')
    if PathGuard.exists(v21_path):
        df = PathGuard.read_parquet(str(v21_path))
        df = df.with_columns(pl.lit('v21').alias('source'))
        dfs.append(df)
    top20 = pl.concat(dfs, how='diagonal_relaxed')
    if top20['date'].dtype == pl.String:
        top20 = top20.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    top20 = top20.filter(
        (pl.col('date').dt.year() >= 2022) & (pl.col('date').dt.year() <= 2026)
    )
    if 'species_id' in top20.columns:
        top20 = top20.filter(pl.col('species_id') == 'SP_HUNTER')
    return top20


def load_prices():
    raw_base = PathGuard.get_raw_path('daily')
    dfs = []
    for year in range(2021, 2027):
        year_dir = raw_base / f'year={year}'
        if not year_dir.exists(): continue
        for month_dir in sorted(year_dir.glob('month=*')):
            for f in month_dir.glob('*.parquet'):
                try:
                    df = PathGuard.read_parquet(str(f))
                    dfs.append(df.select(['symbol', 'date', 'close', 'high', 'low', 'volume']))
                except: pass
    raw = pl.concat(dfs).unique(subset=['date', 'symbol']).sort(['symbol', 'date'])
    raw = raw.filter(pl.col('close') > 0)
    raw = raw.with_columns([
        pl.col('close').shift(-3).over('symbol').alias('c3'),
        pl.col('close').shift(-5).over('symbol').alias('c5'),
        pl.col('close').shift(-10).over('symbol').alias('c10'),
    ]).with_columns([
        (pl.col('c3')/pl.col('close')-1).alias('t3_ret'),
        (pl.col('c5')/pl.col('close')-1).alias('t5_ret'),
        (pl.col('c10')/pl.col('close')-1).alias('t10_ret'),
    ])
    for c in ['t3_ret','t5_ret','t10_ret']:
        raw = raw.with_columns(pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c))
    return raw


def load_cs_with_events(start_date, end_date):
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
        if year_val is None or month_val is None: continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1) and \
           file_date <= date_type(end_date.year, end_date.month, 1):
            try: dfs.append(pl.read_parquet(str(f)))
            except: pass
    if not dfs: return None
    cs_df = pl.concat(dfs, how='diagonal_relaxed')
    cs_df = cs_df.filter((pl.col('date') >= start_date) & (pl.col('date') <= end_date))
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if 'code' in event_wide.columns and 'symbol' not in event_wide.columns:
        event_wide = event_wide.rename({'code': 'symbol'})
    ev_cols = [c for c in event_wide.columns if c not in ('date', 'symbol')]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )
    cs_df = cs_df.join(event_wide, on=['symbol', 'date'], how='left')
    
    # 合并临界事件
    from trainer.civilization.civilization_runtime import CivilizationRuntime
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, end_date.strftime('%Y%m%d'))
    
    return cs_df


def find_pivots(prices, top20_records, lookback=15):
    """定位突破临界点"""
    pivots = []
    for rec in top20_records:
        symbol = rec['symbol']
        list_date = rec['date']
        category = rec['category']
        stock_prices = prices.filter(
            (pl.col('symbol') == symbol) &
            (pl.col('date') <= list_date) &
            (pl.col('date') >= list_date - timedelta(days=lookback * 2))
        ).sort('date').tail(lookback + 1)
        if len(stock_prices) < 5: continue
        stock_prices = stock_prices.with_columns(
            (pl.col('close') / pl.col('close').shift(1) - 1).alias('daily_ret')
        ).filter(pl.col('daily_ret').is_not_null())
        if len(stock_prices) == 0: continue
        max_ret_row = stock_prices.sort('daily_ret', descending=True).head(1)
        if len(max_ret_row) == 0: continue
        max_ret = max_ret_row['daily_ret'][0]
        pivot_date = max_ret_row['date'][0]
        if max_ret < 0.03: continue
        pivots.append({
            'symbol': symbol, 'list_date': list_date,
            'pivot_date': pivot_date, 'pivot_ret': max_ret, 'category': category,
        })
    return pl.DataFrame(pivots) if pivots else None


def analyze_pre_breakout(pivots, cs_df, days_before=3):
    """
    分析突破前N天的事件特征（关键：不是pivot日，而是pivot日前几天）
    """
    # 获取所有因子列和事件列
    factor_cols = ['pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
                   'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 'rsi1', 'rsi2', 'rsi3',
                   'k', 'd', 'j', 'vol', 'mavol5', 'mavol35', 'adtm',
                   'mb', 'ub', 'lb', 'bb', 'band_width', 'dif', 'dea', 'macd', 'cci']
    ce_cols = ['ce_compression_setup', 'ce_decel_bull', 'ce_decel_bear',
               'ce_div_build_bull', 'ce_div_build_bear', 'ce_sync_bull', 'ce_propagation']
    
    all_cols = factor_cols + ce_cols
    event_cols = [c for c in cs_df.columns if c not in 
                  ['symbol', 'date', 'name', 'close', 'open', 'high', 'low', 'volume', 'amount',
                   'year', 'month'] + factor_cols]
    all_cols = factor_cols + ce_cols + event_cols
    all_cols = [c for c in all_cols if c in cs_df.columns]
    
    print(f"  分析列数: {len(all_cols)} (因子{len(factor_cols)} + CE{len(ce_cols)} + 事件{len(event_cols)})")
    
    # 对每个pivot，获取前days_before天的数据
    all_data = []
    for pivot in pivots.iter_rows(named=True):
        symbol = pivot['symbol']
        pivot_date = pivot['pivot_date']
        category = pivot['category']
        
        # 获取pivot日前days_before天的CS数据
        for offset in range(-days_before, 0):  # -3, -2, -1
            target_date = pivot_date + timedelta(days=offset)
            row = cs_df.filter(
                (pl.col('symbol') == symbol) & (pl.col('date') == target_date)
            )
            if len(row) == 0: continue
            
            data = {
                'symbol': symbol, 'category': category,
                'offset': offset, 'pivot_date': pivot_date, 'target_date': target_date,
            }
            for col in all_cols:
                if col in row.columns:
                    data[col] = row[col][0]
                else:
                    data[col] = 0.0
            all_data.append(data)
    
    if not all_data:
        return None, None
    
    df = pl.DataFrame(all_data)
    return df, all_cols


def compare_pre_breakout(df, all_cols, factor_cols, ce_cols):
    """比较真突破vs假突破在突破前N天的特征差异"""
    results = []
    
    for offset in sorted(df['offset'].unique().to_list()):
        subset = df.filter(pl.col('offset') == offset)
        true_df = subset.filter(pl.col('category') == 'true_breakout')
        false_df = subset.filter(pl.col('category') == 'false_breakout')
        
        n_true = len(true_df)
        n_false = len(false_df)
        if n_true == 0 or n_false == 0: continue
        
        for col in all_cols:
            true_vals = true_df[col].drop_nulls()
            false_vals = false_df[col].drop_nulls()
            if len(true_vals) == 0 or len(false_vals) == 0: continue
            
            true_mean = true_vals.mean()
            false_mean = false_vals.mean()
            
            # 对于事件列（0/1），计算触发率
            if col not in factor_cols:
                true_rate = true_df[col].filter(true_df[col] > 0).len() / n_true
                false_rate = false_df[col].filter(false_df[col] > 0).len() / n_false
                diff = true_rate - false_rate
                if true_rate > 0.02 or false_rate > 0.02:
                    results.append({
                        'feature': col, 'offset': offset,
                        'true_val': true_rate, 'false_val': false_rate,
                        'diff': diff, 'type': 'event',
                    })
            else:
                # 对于因子列，计算均值差异
                diff = true_mean - false_mean
                # 标准化差异
                std = float(true_vals.std() + false_vals.std()) / 2
                if std > 0:
                    norm_diff = diff / std
                else:
                    norm_diff = 0
                if abs(norm_diff) > 0.05:
                    results.append({
                        'feature': col, 'offset': offset,
                        'true_val': true_mean, 'false_val': false_mean,
                        'diff': diff, 'type': 'factor', 'norm_diff': norm_diff,
                    })
    
    return pl.DataFrame(results) if results else None


def main():
    with ExecutionGuard.enter('pre_breakout_analysis'):
        print("=" * 80)
        print("1. 加载数据")
        print("=" * 80)
        top20 = load_replay_top20()
        prices = load_prices()
        
        # 分类
        joined = top20.select(['symbol', 'date', 'source']).join(
            prices.select(['symbol', 'date', 'close', 't3_ret', 't5_ret', 't10_ret']),
            on=['symbol', 'date'], how='inner'
        )
        true_brk = joined.filter(pl.col('t5_ret') > 0.10).with_columns(
            pl.lit('true_breakout').alias('category'))
        false_brk = joined.filter(
            (pl.col('t3_ret') < 0.03) & (pl.col('t5_ret') < 0) & (pl.col('t10_ret') < 0)
        ).with_columns(pl.lit('false_breakout').alias('category'))
        all_brk = pl.concat([true_brk, false_brk], how='diagonal_relaxed')
        print(f"  真突破: {len(true_brk)}, 假突破: {len(false_brk)}")
        
        # 采样
        import random
        random.seed(42)
        sample = pl.concat([
            true_brk.sample(min(2000, len(true_brk))),
            false_brk.sample(min(2000, len(false_brk))),
        ], how='diagonal_relaxed')
        
        # 定位临界点
        print("\n定位临界点...")
        pivots = find_pivots(prices, sample.to_dicts())
        if pivots is None or len(pivots) == 0:
            print("无有效临界点")
            return
        print(f"  临界点: {len(pivots)}")
        
        # 加载CS+事件
        print("\n加载CS+事件数据...")
        min_date = pivots['pivot_date'].min() - timedelta(days=15)
        max_date = pivots['pivot_date'].max() + timedelta(days=15)
        cs_df = load_cs_with_events(min_date, max_date)
        if cs_df is None:
            print("无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        # 分析突破前3天
        print("\n" + "=" * 80)
        print("2. 分析突破前3天的事件特征差异")
        print("=" * 80)
        
        factor_cols = ['pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
                       'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 'rsi1', 'rsi2', 'rsi3',
                       'k', 'd', 'j', 'vol', 'mavol5', 'mavol35', 'adtm',
                       'mb', 'ub', 'lb', 'bb', 'band_width', 'dif', 'dea', 'macd', 'cci']
        ce_cols = ['ce_compression_setup', 'ce_decel_bull', 'ce_decel_bear',
                   'ce_div_build_bull', 'ce_div_build_bear', 'ce_sync_bull', 'ce_propagation']
        
        df, all_cols = analyze_pre_breakout(pivots, cs_df, days_before=3)
        if df is None:
            print("无数据")
            return
        
        comparison = compare_pre_breakout(df, all_cols, factor_cols, ce_cols)
        if comparison is None:
            print("无比较结果")
            return
        
        # 显示结果
        print("\n--- 真突破>假突破的事件 (突破前，按diff降序) ---")
        for offset in [-3, -2, -1]:
            print(f"\n  [突破前{abs(offset)}天]")
            sub = comparison.filter(
                (pl.col('offset') == offset) & (pl.col('type') == 'event') & (pl.col('diff') > 0.02)
            ).sort('diff', descending=True).head(25)
            if len(sub) == 0:
                print("    无显著差异")
                continue
            print(f"  {'事件':<45} {'真突破%':>8} {'假突破%':>8} {'diff':>8}")
            print(f"  {'-'*75}")
            for r in sub.iter_rows(named=True):
                print(f"  {r['feature']:<45} {r['true_val']*100:>8.1f} {r['false_val']*100:>8.1f} {r['diff']*100:>8.1f}")
        
        print("\n--- 假突破>真突破的事件 (突破前，按diff升序) ---")
        for offset in [-3, -2, -1]:
            print(f"\n  [突破前{abs(offset)}天]")
            sub = comparison.filter(
                (pl.col('offset') == offset) & (pl.col('type') == 'event') & (pl.col('diff') < -0.02)
            ).sort('diff').head(25)
            if len(sub) == 0:
                print("    无显著差异")
                continue
            print(f"  {'事件':<45} {'真突破%':>8} {'假突破%':>8} {'diff':>8}")
            print(f"  {'-'*75}")
            for r in sub.iter_rows(named=True):
                print(f"  {r['feature']:<45} {r['true_val']*100:>8.1f} {r['false_val']*100:>8.1f} {r['diff']*100:>8.1f}")
        
        # 因子均值差异
        print("\n--- 因子均值差异 (突破前3天) ---")
        for offset in [-3, -2, -1]:
            print(f"\n  [突破前{abs(offset)}天]")
            sub = comparison.filter(
                (pl.col('offset') == offset) & (pl.col('type') == 'factor')
            ).sort('norm_diff', descending=True).head(15)
            if len(sub) == 0: continue
            print(f"  {'因子':<20} {'真突破均值':>12} {'假突破均值':>12} {'差异':>10} {'标准化差异':>12}")
            print(f"  {'-'*70}")
            for r in sub.iter_rows(named=True):
                print(f"  {r['feature']:<20} {r['true_val']:>12.2f} {r['false_val']:>12.2f} {r['diff']:>10.2f} {r['norm_diff']:>12.3f}")
        
        # 保存
        comparison.write_parquet(str(OUTPUT_DIR / 'pre_breakout_comparison.parquet'))
        print(f"\n结果已保存到 {OUTPUT_DIR}/pre_breakout_comparison.parquet")


if __name__ == '__main__':
    main()
