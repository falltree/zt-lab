#!/usr/bin/env python3
"""
新猎手因子V6: 事件过滤 + 因子变化率排名

核心思路：
- 不选"已经最强势"的股票（涨势可能结束）
- 选"正在加速变强"的股票（趋势还在早期/中期）
- 用因子3日变化率替代绝对值排名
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

# 极端强势事件（过滤条件）
EXTREME_STRONG_EVENTS = [
    "j_EXTREME_HIGH", "rsi2_COLLAPSE", "rsi1_COLLAPSE",
    "rsi3_OVERBOUGHT", "k_OVERBOUGHT", "d_OVERBOUGHT", "adtm_EXHAUSTING",
]

# 假突破特征事件
FALSE_SIGNAL_EVENTS = [
    "j_NEUTRAL", "rsi3_NEUTRAL", "jqd_STRONG", "rsi2_OVERBOUGHT",
    "rsi1_brk_70_up", "band_width_WIDE", "vol_NORMAL_to_SURGE",
]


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
                    dfs.append(df.select(['symbol', 'date', 'close']))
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
    
    # 计算因子3日变化率
    cs_df = cs_df.sort(['symbol', 'date'])
    momentum_factors = ['cci', 'j', 'rsi1', 'k', 'macd', 'dif', 'bb', 'adx', 'qd', 'jqd']
    for f in momentum_factors:
        if f in cs_df.columns:
            cs_df = cs_df.with_columns(
                (pl.col(f) - pl.col(f).shift(3).over('symbol')).alias(f'{f}_chg3')
            )
    
    return cs_df


def compute_hunter_v6(day_cs):
    """
    V6: 事件过滤 + 因子变化率排名
    
    1. 事件过滤（同V4）
    2. 用因子3日变化率排名（选加速变强的股票）
    3. 结合绝对值排名（50%）和变化率排名（50%）
    """
    # 1. 事件过滤
    available_extreme = [e for e in EXTREME_STRONG_EVENTS if e in day_cs.columns]
    if not available_extreme:
        return None
    
    extreme_sum = pl.lit(0.0)
    for e in available_extreme:
        extreme_sum = extreme_sum + pl.col(e).fill_null(0.0)
    
    day_cs = day_cs.with_columns(extreme_sum.alias('_extreme_count'))
    filtered = day_cs.filter(pl.col('_extreme_count') > 0)
    
    if len(filtered) < 5:
        filtered = day_cs
    
    # 排除假突破
    available_false = [e for e in FALSE_SIGNAL_EVENTS if e in filtered.columns]
    if available_false:
        false_sum = pl.lit(0.0)
        for e in available_false:
            false_sum = false_sum + pl.col(e).fill_null(0.0)
        filtered = filtered.with_columns(false_sum.alias('_false_count'))
        no_false = filtered.filter(pl.col('_false_count') < 2)
        if len(no_false) >= 20:
            filtered = no_false
    
    # 2. 绝对值排名（原始Hunter）
    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    }
    
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in filtered.columns}
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    abs_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    
    # 3. 变化率排名（选加速变强的）
    CHG_WEIGHTS = {
        "cci_chg3": 2.0, "j_chg3": 2.0, "rsi1_chg3": 1.5,
        "k_chg3": 1.5, "macd_chg3": 1.5, "dif_chg3": 1.0,
        "bb_chg3": 1.0, "adx_chg3": 1.0, "qd_chg3": 1.5, "jqd_chg3": 1.0,
    }
    
    avail_chg = {f: w for f, w in CHG_WEIGHTS.items() if f in filtered.columns}
    if avail_chg:
        chg_rank_exprs = []
        chg_w_list = []
        for f, w in avail_chg.items():
            abs_w = abs(w)
            chg_w_list.append(abs_w)
            chg_rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
        chg_rank = pl.sum_horizontal(chg_rank_exprs) / sum(chg_w_list)
    else:
        chg_rank = pl.lit(0.5)
    
    # 4. 综合: 50%绝对值 + 30%变化率 + 20%事件
    scored = filtered.select([
        pl.col('symbol'),
        abs_rank.alias('abs_rank'),
        chg_rank.alias('chg_rank'),
        pl.col('_extreme_count').alias('extreme_count'),
    ]).with_columns(
        (pl.col('abs_rank') * 0.50 + pl.col('chg_rank') * 0.30 + 
         pl.col('extreme_count') * 0.20 / max(len(available_extreme), 1)).alias('v6_score')
    )
    
    return scored.sort('v6_score', descending=True)


def compute_hunter_v7(day_cs):
    """
    V7: 纯变化率排名 + 事件过滤
    
    完全不用绝对值排名，只用因子变化率
    """
    # 事件过滤
    available_extreme = [e for e in EXTREME_STRONG_EVENTS if e in day_cs.columns]
    if not available_extreme:
        return None
    
    extreme_sum = pl.lit(0.0)
    for e in available_extreme:
        extreme_sum = extreme_sum + pl.col(e).fill_null(0.0)
    
    day_cs = day_cs.with_columns(extreme_sum.alias('_extreme_count'))
    filtered = day_cs.filter(pl.col('_extreme_count') > 0)
    
    if len(filtered) < 5:
        filtered = day_cs
    
    # 排除假突破
    available_false = [e for e in FALSE_SIGNAL_EVENTS if e in filtered.columns]
    if available_false:
        false_sum = pl.lit(0.0)
        for e in available_false:
            false_sum = false_sum + pl.col(e).fill_null(0.0)
        filtered = filtered.with_columns(false_sum.alias('_false_count'))
        no_false = filtered.filter(pl.col('_false_count') < 2)
        if len(no_false) >= 20:
            filtered = no_false
    
    # 纯变化率排名
    CHG_WEIGHTS = {
        "cci_chg3": 2.0, "j_chg3": 2.0, "rsi1_chg3": 1.5,
        "k_chg3": 1.5, "macd_chg3": 1.5, "dif_chg3": 1.0,
        "bb_chg3": 1.0, "adx_chg3": 1.0, "qd_chg3": 1.5, "jqd_chg3": 1.0,
    }
    
    avail_chg = {f: w for f, w in CHG_WEIGHTS.items() if f in filtered.columns}
    if not avail_chg:
        return None
    
    chg_rank_exprs = []
    chg_w_list = []
    for f, w in avail_chg.items():
        abs_w = abs(w)
        chg_w_list.append(abs_w)
        chg_rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    chg_rank = pl.sum_horizontal(chg_rank_exprs) / sum(chg_w_list)
    
    scored = filtered.select([
        pl.col('symbol'),
        chg_rank.alias('v7_score'),
    ])
    
    return scored.sort('v7_score', descending=True)


def backtest_strategy(cs_df, prices, strategy_fn, strategy_name):
    all_dates = sorted(cs_df['date'].unique().to_list())
    all_dates = [d for d in all_dates if date_type(2022, 1, 1) <= d <= date_type(2026, 6, 15)]
    
    top20_list = []
    for i, d in enumerate(all_dates):
        day_cs = cs_df.filter(pl.col('date') == d)
        if day_cs.is_empty(): continue
        scored = strategy_fn(day_cs)
        if scored is None or len(scored) < 5: continue
        top = scored.head(20).with_columns(pl.lit(d).alias('date'))
        top20_list.append(top)
        if i % 200 == 0:
            print(f"  [{strategy_name}] 进度: {i}/{len(all_dates)}")
        gc.collect()
    
    if not top20_list:
        print(f"  [{strategy_name}] 无数据")
        return None
    
    top20 = pl.concat(top20_list, how='diagonal_relaxed')
    joined = top20.join(
        prices.select(['symbol', 'date', 'close', 't3_ret', 't5_ret', 't10_ret']),
        on=['symbol', 'date'], how='inner'
    ).with_columns(pl.col('date').dt.year().alias('year'))
    
    print(f"\n--- {strategy_name} 年度统计 ---")
    print(f"  {'年份':>6} {'N':>6} {'T+3均值%':>9} {'T+3胜率%':>9} {'T+5均值%':>9} {'T+5胜率%':>9} {'T+10均值%':>10} {'T+10胜率%':>10}")
    print(f"  {'-'*80}")
    
    stats = joined.group_by('year').agg([
        pl.len().alias('n'),
        pl.col('t3_ret').mean().alias('t3_mean'),
        pl.col('t3_ret').filter(pl.col('t3_ret') > 0).len().alias('t3_win'),
        pl.col('t3_ret').drop_nulls().len().alias('t3_count'),
        pl.col('t5_ret').mean().alias('t5_mean'),
        pl.col('t5_ret').filter(pl.col('t5_ret') > 0).len().alias('t5_win'),
        pl.col('t5_ret').drop_nulls().len().alias('t5_count'),
        pl.col('t10_ret').mean().alias('t10_mean'),
        pl.col('t10_ret').filter(pl.col('t10_ret') > 0).len().alias('t10_win'),
        pl.col('t10_ret').drop_nulls().len().alias('t10_count'),
    ]).sort('year')
    stats = stats.with_columns([
        (pl.col('t3_win')/pl.col('t3_count')*100).alias('t3_wr'),
        (pl.col('t5_win')/pl.col('t5_count')*100).alias('t5_wr'),
        (pl.col('t10_win')/pl.col('t10_count')*100).alias('t10_wr'),
    ])
    for r in stats.iter_rows(named=True):
        print(f"  {r['year']:>6} {r['n']:>6} {r['t3_mean']*100:>9.2f} {r['t3_wr']:>9.1f} {r['t5_mean']*100:>9.2f} {r['t5_wr']:>9.1f} {r['t10_mean']*100:>10.2f} {r['t10_wr']:>10.1f}")
    
    total = joined.select([
        pl.len().alias('n'),
        pl.col('t3_ret').mean().alias('t3_mean'),
        pl.col('t3_ret').filter(pl.col('t3_ret') > 0).len().alias('t3_win'),
        pl.col('t3_ret').drop_nulls().len().alias('t3_count'),
        pl.col('t5_ret').mean().alias('t5_mean'),
        pl.col('t5_ret').filter(pl.col('t5_ret') > 0).len().alias('t5_win'),
        pl.col('t5_ret').drop_nulls().len().alias('t5_count'),
        pl.col('t10_ret').mean().alias('t10_mean'),
        pl.col('t10_ret').filter(pl.col('t10_ret') > 0).len().alias('t10_win'),
        pl.col('t10_ret').drop_nulls().len().alias('t10_count'),
    ])
    total = total.with_columns([
        (pl.col('t3_win')/pl.col('t3_count')*100).alias('t3_wr'),
        (pl.col('t5_win')/pl.col('t5_count')*100).alias('t5_wr'),
        (pl.col('t10_win')/pl.col('t10_count')*100).alias('t10_wr'),
    ])
    r = total.to_dicts()[0]
    print(f"  {'-'*80}")
    print(f"  {'总计':>6} {r['n']:>6} {r['t3_mean']*100:>9.2f} {r['t3_wr']:>9.1f} {r['t5_mean']*100:>9.2f} {r['t5_wr']:>9.1f} {r['t10_mean']*100:>10.2f} {r['t10_wr']:>10.1f}")
    
    return joined


def main():
    with ExecutionGuard.enter('breakout_backtest_v3'):
        print("=" * 80)
        print("加载数据...")
        print("=" * 80)
        prices = load_prices()
        cs_df = load_cs_with_events(date_type(2022, 1, 1), date_type(2026, 6, 18))
        if cs_df is None:
            print("无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        print("\n" + "=" * 80)
        print("V6: 事件过滤 + 绝对值排名(50%) + 变化率排名(30%) + 事件(20%)")
        print("=" * 80)
        v6_result = backtest_strategy(cs_df, prices, compute_hunter_v6, "V6")
        
        print("\n" + "=" * 80)
        print("V7: 事件过滤 + 纯变化率排名")
        print("=" * 80)
        v7_result = backtest_strategy(cs_df, prices, compute_hunter_v7, "V7")
        
        if v6_result is not None:
            v6_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v6_top20.parquet'))
        if v7_result is not None:
            v7_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v7_top20.parquet'))
        print(f"\n结果已保存")


if __name__ == '__main__':
    main()
