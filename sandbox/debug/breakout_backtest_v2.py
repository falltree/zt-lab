#!/usr/bin/env python3
"""
新猎手因子V4: 事件硬过滤 + 排名

核心发现：
- 真突破特征: 因子极端化 (j_EXTREME_HIGH, rsi2_COLLAPSE, k_OVERBOUGHT)
- 假突破特征: 因子偏高但不极端 (j_NEUTRAL, rsi3_NEUTRAL, jqd_STRONG, rsi2_OVERBOUGHT)

策略：
1. 硬过滤: 必须有至少1个极端强势事件
2. 排除: 假突破特征事件
3. 在过滤后的股票池中用Hunter排名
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

# 极端强势事件（真突破特征，至少满足1个）
EXTREME_STRONG_EVENTS = [
    "j_EXTREME_HIGH",       # J值极端高
    "rsi2_COLLAPSE",        # RSI2崩塌（>80极端）
    "rsi1_COLLAPSE",        # RSI1崩塌
    "rsi3_OVERBOUGHT",      # RSI3超买
    "k_OVERBOUGHT",         # K超买
    "d_OVERBOUGHT",         # D超买
    "adtm_EXHAUSTING",      # ADTM耗尽
]

# 假突破特征事件（排除）
FALSE_SIGNAL_EVENTS = [
    "j_NEUTRAL",            # J中性（不够极端）
    "rsi3_NEUTRAL",         # RSI3中性
    "jqd_STRONG",           # JQD强（加速度过热）
    "rsi2_OVERBOUGHT",      # RSI2超买但未崩塌
    "rsi1_brk_70_up",       # RSI1刚突破70
    "band_width_WIDE",      # 带宽过宽
    "vol_NORMAL_to_SURGE",  # 量突发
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
    return cs_df


def compute_hunter_v4(day_cs):
    """
    新猎手因子V4: 事件硬过滤 + 排名
    
    1. 先过滤: 至少1个极端强势事件
    2. 排除: 假突破特征事件
    3. 在过滤后的股票池中用Hunter排名
    """
    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    }
    
    # 1. 极端强势事件过滤
    available_extreme = [e for e in EXTREME_STRONG_EVENTS if e in day_cs.columns]
    if not available_extreme:
        return None
    
    extreme_sum = pl.lit(0.0)
    for e in available_extreme:
        extreme_sum = extreme_sum + pl.col(e).fill_null(0.0)
    
    day_cs = day_cs.with_columns(extreme_sum.alias('_extreme_count'))
    filtered = day_cs.filter(pl.col('_extreme_count') > 0)
    
    if len(filtered) < 5:
        # 如果过滤后太少，放宽条件
        filtered = day_cs
    
    # 2. 排除假突破特征
    available_false = [e for e in FALSE_SIGNAL_EVENTS if e in filtered.columns]
    if available_false:
        false_sum = pl.lit(0.0)
        for e in available_false:
            false_sum = false_sum + pl.col(e).fill_null(0.0)
        filtered = filtered.with_columns(false_sum.alias('_false_count'))
        # 只排除假突破信号强的（>=2个假突破特征）
        no_false = filtered.filter(pl.col('_false_count') < 2)
        if len(no_false) >= 20:
            filtered = no_false
    
    # 3. Hunter排名
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in filtered.columns}
    if not avail:
        return None
    
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    
    hunter_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    
    # 4. 事件加分（极端事件越多越好）
    scored = filtered.select([
        pl.col('symbol'),
        hunter_rank.alias('rank_score'),
        pl.col('_extreme_count').alias('extreme_count'),
    ]).with_columns(
        (pl.col('rank_score') * 0.7 + pl.col('extreme_count') * 0.3 / len(available_extreme)).alias('v4_score')
    )
    
    return scored.sort('v4_score', descending=True)


def compute_hunter_v5(day_cs):
    """
    新猎手因子V5: 纯事件驱动选股
    
    不用排名，完全用事件组合选股
    """
    # 极端强势事件权重
    EXTREME_WEIGHTS = {
        "j_EXTREME_HIGH": 3.0,
        "rsi2_COLLAPSE": 2.5,
        "rsi1_COLLAPSE": 2.0,
        "rsi3_OVERBOUGHT": 1.5,
        "k_OVERBOUGHT": 1.5,
        "d_OVERBOUGHT": 1.0,
        "adtm_EXHAUSTING": 1.0,
    }
    
    # 正面辅助事件
    POSITIVE_EVENTS = {
        "band_width_NORMALIZING": 1.5,
        "dea_POSITIVE": 1.0,
        "dif_POSITIVE": 1.0,
        "pdi_TRENDING": 1.0,
        "mavol5_RISING": 1.0,
        "vol_SURGE": 1.0,
        "vol_x_mavol5_golden": 1.0,
        "zl12_POSITIVE": 0.8,
        "zl6_POSITIVE": 0.8,
        "jqd_NEUTRAL": 0.8,  # JQD中性（未过热）
    }
    
    # 负面事件（扣分）
    NEGATIVE_EVENTS = {
        "j_NEUTRAL": -2.0,
        "rsi3_NEUTRAL": -1.5,
        "jqd_STRONG": -1.5,
        "rsi2_OVERBOUGHT": -1.0,
        "rsi1_brk_70_up": -1.0,
        "band_width_WIDE": -0.8,
        "vol_NORMAL_to_SURGE": -0.8,
        "rsi2_NEUTRAL_to_OVERBOUGHT": -0.8,
        "mavol35_FALLING": -0.5,
        "mavol5_FALLING": -0.5,
        "dea_NEGATIVE": -0.5,
        "dif_NEGATIVE": -0.5,
    }
    
    # 计算综合事件分
    score = pl.lit(0.0)
    
    for ev, w in EXTREME_WEIGHTS.items():
        if ev in day_cs.columns:
            score = score + pl.col(ev).fill_null(0.0) * w
    
    for ev, w in POSITIVE_EVENTS.items():
        if ev in day_cs.columns:
            score = score + pl.col(ev).fill_null(0.0) * w
    
    for ev, w in NEGATIVE_EVENTS.items():
        if ev in day_cs.columns:
            score = score + pl.col(ev).fill_null(0.0) * w
    
    scored = day_cs.select([
        pl.col('symbol'),
        score.alias('v5_score'),
    ])
    
    return scored.sort('v5_score', descending=True)


def backtest_strategy(cs_df, prices, strategy_fn, strategy_name):
    """回测某个选股策略"""
    all_dates = sorted(cs_df['date'].unique().to_list())
    all_dates = [d for d in all_dates if date_type(2022, 1, 1) <= d <= date_type(2026, 6, 15)]
    
    top20_list = []
    for i, d in enumerate(all_dates):
        day_cs = cs_df.filter(pl.col('date') == d)
        if day_cs.is_empty():
            continue
        scored = strategy_fn(day_cs)
        if scored is None or len(scored) < 5:
            continue
        top = scored.head(20).with_columns(
            pl.lit(d).alias('date'),
        )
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
    with ExecutionGuard.enter('breakout_backtest_v2'):
        print("=" * 80)
        print("加载数据...")
        print("=" * 80)
        prices = load_prices()
        cs_df = load_cs_with_events(date_type(2022, 1, 1), date_type(2026, 6, 18))
        if cs_df is None:
            print("无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        # V4: 事件硬过滤 + 排名
        print("\n" + "=" * 80)
        print("V4: 事件硬过滤 + Hunter排名")
        print("=" * 80)
        v4_result = backtest_strategy(cs_df, prices, compute_hunter_v4, "V4")
        
        # V5: 纯事件驱动
        print("\n" + "=" * 80)
        print("V5: 纯事件驱动选股")
        print("=" * 80)
        v5_result = backtest_strategy(cs_df, prices, compute_hunter_v5, "V5")
        
        # 保存最佳结果
        if v5_result is not None:
            v5_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v5_top20.parquet'))
            print(f"\nV5结果已保存到 {OUTPUT_DIR}/new_hunter_v5_top20.parquet")
        if v4_result is not None:
            v4_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v4_top20.parquet'))
            print(f"V4结果已保存到 {OUTPUT_DIR}/new_hunter_v4_top20.parquet")


if __name__ == '__main__':
    main()
