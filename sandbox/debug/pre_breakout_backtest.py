#!/usr/bin/env python3
"""
新猎手因子V8: 提前预测 — 选"将要突破"的股票

核心发现（突破前3天的事件差异）：
- 真突破前夜特征: RSI3超买 + MACD为正 + 布林上轨 + 量能上升 + PDI趋势
- 假突破前夜特征: RSI3中性 + 量能下降 + MACD为负 + PDI走弱

策略：
1. 选有强势特征但还没大幅拉升的股票
2. 量能配合（mavol5_RISING, vol_x_mavol5_golden）
3. 排除弱势特征股票
4. 用突破前夜差异最大的因子排名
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

# 突破前夜强势特征事件（真突破显著高）
PRE_STRONG_EVENTS = {
    "rsi3_OVERBOUGHT": 2.0,        # RSI3超买（长周期RSI进入强势区）
    "rsi3_NEUTRAL_to_OVERBOUGHT": 2.5,  # RSI3从中性转超买（正在变强！）
    "dea_POSITIVE": 1.5,            # DEA为正
    "dif_POSITIVE": 1.5,            # DIF为正
    "bb_ABOVE": 1.5,               # 布林上轨
    "mavol5_RISING": 2.0,          # 短期均量上升（量能配合）
    "mavol35_NEUTRAL": 1.0,        # 长期均量中性（不下降）
    "pdi_TRENDING": 1.5,           # PDI趋势中
    "band_width_EXTREME": 1.0,     # 带宽极端
    "band_width_NORMALIZING": 1.0, # 带宽正常化
    "vol_x_mavol5_golden": 2.0,    # 量上穿5日均量
    "mavol5_x_mavol35_golden": 2.5, # 短期均量上穿长期（量能金叉！）
    "adtm_BULLISH": 1.0,           # ADTM看涨
    "adtm_EXHAUSTING": 1.0,        # ADTM耗尽
    "adx_MODERATE": 1.0,           # ADX中等（趋势正在形成）
    "jqd_NEUTRAL": 0.8,            # JQD中性（未过热）
    "jsd_STRONG": 0.8,             # JSD强
    "jzd_STRONG": 0.8,             # JZD强
    "j_EXTREME_HIGH": 1.5,         # J值极端高
    "k_OVERBOUGHT": 1.0,           # K超买
    "adtm_BULLISH_to_EXHAUSTING": 1.5,  # ADTM从看涨到耗尽
    "adtm_brk_0.5_up": 1.5,        # ADTM突破0.5
}

# 假突破前夜弱势特征事件（排除）
PRE_WEAK_EVENTS = {
    "rsi3_NEUTRAL": -2.0,          # RSI3中性（未进入强势区）
    "rsi3_OVERSOLD": -2.0,         # RSI3超卖
    "mavol35_FALLING": -1.5,       # 长期均量下降
    "mavol5_FALLING": -1.5,        # 短期均量下降
    "dea_NEGATIVE": -1.5,          # DEA为负
    "dif_NEGATIVE": -1.5,          # DIF为负
    "pdi_WEAKENING": -1.5,         # PDI走弱
    "bb_NEUTRAL": -1.0,            # 布林中性
    "mdi_TRENDING": -1.0,          # MDI趋势（空头）
    "band_width_WIDE": -0.8,       # 带宽过宽
    "band_width_EXPANDING": -0.8,  # 带宽扩张过度
    "rsi2_OVERSOLD": -1.0,         # RSI2超卖
    "rsi1_OVERSOLD": -1.0,         # RSI1超卖
    "pdi_x_mdi_death": -1.5,       # PDI下穿MDI
    "jqd_STRONG": -0.8,            # JQD过强（加速度过热）
}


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
    
    # join close价格（CS数据不含close）
    raw_base = PathGuard.get_raw_path('daily')
    raw_dfs = []
    for year in range(start_date.year, end_date.year + 1):
        year_dir = raw_base / f'year={year}'
        if not year_dir.exists(): continue
        for month_dir in sorted(year_dir.glob('month=*')):
            for f in month_dir.glob('*.parquet'):
                try:
                    raw_dfs.append(PathGuard.read_parquet(str(f)).select(['symbol', 'date', 'close']))
                except: pass
    if raw_dfs:
        close_df = pl.concat(raw_dfs).unique(subset=['date', 'symbol'])
        cs_df = cs_df.join(close_df, on=['symbol', 'date'], how='left')
    
    # 计算近5天涨幅（用于排除已经大涨的股票）
    cs_df = cs_df.sort(['symbol', 'date'])
    cs_df = cs_df.with_columns(
        (pl.col('close') / pl.col('close').shift(5).over('symbol') - 1).alias('ret_5d')
    )
    
    return cs_df


def compute_hunter_v8(day_cs):
    """
    V8: 提前预测 — 选"将要突破"的股票
    
    1. 事件评分（突破前夜特征）
    2. 因子排名（突破前差异最大的因子）
    3. 排除已大涨股票（近5天涨幅<8%）
    """
    # 1. 事件评分
    strong_score = pl.lit(0.0)
    for ev, w in PRE_STRONG_EVENTS.items():
        if ev in day_cs.columns:
            strong_score = strong_score + pl.col(ev).fill_null(0.0) * w
    
    weak_score = pl.lit(0.0)
    for ev, w in PRE_WEAK_EVENTS.items():
        if ev in day_cs.columns:
            weak_score = weak_score + pl.col(ev).fill_null(0.0) * abs(w)
    
    # 2. 因子排名（突破前差异最大的因子）
    # 真突破前1天因子均值显著高: dea, dif, k, d, sd, zd, qd, j, adtm
    RANK_WEIGHTS = {
        "dea": 2.0,   # 标准化差异0.131（最高）
        "dif": 2.0,   # 0.124
        "k": 1.5,     # 0.105
        "d": 1.5,     # 0.102
        "sd": 1.5,    # 0.101
        "zd": 1.5,    # 0.097
        "qd": 1.5,    # 0.096
        "j": 1.3,     # 0.091
        "adtm": 1.0,  # 0.084
        "vol": 0.8,   # 0.069
    }
    
    avail = {f: w for f, w in RANK_WEIGHTS.items() if f in day_cs.columns}
    if not avail:
        return None
    
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    factor_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    
    # 3. 综合评分
    total_strong_w = sum(PRE_STRONG_EVENTS.values())
    total_weak_w = sum(abs(v) for v in PRE_WEAK_EVENTS.values())
    
    scored = day_cs.select([
        pl.col('symbol'),
        factor_rank.alias('factor_rank'),
        (strong_score / total_strong_w).alias('strong_event'),
        (weak_score / total_weak_w).alias('weak_event'),
    ]).with_columns(
        pl.when(pl.col('weak_event').is_null()).then(0.0).otherwise(pl.col('weak_event')).alias('weak_event')
    ).with_columns(
        # 综合分: 40%因子排名 + 40%强势事件 - 20%弱势事件
        (pl.col('factor_rank') * 0.40 + 
         pl.col('strong_event') * 0.40 - 
         pl.col('weak_event') * 0.20).alias('v8_score')
    )
    
    # 排除近5天涨幅>8%的股票（已经大涨，不是"将要突破"）
    if 'ret_5d' in day_cs.columns:
        ret_5d = day_cs.select(['symbol', 'ret_5d'])
        scored = scored.join(ret_5d, on='symbol', how='left')
        # 不硬排除，而是扣分：涨幅越大扣分越多
        scored = scored.with_columns(
            pl.when(pl.col('ret_5d').is_null() | pl.col('ret_5d').is_nan())
             .then(0.0)
             .otherwise(pl.col('ret_5d'))
             .alias('ret_5d')
        ).with_columns(
            # 涨幅>8%开始扣分，>15%扣完
            (pl.col('v8_score') - 
             pl.when(pl.col('ret_5d') > 0.08)
              .then((pl.col('ret_5d') - 0.08) * 3.0)
              .otherwise(0.0)
            ).alias('v8_score')
        )
    
    return scored.sort('v8_score', descending=True)


def compute_hunter_v9(day_cs):
    """
    V9: 纯事件驱动 — 完全用突破前夜事件选股
    
    不用因子排名，只用事件组合
    """
    # 强势事件
    strong_score = pl.lit(0.0)
    for ev, w in PRE_STRONG_EVENTS.items():
        if ev in day_cs.columns:
            strong_score = strong_score + pl.col(ev).fill_null(0.0) * w
    
    # 弱势事件
    weak_score = pl.lit(0.0)
    for ev, w in PRE_WEAK_EVENTS.items():
        if ev in day_cs.columns:
            weak_score = weak_score + pl.col(ev).fill_null(0.0) * abs(w)
    
    scored = day_cs.select([
        pl.col('symbol'),
        strong_score.alias('strong_score'),
        weak_score.alias('weak_score'),
    ]).with_columns(
        pl.when(pl.col('weak_score').is_null()).then(0.0).otherwise(pl.col('weak_score')).alias('weak_score')
    ).with_columns(
        (pl.col('strong_score') - pl.col('weak_score')).alias('v9_score')
    )
    
    # 扣分已大涨股票
    if 'ret_5d' in day_cs.columns:
        ret_5d = day_cs.select(['symbol', 'ret_5d'])
        scored = scored.join(ret_5d, on='symbol', how='left')
        scored = scored.with_columns(
            pl.when(pl.col('ret_5d').is_null() | pl.col('ret_5d').is_nan())
             .then(0.0)
             .otherwise(pl.col('ret_5d'))
             .alias('ret_5d')
        ).with_columns(
            (pl.col('v9_score') - 
             pl.when(pl.col('ret_5d') > 0.08)
              .then((pl.col('ret_5d') - 0.08) * 5.0)
              .otherwise(0.0)
            ).alias('v9_score')
        )
    
    return scored.sort('v9_score', descending=True)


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
    with ExecutionGuard.enter('pre_breakout_backtest'):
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
        print("V8: 因子排名(40%) + 强势事件(40%) - 弱势事件(20%) - 已大涨扣分")
        print("=" * 80)
        v8_result = backtest_strategy(cs_df, prices, compute_hunter_v8, "V8")
        
        print("\n" + "=" * 80)
        print("V9: 纯事件驱动 - 已大涨扣分")
        print("=" * 80)
        v9_result = backtest_strategy(cs_df, prices, compute_hunter_v9, "V9")
        
        if v8_result is not None:
            v8_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v8_top20.parquet'))
        if v9_result is not None:
            v9_result.write_parquet(str(OUTPUT_DIR / 'new_hunter_v9_top20.parquet'))
        print(f"\n结果已保存")


if __name__ == '__main__':
    main()
