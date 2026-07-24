#!/usr/bin/env python3
"""
生成V4和V8的2026年4-6月top20结果，保存为标准parquet格式
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
import gc
from pathlib import Path
from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from datetime import date as date_type, timedelta
from engines.universe.symbol_name_map import SymbolNameMap

OUTPUT_DIR = Path('/home/falltree/zt-lab/sandbox/experiments')

# V4: 事件硬过滤 + 排名
EXTREME_STRONG_EVENTS = [
    "j_EXTREME_HIGH", "rsi2_COLLAPSE", "rsi1_COLLAPSE",
    "rsi3_OVERBOUGHT", "k_OVERBOUGHT", "d_OVERBOUGHT", "adtm_EXHAUSTING",
]
FALSE_SIGNAL_EVENTS = [
    "j_NEUTRAL", "rsi3_NEUTRAL", "jqd_STRONG", "rsi2_OVERBOUGHT",
    "rsi1_brk_70_up", "band_width_WIDE", "vol_NORMAL_to_SURGE",
]

# V8: 突破前夜特征
PRE_STRONG_EVENTS = {
    "rsi3_OVERBOUGHT": 2.0, "rsi3_NEUTRAL_to_OVERBOUGHT": 2.5,
    "dea_POSITIVE": 1.5, "dif_POSITIVE": 1.5, "bb_ABOVE": 1.5,
    "mavol5_RISING": 2.0, "mavol35_NEUTRAL": 1.0, "pdi_TRENDING": 1.5,
    "band_width_EXTREME": 1.0, "band_width_NORMALIZING": 1.0,
    "vol_x_mavol5_golden": 2.0, "mavol5_x_mavol35_golden": 2.5,
    "adtm_BULLISH": 1.0, "adtm_EXHAUSTING": 1.0, "adx_MODERATE": 1.0,
    "jqd_NEUTRAL": 0.8, "jsd_STRONG": 0.8, "jzd_STRONG": 0.8,
    "j_EXTREME_HIGH": 1.5, "k_OVERBOUGHT": 1.0,
    "adtm_BULLISH_to_EXHAUSTING": 1.5, "adtm_brk_0.5_up": 1.5,
}
PRE_WEAK_EVENTS = {
    "rsi3_NEUTRAL": -2.0, "rsi3_OVERSOLD": -2.0,
    "mavol35_FALLING": -1.5, "mavol5_FALLING": -1.5,
    "dea_NEGATIVE": -1.5, "dif_NEGATIVE": -1.5,
    "pdi_WEAKENING": -1.5, "bb_NEUTRAL": -1.0,
    "mdi_TRENDING": -1.0, "band_width_WIDE": -0.8,
    "band_width_EXPANDING": -0.8, "rsi2_OVERSOLD": -1.0,
    "rsi1_OVERSOLD": -1.0, "pdi_x_mdi_death": -1.5,
    "jqd_STRONG": -0.8,
}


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
    
    # join close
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
    
    cs_df = cs_df.sort(['symbol', 'date'])
    cs_df = cs_df.with_columns(
        (pl.col('close') / pl.col('close').shift(5).over('symbol') - 1).alias('ret_5d')
    )
    return cs_df


def compute_v4(day_cs):
    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    }
    available_extreme = [e for e in EXTREME_STRONG_EVENTS if e in day_cs.columns]
    if not available_extreme: return None
    extreme_sum = pl.lit(0.0)
    for e in available_extreme:
        extreme_sum = extreme_sum + pl.col(e).fill_null(0.0)
    day_cs = day_cs.with_columns(extreme_sum.alias('_extreme_count'))
    filtered = day_cs.filter(pl.col('_extreme_count') > 0)
    if len(filtered) < 5: filtered = day_cs
    available_false = [e for e in FALSE_SIGNAL_EVENTS if e in filtered.columns]
    if available_false:
        false_sum = pl.lit(0.0)
        for e in available_false:
            false_sum = false_sum + pl.col(e).fill_null(0.0)
        filtered = filtered.with_columns(false_sum.alias('_false_count'))
        no_false = filtered.filter(pl.col('_false_count') < 2)
        if len(no_false) >= 20: filtered = no_false
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in filtered.columns}
    if not avail: return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    hunter_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    scored = filtered.select([
        pl.col('symbol'),
        hunter_rank.alias('rank_score'),
        pl.col('_extreme_count').alias('extreme_count'),
    ]).with_columns(
        (pl.col('rank_score') * 0.7 + pl.col('extreme_count') * 0.3 / max(len(available_extreme), 1)).alias('score')
    )
    return scored.sort('score', descending=True)


def compute_v8(day_cs):
    strong_score = pl.lit(0.0)
    for ev, w in PRE_STRONG_EVENTS.items():
        if ev in day_cs.columns:
            strong_score = strong_score + pl.col(ev).fill_null(0.0) * w
    weak_score = pl.lit(0.0)
    for ev, w in PRE_WEAK_EVENTS.items():
        if ev in day_cs.columns:
            weak_score = weak_score + pl.col(ev).fill_null(0.0) * abs(w)
    RANK_WEIGHTS = {
        "dea": 2.0, "dif": 2.0, "k": 1.5, "d": 1.5,
        "sd": 1.5, "zd": 1.5, "qd": 1.5, "j": 1.3,
        "adtm": 1.0, "vol": 0.8,
    }
    avail = {f: w for f, w in RANK_WEIGHTS.items() if f in day_cs.columns}
    if not avail: return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    factor_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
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
        (pl.col('factor_rank') * 0.40 + pl.col('strong_event') * 0.40 - pl.col('weak_event') * 0.20).alias('score')
    )
    if 'ret_5d' in day_cs.columns:
        ret_5d = day_cs.select(['symbol', 'ret_5d'])
        scored = scored.join(ret_5d, on='symbol', how='left')
        scored = scored.with_columns(
            pl.when(pl.col('ret_5d').is_null() | pl.col('ret_5d').is_nan())
             .then(0.0).otherwise(pl.col('ret_5d')).alias('ret_5d')
        ).with_columns(
            (pl.col('score') - pl.when(pl.col('ret_5d') > 0.08)
              .then((pl.col('ret_5d') - 0.08) * 3.0).otherwise(0.0)).alias('score')
        )
    return scored.sort('score', descending=True)


def main():
    with ExecutionGuard.enter('experiment_generate'):
        print("加载CS+事件数据 (2022-01~2026-06)...")
        cs_df = load_cs_with_events(date_type(2022, 1, 1), date_type(2026, 6, 18))
        if cs_df is None:
            print("无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        # 生成全部日期范围
        all_dates = sorted(cs_df['date'].unique().to_list())
        all_dates = [d for d in all_dates if date_type(2022, 1, 1) <= d <= date_type(2026, 6, 18)]
        print(f"  日期范围: {all_dates[0]} ~ {all_dates[-1]}, 共{len(all_dates)}天")
        
        name_map = SymbolNameMap.get_name_map()
        
        for version, compute_fn in [("v4", compute_v4), ("v8", compute_v8)]:
            print(f"\n生成 {version}...")
            top20_list = []
            for d in all_dates:
                day_cs = cs_df.filter(pl.col('date') == d)
                if day_cs.is_empty(): continue
                scored = compute_fn(day_cs)
                if scored is None or len(scored) < 5: continue
                top = scored.head(20).with_columns([
                    pl.lit(d).alias('date'),
                    pl.lit(f'SP_HUNTER_{version.upper()}').alias('species_id'),
                    pl.lit(version).alias('source'),
                ])
                top20_list.append(top)
            
            if not top20_list:
                print(f"  {version}: 无数据")
                continue
            
            top20 = pl.concat(top20_list, how='diagonal_relaxed')
            # 添加name列
            top20 = top20.with_columns(
                pl.col('symbol').map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias('name')
            )
            # 添加rank列（按日期内score降序排名）
            top20 = top20.sort(['date', 'score'], descending=[False, True])
            top20 = top20.with_columns(
                pl.col('score').rank(method='ordinal', descending=True).over('date').alias('rank')
            )
            # 重排列
            cols = ['date', 'symbol', 'name', 'rank', 'score', 'species_id', 'source']
            extra_cols = [c for c in top20.columns if c not in cols]
            top20 = top20.select(cols + extra_cols)
            
            output_path = OUTPUT_DIR / f'hunter_{version}_top20.parquet'
            PathGuard.ensure_dir(OUTPUT_DIR)
            top20.write_parquet(str(output_path))
            print(f"  {version}: {len(top20)} rows -> {output_path}")
        
        print("\n完成!")


if __name__ == '__main__':
    main()
