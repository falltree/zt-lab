#!/usr/bin/env python3
"""
回测关键事件区分真突破vs假突破的准确率
然后构建新猎手因子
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
# 关键区分事件（基于分析结果提取）
# ================================================================
# 真突破特征事件（pivot日触发率高）
TRUE_BREAKOUT_EVENTS = {
    # pivot日 - 真突破显著高
    "band_width_NORMALIZING": 1.5,      # 带宽正常化（从扩张回归）
    "j_EXTREME_HIGH": 1.5,              # J值极高
    "rsi2_COLLAPSE": 1.3,               # RSI2崩塌（极端强势）
    "k_OVERBOUGHT": 1.2,                # K超买
    "jqd_NEUTRAL": 1.0,                 # JQD中性（加速度未过热）
    "dea_POSITIVE": 1.0,                # DEA正
    "rsi1_COLLAPSE": 1.0,               # RSI1崩塌
    "mavol5_RISING": 1.0,               # 短期均量上升
    # before日 - 真突破显著高
    "rsi3_OVERBOUGHT": 1.0,             # RSI3超买
    "adtm_EXHAUSTING": 1.0,             # ADTM耗尽
    "dif_POSITIVE": 1.0,                # DIF正
    "pdi_TRENDING": 1.0,                # PDI趋势
    "vol_SURGE": 1.0,                   # 量激增
    "vol_x_mavol5_golden": 1.0,         # 量上穿5日均量
    "zl6_POSITIVE": 0.8,                # ZL6正
    "zl12_POSITIVE": 0.8,               # ZL12正
}

# 假突破特征事件（pivot日触发率高，作为负权重）
FALSE_BREAKOUT_EVENTS = {
    # pivot日 - 假突破显著高
    "j_NEUTRAL": -1.5,                  # J中性（未达极端）
    "rsi3_NEUTRAL": -1.2,               # RSI3中性（未超买）
    "rsi2_OVERBOUGHT": -1.0,            # RSI2超买但未崩塌
    "rsi1_brk_70_up": -1.0,             # RSI1刚突破70（刚开始强势，不够极端）
    "jqd_STRONG": -1.0,                 # JQD强（加速度过热）
    "zl12_NEGATIVE": -1.0,              # ZL12负
    "dea_NEGATIVE": -0.8,               # DEA负
    "band_width_WIDE": -0.8,            # 带宽过宽（已经扩张过度）
    "vol_NORMAL_to_SURGE": -0.8,        # 量从正常到激增（突发量，不持续）
    "rsi2_NEUTRAL_to_OVERBOUGHT": -0.8, # RSI2从中性到超买
    # before日 - 假突破显著高
    "rsi3_NEUTRAL": -0.8,               # RSI3中性
    "mavol35_FALLING": -0.8,            # 长期均量下降
    "mavol5_FALLING": -0.8,             # 短期均量下降
    "dea_NEGATIVE": -0.8,               # DEA负
    "bb_NEUTRAL": -0.6,                 # BB中性
    "pdi_WEAKENING": -0.6,              # PDI走弱
    "dif_NEGATIVE": -0.6,               # DIF负
}


def load_replay_top20():
    """加载V2+V21 SP_HUNTER replay数据"""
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


def compute_new_hunter_score(cs_df, date_str):
    """
    新猎手因子评分 = 原始Hunter排名 + 事件驱动加分
    
    逻辑：
    1. 保留原始Hunter因子排名（60%权重）
    2. 加入真突破事件加分（25%权重）
    3. 减去假突破事件扣分（15%权重）
    """
    import polars as pl
    
    # 原始Hunter权重
    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    }
    
    day_cs = cs_df.filter(pl.col('date') == date_str)
    if day_cs.is_empty():
        return None
    
    # 1. 原始Hunter排名
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in day_cs.columns}
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    hunter_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    
    # 2. 事件加分（真突破事件）
    true_event_score = pl.lit(0.0)
    for ev, w in TRUE_BREAKOUT_EVENTS.items():
        if ev in day_cs.columns:
            true_event_score = true_event_score + pl.col(ev).fill_null(0.0) * w
    
    # 3. 事件扣分（假突破事件）
    false_event_score = pl.lit(0.0)
    for ev, w in FALSE_BREAKOUT_EVENTS.items():
        if ev in day_cs.columns:
            false_event_score = false_event_score + pl.col(ev).fill_null(0.0) * abs(w)
    
    # 综合评分: 60%排名 + 25%真突破事件 - 15%假突破事件
    # 归一化事件分数到0-1
    total_true_w = sum(TRUE_BREAKOUT_EVENTS.values())
    total_false_w = sum(abs(v) for v in FALSE_BREAKOUT_EVENTS.values())
    
    scored = day_cs.select([
        pl.col('symbol'),
        hunter_rank.alias('rank_score'),
        (true_event_score / total_true_w).alias('true_event'),
        (false_event_score / total_false_w).alias('false_event'),
    ]).with_columns(
        (pl.col('rank_score') * 0.60 + 
         pl.col('true_event') * 0.25 - 
         pl.col('false_event') * 0.15).alias('new_score')
    )
    
    return scored.sort('new_score', descending=True)


def main():
    with ExecutionGuard.enter('breakout_backtest'):
        # 加载数据
        print("=" * 80)
        print("1. 加载数据")
        print("=" * 80)
        top20 = load_replay_top20()
        prices = load_prices()
        print(f"  top20: {len(top20)}, prices: {len(prices)}")
        
        # 加载CS+事件（2022-2026）
        print("\n加载CS+事件数据...")
        cs_df = load_cs_with_events(date_type(2022, 1, 1), date_type(2026, 6, 18))
        if cs_df is None:
            print("  无CS数据")
            return
        print(f"  CS+事件: {len(cs_df)} rows")
        
        # ================================================================
        # 回测1: 关键事件单独区分能力
        # ================================================================
        print("\n" + "=" * 80)
        print("2. 关键事件单独区分能力回测")
        print("=" * 80)
        
        # 对所有SP_HUNTER上榜股票，检查pivot日事件触发情况
        joined = top20.select(['symbol', 'date', 'source']).join(
            prices.select(['symbol', 'date', 'close', 't3_ret', 't5_ret', 't10_ret']),
            on=['symbol', 'date'], how='inner'
        )
        
        # 标签
        joined = joined.with_columns(
            pl.when(pl.col('t5_ret') > 0.10).then(pl.lit('true'))
             .when((pl.col('t3_ret') < 0.03) & (pl.col('t5_ret') < 0) & (pl.col('t10_ret') < 0)).then(pl.lit('false'))
             .otherwise(pl.lit('neutral')).alias('category')
        )
        
        # join CS事件
        event_cols = list(TRUE_BREAKOUT_EVENTS.keys()) + list(FALSE_BREAKOUT_EVENTS.keys())
        event_cols = [c for c in event_cols if c in cs_df.columns]
        cs_events = cs_df.select(['symbol', 'date'] + event_cols)
        joined = joined.join(cs_events, on=['symbol', 'date'], how='left')
        for c in event_cols:
            joined = joined.with_columns(pl.col(c).fill_null(0.0).alias(c))
        
        # 计算事件综合分
        true_score_expr = pl.lit(0.0)
        for ev, w in TRUE_BREAKOUT_EVENTS.items():
            if ev in joined.columns:
                true_score_expr = true_score_expr + pl.col(ev) * w
        
        false_score_expr = pl.lit(0.0)
        for ev, w in FALSE_BREAKOUT_EVENTS.items():
            if ev in joined.columns:
                false_score_expr = false_score_expr + pl.col(ev) * abs(w)
        
        joined = joined.with_columns(
            true_score_expr.alias('true_score'),
            false_score_expr.alias('false_score'),
        ).with_columns(
            (pl.col('true_score') - pl.col('false_score')).alias('net_score')
        )
        
        # 统计不同net_score阈值下的真突破/假突破分布
        print("\n--- net_score阈值分析 ---")
        print(f"  {'阈值':>8} {'总数':>6} {'真突破':>6} {'假突破':>6} {'中性':>6} {'真突破率':>8} {'假突破率':>8} {'真/假比':>8}")
        print(f"  {'-'*70}")
        
        for threshold in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
            subset = joined.filter(pl.col('net_score') >= threshold)
            n = len(subset)
            if n == 0: continue
            n_true = len(subset.filter(pl.col('category') == 'true'))
            n_false = len(subset.filter(pl.col('category') == 'false'))
            n_neutral = len(subset.filter(pl.col('category') == 'neutral'))
            true_rate = n_true / n * 100 if n > 0 else 0
            false_rate = n_false / n * 100 if n > 0 else 0
            ratio = n_true / n_false if n_false > 0 else float('inf')
            print(f"  {threshold:>8.1f} {n:>6} {n_true:>6} {n_false:>6} {n_neutral:>6} {true_rate:>8.1f} {false_rate:>8.1f} {ratio:>8.2f}")
        
        # ================================================================
        # 回测2: 新猎手因子 vs 原始猎手因子
        # ================================================================
        print("\n" + "=" * 80)
        print("3. 新猎手因子 vs 原始猎手因子 全量回测")
        print("=" * 80)
        
        # 对每个交易日，用新评分选Top20，统计收益
        all_dates = sorted(cs_df['date'].unique().to_list())
        all_dates = [d for d in all_dates if date_type(2022, 1, 1) <= d <= date_type(2026, 6, 15)]
        
        new_top20_list = []
        batch_size = 50
        for i in range(0, len(all_dates), batch_size):
            batch = all_dates[i:i+batch_size]
            for d in batch:
                scored = compute_new_hunter_score(cs_df, d)
                if scored is None or len(scored) < 20:
                    continue
                top = scored.head(20).with_columns(
                    pl.lit(d).alias('date'),
                    pl.lit('SP_HUNTER_V3').alias('species_id'),
                )
                new_top20_list.append(top)
            if i % 200 == 0:
                print(f"  进度: {i}/{len(all_dates)} ({i/len(all_dates)*100:.1f}%)")
            gc.collect()
        
        if not new_top20_list:
            print("  无新Top20数据")
            return
        
        new_top20 = pl.concat(new_top20_list, how='diagonal_relaxed')
        print(f"  新Top20: {len(new_top20)} rows")
        
        # join价格计算收益
        new_joined = new_top20.join(
            prices.select(['symbol', 'date', 'close', 't3_ret', 't5_ret', 't10_ret']),
            on=['symbol', 'date'], how='inner'
        )
        
        # 按年统计
        new_joined = new_joined.with_columns(pl.col('date').dt.year().alias('year'))
        
        print("\n--- 新猎手因子V3 年度统计 ---")
        print(f"  {'年份':>6} {'N':>6} {'T+3均值%':>9} {'T+3胜率%':>9} {'T+5均值%':>9} {'T+5胜率%':>9} {'T+10均值%':>10} {'T+10胜率%':>10}")
        print(f"  {'-'*80}")
        
        stats = new_joined.group_by('year').agg([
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
        
        # 汇总
        total = new_joined.select([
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
        
        # 对比原始SP_HUNTER
        print("\n--- 原始SP_HUNTER (V2+V21) 对比 ---")
        orig_joined = top20.select(['symbol', 'date']).join(
            prices.select(['symbol', 'date', 't3_ret', 't5_ret', 't10_ret']),
            on=['symbol', 'date'], how='inner'
        ).with_columns(pl.col('date').dt.year().alias('year'))
        
        orig_stats = orig_joined.group_by('year').agg([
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
        orig_stats = orig_stats.with_columns([
            (pl.col('t3_win')/pl.col('t3_count')*100).alias('t3_wr'),
            (pl.col('t5_win')/pl.col('t5_count')*100).alias('t5_wr'),
            (pl.col('t10_win')/pl.col('t10_count')*100).alias('t10_wr'),
        ])
        
        print(f"  {'年份':>6} {'N':>6} {'T+3均值%':>9} {'T+3胜率%':>9} {'T+5均值%':>9} {'T+5胜率%':>9} {'T+10均值%':>10} {'T+10胜率%':>10}")
        print(f"  {'-'*80}")
        for r in orig_stats.iter_rows(named=True):
            print(f"  {r['year']:>6} {r['n']:>6} {r['t3_mean']*100:>9.2f} {r['t3_wr']:>9.1f} {r['t5_mean']*100:>9.2f} {r['t5_wr']:>9.1f} {r['t10_mean']*100:>10.2f} {r['t10_wr']:>10.1f}")
        
        orig_total = orig_joined.select([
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
        orig_total = orig_total.with_columns([
            (pl.col('t3_win')/pl.col('t3_count')*100).alias('t3_wr'),
            (pl.col('t5_win')/pl.col('t5_count')*100).alias('t5_wr'),
            (pl.col('t10_win')/pl.col('t10_count')*100).alias('t10_wr'),
        ])
        r = orig_total.to_dicts()[0]
        print(f"  {'-'*80}")
        print(f"  {'总计':>6} {r['n']:>6} {r['t3_mean']*100:>9.2f} {r['t3_wr']:>9.1f} {r['t5_mean']*100:>9.2f} {r['t5_wr']:>9.1f} {r['t10_mean']*100:>10.2f} {r['t10_wr']:>10.1f}")
        
        # 保存新Top20
        new_top20.write_parquet(str(OUTPUT_DIR / 'new_hunter_v3_top20.parquet'))
        print(f"\n新Top20已保存到 {OUTPUT_DIR}/new_hunter_v3_top20.parquet")


if __name__ == '__main__':
    main()
