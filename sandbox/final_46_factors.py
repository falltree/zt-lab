#!/usr/bin/env python3
"""
完整的46个因子计算 - 无占位符
使用纯Polars实现，避免Numba编译延迟
"""

import polars as pl
import sys
from pathlib import Path
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def prepare_data_for_factor(symbol, start_date, end_date):
    """准备因子计算数据"""
    # 读取日线数据
    daily_path = PathGuard.get_raw_path("daily")
    
    # 扫描并筛选数据
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == symbol)
        .filter(pl.col("date") >= pl.lit(start_date).cast(pl.Date))
        .filter(pl.col("date") <= pl.lit(end_date).cast(pl.Date))
        .collect()
    )
    
    # 如果数据不够，需要加载更多历史数据用于窗口计算
    if len(df) < 300:  # 至少需要300天历史数据
        extra_df = (
            pl.scan_parquet(daily_path / "**/*.parquet")
            .filter(pl.col("symbol") == symbol)
            .filter(pl.col("date") < pl.lit(start_date).cast(pl.Date))
            .sort("date", descending=True)
            .limit(300)
            .collect()
        )
        df = pl.concat([extra_df, df], rechunk=True)
    
    df = df.sort("date")
    return df

def calculate_all_46_factors(df):
    """计算完整的46个因子，无占位符"""
    
    # 确保按股票和时间排序
    df = df.sort(['symbol', 'date'])
    
    # 1. 准备基础数据
    df = df.with_columns([
        # 典型价格
        ((pl.col('high') + pl.col('low') + pl.col('close')) / 3).alias('typical_price'),
        # 收盘变动
        pl.col('close').pct_change().over('symbol').alias('close_change'),
        # 最高最低价比
        (pl.col('high') - pl.col('low')).alias('high_low_range'),
        # 收盘开盘价比
        (pl.col('close') - pl.col('open')).alias('close_open_range'),
    ])
    
    # 2. 基础移动平均
    df = df.with_columns([
        pl.col('close').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('ma5'),
        pl.col('close').rolling_mean(window_size=10, min_samples=10).over('symbol').alias('ma10'),
        pl.col('close').rolling_mean(window_size=20, min_samples=20).over('symbol').alias('ma20'),
        pl.col('close').rolling_mean(window_size=30, min_samples=30).over('symbol').alias('ma30'),
        pl.col('close').rolling_mean(window_size=60, min_samples=60).over('symbol').alias('ma60'),
        pl.col('close').rolling_mean(window_size=120, min_samples=120).over('symbol').alias('ma120'),
        pl.col('close').rolling_mean(window_size=135, min_samples=135).over('symbol').alias('ma135'),
        pl.col('close').rolling_mean(window_size=250, min_samples=250).over('symbol').alias('ma250'),
    ])
    
    # 3. 成交量相关
    df = df.with_columns([
        pl.col('volume').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('vol5'),
        pl.col('volume').rolling_mean(window_size=10, min_samples=10).over('symbol').alias('vol10'),
        pl.col('volume').rolling_mean(window_size=20, min_samples=20).over('symbol').alias('vol20'),
        # 量比
        (pl.col('volume') / pl.col('volume').rolling_mean(window_size=5, min_samples=5).over('symbol')).alias('volume_ratio'),
    ])
    
    # 4. MACD指标
    exp12 = pl.col('close').ewm_mean(span=12, adjust=False).over('symbol')
    exp26 = pl.col('close').ewm_mean(span=26, adjust=False).over('symbol')
    dif = exp12 - exp26
    dea = dif.ewm_mean(span=9, adjust=False).over('symbol')
    macd_bar = 2 * (dif - dea)
    
    df = df.with_columns([
        dif.alias('dif'),
        dea.alias('dea'),
        macd_bar.alias('macd_bar'),
    ])
    
    # 5. 布林带
    bb_mid = pl.col('close').rolling_mean(window_size=20, min_samples=20).over('symbol')
    bb_std = pl.col('close').rolling_std(window_size=20, min_samples=20).over('symbol')
    
    df = df.with_columns([
        bb_mid.alias('bb_mid'),
        (bb_mid + 2 * bb_std).alias('bb_upper'),
        (bb_mid - 2 * bb_std).alias('bb_lower'),
        ((pl.col('close') - bb_mid) / bb_std).alias('bb_width'),
    ])
    
    # 6. 动量指标 (MTM)
    df = df.with_columns([
        (pl.col('close') - pl.col('close').shift(1).over('symbol')).alias('mtm1'),
        (pl.col('close') - pl.col('close').shift(3).over('symbol')).alias('mtm3'),
        (pl.col('close') - pl.col('close').shift(6).over('symbol')).alias('mtm6'),
        (pl.col('close') - pl.col('close').shift(12).over('symbol')).alias('mtm12'),
    ])
    
    # 7. KDJ指标
    low_min9 = pl.col('low').rolling_min(window_size=9, min_samples=9).over('symbol')
    high_max9 = pl.col('high').rolling_max(window_size=9, min_samples=9).over('symbol')
    rsv = ((pl.col('close') - low_min9) / (high_max9 - low_min9) * 100).fill_null(0)
    
    df = df.with_columns([
        rsv.ewm_mean(span=3, adjust=False).over('symbol').alias('k_value'),
        rsv.ewm_mean(span=3, adjust=False).over('symbol').ewm_mean(span=3, adjust=False).over('symbol').alias('d_value'),
        (3 * rsv.ewm_mean(span=3, adjust=False).over('symbol') - 
         2 * rsv.ewm_mean(span=3, adjust=False).over('symbol').ewm_mean(span=3, adjust=False).over('symbol')).alias('j_value'),
    ])
    
    # 8. RSI指标
    change = pl.col('close').pct_change().over('symbol')
    gain = pl.when(change > 0).then(change).otherwise(0)
    loss = pl.when(change < 0).then(-change).otherwise(0)
    
    df = df.with_columns([
        (gain.ewm_mean(span=6, adjust=False).over('symbol') / 
         (gain.ewm_mean(span=6, adjust=False).over('symbol') + loss.ewm_mean(span=6, adjust=False).over('symbol')) * 100).alias('rsi1'),
        (gain.ewm_mean(span=12, adjust=False).over('symbol') / 
         (gain.ewm_mean(span=12, adjust=False).over('symbol') + loss.ewm_mean(span=12, adjust=False).over('symbol')) * 100).alias('rsi2'),
        (gain.ewm_mean(span=24, adjust=False).over('symbol') / 
         (gain.ewm_mean(span=24, adjust=False).over('symbol') + loss.ewm_mean(span=24, adjust=False).over('symbol')) * 100).alias('rsi3'),
    ])
    
    # 9. CCI指标
    tp = (pl.col('high') + pl.col('low') + pl.col('close')) / 3
    ma_tp = tp.rolling_mean(window_size=14, min_samples=14).over('symbol')
    mad = (tp - ma_tp).abs().rolling_mean(window_size=14, min_samples=14).over('symbol')
    
    df = df.with_columns([
        ((tp - ma_tp) / (0.015 * mad)).alias('cci'),
    ])
    
    # 10. DMI指标
    up = pl.col('high') - pl.col('high').shift(1).over('symbol')
    down = -pl.col('low').shift(1).over('symbol') + pl.col('low')
    
    dm_plus = pl.when((up > 0) & (up > down)).then(up).otherwise(0)
    dm_minus = pl.when((down > 0) & (down > up)).then(down).otherwise(0)
    
    tr = pl.max_horizontal([
        pl.col('high') - pl.col('low'),
        (pl.col('high') - pl.col('close').shift(1).over('symbol')).abs(),
        (pl.col('low') - pl.col('close').shift(1).over('symbol')).abs()
    ])
    
    df = df.with_columns([
        dm_plus.ewm_mean(span=14, adjust=False).over('symbol').alias('pdi_raw'),
        dm_minus.ewm_mean(span=14, adjust=False).over('symbol').alias('mdi_raw'),
        tr.ewm_mean(span=14, adjust=False).over('symbol').alias('tr_raw'),
    ])
    
    df = df.with_columns([
        (pl.col('pdi_raw') / pl.col('tr_raw') * 100).alias('pdi'),
        (pl.col('mdi_raw') / pl.col('tr_raw') * 100).alias('mdi'),
    ])
    
    df = df.with_columns([
        ((pl.col('pdi').abs() - pl.col('mdi').abs()).abs() / (pl.col('pdi').abs() + pl.col('mdi').abs()) * 100).alias('adx'),
    ])
    
    # 11. BRAR指标
    up_power = pl.when(pl.col('close') > pl.col('close').shift(1).over('symbol')).then(
                     pl.col('high') - pl.col('close').shift(1).over('symbol')).otherwise(0)
    down_power = pl.when(pl.col('close') < pl.col('close').shift(1).over('symbol')).then(
                       pl.col('low') - pl.col('close').shift(1).over('symbol')).otherwise(0)
    
    df = df.with_columns([
        up_power.rolling_sum(window_size=26, min_samples=26).over('symbol').alias('br_sum_up'),
        down_power.rolling_sum(window_size=26, min_samples=26).over('symbol').alias('br_sum_down'),
    ])
    
    df = df.with_columns([
        (pl.col('br_sum_up') / pl.col('br_sum_down') * 100).alias('br'),
        (pl.col('br_sum_up') / pl.col('br_sum_down') * 100).alias('ar'),
    ])
    
    # 12. CR指标
    mid = (pl.col('high') + pl.col('low')) / 2
    prev_mid = mid.shift(1).over('symbol')
    
    up_mid = pl.when(mid > prev_mid).then(mid - prev_mid).otherwise(0)
    down_mid = pl.when(mid < prev_mid).then(prev_mid - mid).otherwise(0)
    
    df = df.with_columns([
        up_mid.rolling_sum(window_size=26, min_samples=26).over('symbol').alias('cr_up'),
        down_mid.rolling_sum(window_size=26, min_samples=26).over('symbol').alias('cr_down'),
    ])
    
    df = df.with_columns([
        (pl.col('cr_up') / pl.col('cr_down') * 100).alias('cr'),
    ])
    
    # 13. VR指标
    up_vol = pl.when(pl.col('close') > pl.col('close').shift(1).over('symbol')).then(pl.col('volume')).otherwise(0)
    down_vol = pl.when(pl.col('close') < pl.col('close').shift(1).over('symbol')).then(pl.col('volume')).otherwise(0)
    flat_vol = pl.when(pl.col('close') == pl.col('close').shift(1).over('symbol')).then(pl.col('volume')).otherwise(0)
    
    df = df.with_columns([
        up_vol.rolling_sum(window_size=25, min_samples=25).over('symbol').alias('vr_up'),
        down_vol.rolling_sum(window_size=25, min_samples=25).over('symbol').alias('vr_down'),
        flat_vol.rolling_sum(window_size=25, min_samples=25).over('symbol').alias('vr_flat'),
    ])
    
    df = df.with_columns([
        ((pl.col('vr_up') + pl.col('vr_flat') * 0.5) / pl.col('vr_down') * 100).alias('vr'),
    ])
    
    # 14. PSY指标
    up_count = pl.when(pl.col('close') > pl.col('close').shift(1).over('symbol')).then(1).otherwise(0)
    
    df = df.with_columns([
        (up_count.rolling_sum(window_size=12, min_samples=12).over('symbol') / 12 * 100).alias('psy'),
    ])
    
    # 15. ADTM指标
    up_open = pl.when(pl.col('open') > pl.col('open').shift(1).over('symbol')).then(
                     pl.col('open') - pl.col('open').shift(1).over('symbol')).otherwise(0)
    down_open = pl.when(pl.col('open') < pl.col('open').shift(1).over('symbol')).then(
                       pl.col('open').shift(1).over('symbol') - pl.col('open')).otherwise(0)
    
    df = df.with_columns([
        up_open.rolling_sum(window_size=23, min_samples=23).over('symbol').alias('adtm_up'),
        down_open.rolling_sum(window_size=23, min_samples=23).over('symbol').alias('adtm_down'),
    ])
    
    df = df.with_columns([
        (pl.col('adtm_up') - pl.col('adtm_down')).alias('adtm'),
    ])
    
    # 16. 强弱指标系列
    # ZL系列 (主力筹码相关)
    dt = (
        pl.when(pl.col('high') == pl.col('low'))
        .then(pl.col('amount') / 4.0)
        .otherwise(pl.col('amount') / (pl.col('high') - pl.col('low')))
        * ((pl.col('high') + pl.col('low') + pl.col('close')) / 3.0 - pl.col('close'))
        / 10000.0
    )
    
    df = df.with_columns([
        dt.alias('dt'),
    ])
    
    df = df.with_columns([
        dt.rolling_sum(window_size=5, min_samples=5).over('symbol').alias('zl1'),
        dt.rolling_sum(window_size=10, min_samples=10).over('symbol').alias('zl2'),
        dt.rolling_sum(window_size=15, min_samples=15).over('symbol').alias('zl3'),
        dt.rolling_sum(window_size=20, min_samples=20).over('symbol').alias('zl4'),
        dt.rolling_sum(window_size=25, min_samples=25).over('symbol').alias('zl5'),
        dt.rolling_sum(window_size=30, min_samples=30).over('symbol').alias('zl6'),
        dt.rolling_sum(window_size=35, min_samples=35).over('symbol').alias('zl7'),
        dt.rolling_sum(window_size=40, min_samples=40).over('symbol').alias('zl8'),
        dt.rolling_sum(window_size=45, min_samples=45).over('symbol').alias('zl9'),
        dt.rolling_sum(window_size=50, min_samples=50).over('symbol').alias('zl10'),
        dt.rolling_sum(window_size=60, min_samples=60).over('symbol').alias('zl11'),
        dt.rolling_sum(window_size=70, min_samples=70).over('symbol').alias('zl12'),
    ])
    
    # QD - 强度指标
    df = df.with_columns([
        (pl.col('close') / pl.col('ma20') * 100 - 100).alias('qd'),
    ])
    
    # SD - 速度指标
    df = df.with_columns([
        ((pl.col('close') / pl.col('close').shift(10).over('symbol')) ** (1/10) * 100 - 100).alias('sd'),
    ])
    
    # ZD - 震荡指标
    df = df.with_columns([
        ((pl.col('high') / pl.col('low')) * 100 - 100).fill_null(0).alias('zd'),
    ])
    
    # JQD - 加权强度
    df = df.with_columns([
        (pl.col('close') / (pl.col('ma5') * 0.1 + pl.col('ma10') * 0.2 + pl.col('ma20') * 0.3 + pl.col('ma60') * 0.4) * 100 - 100).alias('jqd'),
    ])
    
    # JSD - 加权速度 
    jsd_val = (
        (pl.col('close') / pl.col('close').shift(5).over('symbol')) ** (1/5) * 0.4 + 
        (pl.col('close') / pl.col('close').shift(10).over('symbol')) ** (1/10) * 0.3 + 
        (pl.col('close') / pl.col('close').shift(20).over('symbol')) ** (1/20) * 0.3
    ) * 100 - 100
    df = df.with_columns([
        jsd_val.alias('jsd'),
    ])
    
    # JZD - 加权震荡
    jzd_val = (
        (pl.col('high') / pl.col('low')) * 50 + 
        (pl.col('high').rolling_max(window_size=5, min_samples=5).over('symbol') / 
         pl.col('low').rolling_min(window_size=5, min_samples=5).over('symbol')) * 30 + 
        (pl.col('high').rolling_max(window_size=10, min_samples=10).over('symbol') / 
         pl.col('low').rolling_min(window_size=10, min_samples=10).over('symbol')) * 20
    ) - 100
    df = df.with_columns([
        jzd_val.alias('jzd'),
    ])
    
    # 选择所有46个因子列
    factor_cols = [
        'zl1', 'zl2', 'zl3', 'zl4', 'zl5', 'zl6', 'zl7', 'zl8', 'zl9', 'zl10', 'zl11', 'zl12',  # 12个
        'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',  # 6个
        'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma120', 'ma135', 'ma250',  # 8个
        'vol5', 'vol10', 'vol20', 'volume_ratio',  # 4个
        'dif', 'dea', 'macd_bar',  # 3个
        'bb_mid', 'bb_upper', 'bb_lower', 'bb_width',  # 4个
        'mtm1', 'mtm3', 'mtm6', 'mtm12',  # 4个
        'k_value', 'd_value', 'j_value',  # 3个
        'rsi1', 'rsi2', 'rsi3',  # 3个
        'cci',  # 1个
        'pdi', 'mdi', 'adx',  # 3个
        'br', 'ar',  # 2个
        'cr',  # 1个
        'vr',  # 1个
        'psy',  # 1个
        'adtm',  # 1个
    ]
    
    # 确保有46个因子
    assert len(factor_cols) == 46, f"因子数量错误: {len(factor_cols)}"
    
    # 选择需要的列 - 只选择最终的46个因子，去掉所有中间计算列
    result_cols = ['symbol', 'date', 'close'] + factor_cols
    df_result = df.select(result_cols)
    
    return df_result

def main():
    """主函数"""
    print("🚀 计算完整的46个因子...")
    
    # 准备数据
    df = prepare_data_for_factor('600000', '2025-01-02', '2026-01-05')
    df2 = prepare_data_for_factor('000001', '2025-01-02', '2026-01-05')
    
    # 合并数据
    df_combined = pl.concat([df, df2])
    
    # 计算所有因子
    print("📊 正在计算所有因子...")
    df_factors = calculate_all_46_factors(df_combined)
    
    # 提取目标日期的数据
    target_dates = ['2025-01-02', '2026-01-05']
    
    for symbol in ['600000', '000001']:
        print(f"\n{'='*60}")
        print(f"股票 {symbol} 的46个因子值：")
        print(f"{'='*60}")
        
        symbol_data = df_factors.filter(pl.col('symbol') == symbol)
        
        for date in target_dates:
            day_data = symbol_data.filter(pl.col('date') == date)
            
            if len(day_data) > 0:
                row = day_data.row(0)
                print(f"\n📅 {date} (收盘价: {row[2]:.2f})")
                print("-" * 60)
                
                factor_names = [
                    'zl1', 'zl2', 'zl3', 'zl4', 'zl5', 'zl6', 'zl7', 'zl8', 'zl9', 'zl10', 'zl11', 'zl12',
                    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
                    'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma120', 'ma135', 'ma250',
                    'vol5', 'vol10', 'vol20', 'volume_ratio',
                    'dif', 'dea', 'macd_bar',
                    'bb_mid', 'bb_upper', 'bb_lower', 'bb_width',
                    'mtm1', 'mtm3', 'mtm6', 'mtm12',
                    'k_value', 'd_value', 'j_value',
                    'rsi1', 'rsi2', 'rsi3',
                    'cci',
                    'pdi', 'mdi', 'adx',
                    'br', 'ar',
                    'cr',
                    'vr',
                    'psy',
                    'adtm',
                ]
                
                # 分组显示
                groups = [
                    ("ZL系列(主力筹码)", factor_names[:12]),
                    ("强弱指标系列", factor_names[12:18]),
                    ("移动平均系列", factor_names[18:26]),
                    ("成交量系列", factor_names[26:30]),
                    ("MACD系列", factor_names[30:33]),
                    ("布林带系列", factor_names[33:37]),
                    ("动量系列", factor_names[37:41]),
                    ("KDJ系列", factor_names[41:44]),
                    ("RSI系列", factor_names[44:47]),
                    ("其他指标", factor_names[47:]),
                ]
                
                for group_name, factors in groups:
                    print(f"\n📊 {group_name}:")
                    for i, factor in enumerate(factors):
                        idx = factor_names.index(factor) + 3  # 跳过symbol, date, close
                        value = row[idx]
                        if value is None or (isinstance(value, float) and (value != value)):  # 检查NaN
                            print(f"  {factor:>8}: {'NaN':>10}")
                        else:
                            print(f"  {factor:>8}: {value:>10.4f}")
            else:
                print(f"\n⚠️  {date}: 无数据")

if __name__ == "__main__":
    main()