
"""调试zl12和adx因子"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_zlcc, compute_dmi, compute_all_factors

def load_single_stock(symbol):
    """加载单个股票的所有数据"""
    raw_path = PathGuard.get_raw_path('daily')
    dfs = []
    
    # 加载所有年月的数据
    for year_dir in sorted(raw_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            data_file = month_dir / 'data.parquet'
            if data_file.exists():
                df_month = pl.read_parquet(data_file)
                df_month = df_month.filter(pl.col('symbol') == symbol)
                if len(df_month) > 0:
                    dfs.append(df_month)
    
    if not dfs:
        raise ValueError(f"没有找到股票 {symbol} 的数据")
    
    df = pl.concat(dfs, rechunk=True)
    df = df.sort(['date'])
    return df

def test_zl12(symbol, target_date):
    """测试zl12计算"""
    print("=" * 80)
    print("测试 zl12 因子")
    print("=" * 80)
    
    df = load_single_stock(symbol)
    print(f"加载了 {len(df)} 条数据")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算zlcc因子
    df_factors = compute_zlcc(df)
    
    # 查找目标日期的数据
    df_target = df_factors.filter(pl.col('date') == target_date)
    if len(df_target) == 0:
        print(f"目标日期 {target_date} 没有数据")
        return
    
    row = df_target.to_dict(as_series=False)
    print(f"\n目标日期 {target_date} 的因子值:")
    print(f"zl1: {row['zl1'][0]}")
    print(f"zl2: {row['zl2'][0]}")
    print(f"zl3: {row['zl3'][0]}")
    print(f"zl6: {row['zl6'][0]}")
    print(f"zl12: {row['zl12'][0]}")
    
    # 检查之前日期的数据
    print(f"\n检查最近260天的数据:")
    target_idx = df.filter(pl.col('date') <= target_date).height - 1
    start_idx = max(0, target_idx - 260)
    df_recent = df[start_idx:target_idx+1]
    
    # 先计算dt值
    from engines.factors_46 import _zlcc_dt, _sum_tdx
    dt = _zlcc_dt(
        df_recent['high'].to_numpy(),
        df_recent['low'].to_numpy(),
        df_recent['close'].to_numpy(),
        df_recent['open'].to_numpy(),
        df_recent['amount'].to_numpy()
    )
    
    print(f"最近几天的dt值:")
    for i in range(max(0, len(dt)-10), len(dt)):
        d = df_recent['date'][i]
        print(f"  {d}: {dt[i]:.2f}")
    
    # 手动计算zl12（累加250天）
    if len(dt) >= 250:
        manual_sum = sum(dt[-250:])
        print(f"\n手动累加250天dt值: {manual_sum:.2f}")
        
        # 使用我们的函数计算
        zl12_arr = _sum_tdx(dt, 250)
        print(f"函数计算的zl12: {zl12_arr[-1]:.2f}")
    else:
        print(f"\n数据不足250天，只有 {len(dt)} 天")

def test_adx(symbol, target_date):
    """测试adx计算"""
    print("\n" + "=" * 80)
    print("测试 adx 因子")
    print("=" * 80)
    
    df = load_single_stock(symbol)
    
    # 计算dmi因子
    df_factors = compute_dmi(df)
    
    # 查找目标日期的数据
    df_target = df_factors.filter(pl.col('date') == target_date)
    if len(df_target) == 0:
        print(f"目标日期 {target_date} 没有数据")
        return
    
    row = df_target.to_dict(as_series=False)
    print(f"\n目标日期 {target_date} 的因子值:")
    print(f"pdi: {row['pdi'][0]}")
    print(f"mdi: {row['mdi'][0]}")
    print(f"adx: {row['adx'][0]}")
    
    # 手动检查计算过程
    from engines.factors_46 import _dmi_tdx
    pdi, mdi, adx = _dmi_tdx(
        df['high'].to_numpy(),
        df['low'].to_numpy(),
        df['close'].to_numpy(),
        14, 6
    )
    
    # 找到目标日期的索引
    target_idx = df.filter(pl.col('date') <= target_date).height - 1
    
    print(f"\n手动计算的因子值:")
    print(f"pdi: {pdi[target_idx]}")
    print(f"mdi: {mdi[target_idx]}")
    print(f"adx: {adx[target_idx]}")
    
    # 显示最近几天的值
    print(f"\n最近几天的adx值:")
    for i in range(max(0, target_idx-10), target_idx+1):
        d = df['date'][i]
        print(f"  {d}: adx={adx[i]:.2f}, pdi={pdi[i]:.2f}, mdi={mdi[i]:.2f}")

if __name__ == '__main__':
    symbol = '600000'
    target_date = date(2025, 1, 2)
    
    test_zl12(symbol, target_date)
    test_adx(symbol, target_date)
