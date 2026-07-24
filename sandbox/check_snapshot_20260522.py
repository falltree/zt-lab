
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from datetime import date
from core.path_guard import PathGuard
import shutil

print("=== 恢复 factor_daily_20260522_045137 快照 ===")
snap_dir = Path("storage/snapshots/factor_daily_20260522_045137")
dst_dir = PathGuard.get_factor_path("daily")
if dst_dir.exists():
    shutil.rmtree(dst_dir)
shutil.copytree(snap_dir, dst_dir)

print("=== 读取快照中的 factor 数据 ===")
df_snap = pl.read_parquet(dst_dir / "year=2026/month=05/data.parquet")
print(f"快照数据日期范围: {df_snap['date'].min()} 到 {df_snap['date'].max()}")

symbols = ['000603', '000963']
target_dates = [date(2026,5,21), date(2026,5,22)]

print("\n=== 快照中的数据 ===")
for sym in symbols:
    for dt in target_dates:
        row = df_snap.filter((pl.col('symbol') == sym) & (pl.col('date') == dt))
        print(f"\n{sym} {dt}:")
        if len(row) > 0:
            print(row)
        else:
            print(f"  没有找到该日期数据！")

print("\n=== 读取全量计算的数据 ===")
df_full = pl.read_parquet('sandbox/full_factor_000603_000963.parquet')

print("\n=== 对比 2026-05-22 因子 ===")
for sym in symbols:
    print(f"\n{'='*70}")
    print(f"=== {sym} 2026-05-22 对比 ===")
    print(f"{'='*70}")
    
    row_snap = df_snap.filter((pl.col('symbol') == sym) & (pl.col('date') == date(2026,5,22)))
    row_full = df_full.filter((pl.col('symbol') == sym) & (pl.col('date') == date(2026,5,22)))
    
    if len(row_snap) >0 and len(row_full) >0:
        d_snap = row_snap.row(0, named=True)
        d_full = row_full.row(0, named=True)
        factor_list = [
            'pdi', 'mdi', 'adx', 'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'rsi1', 'rsi2', 'rsi3', 'k', 'd', 'j', 'cci', 'adtm',
            'vol', 'mavol5', 'mavol35',
            'ub', 'lb', 'mb', 'band_width', 'bb', 'dif', 'dea', 'macd'
        ]
        for col in factor_list:
            v1 = d_snap[col]
            v2 = d_full[col]
            ok = abs(v1 - v2) < 0.001
            print(f"{col:12}: snapshot={v1:20}, full={v2:20}, {'✅一致' if ok else '❌不一致'}")
    else:
        print("  缺少数据！")
