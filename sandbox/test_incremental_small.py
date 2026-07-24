
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import date
import polars as pl
from core.path_guard import PathGuard
from core.state_manager import StateManager
from engines.factors.validated_factor_calculator import get_calculator
import shutil

# 恢复factor snapshot到2026-05-20，然后测试增量到2026-05-22
print("=== Restoring factor to 2026-05-20 ===")
snap_dir = Path("storage/snapshots/factor_daily_20260520_025453")
dst_dir = PathGuard.get_factor_path("daily")
if dst_dir.exists():
    shutil.rmtree(dst_dir)
shutil.copytree(snap_dir, dst_dir)

# 设置状态到2026-05-20
StateManager.load()
StateManager.set_last_update('factor_daily', '2026-05-20')
StateManager.save()

# 模拟新增日期
new_dates = [date(2026,5,21), date(2026,5,22)]
symbols = ["000603", "000963"]
freq = "daily"

# 计算warmup
def get_all_trading_days(freq="daily"):
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "date"
    all_dates = set()
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p_path = month_dir / "data.parquet"
            if p_path.exists():
                try:
                    df = pl.read_parquet(p_path, columns=[time_col])
                    dates = df[time_col].unique().to_list()
                    all_dates.update(dates)
                except Exception as e:
                    continue
    return sorted(list(all_dates))

trading_days = get_all_trading_days()
latest_idx = trading_days.index(max(new_dates))
start_idx = max(0, latest_idx - 270 + 1)
all_affected_dates = trading_days[start_idx:latest_idx+1]
print(f"\n=== Warmup dates: {len(all_affected_dates)} days, {all_affected_dates[0]} ~ {all_affected_dates[-1]}")

# 模拟worker_batch，加载两只股票
print("\n=== Running incremental calculation ===")
calc = get_calculator()
time_col = "date"
raw_path = PathGuard.get_raw_path(freq)
from engines.incremental.update_engine import get_affected_partitions
partitions = get_affected_partitions(all_affected_dates)
all_df = []
for year, month in partitions:
    p_path = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
    if not p_path.exists():
        continue
    try:
        df = pl.scan_parquet(p_path)
        df = df.filter(pl.col("symbol").is_in(symbols))
        df = df.filter(pl.col(time_col).is_in(all_affected_dates))
        df = df.collect()
        if len(df):
            all_df.append(df)
    except Exception as e:
        print(f"Skip {year}-{month}: {e}")

df_comb = pl.concat(all_df, rechunk=True)
df_comb = df_comb.sort(["symbol", time_col])
print(f"  Loaded data: {len(df_comb)} rows")
df_factor = calc.compute_all_factors(df_comb, target_dates=new_dates)
print(f"  Calculated: {len(df_factor)} rows")

print("\n=== Incremental result ===")
print(df_factor.select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"]))

print("\n=== Loading full factor reference ===")
full_factor = pl.read_parquet("sandbox/full_factor_000603_000963.parquet")
full_test = full_factor.filter(
    (pl.col("symbol").is_in(symbols)) & (pl.col("date").is_in(new_dates))
).select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"])
print(full_test)

print("\n=== Compare ===")
# 对比结果
all_match = True
for sym in symbols:
    for dt in new_dates:
        inc = df_factor.filter((pl.col("symbol") == sym) & (pl.col("date") == dt))
        ref = full_test.filter((pl.col("symbol") == sym) & (pl.col("date") == dt))
        print(f"\n{sym} {dt}:")
        if len(inc) != len(ref):
            print(f"   ❌ row count mismatch: {len(inc)} vs {len(ref)}")
            all_match = False
            continue
        for col in ["pdi", "mdi", "adx", "dif", "dea", "macd"]:
            inc_val = inc[col][0]
            ref_val = ref[col][0]
            if abs(inc_val - ref_val) > 0.001:
                print(f"   ❌ {col}: {inc_val:.6f} vs {ref_val:.6f}")
                all_match = False
            else:
                print(f"   ✅ {col}: {inc_val:.6f}")

print(f"\n=== Final Result: {'✅' if all_match else '❌'} {'All match!' if all_match else 'Mismatches found!'}")
