
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import date
import polars as pl
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator
import shutil

print("=== Restoring snapshots manually ===")

storage_dir = Path("storage")
snapshot_dir = storage_dir / "snapshots"

targets = [
    ("factor_daily_20260522_045137", "factor", "daily"),
    ("raw_20260522_045137", "raw", "daily"),
]

for snap_name, data_type, freq in targets:
    src = snapshot_dir / snap_name
    if data_type == "raw":
        dst = PathGuard.get_raw_path(freq)
    elif data_type == "factor":
        dst = PathGuard.get_factor_path(freq)
    
    print(f"  {snap_name} -> {dst}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


symbols = ["000603", "000963"]
freq = "daily"

# 加载 snapshot 中的正确因子
print("\n=== Snapshot factor data ===")
snap_df = pl.read_parquet(PathGuard.get_factor_path(freq) / "year=2026/month=05/data.parquet")
test_snap = snap_df.filter(
    (pl.col("symbol").is_in(symbols)) & 
    (pl.col("date").is_between(date(2026,5,10), date(2026,5,20)))
).select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"]).sort(["symbol", "date"])
print(test_snap)

# 加载两只股票的完整原始数据
print("\n=== Loading raw data ===")
raw_path = PathGuard.get_raw_path(freq)
raw_df_list = []
for year_dir in sorted(raw_path.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        file = month_dir / "data.parquet"
        if file.exists():
            try:
                df = pl.read_parquet(file)
                df = df.filter(pl.col("symbol").is_in(symbols))
                if len(df):
                    raw_df_list.append(df)
            except Exception as e:
                print(f"  Skip {file}: {e}")
raw_df = pl.concat(raw_df_list).sort(["symbol", "date"])
print(f"  {len(raw_df)} rows, dates {raw_df['date'].min()} ~ {raw_df['date'].max()}")

# 计算对比
calc = get_calculator()

print("\n=== Method 1: Calculate all dates ===")
all_factor = calc.compute_all_factors(raw_df)
test_all = all_factor.filter(
    (pl.col("symbol").is_in(symbols)) & 
    (pl.col("date").is_between(date(2026,5,10), date(2026,5,20)))
).select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"]).sort(["symbol", "date"])
print(test_all)

print("\n=== Method 2: Use target_dates ===")
target_dates = [date(2026,5,19), date(2026,5,20)]
target_factor = calc.compute_all_factors(raw_df, target_dates=target_dates)
target_test = target_factor.select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"]).sort(["symbol", "date"])
print(target_test)

# 对比
print("\n=== Compare ===")
print("Snapshot:")
print(test_snap.filter(pl.col("date").is_in(target_dates)).sort(["symbol", "date"]))
print("Method 2:")
print(target_test)
