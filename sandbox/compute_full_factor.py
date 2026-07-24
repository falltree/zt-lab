
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator

print("=== Loading raw data for two symbols ===")
symbols = ["000603", "000963"]
freq = "daily"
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
                print(f"Skip {file}: {e}")
raw_df = pl.concat(raw_df_list).sort(["symbol", "date"])
print(f"Raw data loaded: {len(raw_df)} rows")

print("\n=== Computing full factor ===")
calc = get_calculator()
full_factor = calc.compute_all_factors(raw_df)
print(f"Full factor computed: {len(full_factor)} rows")

print("\n=== Checking latest dates ===")
for sym in symbols:
    latest = full_factor.filter(pl.col("symbol") == sym).select(["date"]).max()
    print(f"{sym}: {latest}")

# 保存完整的factor结果
output = Path("sandbox/full_factor_000603_000963.parquet")
full_factor.write_parquet(output)
print(f"\nSaved full factor to {output}")

# 检查2026-05-21和2026-05-22的数据
print("\n=== Checking 2026-05-21 and 2026-05-22 ===")
from datetime import date
target_dates = [date(2026,5,21), date(2026,5,22)]
test = full_factor.filter(
    (pl.col("symbol").is_in(symbols)) &
    (pl.col("date").is_in(target_dates))
).select(["symbol", "date", "pdi", "mdi", "adx", "dif", "dea", "macd"])
print(test)
