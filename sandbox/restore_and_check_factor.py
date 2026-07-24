
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
import shutil

print("=== Restoring correct factor snapshot ===")
snap_dir = Path("storage/snapshots/factor_daily_20260522_045137")
dst_dir = PathGuard.get_factor_path("daily")
if dst_dir.exists():
    shutil.rmtree(dst_dir)
shutil.copytree(snap_dir, dst_dir)

print("=== Checking factor data ===")
df = pl.read_parquet(dst_dir / "year=2026" / "month=05" / "data.parquet", columns=["symbol", "date"])
print(f"May unique dates: {sorted(df['date'].unique())}")

symbols = ["000603", "000963"]
for sym in symbols:
    print(f"\n{sym} May dates:")
    print(sorted(df.filter(pl.col("symbol") == sym)["date"].unique()))
