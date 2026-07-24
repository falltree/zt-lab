
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engines.snapshot import Snapshot

# 恢复所有需要的快照
snapshots = ["factor_daily_20260522_045137", "cs_daily_20260522_045202", "raw_20260522_045137"]
for snap in snapshots:
    print(f"Restoring {snap}...")
    if Snapshot.restore(snap):
        print(f"✅ Restored {snap}")
    else:
        print(f"❌ Failed to restore {snap}")
