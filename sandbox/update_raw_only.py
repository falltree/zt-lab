
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.state_manager import StateManager
from engines.raw.raw_engine import RawEngine

print("=== Updating raw data only ===")
StateManager.load()

# 更新daily raw
RawEngine.update_daily()

print("\n=== Done! ===")
