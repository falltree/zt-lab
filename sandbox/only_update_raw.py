
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
from engines.raw.raw_engine import RawEngine
from core.state_manager import StateManager
from core.logger import Logger

logger = Logger.get_logger('only_update_raw', 'datahub')

StateManager.load()

# 更新 daily raw
RawEngine.update_daily()
# 更新 min60 raw（暂时不需要）

RawEngine.verify_data()

StateManager.save()
print('Raw 更新完成')
