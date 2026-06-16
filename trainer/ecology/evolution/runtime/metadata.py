"""Evolution Metadata - 演化元数据。"""
import json
from datetime import datetime
from typing import Dict, Optional
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("evolution_metadata", "trainhub")


class EvolutionMetadata:
    """演化元数据记录"""

    def __init__(self, epoch_id: str = None):
        self.epoch_id = epoch_id or f"e_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.start_time = datetime.now().isoformat()
        self.end_time: Optional[str] = None
        self.generations: int = 0
        self.best_fitness: float = 0.0
        self.champion_id: Optional[str] = None
        self.status: str = "running"

    def save(self) -> None:
        """保存元数据"""
        path = PathGuard.get_project_root() / "storage" / "evolution" / "reports" / f"{self.epoch_id}_meta.json"
        PathGuard.ensure_dir(path.parent)
        data = {
            "epoch_id": self.epoch_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "generations": self.generations,
            "best_fitness": self.best_fitness,
            "champion_id": self.champion_id,
            "status": self.status,
        }
        PathGuard.write_bytes(path, json.dumps(data, indent=2).encode("utf-8"))

    @classmethod
    def load(cls, epoch_id: str) -> Optional["EvolutionMetadata"]:
        """加载元数据"""
        path = PathGuard.get_project_root() / "storage" / "evolution" / "reports" / f"{epoch_id}_meta.json"
        if not PathGuard.exists(path):
            return None
        data = json.loads(PathGuard.read_bytes(path).decode("utf-8"))
        meta = cls(epoch_id=data["epoch_id"])
        meta.start_time = data.get("start_time", "")
        meta.end_time = data.get("end_time")
        meta.generations = data.get("generations", 0)
        meta.best_fitness = data.get("best_fitness", 0.0)
        meta.champion_id = data.get("champion_id")
        meta.status = data.get("status", "unknown")
        return meta
