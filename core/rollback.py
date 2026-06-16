"""
Rollback - 自动回滚
支持回滚到之前的快照
"""
import shutil
from .path_guard import PathGuard
from .snapshot import Snapshot
from .logger import Logger


class Rollback:
    """
    回滚管理器
    """
    
    @classmethod
    def to_snapshot(cls, snapshot_id: str, data_type: str) -> bool:
        """
        回滚到快照
        
        Args:
            snapshot_id: 快照ID
            data_type: 数据类型
            
        Returns:
            是否成功
        """
        logger = Logger.get_logger("rollback", "datahub")
        
        snapshot_path = PathGuard.get_snapshots_path() / snapshot_id
        if not PathGuard.exists(snapshot_path):
            logger.error(f"Snapshot not found: {snapshot_id}")
            return False
        
        target_path = None
        if data_type == "raw":
            target_path = PathGuard.get_raw_path()
        elif data_type == "factor":
            target_path = PathGuard.get_factor_path()
        elif data_type == "cs":
            target_path = PathGuard.get_cs_path()
        elif data_type == "model":
            target_path = PathGuard.get_model_path()
        
        if target_path:
            if PathGuard.exists(target_path):
                shutil.rmtree(target_path)
            
            shutil.copytree(snapshot_path, target_path)
            logger.info(f"Rolled back to snapshot: {snapshot_id}")
            return True
        
        return False
