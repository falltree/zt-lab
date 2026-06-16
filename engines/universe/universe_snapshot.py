"""
Universe Snapshot - 股票池快照
保存和加载股票池快照
"""
from typing import List, Set, Dict
from datetime import date, datetime
import json
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("universe_snapshot", "datahub")


class UniverseSnapshot:
    """
    股票池快照管理器
    """
    
    @classmethod
    def save(cls, snapshot_name: str, symbols: List[str], 
             metadata: Dict = None) -> str:
        """
        保存股票池快照
        
        Args:
            snapshot_name: 快照名称
            symbols: 股票列表
            metadata: 元数据
            
        Returns:
            快照ID
        """
        try:
            snapshot_id = f"{snapshot_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # 保存股票列表
            df = pl.DataFrame({'symbol': symbols})
            snapshot_path = PathGuard.get_meta_path(f"universe_{snapshot_id}.parquet")
            PathGuard.ensure_dir(snapshot_path.parent)
            df.write_parquet(snapshot_path)
            
            # 保存元数据
            if metadata is None:
                metadata = {}
            metadata.update({
                'snapshot_id': snapshot_id,
                'snapshot_name': snapshot_name,
                'created_at': datetime.now().isoformat(),
                'symbol_count': len(symbols)
            })
            
            meta_path = PathGuard.get_meta_path(f"universe_{snapshot_id}_meta.json")
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Saved universe snapshot: {snapshot_id} with {len(symbols)} symbols")
            return snapshot_id
        
        except Exception as e:
            logger.error(f"Error saving universe snapshot: {e}")
            return ""
    
    @classmethod
    def load(cls, snapshot_id: str) -> List[str]:
        """
        加载股票池快照
        
        Args:
            snapshot_id: 快照ID
            
        Returns:
            股票列表
        """
        try:
            snapshot_path = PathGuard.get_meta_path(f"universe_{snapshot_id}.parquet")
            
            if not PathGuard.exists(snapshot_path):
                logger.error(f"Snapshot not found: {snapshot_id}")
                return []
            
            df = pl.read_parquet(snapshot_path)
            symbols = df['symbol'].to_list()
            
            logger.info(f"Loaded universe snapshot: {snapshot_id} with {len(symbols)} symbols")
            return symbols
        
        except Exception as e:
            logger.error(f"Error loading universe snapshot: {e}")
            return []
    
    @classmethod
    def load_metadata(cls, snapshot_id: str) -> Dict:
        """
        加载快照元数据
        
        Args:
            snapshot_id: 快照ID
            
        Returns:
            元数据字典
        """
        try:
            meta_path = PathGuard.get_meta_path(f"universe_{snapshot_id}_meta.json")
            
            if not PathGuard.exists(meta_path):
                logger.error(f"Snapshot metadata not found: {snapshot_id}")
                return {}
            
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            return metadata
        
        except Exception as e:
            logger.error(f"Error loading snapshot metadata: {e}")
            return {}
    
    @classmethod
    def list_snapshots(cls) -> List[Dict]:
        """
        列出所有快照
        
        Returns:
            快照信息列表
        """
        try:
            meta_path = PathGuard.get_meta_path("")
            snapshot_files = sorted(meta_path.glob("universe_*_meta.json"), reverse=True)
            
            snapshots = []
            for meta_file in snapshot_files[:10]:  # 只返回最近10个
                snapshot_id = meta_file.stem.replace('universe_', '')
                metadata = cls.load_metadata(snapshot_id)
                if metadata:
                    snapshots.append(metadata)
            
            return snapshots
        
        except Exception as e:
            logger.error(f"Error listing snapshots: {e}")
            return []
