"""
Snapshot - 手动快照系统
通过 datahub snapshot 命令手动创建/管理快照
每种快照命名格式：{layer}_{freq}_{data_date}_{operation_time} 或 {all}_{data_date}_{operation_time}
自动清理旧快照
"""
from datetime import datetime
from pathlib import Path
import shutil
from typing import Optional, List, Dict
from .path_guard import PathGuard
from .logger import Logger

MAX_SNAPSHOTS_PER_TYPE = 3

# 定义快照类型映射：旧 data_type -> (layer, freq)
OLD_TO_LAYER_FREQ = {
    "raw": ("raw", "daily"),
    "factor_daily": ("factor", "daily"),
    "factor_min60": ("factor", "min60"),
    "cs_daily": ("cs", "daily"),
    "cs_min60": ("cs", "min60"),
    "model": ("model", None),
}

# 定义 (layer, freq) -> 旧 data_type
LAYER_FREQ_TO_OLD = {
    ("raw", "daily"): "raw",
    ("factor", "daily"): "factor_daily",
    ("factor", "min60"): "factor_min60",
    ("cs", "daily"): "cs_daily",
    ("cs", "min60"): "cs_min60",
    ("model", None): "model",
}

# 定义支持的 layer
SUPPORTED_LAYERS = ["raw", "factor", "cs", "model", "all"]
SUPPORTED_FREQS = ["daily", "min60"]


class Snapshot:

    @classmethod
    def _cleanup_old_snapshots(cls, snapshot_prefix: str) -> None:
        logger = Logger.get_logger("snapshot", "datahub")
        snapshots_path = PathGuard.get_snapshots_path()
        if not PathGuard.exists(snapshots_path):
            return

        type_snapshots = sorted(
            [d for d in snapshots_path.iterdir() if d.is_dir() and d.name.startswith(f"{snapshot_prefix}_")],
            key=lambda d: d.name
        )

        while len(type_snapshots) > MAX_SNAPSHOTS_PER_TYPE:
            oldest = type_snapshots.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)
            logger.info(f"Deleted old snapshot: {oldest.name}")

    @classmethod
    def _get_source_path(cls, layer: str, freq: Optional[str] = None) -> Optional[Path]:
        if layer == "raw":
            return PathGuard.get_raw_path()
        elif layer == "factor" and freq == "daily":
            return PathGuard.get_factor_path("daily")
        elif layer == "factor" and freq == "min60":
            return PathGuard.get_factor_path("min60")
        elif layer == "cs" and freq == "daily":
            return PathGuard.get_cs_path("daily")
        elif layer == "cs" and freq == "min60":
            return PathGuard.get_cs_path("min60")
        elif layer == "model":
            return PathGuard.get_model_path()
        return None

    @classmethod
    def _get_snapshot_prefix(cls, layer: str, freq: Optional[str] = None) -> str:
        if layer == "all":
            return "all"
        elif layer == "model":
            return "model"
        else:
            return f"{layer}_{freq}"

    @classmethod
    def create(cls, layer: str, freq: Optional[str] = None, description: Optional[str] = None) -> Optional[str]:
        """
        创建快照
        
        参数：
            layer: "raw", "factor", "cs", "model", "all"
            freq: "daily", "min60"（当 layer 是 "all" 或 "model" 时可为 None
            description: 可选描述
        """
        logger = Logger.get_logger("snapshot", "datahub")
        
        # 验证参数
        if layer not in SUPPORTED_LAYERS:
            logger.error(f"Unsupported snapshot layer: {layer}")
            logger.info(f"Supported layers: {', '.join(SUPPORTED_LAYERS)}")
            return None
        
        if layer == "all":
            # 创建全部数据类型的快照
            return cls._create_all(description)
        
        if layer == "model":
            if freq is not None:
                logger.warning("freq parameter ignored for model layer")
            return cls._create_single("model", None, description)
        
        if freq not in SUPPORTED_FREQS:
            logger.error(f"Unsupported snapshot freq: {freq}")
            logger.info(f"Supported freqs: {', '.join(SUPPORTED_FREQS)}")
            return None
        
        return cls._create_single(layer, freq, description)
    
    @classmethod
    def _create_single(cls, layer: str, freq: Optional[str], description: Optional[str]) -> Optional[str]:
        """创建单个数据类型的快照"""
        logger = Logger.get_logger("snapshot", "datahub")
        
        source_path = cls._get_source_path(layer, freq)
        if not source_path or not PathGuard.exists(source_path):
            logger.error(f"Source path not found for {layer}_{freq}: {source_path}")
            return None
        
        # 获取数据最新日期
        latest_date = cls._get_latest_data_date(layer, freq)
        op_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 构建快照ID
        if latest_date:
            snapshot_id = f"{latest_date.strftime('%Y%m%d')}_{op_time}"
        else:
            snapshot_id = op_time
        
        # 构建快照名称
        snapshot_prefix = cls._get_snapshot_prefix(layer, freq)
        snapshot_name = f"{snapshot_prefix}_{snapshot_id}"
        snapshot_path = PathGuard.get_snapshots_path() / snapshot_name
        
        # 如果已存在，添加额外时间戳
        if snapshot_path.exists():
            snapshot_path = PathGuard.get_snapshots_path() / f"{snapshot_prefix}_{op_time}"
            snapshot_name = f"{snapshot_prefix}_{op_time}"
        
        PathGuard.ensure_dir(snapshot_path.parent)
        
        logger.info(f"Creating snapshot for {layer}_{freq}...")
        shutil.copytree(source_path, snapshot_path)
        
        # 保存描述和元数据
        desc_content = description or ""
        desc_file = snapshot_path / "_description.txt"
        with open(desc_file, 'w', encoding='utf-8') as f:
            f.write(desc_content)
        
        meta_file = snapshot_path / "_meta.txt"
        with open(meta_file, 'w', encoding='utf-8') as f:
            f.write(f"layer={layer}\n")
            if freq:
                f.write(f"freq={freq}\n")
            f.write(f"created={datetime.now().isoformat()}\n")
            f.write(f"description={desc_content}\n")
            if latest_date:
                f.write(f"data_latest_date={latest_date.isoformat()}\n")
        
        size_mb = sum(f.stat().st_size for f in snapshot_path.rglob('*') if f.is_file()) / 1024 / 1024
        
        logger.info(f"Snapshot created: {snapshot_name} ({size_mb:.1f} MB)")
        
        # 清理旧快照
        cls._cleanup_old_snapshots(snapshot_prefix)
        
        return snapshot_name
    
    @classmethod
    def _create_all(cls, description: Optional[str] = None) -> Optional[str]:
        """创建所有数据类型的快照"""
        logger = Logger.get_logger("snapshot", "datahub")
        
        # 获取所有数据类型中最新的日期
        latest_date = None
        for layer, freq in [
            ("factor", "daily"),
            ("factor", "min60"),
            ("cs", "daily"),
            ("cs", "min60"),
        ]:
            date = cls._get_latest_data_date(layer, freq)
            if date and (latest_date is None or date > latest_date):
                latest_date = date
        
        # 获取操作时间
        op_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 构建快照名称 - all 也用数据日期命名
        if latest_date:
            snapshot_name = f"all_{latest_date.strftime('%Y%m%d')}_{op_time}"
        else:
            snapshot_name = f"all_{op_time}"
        
        snapshot_path = PathGuard.get_snapshots_path() / snapshot_name
        
        # 如果已存在，添加额外时间戳
        if snapshot_path.exists():
            snapshot_name = f"all_{op_time}"
            snapshot_path = PathGuard.get_snapshots_path() / snapshot_name
        
        PathGuard.ensure_dir(snapshot_path)
        
        # 复制所有数据类型
        snapshots_created = []
        
        # 定义要创建的快照
        all_types = [
            ("raw", "daily"),
            ("factor", "daily"),
            ("factor", "min60"),
            ("cs", "daily"),
            ("cs", "min60"),
            ("model", None),
        ]
        
        for layer, freq in all_types:
            source_path = cls._get_source_path(layer, freq)
            if source_path and PathGuard.exists(source_path):
                target_dir = snapshot_path / cls._get_snapshot_prefix(layer, freq)
                logger.info(f"Copying {layer}_{freq}...")
                shutil.copytree(source_path, target_dir)
                snapshots_created.append(f"{layer}_{freq}")
        
        if not snapshots_created:
            logger.error("No data sources found, snapshot not created")
            shutil.rmtree(snapshot_path, ignore_errors=True)
            return None
        
        # 保存描述和元数据
        desc_content = description or ""
        desc_file = snapshot_path / "_description.txt"
        with open(desc_file, 'w', encoding='utf-8') as f:
            f.write(desc_content)
        
        meta_file = snapshot_path / "_meta.txt"
        with open(meta_file, 'w', encoding='utf-8') as f:
            f.write(f"layer=all\n")
            f.write(f"created={datetime.now().isoformat()}\n")
            f.write(f"description={desc_content}\n")
            f.write(f"included={','.join(snapshots_created)}\n")
        
        size_mb = sum(f.stat().st_size for f in snapshot_path.rglob('*') if f.is_file()) / 1024 / 1024
        
        logger.info(f"All snapshot created: {snapshot_name} ({size_mb:.1f} MB)")
        logger.info(f"   Included: {', '.join(snapshots_created)}")
        
        # 清理旧快照
        cls._cleanup_old_snapshots("all")
        
        return snapshot_name

    @classmethod
    def _get_latest_data_date(cls, layer: str, freq: Optional[str] = None):
        """获取数据最新日期"""
        import polars as pl
        from datetime import date
        
        source_path = cls._get_source_path(layer, freq)
        if not source_path or not PathGuard.exists(source_path):
            return None
        
        try:
            if layer == "model":
                # model没有日期，直接返回None
                return None
            
            # 扫描分区获取最新日期
            time_col = "datetime" if freq == "min60" else "date"
            latest_date = None
            
            for partition in sorted(source_path.glob("year=*/month=*/data.parquet"), reverse=True):
                try:
                    df = pl.read_parquet(partition, columns=[time_col])
                    if time_col == "datetime":
                        dates = df[time_col].dt.date().unique().to_list()
                    else:
                        dates = df[time_col].unique().to_list()
                    
                    if dates:
                        max_date = max(dates)
                        if latest_date is None or max_date > latest_date:
                            latest_date = max_date
                        break
                except:
                    continue
            
            return latest_date
        except Exception as e:
            logger = Logger.get_logger("snapshot", "datahub")
            logger.warning(f"Failed to get latest date for {layer}_{freq}: {e}")
            return None

    @classmethod
    def list_snapshots(cls, layer: Optional[str] = None, freq: Optional[str] = None) -> List[Dict[str, str]]:
        """
        列出快照
        
        参数：
            layer: 可选的 layer 过滤
            freq: 可选的 freq 过滤
        """
        snapshots_path = PathGuard.get_snapshots_path()
        if not PathGuard.exists(snapshots_path):
            return []

        snapshot_dirs = [d for d in snapshots_path.iterdir() if d.is_dir()]
        snapshots = []

        for d in snapshot_dirs:
            try:
                # 从目录名解析信息
                name_parts = d.name.split("_")
                info = {"name": d.name}
                
                # 读取元数据
                meta_file = d / "_meta.txt"
                if meta_file.exists():
                    with open(meta_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if "=" in line:
                                key, value = line.split("=", 1)
                                info[key] = value
                
                # 计算大小
                size_mb = sum(f.stat().st_size for f in d.rglob('*') if f.is_file()) / 1024 / 1024
                info['size_mb'] = f"{size_mb:.1f}"
                
                # 过滤
                if layer:
                    if layer == "all" and info.get('layer') != "all":
                        continue
                    if layer != "all" and info.get('layer') != layer:
                        continue
                if freq and info.get('layer') not in ["model", "all"]:
                    if info.get('freq') != freq:
                        continue
                
                snapshots.append(info)
            except Exception as e:
                logger = Logger.get_logger("snapshot", "datahub")
                logger.warning(f"Failed to process snapshot {d.name}: {e}")
                pass

        # 按名称排序
        return sorted(snapshots, key=lambda x: x['name'])

    @classmethod
    def delete(cls, snapshot_name: str) -> bool:
        logger = Logger.get_logger("snapshot", "datahub")
        snapshots_path = PathGuard.get_snapshots_path()
        snapshot_path = snapshots_path / snapshot_name

        if not snapshot_path.exists():
            logger.error(f"Snapshot not found: {snapshot_name}")
            return False

        try:
            shutil.rmtree(snapshot_path)
            logger.info(f"Deleted snapshot: {snapshot_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete snapshot {snapshot_name}: {e}")
            return False

    @classmethod
    def restore(cls, snapshot_name: str) -> bool:
        logger = Logger.get_logger("snapshot", "datahub")
        snapshots_path = PathGuard.get_snapshots_path()
        snapshot_path = snapshots_path / snapshot_name

        if not snapshot_path.exists():
            logger.error(f"Snapshot not found: {snapshot_name}")
            return False

        # 读取元数据
        meta_file = snapshot_path / "_meta.txt"
        layer = None
        if meta_file.exists():
            with open(meta_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("layer="):
                        layer = line[len("layer="):]

        if layer == "all":
            return cls._restore_all(snapshot_path)
        else:
            return cls._restore_single(snapshot_path)
    
    @classmethod
    def _restore_single(cls, snapshot_path: Path) -> bool:
        """恢复单个快照"""
        logger = Logger.get_logger("snapshot", "datahub")
        
        # 读取元数据
        meta_file = snapshot_path / "_meta.txt"
        layer = None
        freq = None
        if meta_file.exists():
            with open(meta_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("layer="):
                        layer = line[len("layer="):]
                    elif line.startswith("freq="):
                        freq = line[len("freq="):]
        
        if not layer:
            logger.error(f"Invalid snapshot metadata not found")
            return False
        
        source_path = cls._get_source_path(layer, freq)
        if not source_path:
            logger.error(f"Invalid snapshot source path not found for {layer}_{freq}")
            return False
        
        try:
            logger.info(f"Restoring snapshot {snapshot_path.name} to {source_path}...")
            
            # 删除当前数据
            if source_path.exists():
                shutil.rmtree(source_path)
            
            # 复制快照数据
            shutil.copytree(snapshot_path, source_path)
            
            # 清理元文件
            (source_path / "_description.txt").unlink(missing_ok=True)
            (source_path / "_meta.txt").unlink(missing_ok=True)
            
            logger.info(f"Restored snapshot: {snapshot_path.name}")
            return True
        except Exception as e:
            logger.error(f"Failed to restore snapshot: {e}")
            return False
    
    @classmethod
    def _restore_all(cls, snapshot_path: Path) -> bool:
        """恢复all快照"""
        logger = Logger.get_logger("snapshot", "datahub")
        
        # 读取元数据
        meta_file = snapshot_path / "_meta.txt"
        included = []
        if meta_file.exists():
            with open(meta_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("included="):
                        included = line[len("included="):].split(",")
        
        success = True
        for type_str in included:
            if "_" in type_str:
                layer, freq = type_str.split("_", 1)
                if freq == "None":
                    freq = None
            else:
                layer = type_str
                freq = None
            
            source_path = cls._get_source_path(layer, freq)
            if not source_path:
                continue
            
            sub_snapshot_path = snapshot_path / type_str
            if not sub_snapshot_path.exists():
                continue
            
            try:
                logger.info(f"Restoring {type_str}...")
                
                # 删除当前数据
                if source_path.exists():
                    shutil.rmtree(source_path)
                
                # 复制快照数据
                shutil.copytree(sub_snapshot_path, source_path)
                
                logger.info(f"  ✅ {type_str} restored")
            except Exception as e:
                logger.error(f"  ❌ Failed to restore {type_str}: {e}")
                success = False
        
        if success:
            logger.info(f"All snapshot restored: {snapshot_path.name}")
        
        return success
