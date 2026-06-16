"""
Path Guard - 路径管理系统
所有路径必须通过此模块获取，禁止直接使用 open() 或 Path()
"""
import os
from pathlib import Path
from typing import Optional, Union
import polars as pl


class PathGuard:
    """
    路径守护者
    统一管理所有文件路径，禁止直接文件操作
    """
    
    # 项目根目录
    _PROJECT_ROOT = Path(__file__).parent.parent
    
    @classmethod
    def get_project_root(cls) -> Path:
        """获取项目根目录"""
        return cls._PROJECT_ROOT
    
    @classmethod
    def get_raw_path(cls, freq: str = "daily", year: Optional[int] = None, month: Optional[int] = None) -> Path:
        """
        获取原始数据路径
        
        Args:
            freq: 频率 ("daily" 或 "min60")
            year: 年份
            month: 月份
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "raw" / freq
        if year and month:
            return base_path / f"year={year}" / f"month={month:02d}"
        elif year:
            return base_path / f"year={year}"
        return base_path
    
    @classmethod
    def get_factor_path(cls, freq: str = "daily", year: Optional[int] = None, month: Optional[int] = None) -> Path:
        """
        获取因子数据路径
        
        Args:
            freq: 频率 ("daily" 或 "min60")
            year: 年份
            month: 月份
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "factors" / freq
        if year and month:
            return base_path / f"year={year}" / f"month={month:02d}"
        elif year:
            return base_path / f"year={year}"
        return base_path
    
    @classmethod
    def get_cs_path(cls, freq: str = "daily", year: Optional[int] = None, month: Optional[int] = None) -> Path:
        """
        获取横截面数据路径
        
        Args:
            freq: 频率 ("daily" 或 "min60")
            year: 年份
            month: 月份
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "cs" / freq
        if year and month:
            return base_path / f"year={year}" / f"month={month:02d}"
        elif year:
            return base_path / f"year={year}"
        return base_path
    
    @classmethod
    def get_model_path(cls, subdir: str = "production", model_name: Optional[str] = None) -> Path:
        """
        获取模型路径
        
        Args:
            subdir: 子目录 ("checkpoints", "production", "archive")
            model_name: 模型名称
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "models" / subdir
        if model_name:
            return base_path / model_name
        return base_path
    
    @classmethod
    def get_predictions_path(cls, subdir: str = "latest", filename: Optional[str] = None) -> Path:
        """
        获取预测结果路径
        
        Args:
            subdir: 子目录 ("latest", "archive", "top20")
            filename: 文件名
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "predictions" / subdir
        if filename:
            return base_path / filename
        return base_path
    
    @classmethod
    def get_backtest_path(cls) -> Path:
        """获取回测数据路径"""
        return cls._PROJECT_ROOT / "storage" / "backtest"
    
    @classmethod
    def get_snapshots_path(cls) -> Path:
        """获取快照路径"""
        return cls._PROJECT_ROOT / "storage" / "snapshots"
    
    @classmethod
    def get_cache_path(cls) -> Path:
        """获取缓存路径"""
        return cls._PROJECT_ROOT / "storage" / "cache"
    
    @classmethod
    def get_meta_path(cls, filename: Optional[str] = None) -> Path:
        """
        获取元数据路径
        
        Args:
            filename: 文件名
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "meta"
        if filename:
            return base_path / filename
        return base_path
    
    @classmethod
    def get_market_state_path(cls, year: Optional[int] = None, month: Optional[int] = None) -> Path:
        """获取市场状态快照路径

        Args:
            year: 年份
            month: 月份

        Returns:
            Path对象, e.g. storage/market_state/daily/year=2026/month=05
        """
        base_path = cls._PROJECT_ROOT / "storage" / "market_state" / "daily"
        if year and month:
            return base_path / f"year={year}" / f"month={month:02d}"
        elif year:
            return base_path / f"year={year}"
        return base_path

    @classmethod
    def get_log_path(cls, subdir: str = "datahub", filename: Optional[str] = None) -> Path:
        """
        获取日志路径
        
        Args:
            subdir: 子目录 ("datahub", "trainhub", "update", "rebuild", "predict", "errors")
            filename: 文件名
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "logs" / subdir
        if filename:
            return base_path / filename
        return base_path
    
    @classmethod
    def get_config_path(cls, filename: str) -> Path:
        """
        获取配置文件路径
        
        Args:
            filename: 配置文件名
            
        Returns:
            Path对象
        """
        return cls._PROJECT_ROOT / "config" / filename
    
    @classmethod
    def get_sandbox_path(cls, subdir: str = "debug", filename: Optional[str] = None) -> Path:
        """
        获取沙盒路径（用于实验）
        
        Args:
            subdir: 子目录 ("debug", "experiments", "benchmark", "scratch", "temp_models", "notebooks", "temp_output")
            filename: 文件名
            
        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "sandbox" / subdir
        if filename:
            return base_path / filename
        return base_path
    
    @classmethod
    def get_tdx_raw_path(cls, freq: str = "daily") -> Path:
        """
        获取通达信原始数据路径
        
        Args:
            freq: 频率 ("daily" 或 "5min")
            
        Returns:
            Path对象
        """
        return Path("/home/falltree/tdxraw") / freq
    
    @classmethod
    def ensure_dir(cls, path: Path) -> None:
        """
        确保目录存在
        
        Args:
            path: 目录路径
        """
        path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def write_parquet(cls, df: pl.DataFrame, path: Union[str, Path], **kwargs) -> None:
        """
        安全写入Parquet文件
        
        Args:
            df: Polars DataFrame
            path: 文件路径
            **kwargs: 其他参数
        """
        path = Path(path)
        cls.ensure_dir(path.parent)
        df.write_parquet(path, **kwargs)
    
    @classmethod
    def read_parquet(cls, path: Union[str, Path], **kwargs) -> pl.DataFrame:
        """
        安全读取Parquet文件
        
        Args:
            path: 文件路径
            **kwargs: 其他参数
            
        Returns:
            Polars DataFrame
        """
        return pl.read_parquet(path, **kwargs)
    
    @classmethod
    def scan_parquet(cls, path: Union[str, Path], **kwargs) -> pl.LazyFrame:
        """
        安全扫描Parquet文件（懒加载）
        
        Args:
            path: 文件路径
            **kwargs: 其他参数
            
        Returns:
            Polars LazyFrame
        """
        return pl.scan_parquet(path, **kwargs)
    
    @classmethod
    def write_bytes(cls, path: Union[str, Path], data: bytes) -> None:
        path = Path(path)
        cls.ensure_dir(path.parent)
        path.write_bytes(data)

    @classmethod
    def read_bytes(cls, path: Union[str, Path]) -> bytes:
        return Path(path).read_bytes()

    @classmethod
    def exists(cls, path: Union[str, Path]) -> bool:
        """
        检查路径是否存在
        
        Args:
            path: 路径
            
        Returns:
            是否存在
        """
        return Path(path).exists()
    
    @classmethod
    def get_events_path(cls, subdir: str = "single", filename: Optional[str] = None) -> Path:
        """获取事件数据路径

        Args:
            subdir: 子目录 ("single", "combo")
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "events" / subdir
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_reality_slice_path(cls, filename: Optional[str] = None) -> Path:
        """获取Reality Slice路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "reality" / "slices"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_genome_path(cls, filename: Optional[str] = None) -> Path:
        """获取Genome Pool路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "genome"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_embryo_path(cls, filename: Optional[str] = None) -> Path:
        """获取Embryo路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "embryo"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_species_path(cls, filename: Optional[str] = None) -> Path:
        """获取Species路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "species"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_niche_path(cls, filename: Optional[str] = None) -> Path:
        """获取Niche路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "niche"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_civilization_path(cls, filename: Optional[str] = None) -> Path:
        """获取Civilization路径

        Args:
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "civilization"
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def get_reality_path(cls, subdir: str = "", filename: Optional[str] = None) -> Path:
        """获取Reality路径

        Args:
            subdir: 子目录 ("records", "scores")
            filename: 文件名

        Returns:
            Path对象
        """
        base_path = cls._PROJECT_ROOT / "storage" / "reality"
        if subdir:
            base_path = base_path / subdir
        if filename:
            return base_path / filename
        return base_path

    @classmethod
    def list_files(cls, path: Union[str, Path], pattern: str = "*.parquet") -> list[Path]:
        """
        列出目录下的文件
        
        Args:
            path: 目录路径
            pattern: 文件匹配模式
            
        Returns:
            文件路径列表
        """
        return sorted(Path(path).glob(pattern))
