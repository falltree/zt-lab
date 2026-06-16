"""
Factor Registry System - 因子注册系统
核心功能：注册、版本、哈希、冻结、校验、动态加载因子组
"""
import os
import hashlib
import yaml
import shutil
import datetime
import importlib.util
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path


@dataclass
class FactorGroupInfo:
    """因子组信息数据类"""
    name: str
    version: str
    validated: bool
    locked: bool
    hash: str
    dependencies: List[str]
    description: str
    family: str
    window_size: int
    factors: List[str]
    module_name: str
    last_updated: str


class FactorRegistry:
    """因子注册中心"""
    
    def __init__(self):
        self.registry_path = Path("/home/falltree/zt-lab/engines/factors/registry")
        self.validated_path = Path("/home/falltree/zt-lab/engines/factors/validated")
        self.experimental_path = Path("/home/falltree/zt-lab/engines/factors/experimental")
        self.legacy_path = Path("/home/falltree/zt-lab/engines/factors/legacy")
        
        self.factor_groups: Dict[str, FactorGroupInfo] = {}
        self._loaded_modules: Dict[str, Any] = {}
        
        self._load_all_manifests()
    
    def _load_all_manifests(self):
        """加载所有已验证因子组的 manifest"""
        self.factor_groups = {}
        
        if self.validated_path.exists():
            for group_dir in self.validated_path.iterdir():
                if group_dir.is_dir():
                    manifest_path = group_dir / "manifest.yaml"
                    if manifest_path.exists():
                        try:
                            self._load_manifest(group_dir.name, manifest_path)
                        except Exception as e:
                            print(f"Warning: Failed to load manifest for {group_dir.name}: {e}")
    
    def _load_manifest(self, group_name: str, manifest_path: Path):
        """加载单个因子组的 manifest"""
        with open(manifest_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        # 计算代码哈希
        code_hash = self._compute_group_hash(group_name)
        
        info = FactorGroupInfo(
            name=data.get('name', group_name),
            version=data.get('version', '1.0.0'),
            validated=data.get('validated', False),
            locked=data.get('locked', False),
            hash=code_hash,
            dependencies=data.get('dependencies', []),
            description=data.get('description', ''),
            family=data.get('family', 'unknown'),
            window_size=data.get('window_size', 0),
            factors=data.get('factors', []),
            module_name=data.get('module', f"{group_name}.py"),
            last_updated=datetime.datetime.now().isoformat()
        )
        
        self.factor_groups[group_name] = info
    
    def _compute_group_hash(self, group_name: str) -> str:
        """计算因子组的代码哈希"""
        group_path = self.validated_path / group_name
        if not group_path.exists():
            group_path = self.experimental_path / group_name
        
        if not group_path.exists():
            return ""
        
        hash_obj = hashlib.sha256()
        
        # 计算模块文件哈希
        info = self.factor_groups.get(group_name)
        module_file = info.module_name if info else f"{group_name}.py"
        module_path = group_path / module_file
        
        if module_path.exists():
            with open(module_path, 'rb') as f:
                hash_obj.update(f.read())
        
        # 计算 manifest 文件哈希
        manifest_path = group_path / "manifest.yaml"
        if manifest_path.exists():
            with open(manifest_path, 'rb') as f:
                hash_obj.update(f.read())
        
        return hash_obj.hexdigest()
    
    def load_factor_group(self, group_name: str) -> Optional[Any]:
        """动态加载因子组模块"""
        if group_name in self._loaded_modules:
            return self._loaded_modules[group_name]
        
        if group_name not in self.factor_groups:
            print(f"Warning: Factor group {group_name} not registered")
            return None
        
        info = self.factor_groups[group_name]
        
        group_path = self.validated_path / group_name
        if not group_path.exists():
            group_path = self.experimental_path / group_name
        
        if not group_path.exists():
            print(f"Warning: Factor group directory not found: {group_path}")
            return None
        
        module_path = group_path / info.module_name
        if not module_path.exists():
            print(f"Warning: Module file not found: {module_path}")
            return None
        
        try:
            spec = importlib.util.spec_from_file_location(f"factors.validated.{group_name}", module_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._loaded_modules[group_name] = module
                return module
        except Exception as e:
            print(f"Error loading factor group {group_name}: {e}")
            import traceback
            traceback.print_exc()
        
        return None
    
    def get_compute_function(self, group_name: str) -> Optional[Callable]:
        """获取因子组的计算函数"""
        module = self.load_factor_group(group_name)
        if module:
            func_name = f"compute_{group_name}"
            if hasattr(module, func_name):
                return getattr(module, func_name)
        return None
    
    def list_validated_groups(self) -> List[FactorGroupInfo]:
        """列出所有已验证且已锁定的因子组（可进入生产的）"""
        return [g for g in self.factor_groups.values() if g.validated and g.locked]
    
    def list_all_factors(self) -> List[str]:
        """列出所有因子（来自已验证且已锁定的因子组）"""
        all_factors = []
        for group in self.factor_groups.values():
            if group.validated and group.locked:
                all_factors.extend(group.factors)
        return all_factors
    
    def get_factor_info(self, factor_name: str) -> Optional[FactorGroupInfo]:
        """获取因子所属的组信息"""
        for group in self.factor_groups.values():
            if factor_name in group.factors:
                return group
        return None
    
    def verify_group_hash(self, group_name: str) -> bool:
        """校验因子组哈希"""
        if group_name not in self.factor_groups:
            return False
        
        info = self.factor_groups[group_name]
        if not info.locked:
            return True
        
        current_hash = self._compute_group_hash(group_name)
        return current_hash == info.hash
    
    def verify_all_groups(self) -> Dict[str, bool]:
        """校验所有已锁定的因子组"""
        results = {}
        for group_name, info in self.factor_groups.items():
            if info.locked:
                results[group_name] = self.verify_group_hash(group_name)
        return results


# 单例模式
_registry_instance: Optional[FactorRegistry] = None


def get_registry() -> FactorRegistry:
    """获取因子注册中心单例"""
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = FactorRegistry()
    return _registry_instance


def load_validated_factor_groups() -> List[FactorGroupInfo]:
    """便捷函数：加载所有已验证的因子组"""
    return get_registry().list_validated_groups()


def get_all_validated_factors() -> List[str]:
    """便捷函数：获取所有已验证的因子"""
    return get_registry().list_all_factors()
