"""[已迁移] 物种注册表 — 已合并到 civilization_registry.py

系统架构调整为: 因子 → 事件 → genome → 物种 → 文明 → 自动进化
终端执行的是文明级指令 (如 `python3 trainhub.py civilization vtype-predict`)

本文件保留为兼容层, 所有接口转发到 core.civilization_registry.
新代码请直接使用 core.civilization_registry.

迁移日期: 2026-07-27
"""
# 重导出所有接口, 保持向后兼容
from core.civilization_registry import (
    CivilizationInfo,
    get_civilization,
    get_civilization_by_command,
    get_civilization_by_output_file,
    list_active_civilizations,
    list_all_civilizations,
    list_civilizations_by_category,
    validate_civ_id,
    format_civ_label,
    format_civilization_table,
    get_output_file_for_civ,
    get_civ_id_for_file,
    get_all_species_ids,
    # 兼容接口
    get_species,
    get_species_by_command,
    format_species_label,
    list_active_species,
    list_all_species,
)

# 兼容: 旧代码使用的 SpeciesInfo 类型别名
SpeciesInfo = CivilizationInfo

__all__ = [
    "CivilizationInfo",
    "SpeciesInfo",  # 兼容别名
    "get_civilization",
    "get_civilization_by_command",
    "get_civilization_by_output_file",
    "list_active_civilizations",
    "list_all_civilizations",
    "list_civilizations_by_category",
    "validate_civ_id",
    "format_civ_label",
    "format_civilization_table",
    "get_output_file_for_civ",
    "get_civ_id_for_file",
    "get_all_species_ids",
    # 兼容接口
    "get_species",
    "get_species_by_command",
    "format_species_label",
    "list_active_species",
    "list_all_species",
]
