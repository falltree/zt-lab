"""文明注册表 — 统一管理所有文明的唯一 ID、名称、命令、输出文件、物种构成

系统架构: 因子 → 事件 → genome → 物种 → 文明 → 自动进化

设计原则:
  1. 文明 (Civilization) 对应终端命令 (如 `python3 trainhub.py civilization vtype-predict`)
  2. 每个文明有唯一 civ_id (CIV_ 前缀), 全局不可重复
  3. 文明可由 1 个或多个物种 (Species, SP_ 前缀) 按不同方式组合而成
  4. 报告/输出时必须同时显示 civ_id + name, 避免混淆
  5. 同质文明可合并为更强大的文明 (如 v2/v4/v8/vanguard → ACOS 2.1-MP)

注册内容:
  civ_id:        唯一 ID (大写下划线, CIV_ 前缀)
  name:          中文显示名 (含版本号, 如 "V型反转 V5")
  command:       trainhub 命令名 (如 vtype, range-v11)
  output_file:   输出 parquet 文件名 (如 vtype_top20.parquet)
  module:        实现模块路径
  category:      文明类别 (reversal / trend / meta / volume)
  version:       版本号
  description:   一句话描述
  species_ids:   包含的物种 ID 列表 (SP_ 前缀)
  is_active:     是否当前激活
  superseded_by: 被哪个 civ_id 替代 (None 表示当前版本)

查询接口:
  get_civilization(civ_id)                -> CivilizationInfo | None
  get_civilization_by_command(command)     -> CivilizationInfo | None
  get_civilization_by_output_file(filename) -> CivilizationInfo | None
  list_active_civilizations()              -> List[CivilizationInfo]
  list_all_civilizations()                 -> List[CivilizationInfo]
  format_civ_label(civ_id)                 -> str  (如 "CIV_VTYPE (V型反转 V5)")
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CivilizationInfo:
    """文明信息 (不可变, 确保注册后不被修改)"""
    civ_id: str                      # 唯一 ID: CIV_VTYPE
    name: str                        # 中文名: V型反转 V5
    command: str                     # trainhub 命令: vtype
    output_file: str                 # 输出 parquet: vtype_top20.parquet
    module: str                      # 实现模块
    category: str                    # 类别: reversal / trend / meta / volume
    version: str                     # 版本: V5 / 2.1-MP
    description: str                 # 一句话描述
    species_ids: Tuple[str, ...]     # 包含的物种 ID (SP_ 前缀)
    is_active: bool = True           # 是否激活
    superseded_by: Optional[str] = None  # 被哪个 civ_id 替代


# ============== 文明注册表 ==============
_REGISTRY: Dict[str, CivilizationInfo] = {}
_COMMAND_MAP: Dict[str, str] = {}    # 命令名 -> civ_id
_FILE_MAP: Dict[str, str] = {}       # 输出文件 -> civ_id


def _register(
    civ_id: str,
    name: str,
    command: str,
    output_file: str,
    module: str,
    category: str,
    version: str,
    description: str,
    species_ids: Tuple[str, ...],
    is_active: bool = True,
    superseded_by: Optional[str] = None,
    command_aliases: Optional[List[str]] = None,
) -> None:
    """注册一个文明 (内部使用)"""
    if civ_id in _REGISTRY:
        raise ValueError(f"文明 ID 重复: {civ_id}")
    info = CivilizationInfo(
        civ_id=civ_id,
        name=name,
        command=command,
        output_file=output_file,
        module=module,
        category=category,
        version=version,
        description=description,
        species_ids=species_ids,
        is_active=is_active,
        superseded_by=superseded_by,
    )
    _REGISTRY[civ_id] = info
    _COMMAND_MAP[command] = civ_id
    if command_aliases:
        for alias in command_aliases:
            _COMMAND_MAP[alias] = civ_id
    _FILE_MAP[output_file] = civ_id


# ============== 当前激活的文明 ==============
# 命名规范:
#   civ_id:      CIV_<类别>_<版本>, 如 CIV_VTYPE, CIV_ACOS21_MP
#   species_ids: SP_<物种名>, 如 SP_VTYPE, SP_HUNTER
#   command:     小写连字符, 如 vtype, range-v11, acos21-mp

# --- 反转类文明 ---

_register(
    civ_id="CIV_VTYPE",
    name="V型反转 V7",
    command="vtype",
    output_file="vtype_top20.parquet",
    module="sandbox.experiments.vtype_species",
    category="reversal",
    version="V7",
    description="V型反转: 拐点研究状态变化条件(vol↓+zl1↑+m_jqd↓) + V6多维度评分 + DXQR/ZLCC信号加分",
    species_ids=("SP_VTYPE",),
    is_active=True,
)

_register(
    civ_id="CIV_REVERSAL",
    name="逆势 V6d",
    command="reversal",
    output_file="reversal_top20.parquet",
    module="sandbox.experiments.reversal_species",
    category="reversal",
    version="V6d",
    description="逆势反转: 宁缺毋滥, 熊市中捕捉强势股 (SMX 斜率 + 强共振过滤)",
    species_ids=("SP_REVERSAL_DAILY",),
    is_active=True,
)

# --- 趋势/突破类文明 ---

_register(
    civ_id="CIV_RANGE_V11",
    name="震荡启动 V2",
    command="range-v11",
    output_file="range_v11_top20.parquet",
    module="sandbox.experiments.range_v11_species",
    category="trend",
    version="V2",
    description="震荡启动型强势股: 启动事件筛选 + 强势特征z-score + 动态AUC权重",
    species_ids=("SP_RANGE_V11",),
    is_active=True,
)

_register(
    civ_id="CIV_CROSS_MP",
    name="跨周期",
    command="cross-mp",
    output_file="cross_mp_top20.parquet",
    module="sandbox.experiments.cross_mp_species",
    category="trend",
    version="V1",
    description="跨周期: 日线趋势 + 60min 因子状态组合买点 (4 子物种融合)",
    species_ids=(
        "SP_TREND_VOLDRY",       # 趋势缩量蓄势
        "SP_BREAKOUT_PULLBACK",  # 突破回撤买点
        "SP_TREND_DIP",          # 趋势回撤买点
        "SP_VOL_BREAKOUT",       # 量能突破
    ),
    is_active=True,
)

_register(
    civ_id="CIV_VANGUARD",
    name="先锋",
    command="vanguard",
    output_file="vanguard_top20.parquet",
    module="sandbox.experiments.vanguard_species",
    category="trend",
    version="V1",
    description="先锋: 预测 Hunter rank + 因子广度 + 领先事件加权",
    species_ids=("SP_VANGUARD",),
    is_active=True,
)

# --- 同质趋势文明 (保留为独立文明, 可对比使用) ---

_register(
    civ_id="CIV_V2",
    name="V2 Hunter",
    command="v2",
    output_file="acos21_mp_top20.parquet",  # v2 输出到 acos21_mp 文件 (历史共享)
    module="trainhub._predict_v2_single",
    category="trend",
    version="V2",
    description="V2 Hunter: 因子加权排名选股 (ACOS 2.1-MP 的 HUNTER 物种前身)",
    species_ids=("SP_HUNTER",),
    is_active=True,
)

_register(
    civ_id="CIV_V4",
    name="V4 事件硬过滤",
    command="v4",
    output_file="hunter_v4_top20.parquet",
    module="trainhub._cmd_civilization_v4_predict",
    category="trend",
    version="V4",
    description="V4: 事件硬过滤 + Hunter 排名 (ACOS 2.1-MP 的 HUNTER+BREAKOUT 前身)",
    species_ids=("SP_HUNTER", "SP_BREAKOUT"),
    is_active=True,
)

_register(
    civ_id="CIV_V8",
    name="V8 突破前夜",
    command="v8",
    output_file="hunter_v8_top20.parquet",
    module="trainhub._cmd_civilization_v8_predict",
    category="trend",
    version="V8",
    description="V8: 突破前夜特征 + SMX 斜率过滤 (ACOS 2.1-MP 的 BREAKOUT 变体)",
    species_ids=("SP_BREAKOUT_V8",),
    is_active=True,
)

# --- 元文明 (Meta Civilization, 融合多物种) ---

_register(
    civ_id="CIV_ACOS21_MP",
    name="ACOS 2.1-MP",
    command="acos21-mp",
    output_file="acos21_mp_top20.parquet",
    module="sandbox.experiments.acos21_mp_species",
    category="meta",
    version="2.1-MP",
    description=(
        "ACOS 2.1 多周期增强: 合并 v2/v4/v8/vanguard, "
        "4 物种融合 (HUNTER/BREAKOUT/REVERSAL/CITIZEN) + MP 事件增强 + regime 权重"
    ),
    species_ids=("SP_HUNTER", "SP_BREAKOUT", "SP_REVERSAL", "SP_CITIZEN"),
    is_active=True,
    command_aliases=["v21"],  # v21 是 acos21-mp 的命令别名 (历史命名)
)

_register(
    civ_id="CIV_SMART_GATED",
    name="智能门控 V6",
    command="smart-gated",
    output_file="smart_gated_top20.parquet",
    module="sandbox.experiments.smart_gated_species",
    category="meta",
    version="V6",
    description="元文明 V6: 根据 regime 动态调用其他文明 (bear=只选reversal)",
    species_ids=("SP_SMART_GATED",),  # 元文明, 实际调用其他文明的物种
    is_active=True,
)


# ============== 已废弃的文明 (保留历史, is_active=False) ==============

_register(
    civ_id="CIV_VTYPE_V3",
    name="V型反转 V3",
    command="vtype-v3",
    output_file="vtype_v3_top20.parquet",
    module="sandbox.experiments.vtype_species",
    category="reversal",
    version="V3",
    description="V型反转 V3: 基础过滤 + neg_penalty (已被 V5 替代)",
    species_ids=("SP_VTYPE_V3",),
    is_active=False,
    superseded_by="CIV_VTYPE",
)

_register(
    civ_id="CIV_RANGE_V11_V1",
    name="震荡 Range V1.1",
    command="range-v11-v1",
    output_file="range_v11_v1_top20.parquet",
    module="sandbox.experiments.range_v11_species",
    category="trend",
    version="V1.1",
    description="Range V1.1 原版: 超卖反弹事件 (已被 V2 启动型强势股替代)",
    species_ids=("SP_RANGE_V11_V1",),
    is_active=False,
    superseded_by="CIV_RANGE_V11",
)


# ============== 查询接口 ==============

def get_civilization(civ_id: str) -> Optional[CivilizationInfo]:
    """通过 civ_id 查询文明信息"""
    return _REGISTRY.get(civ_id)


def get_civilization_by_command(command: str) -> Optional[CivilizationInfo]:
    """通过 trainhub 命令名查询文明信息"""
    cid = _COMMAND_MAP.get(command)
    return _REGISTRY.get(cid) if cid else None


def get_civilization_by_output_file(filename: str) -> Optional[CivilizationInfo]:
    """通过输出 parquet 文件名查询文明信息"""
    import os
    basename = os.path.basename(str(filename))
    cid = _FILE_MAP.get(basename)
    return _REGISTRY.get(cid) if cid else None


def list_active_civilizations() -> List[CivilizationInfo]:
    """列出所有激活的文明"""
    return [c for c in _REGISTRY.values() if c.is_active]


def list_all_civilizations() -> List[CivilizationInfo]:
    """列出所有文明 (含已废弃)"""
    return list(_REGISTRY.values())


def list_civilizations_by_category(category: str) -> List[CivilizationInfo]:
    """按类别列出文明"""
    return [c for c in _REGISTRY.values() if c.category == category]


def validate_civ_id(civ_id: str) -> bool:
    """验证 civ_id 是否存在"""
    return civ_id in _REGISTRY


def format_civ_label(civ_id: str) -> str:
    """格式化文明标签: 'CIV_VTYPE (V型反转 V6)'

    用于报告/日志/输出, 确保同时显示 id 和名称.
    若 civ_id 不存在, 返回原值.
    """
    info = _REGISTRY.get(civ_id)
    if info is None:
        return civ_id
    return f"{info.civ_id} ({info.name})"


def format_civilization_table() -> str:
    """生成所有文明的表格摘要 (用于报告)"""
    lines = []
    lines.append(f"{'civ_id':<22} {'名称':<18} {'命令':<12} {'类别':<10} {'版本':<10} {'物种数':>6} {'状态':<8} {'输出文件'}")
    lines.append("-" * 130)
    for c in sorted(_REGISTRY.values(), key=lambda x: (not x.is_active, x.category, x.civ_id)):
        status = "激活" if c.is_active else f"→{c.superseded_by}"
        lines.append(
            f"{c.civ_id:<22} {c.name:<18} {c.command:<12} {c.category:<10} {c.version:<10} "
            f"{len(c.species_ids):>6} {status:<8} {c.output_file}"
        )
    return "\n".join(lines)


def get_output_file_for_civ(civ_id: str) -> Optional[str]:
    """获取文明的输出 parquet 文件名"""
    info = _REGISTRY.get(civ_id)
    return info.output_file if info else None


def get_civ_id_for_file(filename: str) -> Optional[str]:
    """从 parquet 文件名反查 civ_id"""
    info = get_civilization_by_output_file(filename)
    return info.civ_id if info else None


def get_all_species_ids() -> List[str]:
    """获取所有已注册的物种 ID (去重)"""
    seen = set()
    for c in _REGISTRY.values():
        for sid in c.species_ids:
            seen.add(sid)
    return sorted(seen)


# ============== 向后兼容接口 (过渡期保留, 新代码请用 CIV 接口) ==============
# 以下接口保持与旧 species_registry 兼容, 内部转发到文明注册表

def get_species(species_id: str) -> Optional[CivilizationInfo]:
    """[兼容] 通过 species_id 查询 — 实际查询对应的文明"""
    # 旧 species_id (SP_) 转换为 civ_id (CIV_) 查询
    compat_map = {
        "SP_VTYPE_V6": "CIV_VTYPE",
        "SP_VTYPE_V5": "CIV_VTYPE",  # 向后兼容
        "SP_RANGE_V11_V2": "CIV_RANGE_V11",
        "SP_REVERSAL": "CIV_REVERSAL",
        "SP_SMART_GATED_V6": "CIV_SMART_GATED",
        "SP_CROSS_MP": "CIV_CROSS_MP",
        "SP_VANGUARD": "CIV_VANGUARD",
        "SP_ACOS21_MP": "CIV_ACOS21_MP",
        "SP_HUNTER_V4": "CIV_V4",
        "SP_HUNTER_V8": "CIV_V8",
    }
    cid = compat_map.get(species_id, species_id)
    return _REGISTRY.get(cid)


def get_species_by_command(command: str) -> Optional[CivilizationInfo]:
    """[兼容] 通过命令查询 — 同 get_civilization_by_command"""
    return get_civilization_by_command(command)


def format_species_label(species_id: str) -> str:
    """[兼容] 格式化物种标签 — 同 format_civ_label"""
    info = get_species(species_id)
    if info is None:
        return species_id
    return f"{info.civ_id} ({info.name})"


def list_active_species() -> List[CivilizationInfo]:
    """[兼容] 列出激活物种 — 同 list_active_civilizations"""
    return list_active_civilizations()


def list_all_species() -> List[CivilizationInfo]:
    """[兼容] 列出所有物种 — 同 list_all_civilizations"""
    return list_all_civilizations()
