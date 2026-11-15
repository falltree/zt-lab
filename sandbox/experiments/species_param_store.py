"""物种参数存储 — 自动进化的参数持久化层

核心职责:
  1. 维护每个物种的可调参数 schema (默认值 + 边界)
  2. 存储当前激活参数 (active_params.json)
  3. 记录优化历史 (history/{species}_{ts}.json)
  4. 提供参数加载/保存/回滚接口

存储路径:
  storage/species_params/
    ├── active/{species}.json          # 当前激活参数
    └── history/{species}_{ts}.json    # 历史优化记录

参数 schema 设计 (规则驱动可调):
  vtype:
    pre_ret_5d_threshold:   float, [-0.20, -0.03], 默认 -0.05
    daily_ret_threshold:    float, [0.01, 0.10],   默认 0.03
    pre_ret_20d_threshold:  float, [-0.30, -0.05], 默认 -0.10
    neg_penalty_scale:      float, [0.0, 1.5],     默认 0.5

  range_v11:
    k_value:        int,   [30, 100],   默认 70
    alpha_value:    float, [0.0, 1.0],  默认 0.2
    min_n_value:    int,   [1, 10],     默认 3
    lambda_value:   float, [0.0, 2.0],  默认 0.5
    top_n:          int,   [10, 30],    默认 20

优化记录格式:
  {
    "species": "vtype",
    "timestamp": "20260725_120000",
    "trigger": {                    # 触发本次优化的反馈数据
      "window": 20, "horizon": 5,
      "n": 66, "mean_ret": -0.0494,
      "win_rate": 0.2424, "big_dn_rate": 0.4545
    },
    "old_params": {...},
    "new_params": {...},
    "rules_applied": [              # 触发的规则列表
      {"rule": "low_win_rate", "field": "pre_ret_5d_threshold",
       "old": -0.05, "new": -0.07, "reason": "win_rate<0.30 收紧过滤"}
    ],
    "verification": {               # 优化后 replay 验证结果 (可选)
      "new_mean_ret": -0.03, "new_win_rate": 0.35, "improvement": 0.02
    }
  }
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
PARAM_ROOT = PROJECT_ROOT / "storage" / "species_params"


# ============== 参数 Schema ==============

# 每个物种的可调参数 schema: {name: {type, default, min, max, description}}
SPECIES_PARAM_SCHEMA: Dict[str, Dict[str, Dict[str, Any]]] = {
    "vtype": {
        "pre_ret_5d_threshold": {
            "type": "float", "default": -0.05, "min": -0.20, "max": -0.03,
            "desc": "5日回撤过滤阈值 (越负越严格)"
        },
        "daily_ret_threshold": {
            "type": "float", "default": 0.03, "min": 0.01, "max": 0.10,
            "desc": "当日反弹启动阈值 (越高越严格)"
        },
        "pre_ret_20d_threshold": {
            "type": "float", "default": -0.10, "min": -0.30, "max": -0.05,
            "desc": "20日回撤深度过滤 (越负越宽松)"
        },
        # V5 新增硬过滤参数
        "ret_60d_hist_min": {
            "type": "float", "default": -0.30, "min": -0.50, "max": -0.10,
            "desc": "60日跌幅下限 (排除深度死股, 越接近0越严格)"
        },
        "rp_60d_min": {
            "type": "float", "default": 0.0, "min": 0.0, "max": 0.3,
            "desc": "长期位置下限 (排除长期位置极低的股票)"
        },
        "vol_z_score_max": {
            "type": "float", "default": 4.0, "min": 2.0, "max": 8.0,
            "desc": "量能异动 z-score 上限 (排除异常暴力放量)"
        },
        "exclude_bear_alignment": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "是否硬排除空头排列股票 (Lift=0.60, 假反转偏向)"
        },
        "require_up_with_volume": {
            "type": "bool", "default": False, "min": 0, "max": 1,
            "desc": "是否强制要求放量上涨 (True 会大幅减少样本)"
        },
        # V5 正负信号权重
        "w_up_with_volume": {
            "type": "float", "default": 0.6, "min": 0.0, "max": 2.0,
            "desc": "放量上涨加分系数 (Lift=1.25)"
        },
        "w_bear_alignment": {
            "type": "float", "default": 0.4, "min": 0.0, "max": 2.0,
            "desc": "空头排列减分系数 (Lift=0.60)"
        },
        # V5 AUC 加权特征权重 (默认值, 可由 feedback_store 滚动 AUC 覆盖)
        "w_daily_range": {
            "type": "float", "default": 1.0, "min": 0.0, "max": 2.0,
            "desc": "daily_range 权重 (AUC=0.70 最强)"
        },
        "w_intraday_strength": {
            "type": "float", "default": 0.9, "min": 0.0, "max": 2.0,
            "desc": "intraday_strength 权重 (AUC=0.66)"
        },
        "w_bounce_from_low": {
            "type": "float", "default": 0.9, "min": 0.0, "max": 2.0,
            "desc": "bounce_from_low 权重 (AUC=0.65)"
        },
        "w_ret_20d": {
            "type": "float", "default": 0.9, "min": 0.0, "max": 2.0,
            "desc": "ret_20d_hist 权重 (AUC=0.66, 负向: 跌越多越真反转)"
        },
        "w_ret_10d": {
            "type": "float", "default": 0.9, "min": 0.0, "max": 2.0,
            "desc": "ret_10d_hist 权重 (AUC=0.65, 负向)"
        },
        "w_vol_z": {
            "type": "float", "default": 0.8, "min": 0.0, "max": 2.0,
            "desc": "vol_z_score 权重 (AUC=0.59)"
        },
        "w_close_strength": {
            "type": "float", "default": 0.5, "min": 0.0, "max": 2.0,
            "desc": "close_strength 权重 (AUC=0.54)"
        },
        "neg_penalty_scale": {
            "type": "float", "default": 0.5, "min": 0.0, "max": 1.5,
            "desc": "负信号减分系数 (V3 兼容, V5 已被 w_bear_alignment 取代)"
        },
    },
    "range_v11": {
        "k_value": {
            "type": "int", "default": 70, "min": 10, "max": 100,
            "desc": "Top-K IC 事件数 (越大覆盖越广)"
        },
        "alpha_value": {
            "type": "float", "default": 0.2, "min": 0.0, "max": 1.0,
            "desc": "IC^alpha 权重指数 (越大头部权重越集中)"
        },
        "min_n_value": {
            "type": "int", "default": 3, "min": 1, "max": 10,
            "desc": "最小事件数门槛 (越高越严格)"
        },
        "lambda_value": {
            "type": "float", "default": 0.5, "min": 0.0, "max": 2.0,
            "desc": "事件数 boost 系数 (越大偏好多事件共振)"
        },
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数"
        },
        "use_neg_penalty": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "负 IC 事件惩罚开关 (True=启用, 类似 vtype V3 neg_penalty)"
        },
        "neg_penalty_scale": {
            "type": "float", "default": 0.5, "min": 0.0, "max": 1.5,
            "desc": "负 IC 事件惩罚系数 (越大过滤越狠)"
        },
        # V2 新增: 启动型事件筛选 + 强势评分 + 自动进化
        "use_startup_filter": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "V2: 启用启动型事件筛选 (排除超卖反弹事件)"
        },
        "use_strong_scoring": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "V2: 启强势特征 z-score 评分混合"
        },
        "use_dynamic_weights": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "V2: 启用自动进化 (滚动 AUC 权重)"
        },
        "feedback_lookback_days": {
            "type": "int", "default": 60, "min": 30, "max": 180,
            "desc": "V2: 反馈滚动窗口天数"
        },
        "save_feedback_on_predict": {
            "type": "bool", "default": True, "min": 0, "max": 1,
            "desc": "V2: 预测时保存特征快照到 feedback_store"
        },
        "strong_mixing": {
            "type": "float", "default": 0.4, "min": 0.0, "max": 1.0,
            "desc": "V2: 强势评分混合系数 (0=纯事件, 1=纯强势, 0.5=平衡)"
        },
        # V2 强势特征权重 (可由 feedback_store 滚动 AUC 覆盖)
        "w_intraday_strength": {
            "type": "float", "default": 1.0, "min": 0.0, "max": 2.0,
            "desc": "V2: 当日强势权重 (AUC 最强)"
        },
        "w_close_strength": {
            "type": "float", "default": 0.9, "min": 0.0, "max": 2.0,
            "desc": "V2: 收盘强势权重"
        },
        "w_up_with_volume": {
            "type": "float", "default": 0.8, "min": 0.0, "max": 2.0,
            "desc": "V2: 放量上涨权重"
        },
        "w_bull_alignment": {
            "type": "float", "default": 0.7, "min": 0.0, "max": 2.0,
            "desc": "V2: 多头排列权重"
        },
        "w_ret_5d_pos": {
            "type": "float", "default": 0.6, "min": 0.0, "max": 2.0,
            "desc": "V2: 5日正动量权重"
        },
        "w_ma5_above_ma20": {
            "type": "float", "default": 0.5, "min": 0.0, "max": 2.0,
            "desc": "V2: 短期上穿中期权重"
        },
        "w_vol_z_pos": {
            "type": "float", "default": 0.4, "min": 0.0, "max": 2.0,
            "desc": "V2: 量能异动正向权重"
        },
    },
    "cross_mp": {
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数 (减少可聚焦头部)"
        },
        "score_threshold": {
            "type": "float", "default": 0.000001, "min": 0.0000001, "max": 0.01,
            "desc": "得分过滤阈值 (越高越严格, 过滤弱信号)"
        },
        "listing_window": {
            "type": "int", "default": 20, "min": 5, "max": 40,
            "desc": "上榜天数滑动窗口"
        },
    },
    "vanguard": {
        "bucket_b_size": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "Bucket B 选股数量"
        },
        "bucket_b_pool_size": {
            "type": "int", "default": 100, "min": 50, "max": 200,
            "desc": "Bucket B 候选池大小"
        },
        "w_b_predicted": {
            "type": "float", "default": 0.40, "min": 0.0, "max": 1.0,
            "desc": "预测 Hunter rank 权重 (主信号)"
        },
        "w_b_breadth": {
            "type": "float", "default": 0.20, "min": 0.0, "max": 1.0,
            "desc": "因子广度权重 (多因子共振)"
        },
        "w_b_leading": {
            "type": "float", "default": 0.20, "min": 0.0, "max": 1.0,
            "desc": "领先事件权重 (催化剂)"
        },
        "momentum_lookback_short": {
            "type": "int", "default": 3, "min": 2, "max": 5,
            "desc": "短期动量回看天数"
        },
        "momentum_lookback_long": {
            "type": "int", "default": 5, "min": 4, "max": 10,
            "desc": "中期动量回看天数"
        },
    },
    "reversal": {
        "rp_60d_max": {
            "type": "float", "default": -0.05, "min": -0.30, "max": 0.0,
            "desc": "60日跌幅过滤阈值 (越负越严格)"
        },
        "rp_5d_min": {
            "type": "float", "default": 0.0, "min": -0.05, "max": 0.05,
            "desc": "5日收益过滤阈值 (越高越严格)"
        },
        "close_vs_smx_min": {
            "type": "float", "default": -1.0, "min": -5.0, "max": 0.0,
            "desc": "close 相对 SMX 偏离阈值 (越接近0越严格)"
        },
        "smx_penalty_threshold": {
            "type": "float", "default": 0.3, "min": 0.1, "max": 1.0,
            "desc": "SMX 斜率惩罚起始阈值 (越小越严格)"
        },
        "smx_penalty_coef": {
            "type": "float", "default": 3.0, "min": 0.0, "max": 10.0,
            "desc": "SMX 斜率惩罚系数 (越大过滤越狠)"
        },
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数"
        },
    },
    "smart_gated": {
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数"
        },
        "warmup_days": {
            "type": "int", "default": 120, "min": 60, "max": 200,
            "desc": "市场特征预热天数"
        },
    },
    "v2": {
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数"
        },
        "mp_weight": {
            "type": "float", "default": 0.3, "min": 0.0, "max": 0.8,
            "desc": "多周期事件融合权重 (越大偏重MP事件)"
        },
        "hunter_strong_w": {
            "type": "float", "default": 0.50, "min": 0.20, "max": 0.80,
            "desc": "SP_HUNTER 在 strong 市场的权重"
        },
        "reversal_weak_w": {
            "type": "float", "default": 0.30, "min": 0.10, "max": 0.60,
            "desc": "SP_REVERSAL 在 weak 市场的权重"
        },
    },
    "v4": {
        "top_n": {
            "type": "int", "default": 20, "min": 10, "max": 30,
            "desc": "每日输出股票数 (修复: 原实现未限制, 输出全部评分)"
        },
        "false_signal_max": {
            "type": "int", "default": 2, "min": 0, "max": 5,
            "desc": "假信号事件最大数量 (越小越严格)"
        },
        "extreme_count_min": {
            "type": "int", "default": 1, "min": 1, "max": 3,
            "desc": "极强事件最小数量 (越大越严格)"
        },
        "rank_weight": {
            "type": "float", "default": 0.7, "min": 0.3, "max": 0.9,
            "desc": "Hunter rank 权重 (vs extreme_count 0.3)"
        },
    },
    "v8": {
        "top_n": {
            "type": "int", "default": 20, "min": 5, "max": 30,
            "desc": "每日输出股票数"
        },
        "smx_slope_filter": {
            "type": "float", "default": -0.5, "min": -2.0, "max": 0.0,
            "desc": "SMX斜率过滤阈值 (排除 smx_slope_5 < 此值的股票, 越接近0越严格)"
        },
        "factor_rank_w": {
            "type": "float", "default": 0.40, "min": 0.10, "max": 0.70,
            "desc": "因子排名权重"
        },
        "strong_event_w": {
            "type": "float", "default": 0.40, "min": 0.20, "max": 0.80,
            "desc": "强势事件权重"
        },
    },
    "v21": {
        "top_n": {
            "type": "int", "default": 20, "min": 5, "max": 30,
            "desc": "每日输出股票数"
        },
        "hunter_strong_w": {
            "type": "float", "default": 0.50, "min": 0.20, "max": 0.80,
            "desc": "SP_HUNTER 在 strong 市场的权重"
        },
        "reversal_weak_w": {
            "type": "float", "default": 0.30, "min": 0.10, "max": 0.60,
            "desc": "SP_REVERSAL 在 weak 市场的权重"
        },
        "citizen_neutral_w": {
            "type": "float", "default": 0.20, "min": 0.10, "max": 0.40,
            "desc": "SP_CITIZEN 在 neutral 市场的权重"
        },
    },
}


def get_default_params(species: str) -> Dict[str, Any]:
    """获取物种默认参数"""
    schema = SPECIES_PARAM_SCHEMA.get(species, {})
    return {name: s["default"] for name, s in schema.items()}


def validate_params(species: str, params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """验证参数是否在 schema 边界内

    Returns:
        (is_valid, error_messages)
    """
    schema = SPECIES_PARAM_SCHEMA.get(species)
    if schema is None:
        return False, [f"Unknown species: {species}"]

    errors = []
    for name, value in params.items():
        if name not in schema:
            errors.append(f"Unknown param: {name}")
            continue
        s = schema[name]
        if s["type"] == "int":
            if not isinstance(value, (int,)) or isinstance(value, bool):
                errors.append(f"{name} must be int, got {type(value).__name__}")
                continue
        elif s["type"] == "float":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{name} must be float, got {type(value).__name__}")
                continue
            value = float(value)
        if value < s["min"] or value > s["max"]:
            errors.append(f"{name}={value} out of range [{s['min']}, {s['max']}]")
    return (len(errors) == 0), errors


def clamp_params(species: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """将参数钳制到 schema 边界内"""
    schema = SPECIES_PARAM_SCHEMA.get(species, {})
    out = {}
    for name, value in params.items():
        if name not in schema:
            continue
        s = schema[name]
        if s["type"] == "int":
            v = int(round(float(value)))
        else:
            # 保留 4 位小数避免浮点精度问题 (如 0.034999999999999996)
            v = round(float(value), 4)
        v = max(s["min"], min(s["max"], v))
        out[name] = v
    return out


# ============== 存储接口 ==============

def _active_path(species: str) -> Path:
    return PARAM_ROOT / "active" / f"{species}.json"


def _history_dir() -> Path:
    return PARAM_ROOT / "history"


def _history_path(species: str, timestamp: str) -> Path:
    return _history_dir() / f"{species}_{timestamp}.json"


def load_active_params(species: str) -> Dict[str, Any]:
    """加载物种当前激活参数

    若无激活参数文件, 返回 schema 默认值
    """
    path = _active_path(species)
    if not path.exists():
        return get_default_params(species)
    try:
        data = json.loads(PathGuard.read_bytes(path).decode("utf-8"))
        params = data.get("params", {})
        # 合并默认值 (保证新增字段有默认值)
        defaults = get_default_params(species)
        merged = {**defaults, **params}
        # 钳制到边界 (防止外部篡改越界)
        merged = clamp_params(species, merged)
        return merged
    except Exception:
        return get_default_params(species)


def save_active_params(species: str, params: Dict[str, Any]) -> Path:
    """保存物种当前激活参数 (覆盖式)"""
    is_valid, errors = validate_params(species, params)
    if not is_valid:
        raise ValueError(f"Invalid params for {species}: {errors}")
    params = clamp_params(species, params)

    path = _active_path(species)
    payload = {
        "species": species,
        "params": params,
        "updated_at": datetime.now().isoformat(),
    }
    PathGuard.write_bytes(path, json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
    return path


def save_optimization_record(
    species: str,
    trigger: Dict[str, Any],
    old_params: Dict[str, Any],
    new_params: Dict[str, Any],
    rules_applied: List[Dict[str, Any]],
    verification: Optional[Dict[str, Any]] = None,
) -> Path:
    """保存一次优化记录到历史"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = _history_path(species, ts)
    record = {
        "species": species,
        "timestamp": ts,
        "trigger": trigger,
        "old_params": old_params,
        "new_params": new_params,
        "rules_applied": rules_applied,
        "verification": verification or {},
    }
    PathGuard.write_bytes(path, json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
    return path


def list_history(species: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    """列出历史优化记录 (按时间倒序)"""
    hdir = _history_dir()
    if not hdir.exists():
        return []
    files = sorted(hdir.glob("*.json"), reverse=True)
    records = []
    for f in files:
        if species and not f.name.startswith(f"{species}_"):
            continue
        try:
            data = json.loads(PathGuard.read_bytes(f).decode("utf-8"))
            records.append({
                "file": f.name,
                "species": data.get("species"),
                "timestamp": data.get("timestamp"),
                "trigger": data.get("trigger", {}),
                "rules_applied": data.get("rules_applied", []),
                "verification": data.get("verification", {}),
            })
            if len(records) >= limit:
                break
        except Exception:
            continue
    return records


def rollback_to_previous(species: str) -> Optional[Dict[str, Any]]:
    """回滚到上一次的参数 (撤销最近一次优化)

    Returns:
        回滚后的参数 dict, 若无历史可回滚则返回 None
    """
    history = list_history(species, limit=2)
    if len(history) < 1:
        return None
    # 取最近一条记录的 old_params
    latest_file = _history_dir() / history[0]["file"]
    data = json.loads(PathGuard.read_bytes(latest_file).decode("utf-8"))
    old_params = data.get("old_params")
    if not old_params:
        return None
    save_active_params(species, old_params)
    return old_params


def print_active_params(species: Optional[str] = None):
    """打印当前激活参数 (CLI 友好)"""
    species_list = [species] if species else list(SPECIES_PARAM_SCHEMA.keys())
    print(f"\n{'='*80}")
    print(f" 物种当前激活参数")
    print(f"{'='*80}")
    for sp in species_list:
        params = load_active_params(sp)
        schema = SPECIES_PARAM_SCHEMA.get(sp, {})
        print(f"\n  [{sp}]")
        print(f"  {'参数':<28} {'值':>10}   {'范围':<20}  说明")
        print(f"  {'-'*28} {'-'*10}   {'-'*20}  {'-'*40}")
        for name, value in params.items():
            s = schema.get(name, {})
            rng = f"[{s.get('min','?')}, {s.get('max','?')}]" if s else ""
            desc = s.get("desc", "")
            print(f"  {name:<28} {value:>10}   {rng:<20}  {desc}")


def print_history(species: Optional[str] = None, limit: int = 10):
    """打印优化历史 (CLI 友好)"""
    history = list_history(species, limit=limit)
    print(f"\n{'='*100}")
    print(f" 物种优化历史 ({len(history)} 条)")
    print(f"{'='*100}")
    if not history:
        print("  (无历史记录)")
        return
    for h in history:
        trig = h.get("trigger", {})
        rules = h.get("rules_applied", [])
        verif = h.get("verification", {})
        print(f"\n  [{h['timestamp']}] {h['species']}")
        print(f"    触发: window={trig.get('window','?')}, horizon={trig.get('horizon','?')}, "
              f"n={trig.get('n','?')}, mean_ret={trig.get('mean_ret','?'):.4f}, "
              f"win_rate={trig.get('win_rate','?'):.4f}, big_dn={trig.get('big_dn_rate','?'):.4f}")
        if rules:
            print(f"    规则 ({len(rules)} 条):")
            for r in rules:
                print(f"      - {r.get('rule','?')}: {r.get('field','?')} "
                      f"{r.get('old','?')}→{r.get('new','?')} ({r.get('reason','')})")
        if verif:
            print(f"    验证: new_mean_ret={verif.get('new_mean_ret','?'):.4f}, "
                  f"new_win_rate={verif.get('new_win_rate','?'):.4f}, "
                  f"improvement={verif.get('improvement','?'):.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="物种参数存储")
    parser.add_argument("action", choices=["show", "history", "reset"], help="操作")
    parser.add_argument("--species", type=str, default=None, help="物种名 (默认全部)")
    parser.add_argument("--limit", type=int, default=10, help="历史条数上限")
    args = parser.parse_args()

    if args.action == "show":
        print_active_params(args.species)
    elif args.action == "history":
        print_history(args.species, args.limit)
    elif args.action == "reset":
        if not args.species:
            print("  ✗ --species 必填")
            sys.exit(1)
        defaults = get_default_params(args.species)
        save_active_params(args.species, defaults)
        print(f"  ✓ {args.species} 已重置为默认参数: {defaults}")
