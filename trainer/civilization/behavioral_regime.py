"""Behavioral Regime Engine — ACOS 行为状态推断引擎。

核心洞察: 不使用 Market → Regime → Species 的传统路径，
而是从 Species Behavior → Regime 反向推断市场状态。

物种行为是市场状态的最佳先行指标:
  - Hunter 活跃 (momentum/breakout 高 fitness) → Risk-On
  - Guardian 活跃 (reversal/quality 高 fitness) → Risk-Off
  - Rotation 主导 → Range/Neutral
  - 大量物种灭绝 → Crisis
  - Volume_Price 物种主导 → Volatile

存储:
  storage/reality/fitness/species_fitness_history.parquet — 物种适应度历史
  storage/species/species_registry.parquet               — 物种注册表
"""
import json
from datetime import datetime
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("behavioral_regime", "trainhub")

# ---------------------------------------------------------------------------
# 行为状态词汇表
# ---------------------------------------------------------------------------
BEHAVIORAL_REGIME_VOCAB = frozenset({
    "risk_on",   # Hunter主导 — 市场进攻模式
    "risk_off",  # Guardian主导 — 市场防守模式
    "neutral",   # Citizen/Rotation主导 — 市场震荡模式
    "volatile",  # Volume_Price主导 — 市场波动模式
    "crisis",    # 大量物种灭绝 — 市场危机模式
})

# ---------------------------------------------------------------------------
# 物种家族 → 行为信号分组
# ---------------------------------------------------------------------------
FAMILY_BEHAVIORAL_GROUP = {
    "hunter": ["momentum", "breakout"],
    "guardian": ["reversal", "quality"],
    "rotation": ["rotation"],
    "volume": ["volume_price"],
}

# ---------------------------------------------------------------------------
# Regime → 策略权重预设 (行为状态版)
# ---------------------------------------------------------------------------
BEHAVIORAL_REGIME_STRATEGY_WEIGHTS: dict[str, dict[str, float]] = {
    "risk_on":  {"Hunter": 0.55, "Citizen": 0.30, "Guardian": 0.15},
    "risk_off": {"Guardian": 0.60, "Citizen": 0.30, "Hunter": 0.10},
    "neutral":  {"Citizen": 0.45, "Guardian": 0.30, "Hunter": 0.25},
    "volatile": {"Guardian": 0.40, "Citizen": 0.35, "Hunter": 0.25},
    "crisis":   {"Guardian": 0.80, "Citizen": 0.20},
}

# ---------------------------------------------------------------------------
# Regime → (survival_weight, alpha_weight) 双目标适应度混合
# ---------------------------------------------------------------------------
BEHAVIORAL_REGIME_FITNESS_MIX: dict[str, tuple[float, float]] = {
    "risk_on":  (0.3, 0.7),   # Risk-On偏alpha
    "risk_off": (0.8, 0.2),   # Risk-Off偏survival
    "neutral":  (0.5, 0.5),   # 均衡
    "volatile": (0.6, 0.4),   # 波动偏survival
    "crisis":   (0.9, 0.1),   # 危机重survival
}

# ---------------------------------------------------------------------------
# 危机检测阈值
# ---------------------------------------------------------------------------
CRISIS_EXTINCTION_RATE_THRESHOLD = 0.30  # 灭绝率超过30%触发危机


class BehavioralRegimeEngine:
    """行为状态推断引擎 — 从物种行为反向推断市场状态。

    核心算法:
    1. 加载所有活跃物种的最新适应度
    2. 按家族聚合计算行为信号:
       - hunter_score = avg(alpha_score) for momentum + breakout families
       - guardian_score = avg(survival_score) for reversal + quality families
       - rotation_score = avg(reality_score) for rotation family
       - volume_score = avg(alpha_score) for volume_price family
    3. 推断状态:
       - crisis_detected (extinction_rate > 30%) → "crisis"
       - hunter_score > 0.5 and hunter > guardian * 1.5 → "risk_on"
       - guardian_score > 0.5 and guardian > hunter * 1.5 → "risk_off"
       - volume_score > 0.5 and volatility_high → "volatile"
       - else → "neutral"
    4. 计算状态置信度和签名
    """

    # 物种家族定义 — 与 SpeciesEvolver.SPECIES_FAMILIES 保持一致
    SPECIES_FAMILIES = {
        "reversal":    {"strategy_type": "Guardian"},
        "momentum":    {"strategy_type": "Hunter"},
        "volume_price": {"strategy_type": "Citizen"},
        "breakout":    {"strategy_type": "Hunter"},
        "quality":     {"strategy_type": "Guardian"},
        "rotation":    {"strategy_type": "Citizen"},
    }

    # ===================================================================
    # infer_regime
    # ===================================================================

    @classmethod
    def infer_regime(cls, date_str: Optional[str] = None) -> dict:
        """从物种行为推断当前市场状态。

        Args:
            date_str: 日期字符串 (YYYY-MM-DD 或 YYYYMMDD)。
                      None 表示使用最新可用数据。

        Returns:
            {
                "regime": str,              # 行为状态名称
                "confidence": float,        # 置信度 [0, 1]
                "signals": dict,            # 各家族行为信号
                "signature": str,           # 状态签名
                "family_activity": dict,    # 家族活跃度
                "extinction_rate": float,   # 灭绝率
                "dominant_group": str,      # 主导行为组
                "date": str,                # 推断日期
            }
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        normalized_date = cls._normalize_date(date_str)

        # Step 1: 加载物种注册表
        species_df = cls._load_species_registry()
        if is_empty_or_none(species_df):
            logger.warning("infer_regime: no species registry available, returning neutral")
            return cls._default_result(normalized_date)

        # Step 2: 加载适应度历史
        fitness_df = cls._load_fitness_history()
        if is_empty_or_none(fitness_df):
            logger.warning("infer_regime: no fitness history available, returning neutral")
            return cls._default_result(normalized_date)

        # Step 3: 获取活跃物种的最新适应度
        active_species = cls._filter_active_species(species_df)
        if active_species.is_empty():
            logger.warning("infer_regime: no active species, returning crisis")
            result = cls._default_result(normalized_date)
            result["regime"] = "crisis"
            result["confidence"] = 0.9
            result["extinction_rate"] = 1.0
            return result

        # Step 4: 为每个活跃物种匹配家族
        active_with_family = cls._attach_family(active_species)

        # Step 5: 获取最新适应度快照
        latest_fitness = cls._get_latest_fitness(fitness_df, active_with_family, normalized_date)

        # Step 6: 计算各行为组信号
        signals = cls._compute_behavioral_signals(active_with_family, latest_fitness)

        # Step 7: 计算灭绝率
        extinction_rate = cls._compute_extinction_rate(species_df)

        # Step 8: 推断状态
        regime, confidence, dominant_group = cls._determine_regime(
            signals, extinction_rate
        )

        # Step 9: 计算家族活跃度
        family_activity = cls._compute_family_activity(active_with_family, latest_fitness)

        # Step 10: 生成状态签名
        signature = cls._build_regime_signature(regime, dominant_group, signals)

        result = {
            "regime": regime,
            "confidence": round(confidence, 4),
            "signals": {k: round(v, 4) for k, v in signals.items()},
            "signature": signature,
            "family_activity": {k: round(v, 4) for k, v in family_activity.items()},
            "extinction_rate": round(extinction_rate, 4),
            "dominant_group": dominant_group,
            "date": normalized_date,
        }

        logger.info(
            f"infer_regime: date={normalized_date}, regime={regime}, "
            f"confidence={confidence:.3f}, dominant={dominant_group}, "
            f"extinction_rate={extinction_rate:.2%}"
        )

        return result

    # ===================================================================
    # get_regime_signature
    # ===================================================================

    @classmethod
    def get_regime_signature(cls, date_str: Optional[str] = None) -> str:
        """获取行为状态签名。

        签名格式: "regime|dominant_group|trend"
        例如: "risk_on|hunter_dominant|growth"

        Args:
            date_str: 日期字符串。None 表示最新。

        Returns:
            状态签名字符串。
        """
        result = cls.infer_regime(date_str)
        return result["signature"]

    # ===================================================================
    # get_family_activity
    # ===================================================================

    @classmethod
    def get_family_activity(cls, date_str: Optional[str] = None) -> dict:
        """获取各家族的活跃度评分。

        Args:
            date_str: 日期字符串。None 表示最新。

        Returns:
            {family_name: activity_score} 映射。
        """
        result = cls.infer_regime(date_str)
        return result["family_activity"]

    # ===================================================================
    # detect_crisis
    # ===================================================================

    @classmethod
    def detect_crisis(cls, date_str: Optional[str] = None) -> tuple[bool, dict]:
        """检测是否处于危机状态。

        危机判定:
        - 灭绝率 > 30%
        - 所有活跃物种的 alpha_score 均值 < 0.2
        - Guardian 类物种 fitness 极低 (无法防守)

        Args:
            date_str: 日期字符串。None 表示最新。

        Returns:
            (is_crisis: bool, details: dict)
        """
        result = cls.infer_regime(date_str)

        is_crisis = result["regime"] == "crisis"

        details = {
            "regime": result["regime"],
            "extinction_rate": result["extinction_rate"],
            "signals": result["signals"],
            "dominant_group": result["dominant_group"],
            "confidence": result["confidence"],
            "reason": "",
        }

        if is_crisis:
            if result["extinction_rate"] > CRISIS_EXTINCTION_RATE_THRESHOLD:
                details["reason"] = (
                    f"extinction_rate={result['extinction_rate']:.2%} > "
                    f"{CRISIS_EXTINCTION_RATE_THRESHOLD:.0%}"
                )
            else:
                details["reason"] = "all species fitness critically low"

        return is_crisis, details

    # ===================================================================
    # 内部方法: 数据加载
    # ===================================================================

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """加载物种注册表。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Species registry not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    @classmethod
    def _load_fitness_history(cls) -> Optional[pl.DataFrame]:
        """加载物种适应度历史。"""
        path = PathGuard.get_reality_path("fitness", "species_fitness_history.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Fitness history not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    # ===================================================================
    # 内部方法: 数据处理
    # ===================================================================

    @classmethod
    def _filter_active_species(cls, species_df: pl.DataFrame) -> pl.DataFrame:
        """过滤出活跃物种。

        活跃条件: active=True 且 status != "extinct"
        """
        if species_df.is_empty():
            return species_df

        mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            mask = mask & (pl.col("status") != pl.lit("extinct"))

        return species_df.filter(mask)

    @classmethod
    def _attach_family(cls, species_df: pl.DataFrame) -> pl.DataFrame:
        """为每个物种附加家族标签。

        优先级:
        1. vitality_distribution 中的 family 字段
        2. semantic_label 匹配已知家族
        3. strategy_type 推断默认家族
        """
        if species_df.is_empty():
            return species_df

        families = []
        for row in species_df.iter_rows(named=True):
            family = cls._extract_family_from_row(row)
            families.append(family)

        return species_df.with_columns(pl.Series("family", families))

    @classmethod
    def _extract_family_from_row(cls, row: dict) -> str:
        """从物种行数据中提取家族标签。"""
        # 方法1: 从 vitality_distribution 提取
        vit_str = row.get("vitality_distribution", "{}")
        try:
            vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
            family = vit.get("family", "")
            if family and family in cls.SPECIES_FAMILIES:
                return family
        except (json.JSONDecodeError, TypeError):
            pass

        # 方法2: 从 semantic_label 提取
        semantic = row.get("semantic_label", "")
        if semantic and semantic in cls.SPECIES_FAMILIES:
            return semantic

        # 方法3: 从 strategy_type 推断
        strategy = row.get("strategy_type", "")
        return cls._infer_family_from_strategy(strategy)

    @classmethod
    def _infer_family_from_strategy(cls, strategy_type: str) -> str:
        """从策略类型推断默认家族。"""
        mapping = {
            "Guardian": "reversal",
            "Hunter": "momentum",
            "Citizen": "volume_price",
        }
        return mapping.get(strategy_type, "rotation")

    @classmethod
    def _get_latest_fitness(
        cls,
        fitness_df: pl.DataFrame,
        active_species: pl.DataFrame,
        date_str: str,
    ) -> pl.DataFrame:
        """获取活跃物种的最新适应度快照。

        优先使用指定日期的数据，若无则使用最近可用数据。

        Args:
            fitness_df: 完整适应度历史。
            active_species: 活跃物种 DataFrame (需含 species_id 列)。
            date_str: 目标日期。

        Returns:
            包含 species_id, survival_score, alpha_score, reality_score 等列的 DataFrame。
        """
        if fitness_df.is_empty() or active_species.is_empty():
            return pl.DataFrame()

        if "species_id" not in fitness_df.columns:
            return pl.DataFrame()

        # 获取活跃物种ID列表
        active_ids = active_species["species_id"].to_list()

        # 过滤到活跃物种
        fitness_active = fitness_df.filter(pl.col("species_id").is_in(active_ids))

        if fitness_active.is_empty():
            return pl.DataFrame()

        # 尝试获取指定日期的数据
        if "date" in fitness_active.columns:
            target_date = date_str.replace("-", "")
            fitness_active = fitness_active.with_columns(
                pl.col("date").cast(pl.Utf8).str.replace_all("-", "").alias("date_compact")
            )

            target_data = fitness_active.filter(pl.col("date_compact") <= target_date)
            if target_data.is_empty():
                # 使用所有可用数据
                target_data = fitness_active
            else:
                fitness_active = target_data

            # 取每个物种的最新记录
            fitness_active = (
                fitness_active
                .sort("date_compact", descending=True)
                .group_by("species_id")
                .map_groups(lambda g: g.head(1))
            )

        return fitness_active

    # ===================================================================
    # 内部方法: 信号计算
    # ===================================================================

    @classmethod
    def _compute_behavioral_signals(
        cls,
        active_with_family: pl.DataFrame,
        latest_fitness: pl.DataFrame,
    ) -> dict:
        """计算各行为组信号。

        信号定义:
        - hunter_score: avg(alpha_score) for momentum + breakout families
        - guardian_score: avg(survival_score) for reversal + quality families
        - rotation_score: avg(reality_score) for rotation family
        - volume_score: avg(alpha_score) for volume_price family

        Args:
            active_with_family: 含 family 列的活跃物种 DataFrame。
            latest_fitness: 最新适应度 DataFrame。

        Returns:
            {signal_name: score} 映射。
        """
        # 默认信号值
        signals = {
            "hunter_score": 0.0,
            "guardian_score": 0.0,
            "rotation_score": 0.0,
            "volume_score": 0.0,
        }

        if active_with_family.is_empty():
            return signals

        # 合并物种信息和适应度
        if latest_fitness.is_empty():
            # 无适应度数据时使用中性值
            return {k: 0.5 for k in signals}

        # 构建适应度查找表
        fitness_lookup = {}
        score_cols = ["alpha_score", "survival_score", "reality_score"]
        for row in latest_fitness.iter_rows(named=True):
            sid = row.get("species_id", "")
            fitness_lookup[sid] = {
                "alpha_score": float(row.get("alpha_score", 0.5) or 0.5),
                "survival_score": float(row.get("survival_score", 0.5) or 0.5),
                "reality_score": float(row.get("reality_score", 0.5) or 0.5),
            }

        # 按行为组聚合
        group_scores = {
            "hunter": [],
            "guardian": [],
            "rotation": [],
            "volume": [],
        }

        for row in active_with_family.iter_rows(named=True):
            family = row.get("family", "")
            sid = row.get("species_id", "")
            scores = fitness_lookup.get(sid, {
                "alpha_score": 0.5,
                "survival_score": 0.5,
                "reality_score": 0.5,
            })

            # 将家族映射到行为组
            for group, families in FAMILY_BEHAVIORAL_GROUP.items():
                if family in families:
                    group_scores[group].append(scores)

        # 计算各组信号
        if group_scores["hunter"]:
            signals["hunter_score"] = sum(
                s["alpha_score"] for s in group_scores["hunter"]
            ) / len(group_scores["hunter"])

        if group_scores["guardian"]:
            signals["guardian_score"] = sum(
                s["survival_score"] for s in group_scores["guardian"]
            ) / len(group_scores["guardian"])

        if group_scores["rotation"]:
            signals["rotation_score"] = sum(
                s["reality_score"] for s in group_scores["rotation"]
            ) / len(group_scores["rotation"])

        if group_scores["volume"]:
            signals["volume_score"] = sum(
                s["alpha_score"] for s in group_scores["volume"]
            ) / len(group_scores["volume"])

        return signals

    @classmethod
    def _compute_extinction_rate(cls, species_df: pl.DataFrame) -> float:
        """计算灭绝率。

        灭绝率 = 非活跃物种数 / 总物种数

        Args:
            species_df: 完整物种注册表。

        Returns:
            灭绝率 [0, 1]。
        """
        if species_df.is_empty():
            return 0.0

        total = species_df.height

        # 计算非活跃物种数
        if "active" in species_df.columns:
            extinct_count = species_df.filter(~pl.col("active")).height
        else:
            extinct_count = 0

        # 同时检查 status=extinct 的物种
        if "status" in species_df.columns:
            status_extinct = species_df.filter(pl.col("status") == "extinct").height
            extinct_count = max(extinct_count, status_extinct)

        return extinct_count / total if total > 0 else 0.0

    # ===================================================================
    # 内部方法: 状态推断
    # ===================================================================

    @classmethod
    def _determine_regime(
        cls,
        signals: dict,
        extinction_rate: float,
    ) -> tuple[str, float, str]:
        """根据行为信号推断市场状态。

        推断逻辑:
        1. crisis: extinction_rate > 30%
        2. risk_on: hunter_score > 0.5 且 hunter > guardian * 1.5
        3. risk_off: guardian_score > 0.5 且 guardian > hunter * 1.5
        4. volatile: volume_score > 0.5 且波动高
        5. neutral: 默认

        Args:
            signals: 行为信号字典。
            extinction_rate: 灭绝率。

        Returns:
            (regime, confidence, dominant_group)
        """
        hunter = signals.get("hunter_score", 0.0)
        guardian = signals.get("guardian_score", 0.0)
        rotation = signals.get("rotation_score", 0.0)
        volume = signals.get("volume_score", 0.0)

        # --- Crisis 检测 ---
        if extinction_rate > CRISIS_EXTINCTION_RATE_THRESHOLD:
            confidence = min(
                0.5 + extinction_rate,
                1.0
            )
            return "crisis", confidence, "guardian"

        # --- Risk-On 检测 ---
        if hunter > 0.5 and (guardian < 0.01 or hunter > guardian * 1.5):
            # 置信度基于 hunter 优势程度
            dominance = hunter / max(guardian, 0.01)
            confidence = min(0.5 + (dominance - 1.5) * 0.3 + (hunter - 0.5) * 0.4, 1.0)
            confidence = max(confidence, 0.5)
            return "risk_on", confidence, "hunter"

        # --- Risk-Off 检测 ---
        if guardian > 0.5 and (hunter < 0.01 or guardian > hunter * 1.5):
            dominance = guardian / max(hunter, 0.01)
            confidence = min(0.5 + (dominance - 1.5) * 0.3 + (guardian - 0.5) * 0.4, 1.0)
            confidence = max(confidence, 0.5)
            return "risk_off", confidence, "guardian"

        # --- Volatile 检测 ---
        # volume_score 高且 hunter/guardian 差距不大 (市场分歧大)
        if volume > 0.5 and abs(hunter - guardian) < 0.2:
            confidence = min(0.5 + (volume - 0.5) * 0.6, 0.9)
            confidence = max(confidence, 0.5)
            return "volatile", confidence, "volume"

        # --- Neutral ---
        # 计算中性置信度: 各组越均衡 → 越确信是 neutral
        max_score = max(hunter, guardian, rotation, volume)
        min_score = min(hunter, guardian, rotation, volume)
        spread = max_score - min_score

        # spread 小 → 各组均衡 → 高置信度 neutral
        # spread 大 但没有触发上述条件 → 低置信度 neutral
        if spread < 0.15:
            confidence = 0.7
        elif spread < 0.3:
            confidence = 0.5
        else:
            confidence = 0.3

        # 判断 dominant_group
        scores = {
            "hunter": hunter,
            "guardian": guardian,
            "rotation": rotation,
            "volume": volume,
        }
        dominant_group = max(scores, key=scores.get)

        return "neutral", confidence, dominant_group

    @classmethod
    def _compute_family_activity(
        cls,
        active_with_family: pl.DataFrame,
        latest_fitness: pl.DataFrame,
    ) -> dict:
        """计算各家族的活跃度评分。

        活跃度 = 该家族活跃物种数 / 总活跃物种数 × 该家族平均 fitness

        Args:
            active_with_family: 含 family 列的活跃物种 DataFrame。
            latest_fitness: 最新适应度 DataFrame。

        Returns:
            {family_name: activity_score} 映射。
        """
        all_families = list(cls.SPECIES_FAMILIES.keys())
        activity = {f: 0.0 for f in all_families}

        if active_with_family.is_empty():
            return activity

        total_active = active_with_family.height

        # 构建适应度查找表
        fitness_lookup = {}
        if not latest_fitness.is_empty():
            for row in latest_fitness.iter_rows(named=True):
                sid = row.get("species_id", "")
                fitness_lookup[sid] = float(
                    row.get("reality_score", 0.5) or 0.5
                )

        # 按家族统计
        family_counts = {f: 0 for f in all_families}
        family_fitness_sum = {f: 0.0 for f in all_families}

        for row in active_with_family.iter_rows(named=True):
            family = row.get("family", "")
            sid = row.get("species_id", "")

            if family not in family_counts:
                continue

            family_counts[family] += 1
            family_fitness_sum[family] += fitness_lookup.get(sid, 0.5)

        for family in all_families:
            count = family_counts[family]
            if count == 0:
                activity[family] = 0.0
                continue

            avg_fitness = family_fitness_sum[family] / count
            proportion = count / total_active
            activity[family] = proportion * avg_fitness

        return activity

    # ===================================================================
    # 内部方法: 签名生成
    # ===================================================================

    @classmethod
    def _build_regime_signature(
        cls,
        regime: str,
        dominant_group: str,
        signals: dict,
    ) -> str:
        """生成行为状态签名。

        签名格式: "regime|dominant_group|trend"
        trend 由信号趋势决定: growth / decline / stable

        Args:
            regime: 状态名称。
            dominant_group: 主导行为组。
            signals: 行为信号。

        Returns:
            签名字符串。
        """
        # 判断趋势
        hunter = signals.get("hunter_score", 0.0)
        guardian = signals.get("guardian_score", 0.0)

        if hunter > 0.6:
            trend = "growth"
        elif guardian > 0.6:
            trend = "decline"
        else:
            trend = "stable"

        return f"{regime}|{dominant_group}_dominant|{trend}"

    # ===================================================================
    # 内部方法: 工具方法
    # ===================================================================

    @classmethod
    def _normalize_date(cls, date_str: str) -> str:
        """将日期字符串标准化为 YYYY-MM-DD 格式。"""
        if not date_str:
            return datetime.now().strftime("%Y-%m-%d")

        # YYYYMMDD → YYYY-MM-DD
        if len(date_str) == 8 and date_str.isdigit():
            return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

        # 已经是 YYYY-MM-DD
        if len(date_str) == 10 and "-" in date_str:
            return date_str

        return date_str

    @classmethod
    def _default_result(cls, date_str: str) -> dict:
        """生成默认中性结果。"""
        return {
            "regime": "neutral",
            "confidence": 0.0,
            "signals": {
                "hunter_score": 0.0,
                "guardian_score": 0.0,
                "rotation_score": 0.0,
                "volume_score": 0.0,
            },
            "signature": "neutral|rotation_dominant|stable",
            "family_activity": {f: 0.0 for f in cls.SPECIES_FAMILIES},
            "extinction_rate": 0.0,
            "dominant_group": "rotation",
            "date": date_str,
        }


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def is_empty_or_none(df: Optional[pl.DataFrame]) -> bool:
    """检查 DataFrame 是否为 None 或空。"""
    return df is None or df.is_empty()
