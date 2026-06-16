"""Species Evolver — ACOS 2.1 物种进化器。

ACOS 2.1 规范: Slice粗发现 → Replay真正发现 → Reality验证 → Guidance补生态位

物种发现方式:
  - Replay 是真正的 Discovery（物种在 Replay 中诞生）
  - Slice 提供粗发现（Bootstrap 阶段的初始物种）
  - Reality 验证物种是否合格（淘汰不合格）
  - Guidance 补充生态位（定向进化填补空缺）

统一进化门控 (UEG):
  所有物种诞生必须通过 UnifiedEvolutionGate:
  - Pipeline B (engineered): Genome → pseudo-Embryo → UEG 评估 → birth
  - Pipeline A (discovery):  Embryo → UEG 评估 → birth
  统一评价: fitness = α*SV + β*PV + γ*Reality + δ*Novelty

存储:
  storage/species/species_registry.parquet  — 物种注册表
  storage/genome/genome_registry.parquet    — 基因组注册表
  storage/civilization/species_evolution_log.parquet — 进化日志
"""
import json
from datetime import datetime
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.civilization.guidance import GuidanceEngine

logger = Logger.get_logger("species_evolver", "trainhub")


class SpeciesEvolver:
    """物种进化器 — 发现、验证、淘汰、替代

    ACOS物种进化循环:
    1. Discovery: 从genome_registry发现新的因子组合
    2. Validation: 在历史数据上验证新物种的表现
    3. Extinction: 淘汰持续表现差的物种
    4. Replacement: 用新物种替代已灭绝的物种
    """

    EXTINCTION_THRESHOLD = 0.3      # 适应度低于此值进入濒危
    EXTINCTION_GRACE_PERIOD = 20    # 连续濒危N天后灭绝
    PROBATION_PERIOD = 10           # 新物种试用期N天
    MIN_ACTIVE_SPECIES = 3          # 最少活跃物种数
    MAX_ACTIVE_SPECIES = 24         # 最多活跃物种数（受family target控制）

    # 生态容量: 每个家族的目标数量
    FAMILY_TARGET = {
        "reversal": 4,
        "momentum": 4,
        "breakout": 4,
        "rotation": 4,
        "volume_price": 4,
        "quality": 4,
    }

    # 繁殖概率阈值: birth_prob > 此值才允许诞生
    BIRTH_PROB_THRESHOLD = 0.1

    # 物种家族定义 — 每个家族有独特的因子组合策略
    SPECIES_FAMILIES = {
        "reversal": {
            "name": "反转猎手",
            "description": "超跌反弹、底部放量、恐慌逆转",
            "strategy_type": "Guardian",
            "factor_pattern": ["bb", "lb", "vol", "mavol5", "adtm", "mdi"],
            "weight_template": {"bb": -1.5, "lb": -1.3, "vol": 1.5, "mavol5": 1.3, "adtm": 1.2, "mdi": 1.3},
        },
        "momentum": {
            "name": "动量猎手",
            "description": "强势突破、趋势加速、动量持续",
            "strategy_type": "Hunter",
            "factor_pattern": ["ub", "bb", "dif", "macd", "rsi1", "k", "j", "cci"],
            "weight_template": {"ub": 1.5, "bb": 1.5, "dif": 1.3, "macd": 1.5, "rsi1": 1.2, "k": 1.3, "j": 1.5, "cci": 1.3},
        },
        "volume_price": {
            "name": "量价共振",
            "description": "成交量放大、资金流入、量价配合",
            "strategy_type": "Citizen",
            "factor_pattern": ["vol", "mavol5", "mavol35", "dif", "macd", "qd", "sd", "zd"],
            "weight_template": {"vol": 1.5, "mavol5": 1.4, "mavol35": 1.2, "dif": 1.2, "macd": 1.2, "qd": 1.5, "sd": 1.3, "zd": 1.3},
        },
        "breakout": {
            "name": "突破先锋",
            "description": "布林突破、波动率扩张、趋势启动",
            "strategy_type": "Hunter",
            "factor_pattern": ["band_width", "ub", "bb", "pdi", "adx", "cci", "j"],
            "weight_template": {"band_width": 1.5, "ub": 1.4, "bb": 1.3, "pdi": 1.3, "adx": 1.2, "cci": 1.2, "j": 1.4},
        },
        "quality": {
            "name": "质量守护",
            "description": "低波动、稳定趋势、防御性配置",
            "strategy_type": "Guardian",
            "factor_pattern": ["lb", "band_width", "vol", "mavol35", "adx", "d", "rsi2"],
            "weight_template": {"lb": -1.2, "band_width": -1.0, "vol": 1.0, "mavol35": 1.2, "adx": 1.0, "d": 1.0, "rsi2": 1.0},
        },
        "rotation": {
            "name": "轮动追踪",
            "description": "板块轮动、风格切换、资金迁移",
            "strategy_type": "Citizen",
            "factor_pattern": ["vol", "mavol5", "mavol35", "dif", "dea", "qd", "sd", "cci", "adx"],
            "weight_template": {"vol": 1.3, "mavol5": 1.4, "mavol35": 1.3, "dif": 1.2, "dea": 1.1, "qd": 1.5, "sd": 1.3, "cci": 1.2, "adx": 1.1},
        },
    }

    # 濒危追踪缓存: {species_id: {"start_date": str, "consecutive_days": int}}
    _endangered_tracker: dict = {}

    # ===================================================================
    # check_evolution
    # ===================================================================

    @classmethod
    def check_evolution(cls, current_date: str) -> dict:
        """检查是否需要进化（物种淘汰或新物种诞生）

        Returns:
            {
                "action": "none" | "extinction" | "birth" | "both",
                "extinct_species": [species_id, ...],
                "new_species": [{species_id, strategy_type, family, ...}, ...],
                "reason": str,
            }
        """
        extinct_species = cls.evaluate_extinction(current_date)
        new_species = []

        if extinct_species:
            new_species = cls.discover_new_species(extinct_species)
            for ns in new_species:
                cls.birth_species(ns)

            for sid in extinct_species:
                cls.mark_extinct(sid)

        # 即使没有灭绝，也检查是否可以补充新物种（发现新家族）
        # 只要活跃物种数 < MAX_ACTIVE_SPECIES 且有缺失家族，就尝试发现
        if not new_species:
            active_count = cls._count_active_species()
            if active_count < cls.MAX_ACTIVE_SPECIES:
                new_species = cls.discover_new_species()
                for ns in new_species:
                    cls.birth_species(ns)

        # 检查试用期物种是否可以转正
        cls._check_probation_promotions(current_date)

        # Reality驱动的定向进化检查
        # 如果某Regime下所有物种reality_score < 0.4，触发定向进化
        try:
            from trainer.reality.reality_engine import RealityEngine
            reality_trigger = RealityEngine.check_reality_driven_evolution(current_date)
            if reality_trigger.get("should_evolve", False):
                weak_species = reality_trigger.get("weak_species", [])
                missing_caps = reality_trigger.get("missing_capabilities", [])

                # 淘汰弱物种
                for sid in weak_species:
                    if sid not in extinct_species:
                        cls.mark_extinct(sid)
                        extinct_species.append(sid)

                # 定向诞生新物种（补缺失的能力）
                if missing_caps:
                    targeted_species = cls._discover_targeted_species(missing_caps)
                    for ns in targeted_species:
                        cls.birth_species(ns)
                        new_species.append(ns)

                logger.info(
                    f"Reality-driven evolution: extinct={weak_species}, "
                    f"targeted_birth={missing_caps}"
                )
        except Exception as e:
            logger.debug(f"Reality-driven evolution check skipped: {e}")

        # 确定动作类型
        has_extinction = len(extinct_species) > 0
        has_birth = len(new_species) > 0

        if has_extinction and has_birth:
            action = "both"
        elif has_extinction:
            action = "extinction"
        elif has_birth:
            action = "birth"
        else:
            action = "none"

        # 记录进化日志
        if action != "none":
            cls._log_evolution(current_date, action, extinct_species, new_species)

        reason_parts = []
        if extinct_species:
            reason_parts.append(f"extinct: {extinct_species}")
        if new_species:
            reason_parts.append(f"born: {[ns['species_id'] for ns in new_species]}")
        reason = "; ".join(reason_parts) if reason_parts else "no evolution needed"

        logger.info(
            f"check_evolution date={current_date}: action={action}, "
            f"extinct={len(extinct_species)}, born={len(new_species)}, reason={reason}"
        )

        return {
            "action": action,
            "extinct_species": extinct_species,
            "new_species": new_species,
            "reason": reason,
        }

    # ===================================================================
    # evaluate_extinction
    # ===================================================================

    @classmethod
    def evaluate_extinction(cls, current_date: str) -> list:
        """评估哪些物种应该被淘汰

        基于Guidance适应度，连续N天低于阈值的物种标记为灭绝。
        不会淘汰到低于MIN_ACTIVE_SPECIES。

        Returns:
            [species_id, ...] 需要淘汰的物种列表
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty() or "species_id" not in species_df.columns:
            return []

        # 只评估活跃物种（active=True 且 status 不是 extinct）
        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))

        active_species = species_df.filter(active_mask)
        if active_species.is_empty():
            return []

        # 加载预测日志计算适应度
        pred_log = cls._load_prediction_log()
        if pred_log.is_empty():
            return []

        # 过滤到当前日期之前的数据
        past_log = pred_log.filter(pl.col("date") < pl.lit(current_date))

        extinct_candidates = []

        for row in active_species.iter_rows(named=True):
            species_id = row["species_id"]
            status = row.get("status", "active")

            # 试用期物种不参与淘汰
            if status == "probation":
                continue

            # 计算该物种的适应度
            fitness = cls._compute_species_fitness(species_id, past_log)

            # 更新濒危追踪
            if fitness < cls.EXTINCTION_THRESHOLD:
                if species_id not in cls._endangered_tracker:
                    cls._endangered_tracker[species_id] = {
                        "start_date": current_date,
                        "consecutive_days": 1,
                    }
                else:
                    cls._endangered_tracker[species_id]["consecutive_days"] += 1
            else:
                # 适应度恢复，清除濒危状态
                if species_id in cls._endangered_tracker:
                    del cls._endangered_tracker[species_id]

            # 检查是否达到灭绝条件
            tracker = cls._endangered_tracker.get(species_id)
            if tracker and tracker["consecutive_days"] >= cls.EXTINCTION_GRACE_PERIOD:
                extinct_candidates.append(species_id)

        # 确保不会淘汰到低于MIN_ACTIVE_SPECIES
        n_active = active_species.height
        max_extinct = n_active - cls.MIN_ACTIVE_SPECIES
        if max_extinct <= 0:
            if extinct_candidates:
                logger.warning(
                    f"Cannot extinct {extinct_candidates}: would drop below "
                    f"MIN_ACTIVE_SPECIES={cls.MIN_ACTIVE_SPECIES}"
                )
            return []

        if len(extinct_candidates) > max_extinct:
            # 优先淘汰适应度最低的
            extinct_candidates = cls._rank_by_fitness(extinct_candidates, past_log)
            extinct_candidates = extinct_candidates[:max_extinct]

        return extinct_candidates

    # ===================================================================
    # discover_new_species
    # ===================================================================

    # 物种间最小因子权重差异度 — 低于此值视为同质物种，不允许诞生
    MIN_WEIGHT_DIVERGENCE = 0.05

    @classmethod
    def _mutate_weight_template(cls, weight_template: dict, family_key: str) -> dict:
        """对权重模板施加随机变异，确保同族物种有差异化。

        变异策略:
          1. 每个因子权重 ±15%~30% 随机扰动
          2. 随机选1-2个因子做大幅偏移（±40%~60%），创造物种个性
          3. 随机选1个因子做符号翻转（概率10%），产生策略变体

        Args:
            weight_template: 家族原始权重模板
            family_key: 家族名称

        Returns:
            变异后的权重字典
        """
        import random

        weights = dict(weight_template)

        # 第1层: 全因子小幅随机扰动 ±15%~30%
        for factor in weights:
            perturbation = random.uniform(0.70, 1.30)
            weights[factor] = round(weights[factor] * perturbation, 2)

        # 第2层: 随机选1-2个因子做大幅偏移，创造个性
        factors = list(weights.keys())
        n_big = random.randint(1, min(2, len(factors)))
        big_factors = random.sample(factors, n_big)
        for factor in big_factors:
            shift = random.uniform(0.40, 1.60)
            weights[factor] = round(weights[factor] * shift, 2)

        # 第3层: 小概率符号翻转（10%），产生策略变体
        if random.random() < 0.10:
            flip_factor = random.choice(factors)
            weights[flip_factor] = -weights[flip_factor]

        # 确保与已有同族物种差异足够大
        attempts = 0
        while attempts < 5 and not cls._is_sufficiently_divergent(weights, family_key):
            # 增加扰动幅度再试
            for factor in weights:
                perturbation = random.uniform(0.60, 1.40)
                weights[factor] = round(weights[factor] * perturbation, 2)
            attempts += 1

        return weights

    @classmethod
    def _is_sufficiently_divergent(cls, new_weights: dict, family_key: str) -> bool:
        """检查新物种与同族已有物种的因子权重差异是否足够大。

        两层检查:
        1. 完全相同检查: 因子权重完全一致 → 直接拒绝（同一物种）
        2. 相似度检查: 余弦相似度 > (1 - MIN_WEIGHT_DIVERGENCE) → 拒绝（同质物种）
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return True

        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))
        active = species_df.filter(active_mask)
        if active.is_empty():
            return True

        # 获取同族物种的权重
        for row in active.iter_rows(named=True):
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                row_family = vit.get("family", "")
                if row_family != family_key:
                    continue
                existing_weights = vit.get("factor_weights", {})
                if not existing_weights:
                    continue

                # 第1层: 完全相同检查 — 因子权重完全一致则拒绝
                if cls._weights_identical(new_weights, existing_weights):
                    logger.warning(
                        f"_is_sufficiently_divergent: REJECTED — identical weights to "
                        f"existing species {row['species_id']}"
                    )
                    return False

                # 第2层: 余弦相似度检查
                similarity = cls._cosine_similarity(new_weights, existing_weights)
                if similarity > (1.0 - cls.MIN_WEIGHT_DIVERGENCE):
                    logger.warning(
                        f"_is_sufficiently_divergent: REJECTED — similarity={similarity:.4f} "
                        f"too close to existing species {row['species_id']}"
                    )
                    return False
            except (json.JSONDecodeError, TypeError):
                continue

        return True

    @staticmethod
    def _weights_identical(w1: dict, w2: dict) -> bool:
        """检查两个权重字典是否完全相同（相同的key和相同的value）。"""
        if set(w1.keys()) != set(w2.keys()):
            return False
        return all(abs(w1.get(k, 0) - w2.get(k, 0)) < 1e-9 for k in w1)

    @staticmethod
    def _cosine_similarity(w1: dict, w2: dict) -> float:
        """计算两个权重字典的余弦相似度"""
        import math
        all_keys = set(w1.keys()) | set(w2.keys())
        if not all_keys:
            return 1.0
        dot = sum(w1.get(k, 0) * w2.get(k, 0) for k in all_keys)
        norm1 = math.sqrt(sum(v ** 2 for v in w1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in w2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    @classmethod
    def discover_new_species(cls, extinct_species: list = None) -> list:
        """从genome_registry发现新的物种候选 — 生态容量控制版。

        ACOS 2.1: 结合 Behavioral Regime 亲和度，让物种发现适配当前市场环境。
        - 繁殖概率 = fitness × exp(-population/target) × regime_affinity
        - regime_affinity: 当前regime下该家族策略的亲和度加成
          - risk_on: momentum/breakout (Hunter) ×1.5
          - risk_off: reversal/quality (Guardian) ×1.5
          - crisis: reversal/quality (Guardian) ×2.0
          - neutral/volatile: 无加成

        Returns:
            [{species_id, species_name, strategy_type, family,
              factor_weights, semantic_label, semantic_description}, ...]
        """
        import math

        # ACOS 2.1: 获取当前 Behavioral Regime
        regime_affinity = cls._get_regime_affinity()

        # 获取每个家族的当前种群数量
        population = cls.get_family_population()

        # 计算每个家族的繁殖概率: fitness × exp(-population/target) × regime_affinity
        family_birth_probs = {}
        for family_key in cls.SPECIES_FAMILIES:
            target = cls.FAMILY_TARGET.get(family_key, 4)
            current_pop = population.get(family_key, 0)
            base_fitness = 0.5
            affinity = regime_affinity.get(family_key, 1.0)
            birth_prob = base_fitness * math.exp(-current_pop / target) * affinity
            family_birth_probs[family_key] = birth_prob

        # 如果有灭绝物种，对应的家族繁殖概率提升（用更高fitness）
        if extinct_species:
            extinct_families = cls._get_species_families(extinct_species)
            for family_key in extinct_families:
                if family_key in family_birth_probs:
                    # 灭绝后该家族需要补充，fitness提升到0.8
                    target = cls.FAMILY_TARGET.get(family_key, 4)
                    current_pop = population.get(family_key, 0)
                    family_birth_probs[family_key] = 0.8 * math.exp(-current_pop / target)

        # 过滤: 只保留birth_prob > 阈值的家族
        candidate_families = [
            (f, p) for f, p in family_birth_probs.items()
            if p > cls.BIRTH_PROB_THRESHOLD
        ]

        # 按繁殖概率降序排序，优先选择under-populated的家族
        candidate_families.sort(key=lambda x: x[1], reverse=True)

        if not candidate_families:
            logger.info(
                "discover_new_species: no families with birth_prob > "
                f"{cls.BIRTH_PROB_THRESHOLD}, population={population}"
            )
            return []

        # 检查是否有空位
        n_active = cls._count_active_species()
        if n_active >= cls.MAX_ACTIVE_SPECIES:
            logger.info("discover_new_species: no slots for new species (at MAX)")
            return []

        # ACOS 2.1: 每次最多诞生1个新物种
        n_to_birth = 1

        # 加载genome_registry寻找高fitness基因组
        genome_df = cls._load_genome_registry()

        # 选择繁殖概率最高的家族
        chosen_family = candidate_families[0][0]
        family = cls.SPECIES_FAMILIES[chosen_family]
        factor_pattern = family["factor_pattern"]
        weight_template = family["weight_template"]

        # 从genome_registry中找匹配因子模式的基因组
        matched_genomes = cls._find_matching_genomes(genome_df, factor_pattern)

        # 构建因子权重：基础模板 + 随机变异（确保同族物种差异化）
        factor_weights = cls._mutate_weight_template(weight_template, chosen_family)
        genome_ids = []

        if not matched_genomes.is_empty():
            # 取fitness最高的基因组来微调权重
            top_genomes = matched_genomes.sort("fitness_score", descending=True).head(3)
            for grow in top_genomes.iter_rows(named=True):
                genome_ids.append(grow["genome_id"])
                # 微调：基于基因组fitness对权重做小幅调整
                gf = grow.get("fitness_score", 0.5)
                adjustment = 1.0 + (gf - 0.5) * 0.2  # fitness 0.5→1.0, 1.0→1.1
                source_factor = grow.get("source_factor", "")
                if source_factor in factor_weights:
                    factor_weights[source_factor] = round(
                        factor_weights[source_factor] * adjustment, 2
                    )

        species_id = cls.get_next_species_id()
        new_species = {
            "species_id": species_id,
            "species_name": family["name"],
            "strategy_type": family["strategy_type"],
            "family": chosen_family,
            "factor_weights": factor_weights,
            "semantic_label": chosen_family,
            "semantic_description": family["description"],
            "genome_ids": genome_ids,
        }

        birth_prob = candidate_families[0][1]
        logger.info(
            f"discover_new_species: found 1 candidate from family={chosen_family} "
            f"(birth_prob={birth_prob:.3f}, population={population.get(chosen_family, 0)}/"
            f"{cls.FAMILY_TARGET.get(chosen_family, 4)})"
        )
        return [new_species]

    # ===================================================================
    # birth_species
    # ===================================================================

    @classmethod
    def birth_species(cls, new_species_config: dict) -> str:
        """诞生新物种 — 通过 UEG 统一进化门控后写入 species_registry。

        所有物种诞生必须通过 UnifiedEvolutionGate:
          - Pipeline B (engineered): 强制走 pseudo-Embryo projection
          - Pipeline A (discovery):  使用已有 Embryo 的 SV/PV

        统一评价: fitness = α*SV + β*PV + γ*Reality + δ*Novelty

        Args:
            new_species_config: 新物种配置

        Returns:
            新物种的species_id，如果被拒绝返回空字符串
        """
        from trainer.civilization.unified_evolution_gate import UnifiedEvolutionGate

        species_id = new_species_config["species_id"]
        strategy_type = new_species_config["strategy_type"]
        family = new_species_config.get("family", "")
        factor_weights = new_species_config.get("factor_weights", {})
        genome_ids = new_species_config.get("genome_ids", [])

        # 入口检查: 完全相同的物种不允许诞生
        if not cls._is_sufficiently_divergent(factor_weights, family):
            logger.warning(
                f"birth_species: REJECTED {species_id} — not divergent from "
                f"existing species in family={family}"
            )
            return ""

        # UEG 统一进化门控
        # 判断来源: 如果有 embryo_data 说明来自 Pipeline A, 否则来自 Pipeline B
        embryo_data = new_species_config.get("embryo_data")
        if embryo_data:
            # Pipeline A: discovery 路径
            ueg_result = UnifiedEvolutionGate.evaluate_discovery(
                embryo_data, new_species_config
            )
        else:
            # Pipeline B: engineered 路径 — 强制走 pseudo-Embryo projection
            ueg_result = UnifiedEvolutionGate.evaluate_engineered(
                new_species_config
            )

        if ueg_result is None:
            logger.warning(
                f"birth_species: REJECTED {species_id} — UEG gate check failed"
            )
            return ""

        species_type = ueg_result["species_type"]
        sv = ueg_result["sv"]
        pv = ueg_result["pv"]
        novelty = ueg_result["novelty"]
        fitness = ueg_result["fitness"]
        context_signature = ueg_result.get("context_signature", "")

        # 构建vitality_distribution: 存储因子权重、家族信息、UEG评估结果
        vitality_distribution = {
            "factor_weights": factor_weights,
            "family": family,
            "species_type": species_type,
            "sv": sv,
            "pv": pv,
            "novelty": novelty,
            "ueg_fitness": fitness,
            "context_signature": context_signature,
        }

        # 注册到SpeciesRegistry
        from trainer.species.species_registry import SpeciesRegistry

        species_data = {
            "species_id": species_id,
            "species_name": new_species_config.get("species_name", family),
            "semantic_label": new_species_config.get("semantic_label", family),
            "semantic_description": new_species_config.get("semantic_description", ""),
            "genome_ids": ",".join(genome_ids) if isinstance(genome_ids, list) else genome_ids,
            "strategy_type": strategy_type,
            "species_type": species_type,
            "survival_score": sv,
            "performance_score": pv,
            "vitality_distribution": vitality_distribution,
            "birth_date": datetime.now().strftime("%Y-%m-%d"),
            "survival_days": 0,
            "reality_score": 0.0,
            "alpha_score": 0.0,
            "active": True,
        }

        SpeciesRegistry.register(species_data)

        # 在species_registry中设置status为probation
        cls._set_species_status(species_id, "probation")

        # 动态更新CivilizationRuntime的STRATEGY_FACTOR_MAP和STRATEGY_FACTOR_WEIGHTS
        cls._update_runtime_maps(species_id, strategy_type, factor_weights)

        logger.info(
            f"birth_species: {species_id} ({species_type}, {strategy_type}, "
            f"family={family}) born via UEG: SV={sv:.4f}, PV={pv:.4f}, "
            f"Novelty={novelty:.4f}, Fitness={fitness:.4f}, status=probation"
        )
        return species_id

    # ===================================================================
    # mark_extinct
    # ===================================================================

    @classmethod
    def mark_extinct(cls, species_id: str) -> None:
        """标记物种为灭绝，从species_registry中标记"""
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            logger.warning(f"mark_extinct: registry is empty, cannot mark {species_id}")
            return

        if species_id not in species_df["species_id"].to_list():
            logger.warning(f"mark_extinct: species {species_id} not found")
            return

        # 设置active=False和status=extinct
        df = species_df
        df = df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(False))
            .otherwise(pl.col("active"))
            .alias("active")
        )

        if "status" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("species_id") == species_id)
                .then(pl.lit("extinct"))
                .otherwise(pl.col("status"))
                .alias("status")
            )
        else:
            df = df.with_columns(
                pl.lit("active").alias("status")
            )
            df = df.with_columns(
                pl.when(pl.col("species_id") == species_id)
                .then(pl.lit("extinct"))
                .otherwise(pl.col("status"))
                .alias("status")
            )

        cls._save_species_registry(df)

        # 清除濒危追踪
        if species_id in cls._endangered_tracker:
            del cls._endangered_tracker[species_id]

        logger.info(f"mark_extinct: {species_id} marked as extinct")

    # ===================================================================
    # get_active_families
    # ===================================================================

    @classmethod
    def get_active_families(cls) -> set:
        """获取当前活跃物种所属的家族"""
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return set()

        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))

        active = species_df.filter(active_mask)
        if active.is_empty():
            return set()

        families = set()
        for row in active.iter_rows(named=True):
            family_found = False

            # 方法1: 从vitality_distribution中提取family
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                family = vit.get("family", "")
                if family and family in cls.SPECIES_FAMILIES:
                    families.add(family)
                    family_found = True
            except (json.JSONDecodeError, TypeError):
                pass

            # 方法2: 从semantic_label提取family
            if not family_found:
                semantic = row.get("semantic_label", "")
                if semantic and semantic in cls.SPECIES_FAMILIES:
                    families.add(semantic)
                    family_found = True

            # 方法3: 从strategy_type推断家族
            if not family_found:
                strategy = row.get("strategy_type", "")
                inferred = cls._infer_family_from_strategy(strategy)
                if inferred:
                    families.add(inferred)

        return families

    # ===================================================================
    # get_family_population
    # ===================================================================

    @classmethod
    def get_family_population(cls) -> dict:
        """统计每个家族的活跃物种数量。

        Returns:
            {family_name: count} 每个家族的活跃物种数
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return {f: 0 for f in cls.SPECIES_FAMILIES}

        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))

        active = species_df.filter(active_mask)
        if active.is_empty():
            return {f: 0 for f in cls.SPECIES_FAMILIES}

        population = {f: 0 for f in cls.SPECIES_FAMILIES}
        for row in active.iter_rows(named=True):
            family_found = False

            # 方法1: 从vitality_distribution中提取family
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                family = vit.get("family", "")
                if family and family in population:
                    population[family] += 1
                    family_found = True
            except (json.JSONDecodeError, TypeError):
                pass

            # 方法2: 从semantic_label提取family
            if not family_found:
                semantic = row.get("semantic_label", "")
                if semantic and semantic in population:
                    population[semantic] += 1
                    family_found = True

            # 方法3: 从strategy_type推断家族
            if not family_found:
                strategy = row.get("strategy_type", "")
                inferred = cls._infer_family_from_strategy(strategy)
                if inferred and inferred in population:
                    population[inferred] += 1

        return population

    # ===================================================================
    # get_next_species_id
    # ===================================================================

    @classmethod
    def get_next_species_id(cls) -> str:
        """生成下一个物种ID (SP_004, SP_005, ...)"""
        species_df = cls._load_species_registry()

        if species_df.is_empty() or "species_id" not in species_df.columns:
            return "SP_001"

        max_num = 0
        for sid in species_df["species_id"].to_list():
            if sid.startswith("SP_") and sid[3:].isdigit():
                num = int(sid[3:])
                if num > max_num:
                    max_num = num

        return f"SP_{max_num + 1:03d}"

    # ===================================================================
    # promote_from_probation
    # ===================================================================

    @classmethod
    def promote_from_probation(cls, species_id: str, current_date: str) -> bool:
        """将试用期物种提升为正式活跃物种。

        试用期PROBATION_PERIOD天后，如果适应度不低于EXTINCTION_THRESHOLD，
        则提升为正式物种。

        Args:
            species_id: 物种ID
            current_date: 当前日期

        Returns:
            是否成功提升
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return False

        species_row = species_df.filter(pl.col("species_id") == species_id)
        if species_row.is_empty():
            return False

        row = species_row.row(0, named=True)
        status = row.get("status", "active")
        if status != "probation":
            return False

        # 检查试用期天数
        birth_date = row.get("birth_date", "")
        if birth_date:
            try:
                birth_dt = datetime.strptime(birth_date, "%Y-%m-%d")
                current_dt = datetime.strptime(current_date, "%Y-%m-%d")
                days = (current_dt - birth_dt).days
                if days < cls.PROBATION_PERIOD:
                    logger.debug(
                        f"promote_from_probation: {species_id} still in probation "
                        f"({days}/{cls.PROBATION_PERIOD} days)"
                    )
                    return False
            except ValueError:
                pass

        # 检查适应度
        pred_log = cls._load_prediction_log()
        fitness = cls._compute_species_fitness(species_id, pred_log)

        if fitness >= cls.EXTINCTION_THRESHOLD:
            cls._set_species_status(species_id, "active")
            logger.info(
                f"promote_from_probation: {species_id} promoted to active "
                f"(fitness={fitness:.4f})"
            )
            return True
        else:
            # 试用期表现不佳，淘汰
            cls.mark_extinct(species_id)
            logger.warning(
                f"promote_from_probation: {species_id} failed probation "
                f"(fitness={fitness:.4f}), marking extinct"
            )
            return False

    # ===================================================================
    # _check_probation_promotions
    # ===================================================================

    @classmethod
    def _check_probation_promotions(cls, current_date: str) -> list:
        """检查所有试用期物种是否可以转正。

        Returns:
            [species_id, ...] 成功转正的物种列表
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty() or "status" not in species_df.columns:
            return []

        probation_species = species_df.filter(pl.col("status") == "probation")
        if probation_species.is_empty():
            return []

        promoted = []
        for row in probation_species.iter_rows(named=True):
            sid = row["species_id"]
            if cls.promote_from_probation(sid, current_date):
                promoted.append(sid)

        return promoted

    # ===================================================================
    # Internal helpers
    # ===================================================================

    @classmethod
    def _load_species_registry(cls) -> pl.DataFrame:
        """加载物种注册表"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()
        return PathGuard.read_parquet(path)

    @classmethod
    def _save_species_registry(cls, df: pl.DataFrame) -> None:
        """保存物种注册表"""
        path = PathGuard.get_species_path("species_registry.parquet")
        PathGuard.write_parquet(df, path)

    @classmethod
    def _load_genome_registry(cls) -> pl.DataFrame:
        """加载基因组注册表"""
        path = PathGuard.get_genome_path("genome_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()
        return PathGuard.read_parquet(path)

    @classmethod
    def _discover_targeted_species(cls, missing_capabilities: list) -> list:
        """定向发现新物种，补缺失的能力。

        Reality指出生态缺口后，定向补生态位。
        例如：panic环境缺少有效物种 → 只在panic slice中重新组合Genome → 诞生新Species。

        Args:
            missing_capabilities: 缺失的能力列表 (e.g. ["reversal", "quality"])

        Returns:
            新物种配置列表
        """
        n_active = cls._count_active_species()
        n_available_slots = cls.MAX_ACTIVE_SPECIES - n_active

        if n_available_slots <= 0:
            return []

        # 将缺失能力映射到家族
        cap_to_family = {
            "reversal": "reversal",
            "momentum": "momentum",
            "volume_price": "volume_price",
            "breakout": "breakout",
            "quality": "quality",
            "rotation": "rotation",
        }

        target_families = []
        for cap in missing_capabilities:
            family = cap_to_family.get(cap, "")
            if family and family in cls.SPECIES_FAMILIES:
                target_families.append(family)

        # 去重并限制数量
        target_families = list(dict.fromkeys(target_families))[:n_available_slots]

        if not target_families:
            return []

        # 复用discover_new_species的逻辑，但指定目标家族
        genome_df = cls._load_genome_registry()
        new_species_list = []

        for family_key in target_families:
            family = cls.SPECIES_FAMILIES[family_key]
            factor_pattern = family["factor_pattern"]
            weight_template = family["weight_template"]

            matched_genomes = cls._find_matching_genomes(genome_df, factor_pattern)

            factor_weights = cls._mutate_weight_template(weight_template, family_key)
            genome_ids = []

            if not matched_genomes.is_empty():
                top_genomes = matched_genomes.sort("fitness_score", descending=True).head(3)
                for grow in top_genomes.iter_rows(named=True):
                    genome_ids.append(grow["genome_id"])
                    gf = grow.get("fitness_score", 0.5)
                    adjustment = 1.0 + (gf - 0.5) * 0.2
                    source_factor = grow.get("source_factor", "")
                    if source_factor in factor_weights:
                        factor_weights[source_factor] = round(
                            factor_weights[source_factor] * adjustment, 2
                        )

            species_id = cls.get_next_species_id()
            new_species = {
                "species_id": species_id,
                "species_name": family["name"],
                "strategy_type": family["strategy_type"],
                "family": family_key,
                "factor_weights": factor_weights,
                "semantic_label": family_key,
                "semantic_description": family["description"],
                "genome_ids": genome_ids,
            }
            new_species_list.append(new_species)

        logger.info(
            f"_discover_targeted_species: found {len(new_species_list)} targeted candidates "
            f"for capabilities {missing_capabilities}"
        )
        return new_species_list

    @classmethod
    def _load_prediction_log(cls) -> pl.DataFrame:
        """加载预测日志"""
        path = PathGuard.get_civilization_path("prediction_log.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()
        return PathGuard.read_parquet(path)

    @classmethod
    def _count_active_species(cls) -> int:
        """计算当前活跃物种数"""
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return 0

        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))

        return species_df.filter(active_mask).height

    @classmethod
    def _compute_species_fitness(cls, species_id: str, pred_log: pl.DataFrame) -> float:
        """计算物种的当前适应度

        使用GuidanceEngine计算，如果数据不足返回中性值0.5。
        """
        if pred_log.is_empty():
            return 0.5

        # 构建该物种的预测历史
        history = GuidanceEngine._build_species_history(species_id, pred_log)
        if not history:
            return 0.5

        result = GuidanceEngine.compute_fitness(species_id, history)
        return result.get("fitness", 0.5)

    @classmethod
    def _get_regime_affinity(cls) -> dict:
        """ACOS 2.1: 获取当前 Behavioral Regime 对各家族的亲和度加成。

        根据物种行为推断的市场状态，对适配该状态的家族给予繁殖加成:
        - risk_on: momentum/breakout (Hunter族) ×1.5
        - risk_off: reversal/quality (Guardian族) ×1.5
        - crisis: reversal/quality (Guardian族) ×2.0
        - neutral/volatile: 无加成 (×1.0)

        Returns:
            {family_key: affinity_multiplier} 映射。
        """
        # 默认无加成
        affinity = {f: 1.0 for f in cls.SPECIES_FAMILIES}

        try:
            from trainer.civilization.behavioral_regime import BehavioralRegimeEngine
            result = BehavioralRegimeEngine.infer_regime()
            regime = result.get("regime", "neutral")

            if regime == "risk_on":
                # Hunter族加成: momentum, breakout
                affinity["momentum"] = 1.5
                affinity["breakout"] = 1.5
            elif regime == "risk_off":
                # Guardian族加成: reversal, quality
                affinity["reversal"] = 1.5
                affinity["quality"] = 1.5
            elif regime == "crisis":
                # 危机时Guardian族大幅加成
                affinity["reversal"] = 2.0
                affinity["quality"] = 2.0
            # neutral/volatile: 无加成

            logger.debug(f"Regime affinity: regime={regime}, affinity={affinity}")
        except Exception as e:
            logger.debug(f"Regime affinity fallback to 1.0: {e}")

        return affinity

    @classmethod
    def _rank_by_fitness(cls, species_ids: list, pred_log: pl.DataFrame) -> list:
        """按适应度从低到高排列物种（最低的排最前，优先淘汰）"""
        scored = []
        for sid in species_ids:
            fitness = cls._compute_species_fitness(sid, pred_log)
            scored.append((sid, fitness))

        scored.sort(key=lambda x: x[1])
        return [sid for sid, _ in scored]

    @classmethod
    def _find_matching_genomes(cls, genome_df: pl.DataFrame, factor_pattern: list) -> pl.DataFrame:
        """从genome_registry中找匹配因子模式的基因组

        匹配规则：source_factor在factor_pattern中的基因组
        """
        if genome_df.is_empty():
            return genome_df

        if "source_factor" not in genome_df.columns:
            return genome_df

        # 过滤active状态的基因组
        active = genome_df
        if "status" in genome_df.columns:
            active = genome_df.filter(pl.col("status") == "active")

        if active.is_empty():
            return active

        # 匹配source_factor
        matched = active.filter(pl.col("source_factor").is_in(factor_pattern))

        return matched

    @classmethod
    def _get_species_families(cls, species_ids: list) -> set:
        """获取指定物种的家族集合"""
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return set()

        families = set()
        for sid in species_ids:
            rows = species_df.filter(pl.col("species_id") == sid)
            if rows.is_empty():
                continue
            row = rows.row(0, named=True)
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                family = vit.get("family", "")
                if family:
                    families.add(family)
            except (json.JSONDecodeError, TypeError):
                strategy = row.get("strategy_type", "")
                inferred = cls._infer_family_from_strategy(strategy)
                if inferred:
                    families.add(inferred)
        return families

    @classmethod
    def _infer_family_from_strategy(cls, strategy_type: str) -> str:
        """从策略类型推断默认家族"""
        mapping = {
            "Guardian": "reversal",
            "Hunter": "momentum",
            "Citizen": "volume_price",
        }
        return mapping.get(strategy_type, "")

    @classmethod
    def _set_species_status(cls, species_id: str, status: str) -> None:
        """设置物种的status字段"""
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return

        if species_id not in species_df["species_id"].to_list():
            return

        if "status" not in species_df.columns:
            species_df = species_df.with_columns(
                pl.lit("active").alias("status")
            )

        species_df = species_df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(status))
            .otherwise(pl.col("status"))
            .alias("status")
        )

        cls._save_species_registry(species_df)

    @classmethod
    def _update_runtime_maps(
        cls,
        species_id: str,
        strategy_type: str,
        factor_weights: dict,
    ) -> None:
        """动态更新CivilizationRuntime的STRATEGY_FACTOR_MAP和STRATEGY_FACTOR_WEIGHTS

        当新物种诞生时，需要将其因子配置注册到运行时映射中，
        以便预测时能正确使用该物种的因子权重。
        """
        try:
            from trainer.civilization.civilization_runtime import CivilizationRuntime

            # 如果strategy_type已存在于映射中，更新权重
            # 否则添加新条目
            if strategy_type in CivilizationRuntime.STRATEGY_FACTOR_MAP:
                # 合并因子列表
                existing_factors = CivilizationRuntime.STRATEGY_FACTOR_MAP[strategy_type].get(
                    "factors", []
                )
                new_factors = list(factor_weights.keys())
                merged_factors = list(dict.fromkeys(existing_factors + new_factors))
                CivilizationRuntime.STRATEGY_FACTOR_MAP[strategy_type]["factors"] = merged_factors
            else:
                CivilizationRuntime.STRATEGY_FACTOR_MAP[strategy_type] = {
                    "factors": list(factor_weights.keys()),
                    "label": f"{strategy_type}因子",
                    "description": f"动态注册的{strategy_type}物种因子",
                    "family": strategy_type.lower(),
                    "score_direction": "momentum",
                }

            # 更新因子权重
            if strategy_type in CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS:
                CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS[strategy_type].update(factor_weights)
            else:
                CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS[strategy_type] = dict(factor_weights)

            logger.info(
                f"_update_runtime_maps: updated {strategy_type} with "
                f"{len(factor_weights)} factor weights for species {species_id}"
            )
        except Exception as e:
            logger.warning(f"_update_runtime_maps failed: {e}")

    @classmethod
    def _log_evolution(
        cls,
        current_date: str,
        action: str,
        extinct_species: list,
        new_species: list,
    ) -> None:
        """记录进化日志"""
        log_entry = {
            "date": current_date,
            "action": action,
            "extinct_species": json.dumps(extinct_species),
            "new_species": json.dumps([
                {"species_id": ns["species_id"], "family": ns.get("family", "")}
                for ns in new_species
            ]),
            "timestamp": datetime.now().isoformat(),
        }

        log_df = pl.DataFrame([log_entry])

        log_path = PathGuard.get_civilization_path("species_evolution_log.parquet")
        if PathGuard.exists(log_path):
            existing = PathGuard.read_parquet(log_path)
            # Schema兼容
            for col in log_df.columns:
                if col not in existing.columns:
                    existing = existing.with_columns(
                        pl.lit(None).cast(log_df[col].dtype).alias(col)
                    )
            for col in existing.columns:
                if col not in log_df.columns:
                    log_df = log_df.with_columns(
                        pl.lit(None).cast(existing[col].dtype).alias(col)
                    )
            combined = pl.concat([existing, log_df])
            PathGuard.write_parquet(combined, log_path)
        else:
            PathGuard.write_parquet(log_df, log_path)

        logger.info(f"Evolution log saved: {action} at {current_date}")
