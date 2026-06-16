"""Unified Evolution Gate (UEG) — ACOS 2.1 统一进化门控。

解决的核心问题:
  ACOS 2.1 存在双进化物种体系:
    Pipeline A: Genome → Embryo → Species (发现型, 高质量)
    Pipeline B: Genome → Species (工程型, 快速补种)

  两条管线产出不同质量的物种却写入同一个 registry, 导致:
    - 评估体系分裂 (SV/PV vs fitness×微扰)
    - 进化逻辑分裂 (发现结构 vs 复制结构)
    - 物种生态分裂 (少但有结构 vs 多但同质化)

UEG 的作用:
  所有 Genome → Species 必须通过同一个"进化过滤器"

  Step 1: 统一输入 — Genome (来自A或B)
  Step 2: 统一 Embryo projection — 即使B路径也强制生成 pseudo-Embryo
          SV-lite, PV-lite, context_signature
  Step 3: 统一评价 — fitness = α*SV + β*PV + γ*Reality + δ*Novelty
  Step 4: 统一 species birth — ONLY ONE PATH TO SPECIES

物种类型:
  discovery  — Pipeline A 产出, 经过完整 Embryo 评估 (SV/PV/HDBSCAN)
  engineered — Pipeline B 产出, 经过 pseudo-Embryo 投影 (SV-lite/PV-lite)

  engineered 物种需要通过 Embryo projection 升级为 discovery 才能获得 Reality 权重。

存储: 复用 storage/embryo/ 和 storage/species/
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Optional

import numpy as np
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("unified_evolution_gate", "trainhub")


# ---------------------------------------------------------------------------
# UEG 评价权重
# ---------------------------------------------------------------------------
_UEG_ALPHA = 0.30   # SV weight
_UEG_BETA = 0.30    # PV weight
_UEG_GAMMA = 0.25   # Reality weight (discovery 物种才有效)
_UEG_DELTA = 0.15   # Novelty weight (与同族物种的差异度)

# Novelty 最低阈值 — 低于此值说明与已有物种太相似
_NOVELTY_MIN = 0.05

# fitness 最低阈值 — 低于此值不允许诞生
_FITNESS_MIN = 0.15


class UnifiedEvolutionGate:
    """统一进化门控 — 所有物种诞生的唯一通道。

    使用方式:
      1. Pipeline A (discovery): 传入已有 Embryo → UEG 评估 → birth
      2. Pipeline B (engineered): 传入 Genome + factor_weights → UEG 生成 pseudo-Embryo → 评估 → birth

    无论哪条管线, 最终都走同一个评价公式:
      fitness = α*SV + β*PV + γ*Reality + δ*Novelty
    """

    # ===================================================================
    # Public API
    # ===================================================================

    @classmethod
    def evaluate_discovery(
        cls,
        embryo_data: dict,
        species_config: dict,
    ) -> Optional[dict]:
        """评估 Pipeline A (discovery) 物种。

        Pipeline A 的物种已经过完整 Embryo 评估, 有 SV/PV 分数。
        UEG 只需补充 Reality 和 Novelty, 计算统一 fitness。

        Args:
            embryo_data: Embryo 数据, 需含 survival_score, performance_score
            species_config: 物种配置, 需含 species_id, family, factor_weights

        Returns:
            评估结果 dict, 或 None (不通过)
        """
        sv = embryo_data.get("survival_score", 0.0)
        pv = embryo_data.get("performance_score", 0.0)
        family = species_config.get("family", "")
        factor_weights = species_config.get("factor_weights", {})

        # Reality: 从 species_config 或已有数据获取
        reality = species_config.get("reality_score", 0.0)

        # Novelty: 与同族已有物种的差异度
        novelty = cls._compute_novelty(factor_weights, family)

        # 统一 fitness
        fitness = (
            _UEG_ALPHA * sv
            + _UEG_BETA * pv
            + _UEG_GAMMA * reality
            + _UEG_DELTA * novelty
        )

        result = {
            "species_id": species_config.get("species_id", ""),
            "species_type": "discovery",
            "sv": sv,
            "pv": pv,
            "reality": reality,
            "novelty": novelty,
            "fitness": fitness,
            "context_signature": embryo_data.get("niche_hypothesis", ""),
            "genome_ids": embryo_data.get("genome_list", []),
        }

        # 门控检查
        if not cls._gate_check(result):
            return None

        return result

    @classmethod
    def evaluate_engineered(
        cls,
        species_config: dict,
    ) -> Optional[dict]:
        """评估 Pipeline B (engineered) 物种 — 强制走 pseudo-Embryo projection。

        Pipeline B 的物种只有 factor_weights, 没有 SV/PV。
        UEG 强制生成 pseudo-Embryo:
          - SV-lite: 基于 factor_weights 的稳定性代理
          - PV-lite: 基于 factor_weights 的表现力代理
          - context_signature: 从 family + regime 推断

        Args:
            species_config: 物种配置, 需含 species_id, family, factor_weights,
                           strategy_type, genome_ids

        Returns:
            评估结果 dict, 或 None (不通过)
        """
        family = species_config.get("family", "")
        factor_weights = species_config.get("factor_weights", {})
        strategy_type = species_config.get("strategy_type", "Citizen")
        genome_ids = species_config.get("genome_ids", [])

        # Step 2: pseudo-Embryo projection
        sv_lite, pv_lite = cls._pseudo_embryo_projection(
            factor_weights, family, strategy_type, genome_ids
        )

        # Reality: engineered 物种初始为 0 (需要升级为 discovery 才有权重)
        reality = 0.0

        # Novelty: 与同族已有物种的差异度
        novelty = cls._compute_novelty(factor_weights, family)

        # 统一 fitness
        fitness = (
            _UEG_ALPHA * sv_lite
            + _UEG_BETA * pv_lite
            + _UEG_GAMMA * reality
            + _UEG_DELTA * novelty
        )

        # context_signature: 从 family + 当前 regime 推断
        context_sig = cls._infer_context_signature(family)

        result = {
            "species_id": species_config.get("species_id", ""),
            "species_type": "engineered",
            "sv": sv_lite,
            "pv": pv_lite,
            "reality": reality,
            "novelty": novelty,
            "fitness": fitness,
            "context_signature": context_sig,
            "genome_ids": genome_ids,
        }

        # 门控检查
        if not cls._gate_check(result):
            return None

        return result

    @classmethod
    def upgrade_to_discovery(
        cls,
        species_id: str,
        sv: float,
        pv: float,
        reality_score: float = 0.0,
    ) -> bool:
        """将 engineered 物种升级为 discovery。

        engineered 物种在存活一段时间后, 如果积累了足够的 SV/PV 数据,
        可以升级为 discovery, 从而获得 Reality 权重。

        Args:
            species_id: 物种ID
            sv: 真实的 Survival Value
            pv: 真实的 Performance Value
            reality_score: Reality 反馈分数

        Returns:
            是否升级成功
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return False

        if species_id not in species_df["species_id"].to_list():
            return False

        # 更新 species_type
        species_df = species_df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit("discovery"))
            .otherwise(pl.col("species_type"))
            .alias("species_type")
        )

        # 更新 SV/PV
        species_df = species_df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(sv))
            .otherwise(pl.col("survival_score"))
            .alias("survival_score"),
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(pv))
            .otherwise(pl.col("performance_score"))
            .alias("performance_score"),
        )

        # 更新 reality_score
        species_df = species_df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(reality_score))
            .otherwise(pl.col("reality_score"))
            .alias("reality_score"),
        )

        # 更新 vitality_distribution 中的 species_type
        for row in species_df.filter(pl.col("species_id") == species_id).iter_rows(named=True):
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                vit["species_type"] = "discovery"
                vit["sv"] = sv
                vit["pv"] = pv
                vit_new = json.dumps(vit, ensure_ascii=False)
                species_df = species_df.with_columns(
                    pl.when(pl.col("species_id") == species_id)
                    .then(pl.lit(vit_new))
                    .otherwise(pl.col("vitality_distribution"))
                    .alias("vitality_distribution")
                )
            except (json.JSONDecodeError, TypeError):
                pass
            break

        cls._save_species_registry(species_df)
        logger.info(
            f"upgrade_to_discovery: {species_id} upgraded to discovery "
            f"(SV={sv:.4f}, PV={pv:.4f}, Reality={reality_score:.4f})"
        )
        return True

    # ===================================================================
    # Gate Check
    # ===================================================================

    @classmethod
    def _gate_check(cls, result: dict) -> bool:
        """统一门控检查 — 所有物种必须通过。

        检查项:
          1. Novelty >= _NOVELTY_MIN (与同族物种差异足够大)
          2. Fitness >= _FITNESS_MIN (综合分数达标)

        Args:
            result: 评估结果 dict

        Returns:
            是否通过门控
        """
        species_id = result.get("species_id", "?")
        species_type = result.get("species_type", "?")
        novelty = result.get("novelty", 0.0)
        fitness = result.get("fitness", 0.0)

        # 检查 Novelty
        if novelty < _NOVELTY_MIN:
            logger.warning(
                f"UEG REJECTED {species_id} ({species_type}): "
                f"novelty={novelty:.4f} < {_NOVELTY_MIN}"
            )
            return False

        # 检查 Fitness
        if fitness < _FITNESS_MIN:
            logger.warning(
                f"UEG REJECTED {species_id} ({species_type}): "
                f"fitness={fitness:.4f} < {_FITNESS_MIN}"
            )
            return False

        logger.info(
            f"UEG PASSED {species_id} ({species_type}): "
            f"SV={result['sv']:.4f}, PV={result['pv']:.4f}, "
            f"Reality={result['reality']:.4f}, Novelty={novelty:.4f}, "
            f"Fitness={fitness:.4f}"
        )
        return True

    # ===================================================================
    # Pseudo-Embryo Projection
    # ===================================================================

    @classmethod
    def _pseudo_embryo_projection(
        cls,
        factor_weights: dict,
        family: str,
        strategy_type: str,
        genome_ids: list,
    ) -> tuple[float, float]:
        """为 Pipeline B 物种生成 pseudo-Embryo 的 SV-lite 和 PV-lite。

        SV-lite (生存价值代理):
          - 权重分散度: 因子权重越分散, 策略越稳健
          - 因子覆盖度: 使用了多少个因子
          - 策略类型: Guardian 天然高 SV

        PV-lite (表现价值代理):
          - 权重集中度: 少数因子权重大, 策略越集中
          - Genome 支持: 有匹配的 genome 越多, 表现力越强
          - 策略类型: Hunter 天然高 PV

        Args:
            factor_weights: 因子权重字典
            family: 家族名称
            strategy_type: 策略类型
            genome_ids: 匹配的基因组ID列表

        Returns:
            (sv_lite, pv_lite) 元组, 范围 [0, 1]
        """
        weights = list(factor_weights.values())
        n_factors = len(weights)
        abs_weights = [abs(w) for w in weights]

        if not abs_weights:
            return 0.3, 0.3

        # --- SV-lite ---
        # 1. 权重分散度 (Herfindahl index 的逆)
        total = sum(abs_weights)
        if total > 0:
            shares = [w / total for w in abs_weights]
            hhi = sum(s ** 2 for s in shares)
            dispersion = 1.0 - hhi  # 越分散越好
        else:
            dispersion = 0.0

        # 2. 因子覆盖度
        max_factors = 9  # 最大因子数 (rotation)
        coverage = min(n_factors / max_factors, 1.0)

        # 3. 策略类型基线
        strategy_sv = {
            "Guardian": 0.7,
            "Citizen": 0.5,
            "Hunter": 0.3,
            "Explorer": 0.4,
        }
        sv_baseline = strategy_sv.get(strategy_type, 0.5)

        sv_lite = (
            0.35 * sv_baseline
            + 0.35 * dispersion
            + 0.30 * coverage
        )

        # --- PV-lite ---
        # 1. 权重集中度 (top-2 权重占比)
        sorted_weights = sorted(abs_weights, reverse=True)
        if total > 0 and len(sorted_weights) >= 2:
            top2_share = (sorted_weights[0] + sorted_weights[1]) / total
        elif total > 0:
            top2_share = sorted_weights[0] / total
        else:
            top2_share = 0.0

        # 2. Genome 支持
        genome_support = min(len(genome_ids) / 3.0, 1.0)

        # 3. 策略类型基线
        strategy_pv = {
            "Hunter": 0.7,
            "Citizen": 0.5,
            "Guardian": 0.3,
            "Explorer": 0.6,
        }
        pv_baseline = strategy_pv.get(strategy_type, 0.5)

        pv_lite = (
            0.30 * pv_baseline
            + 0.35 * top2_share
            + 0.35 * genome_support
        )

        # Clamp to [0, 1]
        sv_lite = max(0.0, min(1.0, sv_lite))
        pv_lite = max(0.0, min(1.0, pv_lite))

        return sv_lite, pv_lite

    # ===================================================================
    # Novelty Computation
    # ===================================================================

    @classmethod
    def _compute_novelty(cls, factor_weights: dict, family: str) -> float:
        """计算新物种与同族已有物种的差异度 (Novelty)。

        Novelty = 1 - max(cosine_similarity(new, existing))

        如果同族没有已有物种, Novelty = 1.0 (完全新颖)

        Args:
            factor_weights: 新物种的因子权重
            family: 家族名称

        Returns:
            Novelty 分数, 范围 [0, 1]
        """
        species_df = cls._load_species_registry()
        if species_df.is_empty():
            return 1.0

        active_mask = pl.col("active") == True  # noqa: E712
        if "status" in species_df.columns:
            active_mask = active_mask & (pl.col("status") != pl.lit("extinct"))
        active = species_df.filter(active_mask)

        if active.is_empty():
            return 1.0

        max_similarity = 0.0
        for row in active.iter_rows(named=True):
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                row_family = vit.get("family", "")
                if row_family != family:
                    continue
                existing_weights = vit.get("factor_weights", {})
                if not existing_weights:
                    continue
                sim = cls._cosine_similarity(factor_weights, existing_weights)
                max_similarity = max(max_similarity, sim)
            except (json.JSONDecodeError, TypeError):
                continue

        novelty = 1.0 - max_similarity
        return max(0.0, min(1.0, novelty))

    # ===================================================================
    # Context Signature
    # ===================================================================

    @classmethod
    def _infer_context_signature(cls, family: str) -> str:
        """从家族和当前 Regime 推断 context_signature。

        Args:
            family: 家族名称

        Returns:
            context_signature 字符串
        """
        regime = "neutral"
        try:
            from trainer.civilization.behavioral_regime import BehavioralRegimeEngine
            result = BehavioralRegimeEngine.infer_regime()
            regime = result.get("regime", "neutral")
        except Exception:
            pass

        return f"{family}_{regime}"

    # ===================================================================
    # Helpers
    # ===================================================================

    @staticmethod
    def _cosine_similarity(w1: dict, w2: dict) -> float:
        """计算两个权重字典的余弦相似度"""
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
