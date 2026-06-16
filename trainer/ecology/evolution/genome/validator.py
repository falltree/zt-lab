"""Genome Validator - 基因组合法性验证。

验证Genome各层参数是否在合法范围内。
"""
from typing import List, Tuple
from trainer.ecology.evolution.genome.schema import (
    Genome, FactorGenome, CSGenome, PortfolioGenome, EcologyGenome, FactorGene,
    RegimeAwareGenome, DynamicWindowGenome
)


class GenomeValidator:
    """基因组验证器"""

    # Factor parameter bounds
    FACTOR_PARAM_BOUNDS = {
        "macd": {"fast": (5, 30), "slow": (10, 60), "signal": (3, 20)},
        "rsi": {"window": (5, 30)},
        "kdj": {"n": (5, 20), "m1": (2, 10), "m2": (2, 10)},
        "dmi": {"n": (7, 21), "m": (3, 10)},
        "cci": {"n": (10, 30)},
        "adtm": {"n": (10, 30)},
        "boll": {"window": (10, 30), "num_std": (1.5, 3.0)},
        "vol": {"window": (5, 30)},
        "dxqr": {"n": (5, 20)},
        "zlcc": {"window": (5, 30)},
    }

    # Weight bounds
    WEIGHT_BOUNDS = (-2.0, 2.0)

    # Portfolio bounds
    TOPK_BOUNDS = (10, 100)
    REBALANCE_DAYS_BOUNDS = (1, 20)
    MAX_POSITION_BOUNDS = (0.01, 0.10)
    SECTOR_CAP_BOUNDS = (0.05, 0.50)

    # Ecology bounds
    CROWDING_PENALTY_BOUNDS = (0.0, 2.0)
    ENTROPY_TARGET_BOUNDS = (0.1, 1.0)
    DIVERSIFICATION_WEIGHT_BOUNDS = (0.0, 2.0)
    ALLOCATION_TEMPERATURE_BOUNDS = (0.1, 5.0)

    @classmethod
    def validate(cls, genome: Genome) -> Tuple[bool, List[str]]:
        """验证基因组合法性。返回 (is_valid, error_messages)"""
        errors = []

        # Validate factor genome
        for name, gene in genome.factor_genome.factors.items():
            if gene.enabled:
                if not cls.WEIGHT_BOUNDS[0] <= gene.weight <= cls.WEIGHT_BOUNDS[1]:
                    errors.append(f"Factor '{name}' weight {gene.weight} out of bounds {cls.WEIGHT_BOUNDS}")
                if name in cls.FACTOR_PARAM_BOUNDS:
                    for param, value in gene.params.items():
                        if param in cls.FACTOR_PARAM_BOUNDS[name]:
                            lo, hi = cls.FACTOR_PARAM_BOUNDS[name][param]
                            if not lo <= value <= hi:
                                errors.append(f"Factor '{name}' param '{param}' = {value} out of bounds [{lo}, {hi}]")

        # Validate CS genome
        if genome.cs_genome.rank_method not in CSGenome.RANK_METHODS:
            errors.append(f"Invalid rank_method: {genome.cs_genome.rank_method}")
        if genome.cs_genome.combine_method not in CSGenome.COMBINE_METHODS:
            errors.append(f"Invalid combine_method: {genome.cs_genome.combine_method}")
        if genome.cs_genome.neutralization not in CSGenome.NEUTRALIZATION_METHODS:
            errors.append(f"Invalid neutralization: {genome.cs_genome.neutralization}")

        # Validate portfolio genome
        if not cls.TOPK_BOUNDS[0] <= genome.portfolio_genome.topk <= cls.TOPK_BOUNDS[1]:
            errors.append(f"topk {genome.portfolio_genome.topk} out of bounds {cls.TOPK_BOUNDS}")
        if not cls.REBALANCE_DAYS_BOUNDS[0] <= genome.portfolio_genome.rebalance_days <= cls.REBALANCE_DAYS_BOUNDS[1]:
            errors.append(f"rebalance_days out of bounds")
        if not cls.MAX_POSITION_BOUNDS[0] <= genome.portfolio_genome.max_position <= cls.MAX_POSITION_BOUNDS[1]:
            errors.append(f"max_position out of bounds")
        if not cls.SECTOR_CAP_BOUNDS[0] <= genome.portfolio_genome.sector_cap <= cls.SECTOR_CAP_BOUNDS[1]:
            errors.append(f"sector_cap out of bounds")
        if genome.portfolio_genome.rebalance_mode not in PortfolioGenome.REBALANCE_MODES:
            errors.append(f"Invalid rebalance_mode: {genome.portfolio_genome.rebalance_mode}")
        if genome.portfolio_genome.concentration_mode not in PortfolioGenome.CONCENTRATION_MODES:
            errors.append(f"Invalid concentration_mode: {genome.portfolio_genome.concentration_mode}")

        # Validate regime aware genome
        if genome.regime_aware_genome.enabled:
            for regime, weights in genome.regime_aware_genome.regime_weights.items():
                for factor_name, weight in weights.items():
                    if not cls.WEIGHT_BOUNDS[0] <= weight <= cls.WEIGHT_BOUNDS[1]:
                        errors.append(
                            f"RegimeAware regime='{regime}' factor='{factor_name}' "
                            f"weight {weight} out of bounds {cls.WEIGHT_BOUNDS}"
                        )

        # Validate dynamic window genome
        if genome.dynamic_window_genome.enabled:
            for regime, factor_params in genome.dynamic_window_genome.regime_params.items():
                for factor_name, params in factor_params.items():
                    if factor_name in cls.FACTOR_PARAM_BOUNDS:
                        for param, value in params.items():
                            if param in cls.FACTOR_PARAM_BOUNDS[factor_name]:
                                lo, hi = cls.FACTOR_PARAM_BOUNDS[factor_name][param]
                                if not lo <= value <= hi:
                                    errors.append(
                                        f"DynamicWindow regime='{regime}' factor='{factor_name}' "
                                        f"param '{param}' = {value} out of bounds [{lo}, {hi}]"
                                    )

        # Validate ecology genome
        if not cls.CROWDING_PENALTY_BOUNDS[0] <= genome.ecology_genome.crowding_penalty <= cls.CROWDING_PENALTY_BOUNDS[1]:
            errors.append(f"crowding_penalty out of bounds")
        if not cls.ENTROPY_TARGET_BOUNDS[0] <= genome.ecology_genome.entropy_target <= cls.ENTROPY_TARGET_BOUNDS[1]:
            errors.append(f"entropy_target out of bounds")
        if not cls.DIVERSIFICATION_WEIGHT_BOUNDS[0] <= genome.ecology_genome.diversification_weight <= cls.DIVERSIFICATION_WEIGHT_BOUNDS[1]:
            errors.append(f"diversification_weight out of bounds")
        if not cls.ALLOCATION_TEMPERATURE_BOUNDS[0] <= genome.ecology_genome.allocation_temperature <= cls.ALLOCATION_TEMPERATURE_BOUNDS[1]:
            errors.append(f"allocation_temperature out of bounds")

        # Check at least 3 factors enabled
        enabled_count = sum(1 for g in genome.factor_genome.factors.values() if g.enabled)
        if enabled_count < 3:
            errors.append(f"At least 3 factors must be enabled, got {enabled_count}")

        return len(errors) == 0, errors

    @classmethod
    def clamp(cls, genome: Genome) -> Genome:
        """将基因组参数钳制到合法范围内（原地修改并返回）"""
        for name, gene in genome.factor_genome.factors.items():
            gene.weight = max(cls.WEIGHT_BOUNDS[0], min(cls.WEIGHT_BOUNDS[1], gene.weight))
            if name in cls.FACTOR_PARAM_BOUNDS:
                for param, value in gene.params.items():
                    if param in cls.FACTOR_PARAM_BOUNDS[name]:
                        lo, hi = cls.FACTOR_PARAM_BOUNDS[name][param]
                        gene.params[param] = max(lo, min(hi, value))

        p = genome.portfolio_genome
        p.topk = max(cls.TOPK_BOUNDS[0], min(cls.TOPK_BOUNDS[1], int(p.topk)))
        p.rebalance_days = max(cls.REBALANCE_DAYS_BOUNDS[0], min(cls.REBALANCE_DAYS_BOUNDS[1], int(p.rebalance_days)))
        p.max_position = max(cls.MAX_POSITION_BOUNDS[0], min(cls.MAX_POSITION_BOUNDS[1], p.max_position))
        p.sector_cap = max(cls.SECTOR_CAP_BOUNDS[0], min(cls.SECTOR_CAP_BOUNDS[1], p.sector_cap))
        if p.rebalance_mode not in PortfolioGenome.REBALANCE_MODES:
            p.rebalance_mode = PortfolioGenome.REBALANCE_MODES[0]
        if p.concentration_mode not in PortfolioGenome.CONCENTRATION_MODES:
            p.concentration_mode = PortfolioGenome.CONCENTRATION_MODES[0]

        ra = genome.regime_aware_genome
        if ra.enabled:
            for regime in ra.regime_weights:
                for factor_name in ra.regime_weights[regime]:
                    ra.regime_weights[regime][factor_name] = max(
                        cls.WEIGHT_BOUNDS[0], min(cls.WEIGHT_BOUNDS[1], ra.regime_weights[regime][factor_name])
                    )

        dw = genome.dynamic_window_genome
        if dw.enabled:
            for regime in dw.regime_params:
                for factor_name in dw.regime_params[regime]:
                    if factor_name in cls.FACTOR_PARAM_BOUNDS:
                        for param in dw.regime_params[regime][factor_name]:
                            if param in cls.FACTOR_PARAM_BOUNDS[factor_name]:
                                lo, hi = cls.FACTOR_PARAM_BOUNDS[factor_name][param]
                                dw.regime_params[regime][factor_name][param] = max(lo, min(hi, dw.regime_params[regime][factor_name][param]))

        e = genome.ecology_genome
        e.crowding_penalty = max(cls.CROWDING_PENALTY_BOUNDS[0], min(cls.CROWDING_PENALTY_BOUNDS[1], e.crowding_penalty))
        e.entropy_target = max(cls.ENTROPY_TARGET_BOUNDS[0], min(cls.ENTROPY_TARGET_BOUNDS[1], e.entropy_target))
        e.diversification_weight = max(cls.DIVERSIFICATION_WEIGHT_BOUNDS[0], min(cls.DIVERSIFICATION_WEIGHT_BOUNDS[1], e.diversification_weight))
        e.allocation_temperature = max(cls.ALLOCATION_TEMPERATURE_BOUNDS[0], min(cls.ALLOCATION_TEMPERATURE_BOUNDS[1], e.allocation_temperature))

        return genome
