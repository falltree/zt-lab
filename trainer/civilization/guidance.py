"""Guidance Civilization - ACOS 引导文明层。

将人类目标写入Fitness Function，在Reality与Human Objective之间
定义多目标适应度函数，引导物种进化方向。

ACOS哲学: Reality提供真实反馈, Guidance提供方向, 两者共同塑造生产文明。

适应度 = 盈利(40%) + 稳定(30%) + 回撤(20%) + 多样性(10%)
"""
import math
from collections import Counter
from typing import Optional

import polars as pl
import yaml

from core.path_guard import PathGuard
from core.logger import Logger
from core.config_loader import ConfigLoader

logger = Logger.get_logger("guidance", "trainhub")


class GuidanceEngine:
    """引导文明引擎 - 将人类目标写入Fitness Function

    ACOS哲学: Reality提供真实反馈, Guidance提供方向, 两者共同塑造生产文明。
    """

    DEFAULT_OBJECTIVES = {
        "profit": 0.40,      # 盈利权重
        "stability": 0.30,   # 稳定权重
        "drawdown": 0.20,    # 回撤权重
        "diversity": 0.10,   # 多样性权重
    }

    DEFAULT_THRESHOLDS = {
        "profit_target": 0.20,      # 目标年化收益20%
        "max_drawdown": 0.15,       # 最大回撤15%
        "min_win_rate": 0.55,       # 最低胜率55%
        "min_diversity": 0.3,       # 最低多样性
    }

    # ===================================================================
    # compute_fitness
    # ===================================================================

    @classmethod
    def compute_fitness(
        cls,
        species_id: str,
        prediction_history: list,
        objectives: Optional[dict] = None,
    ) -> dict:
        """计算物种的引导适应度

        Args:
            species_id: 物种ID
            prediction_history: 该物种的预测历史 [{date, symbols, scores, returns}]
            objectives: 引导目标权重，默认使用DEFAULT_OBJECTIVES

        Returns:
            {
                "fitness": float,           # 综合适应度 0~1
                "profit_score": float,      # 盈利分 0~1
                "stability_score": float,   # 稳定分 0~1
                "drawdown_score": float,    # 回撤分 0~1
                "diversity_score": float,   # 多样性分 0~1
                "details": dict,            # 详细指标
            }
        """
        if objectives is None:
            objectives = cls.DEFAULT_OBJECTIVES.copy()

        # 空历史返回中性适应度
        if not prediction_history:
            logger.debug(f"species={species_id}: empty history, returning neutral fitness")
            return {
                "fitness": 0.5,
                "profit_score": 0.5,
                "stability_score": 0.5,
                "drawdown_score": 0.5,
                "diversity_score": 0.5,
                "details": {"reason": "empty_prediction_history"},
            }

        # 提取收益率序列
        returns = []
        for entry in prediction_history:
            r = entry.get("returns")
            if r is not None:
                returns.append(float(r))

        # 提取选股历史
        symbols_history = []
        for entry in prediction_history:
            syms = entry.get("symbols", [])
            if syms:
                symbols_history.append(syms)

        # 计算各维度得分
        profit_score = cls.compute_profit_score(returns)
        stability_score = cls.compute_stability_score(returns)
        drawdown_score = cls.compute_drawdown_score(returns)
        diversity_score = cls.compute_diversity_score(symbols_history)

        # 加权综合适应度
        fitness = (
            objectives.get("profit", 0.40) * profit_score
            + objectives.get("stability", 0.30) * stability_score
            + objectives.get("drawdown", 0.20) * drawdown_score
            + objectives.get("diversity", 0.10) * diversity_score
        )

        # 钳位到 [0, 1]
        fitness = max(0.0, min(1.0, fitness))

        # 收集详细指标
        details = {
            "species_id": species_id,
            "n_predictions": len(prediction_history),
            "n_returns": len(returns),
            "avg_return": sum(returns) / len(returns) if returns else 0.0,
        }

        if returns:
            win_count = sum(1 for r in returns if r > 0)
            details["win_rate"] = win_count / len(returns)
            details["max_single_loss"] = min(returns)
            details["max_single_gain"] = max(returns)

        result = {
            "fitness": round(fitness, 6),
            "profit_score": round(profit_score, 6),
            "stability_score": round(stability_score, 6),
            "drawdown_score": round(drawdown_score, 6),
            "diversity_score": round(diversity_score, 6),
            "details": details,
        }

        logger.debug(
            f"species={species_id}: fitness={fitness:.4f} "
            f"(P={profit_score:.3f} S={stability_score:.3f} "
            f"D={drawdown_score:.3f} V={diversity_score:.3f})"
        )

        return result

    # ===================================================================
    # compute_profit_score
    # ===================================================================

    @classmethod
    def compute_profit_score(cls, returns: list) -> float:
        """盈利分: 基于平均收益率，映射到0~1

        映射规则:
        - 平均收益 > 20% → 1.0
        - 平均收益 10% → 0.7
        - 平均收益 0% → 0.3
        - 平均收益 < -10% → 0.0

        使用分段线性插值实现平滑映射。
        """
        if not returns:
            return 0.5

        avg_return = sum(returns) / len(returns)

        # 分段线性映射
        if avg_return >= 0.20:
            score = 1.0
        elif avg_return >= 0.10:
            # 10% → 0.7, 20% → 1.0
            score = 0.7 + (avg_return - 0.10) / 0.10 * 0.3
        elif avg_return >= 0.0:
            # 0% → 0.3, 10% → 0.7
            score = 0.3 + avg_return / 0.10 * 0.4
        elif avg_return >= -0.10:
            # -10% → 0.0, 0% → 0.3
            score = 0.0 + (avg_return + 0.10) / 0.10 * 0.3
        else:
            score = 0.0

        return max(0.0, min(1.0, score))

    # ===================================================================
    # compute_stability_score
    # ===================================================================

    @classmethod
    def compute_stability_score(cls, returns: list) -> float:
        """稳定分: 基于胜率和收益波动

        计算逻辑:
        - 胜率 > 70% → 高分
        - 胜率 50% → 中分
        - 收益标准差小 → 加分

        综合得分 = 0.6 * 胜率分 + 0.4 * 波动分
        """
        if not returns:
            return 0.5

        n = len(returns)
        if n == 0:
            return 0.5

        # 胜率分
        win_count = sum(1 for r in returns if r > 0)
        win_rate = win_count / n

        if win_rate >= 0.70:
            win_score = 1.0
        elif win_rate >= 0.55:
            # 55% → 0.6, 70% → 1.0
            win_score = 0.6 + (win_rate - 0.55) / 0.15 * 0.4
        elif win_rate >= 0.40:
            # 40% → 0.3, 55% → 0.6
            win_score = 0.3 + (win_rate - 0.40) / 0.15 * 0.3
        else:
            # < 40% → 0.0 ~ 0.3
            win_score = max(0.0, win_rate / 0.40 * 0.3)

        # 波动分: 标准差越小越好
        avg_r = sum(returns) / n
        variance = sum((r - avg_r) ** 2 for r in returns) / n
        std_r = math.sqrt(variance)

        # 标准差映射:
        # std < 0.02 → 1.0 (极稳定)
        # std = 0.05 → 0.7
        # std = 0.10 → 0.4
        # std > 0.20 → 0.0
        if std_r <= 0.02:
            vol_score = 1.0
        elif std_r <= 0.05:
            vol_score = 1.0 - (std_r - 0.02) / 0.03 * 0.3
        elif std_r <= 0.10:
            vol_score = 0.7 - (std_r - 0.05) / 0.05 * 0.3
        elif std_r <= 0.20:
            vol_score = 0.4 - (std_r - 0.10) / 0.10 * 0.4
        else:
            vol_score = 0.0

        score = 0.6 * win_score + 0.4 * vol_score
        return max(0.0, min(1.0, score))

    # ===================================================================
    # compute_drawdown_score
    # ===================================================================

    @classmethod
    def compute_drawdown_score(cls, returns: list) -> float:
        """回撤分: 基于最大单笔亏损和连续亏损

        计算逻辑:
        - 最大单笔亏损 < 5% → 高分
        - 最大单笔亏损 > 30% → 低分
        - 连续亏损天数少 → 加分

        综合得分 = 0.6 * 最大亏损分 + 0.4 * 连续亏损分
        """
        if not returns:
            return 0.5

        # 最大单笔亏损分
        max_loss = min(returns)  # 最负的收益
        max_loss_abs = abs(max_loss) if max_loss < 0 else 0.0

        if max_loss_abs <= 0.05:
            loss_score = 1.0
        elif max_loss_abs <= 0.10:
            # 5% → 1.0, 10% → 0.7
            loss_score = 1.0 - (max_loss_abs - 0.05) / 0.05 * 0.3
        elif max_loss_abs <= 0.20:
            # 10% → 0.7, 20% → 0.3
            loss_score = 0.7 - (max_loss_abs - 0.10) / 0.10 * 0.4
        elif max_loss_abs <= 0.30:
            # 20% → 0.3, 30% → 0.0
            loss_score = 0.3 - (max_loss_abs - 0.20) / 0.10 * 0.3
        else:
            loss_score = 0.0

        # 连续亏损分
        max_consecutive_loss = 0
        current_streak = 0
        for r in returns:
            if r < 0:
                current_streak += 1
                max_consecutive_loss = max(max_consecutive_loss, current_streak)
            else:
                current_streak = 0

        # 连续亏损映射:
        # 0~2天 → 1.0
        # 3天 → 0.8
        # 5天 → 0.5
        # 10天+ → 0.0
        if max_consecutive_loss <= 2:
            streak_score = 1.0
        elif max_consecutive_loss <= 5:
            streak_score = 1.0 - (max_consecutive_loss - 2) / 3.0 * 0.5
        elif max_consecutive_loss <= 10:
            streak_score = 0.5 - (max_consecutive_loss - 5) / 5.0 * 0.5
        else:
            streak_score = 0.0

        score = 0.6 * loss_score + 0.4 * streak_score
        return max(0.0, min(1.0, score))

    # ===================================================================
    # compute_diversity_score
    # ===================================================================

    @classmethod
    def compute_diversity_score(cls, symbols_history: list) -> float:
        """多样性分: 基于选股多样性

        计算逻辑:
        - 不同股票数 / 总选股次数 → 覆盖率
        - 行业分散度（基于股票代码前缀粗略估计）
        - 与其他物种的差异化（由外部调用时补充）

        综合得分 = 0.6 * 覆盖率分 + 0.4 * 分散度分
        """
        if not symbols_history:
            return 0.5

        # 统计所有出现过的股票
        all_symbols = []
        for syms in symbols_history:
            if isinstance(syms, list):
                all_symbols.extend(syms)
            elif isinstance(syms, str):
                all_symbols.append(syms)

        if not all_symbols:
            return 0.5

        # 覆盖率分: 唯一股票数 / 总选股次数
        unique_symbols = set(all_symbols)
        total_picks = len(all_symbols)
        coverage = len(unique_symbols) / total_picks if total_picks > 0 else 0.0

        # 覆盖率映射:
        # coverage >= 0.8 → 1.0 (极高多样性)
        # coverage = 0.5 → 0.6
        # coverage = 0.2 → 0.2
        # coverage < 0.1 → 0.0
        if coverage >= 0.8:
            coverage_score = 1.0
        elif coverage >= 0.5:
            coverage_score = 0.6 + (coverage - 0.5) / 0.3 * 0.4
        elif coverage >= 0.2:
            coverage_score = 0.2 + (coverage - 0.2) / 0.3 * 0.4
        elif coverage >= 0.1:
            coverage_score = 0.0 + (coverage - 0.1) / 0.1 * 0.2
        else:
            coverage_score = 0.0

        # 分散度分: 基于股票代码前缀（交易所/板块）的分散度
        # 粗略估计: 不同前缀越多 → 分散度越高
        prefixes = Counter()
        for sym in all_symbols:
            # 提取前缀: SH6/SZ0/SZ3/BJ9 等
            sym_str = str(sym)
            if len(sym_str) >= 2:
                prefix = sym_str[:2]
            else:
                prefix = sym_str
            prefixes[prefix] += 1

        n_prefixes = len(prefixes)
        total_prefix_picks = sum(prefixes.values())

        # 分散度: 不同前缀数 / 总前缀数（归一化）
        # 1个前缀 → 0.2, 2个 → 0.5, 3+个 → 0.8~1.0
        if n_prefixes >= 4:
            dispersion_score = 1.0
        elif n_prefixes == 3:
            dispersion_score = 0.8
        elif n_prefixes == 2:
            dispersion_score = 0.5
        else:
            dispersion_score = 0.2

        # 如果某个前缀占比过高，降低分散度
        if total_prefix_picks > 0:
            max_prefix_ratio = max(prefixes.values()) / total_prefix_picks
            if max_prefix_ratio > 0.8:
                dispersion_score *= 0.5
            elif max_prefix_ratio > 0.6:
                dispersion_score *= 0.8

        score = 0.6 * coverage_score + 0.4 * dispersion_score
        return max(0.0, min(1.0, score))

    # ===================================================================
    # load_objectives
    # ===================================================================

    @classmethod
    def load_objectives(cls) -> dict:
        """从配置文件加载引导目标

        Returns:
            包含 objectives 和 thresholds 的字典。
        """
        config = ConfigLoader.load("guidance")

        if not config:
            logger.info("No guidance.yaml found, using DEFAULT_OBJECTIVES")
            return {
                "objectives": cls.DEFAULT_OBJECTIVES.copy(),
                "thresholds": cls.DEFAULT_THRESHOLDS.copy(),
            }

        objectives = config.get("objectives", cls.DEFAULT_OBJECTIVES.copy())
        thresholds = config.get("thresholds", cls.DEFAULT_THRESHOLDS.copy())

        # 校验权重和为1
        total_weight = sum(objectives.values())
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(
                f"Objectives weights sum={total_weight:.4f}, normalizing to 1.0"
            )
            if total_weight > 0:
                objectives = {k: v / total_weight for k, v in objectives.items()}

        return {
            "objectives": objectives,
            "thresholds": thresholds,
        }

    # ===================================================================
    # save_objectives
    # ===================================================================

    @classmethod
    def save_objectives(cls, objectives: dict) -> None:
        """保存引导目标到配置文件

        Args:
            objectives: 包含 objectives 和 thresholds 的字典。
        """
        config_path = PathGuard.get_config_path("guidance.yaml")

        # 构建配置内容
        obj_weights = objectives.get("objectives", cls.DEFAULT_OBJECTIVES.copy())
        thresholds = objectives.get("thresholds", cls.DEFAULT_THRESHOLDS.copy())

        # 校验权重和为1
        total_weight = sum(obj_weights.values())
        if abs(total_weight - 1.0) > 0.01 and total_weight > 0:
            obj_weights = {k: v / total_weight for k, v in obj_weights.items()}

        config_content = {
            "objectives": obj_weights,
            "thresholds": thresholds,
        }

        # 通过PathGuard写入yaml
        yaml_str = yaml.dump(config_content, default_flow_style=False, allow_unicode=True)
        PathGuard.ensure_dir(config_path.parent)
        config_path.write_text(yaml_str, encoding="utf-8")

        # 清除ConfigLoader缓存，确保下次加载读到新值
        ConfigLoader.reload("guidance")

        logger.info(f"Guidance objectives saved to {config_path}")

    # ===================================================================
    # adjust_species_weights
    # ===================================================================

    @classmethod
    def adjust_species_weights(
        cls,
        base_weights: dict,
        current_date: str,
        objectives: Optional[dict] = None,
    ) -> Optional[dict]:
        """根据历史表现调整物种权重。

        Guidance Civilization的核心功能：表现好的物种获得更多权重，
        表现差的物种权重降低。调整幅度受guidance_strength控制。

        Args:
            base_weights: 基础物种权重 {species_id: weight}
            current_date: 当前日期
            objectives: 引导目标配置

        Returns:
            调整后的权重，如果无法调整返回None
        """
        if not base_weights:
            return None

        try:
            # 加载预测历史
            pred_log_path = PathGuard.get_civilization_path("prediction_log.parquet")
            if not PathGuard.exists(pred_log_path):
                return None

            pred_log = PathGuard.read_parquet(pred_log_path)
            if pred_log.is_empty():
                return None

            # 只使用当前日期之前的数据（不偷看未来）
            date_col = pred_log["date"]
            # 过滤到当前日期之前
            past_log = pred_log.filter(pl.col("date") < pl.lit(current_date))
            if past_log.height < 5:
                # 至少需要5天的历史才能调整
                return None

            # 为每个物种计算适应度
            species_fitness = {}
            for sid in base_weights:
                # 构建该物种的预测历史
                history = cls._build_species_history(sid, past_log)
                if history:
                    fitness_result = cls.compute_fitness(sid, history, objectives)
                    species_fitness[sid] = fitness_result["fitness"]
                else:
                    species_fitness[sid] = 0.5  # 中性

            # 基于适应度调整权重
            # 调整公式: new_weight = base_weight * (0.5 + fitness * 0.5)
            # fitness=0.5 → 不变, fitness=1.0 → 加倍, fitness=0.0 → 减半
            adjusted = {}
            for sid, base_w in base_weights.items():
                fitness = species_fitness.get(sid, 0.5)
                adjustment = 0.5 + fitness * 0.5  # 范围 [0.5, 1.0]
                adjusted[sid] = base_w * adjustment

            # 归一化
            total = sum(adjusted.values())
            if total > 0:
                adjusted = {k: v / total for k, v in adjusted.items()}

            return adjusted

        except Exception as e:
            logger.warning(f"Failed to adjust species weights: {e}")
            return None

    @classmethod
    def _build_species_history(cls, species_id: str, pred_log: pl.DataFrame) -> list:
        """从prediction_log构建物种的预测历史。

        ACOS 2.1-9: 使用RealityEngine的实际收益数据替代returns=None。

        Args:
            species_id: 物种ID
            pred_log: 预测日志DataFrame

        Returns:
            [{date, symbols, returns}] 列表
        """
        history = []
        try:
            import json

            # 尝试从RealityEngine加载fitness历史
            reality_returns = cls._load_reality_returns(species_id)

            for row in pred_log.iter_rows(named=True):
                date = str(row.get("date", ""))
                species_weights_str = row.get("species_weights", "{}")
                try:
                    sw = json.loads(species_weights_str) if isinstance(species_weights_str, str) else species_weights_str
                except (json.JSONDecodeError, TypeError):
                    sw = {}

                # 检查该物种是否参与了这天的预测
                if species_id not in sw:
                    continue

                # 加载该天的top20获取该物种选出的股票
                date_compact = date.replace("-", "")
                pred_path = PathGuard.get_predictions_path(date_compact, "top20.parquet")
                if not PathGuard.exists(pred_path):
                    continue

                top20 = PathGuard.read_parquet(pred_path)
                if top20.is_empty():
                    continue

                # 找出该物种贡献的股票
                symbols = []
                for trow in top20.iter_rows(named=True):
                    contribs = trow.get("contributing_species", "[]")
                    try:
                        contrib_list = json.loads(contribs) if isinstance(contribs, str) else contribs
                    except (json.JSONDecodeError, TypeError):
                        contrib_list = []
                    if species_id in contrib_list:
                        symbols.append(trow.get("symbol", ""))

                # 获取该物种该日的实际收益
                date_key = date.replace("-", "")
                avg_return = reality_returns.get(date_key, None)

                if symbols:
                    history.append({
                        "date": date,
                        "symbols": symbols,
                        "returns": avg_return,
                    })

        except Exception as e:
            logger.debug(f"Failed to build history for {species_id}: {e}")

        return history

    @classmethod
    def _load_reality_returns(cls, species_id: str) -> dict:
        """从RealityEngine的fitness历史加载物种的实际收益。

        Returns:
            {date_compact: avg_return} 映射
        """
        try:
            from trainer.reality.reality_engine import RealityEngine
            fitness_path = PathGuard.get_reality_path("fitness", "species_fitness_history.parquet")
            if not PathGuard.exists(fitness_path):
                return {}

            history = PathGuard.read_parquet(fitness_path)
            if history.is_empty():
                return {}

            species_history = history.filter(pl.col("species_id") == species_id)
            if species_history.is_empty():
                return {}

            # 使用profit_5d作为主要收益指标
            returns = {}
            for row in species_history.iter_rows(named=True):
                date = str(row.get("date", "")).replace("-", "")
                profit_5d = row.get("profit_5d", None)
                if profit_5d is not None:
                    returns[date] = float(profit_5d)

            return returns

        except Exception:
            return {}
