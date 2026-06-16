"""Reality Engine — ACOS 2.1-9 Reality文明闭环引擎。

核心闭环:
  Prediction → Reality验证 → Species Fitness → Guidance → Scheduler → Evolution → Prediction

每天更新数据后:
  1. 验证T-3/T-5/T-10的预测（与实际涨跌对比）
  2. 计算每个物种的Species Fitness Vector
  3. 更新reality_score = Σ objective_i × fitness_i
  4. 反馈到Scheduler和Evolution

Species Fitness Vector:
  profit_3d:   3日平均收益
  profit_5d:   5日平均收益
  profit_10d:  10日平均收益
  hit_rate:    方向准确率
  drawdown:    最大回撤
  stability:   稳定性(胜率+波动)
  turnover:    换手率
  regime_match: 当前regime下的表现
  diversity:   选股多样性

存储:
  storage/reality/fitness/species_fitness_history.parquet
  storage/reality/fitness/latest_fitness.parquet
"""
import json
import os
from datetime import datetime
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("reality_engine", "trainhub")

# ---------------------------------------------------------------------------
# Fitness Schema
# ---------------------------------------------------------------------------
FITNESS_SCHEMA = {
    "date": pl.Utf8,
    "species_id": pl.Utf8,
    "profit_3d": pl.Float64,
    "profit_5d": pl.Float64,
    "profit_10d": pl.Float64,
    "hit_rate": pl.Float64,
    "drawdown": pl.Float64,
    "stability": pl.Float64,
    "turnover": pl.Float64,
    "regime_match": pl.Float64,
    "diversity": pl.Float64,
    "volatility": pl.Float64,
    "capacity": pl.Float64,
    "risk_adjusted": pl.Float64,
    "survival_score": pl.Float64,
    "alpha_score": pl.Float64,
    "reality_score": pl.Float64,
    "n_verified": pl.Int64,
    "regime": pl.Utf8,
}


class RealityEngine:
    """ACOS 2.1-9 Reality文明闭环引擎。

    每天更新数据后:
    1. 验证T-3/T-5/T-10的预测
    2. 计算Species Fitness Vector
    3. 更新reality_score
    4. 反馈到Scheduler和Evolution
    """

    # 验证窗口（天）
    VERIFY_WINDOWS = [3, 5, 10]

    # 默认目标权重（与guidance.yaml一致）
    DEFAULT_OBJECTIVES = {
        "profit": 0.25,
        "stability": 0.20,
        "drawdown": 0.15,
        "diversity": 0.10,
        "volatility": 0.10,
        "capacity": 0.10,
        "risk_adjusted": 0.10,
    }

    # ACOS 2.1 双目标适应度权重
    SURVIVAL_WEIGHTS = {
        "stability": 0.30,
        "drawdown": 0.25,
        "capacity": 0.20,
        "volatility": 0.15,
        "diversity": 0.10,
    }

    ALPHA_WEIGHTS = {
        "profit": 0.40,
        "risk_adjusted": 0.25,
        "hit_rate": 0.20,
        "regime_match": 0.15,
    }

    # EMA衰减因子
    EMA_ALPHA = 0.15

    # ===================================================================
    # verify_and_update — 每日调用入口
    # ===================================================================

    @classmethod
    def verify_and_update(cls, current_date: str) -> dict:
        """验证历史预测并更新所有物种的Fitness。

        在replay中，每天调用此方法:
        1. 查找T-3/T-5/T-10天的预测
        2. 从CS数据获取实际收益
        3. 计算每个物种的Fitness Vector
        4. 更新reality_score
        5. 保存到parquet

        Args:
            current_date: 当前日期 (YYYY-MM-DD)

        Returns:
            {species_id: {fitness_vector, reality_score}}
        """
        logger.info(f"RealityEngine.verify_and_update: {current_date}")

        # 获取交易日列表
        trading_days = cls._get_trading_days()
        if not trading_days:
            logger.warning("No trading days available for verification")
            return {}

        current_idx = cls._find_date_index(trading_days, current_date)

        # 收集所有可验证的预测
        verification_results = {}  # species_id → [{pred_date, symbol, horizon, actual_return}]

        for horizon in cls.VERIFY_WINDOWS:
            # 找到T-horizon天的日期
            pred_idx = current_idx - horizon
            if pred_idx < 0:
                continue

            pred_date = trading_days[pred_idx]
            pred_date_compact = pred_date.replace("-", "")

            # 加载该天的top20预测
            pred_path = PathGuard.get_predictions_path(pred_date_compact, "top20.parquet")
            if not PathGuard.exists(pred_path):
                continue

            try:
                top20 = PathGuard.read_parquet(pred_path)
            except Exception:
                continue

            if top20.is_empty():
                continue

            # 获取当前日期的收盘价数据（用于计算实际收益）
            current_cs = cls._load_cs_close(current_date)
            pred_cs = cls._load_cs_close(pred_date)

            if current_cs is None or pred_cs is None:
                continue

            # 计算每只股票的实际收益
            # actual_return = (close_current - close_pred) / close_pred
            returns_df = cls._compute_actual_returns(pred_cs, current_cs, pred_date, current_date)

            if returns_df.is_empty():
                continue

            # 为每个物种收集验证结果
            for row in top20.iter_rows(named=True):
                symbol = row.get("symbol", "")
                contribs = row.get("contributing_species", "[]")
                try:
                    contrib_list = json.loads(contribs) if isinstance(contribs, str) else contribs
                except (json.JSONDecodeError, TypeError):
                    contrib_list = []

                # 获取该股票的实际收益
                symbol_returns = returns_df.filter(pl.col("symbol") == symbol)
                actual_return = float(symbol_returns["return"][0]) if not symbol_returns.is_empty() else None

                if actual_return is None:
                    continue

                for sid in contrib_list:
                    if sid not in verification_results:
                        verification_results[sid] = []
                    verification_results[sid].append({
                        "pred_date": pred_date,
                        "symbol": symbol,
                        "horizon": horizon,
                        "actual_return": actual_return,
                    })

        if not verification_results:
            logger.debug(f"No verification results for {current_date}")
            return {}

        # 获取当前regime
        regime = cls._get_current_regime(current_date)

        # 计算每个物种的Fitness Vector
        all_fitness = {}
        for sid, results in verification_results.items():
            fitness = cls._compute_fitness_vector(sid, results, regime, current_date)
            all_fitness[sid] = fitness

            # 保存到历史
            cls._save_fitness_record(fitness)

        # 保存latest_fitness
        if all_fitness:
            cls._save_latest_fitness(all_fitness, current_date)

        # 更新species_registry中的reality_score
        cls._update_species_reality_scores(all_fitness)

        score_parts = [f"{sid}={f['reality_score']:.3f}" for sid, f in all_fitness.items()]
        logger.info(
            f"RealityEngine: verified {len(verification_results)} species, "
            f"scores: {', '.join(score_parts)}"
        )

        return all_fitness

    # ===================================================================
    # get_reality_score — 供Scheduler和Guidance调用
    # ===================================================================

    @classmethod
    def get_reality_score(cls, species_id: str) -> float:
        """获取物种最新的reality_score。

        供Scheduler和Guidance调用，用于权重计算。

        Args:
            species_id: 物种ID

        Returns:
            reality_score (0~1)，无数据时返回0.5（中性）
        """
        path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")
        if not PathGuard.exists(path):
            return 0.5

        try:
            df = PathGuard.read_parquet(path)
            matched = df.filter(pl.col("species_id") == species_id)
            if matched.is_empty():
                return 0.5
            return float(matched["reality_score"][0])
        except Exception:
            return 0.5

    @classmethod
    def get_all_reality_scores(cls) -> dict:
        """获取所有物种最新的reality_score。

        Returns:
            {species_id: reality_score}
        """
        path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")
        if not PathGuard.exists(path):
            return {}

        try:
            df = PathGuard.read_parquet(path)
            return dict(zip(df["species_id"].to_list(), df["reality_score"].to_list()))
        except Exception:
            return {}

    @classmethod
    def get_dual_fitness_scores(cls) -> dict:
        """获取所有物种最新的双目标适应度（survival_score和alpha_score）。

        ACOS 2.1: 供CivilizationAllocator的Regime自适应调度使用。

        Returns:
            {species_id: {"survival_score": float, "alpha_score": float}}
        """
        path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")
        if not PathGuard.exists(path):
            return {}

        try:
            df = PathGuard.read_parquet(path)
            result = {}
            for row in df.iter_rows(named=True):
                sid = row.get("species_id", "")
                result[sid] = {
                    "survival_score": row.get("survival_score", 0.5),
                    "alpha_score": row.get("alpha_score", 0.5),
                }
            return result
        except Exception:
            return {}

    # ===================================================================
    # get_fitness_vector — 获取物种完整Fitness Vector
    # ===================================================================

    @classmethod
    def get_fitness_vector(cls, species_id: str) -> dict:
        """获取物种最新的完整Fitness Vector。

        Args:
            species_id: 物种ID

        Returns:
            Fitness Vector字典，无数据时返回中性值
        """
        path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")
        if not PathGuard.exists(path):
            return cls._neutral_fitness(species_id)

        try:
            df = PathGuard.read_parquet(path)
            matched = df.filter(pl.col("species_id") == species_id)
            if matched.is_empty():
                return cls._neutral_fitness(species_id)
            return matched.row(0, named=True)
        except Exception:
            return cls._neutral_fitness(species_id)

    # ===================================================================
    # check_reality_driven_evolution — Reality驱动的进化触发
    # ===================================================================

    @classmethod
    def check_reality_driven_evolution(cls, current_date: str) -> dict:
        """检查是否需要Reality驱动的定向进化。

        触发条件:
        1. 某Regime下所有物种的reality_score < 0.4，持续15天
        2. 存在"僵尸物种"（权重0%且reality_score < 0.3超过20天）

        Returns:
            {
                "should_evolve": bool,
                "reason": str,
                "target_regime": str,  # 需要补强的regime
                "weak_species": list,  # 需要淘汰的物种
                "missing_capabilities": list,  # 缺失的能力
            }
        """
        # 加载最近15天的fitness历史
        fitness_path = PathGuard.get_reality_path("fitness", "species_fitness_history.parquet")
        if not PathGuard.exists(fitness_path):
            return {"should_evolve": False, "reason": "No fitness history"}

        try:
            history = PathGuard.read_parquet(fitness_path)
            if history.is_empty() or history.height < 15:
                return {"should_evolve": False, "reason": "Insufficient history"}

            # 检查条件1: 某Regime下reality_score持续偏低
            recent = history.sort("date", descending=True).head(15)

            # 按regime分组检查
            regime_scores = {}
            for row in recent.iter_rows(named=True):
                regime = row.get("regime", "unknown")
                rs = row.get("reality_score", 0.5)
                if regime not in regime_scores:
                    regime_scores[regime] = []
                regime_scores[regime].append(rs)

            weak_regime = None
            for regime, scores in regime_scores.items():
                avg_score = sum(scores) / len(scores) if scores else 0.5
                if avg_score < 0.4 and len(scores) >= 10:
                    weak_regime = regime
                    break

            # 检查条件2: 僵尸物种
            latest_path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")
            weak_species = []
            if PathGuard.exists(latest_path):
                latest = PathGuard.read_parquet(latest_path)
                for row in latest.iter_rows(named=True):
                    rs = row.get("reality_score", 0.5)
                    if rs < 0.3:
                        weak_species.append(row["species_id"])

            should_evolve = weak_regime is not None or len(weak_species) > 0

            # 确定缺失的能力
            missing_capabilities = []
            if weak_regime:
                if weak_regime in ("panic", "bear"):
                    missing_capabilities.append("reversal")
                    missing_capabilities.append("quality")
                elif weak_regime in ("bull", "euphoria"):
                    missing_capabilities.append("momentum")
                    missing_capabilities.append("breakout")
                else:
                    missing_capabilities.append("volume_price")
                    missing_capabilities.append("rotation")

            reason_parts = []
            if weak_regime:
                reason_parts.append(f"Weak regime: {weak_regime}")
            if weak_species:
                reason_parts.append(f"Weak species: {weak_species}")

            return {
                "should_evolve": should_evolve,
                "reason": "; ".join(reason_parts) if reason_parts else "No evolution trigger",
                "target_regime": weak_regime or "",
                "weak_species": weak_species,
                "missing_capabilities": missing_capabilities,
            }

        except Exception as e:
            logger.warning(f"check_reality_driven_evolution failed: {e}")
            return {"should_evolve": False, "reason": f"Error: {e}"}

    # ===================================================================
    # Internal: Fitness Vector计算
    # ===================================================================

    @classmethod
    def _compute_fitness_vector(
        cls,
        species_id: str,
        verification_results: list,
        regime: str,
        current_date: str,
    ) -> dict:
        """计算物种的Fitness Vector。

        Args:
            species_id: 物种ID
            verification_results: [{pred_date, symbol, horizon, actual_return}]
            regime: 当前市场状态
            current_date: 当前日期

        Returns:
            完整的Fitness记录字典
        """
        if not verification_results:
            return cls._neutral_fitness_record(species_id, current_date, regime)

        returns = [r["actual_return"] for r in verification_results]
        symbols = [r["symbol"] for r in verification_results]
        horizons = [r["horizon"] for r in verification_results]

        # 按时间窗口分组计算收益
        profit_3d = cls._avg_return_by_horizon(returns, horizons, 3)
        profit_5d = cls._avg_return_by_horizon(returns, horizons, 5)
        profit_10d = cls._avg_return_by_horizon(returns, horizons, 10)

        # hit_rate: 方向准确率（收益>0的比例）
        positive_count = sum(1 for r in returns if r > 0)
        hit_rate = positive_count / len(returns) if returns else 0.5

        # drawdown: 最大回撤（最负的收益）
        drawdown = min(returns) if returns else 0.0
        drawdown_score = max(0.0, 1.0 + drawdown * 5)  # -20%→0, 0%→1.0

        # stability: 胜率 + 波动率
        win_rate = hit_rate
        if len(returns) > 1:
            avg_r = sum(returns) / len(returns)
            variance = sum((r - avg_r) ** 2 for r in returns) / len(returns)
            std_r = variance ** 0.5
            vol_score = max(0.0, 1.0 - std_r * 10)  # std=0.1→0, std=0→1
        else:
            vol_score = 0.5
        stability = 0.6 * win_rate + 0.4 * vol_score

        # turnover: 换手率（与前一日的选股重叠度越低，换手率越高）
        turnover = cls._compute_turnover(species_id, current_date)

        # regime_match: 当前regime下的表现
        regime_results = [r for r in verification_results]
        regime_match = sum(1 for r in [rr["actual_return"] for rr in regime_results] if r > 0) / len(regime_results) if regime_results else 0.5

        # diversity: 选股多样性
        unique_symbols = len(set(symbols))
        total_picks = len(symbols)
        diversity = unique_symbols / total_picks if total_picks > 0 else 0.5

        # volatility: 收益波动率（低波动=高分）
        if len(returns) > 1:
            avg_r = sum(returns) / len(returns)
            variance = sum((r - avg_r) ** 2 for r in returns) / len(returns)
            std_r = variance ** 0.5
            volatility_raw = std_r
        else:
            volatility_raw = 0.02
        volatility_score = max(0.0, min(1.0, 1.0 - volatility_raw * 20))  # std=0.05→0, std=0→1

        # capacity: 资金容量（从CS数据获取成交额，评估可承载资金量）
        capacity_score = cls._compute_capacity_score(species_id, current_date, symbols)

        # risk_adjusted: 风险调整收益（Sharpe-like: profit / volatility）
        if volatility_raw > 0.001:
            sharpe = (profit_5d / volatility_raw) if volatility_raw > 0 else 0.0
        else:
            sharpe = 0.0
        risk_adjusted_score = max(0.0, min(1.0, 0.5 + sharpe * 2))  # sharpe=0.25→1.0, sharpe=-0.25→0

        # 计算reality_score = Σ objective_i × fitness_i
        objectives = cls._load_objectives()

        # 将各维度映射到0~1
        profit_score = max(0.0, min(1.0, 0.5 + profit_5d * 5))  # 5d收益为主
        stability_score = max(0.0, min(1.0, stability))
        drawdown_score_norm = max(0.0, min(1.0, drawdown_score))
        diversity_score = max(0.0, min(1.0, diversity))

        # ACOS 2.1 双目标适应度
        # survival_score: 稳定、低回撤、容量、持续性
        survival_score = (
            cls.SURVIVAL_WEIGHTS["stability"] * stability_score
            + cls.SURVIVAL_WEIGHTS["drawdown"] * drawdown_score_norm
            + cls.SURVIVAL_WEIGHTS["capacity"] * capacity_score
            + cls.SURVIVAL_WEIGHTS["volatility"] * volatility_score
            + cls.SURVIVAL_WEIGHTS["diversity"] * diversity_score
        )
        survival_score = max(0.0, min(1.0, survival_score))

        # alpha_score: 赔率、爆发力、收益尾部
        alpha_score = (
            cls.ALPHA_WEIGHTS["profit"] * profit_score
            + cls.ALPHA_WEIGHTS["risk_adjusted"] * risk_adjusted_score
            + cls.ALPHA_WEIGHTS["hit_rate"] * hit_rate
            + cls.ALPHA_WEIGHTS["regime_match"] * regime_match
        )
        alpha_score = max(0.0, min(1.0, alpha_score))

        # reality_score: 保留原有计算以兼容，同时受双目标影响
        reality_score = (
            objectives.get("profit", 0.25) * profit_score
            + objectives.get("stability", 0.20) * stability_score
            + objectives.get("drawdown", 0.15) * drawdown_score_norm
            + objectives.get("diversity", 0.10) * diversity_score
            + objectives.get("volatility", 0.10) * volatility_score
            + objectives.get("capacity", 0.10) * capacity_score
            + objectives.get("risk_adjusted", 0.10) * risk_adjusted_score
        )

        # EMA平滑: 与上一次的reality_score做EMA
        prev_score = cls.get_reality_score(species_id)
        reality_score = (1 - cls.EMA_ALPHA) * prev_score + cls.EMA_ALPHA * reality_score
        reality_score = max(0.0, min(1.0, reality_score))

        return {
            "date": current_date,
            "species_id": species_id,
            "profit_3d": round(profit_3d, 6),
            "profit_5d": round(profit_5d, 6),
            "profit_10d": round(profit_10d, 6),
            "hit_rate": round(hit_rate, 6),
            "drawdown": round(drawdown, 6),
            "stability": round(stability, 6),
            "turnover": round(turnover, 6),
            "regime_match": round(regime_match, 6),
            "diversity": round(diversity, 6),
            "volatility": round(volatility_raw, 6),
            "capacity": round(capacity_score, 6),
            "risk_adjusted": round(risk_adjusted_score, 6),
            "survival_score": round(survival_score, 6),
            "alpha_score": round(alpha_score, 6),
            "reality_score": round(reality_score, 6),
            "n_verified": len(verification_results),
            "regime": regime,
        }

    # ===================================================================
    # Internal: 数据加载
    # ===================================================================

    @classmethod
    def _get_trading_days(cls) -> list:
        """获取交易日列表"""
        cs_base = PathGuard.get_cs_path("daily")
        if not os.path.exists(cs_base):
            return []

        trading_days = []
        if os.path.isdir(cs_base):
            for year_dir in sorted(os.listdir(cs_base)):
                if not year_dir.startswith("year="):
                    continue
                year_path = os.path.join(cs_base, year_dir)
                if not os.path.isdir(year_path):
                    continue
                for month_dir in sorted(os.listdir(year_path)):
                    if not month_dir.startswith("month="):
                        continue
                    month_path = os.path.join(year_path, month_dir)
                    for f in os.listdir(month_path):
                        if f.endswith(".parquet"):
                            try:
                                df = pl.read_parquet(
                                    os.path.join(month_path, f),
                                    columns=["date"],
                                )
                                for d in df["date"].unique().sort().to_list():
                                    trading_days.append(str(d)[:10])
                            except Exception:
                                pass

        return sorted(set(trading_days))

    @classmethod
    def _find_date_index(cls, trading_days: list, date_str: str) -> int:
        """在交易日列表中找到指定日期的索引"""
        for i, d in enumerate(trading_days):
            if d == date_str or d.replace("-", "") == date_str.replace("-", ""):
                return i
        # 如果找不到精确匹配，找最近的
        target = date_str.replace("-", "")
        for i, d in enumerate(trading_days):
            if d.replace("-", "") <= target:
                continue
            return i - 1
        return len(trading_days) - 1

    @classmethod
    def _load_cs_close(cls, date_str: str) -> Optional[pl.DataFrame]:
        """加载指定日期的收盘价数据（从raw数据获取，CS不含close列）"""
        try:
            if "-" in date_str:
                parts = date_str.split("-")
                year, month = int(parts[0]), int(parts[1])
            else:
                year, month = int(date_str[:4]), int(date_str[4:6])

            # CS数据不含close列，从raw数据加载
            raw_path = PathGuard.get_raw_path("daily")
            month_path = os.path.join(raw_path, f"year={year}", f"month={month:02d}")
            if not os.path.isdir(month_path):
                return None

            frames = []
            for f in os.listdir(month_path):
                if f.endswith(".parquet"):
                    df = pl.read_parquet(os.path.join(month_path, f))
                    if not df.is_empty() and "close" in df.columns:
                        frames.append(df)

            if not frames:
                return None

            combined = pl.concat(frames)

            if "date" in combined.columns:
                target_date = date_str.replace("-", "")
                combined = combined.with_columns(
                    pl.col("date").cast(pl.Utf8).str.replace_all("-", "").alias("date_str")
                )
                filtered = combined.filter(pl.col("date_str") == target_date)
                if not filtered.is_empty():
                    result = filtered.select("symbol", "close")
                    return result

            return None
        except Exception as e:
            logger.debug(f"Failed to load close prices for {date_str}: {e}")
            return None

    @classmethod
    def _compute_actual_returns(
        cls,
        pred_cs: pl.DataFrame,
        current_cs: pl.DataFrame,
        pred_date: str,
        current_date: str,
    ) -> pl.DataFrame:
        """计算实际收益率"""
        if pred_cs is None or current_cs is None:
            return pl.DataFrame()

        # 确保列名一致
        pred_close = pred_cs.select("symbol", pl.col("close").alias("pred_close"))
        curr_close = current_cs.select("symbol", pl.col("close").alias("curr_close"))

        # Join on symbol
        joined = pred_close.join(curr_close, on="symbol", how="inner")

        if joined.is_empty():
            return pl.DataFrame()

        # 计算收益率
        returns = joined.with_columns(
            ((pl.col("curr_close") - pl.col("pred_close")) / pl.col("pred_close")).alias("return")
        ).select("symbol", "return")

        return returns

    @classmethod
    def _get_current_regime(cls, date_str: str) -> str:
        """获取当前市场状态"""
        try:
            from trainer.reality.reality_slice_engine import RealitySliceEngine
            slice_data = RealitySliceEngine.get_slice(date_str)
            return slice_data.get("regime", "range")
        except Exception:
            return "range"

    @classmethod
    def _compute_turnover(cls, species_id: str, current_date: str) -> float:
        """计算物种的换手率"""
        try:
            date_compact = current_date.replace("-", "")
            pred_path = PathGuard.get_predictions_path(date_compact, "top20.parquet")
            if not PathGuard.exists(pred_path):
                return 0.5

            current_top20 = PathGuard.read_parquet(pred_path)
            current_symbols = set()
            for row in current_top20.iter_rows(named=True):
                contribs = row.get("contributing_species", "[]")
                try:
                    contrib_list = json.loads(contribs) if isinstance(contribs, str) else contribs
                except:
                    contrib_list = []
                if species_id in contrib_list:
                    current_symbols.add(row.get("symbol", ""))

            # 获取前一天的选股
            trading_days = cls._get_trading_days()
            current_idx = cls._find_date_index(trading_days, current_date)
            if current_idx <= 0:
                return 0.5

            prev_date = trading_days[current_idx - 1].replace("-", "")
            prev_path = PathGuard.get_predictions_path(prev_date, "top20.parquet")
            if not PathGuard.exists(prev_path):
                return 0.5

            prev_top20 = PathGuard.read_parquet(prev_path)
            prev_symbols = set()
            for row in prev_top20.iter_rows(named=True):
                contribs = row.get("contributing_species", "[]")
                try:
                    contrib_list = json.loads(contribs) if isinstance(contribs, str) else contribs
                except:
                    contrib_list = []
                if species_id in contrib_list:
                    prev_symbols.add(row.get("symbol", ""))

            if not prev_symbols:
                return 0.5

            # 换手率 = 新增股票数 / 总股票数
            new_symbols = current_symbols - prev_symbols
            all_symbols = current_symbols | prev_symbols
            turnover = len(new_symbols) / len(all_symbols) if all_symbols else 0.5

            return turnover

        except Exception:
            return 0.5

    @classmethod
    def _compute_capacity_score(cls, species_id: str, current_date: str, symbols: list) -> float:
        """计算物种的资金容量得分。

        基于选股的成交额评估可承载资金量:
        - 成交额越大，资金容量越高
        - 映射到0~1: 成交额>1亿→1.0, <1000万→0.3
        """
        try:
            cs = cls._load_cs_close(current_date)
            if cs is None or cs.is_empty():
                return 0.5

            symbol_set = set(symbols)
            if "amount" not in cs.columns:
                return 0.5

            selected = cs.filter(pl.col("symbol").is_in(symbol_set))
            if selected.is_empty():
                return 0.5

            # amount单位是万元，计算平均成交额
            avg_amount = selected["amount"].mean()
            if avg_amount is None:
                return 0.5

            # 映射: 1000万→0.3, 5000万→0.6, 1亿→0.8, 5亿→1.0
            capacity = max(0.3, min(1.0, 0.3 + (avg_amount / 10000) * 0.14))
            return capacity

        except Exception:
            return 0.5

    @classmethod
    def _load_objectives(cls) -> dict:
        """加载引导目标权重"""
        try:
            from core.config_loader import ConfigLoader
            config = ConfigLoader.load("guidance")
            if config and "objectives" in config:
                return config["objectives"]
        except Exception:
            pass
        return cls.DEFAULT_OBJECTIVES.copy()

    # ===================================================================
    # Internal: 辅助方法
    # ===================================================================

    @classmethod
    def _avg_return_by_horizon(cls, returns: list, horizons: list, target_horizon: int) -> float:
        """按时间窗口计算平均收益"""
        matching = [r for r, h in zip(returns, horizons) if h == target_horizon]
        if not matching:
            # 如果没有精确匹配，使用所有数据
            return sum(returns) / len(returns) if returns else 0.0
        return sum(matching) / len(matching)

    @classmethod
    def _neutral_fitness(cls, species_id: str) -> dict:
        """返回中性Fitness Vector"""
        return {
            "species_id": species_id,
            "profit_3d": 0.0,
            "profit_5d": 0.0,
            "profit_10d": 0.0,
            "hit_rate": 0.5,
            "drawdown": 0.0,
            "stability": 0.5,
            "turnover": 0.5,
            "regime_match": 0.5,
            "diversity": 0.5,
            "survival_score": 0.5,
            "alpha_score": 0.5,
            "reality_score": 0.5,
            "n_verified": 0,
            "regime": "range",
        }

    @classmethod
    def _neutral_fitness_record(cls, species_id: str, date_str: str, regime: str) -> dict:
        """返回中性Fitness记录"""
        record = cls._neutral_fitness(species_id)
        record["date"] = date_str
        record["regime"] = regime
        return record

    # ===================================================================
    # Internal: 存储
    # ===================================================================

    @classmethod
    def _save_fitness_record(cls, fitness: dict) -> None:
        """保存单条Fitness记录到历史"""
        path = PathGuard.get_reality_path("fitness", "species_fitness_history.parquet")

        row = pl.DataFrame([fitness])

        if PathGuard.exists(path):
            try:
                existing = PathGuard.read_parquet(path)
                # Schema兼容
                for col in row.columns:
                    if col not in existing.columns:
                        existing = existing.with_columns(
                            pl.lit(None).cast(row[col].dtype).alias(col)
                        )
                for col in existing.columns:
                    if col not in row.columns:
                        row = row.with_columns(
                            pl.lit(None).cast(existing[col].dtype).alias(col)
                        )
                combined = pl.concat([existing, row])
                PathGuard.write_parquet(combined, path)
            except Exception as e:
                logger.warning(f"Failed to append fitness record: {e}")
        else:
            PathGuard.write_parquet(row, path)

    @classmethod
    def _save_latest_fitness(cls, all_fitness: dict, current_date: str) -> None:
        """保存最新的Fitness（覆盖更新）"""
        path = PathGuard.get_reality_path("fitness", "latest_fitness.parquet")

        rows = []
        for sid, fitness in all_fitness.items():
            rows.append(fitness)

        if rows:
            df = pl.DataFrame(rows)
            PathGuard.write_parquet(df, path)

    @classmethod
    def _update_species_reality_scores(cls, all_fitness: dict) -> None:
        """更新species_registry中的reality_score和alpha_score"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return

        try:
            species_df = PathGuard.read_parquet(path)
            if species_df.is_empty():
                return

            # 构建更新映射
            score_map = {}
            alpha_map = {}
            for sid, fitness in all_fitness.items():
                score_map[sid] = fitness.get("reality_score", 0.5)
                alpha_map[sid] = fitness.get("alpha_score", 0.5)

            # 更新reality_score列
            if "reality_score" in species_df.columns:
                new_scores = []
                for row in species_df.iter_rows(named=True):
                    sid = row["species_id"]
                    new_scores.append(score_map.get(sid, row["reality_score"]))
                species_df = species_df.with_columns(
                    pl.Series("reality_score", new_scores).cast(pl.Float64)
                )
            else:
                new_scores = []
                for row in species_df.iter_rows(named=True):
                    sid = row["species_id"]
                    new_scores.append(score_map.get(sid, 0.5))
                species_df = species_df.with_columns(
                    pl.Series("reality_score", new_scores).cast(pl.Float64)
                )

            # 更新alpha_score列
            if "alpha_score" in species_df.columns:
                new_alphas = []
                for row in species_df.iter_rows(named=True):
                    sid = row["species_id"]
                    new_alphas.append(alpha_map.get(sid, row.get("alpha_score", 0.0)))
                species_df = species_df.with_columns(
                    pl.Series("alpha_score", new_alphas).cast(pl.Float64)
                )
            else:
                new_alphas = []
                for row in species_df.iter_rows(named=True):
                    sid = row["species_id"]
                    new_alphas.append(alpha_map.get(sid, 0.0))
                species_df = species_df.with_columns(
                    pl.Series("alpha_score", new_alphas).cast(pl.Float64)
                )

            PathGuard.write_parquet(species_df, path)
        except Exception as e:
            logger.warning(f"Failed to update species reality scores: {e}")
