"""Civilization Runtime - ACOS 2.1 文明运行时。

ACOS 2.1 规范修正:
  Slice粗发现 → Replay真正发现 → Reality验证 → Guidance补生态位

核心变更:
  1. Behavioral Regime: 物种行为反推市场状态 (非市场→物种)
  2. Reality反馈闭环: fitness连续映射到权重 (非三档硬编码)
  3. Species权重使用 reality_score (非 performance_score)

每日运行流程:
  Reality Update → Reality Drift → Behavioral Regime →
  Civilization Scheduling → Prediction → Prediction Log

Bootstrap Replay: 首次完整进化出物种后，重演最近30-60个交易日建立Reality历史。
Evolution Trigger: Reality Score下降或灭绝>40%时触发重新进化。

存储:
  storage/civilization/prediction_log.parquet  — 预测日志
  storage/predictions/                         — TopN输出
"""
import json
import os
from collections import Counter

import polars as pl
from typing import Optional
from datetime import datetime, timedelta

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("civilization_runtime", "trainhub")

# ---------------------------------------------------------------------------
# Prediction Log Schema
# ---------------------------------------------------------------------------
PREDICTION_LOG_SCHEMA = {
    "date": pl.Utf8,
    "niche_signature": pl.Utf8,
    "market_regime": pl.Utf8,
    "strategy_allocation": pl.Utf8,
    "species_weights": pl.Utf8,
    "top_n_codes": pl.Utf8,
    "extinction": pl.Boolean,
    "confidence": pl.Float64,
}


class CivilizationRuntime:
    """ACOS 2.1-7 文明运行时。

    每日运行流程:
    Reality Update → Reality Drift → Niche Discovery →
    Civilization Scheduling → Prediction → Prediction Log
    """

    # ===================================================================
    # daily_run
    # ===================================================================

    @classmethod
    def daily_run(cls, date_str: Optional[str] = None) -> dict:
        """执行每日文明运行时。

        Step 1: Reality Update (T-3/T-5/T-10 predictions)
        Step 2: Reality Drift Monitor
        Step 3: Niche Discovery (identify current ecology)
        Step 4: Civilization Scheduling (dynamic weight allocation)
        Step 5: Production Prediction (output today's prediction)
        Step 6: Prediction Log (save for future verification)

        Args:
            date_str: 日期字符串，默认为今天。

        Returns:
            运行结果字典，包含每步状态和最终预测。
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        logger.info(f"=== CivilizationRuntime daily_run START: {date_str} ===")

        result = {
            "date": date_str,
            "step1_reality_update": {},
            "step2_reality_drift": {},
            "step3_niche_discovery": {},
            "step4_civilization_scheduling": {},
            "step5_production_prediction": {},
            "step6_prediction_log": {},
            "evolution_trigger": {},
            "prediction": None,
        }

        # ---- Step 1: Reality Update + Slice Discovery ----
        try:
            from trainer.reality.reality_monitor import RealityMonitor

            reality_update = RealityMonitor.update_reality(date_str)
            result["step1_reality_update"] = reality_update
            logger.info(f"Step 1 Reality Update: {reality_update}")
        except Exception as e:
            logger.warning(f"Step 1 Reality Update failed: {e}")
            result["step1_reality_update"] = {"error": str(e)}

        # ACOS 2.1: 增量更新 Slice Discovery (激活切片发现)
        try:
            from trainer.reality.reality_slice_engine import RealitySliceEngine
            RealitySliceEngine.update_incremental(date_str)
            logger.info(f"Step 1b Slice Discovery: incremental update for {date_str}")
        except Exception as e:
            logger.debug(f"Step 1b Slice Discovery skipped: {e}")

        # ---- Step 2: Reality Drift Monitor ----
        try:
            from trainer.reality.reality_monitor import RealityMonitor

            drift = RealityMonitor.check_drift(n_days=20)
            result["step2_reality_drift"] = drift
            logger.info(f"Step 2 Reality Drift: status={drift.get('drift_status', 'unknown')}")
        except Exception as e:
            logger.warning(f"Step 2 Reality Drift failed: {e}")
            result["step2_reality_drift"] = {"error": str(e)}

        # ---- Step 3: Niche Discovery ----
        try:
            from trainer.civilization.civilization_allocator import NicheMatcher

            niche = NicheMatcher.match(date_str)
            result["step3_niche_discovery"] = niche
            logger.info(f"Step 3 Niche Discovery: signature={niche.get('niche_signature', '')}")
        except Exception as e:
            logger.warning(f"Step 3 Niche Discovery failed: {e}")
            result["step3_niche_discovery"] = {"error": str(e)}

        # ---- Step 4: Civilization Scheduling ----
        try:
            from trainer.civilization.civilization_allocator import CivilizationAllocator

            allocation = CivilizationAllocator.allocate(date_str)
            result["step4_civilization_scheduling"] = {
                "market_regime": allocation.market_regime,
                "niche_signature": allocation.niche_signature,
                "strategy_allocation": allocation.strategy_allocation,
                "species_weights": allocation.species_weights,
                "extinction": allocation.extinction,
                "confidence": allocation.confidence,
                "persistence": allocation.persistence,
                "reality_weights": allocation.reality_weights,
            }
            logger.info(
                f"Step 4 Scheduling: regime={allocation.market_regime}, "
                f"extinction={allocation.extinction}, "
                f"confidence={allocation.confidence:.3f}"
            )
        except Exception as e:
            logger.warning(f"Step 4 Civilization Scheduling failed: {e}")
            result["step4_civilization_scheduling"] = {"error": str(e)}
            allocation = None

        # ---- Step 5: Production Prediction ----
        try:
            prediction = cls.predict(date_str)
            result["step5_production_prediction"] = prediction
            result["prediction"] = prediction
            logger.info(
                f"Step 5 Prediction: top_n={len(prediction.get('top_n', []))}, "
                f"extinction={prediction.get('extinction', False)}"
            )
        except Exception as e:
            logger.warning(f"Step 5 Production Prediction failed: {e}")
            result["step5_production_prediction"] = {"error": str(e)}

        # ---- Step 6: Prediction Log ----
        try:
            log_result = cls._save_prediction_log(date_str, result)
            result["step6_prediction_log"] = log_result
            logger.info(f"Step 6 Prediction Log saved: {log_result}")
        except Exception as e:
            logger.warning(f"Step 6 Prediction Log failed: {e}")
            result["step6_prediction_log"] = {"error": str(e)}

        # ---- Check Evolution Trigger ----
        try:
            trigger = cls.check_evolution_trigger()
            result["evolution_trigger"] = trigger
            if trigger.get("should_evolve", False):
                logger.warning(f"Evolution trigger: {trigger.get('reason', '')}")
        except Exception as e:
            logger.warning(f"Evolution trigger check failed: {e}")

        logger.info(f"=== CivilizationRuntime daily_run END: {date_str} ===")
        return result

    # ===================================================================
    # bootstrap_replay
    # ===================================================================

    @classmethod
    def bootstrap_replay(cls, n_days: int = 40, start_date: str = None, end_date: str = None) -> dict:
        """Bootstrap Replay — 重演指定日期范围建立Reality历史。

        支持两种模式：
        1. n_days模式：重演最近N个交易日（默认）
        2. 日期范围模式：--start-date 2026-05-20 --end-date 2026-05-28

        在首次完整进化出物种后，不能直接预测。
        需要先逐日重演最近30-60个交易日，每天:
        1. 用当天已有数据识别Niche
        2. 调用Scheduler
        3. 生成Prediction
        4. 记录Prediction Log

        注意: 不能偷看未来，只能使用当天之前的数据。

        Args:
            n_days: 重演天数，默认40。当start_date/end_date指定时忽略。
            start_date: 起始日期 (YYYY-MM-DD)，可选。
            end_date: 结束日期 (YYYY-MM-DD)，可选，默认最新交易日。

        Returns:
            重演结果字典。
        """
        logger.info(f"=== Bootstrap Replay START: n_days={n_days}, start_date={start_date}, end_date={end_date} ===")

        # Get trading days from CS daily data (authoritative source)
        trading_days = cls._load_trading_days()
        if not trading_days:
            logger.warning("Bootstrap: no trading days found in CS data")
            return {
                "status": "failed",
                "reason": "No trading days in CS data",
                "replayed_days": 0,
            }

        # Sort trading days
        sorted_days = sorted(trading_days)

        if start_date or end_date:
            # 日期范围模式
            from datetime import date as date_type

            if start_date:
                start_d = start_date.replace("-", "") if "-" in start_date else start_date
                start_d = f"{start_d[:4]}-{start_d[4:6]}-{start_d[6:8]}"
            else:
                start_d = None

            if end_date:
                end_d = end_date.replace("-", "") if "-" in end_date else end_date
                end_d = f"{end_d[:4]}-{end_d[4:6]}-{end_d[6:8]}"
            else:
                end_d = None

            # Filter trading days within range
            replay_dates = []
            for d in sorted_days:
                d_str = str(d)
                if len(d_str) == 8:
                    d_str = f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:8]}"
                if start_d and d_str < start_d:
                    continue
                if end_d and d_str > end_d:
                    continue
                replay_dates.append(d)

            if not replay_dates:
                logger.warning(f"Bootstrap: no trading days in range {start_date}~{end_date}")
                return {
                    "status": "failed",
                    "reason": f"No trading days in range {start_date}~{end_date}",
                    "replayed_days": 0,
                }
        else:
            # n_days模式
            latest_complete = sorted_days[-1]
            try:
                latest_idx = sorted_days.index(latest_complete)
            except ValueError:
                latest_idx = len(sorted_days) - 1

            start_idx = max(0, latest_idx - n_days + 1)
            replay_dates = sorted_days[start_idx:latest_idx + 1]

        if not replay_dates:
            logger.warning("Bootstrap: no replay dates available")
            return {
                "status": "failed",
                "reason": "No replay dates available",
                "replayed_days": 0,
            }

        logger.info(f"Bootstrap: replaying {len(replay_dates)} days")

        # ACOS 2.1: 确保 Reality Library 存在 (Slice粗发现前置条件)
        try:
            from trainer.reality.reality_slice_engine import RealitySliceEngine
            library = RealitySliceEngine.load_library()
            if library.is_empty():
                logger.info("Bootstrap: Reality Library empty, building from market snapshots...")
                RealitySliceEngine.build_reality_library()
                logger.info("Bootstrap: Reality Library built successfully")
        except Exception as e:
            logger.warning(f"Bootstrap: Reality Library build skipped: {e}")

        replay_results = []
        success_count = 0
        error_count = 0

        for date_val in replay_dates:
            date_str = str(date_val)
            # Normalize date format
            if len(date_str) == 10 and "-" in date_str:
                pass  # already YYYY-MM-DD
            else:
                date_str = date_str[:10]

            try:
                # Step 0: Reality验证 — 验证T-3/T-5/T-10的预测，更新Species Fitness
                # 这是闭环的关键：先验证历史预测，再基于更新后的Fitness做今天的预测
                if success_count >= 3:
                    try:
                        from trainer.reality.reality_engine import RealityEngine
                        RealityEngine.verify_and_update(date_str)
                    except Exception as re_err:
                        logger.debug(f"Reality verification skipped: {re_err}")

                # Step 1: NicheMatcher (uses data up to this date only)
                from trainer.civilization.civilization_allocator import NicheMatcher

                niche = NicheMatcher.match(date_str)

                # Step 2: CivilizationAllocator (Scheduler)
                from trainer.civilization.civilization_allocator import CivilizationAllocator

                allocation = CivilizationAllocator.allocate(date_str)

                # Step 3: Generate Prediction
                prediction = cls.predict(date_str)

                # Step 4: Record Prediction Log
                log_entry = {
                    "date": date_str,
                    "niche_signature": niche.get("niche_signature", ""),
                    "prediction_n": len(prediction.get("top_n", [])),
                    "extinction": prediction.get("extinction", False),
                }
                cls._save_prediction_log(date_str, {
                    "step3_niche_discovery": niche,
                    "step4_civilization_scheduling": {
                        "market_regime": allocation.market_regime,
                        "niche_signature": allocation.niche_signature,
                        "strategy_allocation": allocation.strategy_allocation,
                        "species_weights": allocation.species_weights,
                        "extinction": allocation.extinction,
                        "confidence": allocation.confidence,
                    },
                    "step5_production_prediction": prediction,
                })

                # Step 5: Species Evolution Check (every 10 days)
                if success_count > 0 and success_count % 10 == 0:
                    try:
                        from trainer.civilization.species_evolver import SpeciesEvolver
                        evo_result = SpeciesEvolver.check_evolution(date_str)
                        if evo_result.get("action") != "none":
                            logger.info(
                                f"Evolution triggered on {date_str}: "
                                f"action={evo_result['action']} "
                                f"extinct={evo_result.get('extinct_species', [])} "
                                f"born={evo_result.get('new_species', [])}"
                            )
                    except Exception as evo_err:
                        logger.debug(f"Evolution check skipped: {evo_err}")

                replay_results.append(log_entry)
                success_count += 1

            except Exception as e:
                logger.warning(f"Bootstrap replay failed for {date_str}: {e}")
                replay_results.append({
                    "date": date_str,
                    "error": str(e),
                })
                error_count += 1

        result = {
            "ok": success_count > 0,
            "n_days_replayed": success_count,
            "n_predictions": success_count,
            "status": "completed",
            "replayed_days": len(replay_dates),
            "success_count": success_count,
            "error_count": error_count,
            "results": replay_results,
        }

        logger.info(
            f"=== Bootstrap Replay END: {success_count}/{len(replay_dates)} succeeded ==="
        )
        return result

    # ===================================================================
    # check_evolution_trigger
    # ===================================================================

    @classmethod
    def check_evolution_trigger(cls) -> dict:
        """检查是否需要触发重新进化。

        触发条件:
        1. 最近20个交易日Extinction比例 > 40%
        2. Reality Score持续下降10+天
        3. 所有策略类型reality_weight < 0.8

        Returns:
            {should_evolve: bool, reason: str, details: dict}
        """
        should_evolve = False
        reasons = []
        details = {}

        # --- Condition 1: Extinction ratio > 40% in last 20 trading days ---
        try:
            allocation_path = PathGuard.get_civilization_path("allocation_history.parquet")
            if PathGuard.exists(allocation_path):
                history = PathGuard.read_parquet(allocation_path)
                if not history.is_empty() and "extinction" in history.columns:
                    if "date" in history.columns:
                        history = history.sort("date", descending=True)
                    recent = history.head(20)
                    extinction_count = recent.filter(pl.col("extinction")).height
                    extinction_ratio = extinction_count / recent.height if recent.height > 0 else 0.0

                    details["extinction_ratio"] = extinction_ratio
                    details["extinction_count"] = extinction_count
                    details["total_recent"] = recent.height

                    if extinction_ratio > 0.4:
                        should_evolve = True
                        reasons.append(
                            f"Extinction ratio {extinction_ratio:.1%} > 40% in last {recent.height} days"
                        )
        except Exception as e:
            logger.warning(f"Evolution trigger check (extinction) failed: {e}")

        # --- Condition 2: Reality Score declining 10+ days ---
        try:
            from trainer.reality.reality_feedback import RealityFeedback

            trigger_check = RealityFeedback.check_evolution_trigger(n_days=20)
            if trigger_check.get("should_evolve", False):
                should_evolve = True
                reasons.append(trigger_check.get("reason", "RS declining"))
                details["rs_trigger"] = trigger_check.get("details", {})
        except Exception as e:
            logger.warning(f"Evolution trigger check (RS) failed: {e}")

        # --- Condition 3: All strategy reality_weight < 0.8 ---
        try:
            from trainer.civilization.civilization_monitor import CivilizationMonitor

            composition = CivilizationMonitor.get_civilization_composition()
            if composition:
                all_low = all(
                    v.get("avg_reality_weight", 1.0) < 0.8
                    for v in composition.values()
                )
                if all_low and len(composition) > 0:
                    should_evolve = True
                    reasons.append("All strategies have reality_weight < 0.8")
                    details["low_reality_strategies"] = {
                        k: v.get("avg_reality_weight", 1.0)
                        for k, v in composition.items()
                    }
        except Exception as e:
            logger.warning(f"Evolution trigger check (reality weight) failed: {e}")

        reason = "; ".join(reasons) if reasons else "No evolution trigger"

        if should_evolve:
            logger.warning(f"Evolution trigger FIRED: {reason}")
        else:
            logger.info(f"Evolution trigger: {reason}")

        return {
            "should_evolve": should_evolve,
            "reason": reason,
            "details": details,
        }

    # ===================================================================
    # predict
    # ===================================================================

    @classmethod
    def predict(cls, date_str: Optional[str] = None, n: int = 20) -> dict:
        """生产预测 — 输出今日TopN推荐。

        流程:
        1. NicheMatcher → 当前生态位
        2. SpeciesSelector → 激活物种
        3. CapitalAllocator → 策略权重
        4. 每个物种生成股票评分
        5. ConsensusEngine → 文明共识
        6. 输出TopN

        Args:
            date_str: 日期字符串，默认为今天。
            n: TopN数量，默认20。

        Returns:
            {
                date, niche_signature, regime,
                strategy_allocation, species_weights,
                top_n: [{code, name, civilization_score, contributing_species}],
                extinction: bool
            }
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        from trainer.civilization.civilization_allocator import (
            NicheMatcher,
            SpeciesSelector,
            CapitalAllocator,
            ConsensusEngine,
        )

        # Step 1: NicheMatcher → current niche
        niche = NicheMatcher.match(date_str)
        niche_signature = niche.get("niche_signature", "")
        regime = niche.get("regime", "neutral")

        # Step 2: SpeciesSelector → matched species
        species_df = cls._load_species_registry()
        if species_df is None or species_df.is_empty():
            logger.warning("predict: no species available")
            return {
                "date": date_str,
                "niche_signature": niche_signature,
                "regime": regime,
                "strategy_allocation": {},
                "species_weights": {},
                "top_n": [],
                "extinction": True,
            }

        selected = SpeciesSelector.select(niche_signature, species_df)
        if selected.is_empty():
            logger.warning("predict: no species selected")
            return {
                "date": date_str,
                "niche_signature": niche_signature,
                "regime": regime,
                "strategy_allocation": {},
                "species_weights": {},
                "top_n": [],
                "extinction": True,
            }

        # Step 3: CapitalAllocator → strategy weights
        strategy_weights = CapitalAllocator.allocate(regime, date_str)

        # Compute species-level weights
        species_weights = cls._compute_species_weights(selected, strategy_weights)

        # Step 4: Generate stock scores per species (regime-aware)
        species_scores = cls._generate_species_scores(species_df, selected, date_str, regime)

        # Step 4.1: Critical/Propagation Event Overlay
        # 临界事件和传播事件直接调整股票评分：
        # - Compression: 低波动储能，即将突破 → 评分提升
        # - Drift: 动量漂移，方向即将改变 → 评分提升
        # - Divergence: 结构分歧，价格尚未反应 → 评分提升
        # - Synchronization: 多因子同步进入临界区 → 评分大幅提升
        # - Propagation: 异动正在扩散 → 评分提升
        try:
            critical_overlay = cls._load_critical_overlay(date_str)
            if critical_overlay:
                for sid, scores in species_scores.items():
                    for code in scores:
                        if code in critical_overlay:
                            scores[code] = scores[code] * critical_overlay[code]
        except Exception as e:
            logger.debug(f"Critical overlay skipped: {e}")

        # Step 4.5: Guidance Civilization — 引导文明调整物种权重
        # 根据历史表现调整物种权重，表现好的物种获得更多名额
        try:
            from trainer.civilization.guidance import GuidanceEngine
            guidance_obj = GuidanceEngine.load_objectives()
            guidance_weights = GuidanceEngine.adjust_species_weights(
                species_weights, date_str, guidance_obj
            )
            if guidance_weights:
                logger.info(f"Guidance adjusted weights: {species_weights} → {guidance_weights}")
                species_weights = guidance_weights
        except Exception as e:
            logger.debug(f"Guidance adjustment skipped: {e}")

        # Step 5: Species Independent Selection + Merge
        # 每个物种独立选出自己的候选股，再合并为最终TopN
        # 这样才能真正体现物种多样性
        top_n = cls._select_top_n_independent(species_scores, species_weights, n, date_str)

        # Save TopN to predictions
        cls._save_top_n(date_str, top_n)

        extinction = not top_n

        result = {
            "date": date_str,
            "niche_signature": niche_signature,
            "regime": regime,
            "strategy_allocation": strategy_weights,
            "species_weights": species_weights,
            "top_n": top_n,
            "extinction": extinction,
        }

        logger.info(
            f"predict: date={date_str}, regime={regime}, "
            f"niche={niche_signature}, top_n={len(top_n)}, "
            f"extinction={extinction}"
        )

        return result

    # ===================================================================
    # get_status
    # ===================================================================

    @classmethod
    def get_status(cls) -> dict:
        """获取文明运行时状态。

        Returns:
            包含物种状态、最新分配、Reality状态、进化触发等信息的字典。
        """
        status = {
            "species": {},
            "allocation": {},
            "reality": {},
            "evolution_trigger": {},
            "prediction_log": {},
        }

        # Species status
        try:
            from trainer.civilization.civilization_monitor import CivilizationMonitor

            civ_status = CivilizationMonitor.status()
            status["species"] = civ_status
        except Exception as e:
            status["species"] = {"error": str(e)}

        # Latest allocation
        try:
            from trainer.civilization.civilization_allocator import CivilizationAllocator

            path = PathGuard.get_civilization_path("allocation_history.parquet")
            if PathGuard.exists(path):
                history = PathGuard.read_parquet(path)
                if not history.is_empty() and "date" in history.columns:
                    history = history.sort("date", descending=True)
                    latest = history.head(1).row(0, named=True)
                    status["allocation"] = {
                        "date": str(latest.get("date", "")),
                        "regime": str(latest.get("market_regime", "")),
                        "extinction": bool(latest.get("extinction", False)),
                        "confidence": float(latest.get("confidence", 0.0)),
                    }
        except Exception as e:
            status["allocation"] = {"error": str(e)}

        # Reality status
        try:
            from trainer.reality.reality_monitor import RealityMonitor

            reality_status = RealityMonitor.monitor_all()
            status["reality"] = reality_status
        except Exception as e:
            status["reality"] = {"error": str(e)}

        # Evolution trigger
        try:
            trigger = cls.check_evolution_trigger()
            status["evolution_trigger"] = trigger
        except Exception as e:
            status["evolution_trigger"] = {"error": str(e)}

        # Prediction log stats
        try:
            log_path = PathGuard.get_civilization_path("prediction_log.parquet")
            if PathGuard.exists(log_path):
                log_df = PathGuard.read_parquet(log_path)
                status["prediction_log"] = {
                    "total_entries": log_df.height,
                    "latest_date": str(log_df["date"].max()) if "date" in log_df.columns and not log_df.is_empty() else None,
                }
            else:
                status["prediction_log"] = {"total_entries": 0}
        except Exception as e:
            status["prediction_log"] = {"error": str(e)}

        return status

    # ===================================================================
    # Internal helpers
    # ===================================================================

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """加载 Species Registry。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return None
        return PathGuard.read_parquet(path)

    @classmethod
    def _load_trading_days(cls) -> list[str]:
        """从CS daily数据加载交易日列表（权威来源）。

        只返回实际有交易数据的日期，排除周末和节假日。
        """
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
    def _compute_species_weights(
        cls,
        selected: pl.DataFrame,
        strategy_weights: dict,
    ) -> dict:
        """根据策略权重和物种fitness计算物种级权重。

        Args:
            selected: SpeciesSelector选出的物种DataFrame。
            strategy_weights: 策略→权重映射。

        Returns:
            物种ID→权重映射。
        """
        species_weights = {}

        for strategy, budget in strategy_weights.items():
            if "strategy_type" in selected.columns:
                strategy_species = selected.filter(pl.col("strategy_type") == strategy)
            else:
                strategy_species = selected

            if strategy_species.is_empty():
                continue

            # ACOS 2.1: 优先使用 reality_score (Reality反馈闭环)
            score_col = "reality_score" if "reality_score" in strategy_species.columns else (
                "performance_score" if "performance_score" in strategy_species.columns else "fitness"
            )
            if score_col in strategy_species.columns:
                score_values = strategy_species[score_col].to_list()
                total_score = sum(score_values)
                if total_score > 0:
                    for row in strategy_species.iter_rows(named=True):
                        sid = row["species_id"]
                        weight = budget * (row[score_col] / total_score)
                        species_weights[sid] = weight
                else:
                    equal_weight = budget / strategy_species.height
                    for row in strategy_species.iter_rows(named=True):
                        species_weights[row["species_id"]] = equal_weight
            else:
                equal_weight = budget / strategy_species.height
                for row in strategy_species.iter_rows(named=True):
                    species_weights[row["species_id"]] = equal_weight

        # Normalize
        total = sum(species_weights.values())
        if total > 0:
            species_weights = {k: v / total for k, v in species_weights.items()}

        return species_weights

    # ===================================================================
    # Species Taxonomy（物种分类学）
    # 物种身份由行为定义，而非得分标签
    # 每个物种有独特的评分方向和因子偏好
    # ===================================================================

    STRATEGY_FACTOR_MAP = {
        "Guardian": {
            "factors": ["lb", "bb", "band_width", "vol", "mavol5", "mavol35", "adtm", "mdi", "adx",
                        "ce_compression_setup", "ce_div_build_bull", "ce_sync_bull"],
            "label": "反转防守+临界事件因子",
            "description": "寻找超跌反弹、低波动、资金底部流入、临界突破的股票",
            "family": "reversal",
            "score_direction": "reversal",
        },
        "Hunter": {
            "factors": ["ub", "bb", "band_width", "dif", "macd", "rsi1", "k", "j", "cci", "adx",
                        "ce_decel_bull", "ce_sync_bull", "ce_propagation"],
            "label": "动量突破+临界事件因子",
            "description": "寻找强势突破、趋势加速、动量持续、临界事件的股票",
            "family": "momentum",
            "score_direction": "momentum",
        },
        "Citizen": {
            "factors": ["vol", "mavol5", "mavol35", "dif", "macd", "rsi1", "rsi2", "k", "d", "cci", "qd", "sd", "zd",
                        "ce_compression_setup", "ce_decel_bull", "ce_sync_bull", "ce_propagation"],
            "label": "量价共振+临界事件因子",
            "description": "寻找成交量放大、资金流入、量价配合、临界事件的股票",
            "family": "volume_price",
            "score_direction": "volume_price",
        },
        "Explorer": {
            "factors": [
                "pdi", "mdi", "adx", "dif", "dea", "macd",
                "rsi1", "rsi2", "rsi3", "k", "d", "j", "cci",
                "adtm", "vol", "mavol5", "mavol35",
                "ub", "lb", "mb", "band_width", "bb",
                "ce_compression_setup", "ce_decel_bull", "ce_decel_bear",
                "ce_div_build_bull", "ce_div_build_bear",
                "ce_sync_bull", "ce_propagation",
            ],
            "label": "全量因子+临界事件",
            "description": "探索型物种，使用全量因子含临界事件",
            "family": "exploration",
            "score_direction": "momentum",
        },
    }

    # 策略类型 → 因子权重偏好
    # 关键：不同物种对同一因子可以有相反的权重方向
    # ce_* 因子为临界事件因子，intensity加权后0.0~1.0，权重较大以体现临界信号
    STRATEGY_FACTOR_WEIGHTS = {
        "Guardian": {
            # 反转防守：bb越低越好（超卖），lb越低越好（接近下轨），vol越高越好（底部放量）
            "bb": -1.5,        # 负权重：bb低=超卖 → 排名反转后高分
            "lb": -1.3,        # 负权重：lb低=接近下轨
            "band_width": 1.2, # band_width大=波动大 → 反转空间大
            "vol": 1.5,        # 成交量放大 → 底部放量信号
            "mavol5": 1.3,     # 短期放量
            "mavol35": 1.0,    # 中期量能
            "adtm": 1.2,       # 动量转折
            "mdi": 1.3,        # 下降趋势强度 → 高mdi可能反转
            "adx": 1.0,        # 趋势强度
            # 临界事件因子
            "ce_compression_setup": 2.0,   # 压缩储能 → 反转前兆，Guardian核心
            "ce_div_build_bull": 2.5,      # 看涨分歧构建 → 底部反弹信号，Guardian最强信号
            "ce_sync_bull": 2.0,           # 多因子同步看涨 → 即将变化
        },
        "Hunter": {
            # 动量突破：ub越高越好（接近上轨），macd越强越好，j越高越好
            "ub": 1.5,         # 接近上轨 → 强势
            "bb": 1.5,         # bb高=在上轨附近
            "band_width": 1.0, # 带宽
            "dif": 1.3,        # DIF正值 → 上升趋势
            "macd": 1.5,       # MACD正值 → 趋势加速
            "rsi1": 1.2,       # RSI偏高 → 强势
            "k": 1.3,          # K值高 → 强势
            "j": 1.5,          # J值高 → 超买区加速
            "cci": 1.3,        # CCI高 → 强势
            "adx": 1.2,        # 趋势强度
            # 临界事件因子
            "ce_decel_bull": 2.0,        # 牛市减速漂移 → 动量加速，Hunter核心
            "ce_sync_bull": 2.5,         # 多因子同步看涨 → 突破信号
            "ce_propagation": 1.8,       # 传播扩散 → 板块联动
        },
        "Citizen": {
            # 量价共振：成交量是核心，配合动量和资金指标
            "vol": 1.5,        # 成交量 → 核心
            "mavol5": 1.4,     # 短期均量
            "mavol35": 1.2,    # 中期均量
            "dif": 1.2,        # 动量配合
            "macd": 1.2,       # 趋势确认
            "rsi1": 1.0,       # RSI
            "rsi2": 1.0,       # RSI
            "k": 1.1,          # K值
            "d": 1.0,          # D值
            "cci": 1.0,        # CCI
            "qd": 1.5,         # 大单强度 → 核心
            "sd": 1.3,         # 散单强度
            "zd": 1.3,         # 中单强度
            # 临界事件因子
            "ce_compression_setup": 1.5,   # 压缩储能
            "ce_decel_bull": 1.8,          # 牛市减速漂移
            "ce_sync_bull": 2.0,           # 多因子同步看涨
            "ce_propagation": 2.2,       # 传播扩散 → 量价共振核心
        },
        "Explorer": {
            # 探索型：所有因子等权（含临界事件）
        },
    }

    @classmethod
    def _generate_species_scores(
        cls,
        species_registry: pl.DataFrame,
        selected: pl.DataFrame,
        date_str: str,
        regime: str = "neutral",
    ) -> dict:
        """为每个物种生成股票评分（regime-aware）。

        每个物种根据其策略类型使用不同的因子集和权重偏好，
        并且根据当前市场regime动态调整权重，产生差异化的评分。

        Regime-aware权重调整：
        - risk_on/bull: Hunter因子权重×1.5, Guardian因子权重×0.7
        - risk_off/bear: Guardian因子权重×1.5, Hunter因子权重×0.7
        - crisis/panic: Guardian因子权重×1.8, ce_synchronization×2.0
        - neutral/range: 默认权重
        - volatile: ce_*因子权重×1.3

        每个物种根据其策略类型使用不同的因子集和权重偏好，
        产生差异化的评分，从而实现多物种协同选股。

        Args:
            species_registry: 物种注册表。
            selected: 选中的物种DataFrame。
            date_str: 日期字符串。

        Returns:
            {species_id: {stock_code: score}}
        """
        species_scores = {}

        # Load latest CS data
        cs_df = cls._load_latest_cs(date_str)
        if cs_df is None or cs_df.is_empty():
            logger.warning("predict: no CS data available for scoring")
            return species_scores

        # Universe过滤: 排除停牌/新股/ST/低流动性等不可交易股票
        cs_df = cls._filter_by_universe(cs_df, date_str)
        if cs_df.is_empty():
            logger.warning("predict: no tradable stocks after universe filter")
            return species_scores

        # 合并临界事件为因子列
        cs_df = cls._merge_critical_event_factors(cs_df, date_str)

        # Get selected species IDs
        if "species_id" not in selected.columns:
            return species_scores

        selected_ids = selected["species_id"].to_list()

        # Load species info
        species_info = {}
        if "species_id" in species_registry.columns:
            for row in species_registry.iter_rows(named=True):
                sid = row.get("species_id", "")
                if sid in selected_ids:
                    strategy_type = row.get("strategy_type", "Citizen")
                    species_info[sid] = {
                        "strategy_type": strategy_type,
                        "vitality_distribution": row.get("vitality_distribution", ""),
                    }

        # Get available factor columns from CS data
        available_factor_cols = [c for c in cs_df.columns if c not in {
            "date", "symbol", "name", "close", "open", "high", "low",
            "volume", "amount", "return", "returns",
        }]

        for sid in selected_ids:
            info = species_info.get(sid, {})
            strategy_type = info.get("strategy_type", "Citizen")

            # 获取策略的因子权重偏好
            # 优先从vitality_distribution读取（动态物种），否则用默认权重
            custom_weights = None
            vd = info.get("vitality_distribution", "")
            if vd and isinstance(vd, str) and vd.startswith("{"):
                try:
                    import json
                    vd_dict = json.loads(vd)
                    if "factor_weights" in vd_dict:
                        custom_weights = vd_dict["factor_weights"]
                except (json.JSONDecodeError, TypeError):
                    pass
            elif vd and isinstance(vd, dict) and "factor_weights" in vd:
                custom_weights = vd["factor_weights"]

            factor_weights = custom_weights if custom_weights else cls.STRATEGY_FACTOR_WEIGHTS.get(strategy_type, {})

            # Regime-aware权重调整：根据当前市场形态动态调整因子权重
            factor_weights = cls._adjust_weights_for_regime(factor_weights, strategy_type, regime)

            # 按策略类型选择因子集
            factor_config = cls.STRATEGY_FACTOR_MAP.get(strategy_type, cls.STRATEGY_FACTOR_MAP["Citizen"])
            target_factors = factor_config["factors"]

            # 动态物种：从vitality_distribution读取自定义因子集
            if custom_weights:
                custom_factors = list(custom_weights.keys())
                if custom_factors:
                    target_factors = custom_factors

            # 过滤出CS数据中实际存在的因子
            valid_factors = [f for f in target_factors if f in available_factor_cols]

            if not valid_factors:
                # 回退：使用默认因子集
                default_factors = [
                    "dif", "dea", "macd", "k", "d", "j",
                    "rsi1", "rsi2", "rsi3", "pdi", "mdi", "adx",
                    "cci", "adtm", "ub", "lb", "mb", "band_width", "bb",
                    "vol", "mavol5", "mavol35",
                ]
                valid_factors = [f for f in default_factors if f in available_factor_cols]

            if not valid_factors or cs_df.is_empty():
                continue

            # 计算加权排名评分
            # 负权重因子使用反向排名（值越低排名越高）
            rank_exprs = []
            weights = []
            for f in valid_factors:
                w = factor_weights.get(f, 1.0)
                abs_w = abs(w)
                weights.append(abs_w)

                if w < 0:
                    # 反向排名：值越低 → 排名越高（越接近1.0）
                    rank_exprs.append(
                        (1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
                    )
                else:
                    # 正向排名：值越高 → 排名越高
                    rank_exprs.append(
                        pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w
                    )

            # 加权平均排名作为评分
            total_weight = sum(weights)
            avg_rank = pl.sum_horizontal(rank_exprs) / total_weight

            scored = cs_df.select(
                pl.col("symbol"),
                avg_rank.alias("score"),
            )

            scores_dict = dict(zip(
                scored["symbol"].to_list(),
                scored["score"].to_list(),
            ))
            species_scores[sid] = scores_dict

        return species_scores

    @classmethod
    def _adjust_weights_for_regime(cls, weights: dict, strategy_type: str, regime: str) -> dict:
        """根据市场regime动态调整因子权重。

        核心思想：不同市场形态下，不同因子的重要性不同。
        - 牛市(risk_on): 动量因子更重要，反转因子减弱
        - 熊市(risk_off): 反转/防御因子更重要，动量因子减弱
        - 危机(crisis): 防御因子大幅增强，临界事件信号增强
        - 震荡(volatile): 临界事件信号增强（捕捉突破机会）
        - 中性(neutral): 默认权重

        Args:
            weights: 原始因子权重 {factor_name: weight}
            strategy_type: 物种策略类型
            regime: 当前市场regime

        Returns:
            调整后的因子权重
        """
        adjusted = dict(weights)

        if regime in ("risk_on", "bull", "euphoria"):
            if strategy_type == "Hunter":
                for f in adjusted:
                    if f.startswith("ce_"):
                        adjusted[f] *= 1.5
                    elif f in ("ub", "dif", "macd", "j", "cci", "adx"):
                        adjusted[f] *= 1.3
            elif strategy_type == "Guardian":
                for f in adjusted:
                    if f.startswith("ce_"):
                        adjusted[f] *= 0.8
                    elif f in ("lb", "bb"):
                        adjusted[f] *= 0.7

        elif regime in ("risk_off", "bear", "panic"):
            if strategy_type == "Guardian":
                for f in adjusted:
                    if f.startswith("ce_"):
                        adjusted[f] *= 1.5
                    elif f in ("lb", "bb", "vol", "mavol5"):
                        adjusted[f] *= 1.3
            elif strategy_type == "Hunter":
                for f in adjusted:
                    if f.startswith("ce_"):
                        adjusted[f] *= 0.7
                    elif f in ("ub", "j"):
                        adjusted[f] *= 0.7

        elif regime in ("crisis",):
            if strategy_type == "Guardian":
                for f in adjusted:
                    if f == "ce_sync_bull":
                        adjusted[f] *= 2.0
                    elif f == "ce_div_build_bull":
                        adjusted[f] *= 1.8
                    elif f.startswith("ce_"):
                        adjusted[f] *= 1.5
                    elif f in ("lb", "bb", "vol"):
                        adjusted[f] *= 1.3
            elif strategy_type == "Hunter":
                for f in adjusted:
                    if f == "ce_sync_bull":
                        adjusted[f] *= 1.8
                    elif f == "ce_decel_bull":
                        adjusted[f] *= 1.5
                    elif f.startswith("ce_"):
                        adjusted[f] *= 1.3
                    elif f in ("ub", "j"):
                        adjusted[f] *= 0.8

        elif regime in ("volatile",):
            for f in adjusted:
                if f.startswith("ce_"):
                    adjusted[f] *= 1.3

        return adjusted

    @classmethod
    def _adjust_weights_by_ic(cls, weights: dict, date_str: str) -> dict:
        """根据近期IC方向自动调整因子权重符号。

        核心思想：因子IC方向是时变的，固定权重方向会在IC翻转时选错方向。
        通过计算近期（20日）滚动IC，自动将权重符号对齐到IC方向：
        - IC>0：正权重（值越高→收益越高）
        - IC<0：负权重（值越低→收益越高）

        IC计算使用CS数据中的因子值与T+3前向收益的Spearman相关系数。

        Args:
            weights: 原始因子权重 {factor_name: weight}
            date_str: 当前日期

        Returns:
            IC方向对齐后的因子权重
        """
        adjusted = dict(weights)

        # 加载IC缓存（每天只计算一次）
        cache_key = f"_ic_cache_{date_str}"
        ic_cache = getattr(cls, cache_key, None)
        if ic_cache is None:
            ic_cache = cls._compute_rolling_ic(date_str)
            setattr(cls, cache_key, ic_cache)

        if not ic_cache:
            return adjusted

        # 根据IC方向调整权重符号
        for factor, weight in adjusted.items():
            if factor not in ic_cache:
                continue
            ic_value = ic_cache[factor]
            abs_weight = abs(weight)

            if ic_value > 0.02:
                # 正IC：正权重
                adjusted[factor] = abs_weight
            elif ic_value < -0.02:
                # 负IC：负权重
                adjusted[factor] = -abs_weight
            # IC接近0：保持原始权重方向

        return adjusted

    @classmethod
    def _compute_rolling_ic(cls, date_str: str, window: int = 20) -> dict:
        """计算近期滚动IC。

        使用过去window个交易日的CS因子值与T+3前向收益的Spearman IC均值。

        Args:
            date_str: 当前日期
            window: 回看窗口（交易日数）

        Returns:
            {factor_name: mean_ic} 字典
        """
        try:
            from datetime import date, timedelta
            import numpy as np
            from scipy.stats import spearmanr

            current_date = date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))

            # 加载raw数据计算前向收益
            raw_path = PathGuard.get_raw_path("daily")
            raw_files = []
            for delta in range(window + 15):
                d = current_date - timedelta(days=delta)
                f = raw_path / f"year={d.year}" / f"month={d.month:02d}" / "data.parquet"
                if PathGuard.exists(f) and str(f) not in [str(x) for x in raw_files]:
                    raw_files.append(str(f))

            if not raw_files:
                return {}

            raw = pl.concat([PathGuard.read_parquet(f) for f in raw_files]).select(['date', 'symbol', 'close'])
            trading_dates = sorted(raw['date'].unique().to_list())
            date_to_idx = {d: i for i, d in enumerate(trading_dates)}

            # 找到当前日期之前最近的交易日
            current_idx = None
            for i, d in enumerate(trading_dates):
                if d <= current_date:
                    current_idx = i
                else:
                    break

            if current_idx is None or current_idx < window:
                return {}

            # 采样5个日期计算IC
            sample_indices = [current_idx - i * (window // 5) for i in range(5)]
            sample_indices = [i for i in sample_indices if 0 <= i < len(trading_dates) - 3]

            if not sample_indices:
                return {}

            # 加载CS数据
            factor_ics = {}
            for idx in sample_indices:
                sample_date = trading_dates[idx]
                t3_idx = idx + 3
                if t3_idx >= len(trading_dates):
                    continue
                t3_date = trading_dates[t3_idx]

                # 加载CS
                sd_str = sample_date.strftime('%Y%m%d')
                cs_path = PathGuard.get_cs_path('daily', sd_str, 'data.parquet')
                if not PathGuard.exists(cs_path):
                    continue
                cs = PathGuard.read_parquet(cs_path)
                cs_day = cs.filter(pl.col('date') == sample_date)
                if cs_day.height < 100:
                    continue

                # 计算前向收益
                pred_close = raw.filter(pl.col('date') == sample_date)
                t3_close = raw.filter(pl.col('date') == t3_date)
                merged = pred_close.join(t3_close, on='symbol', suffix='_t3')
                if merged.height < 100:
                    continue
                merged = merged.with_columns((pl.col('close_t3') / pl.col('close') - 1).alias('fwd_ret'))
                cs_merged = cs_day.join(merged.select(['symbol', 'fwd_ret']), on='symbol', how='inner')
                if cs_merged.height < 100:
                    continue

                # 计算各因子IC
                skip_cols = {'symbol', 'date', 'name', 'fwd_ret', 'industry', 'vol', 'amount',
                             'open', 'high', 'low', 'close', 'volume', 'returns', 'return'}
                for col in cs_merged.columns:
                    if col in skip_cols or col in factor_ics and len(factor_ics[col]) >= 5:
                        continue
                    valid = cs_merged.filter(pl.col(col).is_not_null() & pl.col('fwd_ret').is_not_null())
                    if valid.height < 100:
                        continue
                    try:
                        ic, _ = spearmanr(valid[col].to_numpy(), valid['fwd_ret'].to_numpy())
                        if not np.isnan(ic):
                            if col not in factor_ics:
                                factor_ics[col] = []
                            factor_ics[col].append(ic)
                    except Exception:
                        pass

            # 计算均值IC
            return {f: float(np.mean(ics)) for f, ics in factor_ics.items() if ics}

        except Exception as e:
            logger.debug(f"Rolling IC computation failed: {e}")
            return {}

    @classmethod
    def _resolve_factor_cols(cls, genome_factors: list, available_cols: list) -> list:
        """从genome factors解析出可用的因子列名。

        Args:
            genome_factors: 物种基因组因子列表。
            available_cols: CS数据中可用的列名。

        Returns:
            可用的因子列名列表。
        """
        if not genome_factors:
            # No genome specified: use a default set of common factors
            default_factors = [
                "dif", "dea", "macd",  # MACD
                "k", "d", "j",  # KDJ
                "rsi1", "rsi2", "rsi3",  # RSI
                "pdi", "mdi", "adx",  # DMI
                "cci", "adtm",  # CCI, ADTM
                "ub", "lb", "mb", "band_width", "bb",  # BOLL
                "vol", "mavol5", "mavol35",  # VOL
            ]
            return [f for f in default_factors if f in available_cols]

        # genome_factors may be list of strings or list of dicts
        resolved = []
        for gf in genome_factors:
            if isinstance(gf, str):
                if gf in available_cols:
                    resolved.append(gf)
            elif isinstance(gf, dict):
                name = gf.get("name", gf.get("factor", ""))
                if name and name in available_cols:
                    resolved.append(name)

        return resolved

    @classmethod
    def _merge_critical_event_factors(cls, cs_df: pl.DataFrame, date_str: str) -> pl.DataFrame:
        """将临界事件数据合并为CS数据的因子列。

        新增因子列（float, 0.0~1.0）：
        - ce_compression_setup: 压缩储能intensity
        - ce_decel_bull: 牛市减速漂移最大intensity
        - ce_decel_bear: 熊市减速漂移最大intensity
        - ce_div_build_bull: 看涨分歧构建intensity
        - ce_div_build_bear: 看跌分歧构建intensity
        - ce_sync_bull: 多因子同步看涨intensity
        - ce_propagation: 传播事件最大intensity

        无事件的股票对应列值为0.0，这样排名时无事件股排最低。

        Args:
            cs_df: CS数据（含symbol列）
            date_str: 日期字符串

        Returns:
            合并了临界事件因子列的CS数据
        """
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"

        # 临界事件因子列名
        ce_columns = [
            "ce_compression_setup", "ce_decel_bull", "ce_decel_bear",
            "ce_div_build_bull", "ce_div_build_bear",
            "ce_sync_bull", "ce_propagation",
        ]

        # 加载Critical Events
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine

            critical_df = CriticalEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if critical_df is not None and not critical_df.is_empty():
                # 按code和event类别聚合最大intensity
                critical_agg = critical_df.with_columns(
                    pl.when(pl.col("event_name").str.starts_with("decel_bull"))
                    .then(pl.lit("ce_decel_bull"))
                    .when(pl.col("event_name").str.starts_with("decel_bear"))
                    .then(pl.lit("ce_decel_bear"))
                    .when(pl.col("event_name").str.starts_with("div_build_bull"))
                    .then(pl.lit("ce_div_build_bull"))
                    .when(pl.col("event_name").str.starts_with("div_build_bear"))
                    .then(pl.lit("ce_div_build_bear"))
                    .when(pl.col("event_name").str.starts_with("compression_setup"))
                    .then(pl.lit("ce_compression_setup"))
                    .when(pl.col("event_name").str.starts_with("sync_bull"))
                    .then(pl.lit("ce_sync_bull"))
                    .when(pl.col("event_name").str.starts_with("sync_bear"))
                    .then(pl.lit("ce_sync_bear"))
                    .otherwise(pl.lit("ce_other"))
                    .alias("ce_category")
                ).filter(
                    pl.col("ce_category") != "ce_other"
                ).group_by(["code", "ce_category"]).agg(
                    pl.col("intensity").max().alias("max_intensity")
                )

                # Pivot: code × ce_category → 宽表
                if not critical_agg.is_empty():
                    pivoted = critical_agg.pivot(
                        on="ce_category",
                        index="code",
                        values="max_intensity",
                    ).fill_null(0.0)

                    # Join到CS数据（不预初始化列，避免_right后缀）
                    cs_df = cs_df.join(
                        pivoted,
                        left_on=symbol_col,
                        right_on="code",
                        how="left",
                    )
        except Exception as e:
            logger.warning(f"Critical event factor merge failed: {e}")

        # 加载Propagation Events
        try:
            from trainer.genome.propagation_event_engine import PropagationEventEngine

            prop_df = PropagationEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if prop_df is not None and not prop_df.is_empty():
                # 聚合最大intensity
                prop_agg = prop_df.group_by("code").agg(
                    pl.col("intensity").max().alias("ce_propagation")
                )
                cs_df = cs_df.join(
                    prop_agg,
                    left_on=symbol_col,
                    right_on="code",
                    how="left",
                )
        except Exception as e:
            logger.debug(f"Propagation event factor merge skipped: {e}")

        # 确保所有ce_*列存在且填充0.0
        for ce_col in ce_columns:
            if ce_col not in cs_df.columns:
                cs_df = cs_df.with_columns(pl.lit(0.0).alias(ce_col))
            else:
                cs_df = cs_df.with_columns(
                    pl.col(ce_col).fill_null(0.0)
                )

        # 清理join可能产生的多余code列
        if "code" in cs_df.columns and symbol_col != "code":
            cs_df = cs_df.drop("code")

        n_affected = cs_df.filter(
            pl.any_horizontal([pl.col(c) > 0 for c in ce_columns if c in cs_df.columns])
        ).height
        logger.info(
            f"Critical event factors merged: {n_affected}/{cs_df.height} stocks have events"
        )

        return cs_df

    @classmethod
    def _load_critical_overlay(cls, date_str: str) -> dict:
        """加载当日Critical/Propagation事件，生成intensity加权的评分乘数。

        乘数规则（基础乘数，实际乘数 = 1 + (base - 1) * intensity）：
        - Compression (压缩): 2.0x — 低波动储能，突破前兆
        - Drift_up (向上漂移): 1.5x — 动量正在向上漂移
        - Drift_down (向下漂移): 0.6x — 动量正在向下漂移（降低评分）
        - Divergence_bull (看涨分歧): 2.5x — 价格新低但指标更高，强烈反弹信号
        - Divergence_bear (看跌分歧): 0.4x — 价格新高但指标更低，强烈回落信号
        - Synchronization (同步): 3.0x — 多因子同时进入临界区，最强信号
        - Propagation_expanding (扩散): 1.8x — 异动正在板块内扩散
        - Propagation_leader (龙头): 2.0x — 领先异动股
        - Propagation_follower (跟随): 2.5x — 跟随异动股（核心买入信号）

        intensity加权：高信号事件（synchronization/divergence）本身稀少但乘数大，
        低信号事件（drift）覆盖广但intensity低时乘数接近1.0，实现自然区分。

        多个事件叠加时取最大乘数（不累乘，避免过度放大）。

        Returns:
            {stock_code: multiplier} 或空dict
        """
        from trainer.genome.critical_event_engine import CriticalEventEngine
        from trainer.genome.propagation_event_engine import PropagationEventEngine

        # 事件类型 → 基础乘数（实际乘数 = 1 + (base - 1) * intensity）
        BASE_MULTIPLIERS = {
            "compression_setup": 2.0,
            "decel_bull": 1.5,
            "decel_bear": 0.6,
            "div_build_bull": 2.5,
            "div_build_bear": 0.4,
            "sync_bull": 3.0,
            "sync_bear": 0.5,
            "propagation_expanding": 1.8,
            "propagation_leader": 2.0,
            "propagation_follower": 2.5,
        }

        def _effective_mult(base: float, intensity: float) -> float:
            """计算intensity加权的有效乘数。"""
            if base >= 1.0:
                return 1.0 + (base - 1.0) * intensity
            else:
                return 1.0 - (1.0 - base) * intensity

        stock_multipliers = {}  # code → max multiplier

        # 加载Critical Events
        try:
            critical_df = CriticalEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if critical_df is not None and not critical_df.is_empty():
                for row in critical_df.iter_rows(named=True):
                    code = row.get("code", "")
                    event_name = row.get("event_name", "")
                    intensity = row.get("intensity", 0.5) or 0.5

                    # 从event_name解析乘数key
                    if event_name.startswith("decel_bull"):
                        key = "decel_bull"
                    elif event_name.startswith("decel_bear"):
                        key = "decel_bear"
                    elif event_name.startswith("div_build_bull"):
                        key = "div_build_bull"
                    elif event_name.startswith("div_build_bear"):
                        key = "div_build_bear"
                    elif event_name.startswith("compression_setup"):
                        key = "compression_setup"
                    elif event_name.startswith("sync_bull"):
                        key = "sync_bull"
                    elif event_name.startswith("sync_bear"):
                        key = "sync_bear"
                    else:
                        key = event_name

                    base = BASE_MULTIPLIERS.get(key, 1.0)
                    mult = _effective_mult(base, intensity)
                    if code in stock_multipliers:
                        stock_multipliers[code] = max(stock_multipliers[code], mult)
                    else:
                        stock_multipliers[code] = mult
        except Exception as e:
            logger.warning(f"Critical events load failed: {e}")

        # 加载Propagation Events
        try:
            prop_df = PropagationEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if prop_df is not None and not prop_df.is_empty():
                for row in prop_df.iter_rows(named=True):
                    code = row.get("code", "")
                    event_name = row.get("event_name", "")
                    intensity = row.get("intensity", 0.5) or 0.5

                    key = event_name
                    base = BASE_MULTIPLIERS.get(key, 1.0)
                    mult = _effective_mult(base, intensity)
                    if code in stock_multipliers:
                        stock_multipliers[code] = max(stock_multipliers[code], mult)
                    else:
                        stock_multipliers[code] = mult
        except Exception as e:
            logger.warning(f"Propagation events load failed: {e}")

        if stock_multipliers:
            n_boosted = sum(1 for v in stock_multipliers.values() if v > 1.0)
            n_reduced = sum(1 for v in stock_multipliers.values() if v < 1.0)
            logger.info(f"Critical overlay: {len(stock_multipliers)} stocks affected ({n_boosted} boosted, {n_reduced} reduced)")

        return stock_multipliers

    @classmethod
    def _filter_by_universe(cls, cs_df: pl.DataFrame, date_str: str) -> pl.DataFrame:
        """使用UniverseEngine过滤不可交易股票

        过滤规则:
        1. 排除北交所
        2. 排除ST
        3. 排除退市整理
        4. 排除新股(上市不足N交易日)
        5. 排除停牌/一字板涨停/低流动性

        Args:
            cs_df: CS数据
            date_str: 日期字符串

        Returns:
            过滤后的CS数据
        """
        try:
            from engines.universe.universe_engine import UniverseEngine
            from datetime import datetime as dt

            # 解析日期
            if len(date_str) == 8 and date_str.isdigit():
                target_date = dt.strptime(date_str, "%Y%m%d").date()
            elif "-" in date_str:
                target_date = dt.strptime(date_str, "%Y-%m-%d").date()
            else:
                target_date = dt.now().date()

            universe = UniverseEngine.build_production_universe(
                target_date=target_date,
                cs_df=cs_df,
            )

            if not universe:
                logger.warning("UniverseEngine returned empty universe, using CS data as-is")
                return cs_df

            before = cs_df.height
            symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
            cs_df = cs_df.filter(pl.col(symbol_col).is_in(universe))
            logger.info(f"Universe filter: {before} → {cs_df.height} stocks (excluded {before - cs_df.height})")
            return cs_df

        except Exception as e:
            logger.warning(f"Universe filter failed, using CS data as-is: {e}")
            return cs_df

    @classmethod
    def _load_latest_cs(cls, date_str: str) -> Optional[pl.DataFrame]:
        """加载最新CS数据。

        Args:
            date_str: 日期字符串。

        Returns:
            CS DataFrame 或 None。
        """
        try:
            # Parse date to find year/month partition
            if len(date_str) == 8 and date_str.isdigit():
                year = int(date_str[:4])
                month = int(date_str[4:6])
            elif "-" in date_str:
                parts = date_str.split("-")
                year = int(parts[0])
                month = int(parts[1])
            else:
                year = datetime.now().year
                month = datetime.now().month

            cs_path = PathGuard.get_cs_path("daily", year=year, month=month)
            cs_files = PathGuard.list_files(cs_path, "*.parquet")

            if not cs_files:
                # Try previous month
                if month == 1:
                    prev_year, prev_month = year - 1, 12
                else:
                    prev_year, prev_month = year, month - 1
                cs_path = PathGuard.get_cs_path("daily", year=prev_year, month=prev_month)
                cs_files = PathGuard.list_files(cs_path, "*.parquet")

            if not cs_files:
                return None

            # Read and combine CS files
            frames = []
            for f in cs_files:
                df = PathGuard.read_parquet(f)
                if not df.is_empty():
                    frames.append(df)

            if not frames:
                return None

            combined = pl.concat(frames)

            # Filter to the target date if date column exists
            if "date" in combined.columns:
                # Normalize date format for comparison
                target_date = date_str.replace("-", "")
                combined = combined.with_columns(
                    pl.col("date").cast(pl.Utf8).str.replace_all("-", "").alias("date_str")
                )
                filtered = combined.filter(pl.col("date_str") == target_date)
                if not filtered.is_empty():
                    return filtered.drop("date_str")

            return combined
        except Exception as e:
            logger.warning(f"Failed to load CS data: {e}")
            return None

    @classmethod
    def _select_top_n_independent(
        cls,
        species_scores: dict,
        species_weights: dict,
        n: int = 20,
        date_str: str = "",
    ) -> list:
        """加权共识选股 + 物种代表保障。

        两阶段选股:
        1. 共识阶段: 所有物种对全部候选股加权评分，取TopN
        2. 代表保障: 确保每个有权重的物种至少贡献1只股票

        Args:
            species_scores: {species_id: {stock_code: score}}
            species_weights: {species_id: weight}
            n: 最终TopN数量。
            date_str: 日期字符串（保留接口兼容）。

        Returns:
            [{code, name, civilization_score, contributing_species}]
        """
        if not species_scores:
            return []

        total_weight = sum(species_weights.values())
        if total_weight <= 0:
            total_weight = 1.0

        # === 阶段1: 加权共识评分 ===
        all_stocks = {}
        for sid, scores in species_scores.items():
            for code, score in scores.items():
                if code not in all_stocks:
                    all_stocks[code] = {}
                all_stocks[code][sid] = score

        # 计算每只股票的加权共识分
        consensus = {}
        for code, sid_scores in all_stocks.items():
            weighted_sum = 0.0
            weight_sum = 0.0
            contributors = []
            for sid, score in sid_scores.items():
                w = species_weights.get(sid, 1.0)
                weighted_sum += score * w
                weight_sum += w
                contributors.append(sid)

            consensus[code] = {
                "score": weighted_sum / weight_sum if weight_sum > 0 else 0.0,
                "contributors": contributors,
            }

        # 按共识分排序
        sorted_by_consensus = sorted(consensus.items(), key=lambda x: x[1]["score"], reverse=True)

        # === 阶段2: 物种代表保障 ===
        selected = {}
        represented_species = set()

        for code, info in sorted_by_consensus:
            if len(selected) >= n:
                break
            selected[code] = info
            for sid in info["contributors"]:
                represented_species.add(sid)

        # 检查是否有物种未被代表
        active_species = {sid for sid, w in species_weights.items() if w > 0}
        unrepresented = active_species - represented_species

        if unrepresented and len(selected) < n:
            for sid in unrepresented:
                if len(selected) >= n:
                    break
                scores = species_scores.get(sid, {})
                if not scores:
                    continue
                best_code = max(scores, key=scores.get)
                if best_code not in selected:
                    selected[best_code] = {
                        "score": scores[best_code],
                        "contributors": [sid],
                    }

        # 构建输出
        merged = []
        for code, info in selected.items():
            merged.append({
                "code": code,
                "name": cls._get_stock_name(code),
                "civilization_score": round(info["score"], 6),
                "contributing_species": info["contributors"],
            })

        # 按共识分排序
        merged.sort(key=lambda x: x["civilization_score"], reverse=True)

        # 添加排名
        for i, item in enumerate(merged):
            item["rank"] = i + 1

        return merged

    @classmethod
    def _select_top_n(
        cls,
        consensus_scores: dict,
        species_scores: dict,
        n: int = 20,
    ) -> list:
        """从共识评分中选择TopN股票。

        每只股票标注贡献物种：该物种对该股票的评分高于其自身所有股票评分的中位数，
        即该物种"看好"这只股票。

        Args:
            consensus_scores: {stock_code: civilization_score}
            species_scores: {species_id: {stock_code: score}}
            n: TopN数量。

        Returns:
            [{code, name, civilization_score, contributing_species}]
        """
        if not consensus_scores:
            return []

        # Sort by civilization_score descending
        sorted_stocks = sorted(
            consensus_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        # 预计算每个物种的中位数评分
        species_medians = {}
        for sid, scores in species_scores.items():
            all_scores = sorted(scores.values())
            if all_scores:
                mid = len(all_scores) // 2
                species_medians[sid] = all_scores[mid]
            else:
                species_medians[sid] = 0

        # Build contributing species map
        contributing_map: dict[str, list[str]] = {}
        for stock_code in dict(sorted_stocks):
            contributors = []
            for sid, scores in species_scores.items():
                stock_score = scores.get(stock_code, 0.0)
                # 该物种对该股票的评分高于其中位数 → 该物种看好此股票
                if stock_score >= species_medians.get(sid, 0):
                    contributors.append(sid)
            contributing_map[stock_code] = contributors

        top_n = []
        for code, score in sorted_stocks[:n]:
            top_n.append({
                "code": code,
                "name": cls._get_stock_name(code),
                "civilization_score": round(score, 6),
                "contributing_species": contributing_map.get(code, []),
            })

        return top_n

    _name_cache: dict = {}

    @classmethod
    def _get_stock_name(cls, code: str) -> str:
        """获取股票名称（带缓存）。"""
        if code in cls._name_cache:
            return cls._name_cache[code]

        # 首次调用时加载整个映射表
        if not cls._name_cache:
            try:
                name_map_path = PathGuard.get_meta_path("symbol_name_map.parquet")
                if PathGuard.exists(name_map_path):
                    name_map = PathGuard.read_parquet(name_map_path)
                    if "symbol" in name_map.columns and "name" in name_map.columns:
                        for row in name_map.iter_rows(named=True):
                            cls._name_cache[row["symbol"]] = row["name"]
            except Exception:
                pass

        return cls._name_cache.get(code, code)

    @classmethod
    def _save_top_n(cls, date_str: str, top_n: list) -> None:
        """保存TopN预测到标准路径，包含上榜统计。

        上榜统计规则：
        - 近20个交易日内从未进入top20 → consecutive=1, total_days=1, is_new=True
        - 其他 → consecutive=连续天数, total_days=近20交易日总天数, is_new=False

        Args:
            date_str: 日期字符串。
            top_n: TopN列表。
        """
        if not top_n:
            return

        # Normalize date format for directory name
        dir_date = date_str.replace("-", "")

        # ===== 计算上榜统计 =====
        current_symbols = {item["code"] for item in top_n}
        symbol_appear_days = Counter()  # symbol → 近20交易日总出现天数
        symbol_consecutive = {}  # symbol → 当前连续天数

        try:
            # 查找近20个交易日的已有top20数据
            pred_base = PathGuard.get_predictions_path("")
            if PathGuard.exists(pred_base):
                date_dirs = sorted([
                    d for d in os.listdir(pred_base)
                    if d.startswith("20") and len(d) == 8 and d.isdigit()
                    and os.path.isdir(os.path.join(pred_base, d))
                    and d < dir_date  # 只看当天之前的
                ], reverse=True)

                # 收集近20个交易日的top20
                recent_symbols_list = []  # [(date_str, set(symbols))] 从最近到最远
                checked = 0
                for dd in date_dirs:
                    pred_path = PathGuard.get_predictions_path(dd, "top20.parquet")
                    if PathGuard.exists(pred_path):
                        try:
                            prev_df = PathGuard.read_parquet(pred_path)
                            if "symbol" in prev_df.columns:
                                recent_symbols_list.append((dd, set(prev_df["symbol"].to_list())))
                        except Exception:
                            pass
                        checked += 1
                        if checked >= 20:
                            break

                # 统计每只当前top20股票的近20交易日总天数
                for sym in current_symbols:
                    total = 0
                    for _, syms in recent_symbols_list:
                        if sym in syms:
                            total += 1
                    symbol_appear_days[sym] = total

                    # 计算连续天数：从最近一天往前数
                    consecutive = 0
                    for _, syms in recent_symbols_list:
                        if sym in syms:
                            consecutive += 1
                        else:
                            break
                    symbol_consecutive[sym] = consecutive
        except Exception as e:
            logger.warning(f"Failed to compute streak stats: {e}")

        rows = []
        for i, item in enumerate(top_n):
            code = item["code"]
            total = symbol_appear_days.get(code, 0)
            consec = symbol_consecutive.get(code, 0)
            is_new = (total == 0)

            rows.append({
                "symbol": code,
                "name": item.get("name", code),
                "score": item["civilization_score"],
                "rank": i + 1,
                "contributing_species": json.dumps(item.get("contributing_species", [])),
                "consecutive_days": consec + 1,  # 含当天
                "total_days": total + 1,  # 含当天
                "is_new": is_new,
            })

        top_n_df = pl.DataFrame(rows)

        # Save to storage/predictions/civilization/{date}/top20.parquet
        civ_dir = PathGuard.get_predictions_path("civilization", dir_date)
        PathGuard.ensure_dir(str(civ_dir))
        civ_pred_path = civ_dir / "top20.parquet"
        PathGuard.write_parquet(top_n_df, civ_pred_path)

        # Also save to storage/predictions/{date}/top20.parquet (兼容旧路径)
        pred_path = PathGuard.get_predictions_path(dir_date, "top20.parquet")
        PathGuard.write_parquet(top_n_df, pred_path)

        # Also save to storage/predictions/latest/top20.parquet
        latest_path = PathGuard.get_predictions_path("latest", "top20.parquet")
        PathGuard.write_parquet(top_n_df, latest_path)

        logger.info(f"TopN saved: {len(top_n)} stocks -> {civ_pred_path}")

    @classmethod
    def _save_prediction_log(cls, date_str: str, daily_result: dict) -> dict:
        """保存预测日志。

        Args:
            date_str: 日期字符串。
            daily_result: 每日运行结果字典。

        Returns:
            保存结果字典。
        """
        niche_info = daily_result.get("step3_niche_discovery", {})
        sched_info = daily_result.get("step4_civilization_scheduling", {})
        pred_info = daily_result.get("step5_production_prediction", {})

        niche_signature = niche_info.get("niche_signature", "")
        regime = sched_info.get("market_regime", niche_info.get("regime", ""))
        strategy_allocation = sched_info.get("strategy_allocation", {})
        species_weights = sched_info.get("species_weights", {})
        extinction = sched_info.get("extinction", pred_info.get("extinction", False))
        confidence = sched_info.get("confidence", 0.0)

        top_n = pred_info.get("top_n", [])
        top_n_codes = [item["code"] for item in top_n] if isinstance(top_n, list) else []

        row = pl.DataFrame([{
            "date": date_str,
            "niche_signature": niche_signature,
            "market_regime": regime,
            "strategy_allocation": json.dumps(strategy_allocation),
            "species_weights": json.dumps(species_weights),
            "top_n_codes": json.dumps(top_n_codes),
            "extinction": extinction,
            "confidence": confidence,
        }])

        log_path = PathGuard.get_civilization_path("prediction_log.parquet")

        if PathGuard.exists(log_path):
            existing = PathGuard.read_parquet(log_path)
            # Schema compatibility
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
            PathGuard.write_parquet(combined, log_path)
        else:
            PathGuard.write_parquet(row, log_path)

        return {
            "date": date_str,
            "top_n_count": len(top_n_codes),
            "saved": True,
        }
