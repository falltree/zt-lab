#!/usr/bin/env python3
"""
TrainHub - 工业级 Alpha Operating System 统一入口

分层指令体系:
  Snapshot:  snapshot incremental / snapshot rebuild
  Infer:     infer latest / infer replay <date>
  Top:       top latest / top <date> [--n 100] [--detail]
  Train:     train [fast/default/strict] / train partial / train walkforward / train research
  Audit:     audit prediction / audit ic / audit drift / audit regime
  Model:     model current / model promote <ver> / model rollback / model retire <ver>
  Label:     label mature
  Web:       web [--port 50168]
  Status:    status
"""
import sys
import argparse
from datetime import date

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger
from core.state_manager import StateManager
from core.civilization_registry import (
    format_civ_label,
    get_civilization_by_command,
    list_active_civilizations,
    format_civilization_table,
)
from trainer.registry.pipeline_registry import PipelineRegistry, get_pipeline, list_pipelines
from trainer.utils.memory_manager import MemoryManager
from trainer.production.prediction_store import PredictionStore
from trainer.registry.model_registry import ModelRegistry


def _civ_title(command: str, action: str, extra: str = "") -> str:
    """生成统一的文明报告标题

    Args:
        command: trainhub 命令名 (如 vtype, range-v11, cross-mp)
        action: 动作 (Predict / Replay)
        extra: 额外信息 (如日期、范围)

    Returns:
        " 文明 [CIV_VTYPE] V型反转 V6 Predict — 2026-07-28"
        若命令未在注册表中, 返回 " 文明 {command} {action} {extra}"
    """
    info = get_civilization_by_command(command)
    if info:
        base = f" 文明 [{info.civ_id}] {info.name} {action}"
    else:
        base = f" 文明 {command} {action}"
    if extra:
        return f"{base} — {extra}"
    return base


# 兼容: 旧代码使用的 _species_title
def _species_title(command: str, action: str, extra: str = "") -> str:
    """[兼容] 同 _civ_title"""
    return _civ_title(command, action, extra)

logger = Logger.get_logger("trainhub", "trainhub")

PipelineRegistry.auto_discover()

COMMAND_TO_PIPELINE = {
    "train_fast": "train_fast",
    "train_default": "train_default",
    "train_strict": "train_strict",
    "train_production_v2": "train_production_v2",
    "train_incremental": "train_incremental",
    "predict_latest": "predict_latest",
    "validate_walkforward": "validate_walkforward",
    "research_feature": "research_feature",
    "production_daily": "production_daily",
    "mature_labels": "mature_labels",
    "prediction_audit": "prediction_audit",
}


def dispatch(command: str, **kwargs) -> bool:
    pipeline_name = COMMAND_TO_PIPELINE.get(command)
    if pipeline_name is None:
        logger.error(f"Unknown command: {command}")
        return False

    pipeline = get_pipeline(pipeline_name)
    if pipeline is None:
        logger.error(f"Pipeline '{pipeline_name}' not registered. Available: {[p['name'] for p in list_pipelines()]}")
        return False

    logger.info(f"Dispatching → {pipeline_name} (layer={pipeline.layer})")
    return pipeline.run(**kwargs)


# ================================================================
# Empty Pick Marker — 标记当日已预测但无符合条件选股
# ================================================================
def _write_empty_pick_marker(source: str, date_str: str, reason: str = "no_candidates") -> None:
    """写入"当日已预测但无符合条件选股"标记文件.

    用途: Web 日历据此标记区分"未预测"vs"已预测空", 避免用户反复点击触发预测.

    Args:
        source: 文明 source key (v21/reversal/vtype/cross_mp/range_v11/v2/v4/v8/vanguard/smart_gated)
        date_str: 日期 YYYY-MM-DD
        reason: 原因 (no_candidates / bear_strict / no_events)
    """
    import json as _json
    from datetime import datetime as _dt
    marker_dir = PathGuard.get_predictions_path("empty_markers") / source
    PathGuard.ensure_dir(marker_dir)
    payload = {
        "source": source,
        "date": date_str,
        "timestamp": _dt.now().isoformat(timespec="seconds"),
        "reason": reason,
    }
    marker_path = marker_dir / f"{date_str}.json"
    PathGuard.write_bytes(marker_path, _json.dumps(payload, ensure_ascii=False).encode("utf-8"))


# ================================================================
# Snapshot Commands
# ================================================================
def cmd_snapshot_incremental():
    """每日增量snapshot: datahub update → production预测"""
    logger.info("Snapshot incremental: building latest feature snapshot...")

    # Step 1: datahub update (增量更新数据)
    logger.info("  [1/2] DataHub增量更新...")
    try:
        from engines.incremental.update_engine import UpdateEngine
        for freq in ["daily", "min60"]:
            UpdateEngine.update(freq)
    except Exception as e:
        logger.warning(f"  DataHub update skipped: {e}")

    # Step 2: production预测
    logger.info("  [2/2] Production预测...")
    from trainer.pipelines.predict_latest import PredictLatestPipeline
    pipeline = PredictLatestPipeline()
    return pipeline.run()


def cmd_snapshot_rebuild():
    """全量重建snapshot (仅feature schema变化时使用)"""
    logger.info("Snapshot rebuild: full feature rebuild...")
    return dispatch("train_strict")


# ================================================================
# Infer Commands
# ================================================================
def cmd_infer_latest():
    """每日生产预测: latest snapshot → production model → live predictions"""
    return dispatch("predict_latest")


def cmd_infer_replay(target_date: str):
    """历史回放预测: 使用当日snapshot进行production replay"""
    logger.info(f"Infer replay for {target_date}...")
    return dispatch("predict_latest", target_date=target_date)


# ================================================================
# Top Commands
# ================================================================
def cmd_top(target_date: str = None, n: int = 20, detail: bool = False):
    """查询Top20/N预测结果"""
    store = PredictionStore()

    if target_date is None or target_date == "latest":
        target_date = store.get_latest_date()
        if target_date is None:
            print("No predictions available. Run 'trainhub infer latest' first.")
            return False

    top_df = store.get_top20(target_date, n=n)
    if top_df is None:
        print(f"No top20 data for {target_date}")
        return False

    # Print header
    print(f"\n{'='*80}")
    print(f" Top{n} Predictions for {target_date}")
    print(f"{'='*80}")

    if detail:
        meta = store.get_meta(target_date)
        if meta:
            print(f"  Model:       {meta.get('model_version', 'N/A')}")
            daily_feats = meta.get("daily_features", [])
            hybrid_feats = meta.get("hybrid_features", [])
            print(f"  Features:    daily={len(daily_feats)}, hybrid={len(hybrid_feats)}")
            regime_weights = meta.get("regime_weights", {})
            if regime_weights:
                wt_items = []
                for k, v in list(regime_weights.items())[:4]:
                    if isinstance(v, dict):
                        dw = v.get("daily", 0)
                        hw = v.get("hybrid", 0)
                        wt_items.append(f"{k}=D{dw:.0%}/H{hw:.0%}")
                    else:
                        wt_items.append(f"{k}={v}")
                print(f"  Regime Wt:   {', '.join(wt_items)}")

        diagnostics = store.get_prediction_diagnostics(target_date)
        if diagnostics:
            print(f"  Score std:   {diagnostics.get('score_std', 0):.6f}")
            print(f"  Top-Bot gap: {diagnostics.get('top_bottom_gap', 0):.6f}")
            healthy = diagnostics.get("is_healthy", False)
            print(f"  Health:      {'OK' if healthy else 'COLLAPSE WARNING'}")

        regime = store.get_regime_summary(target_date)
        if regime:
            print(f"  Regime:      {regime.get('dominant_regime', 'N/A')}")

        print()

    # Print table
    print(f"  {'Rank':>4}  {'Symbol':<10}  {'Name':<12}  {'Score':>10}  {'Close':>10}")
    print(f"  {'-'*4}  {'-'*10}  {'-'*12}  {'-'*10}  {'-'*10}")

    for row in top_df.iter_rows(named=True):
        rank = row.get("rank", 0)
        symbol = row.get("symbol", "")
        name = row.get("name", "")
        score = row.get("score", 0)
        close = row.get("close", 0)
        name_str = str(name)[:12] if name else ""
        close_str = f"{close:.2f}" if close else "-"
        print(f"  {rank:>4}  {symbol:<10}  {name_str:<12}  {score:>10.4f}  {close_str:>10}")

    print()
    return True


# ================================================================
# Train Commands
# ================================================================
def cmd_train(mode: str = "default"):
    """训练模型"""
    pipeline_key = f"train_{mode}"
    if pipeline_key not in COMMAND_TO_PIPELINE:
        logger.error(f"Unknown train mode: {mode}")
        return False
    return dispatch(pipeline_key)


def cmd_train_partial():
    """Weekly partial retrain: 新增snapshots → retrain latest folds only"""
    logger.info("Train partial: incremental retraining...")
    return dispatch("train_incremental")


def cmd_train_walkforward():
    """Monthly full walkforward retrain"""
    return dispatch("train_strict")


def cmd_train_research():
    """Quarterly full research retrain: 重新feature selection + feature hierarchy"""
    logger.info("Train research: full feature reselection + universe rebuild...")

    # Step 1: Rebuild symbol metadata
    logger.info("Step 1: Rebuilding symbol metadata...")
    from engines.universe.universe_engine import UniverseEngine
    UniverseEngine.build_symbol_metadata(force=True)

    # Step 2: Clear IC cache for full reselection
    import os
    research_dir = PathGuard.get_project_root() / "storage" / "research"
    for cache_file in ["daily_ic.parquet", "feature_stats.parquet"]:
        cache_path = research_dir / cache_file
        if cache_path.exists():
            os.remove(cache_path)
            logger.info(f"  Cleared {cache_file} for full reselection")

    # Step 3: Clear feature stores for full rebuild
    for store_dir in ["features", "features_hybrid", "features_predict"]:
        store_path = PathGuard.get_project_root() / "storage" / "cache" / store_dir
        if store_path.exists():
            import shutil
            shutil.rmtree(store_path)
            logger.info(f"  Cleared feature store: {store_dir}")

    # Step 4: Full retrain
    logger.info("Step 4: Starting full research training...")
    return dispatch("train_strict")


# ================================================================
# Ecology Commands
# ================================================================
def cmd_ecology(action: str = "analyze"):
    """Alpha Ecology分析命令"""
    if action == "analyze":
        return _cmd_ecology_analyze()
    elif action == "status":
        return _cmd_ecology_status()
    else:
        print(f"Unknown ecology action: {action}")
        return False


def _cmd_ecology_analyze():
    """运行完整Alpha Ecology分析"""
    import polars as pl

    logger.info("Running Alpha Ecology analysis...")

    # Load IC data
    ic_path = PathGuard.get_project_root() / "storage" / "research" / "daily_ic.parquet"
    if not ic_path.exists():
        print("No IC data available. Run training first.")
        return False

    ic_df = PathGuard.read_parquet(ic_path)
    if ic_df.is_empty():
        print("IC data is empty.")
        return False

    features = ic_df["feature"].unique().to_list()
    print(f"\n  IC data: {len(features)} features, {ic_df.height} records")

    # Check if incremental update is possible
    from engines.ecology_state import EcologyStateCache
    ic_dates = ic_df["date"].unique().sort().to_list()
    ic_date_range = (str(ic_dates[0]), str(ic_dates[-1])) if ic_dates else None

    if not EcologyStateCache.needs_update(ic_date_range, features):
        print("  Ecology state cache is up-to-date. Use 'ecology analyze --force' to force re-analysis.")

    # Run analysis
    from trainer.research.ecology_research import EcologyResearch
    results = EcologyResearch.run_full_analysis(ic_df, pl.DataFrame(), regime_df=None)

    # Save outputs
    EcologyResearch.save_research_outputs(results)

    # Save state cache
    EcologyStateCache.save_after_analysis(results, ic_date_range)

    # Print summary
    health_profiles = results.get("health_profiles", {})
    cluster_reports = results.get("cluster_reports", {})
    style_profiles = results.get("style_profiles", {})

    n_healthy = sum(1 for p in health_profiles.values() if p.get("health_level") == "healthy")
    n_warning = sum(1 for p in health_profiles.values() if p.get("health_level") == "warning")
    n_decaying = sum(1 for p in health_profiles.values() if p.get("health_level") == "decaying")
    n_dead = sum(1 for p in health_profiles.values() if p.get("health_level") == "dead")

    print(f"\n{'='*60}")
    print(f" Alpha Ecology Analysis Complete")
    print(f"{'='*60}")
    print(f"  Features analyzed: {len(features)}")
    print(f"  Health: {n_healthy} healthy, {n_warning} warning, {n_decaying} decaying, {n_dead} dead")
    print(f"  Clusters: {len(cluster_reports)}")
    print(f"  Styles: {len(style_profiles)}")
    print(f"  Outputs saved to: storage/research/")
    print()
    return True


def _cmd_ecology_status():
    """查看Alpha Ecology状态"""
    from engines.ecology_state import EcologyStateCache
    from core.registry.alpha_registry import AlphaRegistry

    print(f"\n{'='*60}")
    print(f" Alpha Ecology Status")
    print(f"{'='*60}")

    # State cache
    state = EcologyStateCache.load()
    if state:
        print(f"  Last analysis: {state.get('last_updated', 'N/A')}")
        print(f"  IC date range: {state.get('ic_date_range', 'N/A')}")
        print(f"  Features: {state.get('n_features', 0)}")
        health = state.get("health_summary", {})
        if health:
            print(f"  Health: {health.get('n_healthy', 0)} healthy, "
                  f"{health.get('n_warning', 0)} warning, "
                  f"{health.get('n_decaying', 0)} decaying, "
                  f"{health.get('n_dead', 0)} dead")
    else:
        print("  No ecology state cache found. Run 'trainhub ecology analyze' first.")

    # Alpha Registry
    registry = AlphaRegistry.get_instance()
    print(f"  Alpha Registry: {len(registry)} profiles")
    if len(registry) > 0:
        healthy = registry.get_healthy_features(min_health=0.3)
        diverse = registry.get_diverse_features(max_per_cluster=2)
        print(f"  Healthy features (>=0.3): {len(healthy)}")
        print(f"  Diverse features (max 2/cluster): {len(diverse)}")

    # Research outputs
    research_dir = PathGuard.get_project_root() / "storage" / "research"
    output_files = ["alpha_decay.parquet", "alpha_cluster.parquet", "health_report.parquet",
                    "style_classification.parquet", "alpha_behavior.parquet", "alpha_correlation.parquet"]
    print(f"\n  Research outputs:")
    for f in output_files:
        path = research_dir / f
        exists = "✓" if path.exists() else "✗"
        print(f"    {exists} {f}")

    # History
    history_dir = research_dir / "history"
    if history_dir.exists():
        history_runs = sorted([d.name for d in history_dir.iterdir() if d.is_dir()])
        print(f"\n  Analysis history: {len(history_runs)} runs")
        if history_runs:
            print(f"    Latest: {history_runs[-1]}")
            if len(history_runs) > 1:
                print(f"    Oldest: {history_runs[0]}")
    else:
        print(f"\n  Analysis history: 0 runs")

    print()
    return True


# ================================================================
# Evolve Commands
# ================================================================
def cmd_evolve(args):
    """Alpha Ecology演化命令"""
    action = args.action

    if action == "run":
        return _cmd_evolve_run(args)
    elif action == "status":
        return _cmd_evolve_status()
    elif action == "promote":
        return _cmd_evolve_promote(args.genome_id)
    elif action == "champion":
        return _cmd_evolve_champion()
    elif action == "challengers":
        return _cmd_evolve_challengers()
    elif action == "top":
        return _cmd_evolve_top(args)
    elif action == "replay":
        return _cmd_evolve_replay(args)
    elif action == "stress":
        return _cmd_evolve_stress()
    elif action == "cross-era":
        return _cmd_evolve_cross_era()
    else:
        print(f"Unknown evolve action: {action}")
        return False


def _cmd_evolve_run(args):
    """运行演化"""
    from trainer.ecology.evolution.orchestration.scheduler import EvolutionScheduler

    config = {
        "population_size": args.pop_size,
        "n_generations": args.generations,
    }

    print(f"\n  Starting Evolution...")
    print(f"  Population: {args.pop_size}, Generations: {args.generations}")

    results = EvolutionScheduler.run_evolution(config)

    print(f"\n{'='*60}")
    print(f" Evolution Complete")
    print(f"{'='*60}")
    print(f"  Epoch: {results['epoch_id']}")
    print(f"  Best Fitness: {results['best_fitness']:.4f}")
    print(f"  Shadow Validation: {'PASSED' if results['shadow_ok'] else 'FAILED'}")
    champion = results.get("champion")
    if champion:
        enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
        print(f"  Champion: {champion.genome_id}")
        print(f"  Enabled Factors ({len(enabled)}): {', '.join(enabled[:10])}")
    print()
    return True


def _cmd_evolve_status():
    """查看演化状态"""
    from trainer.ecology.evolution.orchestration.lifecycle import EvolutionLifecycle
    from trainer.ecology.evolution.genome.registry import GenomeRegistry

    status = EvolutionLifecycle.get_status()

    print(f"\n{'='*60}")
    print(f" Evolution Status")
    print(f"{'='*60}")
    print(f"  Champion: {status.get('champion_id', 'None')}")
    print(f"  Champion Fitness: {status.get('champion_fitness', 0):.4f}")

    genomes = GenomeRegistry.list_genomes()
    print(f"  Total Genomes: {len(genomes)}")

    # Storage stats
    import os
    evo_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage", "evolution")
    for category in ["champions", "challengers", "retired"]:
        cat_dir = os.path.join(evo_root, category)
        n_files = len([f for f in os.listdir(cat_dir) if f.endswith('.json')]) if os.path.exists(cat_dir) else 0
        print(f"  {category.capitalize()}: {n_files}")
    print()
    return True


def _cmd_evolve_promote(genome_id: str = None):
    """晋升挑战者为冠军"""
    from trainer.ecology.evolution.champion.promotion import ChampionPromotion
    from trainer.ecology.evolution.champion.archive import ChampionArchive

    if genome_id is None:
        # 自动选择最佳挑战者
        challengers = ChampionArchive.load_challengers()
        if not challengers:
            print("No challengers available for promotion.")
            return False
        genome_id = challengers[0].genome_id
        print(f"  Auto-selecting best challenger: {genome_id}")

    success = ChampionPromotion.promote(genome_id)
    if success:
        print(f"  Champion promoted: {genome_id}")
    else:
        print(f"  Promotion failed: {genome_id} not found")
    return success


def _cmd_evolve_champion():
    """查看当前冠军"""
    from trainer.ecology.evolution.champion.archive import ChampionArchive

    champion = ChampionArchive.load_champion()
    if champion is None:
        print("\n  No champion found. Run 'trainhub evolve run' first.")
        return True

    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
    print(f"\n{'='*60}")
    print(f" Current Champion")
    print(f"{'='*60}")
    print(f"  ID: {champion.genome_id}")
    print(f"  Generation: {champion.generation}")
    print(f"  Fitness: {champion.fitness_score:.4f}")
    print(f"  Enabled Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"  CS: rank={champion.cs_genome.rank_method}, combine={champion.cs_genome.combine_method}")
    print(f"  Portfolio: topk={champion.portfolio_genome.topk}, rebalance={champion.portfolio_genome.rebalance_days}")
    print(f"  Ecology: crowding={champion.ecology_genome.crowding_penalty:.2f}, entropy={champion.ecology_genome.entropy_target:.2f}")
    print()
    return True


def _cmd_evolve_challengers():
    """查看所有挑战者"""
    from trainer.ecology.evolution.champion.archive import ChampionArchive

    challengers = ChampionArchive.load_challengers()
    if not challengers:
        print("\n  No challengers found. Run 'trainhub evolve run' first.")
        return True

    print(f"\n{'='*60}")
    print(f" Challengers ({len(challengers)})")
    print(f"{'='*60}")
    for i, c in enumerate(challengers[:10]):
        enabled = sum(1 for g in c.factor_genome.factors.values() if g.enabled)
        print(f"  {i+1}. {c.genome_id} fitness={c.fitness_score:.4f} factors={enabled}")
    print()
    return True


def _cmd_evolve_top(args):
    """使用Evolution Champion生成Top20预测"""
    import polars as pl
    from trainer.ecology.evolution.champion.archive import ChampionArchive
    from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay, FACTOR_GROUP_COLUMNS
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
    from engines.universe.symbol_name_map import SymbolNameMap

    # 1. 加载Champion
    champion = ChampionArchive.load_champion()
    if champion is None:
        # 尝试加载最佳challenger
        challengers = ChampionArchive.load_challengers()
        if challengers:
            champion = max(challengers, key=lambda g: g.fitness_score)
            print(f"  No champion, using best challenger (fitness={champion.fitness_score:.4f})")
        else:
            print("\n  No champion/challenger found. Run 'trainhub evolve run' first.")
            return True

    # 2. 加载最新CS数据
    print(f"\n  Loading latest CS data...")
    cs_df = EvaluationPipeline._load_cs_data()
    if cs_df.is_empty():
        print("  Failed to load CS data")
        return False

    # 获取最新日期
    dates = sorted(cs_df["date"].unique().to_list())
    latest_date = dates[-1]
    latest_cs = cs_df.filter(pl.col("date") == latest_date)

    # 3. 应用Champion Genome评分
    factor_weights = PortfolioReplay._build_factor_weights(champion, latest_cs.columns)
    rank_method = champion.cs_genome.rank_method
    scored_cs = PortfolioReplay._apply_alpha_score(latest_cs, factor_weights, rank_method)

    # 4. 截面排名
    topk = champion.portfolio_genome.topk
    scored_cs = scored_cs.with_columns(
        pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
    )

    # 5. Top20
    top20 = scored_cs.filter(pl.col("rank") <= 20).sort("rank")

    # 6. 添加股票名称
    name_map = SymbolNameMap()
    name_map.load()
    top20 = top20.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get_name(s), return_dtype=pl.Utf8).alias("name")
    )

    # 7. 输出
    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
    print(f"\n{'='*80}")
    print(f" Evolution Champion Top20 — {latest_date}")
    print(f"{'='*80}")
    print(f"  Champion: {champion.genome_id}")
    print(f"  Fitness: {champion.fitness_score:.4f}")
    print(f"  Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"  CS: rank_method={rank_method}")
    print(f"  Portfolio: topk={topk}, rebalance={champion.portfolio_genome.rebalance_days}d")
    print(f"{'─'*80}")
    print(f"  {'Rank':<6} {'Code':<10} {'Name':<12} {'Alpha Score':<14} {'Factor Detail'}")
    print(f"  {'─'*6} {'─'*10} {'─'*12} {'─'*14} {'─'*30}")

    # 构建因子贡献详情
    for row in top20.iter_rows(named=True):
        symbol = row["symbol"]
        name = row.get("name", "")
        score = row["alpha_score"]
        rank = row["rank"]

        # 计算各因子贡献
        details = []
        day_row = latest_cs.filter(pl.col("symbol") == symbol)
        for group_name, gene in champion.factor_genome.factors.items():
            if not gene.enabled:
                continue
            sub_cols = FACTOR_GROUP_COLUMNS.get(group_name, [])
            for col in sub_cols:
                if col in day_row.columns:
                    val = day_row[col][0]
                    if val is not None:
                        details.append(f"{col}={val:.2f}")

        detail_str = " ".join(details[:6])
        print(f"  {rank:<6} {symbol:<10} {name:<12} {score:<14.4f} {detail_str}")

    print(f"{'='*80}")

    # 8. 保存到predictions
    try:
        from core.path_guard import PathGuard
        pred_dir = PathGuard.get_project_root() / "storage" / "predictions" / str(latest_date)
        PathGuard.ensure_dir(pred_dir)

        # 保存top20
        top20_save = top20.select([
            pl.col("symbol"),
            pl.col("alpha_score").alias("score"),
            pl.col("rank"),
        ])
        PathGuard.write_parquet(top20_save, pred_dir / "top20_evolution.parquet")

        # 保存全量scored
        scored_save = scored_cs.select([
            pl.col("symbol"),
            pl.col("alpha_score").alias("score"),
        ])
        PathGuard.write_parquet(scored_save, pred_dir / "predictions_evolution.parquet")

        print(f"  Saved: {pred_dir}")
    except Exception as e:
        print(f"  Warning: Failed to save predictions: {e}")

    print()
    return True


def _cmd_evolve_replay(args):
    """使用Evolution Champion对历史日期进行Replay"""
    import polars as pl
    from trainer.ecology.evolution.champion.archive import ChampionArchive
    from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay, FACTOR_GROUP_COLUMNS
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
    from engines.universe.symbol_name_map import SymbolNameMap

    target_date = getattr(args, 'date', None)
    if not target_date:
        print("\n  Error: evolve replay requires --date YYYY-MM-DD")
        print("  Usage: python3 trainhub.py evolve replay --date 2026-05-20")
        return False

    champion = ChampionArchive.load_champion()
    if champion is None:
        challengers = ChampionArchive.load_challengers()
        if challengers:
            champion = max(challengers, key=lambda g: g.fitness_score)
            print(f"  No champion, using best challenger (fitness={champion.fitness_score:.4f})")
        else:
            print("\n  No champion/challenger found. Run 'trainhub evolve run' first.")
            return False

    print(f"\n  Loading CS data for {target_date}...")
    try:
        parts = target_date.replace("/", "-").split("-")
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        from datetime import date
        target = date(y, m, d)
    except Exception:
        print(f"  Invalid date format: {target_date}")
        return False

    from core.path_guard import PathGuard
    cs_path = PathGuard.get_cs_path("daily", year=y, month=m)
    day_cs = pl.DataFrame()
    if cs_path.exists():
        parquet_file = cs_path / "data.parquet"
        if parquet_file.exists():
            month_cs = pl.read_parquet(str(parquet_file))
            drop_cols = [c for c in ["year", "month"] if c in month_cs.columns]
            if drop_cols:
                month_cs = month_cs.drop(drop_cols)
            day_cs = month_cs.filter(pl.col("date") == target)

    if day_cs.is_empty():
        print(f"  No CS data for {target_date}")
        return False

    factor_weights = PortfolioReplay._build_factor_weights(champion, day_cs.columns)
    rank_method = champion.cs_genome.rank_method
    scored_cs = PortfolioReplay._apply_alpha_score(day_cs, factor_weights, rank_method)

    topk = champion.portfolio_genome.topk
    scored_cs = scored_cs.with_columns(
        pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
    )

    top20 = scored_cs.filter(pl.col("rank") <= 20).sort("rank")

    name_map = SymbolNameMap()
    name_map.load()
    top20 = top20.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get_name(s), return_dtype=pl.Utf8).alias("name")
    )

    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]

    print(f"\n{'='*80}")
    print(f" Evolution Champion Replay — {target_date}")
    print(f"{'='*80}")
    print(f"  Champion: {champion.genome_id}")
    print(f"  Fitness: {champion.fitness_score:.4f}")
    print(f"  Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"  CS: rank_method={rank_method}")
    print(f"{'─'*80}")
    print(f"  {'Rank':<6} {'Code':<10} {'Name':<12} {'Alpha Score':<14}")
    print(f"  {'─'*6} {'─'*10} {'─'*12} {'─'*14}")

    for row in top20.iter_rows(named=True):
        rank = row["rank"]
        symbol = row["symbol"]
        name = row.get("name", "")
        score = row["alpha_score"]
        print(f"  {rank:<6} {symbol:<10} {name:<12} {score:<14.4f}")

    print(f"{'='*80}")
    print()
    return True


def _cmd_evolve_stress():
    """Regime Stress Test - 市场环境压力测试"""
    import polars as pl
    from trainer.ecology.evolution.champion.archive import ChampionArchive
    from trainer.ecology.stress.regime_tester import RegimeTester
    from trainer.ecology.stress.regime_map import RegimeMap
    from trainer.ecology.stress.stability_score import StabilityScore
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline

    champion = ChampionArchive.load_champion()
    if champion is None:
        challengers = ChampionArchive.load_challengers()
        if challengers:
            champion = max(challengers, key=lambda g: g.fitness_score)
            print(f"  No champion, using best challenger (fitness={champion.fitness_score:.4f})")
        else:
            print("\n  No champion/challenger found. Run 'trainhub evolve run' first.")
            return False

    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
    print(f"\n{'='*80}")
    print(f" Regime Stress Test — Alpha Survivability")
    print(f"{'='*80}")
    print(f"  Champion: {champion.genome_id}")
    print(f"  Fitness:  {champion.fitness_score:.4f}")
    print(f"  Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"{'─'*80}")

    print(f"\n  Loading CS data (full history)...")
    from trainer.loader import load_cs
    cs_df = load_cs("daily")
    if cs_df is None or cs_df.is_empty():
        print("  Failed to load CS data")
        return False
    drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
    if drop_cols:
        cs_df = cs_df.drop(drop_cols)

    print(f"  Loading long-term label data (from raw daily)...")
    from trainer.ecology.stress.longterm_label import build_longterm_label
    label_df = build_longterm_label()
    if label_df.is_empty():
        print("  Warning: Long-term label build failed, falling back to label store...")
        label_df = EvaluationPipeline._load_label_data()

    dates = sorted(cs_df["date"].unique().to_list())
    print(f"  CS data: {cs_df.shape[0]} rows, {len(dates)} trading days")
    print(f"  Date range: {dates[0]} ~ {dates[-1]}")

    print(f"\n  Building regime map...")
    regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)
    regime_counts = {}
    for r in regime_map.values():
        regime_counts[r] = regime_counts.get(r, 0) + 1
    print(f"  Regime distribution:")
    for r in RegimeMap.REGIME_TYPES:
        n = regime_counts.get(r, 0)
        pct = n / len(regime_map) * 100 if regime_map else 0
        print(f"    {r:>12}: {n:>4} days ({pct:>5.1f}%)")

    RegimeMap.save(regime_map)
    print(f"  Regime map saved to storage/regime_map/")

    print(f"\n  Running regime stress test...")
    results = RegimeTester.test(champion, cs_df, label_df)

    print(f"\n{'='*80}")
    print(f" Regime Stress Test Results")
    print(f"{'='*80}")
    print(f"  {'Regime':<12} {'Sharpe':>8} {'IC':>8} {'AnnRet':>8} {'MDD':>8} {'Days':>6}")
    print(f"  {'─'*12} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")

    for regime in ["overall"] + RegimeMap.REGIME_TYPES:
        if regime in results and isinstance(results[regime], dict):
            r = results[regime]
            sharpe = r.get("sharpe", 0.0)
            ic = r.get("ic", 0.0)
            ann_ret = r.get("ann_ret", 0.0)
            mdd = r.get("mdd", 0.0)
            n_days = r.get("n_days", "")
            days_str = f"{n_days}" if n_days != "" else ""
            sharpe_flag = " ⚠" if sharpe < 0 else " ✓" if sharpe > 2 else ""
            print(f"  {regime:<12} {sharpe:>8.2f}{sharpe_flag} {ic:>8.4f} {ann_ret:>8.2%} {mdd:>8.4f} {days_str:>6}")

    consistency = results.get("regime_consistency", 0.0)
    survival = results.get("survival_score", 0.0)
    print(f"{'─'*80}")
    print(f"  Regime Consistency: {consistency:.4f}")
    print(f"  Survival Score:     {survival:.4f}")

    verdict = "SURVIVES" if survival >= 0.6 else "FRAGILE" if survival >= 0.3 else "DEAD"
    print(f"  Verdict:            {verdict}")

    if verdict == "DEAD":
        print(f"\n  ⚠ Alpha在部分市场环境下死亡！需要重新进化。")
        print(f"  建议: 增加regime_consistency权重，或启用RegimeAwareGenome。")
    elif verdict == "FRAGILE":
        print(f"\n  ⚠ Alpha在某些市场环境下脆弱。")
        print(f"  建议: 关注Sharpe为负的regime，调整因子权重。")
    else:
        print(f"\n  ✓ Alpha跨市场环境存活，具备工业级生存能力。")

    cross_era_result = None
    if label_df is not None and not label_df.is_empty() and len(dates) >= 120:
        print(f"\n  Running cross-era validation for stability score...")
        from trainer.ecology.stress.cross_era import CrossEraValidator
        cross_era_result = CrossEraValidator.validate(champion, cs_df, label_df, n_folds=4)

        print(f"\n  Cross-era Summary:")
        print(f"    Mean Sharpe:  {cross_era_result['mean_test_sharpe']:.2f}")
        print(f"    Min Sharpe:   {cross_era_result['min_test_sharpe']:.2f}")
        print(f"    Sharpe Std:   {cross_era_result['sharpe_std']:.2f}")
        print(f"    Survival:     {cross_era_result['cross_era_survival']:.1%}")

    stability = StabilityScore.compute(regime_result=results, cross_era_result=cross_era_result,
                                       fitness=champion.fitness_score)
    print(f"\n{'─'*80}")
    print(f"  Stability Score: {stability['stability_score']:.4f} — Grade: {stability['grade']}")
    print(f"  Components:")
    print(f"    Sharpe norm:           {stability['sharpe']:.2f} → {min(1.0, max(0.0, stability['sharpe'] / 10.0)):.4f}")
    print(f"    IC norm:               {stability['ic']:.4f} → {min(1.0, max(0.0, stability['ic'] / 0.08)):.4f}")
    print(f"    Regime Consistency:    {stability['regime_consistency']:.4f}")
    print(f"    Cross-era Survival:    {stability['cross_era_survival']:.4f}")
    print(f"    Drawdown Control:      {stability['drawdown_control']:.4f}")
    print(f"    Min Regime Sharpe:     {stability['min_regime_sharpe']:.2f}")
    print(f"{'='*80}")
    print()
    return True


def _cmd_evolve_cross_era():
    """Cross-era Validation - 跨时代验证"""
    import polars as pl
    from trainer.ecology.evolution.champion.archive import ChampionArchive
    from trainer.ecology.stress.cross_era import CrossEraValidator
    from trainer.ecology.stress.stability_score import StabilityScore
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline

    champion = ChampionArchive.load_champion()
    if champion is None:
        challengers = ChampionArchive.load_challengers()
        if challengers:
            champion = max(challengers, key=lambda g: g.fitness_score)
            print(f"  No champion, using best challenger (fitness={champion.fitness_score:.4f})")
        else:
            print("\n  No champion/challenger found. Run 'trainhub evolve run' first.")
            return False

    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
    print(f"\n{'='*80}")
    print(f" Cross-era Validation — Alpha Migration Test")
    print(f"{'='*80}")
    print(f"  Champion: {champion.genome_id}")
    print(f"  Fitness:  {champion.fitness_score:.4f}")
    print(f"  Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"{'─'*80}")

    print(f"\n  Loading CS data (full history)...")
    from trainer.loader import load_cs
    cs_df = load_cs("daily")
    if cs_df is None or cs_df.is_empty():
        print("  Failed to load CS data")
        return False
    drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
    if drop_cols:
        cs_df = cs_df.drop(drop_cols)

    print(f"  Loading long-term label data (from raw daily)...")
    from trainer.ecology.stress.longterm_label import build_longterm_label
    label_df = build_longterm_label()
    if label_df.is_empty():
        print("  Warning: Long-term label build failed, falling back to label store...")
        label_df = EvaluationPipeline._load_label_data()

    dates = sorted(cs_df["date"].unique().to_list())
    print(f"  CS data: {cs_df.shape[0]} rows, {len(dates)} trading days")
    print(f"  Date range: {dates[0]} ~ {dates[-1]}")

    n_folds = max(2, min(6, len(dates) // 60))
    print(f"\n  Running cross-era validation ({n_folds} folds)...")
    results = CrossEraValidator.validate(champion, cs_df, label_df, n_folds=n_folds)

    print(f"\n{'='*80}")
    print(f" Cross-era Validation Results")
    print(f"{'='*80}")
    print(f"  {'Fold':<6} {'Period':<28} {'Days':>6} {'Sharpe':>8} {'IC':>8} {'AnnRet':>8} {'MDD':>8}")
    print(f"  {'─'*6} {'─'*28} {'─'*6} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

    for fold in results.get("folds", []):
        fold_id = fold.get("fold", "?")
        start = fold.get("test_start", "?")
        end = fold.get("test_end", "?")
        n_days = fold.get("n_test_days", 0)
        sharpe = fold.get("sharpe", 0.0)
        ic = fold.get("ic", 0.0)
        ann_ret = fold.get("ann_ret", 0.0)
        mdd = fold.get("mdd", 0.0)
        period = f"{start} ~ {end}"
        sharpe_flag = " ⚠" if sharpe < 0 else " ✓" if sharpe > 2 else ""
        print(f"  {fold_id:<6} {period:<28} {n_days:>6} {sharpe:>8.2f}{sharpe_flag} {ic:>8.4f} {ann_ret:>8.2%} {mdd:>8.4f}")

    mean_sharpe = results.get("mean_test_sharpe", 0.0)
    min_sharpe = results.get("min_test_sharpe", 0.0)
    sharpe_std = results.get("sharpe_std", 0.0)
    survival = results.get("cross_era_survival", 0.0)

    print(f"{'─'*80}")
    print(f"  Mean Sharpe:       {mean_sharpe:.2f}")
    print(f"  Min Sharpe:        {min_sharpe:.2f}")
    print(f"  Sharpe Std:        {sharpe_std:.2f}")
    print(f"  Cross-era Survival:{survival:.1%}")

    if min_sharpe < 0:
        print(f"\n  ⚠ Alpha在某些时代Sharpe为负！市场迁移能力不足。")
        print(f"  建议: 缩短训练窗口，增加walk-forward验证。")
    elif min_sharpe < 2:
        print(f"\n  ⚠ Alpha在某些时代表现偏弱。")
        print(f"  建议: 关注最弱时代的因子暴露，增加防御性因子。")
    else:
        print(f"\n  ✓ Alpha跨时代表现稳定，具备市场迁移能力。")

    print(f"{'='*80}")
    print()
    return True


# ================================================================
# Species Commands - Alpha物种系统
# ================================================================
def cmd_pattern_advisor(args):
    """个股形态分析命令 (四档交易策略建议)"""
    action = getattr(args, 'action', None)
    if action == "predict":
        return _cmd_pattern_advisor_predict(args)
    elif action == "refresh":
        return _cmd_pattern_advisor_refresh(args)
    elif action == "replay":
        return _cmd_pattern_advisor_replay(args)
    elif action == "analyze":
        return _cmd_pattern_advisor_analyze(args)
    elif action == "backtest":
        return _cmd_pattern_advisor_backtest(args)
    print("用法: trainhub pattern-advisor {predict|replay|analyze|backtest} [--date/--start-date/--end-date]")
    return False


def _cmd_pattern_advisor_predict(args):
    """单日批量分析 — 当日各文明top20上榜股的四档建议"""
    from sandbox.experiments.pattern_advisor import predict, save_daily, extend_backtest

    date_key = getattr(args, "date", None)
    out = predict(date_key)
    if out is None or out.is_empty():
        print(f"  ✗ {date_key or '最新日'}: 无上榜股或数据不足")
        return False
    save_daily(out, date_key)
    # 增量扩展历史回测到最新交易日 → Web 日历覆盖每个交易日 (无需等待 T+10 生成即显示)
    try:
        extend_backtest()
    except Exception as ex:
        print(f"  ⚠ 历史回测扩展失败: {ex}")
    print(out.head(20).to_pandas().to_string(index=False))
    return True


def _pattern_latest_trading_day():
    """CS 日线最新交易日 (YYYYMMDD int), 全市场方向预测补算的截止日"""
    from datetime import date as _date
    from sandbox.experiments import pattern_advisor as _pa
    latest = None
    for f in _pa._list_parquet_files(_date(2022, 1, 1), _date(2026, 12, 31), _pa.CS_DAILY_DIR):
        try:
            for d in pl.read_parquet(f, columns=["date"])["date"].unique().to_list():
                yyyymmdd = int(f"{d.year:04d}{d.month:02d}{d.day:02d}")
                if latest is None or yyyymmdd > latest:
                    latest = yyyymmdd
        except Exception:
            continue
    return latest


def _civilization_latest_universe_day():
    """文明选股 top20 池的最新日期 (YYYYMMDD int).

    文明选股每日手动更新, 每更新一次就会有一个新日期的选股文件; 形态分析以该日期为分析日.
    """
    from datetime import date as _date
    from sandbox.experiments import pattern_advisor as _pa
    universe = _pa.build_listed_universe(_date(2022, 1, 1), _date(2026, 12, 31))
    if universe is None or universe.is_empty():
        return None
    return int(universe["date"].max().strftime("%Y%m%d"))


def _next_day_yyyymmdd(yyyymmdd: int) -> int:
    """YYYYMMDD 整数 +1 天 (真实日历进位, 避免 20260930+1=20260931 这类非法日期)"""
    from datetime import date as _date, timedelta as _td
    d = _date(yyyymmdd // 10000, (yyyymmdd // 100) % 100, yyyymmdd % 100)
    return int((d + _td(days=1)).strftime("%Y%m%d"))


def _cmd_pattern_advisor_refresh(args):
    """数据更新后增量刷新: 补算缺失方向预测 + 生成最新日形态推荐 + 扩展历史回测.

    日期参数控制方向预测的补算范围 (遗漏某日/某段区间时用于追算):
      - 无日期参数 : 补算 已有方向预测+1 ~ max(CS最新交易日, 文明选股最新选股日)
      - --date       : 只补算指定单日 (YYYYMMDD, 含该日方向预测)
      - --start-date / --end-date : 只补算该区间内的方向预测 (可为空默认到最新)
    形态推荐始终以"文明选股最新选股文件日期"为分析日 (文明选股每日手动更新产生新日期文件).
    """
    from sandbox.experiments import pattern_advisor as _pa
    from sandbox.experiments import batch_predict_direction as _bd

    date_arg = getattr(args, "date", None)
    start_arg = getattr(args, "start_date", None)
    end_arg = getattr(args, "end_date", None)

    # 0) 已有方向预测的最新日期
    pred_root = _bd.PRED_ROOT
    existing = sorted(int(p.name[:8]) for p in pred_root.glob("*.parquet") if p.suffix == ".parquet")
    last_dir = existing[-1] if existing else 20220101
    print(f"[1/5] 已有方向预测最新: {last_dir}")

    # 1) CS 最新交易日 (方向预测默认补齐上限) 与 文明选股最新选股日 (形态分析目标)
    latest = _pattern_latest_trading_day()
    if latest is None:
        print("  ✗ 无法确定 CS 最新交易日"); return False
    print(f"[2/5] CS 最新交易日: {latest}")

    univ_day = _civilization_latest_universe_day()
    print(f"     文明选股最新选股日: {univ_day}")
    if univ_day is None:
        print("  ✗ 无文明选股 top20 文件可用, 请先更新文明选股再刷新"); return False

    # 2) 依据日期参数确定方向预测补算区间
    if date_arg:
        target_start = int(date_arg)
        target_end = int(date_arg)
        print(f"     指定单日补算: {date_arg}")
    else:
        if start_arg:
            target_start = int(start_arg)
        else:
            target_start = _next_day_yyyymmdd(last_dir)
        if end_arg:
            target_end = int(end_arg)
        else:
            target_end = max(latest, univ_day)
        if start_arg or end_arg:
            print(f"     指定区间补算: {target_start:08d} ~ {target_end:08d}")
    print(f"[3/5] 方向预测补算范围: {target_start:08d} ~ {target_end:08d}")

    # 3) 若范围内存在缺口 → 增量补算方向预测
    need_from = max(target_start, _next_day_yyyymmdd(last_dir))
    if target_end >= need_from:
        if not existing:
            print("  ✗ 无任何方向预测文件, 请先全量生成: python3 sandbox/experiments/batch_predict_direction.py")
            return False
        _s = f"{need_from:08d}"
        _e = f"{target_end:08d}"
        if _s > _e:
            print("  → 范围内方向预测已最新, 无需补算")
        else:
            print(f"[4/5] → 补算方向预测 {_s[0:4]}-{_s[4:6]}-{_s[6:]} ~ {_e[0:4]}-{_e[4:6]}-{_e[6:]}")
            import subprocess, sys as _py_sys
            r = subprocess.run([_py_sys.executable, "sandbox/experiments/batch_predict_direction.py", _s, _e], check=False)
            if r.returncode != 0:
                print("  ✗ 方向预测补算失败"); return False
    else:
        print("  → 方向预测已是最新, 无需补算")

    # 4) 最新日形态推荐 + 扩展回测 (始终以文明选股最新选股日为分析日)
    print(f"[5/5] 生成 {univ_day} 形态推荐并扩展回测...")
    out = _pa.predict(f"{univ_day:08d}")
    if out is None or out.is_empty():
        print("  ✗ 最新选股日无上榜股"); return False
    _pa.save_daily(out, None)
    try:
        _pa.extend_backtest()
    except Exception as ex:
        print(f"  ⚠ 历史回测扩展失败: {ex}")
    print(f"  ✓ 完成: {out.height:,} 行推荐已写入 (日期 {univ_day})")
    return True


def _cmd_pattern_advisor_replay(args):
    """历史重放 — 按月分块全量重放"""
    from sandbox.experiments.pattern_advisor import replay, save_daily

    start = getattr(args, "start_date", None)
    end = getattr(args, "end_date", None)
    df = replay(start, end)
    if df.is_empty():
        print("  ✗ 重放无数据")
        return False
    print(f"  ✓ 重放: {df.height:,} 行, {df['date'].n_unique()} 天")
    if getattr(args, "save", False):
        save_daily(df)
    return True


def _cmd_pattern_advisor_analyze(args):
    """单股单日查询"""
    from sandbox.experiments.pattern_advisor import analyze_symbol

    symbol = getattr(args, "symbol", None)
    if not symbol:
        print("  ✗ 缺少股票代码, 用法: trainhub pattern-advisor analyze 600000 [--date YYYYMMDD]")
        return False
    date_key = getattr(args, "date", None)
    out = analyze_symbol(symbol, date_key)
    if out is None or out.is_empty():
        print(f"  ✗ {symbol} 在 {date_key or '最新日'} 无形态数据")
        return False
    print(out.to_pandas().to_string(index=False))
    return True


def _cmd_pattern_advisor_backtest(args):
    """形态×action×regime 回测验证"""
    from sandbox.experiments.pattern_advisor import run_backtest_report

    start = getattr(args, "start_date", "2022-01-01")
    end = getattr(args, "end_date", None)
    run_backtest_report(start, end)
    return True


def cmd_species(args):
    """Alpha物种系统命令"""
    action = args.action if hasattr(args, 'action') else 'list'
    species_id = getattr(args, 'species_id', None)

    if action == "list":
        return _cmd_species_list()
    elif action == "run":
        return _cmd_species_run(species_id, args)
    elif action == "run-all":
        return _cmd_species_run_all(args)
    elif action == "run-core":
        return _cmd_species_run_core(args)
    elif action == "run-hunters":
        return _cmd_species_run_hunters(args)
    elif action == "daily":
        return _cmd_species_daily(args)
    elif action == "top20":
        return _cmd_species_top20(args)
    elif action == "replay":
        return _cmd_species_replay(args)
    elif action == "status":
        return _cmd_species_status(species_id)
    elif action == "champion":
        return _cmd_species_champion(species_id)
    elif action == "promote":
        return _cmd_species_promote(species_id)
    elif action == "meta-replay":
        return _cmd_species_meta_replay()
    elif action == "router":
        return _cmd_species_router()
    elif action == "lifecycle":
        return _cmd_species_lifecycle()
    elif action == "reset":
        return _cmd_species_reset()
    else:
        _cmd_species_list()
        return True


def _cmd_species_list():
    """列出所有物种（双层：Core + Hunter）"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY, get_core_species, get_hunter_species
    from trainer.ecology.species.species_archive import SpeciesArchive

    print(f"\n{'='*80}")
    print(f" Alpha Species System — 双层文明")
    print(f"{'='*80}")

    statuses = SpeciesArchive.get_species_status()

    core_ids = set(get_core_species().keys())
    hunter_ids = set(get_hunter_species().keys())

    print(f"\n  ▸ Core Civilization（核心生存层 — 70%资金）")
    print(f"  {'物种ID':<24} {'名称':<8} {'冠军':>4} {'Fitness':>8} {'Age':>5} {'Decay':>5} {'Pop':>4} {'Gen':>4} {'ES':>3} {'Regime偏好':<20}")
    print(f"  {'─'*24} {'─'*8} {'─'*4} {'─'*8} {'─'*5} {'─'*5} {'─'*4} {'─'*4} {'─'*3} {'─'*20}")

    for s in statuses:
        if s["species_id"] not in core_ids:
            continue
        champion_mark = "✓" if s["has_champion"] else "✗"
        fitness_str = f"{s['champion_fitness']:.4f}" if s["champion_fitness"] else "—"
        age_str = f"{s['age_days']}d" if s["has_champion"] else "—"
        decay_str = f"{s['age_decay']:.2f}" if s["has_champion"] else "—"
        regime_str = ", ".join(f"{k}:{v:.1f}" for k, v in s["regime_affinity"].items())
        print(f"  {s['species_id']:<24} {s['display_name']:<8} {champion_mark:>4} {fitness_str:>8} "
              f"{age_str:>5} {decay_str:>5} {s['evo_pop_size']:>4} {s['evo_generations']:>4} "
              f"{s['early_stop_patience']:>3} {regime_str:<20}")

    print(f"\n  ▸ Hunter Civilization（猎手进攻层 — 30%资金）")
    print(f"  {'物种ID':<24} {'名称':<8} {'冠军':>4} {'Fitness':>8} {'Age':>5} {'MaxAge':>6} {'Pop':>4} {'Gen':>4} {'ES':>3} {'Regime偏好':<20}")
    print(f"  {'─'*24} {'─'*8} {'─'*4} {'─'*8} {'─'*5} {'─'*6} {'─'*4} {'─'*4} {'─'*3} {'─'*20}")

    for s in statuses:
        if s["species_id"] not in hunter_ids:
            continue
        champion_mark = "✓" if s["has_champion"] else "✗"
        fitness_str = f"{s['champion_fitness']:.4f}" if s["champion_fitness"] else "—"
        age_str = f"{s['age_days']}d" if s["has_champion"] else "—"
        max_age = s.get("max_age_days", 30)
        regime_str = ", ".join(f"{k}:{v:.1f}" for k, v in s["regime_affinity"].items())
        print(f"  {s['species_id']:<24} {s['display_name']:<8} {champion_mark:>4} {fitness_str:>8} "
              f"{age_str:>5} {max_age:>6} {s['evo_pop_size']:>4} {s['evo_generations']:>4} "
              f"{s['early_stop_patience']:>3} {regime_str:<20}")

    n_with_champion = sum(1 for s in statuses if s["has_champion"])
    core_champions = sum(1 for s in statuses if s["has_champion"] and s["species_id"] in core_ids)
    hunter_champions = sum(1 for s in statuses if s["has_champion"] and s["species_id"] in hunter_ids)
    total_evals = sum(s["evo_pop_size"] * s["evo_generations"] for s in statuses)
    print(f"{'─'*80}")
    print(f"  物种总数: {len(statuses)} | Core: {len(core_ids)}(冠军{core_champions}) | Hunter: {len(hunter_ids)}(冠军{hunter_champions})")
    print(f"  总评估量(run-all): ≈{total_evals} evaluations")
    print(f"{'='*80}")
    print()
    return True


def _cmd_species_run(species_id, args):
    """运行物种级进化"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    if species_id and species_id not in SPECIES_REGISTRY:
        print(f"\n  Unknown species: {species_id}")
        print(f"  Available: {', '.join(SPECIES_REGISTRY.keys())}")
        return False

    if not species_id:
        print("\n  Please specify --species-id")
        print(f"  Available: {', '.join(SPECIES_REGISTRY.keys())}")
        return False

    cfg = SPECIES_REGISTRY[species_id]
    config = {}
    pop_size = getattr(args, 'pop_size', None)
    generations = getattr(args, 'generations', None)
    if pop_size is not None:
        config["population_size"] = pop_size
    if generations is not None:
        config["generations"] = generations

    print(f"\n  Evolving species: {cfg.display_name} ({species_id})...")
    print(f"  Parameters: pop={config.get('population_size', cfg.evo_pop_size)}, "
          f"gen={config.get('generations', cfg.evo_generations)}, "
          f"early_stop={cfg.early_stop_patience}")

    result = SpeciesEvolution.run(species_id, config)

    if "error" not in result:
        early_stop_str = " (early-stopped)" if result.get("early_stopped") else ""
        print(f"  ✓ {species_id}: fitness={result['best_fitness']:.4f} "
              f"gen={result['n_generations']}/{result['max_generations']}{early_stop_str}")
    else:
        print(f"  ✗ {species_id}: {result['error']}")

    return True


def _cmd_species_run_all(args):
    """运行所有物种进化（使用各自专属参数）"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    config = {}
    pop_size = getattr(args, 'pop_size', None)
    generations = getattr(args, 'generations', None)
    if pop_size is not None:
        config["population_size"] = pop_size
    if generations is not None:
        config["generations"] = generations

    print(f"\n{'='*80}")
    print(f" Species Evolution — All Species (Custom Parameters)")
    print(f"{'='*80}")

    for species_id, cfg in SPECIES_REGISTRY.items():
        actual_pop = config.get("population_size", cfg.evo_pop_size)
        actual_gen = config.get("generations", cfg.evo_generations)
        evals = actual_pop * actual_gen
        print(f"  {cfg.display_name:<8} ({species_id:<24}) pop={actual_pop} gen={actual_gen} evals≈{evals}")

    total_evals = sum(
        config.get("population_size", cfg.evo_pop_size) * config.get("generations", cfg.evo_generations)
        for cfg in SPECIES_REGISTRY.values()
    )
    print(f"  Total evaluations ≈ {total_evals}")
    print(f"{'─'*80}")

    results = SpeciesEvolution.run_all(config)

    print(f"\n{'='*80}")
    print(f" Species Evolution Summary")
    print(f"{'='*80}")
    print(f"  {'物种':<8} {'ID':<24} {'Fitness':>8} {'Gen':>8} {'Early':>6}")
    print(f"  {'─'*8} {'─'*24} {'─'*8} {'─'*8} {'─'*6}")
    for r in results:
        if "error" in r:
            print(f"  {r['display_name']:<8} {r['species_id']:<24} ERROR: {r['error']}")
        else:
            early = "✓" if r.get("early_stopped") else ""
            print(f"  {r['display_name']:<8} {r['species_id']:<24} {r['best_fitness']:>8.4f} "
                  f"{r['n_generations']:>3}/{r['max_generations']:<3} {early:>6}")
    print(f"{'='*80}")
    return True


def _cmd_species_run_core(args):
    """运行核心层物种进化（6个Core物种）"""
    from trainer.ecology.species.species_config import get_core_species
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    config = {}
    pop_size = getattr(args, 'pop_size', None)
    generations = getattr(args, 'generations', None)
    if pop_size is not None:
        config["population_size"] = pop_size
    if generations is not None:
        config["generations"] = generations

    core = get_core_species()
    print(f"\n{'='*80}")
    print(f" Core Species Evolution — Survival Layer")
    print(f"{'='*80}")
    for sid, cfg in core.items():
        actual_pop = config.get("population_size", cfg.evo_pop_size)
        actual_gen = config.get("generations", cfg.evo_generations)
        print(f"  {cfg.display_name:<8} ({sid:<24}) pop={actual_pop} gen={actual_gen}")
    print(f"{'─'*80}")

    results = []
    for sid in core:
        result = SpeciesEvolution.run(sid, config)
        results.append(result)

    print(f"\n{'='*80}")
    print(f" Core Species Summary")
    print(f"{'='*80}")
    print(f"  {'物种':<8} {'ID':<24} {'Fitness':>8} {'Gen':>8} {'Early':>6}")
    print(f"  {'─'*8} {'─'*24} {'─'*8} {'─'*8} {'─'*6}")
    for r in results:
        if "error" in r:
            print(f"  {r['display_name']:<8} {r['species_id']:<24} ERROR: {r['error']}")
        else:
            early = "✓" if r.get("early_stopped") else ""
            print(f"  {r['display_name']:<8} {r['species_id']:<24} {r['best_fitness']:>8.4f} "
                  f"{r['n_generations']:>3}/{r['max_generations']:<3} {early:>6}")
    print(f"{'='*80}")
    return True


def _cmd_species_run_hunters(args):
    """运行猎手层物种进化（5个Hunter物种）"""
    from trainer.ecology.species.species_config import get_hunter_species
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    config = {}
    pop_size = getattr(args, 'pop_size', None)
    generations = getattr(args, 'generations', None)
    if pop_size is not None:
        config["population_size"] = pop_size
    if generations is not None:
        config["generations"] = generations

    hunters = get_hunter_species()
    print(f"\n{'='*80}")
    print(f" Hunter Species Evolution — Offensive Layer")
    print(f"{'='*80}")
    for sid, cfg in hunters.items():
        actual_pop = config.get("population_size", cfg.evo_pop_size)
        actual_gen = config.get("generations", cfg.evo_generations)
        print(f"  {cfg.display_name:<8} ({sid:<24}) pop={actual_pop} gen={actual_gen} max_age={cfg.max_age_days}d")
    print(f"{'─'*80}")

    results = []
    for sid in hunters:
        result = SpeciesEvolution.run(sid, config)
        results.append(result)

    print(f"\n{'='*80}")
    print(f" Hunter Species Summary")
    print(f"{'='*80}")
    print(f"  {'物种':<8} {'ID':<24} {'Fitness':>8} {'Gen':>8} {'Early':>6} {'Upside':>8}")
    print(f"  {'─'*8} {'─'*24} {'─'*8} {'─'*8} {'─'*6} {'─'*8}")
    for r in results:
        if "error" in r:
            print(f"  {r['display_name']:<8} {r['species_id']:<24} ERROR: {r['error']}")
        else:
            early = "✓" if r.get("early_stopped") else ""
            upside = r.get("upside_capture", 0.0)
            print(f"  {r['display_name']:<8} {r['species_id']:<24} {r['best_fitness']:>8.4f} "
                  f"{r['n_generations']:>3}/{r['max_generations']:<3} {early:>6} {upside:>8.4f}")
    print(f"{'='*80}")
    return True


def _cmd_species_daily(args):
    """日常快速进化 — 使用daily参数（小种群、少代数、快速适应）"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    config = {}
    pop_size = getattr(args, 'pop_size', None)
    generations = getattr(args, 'generations', None)
    if pop_size is not None:
        config["population_size"] = pop_size
    if generations is not None:
        config["generations"] = generations

    print(f"\n{'='*80}")
    print(f" Species Daily Evolution — Quick Adaptation Mode")
    print(f"{'='*80}")

    for species_id, cfg in SPECIES_REGISTRY.items():
        actual_pop = config.get("population_size", cfg.daily_pop_size)
        actual_gen = config.get("generations", cfg.daily_generations)
        print(f"  {cfg.display_name:<8} ({species_id:<24}) pop={actual_pop} gen={actual_gen}")

    print(f"{'─'*80}")

    results = SpeciesEvolution.run_daily(config)

    print(f"\n{'='*80}")
    print(f" Daily Evolution Summary")
    print(f"{'='*80}")
    print(f"  {'物种':<8} {'ID':<24} {'Fitness':>8} {'Gen':>6} {'Early':>6}")
    print(f"  {'─'*8} {'─'*24} {'─'*8} {'─'*6} {'─'*6}")
    for r in results:
        if "error" in r:
            print(f"  {r['display_name']:<8} {r['species_id']:<24} ERROR: {r['error']}")
        else:
            early = "✓" if r.get("early_stopped") else ""
            print(f"  {r['display_name']:<8} {r['species_id']:<24} {r['best_fitness']:>8.4f} "
                  f"{r['n_generations']:>3}/{r['max_generations']:<3} {early:>6}")
    print(f"{'='*80}")
    return True


def _cmd_species_top20(args):
    """物种选股Top20 — 基于Civilization Router + 反共识合并"""
    import polars as pl
    from datetime import date as date_type
    from trainer.ecology.species.species_archive import SpeciesArchive
    from trainer.ecology.species.regime_router import RegimeRouter, CivilizationRouter
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
    from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
    from trainer.ecology.stress.regime_map import RegimeMap
    from engines.universe.symbol_name_map import SymbolNameMap

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    if date_str is None:
        from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
        cs_df = EvaluationPipeline._load_cs_data()
        drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
        if drop_cols:
            cs_df = cs_df.drop(drop_cols)
        dates = sorted(cs_df["date"].unique().to_list())
        if not dates:
            print("  ✗ 无CS数据")
            return False
        date_str = str(dates[-1])

    y, m, d = date_str.split("-")
    target_date = date_type(int(y), int(m), int(d))

    champions = SpeciesArchive.load_all_champions()
    if not champions:
        print("\n  ✗ 暂无物种冠军数据，请先运行 species run-all")
        return False

    regime_map = RegimeMap.load()
    current_regime = regime_map.get(date_str, "sideways") if regime_map else "sideways"

    cs_path = PathGuard.get_cs_path("daily", year=int(y), month=int(m))
    day_cs = pl.DataFrame()
    if cs_path.exists():
        parquet_file = cs_path / "data.parquet"
        if parquet_file.exists():
            try:
                month_cs = pl.read_parquet(str(parquet_file))
                drop_cols = [c for c in ["year", "month"] if c in month_cs.columns]
                if drop_cols:
                    month_cs = month_cs.drop(drop_cols)
                day_cs = month_cs.filter(pl.col("date") == target_date)
            except Exception:
                pass

    if day_cs.is_empty():
        print(f"  ✗ 暂无 {date_str} 的CS数据")
        return False

    risk_assessment = RiskAppetiteEngine.assess(day_cs, date_str, current_regime)
    risk_appetite = risk_assessment["risk_appetite"]
    risk_confidence = risk_assessment["confidence"]
    civ_alloc = risk_assessment["civilization_allocation"]

    species_weights = CivilizationRouter.route(
        current_regime=current_regime,
        cs_df=day_cs,
        risk_appetite=risk_appetite,
        risk_confidence=risk_confidence,
    )

    core_stocks = {}
    hunter_stocks = {}
    species_top_stocks = {}
    vol_col = "vol" if "vol" in day_cs.columns else None

    for species_id, alloc_weight in species_weights.items():
        if species_id not in champions:
            continue
        genome = champions[species_id]
        factor_weights = PortfolioReplay._build_factor_weights(genome, day_cs.columns)
        if not factor_weights:
            continue
        scored_cs = PortfolioReplay._apply_alpha_score(day_cs, factor_weights, genome.cs_genome.rank_method)
        if vol_col:
            scored_cs = PortfolioReplay._filter_liquidity(scored_cs, vol_col)

        score_min = scored_cs["alpha_score"].min()
        score_max = scored_cs["alpha_score"].max()
        score_range = score_max - score_min
        if score_range > 1e-8:
            scored_cs = scored_cs.with_columns(
                ((pl.col("alpha_score") - score_min) / score_range).alias("norm_score")
            )
        else:
            scored_cs = scored_cs.with_columns(
                pl.lit(0.5).alias("norm_score")
            )

        topk = genome.portfolio_genome.topk
        scored_cs = scored_cs.with_columns(
            pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
        )
        top_stocks = scored_cs.filter(pl.col("rank") <= topk)
        species_top_stocks[species_id] = []
        species_layer = SPECIES_REGISTRY[species_id].layer if species_id in SPECIES_REGISTRY else "core"

        for row in top_stocks.iter_rows(named=True):
            sym = row["symbol"]
            norm_score = float(row.get("norm_score", 0.5) or 0.5)
            if species_layer == "hunter":
                if sym not in hunter_stocks:
                    hunter_stocks[sym] = 0.0
                hunter_stocks[sym] += norm_score * alloc_weight
            else:
                if sym not in core_stocks:
                    core_stocks[sym] = 0.0
                core_stocks[sym] += norm_score * alloc_weight
            species_top_stocks[species_id].append(sym)

    from trainer.ecology.species.meta_allocation import MetaAllocation
    all_stocks = MetaAllocation._anti_consensus_merge(core_stocks, hunter_stocks)

    if not all_stocks:
        print("  ✗ 物种选股结果为空")
        return False

    sorted_stocks = sorted(all_stocks.items(), key=lambda x: -x[1])
    top_n = min(n, len(sorted_stocks))

    name_map_obj = SymbolNameMap()
    name_map_obj.load()

    regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
    appetite_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}

    print(f"\n{'='*80}")
    print(f" Species Top20 — {date_str}")
    print(f"{'='*80}")
    print(f"  Regime: {regime_name_map.get(current_regime, current_regime)}  |  "
          f"Risk Appetite: {appetite_name_map.get(risk_appetite, risk_appetite)} "
          f"(confidence={risk_confidence:.0%})")
    print(f"  文明分配: Core={civ_alloc['core_weight']:.0%} Hunter={civ_alloc['hunter_weight']:.0%}")
    print(f"  激活物种: {', '.join(f'{SPECIES_REGISTRY[sid].display_name}({w:.0%})' for sid, w in species_weights.items() if sid in champions)}")
    print(f"{'─'*80}")
    print(f"  {'#':>3} {'代码':<8} {'名称':<8} {'评分':>8} {'贡献物种'}")
    print(f"  {'─'*3} {'─'*8} {'─'*8} {'─'*8} {'─'*30}")

    rows = []
    for rank_idx, (sym, score) in enumerate(sorted_stocks[:top_n], 1):
        name = name_map_obj.get_name(sym) or ""
        contributing = []
        for sid, stocks in species_top_stocks.items():
            if sym in stocks:
                cfg = SPECIES_REGISTRY.get(sid)
                contributing.append(cfg.display_name if cfg else sid)
        contrib_str = ",".join(contributing)
        print(f"  {rank_idx:>3} {sym:<8} {name:<8} {score:>8.4f} {contrib_str}")
        rows.append({
            "rank": rank_idx,
            "symbol": sym,
            "name": name,
            "score": round(score, 4),
            "species": contrib_str,
        })

    save_path = PathGuard.get_project_root() / "storage" / "alpha_species" / "top20"
    PathGuard.ensure_dir(save_path)
    out_df = pl.DataFrame(rows)
    out_file = save_path / f"{date_str}.parquet"
    PathGuard.write_parquet(out_df, out_file)
    print(f"\n  ✓ 已保存到 {out_file}")
    print(f"{'='*80}")
    return True


def _cmd_species_replay(args):
    """历史日期物种选股Replay — 对指定日期范围逐日生成物种Top20"""
    import polars as pl
    from datetime import date as date_type
    from trainer.ecology.species.species_archive import SpeciesArchive
    from trainer.ecology.species.regime_router import RegimeRouter
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
    from trainer.ecology.stress.regime_map import RegimeMap
    from engines.universe.symbol_name_map import SymbolNameMap

    start_date_str = getattr(args, 'start_date', None)
    end_date_str = getattr(args, 'end_date', None)
    n = getattr(args, 'n', 20)
    do_save = getattr(args, 'save', False)

    champions = SpeciesArchive.load_all_champions()
    if not champions:
        print("\n  ✗ 暂无物种冠军数据，请先运行 species run-all")
        return False

    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
    cs_df = EvaluationPipeline._load_cs_data()
    drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
    if drop_cols:
        cs_df = cs_df.drop(drop_cols)

    all_dates = sorted(cs_df["date"].unique().to_list())
    if not all_dates:
        print("  ✗ 无CS数据")
        return False

    if start_date_str:
        start_date = date_type(*[int(x) for x in start_date_str.split("-")])
    else:
        start_date = all_dates[0]

    if end_date_str:
        end_date = date_type(*[int(x) for x in end_date_str.split("-")])
    else:
        end_date = all_dates[-1]

    filtered_dates = [d for d in all_dates if start_date <= d <= end_date]
    if not filtered_dates:
        print(f"  ✗ 日期范围 {start_date} ~ {end_date} 内无CS数据")
        return False

    regime_map = RegimeMap.load()
    name_map_obj = SymbolNameMap()
    name_map_obj.load()

    regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}

    print(f"\n{'='*80}")
    print(f" Species Replay — {start_date} ~ {end_date}")
    print(f"{'='*80}")
    print(f"  日期数: {len(filtered_dates)}")
    print(f"  激活物种: {len(champions)}")
    print(f"{'─'*80}")

    save_path = PathGuard.get_project_root() / "storage" / "alpha_species" / "top20"
    if do_save:
        PathGuard.ensure_dir(save_path)

    all_results = []
    total = len(filtered_dates)

    for i, target_date in enumerate(filtered_dates):
        date_str = str(target_date)
        day_cs = cs_df.filter(pl.col("date") == target_date)
        if day_cs.is_empty():
            continue

        current_regime = regime_map.get(date_str, "sideways") if regime_map else "sideways"
        species_weights = RegimeRouter.route(
            current_regime=current_regime,
            regime_map=regime_map,
            date_str=date_str,
        )

        all_stocks = {}
        species_top_stocks = {}
        vol_col = "vol" if "vol" in day_cs.columns else None

        for species_id, alloc_weight in species_weights.items():
            if species_id not in champions:
                continue
            genome = champions[species_id]
            factor_weights = PortfolioReplay._build_factor_weights(genome, day_cs.columns)
            if not factor_weights:
                continue
            scored_cs = PortfolioReplay._apply_alpha_score(day_cs, factor_weights, genome.cs_genome.rank_method)
            if vol_col:
                scored_cs = PortfolioReplay._filter_liquidity(scored_cs, vol_col)

            score_min = scored_cs["alpha_score"].min()
            score_max = scored_cs["alpha_score"].max()
            score_range = score_max - score_min
            if score_range > 1e-8:
                scored_cs = scored_cs.with_columns(
                    ((pl.col("alpha_score") - score_min) / score_range).alias("norm_score")
                )
            else:
                scored_cs = scored_cs.with_columns(
                    pl.lit(0.5).alias("norm_score")
                )

            topk = genome.portfolio_genome.topk
            scored_cs = scored_cs.with_columns(
                pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
            )
            top_stocks = scored_cs.filter(pl.col("rank") <= topk)
            species_top_stocks[species_id] = set()
            for row in top_stocks.iter_rows(named=True):
                sym = row["symbol"]
                norm_score = float(row.get("norm_score", 0.5) or 0.5)
                if sym not in all_stocks:
                    all_stocks[sym] = 0.0
                all_stocks[sym] += norm_score * alloc_weight
                species_top_stocks[species_id].add(sym)

        sorted_stocks = sorted(all_stocks.items(), key=lambda x: -x[1])
        top_n = min(n, len(sorted_stocks))

        rows = []
        for rank_idx, (sym, score) in enumerate(sorted_stocks[:top_n], 1):
            name = name_map_obj.get_name(sym) or ""
            contributing = []
            for sid, stocks in species_top_stocks.items():
                if sym in stocks:
                    cfg = SPECIES_REGISTRY.get(sid)
                    contributing.append(cfg.display_name if cfg else sid)
            rows.append({
                "rank": rank_idx,
                "symbol": sym,
                "name": name,
                "score": round(score, 4),
                "species": ",".join(contributing),
            })

        regime_name = regime_name_map.get(current_regime, current_regime)
        top1 = rows[0] if rows else {}
        print(f"  [{i+1}/{total}] {date_str} | {regime_name} | Top1: {top1.get('symbol', '-')} {top1.get('name', '')} | {len(rows)}只")

        if do_save:
            out_df = pl.DataFrame(rows)
            out_file = save_path / f"{date_str}.parquet"
            PathGuard.write_parquet(out_df, out_file)

        all_results.append({
            "date": date_str,
            "regime": current_regime,
            "n_stocks": len(rows),
            "top1_symbol": top1.get("symbol", ""),
            "top1_name": top1.get("name", ""),
        })

    print(f"\n{'='*80}")
    print(f" Species Replay Summary")
    print(f"{'='*80}")
    print(f"  处理日期: {len(all_results)}/{total}")

    regime_counts = {}
    for r in all_results:
        regime_counts[r["regime"]] = regime_counts.get(r["regime"], 0) + 1
    print(f"  Regime分布: {', '.join(f'{regime_name_map.get(k, k)}:{v}天' for k, v in regime_counts.items())}")

    if do_save:
        print(f"  ✓ Top20已保存到 {save_path}/")
    else:
        print(f"  提示: 使用 --save 参数保存每日Top20到文件")

    print(f"{'='*80}")
    return True


def _cmd_species_status(species_id=None):
    """查看物种状态"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.species_archive import SpeciesArchive

    statuses = SpeciesArchive.get_species_status()
    if species_id:
        statuses = [s for s in statuses if s["species_id"] == species_id]

    print(f"\n{'='*80}")
    print(f" Species Status")
    print(f"{'='*80}")

    for s in statuses:
        print(f"\n  [{s['display_name']}] {s['species_id']}")
        print(f"  {s['description']}")
        print(f"  Champion: {'✓ ' + s['champion_id'] if s['has_champion'] else '✗ None'}")
        if s["has_champion"]:
            print(f"  Fitness: {s['champion_fitness']:.4f}")
        print(f"  Challengers: {s['n_challengers']}")
        print(f"  Regime: {', '.join(f'{k}→{v:.1f}' for k, v in s['regime_affinity'].items())}")
        if s["last_updated"]:
            print(f"  Last updated: {s['last_updated']}")

    print(f"\n{'='*80}")
    return True


def _cmd_species_champion(species_id=None):
    """查看物种冠军"""
    from trainer.ecology.species.species_config import SPECIES_REGISTRY
    from trainer.ecology.species.species_archive import SpeciesArchive

    if not species_id:
        species_id = "trend_follower"

    champion = SpeciesArchive.load_champion(species_id)
    if champion is None:
        print(f"\n  No champion for species [{species_id}]. Run 'species run --species-id {species_id}' first.")
        return False

    cfg = SPECIES_REGISTRY[species_id]
    enabled = [n for n, g in champion.factor_genome.factors.items() if g.enabled]

    print(f"\n{'='*80}")
    print(f" Species Champion: {cfg.display_name} ({species_id})")
    print(f"{'='*80}")
    print(f"  Genome ID: {champion.genome_id}")
    print(f"  Fitness:   {champion.fitness_score:.4f}")
    print(f"  Created:   {champion.created_at}")
    print(f"  Factors ({len(enabled)}): {', '.join(enabled)}")
    print(f"  Portfolio: topk={champion.portfolio_genome.topk} "
          f"rebalance={champion.portfolio_genome.rebalance_days}d "
          f"mode={champion.portfolio_genome.rebalance_mode} "
          f"concentration={champion.portfolio_genome.concentration_mode}")
    print(f"  CS: rank={champion.cs_genome.rank_method} "
          f"combine={champion.cs_genome.combine_method}")

    if champion.fitness_details:
        print(f"  Details:")
        for k, v in champion.fitness_details.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")

    print(f"{'='*80}")
    return True


def _cmd_species_promote(species_id=None):
    """晋升物种冠军"""
    from trainer.ecology.species.species_archive import SpeciesArchive

    if not species_id:
        print("  Please specify --species-id")
        return False

    success = SpeciesArchive.promote_champion(species_id)
    if success:
        print(f"  ✓ Species [{species_id}] champion promoted")
    else:
        print(f"  ✗ Failed to promote species [{species_id}] champion")
    return success


def _cmd_species_meta_replay():
    """多物种组合回测"""
    from trainer.ecology.species.meta_allocation import MetaAllocation
    from trainer.ecology.species.species_archive import SpeciesArchive
    from trainer.ecology.stress.regime_map import RegimeMap
    from trainer.ecology.stress.longterm_label import build_longterm_label
    from trainer.loader import load_cs

    champions = SpeciesArchive.load_all_champions()
    if not champions:
        print("\n  No species champions available. Run 'species run' first.")
        return False

    print(f"\n{'='*80}")
    print(f" Meta Allocation Replay — Multi-Species Portfolio")
    print(f"{'='*80}")
    print(f"  Active species: {len(champions)}")
    for sid, genome in champions.items():
        enabled = [n for n, g in genome.factor_genome.factors.items() if g.enabled]
        print(f"    {sid}: fitness={genome.fitness_score:.4f} factors={len(enabled)}")

    print(f"\n  Loading CS data...")
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
    cs_df = EvaluationPipeline._load_cs_data()
    drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
    if drop_cols:
        cs_df = cs_df.drop(drop_cols)

    print(f"  Loading label data...")
    from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
    label_df = EvaluationPipeline._load_label_data()

    print(f"  Building regime map...")
    regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)

    print(f"  Running multi-species replay...")
    result = MetaAllocation.multi_species_replay(cs_df, label_df, regime_map)

    print(f"\n{'='*80}")
    print(f" Meta Allocation Results")
    print(f"{'='*80}")
    print(f"  Sharpe:          {result['sharpe']:.2f}")
    print(f"  IC:              {result['mean_ic']:.4f}")
    print(f"  Annual Return:   {result['annual_return']:.2%}")
    print(f"  Max Drawdown:    {result['max_drawdown']:.4f}")
    print(f"  N Days:          {result['n_days']}")
    print(f"  Active Species:  {result['n_species_active']}")

    if result["sharpe"] > 2:
        print(f"\n  ✓ 多物种组合跨时代存活！")
    elif result["sharpe"] > 0:
        print(f"\n  ⚠ 多物种组合弱存活，仍需优化。")
    else:
        print(f"\n  ✗ 多物种组合仍然亏损，需要更多物种进化。")

    print(f"{'='*80}")
    return True


def _cmd_species_router():
    """查看Regime路由表"""
    from trainer.ecology.species.regime_router import RegimeRouter
    from trainer.ecology.species.species_archive import SpeciesArchive
    from trainer.ecology.stress.regime_map import RegimeMap

    print(f"\n{'='*80}")
    print(f" Regime Router — 物种激活路由表")
    print(f"{'='*80}")

    summary = RegimeRouter.get_regime_summary()

    regime_map = RegimeMap.load()
    regime_counts = {}
    if regime_map:
        for r in regime_map.values():
            regime_counts[r] = regime_counts.get(r, 0) + 1

    for regime, info in summary.items():
        n_days = regime_counts.get(regime, 0)
        print(f"\n  {regime.upper()} ({n_days} days)")
        for sp in info["active_species"]:
            print(f"    {sp['display_name']:<8} ({sp['species_id']:<24}) weight={sp['weight']:.1%}")

    champions = SpeciesArchive.load_all_champions()
    print(f"\n{'─'*80}")
    print(f"  Available champions: {len(champions)}/{len(summary)}")
    for sid, genome in champions.items():
        from trainer.ecology.species.species_config import SPECIES_REGISTRY
        cfg = SPECIES_REGISTRY[sid]
        print(f"    {cfg.display_name:<8} ({sid:<24}) fitness={genome.fitness_score:.4f}")

    print(f"{'='*80}")
    return True


def _cmd_species_lifecycle():
    """生命周期检查 - 灭绝/衰老/存活"""
    from trainer.ecology.species.species_archive import SpeciesArchive
    from trainer.ecology.species.species_config import SPECIES_REGISTRY

    print(f"\n{'='*80}")
    print(f" Species Lifecycle Check — 生态生命周期")
    print(f"{'='*80}")

    results = SpeciesArchive.lifecycle_check()

    print(f"  {'物种':<8} {'ID':<24} {'状态':>8} {'说明':<30}")
    print(f"  {'─'*8} {'─'*24} {'─'*8} {'─'*30}")

    n_alive = 0
    n_extinct = 0
    n_aged = 0
    n_empty = 0

    for species_id, status in results.items():
        cfg = SPECIES_REGISTRY[species_id]
        if status == "alive":
            desc = "健康存活"
            n_alive += 1
        elif status == "extinct":
            desc = f"已灭绝 (sharpe < {cfg.extinction_sharpe})"
            n_extinct += 1
        elif status == "aged":
            age_days = SpeciesArchive.get_champion_age_days(species_id)
            desc = f"衰老 ({age_days}d/{cfg.max_age_days}d)"
            n_aged += 1
        else:
            desc = "无冠军"
            n_empty += 1

        status_icon = {"alive": "✓", "extinct": "✗", "aged": "⚠", "empty": "○"}[status]
        print(f"  {cfg.display_name:<8} {species_id:<24} {status_icon:>4} {status:<4} {desc:<30}")

    print(f"{'─'*80}")
    print(f"  存活: {n_alive} | 衰老: {n_aged} | 灭绝: {n_extinct} | 空缺: {n_empty}")

    if n_extinct > 0:
        print(f"\n  ⚠ {n_extinct}个物种已灭绝！建议运行 'species run-all' 重新进化。")
    if n_aged > 0:
        print(f"  ⚠ {n_aged}个物种衰老！建议运行 'species run' 更新冠军。")
    if n_alive == len(results):
        print(f"\n  ✓ 所有物种健康存活！Alpha生态文明稳定。")

    print(f"{'='*80}")
    return True


# ================================================================
# Audit Commands
# ================================================================
def cmd_audit_prediction():
    """Prediction audit: prediction std / entropy / top-bottom gap / collapse"""
    store = PredictionStore()
    latest_date = store.get_latest_date()
    if not latest_date:
        print("No predictions available for audit.")
        return False

    diagnostics = store.get_prediction_diagnostics(latest_date)
    if not diagnostics:
        print(f"No diagnostics for {latest_date}")
        return False

    print(f"\n{'='*60}")
    print(f" Prediction Audit — {latest_date}")
    print(f"{'='*60}")
    print(f"  N stocks:         {diagnostics.get('n_stocks', 0)}")
    print(f"  Score mean:       {diagnostics.get('score_mean', 0):.6f}")
    print(f"  Score std:        {diagnostics.get('score_std', 0):.6f}")
    print(f"  Score range:      [{diagnostics.get('score_min', 0):.6f}, {diagnostics.get('score_max', 0):.6f}]")
    print(f"  Score IQR:        {diagnostics.get('score_iqr', 0):.6f}")
    print(f"  Top20 mean:       {diagnostics.get('top20_mean', 0):.6f}")
    print(f"  Bottom20 mean:    {diagnostics.get('bottom20_mean', 0):.6f}")
    print(f"  Top-Bottom gap:   {diagnostics.get('top_bottom_gap', 0):.6f}")
    print(f"  Top20 score std:  {diagnostics.get('top20_score_std', 0):.6f}")
    healthy = diagnostics.get("is_healthy", False)
    if healthy:
        print(f"  Status:           HEALTHY")
    else:
        print(f"  Status:           COLLAPSE WARNING — score_std or top-bottom gap too low!")
    print()
    return True


def cmd_audit_ic():
    """IC audit: IC trend / IR / pos_rate"""
    store = PredictionStore()
    ic_df = store.get_ic_trend(n_days=60)
    if ic_df is None or ic_df.is_empty():
        # Try loading from research cache
        research_path = PathGuard.get_project_root() / "storage" / "research" / "feature_stats.parquet"
        if research_path.exists():
            import polars as pl
            stats = pl.scan_parquet(str(research_path)).collect(streaming=True)
            print(f"\n{'='*60}")
            print(f" IC Audit (from research cache)")
            print(f"{'='*60}")
            print(f"  Total features: {len(stats)}")
            if "ic_mean" in stats.columns:
                sig = stats.filter(pl.col("ic_mean").abs() > 0.03)
                print(f"  Significant (|IC|>0.03): {len(sig)}")
                top = stats.sort("ic_mean", descending=True).head(10)
                print(f"\n  Top 10 features by IC:")
                for row in top.iter_rows(named=True):
                    print(f"    {row.get('feature', '?'):<30} IC={row.get('ic_mean', 0):.4f} IR={row.get('ic_ir', 0):.4f}")
            print()
            return True
        print("No IC data available. Run training first.")
        return False

    print(f"\n{'='*60}")
    print(f" IC Audit (recent {len(ic_df)} days)")
    print(f"{'='*60}")
    print(ic_df)
    print()
    return True


def cmd_audit_drift():
    """Drift audit: feature drift / prediction drift / regime drift"""
    drift_dir = PathGuard.get_project_root() / "storage" / "live_monitor"
    if not drift_dir.exists():
        print("No drift data available. Run production daily first.")
        return False

    import json
    reports = []
    for f in sorted(drift_dir.glob("*_drift.json")):
        try:
            data = json.loads(PathGuard.read_bytes(f).decode("utf-8"))
            reports.append(data)
        except Exception:
            continue

    if not reports:
        print("No drift reports found.")
        return False

    print(f"\n{'='*60}")
    print(f" Drift Audit ({len(reports)} reports)")
    print(f"{'='*60}")
    for r in reports[-5:]:
        print(f"  {r.get('date', '?')}: {r.get('status', 'N/A')}")
    print()
    return True


def cmd_audit_regime():
    """Regime audit: current regime / regime distribution / regime-specific IC"""
    store = PredictionStore()
    latest_date = store.get_latest_date()
    if not latest_date:
        print("No predictions available.")
        return False

    regime = store.get_regime_summary(latest_date)
    if not regime:
        print(f"No regime data for {latest_date}")
        return False

    print(f"\n{'='*60}")
    print(f" Regime Audit — {latest_date}")
    print(f"{'='*60}")
    print(f"  Dominant regime: {regime.get('dominant_regime', 'N/A')}")
    dist = regime.get("regime_distribution", {})
    if dist:
        print(f"  Distribution:")
        for k, v in dist.items():
            print(f"    {k:<20} {v:.1%}")
    print()
    return True


# ================================================================
# Model Lifecycle Commands
# ================================================================
def cmd_model_current():
    """查看当前production model"""
    print(f"\n{'='*60}")
    print(f" Production Models")
    print(f"{'='*60}")

    for model_name in ["daily_model", "hybrid_model"]:
        version = ModelRegistry.get_production_version(model_name)
        if version:
            print(f"\n  {model_name}:")
            print(f"    Version:    {version.get('version', 'N/A')}")
            print(f"    Status:     {version.get('status', 'N/A')}")
            print(f"    Created:    {version.get('created_at', 'N/A')}")
            metrics = version.get("metrics", {})
            if metrics:
                for k, v in metrics.items():
                    print(f"    {k:<12} {v}")
        else:
            print(f"\n  {model_name}: No production version")

    # Also check model files
    for model_name in ["daily_model", "hybrid_model"]:
        model_path = PathGuard.get_model_path("production", f"{model_name}.txt")
        exists = PathGuard.exists(model_path)
        print(f"  {model_name}.txt: {'Exists' if exists else 'Not found'}")

    print()
    return True


def cmd_model_promote(version_str: str):
    """Promote model version to production"""
    # Parse: "daily_v3" or "hybrid_v2"
    parts = version_str.rsplit("_v", 1)
    if len(parts) == 2:
        model_name = parts[0] + "_model"
        version_num = int(parts[1])
    else:
        model_name = version_str
        version_num = None

    success = ModelRegistry.promote_to_production(model_name, version_num)
    if success:
        print(f"Promoted {model_name} v{version_num} to production")
    else:
        print(f"Failed to promote {version_str}")
    return success


def cmd_model_rollback():
    """Rollback to previous production model"""
    for model_name in ["daily_model", "hybrid_model"]:
        history = ModelRegistry.get_version_history(model_name)
        if history and len(history) > 1:
            prev_version = history[-2].get("version", 1)
            ModelRegistry.promote_to_production(model_name, prev_version)
            print(f"Rolled back {model_name} to v{prev_version}")
    return True


def cmd_model_retire(version_str: str):
    """Retire a model version"""
    parts = version_str.rsplit("_v", 1)
    if len(parts) == 2:
        model_name = parts[0] + "_model"
        version_num = int(parts[1])
    else:
        print(f"Invalid version format: {version_str}. Use 'daily_v1', 'hybrid_v2', etc.")
        return False

    # Mark as retired in version history
    history_path = PathGuard.get_project_root() / "storage" / "models" / "registry" / f"{model_name}_history.json"
    if history_path.exists():
        import json
        data = json.loads(PathGuard.read_bytes(history_path).decode("utf-8"))
        for v in data:
            if v.get("version") == version_num:
                v["status"] = "retired"
        PathGuard.write_bytes(history_path, json.dumps(data, indent=2).encode("utf-8"))
        print(f"Retired {model_name} v{version_num}")
        return True
    print(f"Version history not found for {model_name}")
    return False


# ================================================================
# Web Command
# ================================================================
def cmd_web(port: int = 50168, mode: str = "streamlit"):
    """启动Web服务

    mode: 'streamlit' 启动Streamlit Dashboard, 'fastapi' 启动FastAPI服务
    """
    import subprocess
    project_root = Path(__file__).parent

    if mode == "fastapi":
        web_server = project_root / "web" / "server.py"
        if not web_server.exists():
            print(f"Web server not found at {web_server}")
            return False
        print(f"Starting TrainHub FastAPI Server on port {port}...")
        print(f"Access: http://localhost:{port}")
        subprocess.run([sys.executable, str(web_server)], cwd=str(project_root))
    else:
        # Streamlit Dashboard
        dashboard_dir = project_root / "web" / "dashboard"
        if not dashboard_dir.exists():
            print(f"Dashboard directory not found at {dashboard_dir}")
            return False
        print(f"Starting ACOS 2.1 Civilization Dashboard on port {port}...")
        print(f"Access: http://localhost:{port}")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_dir / "Home.py"),
            "--server.port", str(port),
            "--server.address", "0.0.0.0",
            f"--server.headless=true",
        ], cwd=str(project_root))
    return True


def _cmd_civilization_v2_event(args):
    """ACOS 2.1-5: Single Event Engine"""
    from trainer.genome.single_event_engine import SingleEventEngine

    sub = getattr(args, 'sub', 'build')
    if sub == "build":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Single Event Build")
        print(f"{'='*60}")
        events_df = SingleEventEngine.compute_events_incremental()
        if events_df is not None and not events_df.is_empty():
            SingleEventEngine.save_events(events_df)
            n = len(events_df)
            n_factors = events_df["factor_id"].n_unique()
            print(f"  ✓ 构建完成: {n:,} 事件, {n_factors} 因子")
        else:
            print("  ✗ 无新事件需要构建")
        return True
    elif sub == "stats":
        stats = SingleEventEngine.stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Single Event Stats")
        print(f"{'='*60}")
        print(f"  总事件数: {stats.get('total_events', 0):,}")
        print(f"  因子数: {stats.get('n_factors', 0)}")
        print(f"  日期范围: {stats.get('date_range', ('N/A', 'N/A'))[0]} ~ {stats.get('date_range', ('N/A', 'N/A'))[1]}")
        if stats.get('by_factor'):
            print(f"\n  {'因子':<10} {'事件数':>10} {'状态数':>8}")
            print(f"  {'─'*10} {'─'*10} {'─'*8}")
            for fid, info in sorted(stats['by_factor'].items()):
                print(f"  {fid:<10} {info.get('count', 0):>10,} {info.get('n_states', 0):>8}")
        return True


def _cmd_civilization_v2_combo(args):
    """ACOS 2.1-5: Combo Event Engine"""
    from trainer.genome.combo_event_engine import ComboEventEngine

    sub = getattr(args, 'sub', 'discover')
    if sub == "discover":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Combo Event Discovery")
        print(f"{'='*60}")
        registry_df = ComboEventEngine().discover()
        if registry_df is not None and not registry_df.is_empty():
            ComboEventEngine().save_registry(registry_df)
            n_pairs = len(registry_df.filter(pl.col("n_events") == 2))
            n_triples = len(registry_df.filter(pl.col("n_events") == 3))
            print(f"  ✓ 发现完成: {len(registry_df)} Combo Events")
            print(f"    Pairs: {n_pairs}, Triples: {n_triples}")
        else:
            print("  ✗ 未发现Combo Events")
        return True
    elif sub == "stats":
        stats = ComboEventEngine().stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Combo Event Stats")
        print(f"{'='*60}")
        print(f"  总Combo Events: {stats.get('total', 0)}")
        print(f"  Pairs: {stats.get('n_pairs', 0)}, Triples: {stats.get('n_triples', 0)}")
        print(f"  平均IC: {stats.get('avg_ic', 0):.4f}")
        print(f"  平均Fitness: {stats.get('avg_fitness', 0):.4f}")
        return True


def _cmd_civilization_v2_critical(args):
    """ACOS 2.1: Critical Event Engine (Layer 3)"""
    from trainer.genome.critical_event_engine import CriticalEventEngine

    sub = getattr(args, 'sub', 'build')
    if sub == "build":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1: Critical Event Build (Layer 3)")
        print(f"{'='*60}")
        CriticalEventEngine.compute_events_incremental()
        stats = CriticalEventEngine.stats()
        print(f"  ✓ 构建完成: {stats.get('total_records', 0):,} 临界事件")
        if stats.get('event_types'):
            for etype, count in stats['event_types'].items():
                print(f"    {etype}: {count:,}")
        return True
    elif sub == "stats":
        stats = CriticalEventEngine.stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1: Critical Event Stats (Layer 3)")
        print(f"{'='*60}")
        print(f"  总临界事件: {stats.get('total_records', 0):,}")
        print(f"  分区数: {stats.get('partition_count', 0)}")
        if stats.get('event_types'):
            for etype, count in stats['event_types'].items():
                print(f"  {etype}: {count:,}")
        return True


def _cmd_civilization_v2_propagation(args):
    """ACOS 2.1: Propagation Event Engine (Layer 4)"""
    from trainer.genome.propagation_event_engine import PropagationEventEngine

    sub = getattr(args, 'sub', 'build')
    if sub == "build":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1: Propagation Event Build (Layer 4)")
        print(f"{'='*60}")
        PropagationEventEngine.compute_events_incremental()
        stats = PropagationEventEngine.stats()
        print(f"  ✓ 构建完成: {stats.get('total_records', 0):,} 传播事件")
        if stats.get('event_names'):
            for ename, count in stats['event_names'].items():
                print(f"    {ename}: {count:,}")
        return True
    elif sub == "stats":
        stats = PropagationEventEngine.stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1: Propagation Event Stats (Layer 4)")
        print(f"{'='*60}")
        print(f"  总传播事件: {stats.get('total_records', 0):,}")
        print(f"  分区数: {stats.get('partition_count', 0)}")
        if stats.get('event_names'):
            for ename, count in stats['event_names'].items():
                print(f"  {ename}: {count:,}")
        return True


def _cmd_civilization_v2_slice(args):
    """ACOS 2.1-6: Reality Slice Engine"""
    from trainer.reality.reality_slice_engine import RealitySliceEngine

    sub = getattr(args, 'sub', 'build')
    if sub == "build":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Reality Slice Build")
        print(f"{'='*60}")
        library_df = RealitySliceEngine.build_reality_library()
        if library_df is not None and not library_df.is_empty():
            RealitySliceEngine.save_library(library_df)
            print(f"  ✓ 构建完成: {len(library_df)} 天的Reality切片")
            regime_counts = library_df.group_by("regime").len().sort("len", descending=True)
            for row in regime_counts.iter_rows(named=True):
                print(f"    {row['regime']}: {row['len']} 天")
        else:
            print("  ✗ 构建失败")
        return True
    elif sub == "query":
        date_str = getattr(args, 'date', None)
        if not date_str:
            print("  ✗ 需要指定日期: --date YYYY-MM-DD")
            return False
        slice_info = RealitySliceEngine.get_slice(date_str)
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Reality Slice — {date_str}")
        print(f"{'='*60}")
        print(f"  Regime: {slice_info.get('regime', 'N/A')}")
        print(f"  Theme:  {slice_info.get('theme', 'N/A')}")
        print(f"  Style:  {slice_info.get('style', 'N/A')}")
        print(f"  Special: {slice_info.get('special_flags', '')}")
        return True


def _cmd_civilization_v2_genome(args):
    """ACOS 2.1-5: Genome Engine"""
    from trainer.genome.genome_builder import GenomeBuilder
    from trainer.genome.genome_evaluator import GenomeEvaluator
    from trainer.genome.genome_mutator import GenomeMutator
    from trainer.genome.genome_registry import GenomeRegistry

    sub = getattr(args, 'sub', 'build')
    if sub == "build":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Genome Pool Build")
        print(f"{'='*60}")
        genome_df = GenomeBuilder().build()
        if genome_df is not None and not genome_df.is_empty():
            print(f"  ✓ 构建完成: {len(genome_df)} Genomes")
        else:
            print("  ✗ 构建失败")
        return True
    elif sub == "evaluate":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Genome Dual-Objective Evaluation")
        print(f"{'='*60}")
        result_df = GenomeEvaluator().evaluate_incremental()
        if result_df is not None and not result_df.is_empty():
            print(f"  ✓ 评估完成: {len(result_df)} Genomes")
            avg_sv = result_df["survival_score"].mean()
            avg_pv = result_df["performance_score"].mean()
            print(f"    平均SV: {avg_sv:.4f}, 平均PV: {avg_pv:.4f}")
        else:
            print("  ✗ 无Genome需要评估")
        return True
    elif sub == "mutate":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Genome Mutation")
        print(f"{'='*60}")
        registry_df = GenomeRegistry.load()
        if registry_df.is_empty():
            print("  ✗ 无Genome Pool")
            return False
        active = registry_df.filter(pl.col("status") == "active")
        genome_ids = active["genome_id"].to_list()
        new_ids = GenomeMutator().mutate_batch(genome_ids)
        print(f"  ✓ 变异完成: {len(new_ids)} 新Genome")
        return True
    elif sub == "stats":
        stats = GenomeRegistry.stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-5: Genome Stats")
        print(f"{'='*60}")
        print(f"  总Genome: {stats.get('total', 0)}")
        print(f"  Active: {stats.get('active', 0)}")
        print(f"  平均Fitness: {stats.get('avg_fitness', 0):.4f}")
        print(f"  平均SV: {stats.get('avg_survival', 0):.4f}")
        print(f"  平均PV: {stats.get('avg_performance', 0):.4f}")
        by_type = stats.get('by_type', {})
        if by_type:
            print(f"\n  {'类型':<15} {'数量':>8}")
            print(f"  {'─'*15} {'─'*8}")
            for t, c in sorted(by_type.items()):
                print(f"  {t:<15} {c:>8}")
        return True


def _cmd_civilization_v2_embryo(args):
    """ACOS 2.1-6: Embryo Engine"""
    from trainer.embryo.embryo_generator import EmbryoGenerator
    from trainer.embryo.embryo_evaluator import EmbryoEvaluator
    from trainer.embryo.embryo_mutator import EmbryoMutator

    sub = getattr(args, 'sub', 'generate')
    n = getattr(args, 'n', 500)

    if sub == "generate":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Embryo Generation (n={n})")
        print(f"{'='*60}")
        embryo_df = EmbryoGenerator().generate(n_embryos=n)
        if embryo_df is not None and not embryo_df.is_empty():
            EmbryoGenerator().save(embryo_df)
            print(f"  ✓ 生成完成: {len(embryo_df)} Embryos")
            by_stage = embryo_df.group_by("stage").len()
            for row in by_stage.iter_rows(named=True):
                print(f"    {row['stage']}: {row['len']}")
        else:
            print("  ✗ 生成失败")
        return True
    elif sub == "evaluate":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Embryo Dual-Objective Evaluation")
        print(f"{'='*60}")
        embryo_df = EmbryoGenerator().load()
        if embryo_df.is_empty():
            print("  ✗ 无Embryo数据")
            return False
        ids = embryo_df["embryo_id"].to_list()
        result_df = EmbryoEvaluator().evaluate_batch(ids)
        if result_df is not None and not result_df.is_empty():
            print(f"  ✓ 评估完成: {len(result_df)} Embryos")
        return True
    elif sub == "select":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Embryo Natural Selection")
        print(f"{'='*60}")
        embryo_df = EmbryoGenerator().load()
        if embryo_df.is_empty():
            print("  ✗ 无Embryo数据")
            return False
        selected = EmbryoEvaluator().select_top(embryo_df, top_pct=0.2, per_slice=True)
        print(f"  ✓ 选择完成: {len(selected)}/{len(embryo_df)} Embryos存活")
        return True
    elif sub == "mutate":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Embryo Mutation")
        print(f"{'='*60}")
        embryo_df = EmbryoGenerator().load()
        if embryo_df.is_empty():
            print("  ✗ 无Embryo数据")
            return False
        ids = embryo_df["embryo_id"].to_list()
        new_ids = EmbryoMutator().mutate_batch(ids)
        print(f"  ✓ 变异完成: {len(new_ids)} 新Embryo")
        return True
    elif sub == "stats":
        stats = EmbryoGenerator().stats()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Embryo Stats")
        print(f"{'='*60}")
        print(f"  总Embryo: {stats.get('total', 0)}")
        print(f"  Active: {stats.get('active', 0)}")
        if stats.get('by_stage'):
            print(f"\n  {'阶段':<10} {'数量':>8}")
            for s, c in stats['by_stage'].items():
                print(f"  {s:<10} {c:>8}")
        if stats.get('by_strategy'):
            print(f"\n  {'策略':<15} {'数量':>8}")
            for s, c in stats['by_strategy'].items():
                print(f"  {s:<15} {c:>8}")
        return True


def _cmd_civilization_v2_species(args):
    """ACOS 2.1-6: Species Engine"""
    from trainer.species.species_discovery import SpeciesDiscovery
    from trainer.species.species_registry import SpeciesRegistry
    from trainer.species.species_monitor import SpeciesMonitor

    sub = getattr(args, 'sub', 'discover')
    if sub == "discover":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Species Discovery")
        print(f"{'='*60}")
        registry_df = SpeciesDiscovery.discover()
        if registry_df is not None and not registry_df.is_empty():
            SpeciesDiscovery.save_registry(registry_df)
            print(f"  ✓ 发现完成: {len(registry_df)} Species")
            by_type = registry_df.group_by("strategy_type").len().sort("len", descending=True)
            for row in by_type.iter_rows(named=True):
                print(f"    {row['strategy_type']}: {row['len']}")
        else:
            print("  ✗ 未发现Species")
        return True
    elif sub == "list":
        registry_df = SpeciesRegistry.load()
        if registry_df.is_empty():
            print("  无Species数据")
            return True
        active = registry_df.filter(pl.col("active") == True)
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Species List ({len(active)} active)")
        print(f"{'='*60}")
        print(f"  {'ID':<10} {'名称':<25} {'策略':<10} {'SV':>6} {'PV':>6} {'存活天':>8}")
        print(f"  {'─'*10} {'─'*25} {'─'*10} {'─'*6} {'─'*6} {'─'*8}")
        for row in active.iter_rows(named=True):
            sv = row.get('survival_score', 0) or 0
            pv = row.get('performance_score', 0) or 0
            sd = row.get('survival_days', 0) or 0
            print(f"  {row['species_id']:<10} {row.get('species_name','')[:25]:<25} {row.get('strategy_type',''):<10} {sv:>6.3f} {pv:>6.3f} {sd:>8}")
        return True
    elif sub == "monitor":
        report = SpeciesMonitor.monitor_all()
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Species Monitor")
        print(f"{'='*60}")
        print(f"  总Species: {report.get('total_species', 0)}")
        print(f"  Active: {report.get('active_species', 0)}")
        comp = report.get('composition', {})
        if comp:
            print(f"  文明组成:")
            for st, cnt in comp.items():
                print(f"    {st}: {cnt}")
        risk = report.get('extinction_risk', {})
        if risk:
            print(f"  灭绝风险: {risk.get('level', 'unknown')}")
        return True


def _cmd_civilization_v2_niche(args):
    """ACOS 2.1-6: Niche Engine"""
    from trainer.niche.niche_discovery import NicheDiscovery
    from trainer.niche.niche_registry import NicheRegistry
    from trainer.niche.niche_monitor import NicheMonitor

    sub = getattr(args, 'sub', 'discover')
    if sub == "discover":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Niche Discovery")
        print(f"{'='*60}")
        registry_df = NicheDiscovery.discover()
        if registry_df is not None and not registry_df.is_empty():
            NicheDiscovery.save_registry(registry_df)
            print(f"  ✓ 发现完成: {len(registry_df)} Niches")
        else:
            print("  ✗ 未发现Niche")
        return True
    elif sub == "list":
        registry_df = NicheRegistry.load()
        if registry_df.is_empty():
            print("  无Niche数据")
            return True
        active = registry_df.filter(pl.col("active") == True)
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Niche List ({len(active)} active)")
        print(f"{'='*60}")
        for row in active.iter_rows(named=True):
            print(f"  {row['niche_id']:<10} {row.get('niche_name',''):<30} Species: {row.get('n_species',0)}")
        return True
    elif sub == "query":
        date_str = getattr(args, 'date', None)
        result = NicheMonitor.query_current_market(date_str=date_str)
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Niche Query — {date_str or 'latest'}")
        print(f"{'='*60}")
        if result:
            for niche_id, info in result.items():
                print(f"  {niche_id}: {info}")
        else:
            print("  无匹配Niche")
        return True


def _cmd_civilization_v2_allocate(args):
    """ACOS 2.1-6: Thompson Sampling Allocation"""
    from trainer.civilization.civilization_allocator import CivilizationAllocator

    date_str = getattr(args, 'date', None)

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-6: Civilization Allocation — {date_str or 'latest'}")
    print(f"{'='*60}")

    result = CivilizationAllocator.allocate(date_str=date_str)

    if result.extinction:
        print(f"  ⚠ EXTINCTION STATE — 文明灭绝")
        print(f"  建议: 保持现金，等待生态恢复")
    else:
        print(f"  Regime: {result.market_regime}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"\n  策略分配:")
        for st, w in sorted(result.strategy_allocation.items(), key=lambda x: -x[1]):
            print(f"    {st}: {w:.1%}")
        print(f"\n  物种权重 (Top 10):")
        sorted_weights = sorted(result.species_weights.items(), key=lambda x: -x[1])[:10]
        for sid, w in sorted_weights:
            print(f"    {sid}: {w:.1%}")

    CivilizationAllocator.save_allocation(result, date_str)
    return True


def _cmd_civilization_v2_reality(args):
    """ACOS 2.1-6: Reality Engine"""
    from trainer.reality.reality_monitor import RealityMonitor
    from trainer.reality.reality_feedback import RealityFeedback
    from trainer.reality.reality_registry import RealityRegistry

    sub = getattr(args, 'sub', 'record')
    date_str = getattr(args, 'date', None)

    if sub == "record":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Reality Record — {date_str or 'latest'}")
        print(f"{'='*60}")
        RealityMonitor.record_prediction(date_str)
        print(f"  ✓ 预测记录已保存")
        return True
    elif sub == "score":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Reality Score")
        print(f"{'='*60}")
        scores = RealityFeedback.compute_reality_score(date_str)
        if scores:
            # scores 可能是 {key: value} 其中 value 是 dict 或 float
            for sid, score in sorted(
                scores.items(),
                key=lambda x: -x[1] if isinstance(x[1], (int, float)) else -x[1].get("reality_score", 0)
            ):
                if isinstance(score, dict):
                    print(f"  {sid}: reality_score={score.get('reality_score', 0):.4f}")
                else:
                    print(f"  {sid}: {score:.4f}")
        else:
            print("  无Reality Score数据")
        return True
    elif sub == "feedback":
        print(f"\n{'='*60}")
        print(f" ACOS 2.1-6: Reality Feedback")
        print(f"{'='*60}")
        result = RealityFeedback.feedback_species_survival()
        if result:
            for sid, info in result.items():
                if isinstance(info, dict):
                    survival = info.get('survival_score', 0)
                    print(f"  {sid}: survival={survival:.4f}")
                else:
                    print(f"  {sid}: {info}")
        else:
            print("  无Feedback数据")
        return True


def _cmd_civilization_v2_evolve():
    """ACOS 2.1-6: 执行一轮完整进化 (4层事件)"""
    from trainer.genome.single_event_engine import SingleEventEngine
    from trainer.genome.critical_event_engine import CriticalEventEngine
    from trainer.genome.propagation_event_engine import PropagationEventEngine
    from trainer.genome.combo_event_engine import ComboEventEngine
    from trainer.genome.genome_builder import GenomeBuilder
    from trainer.genome.genome_evaluator import GenomeEvaluator
    from trainer.embryo.embryo_generator import EmbryoGenerator
    from trainer.embryo.embryo_evaluator import EmbryoEvaluator
    from trainer.species.species_discovery import SpeciesDiscovery

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-6: Full Evolution Cycle (4-Layer Events)")
    print(f"{'='*60}")

    steps = [
        ("[1/9] Single Event增量更新 (L1+2)", lambda: SingleEventEngine.compute_events_incremental()),
        ("[2/9] Critical Event增量更新 (L3)", lambda: CriticalEventEngine.compute_events_incremental()),
        ("[3/9] Propagation Event增量更新 (L4)", lambda: PropagationEventEngine.compute_events_incremental()),
        ("[4/9] Combo Event增量发现 (4-Layer)", lambda: ComboEventEngine().discover_incremental()),
        ("[5/9] Genome Pool构建", lambda: GenomeBuilder().build_incremental()),
        ("[6/9] Genome双目标评估", lambda: GenomeEvaluator().evaluate_incremental()),
        ("[7/9] Embryo生成", lambda: EmbryoGenerator().generate(n_embryos=200)),
        ("[8/9] Embryo自然选择", lambda: _evolve_select_embryos()),
        ("[9/9] Species发现", lambda: SpeciesDiscovery.discover()),
    ]

    for name, step_fn in steps:
        print(f"\n  {name}...")
        try:
            result = step_fn()
            print(f"  ✓ {name}完成")
        except Exception as e:
            print(f"  ✗ {name}失败: {e}")

    print(f"\n  ✓ 进化周期完成")
    return True


def _evolve_select_embryos():
    """Helper for embryo selection during evolution"""
    from trainer.embryo.embryo_generator import EmbryoGenerator
    from trainer.embryo.embryo_evaluator import EmbryoEvaluator
    embryo_df = EmbryoGenerator().load()
    if embryo_df.is_empty():
        return None
    return EmbryoEvaluator().select_top(embryo_df, top_pct=0.2, per_slice=True)


def _cmd_civilization_v2_status():
    """ACOS 2.1-6: 文明整体状态"""
    from trainer.genome.genome_registry import GenomeRegistry
    from trainer.embryo.embryo_generator import EmbryoGenerator
    from trainer.species.species_registry import SpeciesRegistry
    from trainer.niche.niche_registry import NicheRegistry
    from trainer.reality.reality_registry import RealityRegistry

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-6: Civilization Status")
    print(f"{'='*60}")

    genome_stats = GenomeRegistry.stats()
    embryo_stats = EmbryoGenerator().stats()
    species_stats = SpeciesRegistry.stats()
    niche_stats = NicheRegistry.stats()
    reality_stats = RealityRegistry.stats()

    print(f"\n  Genome Pool: {genome_stats.get('total', 0)} (active: {genome_stats.get('active', 0)})")
    print(f"    SV: {genome_stats.get('avg_survival', 0):.4f}, PV: {genome_stats.get('avg_performance', 0):.4f}")
    print(f"  Embryo: {embryo_stats.get('total', 0)} (active: {embryo_stats.get('active', 0)})")
    print(f"  Species: {species_stats.get('total', 0)} (active: {species_stats.get('active', 0)})")
    by_type = species_stats.get('by_strategy_type', {})
    if by_type:
        for st, cnt in sorted(by_type.items()):
            print(f"    {st}: {cnt}")
    print(f"  Niche: {niche_stats.get('total', 0)}")
    print(f"  Reality Records: {reality_stats.get('total', 0)}")
    return True


def _cmd_civilization_v2_genesis():
    """ACOS 2.1-6: 创世纪 — 首次初始化整个文明 (4层事件)"""
    from trainer.genome.single_event_engine import SingleEventEngine
    from trainer.genome.critical_event_engine import CriticalEventEngine
    from trainer.genome.propagation_event_engine import PropagationEventEngine
    from trainer.genome.combo_event_engine import ComboEventEngine
    from trainer.genome.behavior_semantics import BehaviorSemanticsEngine
    from trainer.genome.genome_builder import GenomeBuilder
    from trainer.genome.genome_evaluator import GenomeEvaluator
    from trainer.embryo.embryo_generator import EmbryoGenerator
    from trainer.species.species_discovery import SpeciesDiscovery
    from trainer.niche.niche_discovery import NicheDiscovery
    from trainer.reality.reality_slice_engine import RealitySliceEngine

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-6: Genesis — 创世纪 (4-Layer Events)")
    print(f"{'='*60}")

    steps = [
        ("[1/11] 构建Single Events (L1+2)", lambda: SingleEventEngine.compute_events_incremental()),
        ("[2/11] 构建Critical Events (L3)", lambda: CriticalEventEngine.compute_events_incremental()),
        ("[3/11] 构建Propagation Events (L4)", lambda: PropagationEventEngine.compute_events_incremental()),
        ("[4/11] 发现Combo Events (4-Layer)", lambda: ComboEventEngine().discover()),
        ("[5/11] 构建Reality Slices", lambda: RealitySliceEngine.build_reality_library()),
        ("[6/11] 构建Genome Pool", lambda: GenomeBuilder().build()),
        ("[7/11] 评估Genome双目标", lambda: GenomeEvaluator().evaluate_incremental()),
        ("[8/11] 生成Embryos", lambda: EmbryoGenerator().generate(n_embryos=500)),
        ("[9/11] 发现Species", lambda: SpeciesDiscovery.discover()),
        ("[10/11] 发现Niches", lambda: NicheDiscovery.discover()),
        ("[11/11] 保存状态", lambda: _genesis_save_state()),
    ]

    for name, step_fn in steps:
        print(f"\n  {name}...")
        try:
            result = step_fn()
            if hasattr(result, 'is_empty') and result.is_empty():
                print(f"  ⚠ {name}: 空结果")
            else:
                print(f"  ✓ {name}完成")
        except Exception as e:
            print(f"  ✗ {name}失败: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  ✓ 创世纪完成")
    return True


def _genesis_save_state():
    """Helper for genesis state saving"""
    from core.state_manager import StateManager
    StateManager.load()
    StateManager.set_last_update("v2_genesis", str(date.today()))
    StateManager.save()
    return True


def _load_warmup_cs_daily(date_key: str, warmup_days: int = 45):
    """加载 warmup 历史日线 CS 数据 (用于 DXQR/ZLCC 信号计算)

    Args:
        date_key: YYYYMMDD 格式目标日期
        warmup_days: warmup 自然天数 (默认45天, 约30个交易日, 满足 LOOKBACK=5)

    Returns:
        pl.DataFrame 含 symbol, date, d_qd, d_sd, ..., d_zl1, ..., d_zl12 列
    """
    import polars as pl
    from datetime import date as date_type, timedelta

    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    warmup_start = target_dt - timedelta(days=warmup_days)

    cs_base = PathGuard.get_cs_path("daily")

    DXQR_FACTORS = ["qd", "sd", "zd", "jqd", "jsd", "jzd"]
    ZLCC_FACTORS = ["zl1", "zl2", "zl3", "zl6", "zl12"]
    needed_cols = ["symbol", "date"] + DXQR_FACTORS + ZLCC_FACTORS

    # 优化: 只扫描 warmup_start 到 target_dt 之间的月份目录
    # 避免扫描全部历史文件 (2014~2026)
    frames = []
    cur = date_type(warmup_start.year, warmup_start.month, 1)
    while cur <= target_dt:
        year_dir = cs_base / f"year={cur.year}" / f"month={cur.month:02d}" / "data.parquet"
        if year_dir.exists():
            try:
                df = pl.read_parquet(str(year_dir), columns=needed_cols)
                frames.append(df)
            except Exception:
                pass
        # 下个月
        if cur.month == 12:
            cur = date_type(cur.year + 1, 1, 1)
        else:
            cur = date_type(cur.year, cur.month + 1, 1)

    if not frames:
        return pl.DataFrame()

    cs = pl.concat(frames, how="diagonal_relaxed")
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= target_dt))
    # 添加 d_ 前缀
    rename_map = {f: f"d_{f}" for f in DXQR_FACTORS + ZLCC_FACTORS}
    cs = cs.rename(rename_map)
    cs = cs.sort(["symbol", "date"])
    return cs


def _apply_dxqr_zlcc_to_exp(scored, date_key: str, score_col: str = "score"):
    """为实验物种 (v2/v4/v8/vanguard) 应用 DXQR/ZLCC 信号加分

    Args:
        scored: 含 symbol, score_col 的 DataFrame
        date_key: YYYYMMDD 格式目标日期
        score_col: 要叠加 boost 的分数列名

    Returns:
        scored 新增 dxqr_zlcc_boost, signal_type 列, score_col 已叠加 boost
    """
    import polars as pl
    from datetime import date as date_type

    try:
        from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
        target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
        warmup_df = _load_warmup_cs_daily(date_key)
        if warmup_df.is_empty():
            return scored.with_columns(
                pl.lit(0.0).alias("dxqr_zlcc_boost"),
                pl.lit("none").alias("signal_type"),
            )
        scored = apply_dxqr_zlcc_signals(scored, warmup_df, target_dt, score_col,
                                          daily_prefix="d_", m60_prefix="m60_")
        return scored
    except Exception as e:
        logger.warning(f"DXQR/ZLCC signal failed for {date_key}: {e}")
        if "dxqr_zlcc_boost" not in scored.columns:
            scored = scored.with_columns(pl.lit(0.0).alias("dxqr_zlcc_boost"))
        if "signal_type" not in scored.columns:
            scored = scored.with_columns(pl.lit("none").alias("signal_type"))
        return scored


def _predict_v2_single(date_key: str, n: int = 20):
    """ACOS v2 单日预测 — Hunter因子加权排名（强势突破选股）

    选股逻辑：Hunter因子加权排名评分 = Σ(rank/len × weight) / Σ(|weight|)
    因子权重：ub:2.5, bb:2.0, band_width:1.0, dif:0.5, macd:1.5, rsi1:1.2, k:1.3, j:2.5, cci:3.0, adx:1.0
    """
    from trainer.civilization.civilization_runtime import CivilizationRuntime
    from engines.universe.symbol_name_map import SymbolNameMap
    import polars as pl

    HUNTER_WEIGHTS = {
        "ub": 2.5, "bb": 2.0, "band_width": 1.0,
        "dif": 0.5, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 2.5, "cci": 3.0, "adx": 1.0,
    }

    # 加载CS数据
    cs_df = CivilizationRuntime._load_latest_cs(date_key)
    if cs_df is None or cs_df.is_empty():
        print(f"  ✗ 无CS数据 for {date_key}")
        return None

    cs_df = CivilizationRuntime._filter_by_universe(cs_df, date_key)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, date_key)

    # Hunter因子加权排名评分
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_df.columns}
    if not avail:
        print(f"  ✗ 无Hunter因子可用")
        return None

    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
        else:
            rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)

    total_w = sum(w_list)
    avg_rank = pl.sum_horizontal(rank_exprs) / total_w

    select_exprs = [pl.col("symbol")]
    if "name" in cs_df.columns:
        select_exprs.append(pl.col("name"))
    select_exprs.append(avg_rank.alias("score"))

    scored = cs_df.select(select_exprs).sort("score", descending=True)
    top20 = scored.head(n)

    if "name" not in top20.columns:
        name_map = SymbolNameMap.get_name_map()
        top20 = top20.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    return top20


def _compute_listing_days(symbols: list, date_key: str, pred_dir):
    """计算上榜天数（基于pred_dir下的历史top20文件）"""
    import polars as pl

    history = {}
    trading_dates = set()

    if pred_dir.exists():
        for d in sorted(pred_dir.iterdir()):
            if not d.is_dir() or not d.name.startswith("20") or len(d.name) != 8:
                continue
            top20_path = d / "top20.parquet"
            if not top20_path.exists():
                continue
            try:
                df = pl.read_parquet(str(top20_path), columns=["symbol"])
                trading_dates.add(d.name)
                for sym in df["symbol"].to_list():
                    if sym not in history:
                        history[sym] = set()
                    history[sym].add(d.name)
            except:
                pass

    # 将当前日加入历史
    for sym in symbols:
        if sym not in history:
            history[sym] = set()
        history[sym].add(date_key)

    all_dates = sorted(set(trading_dates) | {date_key})
    recent_dates = [d for d in all_dates if d <= date_key][-20:]

    is_new_list = []
    consecutive_list = []
    total_list = []

    for sym in symbols:
        hist = history.get(sym, set())
        total = sum(1 for d in recent_dates if d in hist)
        consecutive = 0
        for d in reversed(recent_dates):
            if d in hist:
                consecutive += 1
            else:
                break
        is_new_list.append(total == 1)
        consecutive_list.append(consecutive)
        total_list.append(total)

    return is_new_list, consecutive_list, total_list


def _save_top20(top20_df, date_key: str, pred_dir, source: str):
    """保存top20到日期目录 + 更新top20_all.parquet"""
    import polars as pl

    output_dir = pred_dir / date_key
    PathGuard.ensure_dir(output_dir)
    output_path = output_dir / "top20.parquet"
    PathGuard.write_parquet(top20_df, output_path)

    # 更新top20_all.parquet
    date_str = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    top20_all_path = pred_dir / "top20_all.parquet"
    try:
        row_to_append = top20_df.with_columns(pl.lit(date_str).alias("date"))
        if top20_all_path.exists():
            existing = pl.read_parquet(str(top20_all_path))
            existing = existing.filter(pl.col("date") != date_str)
            combined = pl.concat([existing, row_to_append], how="diagonal_relaxed")
        else:
            combined = row_to_append
        PathGuard.write_parquet(combined, top20_all_path)
    except Exception as e:
        logger.warning(f"Failed to update top20_all.parquet: {e}")

    return output_path


def _safe_merge_predict(output_path, new_data, target_dt):
    """安全合并新预测数据到已有parquet文件 — 处理date类型不一致问题

    Args:
        output_path: parquet文件路径
        new_data: 新预测的DataFrame (含date列)
        target_dt: 目标日期 (date对象或字符串)

    Returns:
        合并后的DataFrame, 或仅new_data (如果existing不存在/读取失败)
    """
    import polars as pl

    target_str = target_dt.isoformat() if hasattr(target_dt, 'isoformat') else str(target_dt)[:10]

    if not output_path.exists():
        return new_data

    try:
        existing = pl.read_parquet(str(output_path))
        # 统一用字符串比较, 避免date vs string类型不匹配
        existing = existing.filter(
            pl.col("date").cast(pl.Utf8).str.slice(0, 10) != target_str
        )
        combined = pl.concat([existing, new_data], how="diagonal_relaxed")
        return combined
    except Exception as e:
        # 如果合并失败, 保留existing数据 (不覆盖), 仅追加new_data
        try:
            existing = pl.read_parquet(str(output_path))
            existing = existing.filter(
                pl.col("date").cast(pl.Utf8).str.slice(0, 10) != target_str
            )
            combined = pl.concat([existing, new_data], how="diagonal_relaxed")
            return combined
        except Exception:
            # 最后兜底: 仅用new_data (但保留existing的非目标日期数据)
            logger.warning(f"_safe_merge_predict: 合并失败, 仅使用新数据: {e}")
            return new_data


def _cmd_civilization_v2_predict(args):
    """ACOS v2: Hunter因子加权排名预测Top20 (含 DXQR/ZLCC 信号优化)"""
    import polars as pl
    from datetime import date as date_type

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    # 确定日期
    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    # 统一日期格式为YYYYMMDD
    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(f" ACOS v2 (Hunter) Predict — {date_display} (含 DXQR/ZLCC 信号)")
    print(f"{'='*60}")

    top20 = _predict_v2_single(date_key, n)
    if top20 is None:
        return False

    # 应用 DXQR/ZLCC 信号加分
    top20 = _apply_dxqr_zlcc_to_exp(top20, date_key, "score")
    # 按更新后的 score 重新排序
    top20 = top20.sort("score", descending=True)
    top20 = top20.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).cast(pl.Int64).alias("rank")
    )

    symbols = top20["symbol"].to_list()
    scores = top20["score"].to_list()
    names = top20["name"].to_list() if "name" in top20.columns else [""] * len(symbols)

    # 保存到 sandbox/experiments/v2_top20.parquet
    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    output_path = exp_dir / "v2_top20.parquet"

    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "name": names,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "species_id": ["SP_HUNTER"] * len(symbols),
        "source": ["v2"] * len(symbols),
    })

    # 保留信号列
    if "dxqr_zlcc_boost" in top20.columns:
        top20_rows = top20_rows.with_columns(top20["dxqr_zlcc_boost"].alias("dxqr_zlcc_boost"))
    if "signal_type" in top20.columns:
        top20_rows = top20_rows.with_columns(top20["signal_type"].alias("signal_type"))

    # 增量更新
    row_to_append = top20_rows.with_columns(pl.lit(target_dt).alias("date"))
    if output_path.exists():
        combined = _safe_merge_predict(output_path, row_to_append, target_dt)
    else:
        combined = row_to_append
    # 计算上榜天数 (基于全历史 rank<=20, predict 阶段统一计算)
    from sandbox.experiments.reversal_species import add_listing_days
    try:
        combined = add_listing_days(combined)
    except Exception as e:
        print(f"  ⚠ 上榜天数计算失败: {e}")
    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(output_path))

    print(f"\n  Top {len(symbols)} 推荐 (Hunter因子+DXQR/ZLCC信号):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8}")
    for i in range(min(len(symbols), 20)):
        print(f"  {i+1:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f}")

    print(f"\n  保存至: {output_path}")
    print()
    return True


def _cmd_civilization_v2_replay(args):
    """ACOS v2: Hunter因子加权排名Replay (含 DXQR/ZLCC 信号优化)"""
    import polars as pl
    from datetime import date as date_type

    n_days = getattr(args, 'n_days', 40)
    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    # 获取交易日列表
    trading_dates = []
    cs_base = PathGuard.get_cs_path("daily")
    for f in sorted(cs_base.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            dates = sorted(df["date"].unique().to_list())
            trading_dates.extend([str(d) for d in dates])
        except:
            pass
    trading_dates = sorted(set(trading_dates))

    if not trading_dates:
        print("  ✗ 无交易日数据")
        return False

    # 确定replay范围
    if start_date:
        sd_str = start_date.replace("-", "")
    else:
        sd_str = trading_dates[-n_days] if len(trading_dates) > n_days else trading_dates[0]

    if end_date:
        ed_str = end_date.replace("-", "")
    else:
        ed_str = trading_dates[-1]

    replay_dates = [d for d in trading_dates if sd_str <= d.replace("-", "")[:8] <= ed_str.replace("-", "")[:8]]
    # 统一为YYYYMMDD格式
    replay_keys = []
    for d in replay_dates:
        dk = d.replace("-", "")[:8]
        if len(dk) == 8:
            replay_keys.append(dk)

    print(f"\n{'='*60}")
    print(f" ACOS v2 (Hunter) Replay (含 DXQR/ZLCC 信号)")
    print(f" 范围: {sd_str} ~ {ed_str}, {len(replay_keys)} 交易日")
    print(f"{'='*60}")

    # 保存到 sandbox/experiments/v2_top20.parquet
    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    output_path = exp_dir / "v2_top20.parquet"

    # 按月分块处理, 控制内存
    from collections import defaultdict
    month_groups = defaultdict(list)
    for dk in replay_keys:
        month_key = f"{dk[:6]}"
        month_groups[month_key].append(dk)

    all_rows = []
    n_success = 0
    n_fail = 0
    for mk, keys in sorted(month_groups.items()):
        month_rows = []
        for date_key in keys:
            try:
                top20 = _predict_v2_single(date_key)
                if top20 is None:
                    n_fail += 1
                    continue

                # 应用 DXQR/ZLCC 信号加分
                top20 = _apply_dxqr_zlcc_to_exp(top20, date_key, "score")
                top20 = top20.sort("score", descending=True)
                top20 = top20.with_columns(
                    pl.col("score").rank(method="ordinal", descending=True).cast(pl.Int64).alias("rank")
                )

                symbols = top20["symbol"].to_list()
                scores = top20["score"].to_list()
                names = top20["name"].to_list() if "name" in top20.columns else [""] * len(symbols)

                target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
                row_data = {
                    "symbol": symbols,
                    "name": names,
                    "score": scores,
                    "rank": list(range(1, len(symbols) + 1)),
                    "species_id": ["SP_HUNTER"] * len(symbols),
                    "source": ["v2"] * len(symbols),
                    "date": [target_dt] * len(symbols),
                }
                if "dxqr_zlcc_boost" in top20.columns:
                    row_data["dxqr_zlcc_boost"] = top20["dxqr_zlcc_boost"].to_list()
                if "signal_type" in top20.columns:
                    row_data["signal_type"] = top20["signal_type"].to_list()

                month_rows.append(pl.DataFrame(row_data))
                n_success += 1
            except Exception as e:
                n_fail += 1
                if n_fail <= 5:
                    print(f"  {date_key} FAILED: {e}")

        if month_rows:
            all_rows.append(pl.concat(month_rows, how="diagonal_relaxed"))
            print(f"  {mk}: {len(keys)} 天, 累计 {n_success} 成功")

    if all_rows:
        combined = pl.concat(all_rows, how="diagonal_relaxed")
        # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
        from sandbox.experiments.top20_store import merge_replay_result
        combined = merge_replay_result(output_path, combined)
        # 计算上榜天数 (基于合并后的全量历史)
        from sandbox.experiments.reversal_species import add_listing_days
        try:
            combined = add_listing_days(combined)
        except Exception as e:
            print(f"  ⚠ 上榜天数计算失败: {e}")
        combined = combined.sort(["date", "rank"])
        combined.write_parquet(str(output_path))
        print(f"\n  保存至: {output_path}, 共 {len(combined)} 行")

    print(f"\n  完成: {n_success} 成功, {n_fail} 失败 / {len(replay_keys)} 天")
    print()
    return True


def _cmd_civilization_v2_runtime(args):
    """ACOS 2.1-7: 文明运行时每日流程"""
    from trainer.civilization.civilization_runtime import CivilizationRuntime

    date_str = getattr(args, 'date', None)

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-7: Civilization Runtime — {date_str or 'today'}")
    print(f"{'='*60}")

    result = CivilizationRuntime.daily_run(date_str=date_str)

    steps = result.get("steps", {})
    for step_name, step_result in steps.items():
        status = "✓" if step_result.get("ok", False) else "✗"
        print(f"  {status} {step_name}: {step_result.get('summary', '')}")

    # Check evolution trigger
    trigger = result.get("evolution_trigger", {})
    if trigger.get("should_evolve", False):
        print(f"\n  ⚠ 进化触发: {trigger.get('reason', '')}")

    print()
    return True


def _predict_v21_single(date_key: str, n: int = 20):
    """ACOS 2.1 (v2.1) 统一物种预测 — 合并 v2/v4/v8/vanguard/v21

    合并方案 (2026-07-26):
      - 基础: acos21_mp_species (含 MP 多周期增强 + regime 权重 + 第三轮 IC 优化)
      - v4/v8/vanguard 的核心逻辑已融入 BREAKOUT/HUNTER 权重 + 反向过滤事件
      - 性能 >= 原 v2/v4/v8/vanguard/v21 中最佳 (v2: T+5 mean=+0.0031)

    返回 dict (兼容 _cmd_civilization_v21_predict):
      symbols, scores, dominant_species, env, adv, species_weights, species_names
    """
    from sandbox.experiments.acos21_mp_species import predict_acos21_mp

    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # 调用合并后的 acos21_mp 预测 (含 MP 增强 + 第三轮 IC 优化)
    result_df = predict_acos21_mp(date_key, n=n)
    if result_df is None or result_df.is_empty():
        return None

    symbols = result_df["symbol"].to_list()
    scores = result_df["score"].to_list()
    env = result_df["regime"][0] if "regime" in result_df.columns else "neutral"

    # dominant_species: 优先用 contributing_species, 否则用 species_id
    if "contributing_species" in result_df.columns:
        dominant = result_df["contributing_species"].to_list()
    else:
        dominant = result_df["species_id"].to_list() if "species_id" in result_df.columns else ["SP_HUNTER"] * len(symbols)

    # 计算 advance_pct_5d (从市场数据)
    adv = 50.0
    try:
        from sandbox.experiments.range_v11_species import load_cs_and_ohlcv, WARMUP_DAYS
        df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
        if df is not None and not df.is_empty():
            mkt = (
                df.sort(["symbol", "date"])
                .select("symbol", "date", "close")
                .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
                .filter(pl.col("daily_ret").is_not_null())
                .group_by("date")
                .agg([(pl.col("daily_ret") > 0).sum().alias("advancing"), pl.len().alias("total")])
                .with_columns((pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d"))
                .sort("date")
            )
            target_mkt = mkt.filter(pl.col("date") == target_dt)
            if not target_mkt.is_empty():
                adv = float(target_mkt["advance_pct_5d"][0] or 50.0)
    except Exception:
        pass

    # 物种权重 (与 acos21_mp 一致)
    from sandbox.experiments.acos21_mp_species import MARKET_SPECIES_WEIGHTS
    species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])

    SPECIES_NAMES = {
        "SP_HUNTER": "猎手因子", "SP_BREAKOUT": "突破先锋",
        "SP_REVERSAL": "反转猎手", "SP_CITIZEN": "量价公民",
    }

    return {
        "symbols": symbols, "scores": scores, "dominant_species": dominant,
        "env": env, "adv": adv, "species_weights": species_weights,
        "species_names": SPECIES_NAMES,
    }


def _predict_v21_single_legacy(date_key: str, n: int = 20):
    """ACOS 2.1 单日预测 — 多物种动态分配 (旧版本, 已合并到 acos21_mp)

    物种：SP_HUNTER(猎手因子) + SP_BREAKOUT(突破先锋) + SP_REVERSAL(反转猎手) + SP_CITIZEN(量价公民)
    市场轨迹分配：strong→Hunter50%/Breakout25%/Citizen15%/Reversal10%
                  neutral→Hunter45%/Citizen20%/Breakout15%/Reversal20%
                  weak→Hunter30%/Reversal30%/Citizen25%/Breakout15%
    """
    import polars as pl
    import gc
    from datetime import date as date_type, timedelta
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    # 自动进化参数加载
    try:
        from sandbox.experiments.species_param_store import load_active_params
        v21_params = load_active_params("v21")
    except Exception:
        v21_params = {"top_n": 20, "hunter_strong_w": 0.50, "reversal_weak_w": 0.30, "citizen_neutral_w": 0.20}
    top_n_v21 = v21_params.get("top_n", n)
    hunter_strong_w = v21_params.get("hunter_strong_w", 0.50)
    reversal_weak_w = v21_params.get("reversal_weak_w", 0.30)
    citizen_neutral_w = v21_params.get("citizen_neutral_w", 0.20)

    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
        # 第一轮 IC 分析新增: adtm 反向因子 (IC=-0.0677, IR=-0.2456)
        "adtm": -1.0,
        # 第二轮 IC 分析新增: zl6 反向因子 (IC=-0.0461, 主力资金6日)
        "zl6": -0.8,
    }
    BREAKOUT_EVENTS = {
        # === 正向事件 (趋势/突破/状态) ===
        "bb_brk_0.5_up": 3.0, "bb_brk_0.8_up": 4.0,
        "rsi1_brk_70_up": 2.5, "k_brk_80_up": 2.5,
        "cci_brk_100_up": 2.5, "macd_brk_0_up": 2.0,
        "mavol5_x_mavol35_golden": 2.5, "vol_x_mavol5_golden": 2.0,
        "band_width_EXPANDING": 2.0, "band_width_SQUEEZE_to_EXPANDING": 3.0,
        "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
        "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
        # 第一轮 IC 分析新增
        "zl1_brk_0_up": 3.0, "j_EXTREME_HIGH": 1.5,
        "adx_MODERATE": 1.5, "adx_WEAK_to_MODERATE": 2.5,
        "rsi2_brk_50_up": 1.5,
        # 第二轮 IC 分析新增
        "j_brk_100_up": 2.0,
        # === 第三轮 组合IC分析新增 (基于事件对共振发现) ===
        "band_width_SQUEEZE": 2.0,         # 与mavol5_RISING组合win=0.80 (n=10)
        "band_width_EXTREME": 1.5,          # 大样本正IC (n=161)
        "dif_brk_0_up": 2.0,                # DIF从负转正 (IC=+0.0251, 与zl1_brk_0_up组合win=0.59)
        "zl12_brk_0_up": 2.0,               # ZL12从负转正 (IC=+0.0246, 与mavol5_RISING组合win=0.65)
        "adtm_BULLISH": 1.5,                # 与band_width_EXPANDING组合win=0.70 (n=27)
        "adtm_RECOVERING": 1.0,             # 与j_EXTREME_HIGH组合win=0.65 (n=23)
        "zl3_POSITIVE": 1.0,                # 与adtm_BEARISH组合win=0.625
        "zl6_POSITIVE": 1.0,               # 状态类正信号
        "zl12_POSITIVE": 1.0,              # 与band_width_EXPANDING组合win=0.68 (n=19)
        "k_NEUTRAL_to_OVERBOUGHT": 1.5,    # 与mavol35_RISING组合win=0.61 (n=41)
        "bb_NEUTRAL_to_ABOVE": 1.0,        # 与band_width_SQUEEZE_to_EXPANDING组合win=0.67
        "j_NEUTRAL_to_EXTREME_HIGH": 2.0,  # 等价于j_brk_100_up (与zl1_brk_0_up组合win=0.62)
        "adx_WEAK": 1.0,                   # 与band_width_EXPANDING组合win=0.65 (n=26)
        # === 第三轮 反向过滤事件 (负权重, 用于排除假信号) ===
        # 触发后收益显著为负的事件, 当股票触发时减分
        "adx_MODERATE_to_STRONG": -3.0,    # T+10 ret=-0.1031, p=0.012 (强反向)
        "adx_STRONG": -2.0,                # T+5 ret=-0.0213, p=0.001, n=308 (大样本显著)
        "j_brk_100_down": -2.0,            # T+10 ret=-0.0687 (J值高位回落)
        "j_EXTREME_HIGH_to_NEUTRAL": -2.0, # T+10 ret=-0.0687 (等价事件)
        "mavol5_NEUTRAL": -2.0,            # T+10 ret=-0.0522, p=0.000, n=269 (大样本极显著)
        "mavol35_NEUTRAL": -1.5,           # T+10 ret=-0.0403, p=0.005, n=309
        "adtm_EXHAUSTING": -1.5,           # T+5 ret=-0.0149, p=0.022, n=304
        "jzd_STRONG": -1.5,                # T+10 ret=-0.0363, p=0.001, n=426 (大样本显著)
        "rsi2_brk_80_up": -1.5,           # T+10 ret=-0.0480 (RSI2超买突破反向)
        "rsi2_OVERBOUGHT_to_COLLAPSE": -1.5,
        "adtm_brk_0_up": -1.5,            # T+10 ret=-0.0437
        "adtm_RECOVERING_to_BULLISH": -1.5,
        "rsi2_BOUNCE_to_NEUTRAL": -1.5,   # T+10 ret=-0.0415, p=0.033
        "rsi2_NEUTRAL": -1.0,             # T+10 ret=-0.0398, p=0.036
        "rsi1_NEUTRAL": -1.0,             # T+5 ret=-0.0260, win=0.28
        "d_OVERBOUGHT": -1.0,             # T+5 ret=-0.0145, n=194
        "d_brk_80_up": -1.0,              # T+5 ret=-0.0169
        "d_NEUTRAL_to_OVERBOUGHT": -1.0,
        "band_width_EXPANDING_to_WIDE": -1.5,  # T+5 ret=-0.0245 (强反向)
        "band_width_NORMALIZING": -1.0,   # T+5 ret=-0.0115, n=273
        "k_x_d_golden": -1.0,             # KDJ金叉反向 (n=244)
        "qd_x_sd_golden": -1.0,           # QD上穿SD反向 (n=112)
        "jqd_NEUTRAL_to_STRONG": -1.0,    # T+5 ret=-0.0115, n=235
        "j_NEUTRAL": -1.0,               # T+5 ret=-0.0112, p=0.002, n=529 (大样本显著)
        "bb_NEUTRAL": -1.0,              # T+10 ret=-0.0343, n=131
        "rsi3_NEUTRAL": -0.5,            # T+10 ret=-0.0345, n=231
        "pdi_WEAKENING": -0.5,           # T+10 ret=-0.0308
        "adtm_brk_-0.5_up": -1.0,        # T+5 ret=-0.0268
        "adtm_BEARISH_to_RECOVERING": -1.0,
        "adtm_BEARISH": -0.5,
    }
    REVERSAL_EVENTS = {
        # === 移除已用但实际反向的事件 ===
        # cci_OVERSOLD_to_NEUTRAL: T+5 ret=-0.0265, win=0.30, p=0.047 (实际反向)
        # rsi1_brk_20_up: T+5 ret=-0.0182, win=0.29 (实际反向)
        # k_brk_20_up: T+10 ret=-0.0319, win=0.32 (实际反向)
        # dif_NEGATIVE: T+10 ret=-0.0338, win=0.31 (实际反向)
        # dea_NEGATIVE: 跟随dif_NEGATIVE反向
        "rsi1_brk_30_up": 2.0, "rsi2_brk_20_up": 2.0,
        "cci_brk_-100_up": 2.5, "cci_brk_0_up": 1.5,
        "bb_BELOW": 1.5,
        "bb_BELOW_to_NEUTRAL": 2.0, "dif_NEGATIVE_to_NEUTRAL": 1.5,
        "macd_NEGATIVE_to_NEUTRAL": 1.5,
        "d_OVERSOLD_to_NEUTRAL": 1.5,
        "mavol5_RISING": 1.0, "vol_x_mavol5_golden": 1.5,
        # 第二轮 IC 分析新增
        "mavol35_RISING": 1.5, "d_NEUTRAL": 1.5,
    }
    CITIZEN_WEIGHTS = {
        "vol": 1.5, "mavol5": 1.4, "mavol35": 1.2,
        "dif": 1.2, "macd": 1.2, "rsi1": 1.0, "k": 1.1, "cci": 1.0,
        "qd": 1.5, "sd": 1.3, "zd": 1.3,
        # 第一轮 IC 分析新增因子: jzd 正向 (IC=+0.036, 胜率0.60)、zl12 反向 (IC=-0.0445)
        "jzd": 1.0,
        "zl12": -0.8,
        # 第二轮 IC 分析新增因子 (基于新一轮选股池 IC)
        "d": 1.0,                    # KDJ D值正向 (IC=+0.0455, IR=+0.1885)
        "rsi3": -0.8,                # 长期RSI反向 (IC=-0.0418)
        "jqd": -0.8,                 # 短期资金反向 (IC=-0.0410)
        "mdi": -0.8,                 # 趋向指标反向 (IC=-0.0377)
        "zl2": -0.6,                 # 主力资金2日反向 (IC=-0.0356)
        "dea": -0.6,                 # MACD信号反向 (IC=-0.0318)
    }
    MARKET_SPECIES_WEIGHTS = {
        "strong":   {"SP_HUNTER": hunter_strong_w, "SP_BREAKOUT": 0.25, "SP_CITIZEN": 0.15, "SP_REVERSAL": 0.10},
        "neutral":  {"SP_HUNTER": 0.45, "SP_CITIZEN": citizen_neutral_w, "SP_BREAKOUT": 0.15, "SP_REVERSAL": 0.20},
        "weak":     {"SP_HUNTER": 0.30, "SP_REVERSAL": reversal_weak_w, "SP_CITIZEN": 0.25, "SP_BREAKOUT": 0.15},
    }
    SPECIES_NAMES = {
        "SP_HUNTER": "猎手因子", "SP_BREAKOUT": "突破先锋",
        "SP_REVERSAL": "反转猎手", "SP_CITIZEN": "量价公民",
    }

    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    start_date = target_dt - timedelta(days=90)

    # 加载CS数据
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
            if p.startswith("month="): month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f)))
            except:
                pass
    if not dfs:
        return None
    cs_df = pl.concat(dfs, how="diagonal_relaxed")
    del dfs; gc.collect()
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= target_dt))

    # 加载raw close
    raw_base = PathGuard.get_raw_path("daily")
    raw_files = sorted(raw_base.glob("**/data.parquet"))
    dfs = []
    for f in raw_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
            if p.startswith("month="): month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date_type(year_val, month_val, 1)
        if file_date >= date_type(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f), columns=["symbol", "date", "close"]))
            except:
                pass
    if dfs:
        close_df = pl.concat(dfs, how="diagonal_relaxed")
        close_df = close_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= target_dt))
        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
        del close_df; gc.collect()

    cs_df = cs_df.filter(pl.col("close").is_not_null()).sort(["symbol", "date"])

    # NOTE: Universe过滤已在factor和CS引擎层完成（UniverseEngine.filter_universe_rows）
    # factor数据保存时过滤ST/退市/北交所/新股/停牌，CS从factor快照构建时同样过滤
    # 因此trainhub读取的cs_df已经是universe过滤后的数据，无需重复过滤

    # 计算增强事件
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    # 市场环境
    mkt = (
        cs_df.sort(["symbol", "date"])
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([(pl.col("daily_ret") > 0).sum().alias("advancing"), pl.len().alias("total")])
        .with_columns((pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d"))
        .sort("date")
        .with_columns(
            pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
             .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
             .otherwise(pl.lit("neutral")).alias("market_env")
        )
    )
    target_mkt = mkt.filter(pl.col("date") == target_dt)
    if target_mkt.is_empty():
        env, adv = "neutral", 50.0
    else:
        env = target_mkt["market_env"][0]
        adv = target_mkt["advance_pct_5d"][0] or 50.0
    species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])

    # 各物种独立评分
    day_cs = cs_df.filter(pl.col("date") == target_dt)
    day_ev = event_wide.filter(pl.col("date") == target_dt)
    if day_cs.is_empty():
        return None

    def score_factor_rank(data, weights):
        avail = {f: w for f, w in weights.items() if f in data.columns}
        if not avail:
            return None
        rank_exprs = []
        w_list = []
        for f, w in avail.items():
            abs_w = abs(w)
            w_list.append(abs_w)
            if w < 0:
                rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
            else:
                rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
        return pl.sum_horizontal(rank_exprs) / sum(w_list)

    def score_event(data, event_weights, score_name):
        avail = {ev: w for ev, w in event_weights.items() if ev in data.columns}
        if not avail:
            return None
        score_exprs = [(pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}") for ev, w in avail.items()]
        scored = data.with_columns(score_exprs)
        sc_cols = [c for c in scored.columns if c.startswith("_s_")]
        scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias(score_name))
        return scored.select("symbol", pl.col(score_name))

    species_scores = {}
    hunter_expr = score_factor_rank(day_cs, HUNTER_WEIGHTS)
    if hunter_expr is not None:
        species_scores["SP_HUNTER"] = day_cs.select("symbol", hunter_expr.alias("score"))
    breakout_df = score_event(day_ev, BREAKOUT_EVENTS, "score")
    if breakout_df is not None:
        species_scores["SP_BREAKOUT"] = breakout_df
    reversal_df = score_event(day_ev, REVERSAL_EVENTS, "score")
    if reversal_df is not None:
        species_scores["SP_REVERSAL"] = reversal_df
    citizen_expr = score_factor_rank(day_cs, CITIZEN_WEIGHTS)
    if citizen_expr is not None:
        species_scores["SP_CITIZEN"] = day_cs.select("symbol", citizen_expr.alias("score"))

    if not species_scores:
        return None

    # 归一化 + 加权融合
    merged = day_cs.select("symbol")
    for sid, sdf in species_scores.items():
        merged = merged.join(sdf.rename({"score": f"{sid}_score"}), on="symbol", how="left")

    norm_cols = {}
    for sid in species_scores:
        col = f"{sid}_score"
        norm_col = f"{sid}_norm"
        norm_cols[sid] = norm_col
        if col in merged.columns:
            min_v = merged.select(pl.col(col).min()).item() or 0
            max_v = merged.select(pl.col(col).max()).item() or 1
            if max_v > min_v:
                merged = merged.with_columns(((pl.col(col) - min_v) / (max_v - min_v)).alias(norm_col))
            else:
                merged = merged.with_columns(pl.lit(0.5).alias(norm_col))

    fusion_parts = []
    for sid, weight in species_weights.items():
        norm_col = norm_cols.get(sid)
        if norm_col and norm_col in merged.columns:
            fusion_parts.append(pl.col(norm_col).fill_null(0.0) * weight)

    if fusion_parts:
        merged = merged.with_columns(pl.sum_horizontal(fusion_parts).alias("fusion_score"))
    else:
        first_col = f"{list(species_scores.keys())[0]}_score"
        merged = merged.with_columns(pl.col(first_col).alias("fusion_score"))

    # Top20 + 主导物种
    top20 = merged.sort("fusion_score", descending=True).head(top_n_v21)
    symbols = top20["symbol"].to_list()
    scores = top20["fusion_score"].to_list()

    dominant_species = []
    for sym in symbols:
        best_sid = None
        best_norm = -1.0
        for sid in species_scores:
            norm_col = norm_cols.get(sid)
            if norm_col and norm_col in top20.columns:
                val = top20.filter(pl.col("symbol") == sym).select(pl.col(norm_col)).item()
                if (val or 0.0) > best_norm:
                    best_norm = val or 0.0
                    best_sid = sid
        dominant_species.append(best_sid or "SP_HUNTER")

    return {
        "symbols": symbols, "scores": scores, "dominant_species": dominant_species,
        "env": env, "adv": adv, "species_weights": species_weights,
        "species_names": SPECIES_NAMES,
    }


def _cmd_civilization_v21_predict(args):
    """ACOS 2.1: 多物种动态分配预测Top20"""
    import polars as pl
    from engines.universe.symbol_name_map import SymbolNameMap

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    # 确定日期
    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"

    print(f"\n{'='*60}")
    print(f" ACOS 2.1 (Multi-Species) Predict — {date_display}")
    print(f"{'='*60}")

    result = _predict_v21_single(date_key, n)
    if result is None:
        print("  ✗ 预测失败")
        return False

    symbols = result["symbols"]
    scores = result["scores"]
    dominant = result["dominant_species"]
    env = result["env"]
    adv = result["adv"]
    sp_weights = result["species_weights"]
    sp_names = result["species_names"]

    name_map = SymbolNameMap.get_name_map()

    # 计算上榜天数
    acos21_dir = PathGuard.get_project_root() / "storage" / "predictions" / "acos21"
    is_new, consecutive, total = _compute_listing_days(symbols, date_key, acos21_dir)

    # 构建输出
    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "name": [name_map.get(s, "") for s in symbols],
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": [env] * len(symbols),
        "species_id": dominant,
        "species_name": [sp_names.get(s, s) for s in dominant],
        "contributing_species": [str(list(sp_weights.keys()))] * len(symbols),
        "consecutive_days": consecutive,
        "total_days": total,
        "is_new": is_new,
    })

    output_path = _save_top20(top20_rows, date_key, acos21_dir, "acos21")

    # 物种分布统计
    sp_counts = {}
    for s in dominant:
        sp_counts[s] = sp_counts.get(s, 0) + 1

    print(f"\n  市场: {env} (advance={adv:.1f}%)")
    print(f"  物种权重: {sp_weights}")
    print(f"  物种分布: {sp_counts}")
    print(f"\n  Top {len(symbols)} 推荐 (多物种动态分配):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'物种':<10} {'评分':>8} {'上榜':>10}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    for i in range(len(symbols)):
        new_tag = " NEW" if is_new[i] else ""
        sp_name = sp_names.get(dominant[i], dominant[i])
        print(f"  {i+1:<4} {symbols[i]:<10} {top20_rows['name'][i]:<10} {sp_name:<10} {scores[i]:>8.4f} {consecutive[i]}d/total{total[i]}d{new_tag}")

    print(f"\n  保存至: {output_path}")
    print()
    return True


def _cmd_civilization_v21_replay(args):
    """ACOS 2.1: 多物种动态分配Replay (优化版 - 调用 replay_acos21_mp 按月分块)

    注: v21 是 acos21-mp 的命令别名, 输出文件统一为 acos21_mp_top20.parquet
        使用 replay_acos21_mp (按月分块预计算) 替代逐日调用 _predict_v21_single
        性能提升: 12小时 → 30分钟
    """
    import polars as pl
    from sandbox.experiments.acos21_mp_species import replay_acos21_mp, OUTPUT_PATH

    n_days = getattr(args, 'n_days', 40)
    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    # 获取交易日列表用于确定默认起始日
    trading_dates = []
    cs_base = PathGuard.get_cs_path("daily")
    for f in sorted(cs_base.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            dates = sorted(df["date"].unique().to_list())
            trading_dates.extend([str(d) for d in dates])
        except:
            pass
    trading_dates = sorted(set(trading_dates))

    if not trading_dates:
        print("  ✗ 无交易日数据")
        return False

    if start_date:
        sd_str = start_date
    else:
        # n_days 默认 40, 但全量 replay 通常用 start-date, 这里保留 n_days 兼容
        idx = max(0, len(trading_dates) - n_days)
        sd_str = trading_dates[idx]

    if end_date:
        ed_str = end_date
    else:
        ed_str = trading_dates[-1]

    print(f"\n{'='*60}")
    print(f" ACOS 2.1 (Multi-Species) Replay [优化版 - 按月分块]")
    print(f" 范围: {sd_str} ~ {ed_str}")
    print(f"{'='*60}")

    # 调用优化版的 replay_acos21_mp (按月分块预计算, 含 DXQR/ZLCC 信号)
    result = replay_acos21_mp(sd_str, ed_str, chunk_months=3)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
    from sandbox.experiments.top20_store import merge_replay_result
    result = merge_replay_result(OUTPUT_PATH, result)

    # 添加上榜天数统计 (基于合并后的全量历史)
    from sandbox.experiments.reversal_species import add_listing_days
    try:
        result = add_listing_days(result)
    except Exception as e:
        print(f"  ⚠ 上榜天数计算失败 (不影响核心数据): {e}")

    result = result.sort(["date", "rank"])

    # 列顺序规范化 (只选择存在的列, 避免ColumnNotFoundError)
    preferred_cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
                      "is_new", "consecutive_days", "total_days"]
    existing_preferred = [c for c in preferred_cols if c in result.columns]
    extra_cols = [c for c in result.columns if c not in existing_preferred]
    result = result.select(existing_preferred + extra_cols)

    # 保存到 acos21_mp_top20.parquet (与 acos21-mp-replay 一致)
    result.write_parquet(str(OUTPUT_PATH))
    print(f"\n  保存至: {OUTPUT_PATH} ({len(result)} 行)")

    # 按年统计
    print(f"\n  按年统计:")
    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
        ])
        .sort("year")
    )
    print(year_stats)

    # 主导物种分布
    if "contributing_species" in result.columns:
        print(f"\n  主导物种分布:")
        sp_stats = (
            result.group_by("contributing_species")
            .agg([pl.len().alias("n_rows"), pl.col("score").mean().alias("avg_score")])
            .sort("n_rows", descending=True)
        )
        print(sp_stats)

    # DXQR/ZLCC 信号分布
    if "signal_type" in result.columns:
        print(f"\n  DXQR/ZLCC 信号分布:")
        sig_stats = (
            result.group_by("signal_type")
            .agg([pl.len().alias("n_rows"), pl.col("score").mean().alias("avg_score")])
            .sort("n_rows", descending=True)
        )
        print(sig_stats)

    print()
    return True


# ===== 实验 V4/V8 猎手因子 =====

# V4: 事件硬过滤 + 排名
_EXTREME_STRONG_EVENTS = [
    "j_EXTREME_HIGH", "rsi2_COLLAPSE", "rsi1_COLLAPSE",
    "rsi3_OVERBOUGHT", "k_OVERBOUGHT", "d_OVERBOUGHT", "adtm_EXHAUSTING",
]
_FALSE_SIGNAL_EVENTS = [
    "j_NEUTRAL", "rsi3_NEUTRAL", "jqd_STRONG", "rsi2_OVERBOUGHT",
    "rsi1_brk_70_up", "band_width_WIDE", "vol_NORMAL_to_SURGE",
]

# V8: 突破前夜特征（第三轮 IC 分析优化版）
# 优化前 Q5 T+5 win=0.4140; 优化后目标: win>0.50, 修复非线性
_PRE_STRONG_EVENTS = {
    # === 原正向事件 ===
    "rsi3_OVERBOUGHT": 2.0, "rsi3_NEUTRAL_to_OVERBOUGHT": 2.5,
    "dea_POSITIVE": 1.5, "dif_POSITIVE": 1.5, "bb_ABOVE": 1.5,
    "mavol5_RISING": 2.0, "mavol35_NEUTRAL": 1.0, "pdi_TRENDING": 1.5,
    "band_width_EXTREME": 1.0, "band_width_NORMALIZING": 1.0,
    "vol_x_mavol5_golden": 2.0, "mavol5_x_mavol35_golden": 2.5,
    "adtm_BULLISH": 1.0, "adtm_EXHAUSTING": 1.0, "adx_MODERATE": 1.0,
    "jqd_NEUTRAL": 0.8, "jsd_STRONG": 0.8, "jzd_STRONG": 0.8,
    "j_EXTREME_HIGH": 1.5, "k_OVERBOUGHT": 1.0,
    "adtm_BULLISH_to_EXHAUSTING": 1.5, "adtm_brk_0.5_up": 1.5,
    # === 第三轮 组合IC分析新增正向事件 (基于强组合发现) ===
    # mdi_WEAKENING ∩ vol_DRY: win=0.71 (n=31)
    "mdi_WEAKENING": 2.0,
    # vol_DRY ∩ dea_POSITIVE: win=0.70 (n=33)
    "vol_DRY": 2.5,
    # mavol5_x_mavol35_death: win=0.67 (n=21)
    "mavol5_x_mavol35_death": 1.5,
    # rsi2_brk_80_up ∩ d_brk_80_up: win=0.67 (n=51)
    "rsi2_brk_80_up": 1.5, "d_brk_80_up": 1.5, "d_NEUTRAL_to_OVERBOUGHT": 1.5,
    # rsi3_brk_70_up ∩ d_brk_80_up: win=0.65 (n=49)
    "rsi3_brk_70_up": 1.5,
    # zl1_NEGATIVE ∩ mavol35_NEUTRAL: win=0.63 (n=35) - 负向反转
    "zl1_NEGATIVE": 1.0,
    # adx_WEAK_to_MODERATE ∩ d_brk_80_up: win=0.80 (n=10)
    "adx_WEAK_to_MODERATE": 2.0,
    # rsi1_brk_70_down: win=0.75 (n=16) - 高位回落，反而强
    "rsi1_brk_70_down": 1.5,
    "rsi2_brk_70_down": 1.5,
}
_PRE_WEAK_EVENTS = {
    # === 原反向事件 ===
    "rsi3_NEUTRAL": -2.0, "rsi3_OVERSOLD": -2.0,
    "mavol35_FALLING": -1.5, "mavol5_FALLING": -1.5,
    "dea_NEGATIVE": -1.5, "dif_NEGATIVE": -1.5,
    "pdi_WEAKENING": -1.5, "bb_NEUTRAL": -1.0,
    "mdi_TRENDING": -1.0, "band_width_WIDE": -0.8,
    "band_width_EXPANDING": -0.8, "rsi2_OVERSOLD": -1.0,
    "rsi1_OVERSOLD": -1.0, "pdi_x_mdi_death": -1.5,
    "jqd_STRONG": -0.8,
    # === 第三轮 反向过滤事件新增 (基于 v8 选股池 IC 分析) ===
    # T+5 反向: rsi3_COLLAPSE ret=-0.0455, win=0.3537, p=0.000
    "rsi3_COLLAPSE": -3.0,
    # T+5 反向: vol_SURGE ret=-0.0165, win=0.43, p=0.015
    "vol_SURGE": -1.5,
    # T+5 反向: mavol35_RISING ret=-0.0157, p=0.005
    "mavol35_RISING": -1.5,
    # T+5 反向: rsi3_OVERBOUGHT_to_COLLAPSE ret=-0.0148
    "rsi3_OVERBOUGHT_to_COLLAPSE": -1.5,
    # T+10 反向: k_brk_50_up
    "k_brk_50_up": -1.0,
    # T+10 反向: zl2_brk_0_up
    "zl2_brk_0_up": -1.0,
    # T+10 反向: qd_x_sd_golden
    "qd_x_sd_golden": -1.0,
    # T+10 反向: rsi2_NEUTRAL_to_OVERBOUGHT
    "rsi2_NEUTRAL_to_OVERBOUGHT": -1.0,
    # T+10 反向: vol_NORMAL_to_SURGE
    "vol_NORMAL_to_SURGE": -1.5,
    # T+10 反向: cci_NEUTRAL_to_OVERBOUGHT
    "cci_NEUTRAL_to_OVERBOUGHT": -1.0,
}

# V8 SMX 策略A 过滤配置
# 来自 sandbox/experiments/july_reversal_v4/17_smx_fusion_validation.py 验证:
#   v8 原始:        avg_last -0.99%, big_dn 20.1%
#   v8 策略A 过滤:  avg_last -0.19% (+0.80%), big_dn 15.7% (-4.4%)
# 策略A: 排除 smx_slope_5 < -0.5 的股票 (生命线向下角度过大, 突破前夜信号易失败)
V8_SMX_FILTER_THRESHOLD = -0.5
_V8_SMX_CACHE = {"data": None, "path": None}
_V8_RET5D_CACHE = {"data": None, "path": None}


def _get_v8_smx_state():
    """加载全市场 SMX 状态 parquet (预计算), 用于 V8 策略A 过滤

    文件: sandbox/experiments/smx_state.parquet
    列: symbol, date, smx, smx_slope_5, smx_slope_3, smx_slope_5_prev,
        close_vs_smx, smx_turning_up, smx_turning_dn, smx_flat
    范围: 2022-01-04 ~ 2026-07-17 (1098天, 5208股票)

    Returns:
        pl.DataFrame or None (文件不存在时)
    """
    import polars as pl
    from pathlib import Path

    smx_path = PathGuard.get_project_root() / "sandbox" / "experiments" / "smx_state.parquet"
    if not smx_path.exists():
        return None
    if _V8_SMX_CACHE["path"] != str(smx_path):
        df = pl.read_parquet(str(smx_path))
        _V8_SMX_CACHE["data"] = df
        _V8_SMX_CACHE["path"] = str(smx_path)
    return _V8_SMX_CACHE["data"]


def _get_v8_ret5d_state():
    """加载全市场 ret_5d 状态 parquet (预计算), 用于 V8 ret_5d 惩罚

    文件: sandbox/experiments/ret_5d_state.parquet
    列: symbol, date, close, close_5d_ago, ret_5d
    范围: 2022-01-04 ~ 2026-07-17 (1098天, 5208股票)

    Returns:
        pl.DataFrame or None (文件不存在时)
    """
    import polars as pl
    from pathlib import Path

    ret5d_path = PathGuard.get_project_root() / "sandbox" / "experiments" / "ret_5d_state.parquet"
    if not ret5d_path.exists():
        return None
    if _V8_RET5D_CACHE["path"] != str(ret5d_path):
        df = pl.read_parquet(str(ret5d_path))
        _V8_RET5D_CACHE["data"] = df
        _V8_RET5D_CACHE["path"] = str(ret5d_path)
    return _V8_RET5D_CACHE["data"]


def _apply_v8_smx_filter(scored_df, date_key):
    """V8 SMX 策略A 后过滤: 先取top20, 再排除 smx_slope_5 < smx_slope_filter

    验证 (sandbox/experiments/july_reversal_v4/17_smx_fusion_validation.py):
      v8 原始 avg_last -0.99% → 策略A -0.19% (+0.80%)
      v8 原始 big_dn  20.1%  → 策略A 15.7%  (-4.4%)
      v8 原始 avg_n   20.0   → 策略A 11.5   (宁缺毋滥)

    逻辑 (后过滤, 与验证脚本一致):
      1. 从 scored_df 取 top 20 (scored_df 已按 score 降序)
      2. join SMX 状态, 排除 smx_slope_5 < smx_slope_filter 的股票
      3. smx_slope_5 为 null 的股票 (新上市等) 不排除
      4. 返回过滤后的结果 (可能少于 20 只, 宁缺毋滥)

    若 SMX 状态文件不存在或该日期无数据, 返回 top 20 (不过滤)
    """
    import polars as pl
    from datetime import date as date_type

    if scored_df is None or scored_df.is_empty():
        return scored_df

    # 自动进化参数: smx_slope_filter
    try:
        from sandbox.experiments.species_param_store import load_active_params
        smx_filter_threshold = load_active_params("v8").get("smx_slope_filter", V8_SMX_FILTER_THRESHOLD)
    except Exception:
        smx_filter_threshold = V8_SMX_FILTER_THRESHOLD

    # 1. 先取 top 20 (scored_df 已按 score 降序排序)
    top20 = scored_df.head(20)

    # 2. 加载 SMX 状态
    smx_state = _get_v8_smx_state()
    if smx_state is None:
        return top20

    try:
        date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    except Exception:
        return top20

    day_smx = smx_state.filter(pl.col("date") == date_val).select(["symbol", "smx_slope_5"])
    if day_smx.is_empty():
        return top20

    # 3. join 并排除 smx_slope_5 < smx_filter_threshold
    top20_with_smx = top20.join(day_smx, on="symbol", how="left")
    filtered = top20_with_smx.filter(
        pl.col("smx_slope_5").is_null() | (pl.col("smx_slope_5") >= smx_filter_threshold)
    )
    filtered = filtered.drop("smx_slope_5")

    if filtered.is_empty():
        return top20  # 兜底: 全部被过滤, 返回 top 20

    return filtered


def _predict_experiment_single(date_key: str, version: str):
    """实验V4/V8单日预测，输出全部评分结果"""
    import polars as pl
    from datetime import date as date_type
    from trainer.civilization.civilization_runtime import CivilizationRuntime
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    from engines.universe.symbol_name_map import SymbolNameMap

    cs_df = CivilizationRuntime._load_latest_cs(date_key)
    if cs_df is None or cs_df.is_empty():
        return None

    cs_df = CivilizationRuntime._filter_by_universe(cs_df, date_key)

    # 使用EnhancedEventEngine生成事件列（V4/V8需要）
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if 'code' in event_wide.columns and 'symbol' not in event_wide.columns:
        event_wide = event_wide.rename({'code': 'symbol'})
    ev_cols = [c for c in event_wide.columns if c not in ('date', 'symbol')]
    event_wide = event_wide.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols]
    )
    cs_df = cs_df.join(event_wide, on=['symbol', 'date'], how='left')

    if version == "v4":
        scored = _compute_v4_score(cs_df)
    else:
        scored = _compute_v8_score(cs_df)

    if scored is None:
        return None

    # V8 SMX 策略A 过滤: 排除 smx_slope_5 < smx_slope_filter 的股票
    # 验证: v8 avg_last -0.99% → -0.19% (+0.80%), big_dn 20.1% → 15.7% (-4.4%)
    if version == "v8":
        scored = _apply_v8_smx_filter(scored, date_key)
        if scored is None or scored.is_empty():
            return None

    if "name" not in scored.columns:
        name_map = SymbolNameMap.get_name_map()
        scored = scored.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    # 应用 DXQR/ZLCC 信号加分
    scored = _apply_dxqr_zlcc_to_exp(scored, date_key, "score")
    # 按更新后的 score 重新排序
    scored = scored.sort("score", descending=True)

    # 自动进化: 限制输出为 top_n (修复 v4 原实现未限制, 输出全部评分的 bug)
    try:
        from sandbox.experiments.species_param_store import load_active_params
        sp_key = "v4" if version == "v4" else "v8"
        top_n = load_active_params(sp_key).get("top_n", 20)
        if len(scored) > top_n:
            scored = scored.head(top_n)
    except Exception:
        pass

    return scored


def _compute_v4_score(cs_df):
    """V4: 事件硬过滤 + Hunter排名"""
    import polars as pl

    # 自动进化参数
    try:
        from sandbox.experiments.species_param_store import load_active_params
        v4_params = load_active_params("v4")
    except Exception:
        v4_params = {"false_signal_max": 2, "extreme_count_min": 1, "rank_weight": 0.7}
    false_signal_max = v4_params.get("false_signal_max", 2)
    extreme_count_min = v4_params.get("extreme_count_min", 1)
    rank_weight = v4_params.get("rank_weight", 0.7)
    extreme_weight = 1.0 - rank_weight

    HUNTER_WEIGHTS = {
        "ub": 1.5, "bb": 1.5, "band_width": 1.0,
        "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
        "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    }
    available_extreme = [e for e in _EXTREME_STRONG_EVENTS if e in cs_df.columns]
    if not available_extreme:
        return None
    extreme_sum = pl.lit(0.0)
    for e in available_extreme:
        extreme_sum = extreme_sum + pl.col(e).fill_null(0.0)
    cs_df = cs_df.with_columns(extreme_sum.alias('_extreme_count'))
    filtered = cs_df.filter(pl.col('_extreme_count') >= extreme_count_min)
    if len(filtered) < 5:
        filtered = cs_df
    available_false = [e for e in _FALSE_SIGNAL_EVENTS if e in filtered.columns]
    if available_false:
        false_sum = pl.lit(0.0)
        for e in available_false:
            false_sum = false_sum + pl.col(e).fill_null(0.0)
        filtered = filtered.with_columns(false_sum.alias('_false_count'))
        no_false = filtered.filter(pl.col('_false_count') < false_signal_max)
        if len(no_false) >= 20:
            filtered = no_false
    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in filtered.columns}
    if not avail:
        return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    hunter_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    scored = filtered.select([
        pl.col('symbol'),
        hunter_rank.alias('rank_score'),
        pl.col('_extreme_count').alias('extreme_count'),
    ]).with_columns(
        (pl.col('rank_score') * rank_weight + pl.col('extreme_count') * extreme_weight / max(len(available_extreme), 1)).alias('score')
    )
    return scored.sort('score', descending=True)


def _compute_v8_score(cs_df):
    """V8: 突破前夜特征 (原始评分, 不含 ret_5d 惩罚)

    注: ret_5d 惩罚已移除。验证表明 ret_5d 惩罚会使选股过度集中在
    smx_slope_5 > 1.0 的强向上股票 (97.8%), 导致 SMX 策略A 过滤失效
    (0% 股票 smx_slope_5 < -0.5), 且整体收益从 -0.99% 降至 -1.92%。
    保留原始评分以匹配 Strategy A 验证条件。
    """
    import polars as pl

    # 自动进化参数
    try:
        from sandbox.experiments.species_param_store import load_active_params
        v8_params = load_active_params("v8")
    except Exception:
        v8_params = {"factor_rank_w": 0.40, "strong_event_w": 0.40}
    factor_rank_w = v8_params.get("factor_rank_w", 0.40)
    strong_event_w = v8_params.get("strong_event_w", 0.40)
    weak_event_w = 1.0 - factor_rank_w - strong_event_w
    if weak_event_w < 0:
        weak_event_w = 0.20
        total = factor_rank_w + strong_event_w + weak_event_w
        factor_rank_w /= total
        strong_event_w /= total

    strong_score = pl.lit(0.0)
    for ev, w in _PRE_STRONG_EVENTS.items():
        if ev in cs_df.columns:
            strong_score = strong_score + pl.col(ev).fill_null(0.0) * w
    weak_score = pl.lit(0.0)
    for ev, w in _PRE_WEAK_EVENTS.items():
        if ev in cs_df.columns:
            weak_score = weak_score + pl.col(ev).fill_null(0.0) * abs(w)
    RANK_WEIGHTS = {
        "dea": 2.0, "dif": 2.0, "k": 1.5, "d": 1.5,
        "sd": 1.5, "zd": 1.5, "qd": 1.5, "j": 1.3,
        "adtm": 1.0, "vol": 0.8,
    }
    avail = {f: w for f, w in RANK_WEIGHTS.items() if f in cs_df.columns}
    if not avail:
        return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    factor_rank = pl.sum_horizontal(rank_exprs) / sum(w_list)
    total_strong_w = sum(_PRE_STRONG_EVENTS.values())
    total_weak_w = sum(abs(v) for v in _PRE_WEAK_EVENTS.values())
    scored = cs_df.select([
        pl.col('symbol'),
        factor_rank.alias('factor_rank'),
        (strong_score / total_strong_w).alias('strong_event'),
        (weak_score / total_weak_w).alias('weak_event'),
    ]).with_columns(
        pl.when(pl.col('weak_event').is_null()).then(0.0).otherwise(pl.col('weak_event')).alias('weak_event')
    ).with_columns(
        (pl.col('factor_rank') * factor_rank_w + pl.col('strong_event') * strong_event_w - pl.col('weak_event') * weak_event_w).alias('score')
    )
    return scored.sort('score', descending=True)


def _cmd_civilization_v4_predict(args):
    """实验V4: 事件硬过滤+Hunter排名预测"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap

    date_str = getattr(args, 'date', None)

    if date_str is None:
        # 从CS数据中获取最新日期
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"

    print(f"\n{'='*60}")
    print(_species_title("v4", "Predict", date_display))
    print(f"{'='*60}")

    scored = _predict_experiment_single(date_key, "v4")
    if scored is None:
        print("  ✗ 预测失败")
        return False

    symbols = scored["symbol"].to_list()
    scores = scored["score"].to_list()
    names = scored["name"].to_list() if "name" in scored.columns else [""] * len(symbols)

    # 保存到实验目录
    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)

    scored_rows = pl.DataFrame({
        "symbol": symbols,
        "name": names,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "species_id": ["SP_HUNTER_V4"] * len(symbols),
        "source": ["v4"] * len(symbols),
    })

    # 增量更新parquet文件
    output_path = exp_dir / "hunter_v4_top20.parquet"
    date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    row_to_append = scored_rows.with_columns(pl.lit(date_val).alias("date"))

    # 计算上榜天数 (基于已有历史 rank<=20, 排除当日)
    history, hist_dates = _build_exp_history(str(output_path), exclude_dates={date_key})
    is_new, consecutive, total = _compute_vanguard_listing_days(
        date_key, symbols, history, hist_dates
    )
    row_to_append = row_to_append.with_columns([
        pl.Series("is_new", is_new),
        pl.Series("consecutive_days", consecutive),
        pl.Series("total_days", total),
    ])

    if output_path.exists():
        combined = _safe_merge_predict(output_path, row_to_append, date_val)
    else:
        combined = row_to_append
    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(output_path))

    print(f"\n  预测结果 {len(symbols)} 只 (V4事件硬过滤+Hunter排名):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8} {'上榜':>10}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    for i in range(min(len(symbols), 20)):
        new_tag = " NEW" if is_new[i] else ""
        print(f"  {i+1:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f} {consecutive[i]}/{total[i]}{new_tag}")
    if len(symbols) > 20:
        print(f"  ... 共 {len(symbols)} 只，仅显示前20")

    print(f"\n  保存至: {output_path}")
    print()
    return True


def _cmd_civilization_v4_replay(args):
    """实验V4: 事件硬过滤+Hunter排名Replay"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    # 获取交易日列表
    trading_dates = []
    cs_base = PathGuard.get_cs_path("daily")
    for f in sorted(cs_base.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            dates = sorted(df["date"].unique().to_list())
            trading_dates.extend([str(d) for d in dates])
        except:
            pass
    trading_dates = sorted(set(trading_dates))

    if not trading_dates:
        print("  ✗ 无交易日数据")
        return False

    if start_date:
        sd_str = start_date.replace("-", "")
    else:
        sd_str = trading_dates[0]

    if end_date:
        ed_str = end_date.replace("-", "")
    else:
        ed_str = trading_dates[-1]

    replay_dates = [d for d in trading_dates if sd_str <= d.replace("-", "")[:8] <= ed_str.replace("-", "")[:8]]
    replay_keys = []
    for d in replay_dates:
        dk = d.replace("-", "")[:8]
        if len(dk) == 8:
            replay_keys.append(dk)

    print(f"\n{'='*60}")
    print(_species_title("v4", "Replay", f"{sd_str} ~ {ed_str}, {len(replay_keys)} 交易日"))
    print(f"{'='*60}")

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    name_map = SymbolNameMap.get_name_map()
    output_path = exp_dir / "hunter_v4_top20.parquet"

    # 预构建上榜历史 (排除 replay 范围, 因为会被重新生成)
    replay_keys_set = set(replay_keys)
    exp_history, exp_trading_dates = _build_exp_history(str(output_path), exclude_dates=replay_keys_set)

    n_success = 0
    n_fail = 0
    top20_list = []

    for i, date_key in enumerate(replay_keys):
        try:
            top20 = _predict_experiment_single(date_key, "v4")
            if top20 is None:
                n_fail += 1
                continue

            day_symbols = top20["symbol"].to_list()
            is_new, consecutive, total = _compute_vanguard_listing_days(
                date_key, day_symbols, exp_history, exp_trading_dates
            )

            date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
            row = top20.with_columns([
                pl.lit(date_val).alias("date"),
                pl.lit("SP_HUNTER_V4").alias("species_id"),
                pl.lit("v4").alias("source"),
                pl.Series("is_new", is_new),
                pl.Series("consecutive_days", consecutive),
                pl.Series("total_days", total),
            ])
            top20_list.append(row)
            n_success += 1

            # 将当日上榜记录加入历史, 供下一日使用
            for sym in day_symbols:
                if sym not in exp_history:
                    exp_history[sym] = set()
                exp_history[sym].add(date_key)
            exp_trading_dates.add(date_key)

            if (i + 1) % 50 == 0 or i == len(replay_keys) - 1:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key}")

        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key} FAILED: {e}")

    # 合并保存（增量：保留范围外的历史数据）
    if top20_list:
        new_data = pl.concat(top20_list, how="diagonal_relaxed")
        # 添加name列
        if "name" not in new_data.columns:
            new_data = new_data.with_columns(
                pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
            )
        # 添加rank列
        new_data = new_data.sort(["date", "score"], descending=[False, True])
        new_data = new_data.with_columns(
            pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
        )

        if output_path.exists():
            existing = pl.read_parquet(str(output_path))
            # 删除replay范围内的旧数据
            replay_date_vals = set()
            for dk in replay_keys:
                replay_date_vals.add(date_type(int(dk[:4]), int(dk[4:6]), int(dk[6:8])))
            existing = existing.filter(~pl.col("date").is_in(list(replay_date_vals)))
            combined = pl.concat([existing, new_data], how="diagonal_relaxed")
        else:
            combined = new_data
        cols = ["date", "symbol", "name", "rank", "score", "species_id", "source"]
        extra_cols = [c for c in combined.columns if c not in cols]
        combined = combined.select(cols + extra_cols)
        combined.write_parquet(str(output_path))
        print(f"\n  保存至: {output_path}")

    print(f"\n  完成: {n_success} 成功, {n_fail} 失败 / {len(replay_keys)} 天")
    print()
    return True


def _cmd_civilization_v8_predict(args):
    """实验V8: 突破前夜特征预测"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap

    date_str = getattr(args, 'date', None)

    if date_str is None:
        # 从CS数据中获取最新日期
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"

    print(f"\n{'='*60}")
    print(_species_title("v8", "Predict", date_display))
    print(f"{'='*60}")

    scored = _predict_experiment_single(date_key, "v8")
    if scored is None:
        print("  ✗ 预测失败")
        return False

    symbols = scored["symbol"].to_list()
    scores = scored["score"].to_list()
    names = scored["name"].to_list() if "name" in scored.columns else [""] * len(symbols)

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)

    scored_rows = pl.DataFrame({
        "symbol": symbols,
        "name": names,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "species_id": ["SP_HUNTER_V8"] * len(symbols),
        "source": ["v8"] * len(symbols),
    })

    output_path = exp_dir / "hunter_v8_top20.parquet"
    date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    row_to_append = scored_rows.with_columns(pl.lit(date_val).alias("date"))

    # 计算上榜天数 (基于已有历史 rank<=20, 排除当日)
    history, hist_dates = _build_exp_history(str(output_path), exclude_dates={date_key})
    is_new, consecutive, total = _compute_vanguard_listing_days(
        date_key, symbols, history, hist_dates
    )
    row_to_append = row_to_append.with_columns([
        pl.Series("is_new", is_new),
        pl.Series("consecutive_days", consecutive),
        pl.Series("total_days", total),
    ])

    if output_path.exists():
        combined = _safe_merge_predict(output_path, row_to_append, date_val)
    else:
        combined = row_to_append
    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(output_path))

    print(f"\n  预测结果 {len(symbols)} 只 (V8突破前夜特征):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8} {'上榜':>10}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    for i in range(min(len(symbols), 20)):
        new_tag = " NEW" if is_new[i] else ""
        print(f"  {i+1:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f} {consecutive[i]}/{total[i]}{new_tag}")
    if len(symbols) > 20:
        print(f"  ... 共 {len(symbols)} 只，仅显示前20")

    print(f"\n  保存至: {output_path}")
    print()
    return True


def _cmd_civilization_v8_replay(args):
    """实验V8: 突破前夜特征Replay"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    trading_dates = []
    cs_base = PathGuard.get_cs_path("daily")
    for f in sorted(cs_base.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            dates = sorted(df["date"].unique().to_list())
            trading_dates.extend([str(d) for d in dates])
        except:
            pass
    trading_dates = sorted(set(trading_dates))

    if not trading_dates:
        print("  ✗ 无交易日数据")
        return False

    if start_date:
        sd_str = start_date.replace("-", "")
    else:
        sd_str = trading_dates[0]

    if end_date:
        ed_str = end_date.replace("-", "")
    else:
        ed_str = trading_dates[-1]

    replay_dates = [d for d in trading_dates if sd_str <= d.replace("-", "")[:8] <= ed_str.replace("-", "")[:8]]
    replay_keys = []
    for d in replay_dates:
        dk = d.replace("-", "")[:8]
        if len(dk) == 8:
            replay_keys.append(dk)

    print(f"\n{'='*60}")
    print(_species_title("v8", "Replay", f"{sd_str} ~ {ed_str}, {len(replay_keys)} 交易日"))
    print(f"{'='*60}")

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    name_map = SymbolNameMap.get_name_map()
    output_path = exp_dir / "hunter_v8_top20.parquet"

    # 预构建上榜历史 (排除 replay 范围, 因为会被重新生成)
    replay_keys_set = set(replay_keys)
    exp_history, exp_trading_dates = _build_exp_history(str(output_path), exclude_dates=replay_keys_set)

    n_success = 0
    n_fail = 0
    top20_list = []

    for i, date_key in enumerate(replay_keys):
        try:
            top20 = _predict_experiment_single(date_key, "v8")
            if top20 is None:
                n_fail += 1
                continue

            day_symbols = top20["symbol"].to_list()
            is_new, consecutive, total = _compute_vanguard_listing_days(
                date_key, day_symbols, exp_history, exp_trading_dates
            )

            date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
            row = top20.with_columns([
                pl.lit(date_val).alias("date"),
                pl.lit("SP_HUNTER_V8").alias("species_id"),
                pl.lit("v8").alias("source"),
                pl.Series("is_new", is_new),
                pl.Series("consecutive_days", consecutive),
                pl.Series("total_days", total),
            ])
            top20_list.append(row)
            n_success += 1

            # 将当日上榜记录加入历史, 供下一日使用
            for sym in day_symbols:
                if sym not in exp_history:
                    exp_history[sym] = set()
                exp_history[sym].add(date_key)
            exp_trading_dates.add(date_key)

            if (i + 1) % 50 == 0 or i == len(replay_keys) - 1:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key}")

        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key} FAILED: {e}")

    if top20_list:
        new_data = pl.concat(top20_list, how="diagonal_relaxed")
        if "name" not in new_data.columns:
            new_data = new_data.with_columns(
                pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
            )
        new_data = new_data.sort(["date", "score"], descending=[False, True])
        new_data = new_data.with_columns(
            pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
        )

        if output_path.exists():
            existing = pl.read_parquet(str(output_path))
            # 删除replay范围内的旧数据
            replay_date_vals = set()
            for dk in replay_keys:
                replay_date_vals.add(date_type(int(dk[:4]), int(dk[4:6]), int(dk[6:8])))
            existing = existing.filter(~pl.col("date").is_in(list(replay_date_vals)))
            combined = pl.concat([existing, new_data], how="diagonal_relaxed")
        else:
            combined = new_data
        cols = ["date", "symbol", "name", "rank", "score", "species_id", "source"]
        extra_cols = [c for c in combined.columns if c not in cols]
        combined = combined.select(cols + extra_cols)
        combined.write_parquet(str(output_path))
        print(f"\n  保存至: {output_path}")

    print(f"\n  完成: {n_success} 成功, {n_fail} 失败 / {len(replay_keys)} 天")
    print()
    return True


# ===== 实验 Vanguard 先锋物种 =====

def _build_exp_history(parquet_path, exclude_dates=None):
    """从实验 parquet (V4/V8) 构建上榜历史, 仅基于 rank <= 20

    与 _build_vanguard_history 语义一致, 但额外过滤 rank <= 20,
    因为 V4/V8 parquet 包含全部排名行, 上榜天数只应基于 top20.

    Args:
        parquet_path: parquet 文件路径
        exclude_dates: 需要排除的日期集合 (YYYYMMDD 字符串)

    Returns:
        (history: {symbol: set(date_keys)}, trading_dates: set(date_keys))
    """
    import polars as pl
    import os

    history = {}
    trading_dates = set()
    exclude_set = exclude_dates or set()

    if not os.path.exists(parquet_path):
        return history, trading_dates

    try:
        df = pl.read_parquet(parquet_path, columns=["symbol", "date", "rank"])
        df = df.filter(pl.col("rank") <= 20)
        for row in df.iter_rows(named=True):
            sym = row["symbol"]
            d = row["date"]
            dk = str(d).replace("-", "")[:8]
            if dk in exclude_set:
                continue
            if sym not in history:
                history[sym] = set()
            history[sym].add(dk)
            trading_dates.add(dk)
    except Exception:
        pass

    return history, trading_dates


def _build_vanguard_history(parquet_path, exclude_dates=None):
    """从 vanguard_top20.parquet 构建上榜历史记录

    Args:
        parquet_path: vanguard_top20.parquet 路径
        exclude_dates: 需要排除的日期集合 (YYYYMMDD 字符串)

    Returns:
        (history: {symbol: set(date_keys)}, trading_dates: set(date_keys))
    """
    import polars as pl
    import os

    history = {}
    trading_dates = set()
    exclude_set = exclude_dates or set()

    if not os.path.exists(parquet_path):
        return history, trading_dates

    try:
        df = pl.read_parquet(parquet_path, columns=["symbol", "date"])
        for row in df.iter_rows(named=True):
            sym = row["symbol"]
            d = row["date"]
            dk = str(d).replace("-", "")[:8]
            if dk in exclude_set:
                continue
            if sym not in history:
                history[sym] = set()
            history[sym].add(dk)
            trading_dates.add(dk)
    except Exception:
        pass

    return history, trading_dates


def _compute_vanguard_listing_days(target_date_key, symbols, history, trading_dates):
    """从历史字典计算 Vanguard 上榜天数（与 _compute_listing_days 语义一致）

    Args:
        target_date_key: 当日日期 YYYYMMDD
        symbols: 当日预测的股票列表
        history: {symbol: set(date_keys)} 历史记录（不含当日）
        trading_dates: 所有交易日的集合（YYYYMMDD）

    Returns:
        (is_new_list, consecutive_list, total_list)
    """
    # 将当前日加入历史副本
    temp_history = {k: set(v) for k, v in history.items()}
    for sym in symbols:
        if sym not in temp_history:
            temp_history[sym] = set()
        temp_history[sym].add(target_date_key)

    all_dates = sorted(set(trading_dates) | {target_date_key})
    recent_dates = [d for d in all_dates if d <= target_date_key][-20:]

    is_new_list = []
    consecutive_list = []
    total_list = []

    for sym in symbols:
        hist = temp_history.get(sym, set())
        total = sum(1 for d in recent_dates if d in hist)
        consecutive = 0
        for d in reversed(recent_dates):
            if d in hist:
                consecutive += 1
            else:
                break
        is_new_list.append(total == 1)
        consecutive_list.append(consecutive)
        total_list.append(total)

    return is_new_list, consecutive_list, total_list


def _cmd_civilization_vanguard_predict(args):
    """实验 Vanguard (先锋突破前夜) 预测"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap
    from sandbox.experiments.vanguard_species import predict_vanguard, SPECIES_ID, SOURCE

    date_str = getattr(args, 'date', None)

    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"

    print(f"\n{'='*60}")
    print(_species_title("vanguard", "Predict", date_display))
    print(f"{'='*60}")

    scored = predict_vanguard(date_key, n=0)  # 0 = 全部
    if scored is None:
        print("  ✗ 预测失败")
        return False

    # 应用 DXQR/ZLCC 信号加分
    scored = _apply_dxqr_zlcc_to_exp(scored, date_key, "score")

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    output_path = exp_dir / "vanguard_top20.parquet"

    # 计算上榜天数（基于已有历史，排除当日）
    symbols_list = scored["symbol"].to_list()
    history, hist_dates = _build_vanguard_history(output_path, exclude_dates={date_key})
    is_new, consecutive, total = _compute_vanguard_listing_days(date_key, symbols_list, history, hist_dates)

    date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    row_to_append = scored.with_columns(pl.lit(date_val).alias("date"))
    # 重新计算 rank（按 score 降序）
    row_to_append = row_to_append.sort("score", descending=True)
    row_to_append = row_to_append.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).alias("rank")
    )
    # 附加上榜天数列
    row_to_append = row_to_append.with_columns([
        pl.Series("is_new", is_new),
        pl.Series("consecutive_days", consecutive),
        pl.Series("total_days", total),
    ])
    if output_path.exists():
        combined = _safe_merge_predict(output_path, row_to_append, date_val)
    else:
        combined = row_to_append
    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(output_path))

    symbols = scored["symbol"].to_list()
    names = scored["name"].to_list()
    scores = scored["score"].to_list()

    print(f"\n  预测结果 {len(symbols)} 只 (Vanguard先锋突破前夜):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8} {'上榜':>10}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    for i in range(min(len(symbols), 20)):
        new_tag = " NEW" if is_new[i] else ""
        print(f"  {i+1:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f} {consecutive[i]}/{total[i]}{new_tag}")
    if len(symbols) > 20:
        print(f"  ... 共 {len(symbols)} 只，仅显示前20")

    print(f"\n  保存至: {output_path}")
    print(f"  Web 页面切换至 🚀 Vanguard 数据源即可查看 {date_display} 的 Top20")
    print()
    return True


def _cmd_civilization_vanguard_replay(args):
    """实验 Vanguard (先锋突破前夜) Replay"""
    import polars as pl
    from datetime import date as date_type
    from engines.universe.symbol_name_map import SymbolNameMap
    from sandbox.experiments.vanguard_species import predict_vanguard, load_params as vanguard_load_params

    # 同步自动进化参数
    vanguard_load_params()

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    trading_dates = []
    cs_base = PathGuard.get_cs_path("daily")
    for f in sorted(cs_base.glob("**/data.parquet")):
        try:
            df = pl.read_parquet(str(f), columns=["date"])
            dates = sorted(df["date"].unique().to_list())
            trading_dates.extend([str(d) for d in dates])
        except Exception:
            pass
    trading_dates = sorted(set(trading_dates))

    if not trading_dates:
        print("  ✗ 无交易日数据")
        return False

    if start_date:
        sd_str = start_date.replace("-", "")
    else:
        sd_str = trading_dates[0]

    if end_date:
        ed_str = end_date.replace("-", "")
    else:
        ed_str = trading_dates[-1]

    replay_dates = [d for d in trading_dates if sd_str <= d.replace("-", "")[:8] <= ed_str.replace("-", "")[:8]]
    replay_keys = []
    for d in replay_dates:
        dk = d.replace("-", "")[:8]
        if len(dk) == 8:
            replay_keys.append(dk)

    print(f"\n{'='*60}")
    print(_species_title("vanguard", "Replay", f"{sd_str} ~ {ed_str}, {len(replay_keys)} 交易日"))
    print(f"{'='*60}")

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    name_map = SymbolNameMap.get_name_map()
    output_path = exp_dir / "vanguard_top20.parquet"

    # 预构建上榜历史（排除replay范围内的日期，因为会被重新生成）
    replay_keys_set = set(replay_keys)
    vg_history, vg_trading_dates = _build_vanguard_history(output_path, exclude_dates=replay_keys_set)

    n_success = 0
    n_fail = 0
    top20_list = []

    for i, date_key in enumerate(replay_keys):
        try:
            top20 = predict_vanguard(date_key, n=0)
            if top20 is None:
                n_fail += 1
                continue

            # 应用 DXQR/ZLCC 信号加分
            top20 = _apply_dxqr_zlcc_to_exp(top20, date_key, "score")

            # 计算上榜天数（基于已有历史 + 当日）
            day_symbols = top20["symbol"].to_list()
            is_new, consecutive, total = _compute_vanguard_listing_days(
                date_key, day_symbols, vg_history, vg_trading_dates
            )

            date_val = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
            row = top20.with_columns([
                pl.lit(date_val).alias("date"),
                pl.Series("is_new", is_new),
                pl.Series("consecutive_days", consecutive),
                pl.Series("total_days", total),
            ])
            top20_list.append(row)
            n_success += 1

            # 将当日上榜记录加入历史，供下一日使用
            for sym in day_symbols:
                if sym not in vg_history:
                    vg_history[sym] = set()
                vg_history[sym].add(date_key)
            vg_trading_dates.add(date_key)

            if (i + 1) % 50 == 0 or i == len(replay_keys) - 1:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key}")

        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [{i+1}/{len(replay_keys)}] {date_key} FAILED: {e}")

    if top20_list:
        new_data = pl.concat(top20_list, how="diagonal_relaxed")
        if "name" not in new_data.columns:
            new_data = new_data.with_columns(
                pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
            )
        new_data = new_data.sort(["date", "score"], descending=[False, True])
        new_data = new_data.with_columns(
            pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
        )

        output_path = exp_dir / "vanguard_top20.parquet"
        if output_path.exists():
            existing = pl.read_parquet(str(output_path))
            replay_date_vals = set()
            for dk in replay_keys:
                replay_date_vals.add(date_type(int(dk[:4]), int(dk[4:6]), int(dk[6:8])))
            existing = existing.filter(~pl.col("date").is_in(list(replay_date_vals)))
            combined = pl.concat([existing, new_data], how="diagonal_relaxed")
        else:
            combined = new_data
        cols = ["date", "symbol", "name", "rank", "score", "species_id", "source"]
        extra_cols = [c for c in combined.columns if c not in cols]
        combined = combined.select(cols + extra_cols)
        combined.write_parquet(str(output_path))
        print(f"\n  保存至: {output_path}")

    print(f"\n  完成: {n_success} 成功, {n_fail} 失败 / {len(replay_keys)} 天")
    print()
    return True


def _cmd_civilization_range_v11_predict(args):
    """实验 Range V1.1 (震荡物种) 单日预测

    用法: th civilization range-v11-predict [--date YYYY-MM-DD]
    每天数据更新后手动执行, 输出当日 Range V1.1 top20。

    Regime 状态仅作展示, 不阻断预测输出 (2026-07-08 修正):
      用户明确要求: "我从来没有要求输出预测有regime限制, 不管什么市场都要输出.
      训练过程是用震荡市场训练, 但是输出预测没有任何限制."
      Regime 检测仅用于显示当前市场状态, 无论 range/down/up 都正常输出 top20.
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.range_v11_species import (
        predict_range_v11, add_listing_days, save_top20,
    )
    from sandbox.experiments.regime_detector import RegimeDetector

    date_str = getattr(args, 'date', None)

    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_species_title("range-v11", "Predict", date_display))
    print(f"{'='*60}")

    # Regime 检测 (ZZ1000) — 仅展示市场状态, 不阻断预测
    try:
        regime = RegimeDetector.classify(target_dt)
        feat = RegimeDetector.get_features(target_dt)
        label = RegimeDetector.regime_label_cn(regime)
        print(f"  ZZ1000 Regime: {regime} ({label}) [仅展示, 不阻断预测]")
        print(f"    vol_20={feat['vol_20']:.2f}%, ret_5d={feat['ret_5d']:.2%}, "
              f"close_vs_ma20={feat['close_vs_ma20']:.2%}")
    except Exception as e:
        print(f"  ZZ1000 Regime: 检测失败 ({e}), 继续预测")

    # 预测 (无论 regime 如何都输出)
    scored = predict_range_v11(date_key, n=20)
    if scored is None or scored.is_empty():
        print("  ℹ 当日无符合条件的选股 (震荡物种无候选)")
        _write_empty_pick_marker("range_v11", date_display, reason="no_candidates")
        return True

    exp_dir = PathGuard.get_project_root() / "sandbox" / "experiments"
    PathGuard.ensure_dir(exp_dir)
    output_path = exp_dir / "range_v11_top20.parquet"

    # 合并到已有 parquet (替换当日数据)
    if output_path.exists():
        combined = _safe_merge_predict(output_path, scored, target_dt)
    else:
        combined = scored

    # 重算上榜天数
    combined = add_listing_days(combined)
    combined = combined.sort(["date", "rank"])

    # 列顺序 (与 v4/v8 一致)
    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in combined.columns if c not in cols]
    combined = combined.select(cols + extra_cols)
    combined.write_parquet(str(output_path))

    # 打印 top20
    symbols = scored["symbol"].to_list()
    names = scored["name"].to_list()
    scores = scored["score"].to_list()
    ranks = scored["rank"].to_list()

    print(f"\n  预测结果 {len(symbols)} 只 (Range V1.1 震荡物种):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8}")
    for i in range(min(len(symbols), 20)):
        print(f"  {ranks[i]:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f}")

    print(f"\n  保存至: {output_path}")
    print(f"  Web 实验页面切换至 Range v1.1 即可查看 {date_display} 的 Top20")
    print()
    return True


def _cmd_civilization_range_v11_replay(args):
    """实验 Range V1.1 (震荡物种) 全量 Replay

    用法: th civilization range-v11-replay [--start-date 2022-01-01] [--end-date 2026-07-07]
    对 2022-2026 所有交易日进行 replay, 无论 regime 如何都输出 top20.
    Regime 仅作展示 (2026-07-08 修正): 不再过滤非 range 市场, 处理全部交易日.
    """
    import polars as pl
    from sandbox.experiments.range_v11_species import (
        replay_range_v11, add_listing_days, save_top20, OUTPUT_DIR as RANGE_V11_OUTPUT_DIR,
    )

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    print(f"\n{'='*60}")
    print(_species_title("range-v11", "Replay"))
    print(f"{'='*60}")

    result = replay_range_v11(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
    from sandbox.experiments.top20_store import merge_replay_result
    range_v11_path = RANGE_V11_OUTPUT_DIR / "range_v11_top20.parquet"
    result = merge_replay_result(range_v11_path, result)

    # 添加上榜天数 (基于合并后的全量历史)
    print(f"\n  计算上榜天数统计...")
    result = add_listing_days(result)

    # 列顺序
    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in result.columns if c not in cols]
    result = result.select(cols + extra_cols)
    result = result.sort(["date", "rank"])

    # 保存
    save_top20(result)

    # 统计
    n_new = result.filter(pl.col("is_new")).height
    avg_consec = result["consecutive_days"].mean()
    avg_total = result["total_days"].mean()
    print(f"\n  上榜天数统计:")
    print(f"    首次上榜: {n_new}/{len(result)} ({n_new/len(result)*100:.1f}%)")
    print(f"    平均连续上榜: {avg_consec:.1f} 天")
    print(f"    平均总上榜: {avg_total:.1f} 天")

    # 按年统计
    print(f"\n  按年统计:")
    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
            pl.col("is_new").sum().alias("n_new"),
        ])
        .sort("year")
    )
    print(year_stats)

    print(f"\n  Web 实验页面切换至 Range v1.1 即可查看全量 replay Top20")
    print()
    return True


def _cmd_civilization_acos21_mp_predict(args):
    """实验 ACOS 2.1-MP (多周期增强) 单日预测

    用法: th civilization acos21-mp-predict [--date YYYY-MM-DD] [--n 20]
    在 ACOS 2.1 的 4 物种融合框架上, 引入 Range V1.1 多周期事件加权增强。
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.acos21_mp_species import predict_acos21_mp, OUTPUT_PATH

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_species_title("acos21-mp", "Predict", date_display))
    print(f"{'='*60}")

    result = predict_acos21_mp(date_key, n=n)
    if result is None or result.is_empty():
        print("  ℹ 当日无符合条件的选股 (ACOS 2.1-MP 多物种均无候选)")
        _write_empty_pick_marker("v21", date_display, reason="no_candidates")
        return True

    # 保存/合并
    if OUTPUT_PATH.exists():
        combined = _safe_merge_predict(OUTPUT_PATH, result, target_dt)
    else:
        combined = result

    # 计算上榜天数 (predict_acos21_mp 返回占位值, 此处统一计算)
    from sandbox.experiments.reversal_species import add_listing_days
    try:
        combined = add_listing_days(combined)
    except Exception as e:
        print(f"  ⚠ 上榜天数计算失败: {e}")

    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(OUTPUT_PATH))

    # 打印 top20
    print(f"\n  预测结果 {len(result)} 只 (ACOS 2.1-MP):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<12} {'评分':>8} {'主导物种':<15} {'环境':<10}")
    print(f"  {'─'*4} {'─'*10} {'─'*12} {'─'*8} {'─'*15} {'─'*10}")
    for r in result.iter_rows(named=True):
        print(f"  {r['rank']:<4} {r['symbol']:<10} {r['name']:<12} {r['score']:>8.4f} "
              f"{r['contributing_species']:<15} {r['regime']:<10}")

    print(f"\n  保存至: {OUTPUT_PATH}")
    print()
    return True


def _cmd_civilization_acos21_mp_replay(args):
    """实验 ACOS 2.1-MP (多周期增强) 全量 Replay

    用法: th civilization acos21-mp-replay [--start-date 2025-01-01] [--end-date 2026-07-03]
    对 2025-2026 所有交易日进行 replay, 输出 top20。
    """
    import polars as pl
    from sandbox.experiments.acos21_mp_species import replay_acos21_mp, OUTPUT_PATH

    start_date = getattr(args, 'start_date', None) or "2025-01-01"
    end_date = getattr(args, 'end_date', None) or "2026-07-03"

    print(f"\n{'='*60}")
    print(_species_title("acos21-mp", "Replay"))
    print(f"{'='*60}")

    result = replay_acos21_mp(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 计算上榜天数 (is_new / consecutive_days / total_days)
    from sandbox.experiments.vtype_species import add_listing_days
    print(f"\n  计算上榜天数...")
    result = add_listing_days(result)

    result = result.sort(["date", "rank"])

    # 按年统计
    print(f"\n  按年统计:")
    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
        ])
        .sort("year")
    )
    print(year_stats)

    # 主导物种分布
    print(f"\n  主导物种分布:")
    sp_stats = (
        result.group_by("contributing_species")
        .agg([pl.len().alias("n_rows"), pl.col("score").mean().alias("avg_score")])
        .sort("n_rows", descending=True)
    )
    print(sp_stats)

    print(f"\n  保存至: {OUTPUT_PATH}")
    print()
    return True


def _cmd_civilization_acos21_mp_wf_predict(args):
    """实验 ACOS 2.1-MP Walkforward (v2 4项改进) 单日预测

    用法: th civilization acos21-mp-wf-predict [--date YYYY-MM-DD] [--n 20]
    基于 v2 walkforward IC (消除前瞻偏差), 4 项改进:
      1. 跨窗口 IC 一致性筛选
      2. 动态 MP_WEIGHT (Confidence-Adaptive)
      3. 低质量降级 (Quality Gating)
      4. Regime-Aware 权重
    需先预计算 IC 缓存: python3 sandbox/experiments/acos21_mp_wf_species.py --precompute
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.acos21_mp_wf_species import (
        predict_acos21_mp_wf, WF_PRODUCTION_OUTPUT_PATH, WF_IC_CACHE_PATH,
    )

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无CS数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_species_title("acos21-mp", "Walkforward Predict", date_display))
    print(f"{'='*60}")

    if not WF_IC_CACHE_PATH.exists():
        print(f"  ✗ IC 缓存不存在: {WF_IC_CACHE_PATH}")
        print(f"  请先运行: python3 sandbox/experiments/acos21_mp_wf_species.py --precompute")
        return False

    result = predict_acos21_mp_wf(date_key, n=n)
    if result is None or result.is_empty():
        print("  ✗ 预测失败")
        return False

    # 保存/合并
    if WF_PRODUCTION_OUTPUT_PATH.exists():
        combined = _safe_merge_predict(WF_PRODUCTION_OUTPUT_PATH, result, target_dt)
    else:
        combined = result

    combined = combined.sort(["date", "rank"])
    combined.write_parquet(str(WF_PRODUCTION_OUTPUT_PATH))

    # 打印 top20
    print(f"\n  预测结果 {len(result)} 只 (ACOS 2.1-MP Walkforward):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<12} {'评分':>8} {'主导物种':<15} {'环境':<10}")
    print(f"  {'─'*4} {'─'*10} {'─'*12} {'─'*8} {'─'*15} {'─'*10}")
    for r in result.iter_rows(named=True):
        print(f"  {r['rank']:<4} {r['symbol']:<10} {r['name']:<12} {r['score']:>8.4f} "
              f"{r['contributing_species']:<15} {r['regime']:<10}")

    print(f"\n  保存至: {WF_PRODUCTION_OUTPUT_PATH}")
    print()
    return True


def _cmd_civilization_acos21_mp_wf_replay(args):
    """实验 ACOS 2.1-MP Walkforward (v2 4项改进) 全量 Replay

    用法: th civilization acos21-mp-wf-replay [--start-date 2025-01-01] [--end-date 2026-07-03]
    基于 v2 walkforward IC, 对指定日期范围进行 replay。
    """
    from sandbox.experiments.acos21_mp_wf_species import (
        replay_acos21_mp_wf, WF_IC_CACHE_PATH,
    )

    start_date = getattr(args, 'start_date', None) or "2025-01-01"
    end_date = getattr(args, 'end_date', None) or "2026-07-03"

    print(f"\n{'='*60}")
    print(_species_title("acos21-mp", "Walkforward Replay"))
    print(f"{'='*60}")

    if not WF_IC_CACHE_PATH.exists():
        print(f"  ✗ IC 缓存不存在: {WF_IC_CACHE_PATH}")
        print(f"  请先运行: python3 sandbox/experiments/acos21_mp_wf_species.py --precompute")
        return False

    result = replay_acos21_mp_wf(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    print()
    return True


def _cmd_civilization_cross_mp_predict(args):
    """实验 跨周期物种 (Cross-Period, 日线+60min 协同) 单日预测

    用法: th civilization cross-mp-predict [--date YYYY-MM-DD] [--n 20]
    基于 4 动量/突破物种 + 64 筛选 combo (Phase 6/7, V2 多均线趋势检测 MA5/10/20/30/60/135),
    用当日最新特征生成 Top20。
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.cross_mp_species import predict_cross_mp, OUTPUT_PATH

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    if date_str is None:
        # 默认取最新交易日
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df_d = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df_d["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无 CS 数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    # YYYY-MM-DD → YYYYMMDD
    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_species_title("cross-mp", "Predict", date_display))
    print(f"{'='*60}")

    result = predict_cross_mp(date_key, n=n)
    if result is None or result.is_empty():
        print("  ℹ 当日无符合条件的选股 (跨周期物种无候选)")
        _write_empty_pick_marker("cross_mp", date_display, reason="no_candidates")
        return True

    # 合并到 OUTPUT_PATH (覆盖当日)
    if OUTPUT_PATH.exists():
        combined = _safe_merge_predict(OUTPUT_PATH, result, target_dt)
    else:
        combined = result
    # 计算上榜天数 (predict 阶段统一计算, 避免占位值)
    from sandbox.experiments.reversal_species import add_listing_days
    try:
        combined = add_listing_days(combined)
    except Exception as e:
        print(f"  ⚠ 上榜天数计算失败: {e}")
    combined = combined.sort(["date", "rank"])
    PathGuard.ensure_dir(OUTPUT_PATH.parent)
    combined.write_parquet(str(OUTPUT_PATH))

    # 打印 top20
    print(f"\n  Top20 (目标日期 {date_display}):")
    print(f"  {'rank':>4} {'symbol':>10} {'name':<12} {'score':>10} {'species_id':<14} {'sub_species_id':<22} {'new':>5} {'consec':>7} {'total':>7}")
    print(f"  {'-'*4} {'-'*10} {'-'*12} {'-'*10} {'-'*14} {'-'*22} {'-'*5} {'-'*7} {'-'*7}")
    for r in result.head(n).iter_rows(named=True):
        is_new_tag = "✓" if r.get("is_new", False) else " "
        sub_sp = r.get('sub_species_id', '')
        print(f"  {r['rank']:>4} {r['symbol']:>10} {r.get('name',''):<12} "
              f"{r['score']:>10.4f} {r['species_id']:<14} {sub_sp:<22} {is_new_tag:>5} "
              f"{r.get('consecutive_days',1):>7} {r.get('total_days',1):>7}")

    # 子策略分布 (cross_mp 是元物种, 内部融合 4 个子策略)
    group_col = "sub_species_id" if "sub_species_id" in result.columns else "species_id"
    sp_dist = result.group_by(group_col).agg(
        pl.len().alias("n"),
        pl.col("score").mean().alias("avg_score"),
    ).sort("n", descending=True)
    print(f"\n  子策略分布 (物种: {result['species_id'].unique().to_list()[0] if 'species_id' in result.columns else 'N/A'}):")
    print(sp_dist)

    print(f"\n  保存: {OUTPUT_PATH}")
    print()
    return True


def _cmd_civilization_cross_mp_replay(args):
    """实验 跨周期物种 (Cross-Period, 日线+60min 协同) 全量 Replay

    用法: th civilization cross-mp-replay [--start-date 2022-01-01] [--end-date 2026-07-07]
    按月分块处理, 控制内存。结果写入 sandbox/experiments/cross_mp_top20.parquet。
    """
    from sandbox.experiments.cross_mp_species import replay_cross_mp, OUTPUT_PATH

    start_date = getattr(args, 'start_date', None) or "2022-01-01"
    end_date = getattr(args, 'end_date', None) or "2026-07-07"

    print(f"\n{'='*60}")
    print(_species_title("cross-mp", "Replay", f"{start_date} ~ {end_date}"))
    print(f"{'='*60}")

    result = replay_cross_mp(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 主导子策略分布 (cross_mp 是元物种, species_id 统一为 SP_CROSS_MP)
    group_col = "sub_species_id" if "sub_species_id" in result.columns else "species_id"
    print(f"\n  主导子策略分布 (全期, 物种: {result['species_id'].unique().to_list()[0] if 'species_id' in result.columns else 'N/A'}):")
    sp_dist = result.group_by(group_col).agg(
        pl.len().alias("n"),
        pl.col("score").mean().alias("avg_score"),
        pl.col("is_new").mean().alias("new_rate"),
    ).sort("n", descending=True)
    print(sp_dist)

    # 最新交易日 top20
    latest_date = result["date"].max()
    print(f"\n  最新交易日 ({latest_date}) Top20:")
    latest = result.filter(pl.col("date") == latest_date).head(20)
    print(f"  {'rank':>4} {'symbol':>10} {'name':<12} {'score':>10} {'species_id':<14} {'sub_species_id':<22} {'new':>5} {'consec':>7} {'total':>7}")
    print(f"  {'-'*4} {'-'*10} {'-'*12} {'-'*10} {'-'*14} {'-'*22} {'-'*5} {'-'*7} {'-'*7}")
    for r in latest.iter_rows(named=True):
        is_new_tag = "✓" if r.get("is_new", False) else " "
        sub_sp = r.get('sub_species_id', '')
        print(f"  {r['rank']:>4} {r['symbol']:>10} {r.get('name',''):<12} "
              f"{r['score']:>10.4f} {r['species_id']:<14} {sub_sp:<22} {is_new_tag:>5} "
              f"{r.get('consecutive_days',1):>7} {r.get('total_days',1):>7}")

    print(f"\n  保存: {OUTPUT_PATH}")
    print()
    return True


def _cmd_civilization_reversal_predict(args):
    """实验 逆势物种 (Reversal) 单日预测

    用法: th civilization reversal-predict [--date YYYY-MM-DD]
    V6d: V5g 硬过滤 (V4-l + SMX生命线 + 大角度惩罚) + 强共振 OR 硬过滤 + 加权
         (mdi_el OR rsi1_eh OR jzd_tdn 至少触发一个).
    评分公式 -rp_60d + rp_5d - max(0, abs(smx_slope_5)-0.3)*3 + 1.5*mdi_el + 1.0*rsi1_eh + 0.8*jzd_tdn.
    特性: 宁缺毋滥, 候选数随市场状态自然波动 (部分日期可能少于20只或无候选).
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.reversal_species import (
        predict_reversal, add_listing_days,
        OUTPUT_PATH as REVERSAL_OUTPUT_PATH,
    )

    date_str = getattr(args, 'date', None)
    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df_d = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df_d["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无 CS 数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_civ_title("reversal", "Predict", date_display))
    print(f"{'='*60}")
    print(f"  V6d: V5g (V4-l+SMX) + 强共振 OR 硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权")
    print(f"  评分: -rp_60d + rp_5d - max(0,abs(s5)-0.3)*3 + 1.5*mdi_el + 1.0*rsi1_eh + 0.8*jzd_tdn")
    print(f"  特性: 宁缺毋滥, 候选数随市场状态自然波动 (部分日期可能少于20只或无候选)")

    try:
        scored = predict_reversal(date_key, n=20)
    except Exception as e:
        print(f"  ℹ 当日预测遇到异常，视为无符合条件的选股 (逆势物种宁缺毋滥特性): {e}")
        _write_empty_pick_marker("reversal", date_display, reason="no_candidates")
        return True
    if scored is None or scored.is_empty():
        print("  ℹ 当日无符合条件的选股 (逆势物种宁缺毋滥特性)")
        _write_empty_pick_marker("reversal", date_display, reason="no_candidates")
        return True

    if REVERSAL_OUTPUT_PATH.exists():
        combined = _safe_merge_predict(REVERSAL_OUTPUT_PATH, scored, target_dt)
    else:
        combined = scored

    combined = add_listing_days(combined)
    combined = combined.sort(["date", "rank"])

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in combined.columns if c not in cols]
    combined = combined.select(cols + extra_cols)
    PathGuard.ensure_dir(REVERSAL_OUTPUT_PATH.parent)
    combined.write_parquet(str(REVERSAL_OUTPUT_PATH))

    symbols = scored["symbol"].to_list()
    names = scored["name"].to_list()
    scores = scored["score"].to_list()
    ranks = scored["rank"].to_list()

    print(f"\n  预测结果 {len(symbols)} 只 (逆势物种):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8}")
    for i in range(min(len(symbols), 20)):
        print(f"  {ranks[i]:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f}")

    print(f"\n  保存至: {REVERSAL_OUTPUT_PATH}")
    print(f"  Web 实验页面切换至 逆势 即可查看 {date_display} 的 Top20")
    print()
    return True


def _cmd_civilization_reversal_replay(args):
    """实验 逆势物种 (Reversal) 全量 Replay

    用法: th civilization reversal-replay [--start-date 2022-01-01] [--end-date 2026-07-17]
    """
    import polars as pl
    from sandbox.experiments.reversal_species import (
        replay_reversal, add_listing_days, save_top20,
        OUTPUT_PATH as REVERSAL_OUTPUT_PATH,
    )

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    print(f"\n{'='*60}")
    print(_species_title("reversal", "Replay"))
    print(f"{'='*60}")
    print(f"  V6d: V5g (V4-l+SMX) + 强共振 OR 硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权")
    print(f"  评分: -rp_60d + rp_5d - max(0,abs(s5)-0.3)*3 + 1.5*mdi_el + 1.0*rsi1_eh + 0.8*jzd_tdn")
    print(f"  特性: 宁缺毋滥, 候选数随市场状态自然波动 (部分日期可能少于20只或无候选)")

    result = replay_reversal(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
    from sandbox.experiments.top20_store import merge_replay_result
    result = merge_replay_result(REVERSAL_OUTPUT_PATH, result)

    print(f"\n  计算上榜天数统计...")
    result = add_listing_days(result)

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in result.columns if c not in cols]
    result = result.select(cols + extra_cols)
    result = result.sort(["date", "rank"])

    save_top20(result, REVERSAL_OUTPUT_PATH)

    n_new = result.filter(pl.col("is_new")).height
    avg_consec = result["consecutive_days"].mean()
    print(f"\n  上榜天数统计:")
    print(f"    首次上榜: {n_new}/{len(result)} ({n_new/len(result)*100:.1f}%)")
    print(f"    平均连续上榜: {avg_consec:.1f} 天")

    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
        ])
        .sort("year")
    )
    print(f"\n  按年统计:")
    print(year_stats)

    print(f"\n  Web 实验页面切换至 逆势 即可查看全量 replay Top20")
    print()
    return True


def _cmd_civilization_smart_gated_predict(args):
    """实验 Smart-Gated 物种 V6 (Regime-Gated 物种融合) 单日预测

    用法: th civilization smart-gated-predict [--date YYYY-MM-DD]
    V6 = V1 + bear 严格化 (bear regime 只用 reversal 不补充).
    根据当日 market regime (bull/sideways/bear/panic) 切换不同物种组合:
      bull/sideways: primary=cross_mp, secondary=vtype/v2/reversal
      bear:          primary=reversal, secondary=[] (严格, 0 picks > 劣质 picks)
      panic:         primary=reversal, secondary=vtype/cross_mp
    永久禁用: v8/v4/vanguard (全 regime 跑输 random).
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.smart_gated_species import (
        predict_smart_gated, add_listing_days,
        OUTPUT_PATH as SMART_GATED_OUTPUT_PATH,
    )

    date_str = getattr(args, 'date', None)
    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df_d = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df_d["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无 CS 数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_species_title("smart-gated", "Predict", date_display))
    print(f"{'='*60}")
    print(f"  V6 = V1 + bear 严格化 (bear regime 只用 reversal 不补充)")
    print(f"  bull/sideways: primary=cross_mp, secondary=vtype/v2/reversal")
    print(f"  bear:          primary=reversal, secondary=[] (严格, 0 picks > 劣质 picks)")
    print(f"  panic:         primary=reversal, secondary=vtype/cross_mp")
    print(f"  永久禁用: v8/v4/vanguard (全 regime 跑输 random)")

    scored = predict_smart_gated(date_key, n=20)
    if scored is None or scored.is_empty():
        print("  ℹ 当日无符合条件的选股 (可能 bear regime 且 reversal 无候选, Smart-Gated V6 严格策略)")
        _write_empty_pick_marker("smart_gated", date_display, reason="bear_strict")
        return True

    if SMART_GATED_OUTPUT_PATH.exists():
        combined = _safe_merge_predict(SMART_GATED_OUTPUT_PATH, scored, target_dt)
    else:
        combined = scored

    combined = add_listing_days(combined)
    combined = combined.sort(["date", "rank"])

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in combined.columns if c not in cols]
    combined = combined.select(cols + extra_cols)
    PathGuard.ensure_dir(SMART_GATED_OUTPUT_PATH.parent)
    combined.write_parquet(str(SMART_GATED_OUTPUT_PATH))

    symbols = scored["symbol"].to_list()
    names = scored["name"].to_list()
    scores = scored["score"].to_list()
    ranks = scored["rank"].to_list()
    sources = scored["source"].to_list() if "source" in scored.columns else [""] * len(symbols)

    print(f"\n  预测结果 {len(symbols)} 只 (Smart-Gated V6, source=实际子物种):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8} {'来源':<10}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    for i in range(min(len(symbols), 20)):
        print(f"  {ranks[i]:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f} {sources[i]:<10}")

    print(f"\n  保存至: {SMART_GATED_OUTPUT_PATH}")
    print(f"  Web 实验页面切换至 智能门控 即可查看 {date_display} 的 Top20")
    print()
    return True


def _cmd_civilization_smart_gated_replay(args):
    """实验 Smart-Gated 物种 V6 (Regime-Gated 物种融合) 全量 Replay

    用法: th civilization smart-gated-replay [--start-date 2022-01-01] [--end-date 2026-07-17]
    """
    import polars as pl
    from sandbox.experiments.smart_gated_species import (
        replay_smart_gated, add_listing_days, save_top20,
        OUTPUT_PATH as SMART_GATED_OUTPUT_PATH,
    )

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    print(f"\n{'='*60}")
    print(_species_title("smart-gated", "Replay"))
    print(f"{'='*60}")
    print(f"  V6 = V1 + bear 严格化 (bear regime 只用 reversal 不补充)")
    print(f"  bull/sideways: primary=cross_mp, secondary=vtype/v2/reversal")
    print(f"  bear:          primary=reversal, secondary=[] (严格, 0 picks > 劣质 picks)")
    print(f"  panic:         primary=reversal, secondary=vtype/cross_mp")
    print(f"  永久禁用: v8/v4/vanguard (全 regime 跑输 random)")

    result = replay_smart_gated(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
    from sandbox.experiments.top20_store import merge_replay_result
    result = merge_replay_result(SMART_GATED_OUTPUT_PATH, result)

    print(f"\n  计算上榜天数统计...")
    result = add_listing_days(result)

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in result.columns if c not in cols]
    result = result.select(cols + extra_cols)
    result = result.sort(["date", "rank"])

    save_top20(result, SMART_GATED_OUTPUT_PATH)

    n_new = result.filter(pl.col("is_new")).height
    avg_consec = result["consecutive_days"].mean()
    print(f"\n  上榜天数统计:")
    print(f"    首次上榜: {n_new}/{len(result)} ({n_new/len(result)*100:.1f}%)")
    print(f"    平均连续上榜: {avg_consec:.1f} 天")

    # 来源物种分布
    print(f"\n  来源物种分布:")
    sp_dist = (
        result.group_by("source")
        .agg([
            pl.len().alias("n"),
            (pl.len() / result.height * 100).round(2).alias("pct"),
        ])
        .sort("n", descending=True)
    )
    print(sp_dist)

    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
        ])
        .sort("year")
    )
    print(f"\n  按年统计:")
    print(year_stats)

    print(f"\n  Web 实验页面切换至 智能门控 即可查看全量 replay Top20")
    print()
    return True


# ================================================================
# 物种自动进化 (规则驱动参数优化)
# ================================================================

def _cmd_civilization_evolve_params(args):
    """物种自动进化 — 基于T+3/T+5/T+10真实收益反馈, 规则驱动优化物种参数

    用法:
      th civilization evolve-params [--species vtype,range_v11] [--top-n 2]
                                    [--window 20] [--horizon 5]
                                    [--dry-run] [--verify]

    模式:
      1. 指定物种: --species vtype,range_v11
      2. 自动最差: --top-n 2 (按 mean_ret 升序取最差 N 个)

    规则集:
      vtype:     low_win_rate / high_big_dn / neg_mean_ret / positive_perf / too_few_samples
      range_v11: low_win_rate / high_big_dn / neg_mean_ret / positive_perf / too_few_samples

    参数存储:
      storage/species_params/active/{species}.json     # 当前激活参数
      storage/species_params/history/{species}_{ts}.json  # 优化历史

    示例:
      # 自动优化最差 2 个物种 (基于最近 20 日 T+5 反馈)
      th civilization evolve-params --top-n 2 --window 20 --horizon 5

      # 仅优化 vtype, 不写入 (试运行)
      th civilization evolve-params --species vtype --dry-run

      # 优化并重新 replay 验证效果 (耗时)
      th civilization evolve-params --species vtype,range_v11 --verify
    """
    from sandbox.experiments.species_optimizer import SpeciesOptimizer

    species_arg = getattr(args, 'species', None)
    top_n = getattr(args, 'top_n', 2)
    window = getattr(args, 'window', 20)
    horizon = getattr(args, 'horizon', 5)
    dry_run = getattr(args, 'dry_run', False)
    verify = getattr(args, 'verify', False)

    print(f"\n{'='*80}")
    print(f" 物种自动进化 — 规则驱动参数优化")
    print(f"{'='*80}")
    print(f"  模式: {'指定物种' if species_arg else '自动最差'}")
    print(f"  评估窗口: 最近 {window} 日, T+{horizon} 收益")
    print(f"  写入模式: {'dry-run (不保存)' if dry_run else '保存激活参数 + 历史'}")
    print(f"  验证 replay: {'是 (耗时)' if verify else '否'}")

    opt = SpeciesOptimizer()

    if species_arg:
        species_list = [s.strip() for s in species_arg.split(",") if s.strip()]
        results = opt.optimize_multiple(
            species_list, window, horizon,
            dry_run=dry_run, verify=verify,
        )
    else:
        results = opt.optimize_worst_species(
            top_n=top_n, window=window, horizon=horizon,
            dry_run=dry_run, verify=verify,
        )

    # 汇总
    print(f"\n{'='*80}")
    print(f" 优化汇总")
    print(f"{'='*80}")
    n_saved = 0
    n_improved = 0
    for r in results:
        if "error" in r:
            print(f"  {r.get('species','?')}: ✗ {r['error']}")
            continue
        saved_mark = "✓ saved" if r.get("saved") else "dry-run"
        n_rules = len(r.get("rules_applied", []))
        print(f"  {r['species']}: 触发 {n_rules} 条规则 [{saved_mark}]")
        if r.get("verification"):
            v = r["verification"]
            improved_mark = "✓ improved" if v.get("improved") else "✗ no improvement"
            print(f"    验证: Δmean_ret={v['improvement']:+.4f} [{improved_mark}]")
            if v.get("improved"):
                n_improved += 1
        if r.get("saved"):
            n_saved += 1

    print(f"\n  总结: {n_saved}/{len(results)} 物种已保存参数, {n_improved} 物种验证改进")
    print(f"  后续: 运行 'th civilization vtype-replay' / 'th civilization range-v11-replay' "
          f"以新参数重生成 top20.parquet")
    print()
    return True


def _cmd_civilization_show_params(args):
    """查看物种当前激活参数

    用法:
      th civilization show-params [--species vtype]
    """
    from sandbox.experiments.species_param_store import print_active_params
    species = getattr(args, 'species', None)
    print_active_params(species)
    return True


def _cmd_civilization_params_history(args):
    """查看物种优化历史

    用法:
      th civilization params-history [--species vtype] [--limit 10]
    """
    from sandbox.experiments.species_param_store import print_history
    species = getattr(args, 'species', None)
    limit = getattr(args, 'limit', 10)
    print_history(species, limit)
    return True


def _cmd_civilization_rollback_params(args):
    """回滚物种参数到上一次优化前的状态

    用法:
      th civilization rollback-params --species vtype
    """
    from sandbox.experiments.species_param_store import rollback_to_previous
    species = getattr(args, 'species', None)
    if not species:
        print("  ✗ --species 必填")
        return False

    print(f"\n{'='*60}")
    print(f" 回滚物种参数: {species}")
    print(f"{'='*60}")

    old_params = rollback_to_previous(species)
    if old_params is None:
        print(f"  ✗ 无历史可回滚 (物种 {species} 从未优化过)")
        return False

    print(f"  ✓ 已回滚到上一次参数:")
    for k, v in old_params.items():
        print(f"    {k}: {v}")
    print(f"\n  后续: 运行 'th civilization {species}-replay' 以回滚后的参数重生成 top20")
    return True


def _cmd_civilization_vtype_predict(args):
    """实验 V型反转物种 V7 (V-type Reversal V7) 单日预测

    用法: th civilization vtype-predict [--date YYYY-MM-DD]
    V7 (2026-07-29): 基于拐点研究的状态变化条件 + V6多维度评分 + DXQR/ZLCC信号.
    基础过滤: pre_ret_5d <= -5% (回撤) AND daily_ret > 3% (反弹启动) AND pre_ret_20d <= -10% (回撤深度)
    V7 状态变化硬过滤 (基于2022-2026真反转vs假反转拐点研究):
      - vol[today] < vol[prev1]: 缩量反弹 (区分度-10.4%)
      - zl1[today] > zl1[prev1]: 日线ZL1翻转向上 (区分度+8.6%)
      - m_jqd[today] < m_jqd[prev1]: 60min JQD空头动能减弱 (区分度-10.4%)
      - close > 3: 排除垃圾股
    V7 评分: V6 z-score(m_sd + d_jsd + m_zl1 - 0.5*close) + 状态变化加分(zl2↑/jqd↓/m_zl12↑)
    DXQR/ZLCC 信号: 强正信号加分 + 过滤信号减分
    验证 (V7 vs V6, 2022-2026): mean +2.47% vs +1.23%, win 56.2% vs 52.8%, up>5% 29.7% vs 24.2%.
    """
    import polars as pl
    from datetime import date as date_type
    from sandbox.experiments.vtype_species import (
        predict_vtype, add_listing_days, save_top20,
        OUTPUT_PATH as VTYPE_OUTPUT_PATH,
    )

    date_str = getattr(args, 'date', None)

    if date_str is None:
        cs_base = PathGuard.get_cs_path("daily")
        trading_dates = []
        for f in sorted(cs_base.glob("**/data.parquet")):
            try:
                df_d = pl.read_parquet(str(f), columns=["date"])
                trading_dates.extend([str(d) for d in df_d["date"].unique().to_list()])
            except Exception:
                pass
        if not trading_dates:
            print("  ✗ 无 CS 数据")
            return False
        date_str = sorted(set(trading_dates))[-1]

    date_key = date_str.replace("-", "")
    date_display = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:8]}"
    target_dt = date_type(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    print(f"\n{'='*60}")
    print(_civ_title("vtype", "Predict", date_display))
    print(f"{'='*60}")
    print(f"  V7: 拐点研究状态变化条件 + V6多维度评分 + DXQR/ZLCC 信号加分")
    print(f"  基础过滤: pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%")
    print(f"  V7 状态变化: vol↓(缩量反弹) AND zl1↑(日线ZL1翻转) AND m_jqd↓(60min JQD减弱)")
    print(f"  V7 价格过滤: close > 3 (排除垃圾股)")
    print(f"  V7 评分: z(m_sd) + z(d_jsd) + z(m_zl1) - 0.5*z(close) + 状态加分(zl2↑/jqd↓/m_zl12↑)")
    print(f"  DXQR/ZLCC 信号: 强正信号 +0.12, 中等正信号 +0.05~0.07, 过滤信号 -0.05~-0.06")

    scored = predict_vtype(date_key, n=20)
    if scored is None or scored.is_empty():
        print("  ℹ 当日无符合条件的选股（V型反转物种宁缺毋滥特性）")
        _write_empty_pick_marker("vtype", date_display, reason="no_candidates")
        return True

    # 合并到已有 parquet (替换当日)
    if VTYPE_OUTPUT_PATH.exists():
        combined = _safe_merge_predict(VTYPE_OUTPUT_PATH, scored, target_dt)
    else:
        combined = scored

    combined = add_listing_days(combined)
    combined = combined.sort(["date", "rank"])

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in combined.columns if c not in cols]
    combined = combined.select(cols + extra_cols)
    PathGuard.ensure_dir(VTYPE_OUTPUT_PATH.parent)
    combined.write_parquet(str(VTYPE_OUTPUT_PATH))

    # 打印 top20
    symbols = scored["symbol"].to_list()
    names = scored["name"].to_list()
    scores = scored["score"].to_list()
    ranks = scored["rank"].to_list()

    print(f"\n  预测结果 {len(symbols)} 只 (V型反转物种):")
    print(f"  {'#':<4} {'代码':<10} {'名称':<10} {'评分':>8}")
    print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*8}")
    for i in range(min(len(symbols), 20)):
        print(f"  {ranks[i]:<4} {symbols[i]:<10} {names[i]:<10} {scores[i]:>8.4f}")

    print(f"\n  保存至: {VTYPE_OUTPUT_PATH}")
    print(f"  Web 实验页面切换至 V型反转 即可查看 {date_display} 的 Top20")
    print()
    return True


def _cmd_civilization_vtype_replay(args):
    """实验 V型反转物种 V7 (V-type Reversal V7) 全量 Replay

    用法: th civilization vtype-replay [--start-date 2022-01-01] [--end-date 2026-07-17]
    V7 (2026-07-29): 基于拐点研究的状态变化条件 + V6多维度评分 + DXQR/ZLCC信号.
    基础过滤 + 回撤深度过滤(pre_ret_20d<=-10%) + V7状态变化过滤(vol↓+zl1↑+m_jqd↓) + V7评分 + DXQR/ZLCC信号.
    对 2022-2026 所有交易日按月分块进行 replay, 输出每日 top20。
    """
    import polars as pl
    from sandbox.experiments.vtype_species import (
        replay_vtype, add_listing_days, save_top20,
        OUTPUT_PATH as VTYPE_OUTPUT_PATH,
    )

    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    print(f"\n{'='*60}")
    print(_species_title("vtype", "Replay"))
    print(f"{'='*60}")
    print(f"  V7: 拐点研究状态变化条件 + V6多维度评分 + DXQR/ZLCC 信号加分")
    print(f"  基础过滤: pre_ret_5d <= -5% AND daily_ret > 3% AND pre_ret_20d <= -10%")
    print(f"  V7 状态变化: vol↓(缩量反弹) AND zl1↑(日线ZL1翻转) AND m_jqd↓(60min JQD减弱)")
    print(f"  V7 价格过滤: close > 3 (排除垃圾股)")
    print(f"  V7 评分: z(m_sd) + z(d_jsd) + z(m_zl1) - 0.5*z(close) + 状态加分(zl2↑/jqd↓/m_zl12↑)")
    print(f"  DXQR/ZLCC 信号: 强正信号 +0.12, 中等正信号 +0.05~0.07, 过滤信号 -0.05~-0.06")

    result = replay_vtype(start_date, end_date)

    if result.is_empty():
        print("\n  ✗ 无 replay 数据生成")
        return False

    # 增量合并: 仅替换本次 replay 日期段, 保留其余历史数据 (避免全量覆盖清空历史)
    from sandbox.experiments.top20_store import merge_replay_result
    result = merge_replay_result(VTYPE_OUTPUT_PATH, result)

    # 添加上榜天数 (基于合并后的全量历史)
    print(f"\n  计算上榜天数统计...")
    result = add_listing_days(result)

    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days"]
    extra_cols = [c for c in result.columns if c not in cols]
    result = result.select(cols + extra_cols)
    result = result.sort(["date", "rank"])

    save_top20(result, VTYPE_OUTPUT_PATH)

    # 统计
    n_new = result.filter(pl.col("is_new")).height
    avg_consec = result["consecutive_days"].mean()
    avg_total = result["total_days"].mean()
    print(f"\n  上榜天数统计:")
    print(f"    首次上榜: {n_new}/{len(result)} ({n_new/len(result)*100:.1f}%)")
    print(f"    平均连续上榜: {avg_consec:.1f} 天")
    print(f"    平均总上榜: {avg_total:.1f} 天")

    # 按年统计
    print(f"\n  按年统计:")
    result = result.with_columns(pl.col("date").dt.year().alias("year"))
    year_stats = (
        result.group_by("year")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
            pl.col("is_new").sum().alias("n_new"),
        ])
        .sort("year")
    )
    print(year_stats)

    print(f"\n  Web 实验页面切换至 V型反转 即可查看全量 replay Top20")
    print()
    return True


def _cmd_civilization_v2_drift():
    """ACOS 2.1-7: Reality Drift Monitor"""
    from trainer.reality.reality_monitor import RealityMonitor

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-7: Reality Drift Monitor")
    print(f"{'='*60}")

    drift = RealityMonitor.check_drift()

    print(f"  状态: {drift.get('drift_status', 'unknown')}")
    strategy_drift = drift.get("strategy_drift", {})
    if strategy_drift:
        print(f"\n  {'策略':<15} {'HitRate':>10} {'状态':>10}")
        print(f"  {'─'*15} {'─'*10} {'─'*10}")
        for strategy, info in strategy_drift.items():
            hr = info.get("hit_rate", 0)
            status = info.get("status", "unknown")
            print(f"  {strategy:<15} {hr:>10.1%} {status:>10}")

    print()
    return True


def cmd_civilization(args):
    """ACOS统一文明调度"""
    action = getattr(args, 'action', None)
    if action == "top20":
        return _cmd_civilization_top20(args)
    elif action == "snapshot":
        return _cmd_civilization_snapshot(args)
    elif action == "snapshot-rebuild":
        return _cmd_civilization_snapshot_rebuild()
    elif action == "rebuild":
        return _cmd_civilization_rebuild()
    elif action == "validate":
        return _cmd_civilization_validate(args)
    elif action == "genesis":
        return _cmd_civilization_genesis()
    elif action == "evolve":
        return _cmd_civilization_evolve()
    elif action == "retrain":
        return _cmd_civilization_retrain()
    elif action == "ga-evolve":
        return _cmd_civilization_ga_evolve(args)
    elif action == "ga-status":
        return _cmd_civilization_ga_status()
    elif action == "validate-alpha":
        return _cmd_civilization_validate_alpha()
    elif action == "attribution":
        return _cmd_civilization_attribution()
    elif action == "acos-run":
        return _cmd_civilization_acos_run(args)
    elif action == "acos-context":
        return _cmd_civilization_acos_context()
    elif action == "acos-embryo":
        return _cmd_civilization_acos_embryo(args)
    elif action == "acos-species":
        return _cmd_civilization_acos_species()
    elif action == "acos-niche":
        return _cmd_civilization_acos_niche()
    elif action == "acos-meta":
        return _cmd_civilization_acos_meta(args)
    elif action == "acos-top20":
        return _cmd_civilization_acos_top20(args)
    elif action == "acos-status":
        return _cmd_civilization_acos_status()
    elif action == "v2-event":
        return _cmd_civilization_v2_event(args)
    elif action == "v2-critical":
        return _cmd_civilization_v2_critical(args)
    elif action == "v2-propagation":
        return _cmd_civilization_v2_propagation(args)
    elif action == "v2-combo":
        return _cmd_civilization_v2_combo(args)
    elif action == "v2-slice":
        return _cmd_civilization_v2_slice(args)
    elif action == "v2-genome":
        return _cmd_civilization_v2_genome(args)
    elif action == "v2-embryo":
        return _cmd_civilization_v2_embryo(args)
    elif action == "v2-species":
        return _cmd_civilization_v2_species(args)
    elif action == "v2-niche":
        return _cmd_civilization_v2_niche(args)
    elif action == "v2-allocate":
        return _cmd_civilization_v2_allocate(args)
    elif action == "v2-reality":
        return _cmd_civilization_v2_reality(args)
    elif action == "v2-evolve":
        return _cmd_civilization_v2_evolve()
    elif action == "v2-status":
        return _cmd_civilization_v2_status()
    elif action == "v2-genesis":
        return _cmd_civilization_v2_genesis()
    elif action == "v2-predict":
        return _cmd_civilization_v2_predict(args)
    elif action == "v2-runtime":
        return _cmd_civilization_v2_runtime(args)
    elif action == "v2-replay":
        return _cmd_civilization_v2_replay(args)
    elif action == "v2-drift":
        return _cmd_civilization_v2_drift()
    elif action == "v21-predict":
        return _cmd_civilization_v21_predict(args)
    elif action == "v21-replay":
        return _cmd_civilization_v21_replay(args)
    elif action == "v4-predict":
        return _cmd_civilization_v4_predict(args)
    elif action == "v4-replay":
        return _cmd_civilization_v4_replay(args)
    elif action == "v8-predict":
        return _cmd_civilization_v8_predict(args)
    elif action == "v8-replay":
        return _cmd_civilization_v8_replay(args)
    elif action == "vanguard-predict":
        return _cmd_civilization_vanguard_predict(args)
    elif action == "vanguard-replay":
        return _cmd_civilization_vanguard_replay(args)
    elif action == "range-v11-predict":
        return _cmd_civilization_range_v11_predict(args)
    elif action == "range-v11-replay":
        return _cmd_civilization_range_v11_replay(args)
    elif action == "acos21-mp-predict":
        return _cmd_civilization_acos21_mp_predict(args)
    elif action == "acos21-mp-replay":
        return _cmd_civilization_acos21_mp_replay(args)
    elif action == "acos21-mp-wf-predict":
        return _cmd_civilization_acos21_mp_wf_predict(args)
    elif action == "acos21-mp-wf-replay":
        return _cmd_civilization_acos21_mp_wf_replay(args)
    elif action == "cross-mp-predict":
        return _cmd_civilization_cross_mp_predict(args)
    elif action == "cross-mp-replay":
        return _cmd_civilization_cross_mp_replay(args)
    elif action == "vtype-predict":
        return _cmd_civilization_vtype_predict(args)
    elif action == "vtype-replay":
        return _cmd_civilization_vtype_replay(args)
    elif action == "reversal-predict":
        return _cmd_civilization_reversal_predict(args)
    elif action == "reversal-replay":
        return _cmd_civilization_reversal_replay(args)
    elif action == "smart-gated-predict":
        return _cmd_civilization_smart_gated_predict(args)
    elif action == "smart-gated-replay":
        return _cmd_civilization_smart_gated_replay(args)
    elif action == "evolve-params":
        return _cmd_civilization_evolve_params(args)
    elif action == "show-params":
        return _cmd_civilization_show_params(args)
    elif action == "params-history":
        return _cmd_civilization_params_history(args)
    elif action == "rollback-params":
        return _cmd_civilization_rollback_params(args)
    else:
        print("  用法: th civilization top20 [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization snapshot [--date YYYY-MM-DD]")
        print("        th civilization snapshot-rebuild")
        print("        th civilization rebuild")
        print("        th civilization validate [--date YYYY-MM-DD]")
        print("        th civilization genesis")
        print("        th civilization evolve")
        print("        th civilization retrain")
        print("        th civilization ga-evolve [--pop-size 30] [--generations 20] [--apply]")
        print("        th civilization ga-status")
        print("        th civilization validate-alpha")
        print("        th civilization attribution")
        print("  Alpha文明OS (V1):")
        print("        th civilization acos-run [--embryos 5000]")
        print("        th civilization acos-context")
        print("        th civilization acos-embryo [--embryos 5000]")
        print("        th civilization acos-species")
        print("        th civilization acos-niche")
        print("        th civilization acos-meta [--generations 15]")
        print("        th civilization acos-top20 [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization acos-status")
        print("  ACOS 2.1 V2:")
        print("        th civilization v2-event build/stats")
        print("        th civilization v2-critical build/stats")
        print("        th civilization v2-propagation build/stats")
        print("        th civilization v2-combo discover/stats")
        print("        th civilization v2-slice build/query [--date YYYY-MM-DD]")
        print("        th civilization v2-genome build/evaluate/mutate/stats")
        print("        th civilization v2-embryo generate/evaluate/select/mutate/stats [--n 500]")
        print("        th civilization v2-species discover/list/monitor")
        print("        th civilization v2-niche discover/list/query [--date YYYY-MM-DD]")
        print("        th civilization v2-allocate [--date YYYY-MM-DD]")
        print("        th civilization v2-reality record/score/feedback [--date YYYY-MM-DD]")
        print("        th civilization v2-evolve")
        print("        th civilization v2-status")
        print("        th civilization v2-genesis")
        print("        th civilization v2-runtime [--date YYYY-MM-DD]")
        print("        th civilization v2-drift")
        print("  ACOS v2 (Hunter因子排名):")
        print("        th civilization v2-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization v2-replay [--n-days 40] [--start-date 2026-01-05] [--end-date 2026-06-10]")
        print("  ACOS 2.1 (多物种动态分配):")
        print("        th civilization v21-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization v21-replay [--n-days 40] [--start-date 2026-01-05] [--end-date 2026-06-10]")
        print("  实验 V4/V8 (事件驱动猎手因子):")
        print("        th civilization v4-predict [--date YYYY-MM-DD]")
        print("        th civilization v4-replay [--start-date 2022-01-04] [--end-date 2026-06-18]")
        print("        th civilization v8-predict [--date YYYY-MM-DD]")
        print("        th civilization v8-replay [--start-date 2022-01-04] [--end-date 2026-06-18]")
        print("  实验 Vanguard (先锋排名动量, 提前预测):")
        print("        th civilization vanguard-predict [--date YYYY-MM-DD]")
        print("        th civilization vanguard-replay [--start-date 2026-01-05] [--end-date 2026-06-26]")
        print("  实验 Range V1.1 (震荡物种, 118事件 K=70):")
        print("        th civilization range-v11-predict [--date YYYY-MM-DD]")
        print("        th civilization range-v11-replay [--start-date 2022-01-01] [--end-date 2026-07-02]")
        print("  实验 ACOS 2.1-MP (多周期增强):")
        print("        th civilization acos21-mp-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization acos21-mp-replay [--start-date 2025-01-01] [--end-date 2026-07-03]")
        print("  实验 ACOS 2.1-MP Walkforward (v2 4项改进, 消除前瞻偏差):")
        print("        th civilization acos21-mp-wf-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization acos21-mp-wf-replay [--start-date 2025-01-01] [--end-date 2026-07-03]")
        print("  实验 跨周期物种 (Cross-Period, 日线+60min 协同, 4 动量/突破物种, V2 多均线趋势检测):")
        print("        th civilization cross-mp-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization cross-mp-replay [--start-date 2022-01-01] [--end-date 2026-07-07]")
        print("  实验 V型反转物种 V6 (V-type Reversal V6, 多维度z-score评分+硬过滤+DXQR/ZLCC信号):")
        print("        th civilization vtype-predict [--date YYYY-MM-DD]")
        print("        th civilization vtype-replay [--start-date 2022-01-01] [--end-date 2026-07-17]")
        print("  实验 逆势物种 (Reversal V6d, V5g+SMX+33因子强共振OR硬过滤+加权, 宁缺毋滥, 长期可用):")
        print("        th civilization reversal-predict [--date YYYY-MM-DD]")
        print("        th civilization reversal-replay [--start-date 2022-01-01] [--end-date 2026-07-17]")
        print("  实验 Smart-Gated 物种 V6 (Regime-Gated 物种融合, bear regime 严格只用 reversal):")
        print("        th civilization smart-gated-predict [--date YYYY-MM-DD]")
        print("        th civilization smart-gated-replay [--start-date 2022-01-01] [--end-date 2026-07-17]")
        print("  物种自动进化 (规则驱动参数优化, 基于T+N真实收益反馈):")
        print("        th civilization evolve-params [--species vtype,range_v11] [--top-n 2] [--window 20] [--horizon 5] [--dry-run] [--verify]")
        print("        th civilization show-params [--species vtype]")
        print("        th civilization params-history [--species vtype] [--limit 10]")
        print("        th civilization rollback-params --species vtype")
        return True


def _cmd_civilization_top20(args):
    """ACOS唯一文明Top20"""
    from engines.acos.civilization_allocator import CivilizationAllocator
    from engines.universe.symbol_name_map import SymbolNameMap

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    if date_str is None:
        from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
        cs_df = EvaluationPipeline._load_cs_data()
        drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
        if drop_cols:
            cs_df = cs_df.drop(drop_cols)
        dates = sorted(cs_df["date"].unique().to_list())
        if not dates:
            print("  ✗ 无CS数据")
            return False
        date_str = str(dates[-1])

    result = CivilizationAllocator.build_top20(date_str, n=n)
    snap = result.snapshot

    regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
    risk_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}
    core_w = snap.civilization_allocation.get("core_weight", 0.6)
    hunter_w = snap.civilization_allocation.get("hunter_weight", 0.4)

    print(f"\n{'='*90}")
    print(f" ACOS Civilization Top20 — {date_str}")
    print(f"{'='*90}")
    print(f"  Regime: {regime_name_map.get(snap.market_regime, snap.market_regime)}  |  "
          f"Risk: {risk_name_map.get(snap.risk_appetite, snap.risk_appetite)} "
          f"(confidence={snap.confidence:.0%})  |  Style: {snap.style}")
    print(f"  Theme: {snap.lead_theme}" + (f" + {snap.secondary_theme}" if snap.secondary_theme else ""))
    print(f"  文明分配: Core={core_w:.0%} Hunter={hunter_w:.0%}  |  Breadth={snap.breadth:.0%}")

    if result.theme_exposure:
        theme_str = "  ".join(f"{t}={w:.0%}" for t, w in result.theme_exposure.items())
        print(f"  主题暴露: {theme_str}")
    if result.size_exposure:
        size_name_map = {"micro_cap": "微盘", "small_cap": "小盘", "mid_cap": "中盘", "large_cap": "大盘", "mega_cap": "超大盘"}
        size_str = "  ".join(f"{size_name_map.get(s, s)}={w:.0%}" for s, w in result.size_exposure.items())
        print(f"  市值暴露: {size_str}")

    print(f"\n  {'#':>3}  {'代码':>8}  {'名称':>10}  {'Alpha':>8}  {'市值':>6}  {'行业':>10}  {'主题':>15}  {'PE':>8}  {'ROE':>6}")
    print(f"  {'─'*3}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*6}  {'─'*10}  {'─'*15}  {'─'*8}  {'─'*6}")

    for r in result.data:
        size_name_map = {"mega_cap": "超大盘", "large_cap": "大盘", "mid_cap": "中盘", "small_cap": "小盘", "micro_cap": "微盘"}
        size_label = size_name_map.get(r.get("size_class", ""), r.get("size_class", "-"))
        pe_str = f"{r['pe_ttm']:.1f}" if r.get("pe_ttm") is not None else "-"
        roe_str = f"{r['roe']:.1f}%" if r.get("roe") is not None else "-"
        print(f"  {r['rank']:>3}  {r['symbol']:>8}  {r.get('name',''):>10}  {r['score']:>8.4f}  "
              f"{size_label:>6}  {r.get('industry','-'):>10}  {r.get('top_themes','-'):>15}  "
              f"{pe_str:>8}  {roe_str:>6}")

    try:
        from web.web_cache import save_civilization_top20, save_civilization_snapshot
        save_civilization_top20(date_str, result.to_dict())
        try:
            from engines.acos.market_snapshot import MarketSnapshotEngine
            snap_obj = MarketSnapshotEngine.build(date_str)
            save_civilization_snapshot(date_str, snap_obj.to_dict())
        except Exception:
            pass
        print(f"  ✓ Web缓存已更新")
    except Exception as e:
        print(f"  ⚠ Web缓存更新失败: {e}")

    print()
    return True


def _cmd_civilization_snapshot(args):
    """ACOS MarketSnapshot"""
    from engines.acos.market_snapshot import MarketSnapshotEngine

    date_str = getattr(args, 'date', None)
    if date_str is None:
        from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
        cs_df = EvaluationPipeline._load_cs_data()
        drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
        if drop_cols:
            cs_df = cs_df.drop(drop_cols)
        dates = sorted(cs_df["date"].unique().to_list())
        if not dates:
            print("  ✗ 无CS数据")
            return False
        date_str = str(dates[-1])

    snapshot = MarketSnapshotEngine.build(date_str)

    regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
    risk_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}

    print(f"\n{'='*60}")
    print(f" ACOS Market Snapshot — {date_str}")
    print(f"{'='*60}")
    print(f"  Regime:         {regime_name_map.get(snapshot.market_regime, snapshot.market_regime)}")
    print(f"  Risk Appetite:  {risk_name_map.get(snapshot.risk_appetite, snapshot.risk_appetite)} "
          f"(score={snapshot.risk_score:.3f}, confidence={snapshot.confidence:.0%})")
    print(f"  Style:          {snapshot.style}")
    print(f"  Lead Theme:     {snapshot.lead_theme}")
    print(f"  Secondary:      {snapshot.secondary_theme}")
    print(f"  Breadth:        {snapshot.breadth:.0%}")
    print(f"  Core/Hunter:    {snapshot.civilization_allocation.get('core_weight', 0.6):.0%} / "
          f"{snapshot.civilization_allocation.get('hunter_weight', 0.4):.0%}")

    if snapshot.risk_vector:
        print(f"\n  Risk Vector:")
        for k, v in snapshot.risk_vector.items():
            bar = "█" * int(abs(v) * 20)
            sign = "+" if v > 0 else ""
            print(f"    {k:>20}: {sign}{v:.3f} {bar}")

    if snapshot.species_weights:
        print(f"\n  Species Weights:")
        for sid, w in sorted(snapshot.species_weights.items(), key=lambda x: -x[1]):
            print(f"    {sid:>24}: {w:.1%}")

    print()
    return True


def _cmd_civilization_snapshot_rebuild():
    """重建MarketSnapshot历史"""
    from engines.acos.market_snapshot import MarketSnapshotEngine

    print(f"\n{'='*60}")
    print(f" Market Snapshot History Rebuild")
    print(f"{'='*60}")

    result = MarketSnapshotEngine.rebuild_history()

    n_dates = result.get("n_dates", 0)
    date_range = result.get("date_range", ("", ""))
    print(f"  ✓ 构建完成: {n_dates} 个Snapshot")
    if date_range[0]:
        print(f"  日期范围: {date_range[0]} ~ {date_range[1]}")
    print(f"  保存到: storage/market/market_snapshot_history.parquet")
    print()
    return n_dates > 0


def _cmd_civilization_rebuild():
    """重建Civilization Allocation"""
    from engines.acos.civilization_allocator import CivilizationAllocator

    print(f"\n{'='*60}")
    print(f" Civilization Allocation Rebuild")
    print(f"{'='*60}")

    result = CivilizationAllocator.rebuild()

    status = result.get("status", "error")
    if status == "ok":
        n_combos = result.get("n_combos", 0)
        n_days = result.get("n_days_total", 0)
        print(f"  ✓ 重建完成: {n_combos} 个(regime, risk, style)组合")
        print(f"  总天数: {n_days}")
        print(f"  保存到: storage/ecology/civilization_allocation.parquet")
    else:
        print(f"  ✗ 重建失败: {result.get('message', 'unknown')}")
    print()
    return status == "ok"


def _cmd_civilization_validate(args):
    """验证Civilization Top20"""
    from engines.acos.civilization_allocator import CivilizationAllocator

    date_str = getattr(args, 'date', None)

    print(f"\n{'='*60}")
    print(f" Civilization Validation")
    print(f"{'='*60}")

    result = CivilizationAllocator.validate(date_str)

    status = result.get("status", "error")
    if status != "ok":
        print(f"  ✗ 验证失败: {result.get('message', 'unknown')}")
        return False

    print(f"  日期: {result.get('date', 'N/A')}")
    print(f"  Regime: {result.get('regime', 'N/A')}")
    print(f"  Risk: {result.get('risk_appetite', 'N/A')}")
    print(f"  Style: {result.get('style', 'N/A')}")
    print(f"  Theme: {result.get('lead_theme', 'N/A')}")
    print(f"  Core/Hunter: {result.get('core_weight', 0):.0%}/{result.get('hunter_weight', 0):.0%}")

    size_dist = result.get("size_distribution", {})
    if size_dist:
        size_name_map = {"micro_cap": "微盘", "small_cap": "小盘", "mid_cap": "中盘",
                         "large_cap": "大盘", "mega_cap": "超大盘"}
        print(f"  市值分布:")
        for sc, pct in size_dist.items():
            name = size_name_map.get(sc, sc)
            print(f"    {name}: {pct:.0%}")

    warnings = result.get("warnings", [])
    if warnings:
        print(f"  ⚠ 警告:")
        for w in warnings:
            print(f"    - {w}")
    else:
        print(f"  ✓ 验证通过: 市值分布合理")
    print()
    return True


def _cmd_civilization_genesis():
    """Civilization Genesis V1 — 全量重建"""
    from engines.acos.civilization_allocator import CivilizationAllocator

    print(f"\n{'='*60}")
    print(f" Civilization Genesis V1")
    print(f"{'='*60}")

    result = CivilizationAllocator.genesis()

    print(f"\n  Genesis 结果:")
    for step, info in result.items():
        if isinstance(info, dict):
            st = info.get("status", info.get("success", "unknown"))
            if st in ("ok", True):
                print(f"    ✓ {step}")
            else:
                msg = info.get("message", info.get("error", ""))
                print(f"    ✗ {step}: {msg}")
        else:
            print(f"    {step}: {info}")
    print()
    return True


def _cmd_civilization_evolve():
    """物种微进化 + 文明重建"""
    from trainer.ecology.species.species_evolution import SpeciesEvolution
    from engines.acos.civilization_allocator import CivilizationAllocator

    print(f"\n{'='*60}")
    print(f" Civilization Evolve — 微进化 + 文明重建")
    print(f"{'='*60}")

    print(f"\n  [1/2] 运行物种微进化 (3-5代)...")
    try:
        results = SpeciesEvolution.run_daily({"generations": 5})
        n_ok = sum(1 for r in results if "error" not in r)
        print(f"  ✓ 微进化完成: {n_ok}/{len(results)} 物种成功")
    except Exception as e:
        print(f"  ✗ 微进化失败: {e}")
        return False

    print(f"\n  [2/2] 重建文明分配...")
    alloc_result = CivilizationAllocator.rebuild()
    if alloc_result.get("status") == "ok":
        print(f"  ✓ 文明分配重建: {alloc_result.get('n_combos', 0)} 组合")
    else:
        print(f"  ✗ 文明分配重建失败: {alloc_result.get('message', '')}")
        return False

    print(f"\n  ✓ Civilization Evolve 完成")

    try:
        from web.web_cache import refresh_all
        refresh_all()
        print(f"  ✓ Web缓存已全量刷新")
    except Exception as e:
        print(f"  ⚠ Web缓存刷新失败: {e}")

    print()
    return True


def _cmd_civilization_retrain():
    """重建文明分配 + 运行hunter物种"""
    from engines.acos.civilization_allocator import CivilizationAllocator
    from trainer.ecology.species.species_config import get_hunter_species
    from trainer.ecology.species.species_evolution import SpeciesEvolution

    print(f"\n{'='*60}")
    print(f" Civilization Retrain — 分配重建 + Hunter物种")
    print(f"{'='*60}")

    print(f"\n  [1/2] 重建文明分配...")
    alloc_result = CivilizationAllocator.rebuild()
    if alloc_result.get("status") == "ok":
        print(f"  ✓ 文明分配重建: {alloc_result.get('n_combos', 0)} 组合")
    else:
        print(f"  ✗ 文明分配重建失败: {alloc_result.get('message', '')}")
        return False

    print(f"\n  [2/2] 运行Hunter物种进化...")
    hunters = get_hunter_species()
    results = []
    for sid in hunters:
        result = SpeciesEvolution.run(sid)
        results.append(result)

    n_ok = sum(1 for r in results if "error" not in r)
    print(f"  ✓ Hunter物种进化: {n_ok}/{len(results)} 成功")

    print(f"\n  ✓ Civilization Retrain 完成")
    print()
    return True


def _cmd_civilization_ga_evolve(args):
    """P3: 文明自身进化 — Core/Hunter比例GA学习"""
    from trainer.ecology.civilization.civilization_ga import CivilizationGA

    pop_size = getattr(args, 'pop_size', 30)
    generations = getattr(args, 'generations', 20)
    apply_best = getattr(args, 'apply', False)

    print(f"\n{'='*60}")
    print(f" P3: Civilization GA Evolve — Core/Hunter比例GA学习")
    print(f"{'='*60}")
    print(f"  种群大小: {pop_size}")
    print(f"  进化代数: {generations}")

    result = CivilizationGA.evolve(
        pop_size=pop_size,
        n_generations=generations,
        verbose=True,
    )

    best = result["best_genome"]
    if best is None:
        print("  ✗ 进化失败: 无有效基因组")
        return False

    print(f"\n  最优Fitness: {best.fitness:.4f}")
    if best.fitness_details:
        for k, v in best.fitness_details.items():
            print(f"    {k}: {v}")

    print(f"\n  最优Core/Hunter比例表:")
    regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
    risk_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}

    for (regime, risk) in [("bull", "risk_on"), ("bull", "neutral"), ("bull", "risk_off"),
                            ("sideways", "risk_on"), ("sideways", "neutral"), ("sideways", "risk_off"),
                            ("bear", "risk_on"), ("bear", "neutral"), ("bear", "risk_off"),
                            ("volatile", "risk_on"), ("volatile", "neutral"), ("volatile", "risk_off")]:
        hunter = best.get_ratio(regime, risk)
        core = 1.0 - hunter
        r_label = regime_name_map.get(regime, regime)
        a_label = risk_name_map.get(risk, risk)
        print(f"    {r_label}+{a_label}: Core={core:.0%} Hunter={hunter:.0%}")

    if apply_best:
        if CivilizationGA.apply_best():
            print(f"\n  ✓ 最优基因组已应用到CivilizationRouter")
        else:
            print(f"\n  ✗ 应用失败")

    print()
    return True


def _cmd_civilization_ga_status():
    """查看文明GA进化状态"""
    from trainer.ecology.civilization.civilization_ga import CivilizationGA

    genome = CivilizationGA.load_best()

    print(f"\n{'='*60}")
    print(f" Civilization GA Status")
    print(f"{'='*60}")

    if genome is None:
        print("  尚未进化，使用默认sigmoid分配")
        print("\n  默认Core/Hunter比例表:")
        from trainer.ecology.civilization.civilization_ga import DEFAULT_RATIOS
        regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
        risk_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}
        for (regime, risk), hunter in DEFAULT_RATIOS.items():
            core = 1.0 - hunter
            r_label = regime_name_map.get(regime, regime)
            a_label = risk_name_map.get(risk, risk)
            print(f"    {r_label}+{a_label}: Core={core:.0%} Hunter={hunter:.0%}")
    else:
        print(f"  Genome ID: {genome.genome_id}")
        print(f"  Fitness: {genome.fitness:.4f}")
        print(f"  Generation: {genome.generation}")
        if genome.fitness_details:
            for k, v in genome.fitness_details.items():
                print(f"  {k}: {v}")

        print(f"\n  当前Core/Hunter比例表:")
        regime_name_map = {"bull": "牛市", "bear": "熊市", "sideways": "震荡", "volatile": "高波动"}
        risk_name_map = {"risk_on": "进攻", "neutral": "中性", "risk_off": "防守"}
        for (regime, risk) in [("bull", "risk_on"), ("bull", "neutral"), ("bull", "risk_off"),
                                ("sideways", "risk_on"), ("sideways", "neutral"), ("sideways", "risk_off"),
                                ("bear", "risk_on"), ("bear", "neutral"), ("bear", "risk_off"),
                                ("volatile", "risk_on"), ("volatile", "neutral"), ("volatile", "risk_off")]:
            hunter = genome.get_ratio(regime, risk)
            core = 1.0 - hunter
            r_label = regime_name_map.get(regime, regime)
            a_label = risk_name_map.get(risk, risk)
            print(f"    {r_label}+{a_label}: Core={core:.0%} Hunter={hunter:.0%}")

    print()
    return True


def _cmd_civilization_validate_alpha():
    """Alpha有效性验证"""
    from engines.acos.alpha_validity import AlphaValidityEngine

    print(f"\n{'='*70}")
    print(" Alpha Validity 验证")
    print(f"{'='*70}")

    results = AlphaValidityEngine.validate_all()
    AlphaValidityEngine.save_validation_results(results)

    species_name_map = {
        "trend_follower": "趋势跟踪", "mean_reverter": "均值回归",
        "defensive": "防御", "volatility_harvester": "波动收割",
        "momentum_rider": "动量骑手", "crisis_survivor": "危机生存",
        "smallcap_hunter": "小盘猎手", "momentum_breakout": "动量突破",
        "liquidity_raider": "流动性突袭", "sentiment_chaser": "情绪追踪",
        "volatility_predator": "波动猎食",
    }

    print(f"\n{'物种':<12} {'IC':>8} {'ICIR':>8} {'WinRate':>8} {'Stability':>10} {'状态':>10}")
    print("-" * 60)

    for sid, r in sorted(results.items(), key=lambda x: x[1].mean_ic, reverse=True):
        name = species_name_map.get(sid, sid)
        icon = {"PASS": "✓", "MARGINAL": "△", "FAIL": "✗"}[r.status]
        print(f"{name:<12} {r.mean_ic:>+8.4f} {r.icir:>8.2f} {r.win_rate:>7.0%} {r.monthly_stability:>10.2f} {icon+r.status:>10}")

    n_pass = sum(1 for r in results.values() if r.status == "PASS")
    n_marginal = sum(1 for r in results.values() if r.status == "MARGINAL")
    n_fail = sum(1 for r in results.values() if r.status == "FAIL")
    print(f"\nPASS: {n_pass}  MARGINAL: {n_marginal}  FAIL: {n_fail}")
    print(f"FAIL物种将被禁止进入文明Top20选股")

    print()
    return True


def _cmd_civilization_attribution():
    """物种贡献归因"""
    from engines.acos.species_attribution import SpeciesAttributionEngine

    print(f"\n{'='*70}")
    print(" 物种贡献归因")
    print(f"{'='*70}")

    attributions = SpeciesAttributionEngine.compute(n_days=20)
    SpeciesAttributionEngine.save_attribution(attributions)

    species_name_map = {
        "trend_follower": "趋势跟踪", "mean_reverter": "均值回归",
        "defensive": "防御", "volatility_harvester": "波动收割",
        "momentum_rider": "动量骑手", "crisis_survivor": "危机生存",
        "smallcap_hunter": "小盘猎手", "momentum_breakout": "动量突破",
        "liquidity_raider": "流动性突袭", "sentiment_chaser": "情绪追踪",
        "volatility_predator": "波动猎食",
    }

    print(f"\n{'物种':<12} {'选股数':>6} {'盈利数':>6} {'盈利率':>8} {'总贡献':>10} {'平均收益':>10} {'方向':>6}")
    print("-" * 65)

    for sid, attr in sorted(attributions.items(), key=lambda x: x[1].total_contribution, reverse=True):
        name = species_name_map.get(sid, sid)
        direction = "✓正" if attr.is_positive else "✗负"
        print(f"{name:<12} {attr.n_picks:>6} {attr.n_profit:>6} {attr.profit_rate:>7.0%} {attr.total_contribution:>+10.4f} {attr.avg_return:>+10.4f} {direction:>6}")

    n_positive = sum(1 for a in attributions.values() if a.is_positive)
    n_negative = sum(1 for a in attributions.values() if not a.is_positive)
    total = sum(a.total_contribution for a in attributions.values())
    print(f"\n正贡献: {n_positive}  负贡献: {n_negative}  总贡献: {total:+.4f}")

    print()
    return True


def _cmd_civilization_acos_run(args):
    """Alpha文明OS V1: 完整进化周期"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    n_embryos = getattr(args, 'embryos', 5000)

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Full Cycle")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    success = acos.run_full_cycle(n_embryos=n_embryos)

    if success:
        print(f"\n  ✓ Alpha文明OS完整周期完成")
    else:
        print(f"\n  ✗ Alpha文明OS周期失败")
    return success


def _cmd_civilization_acos_context():
    """Alpha文明OS V1: 构建上下文数据"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Context Layer")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    success = acos.build_context()

    if success:
        print(f"\n  ✓ 上下文数据构建完成")
    else:
        print(f"\n  ✗ 上下文数据构建失败")
    return success


def _cmd_civilization_acos_embryo(args):
    """Alpha文明OS V1: 生成Alpha胚胎"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    n_embryos = getattr(args, 'embryos', 5000)

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Embryo Lab")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    seeds = acos.spawn_embryos(n_embryos=n_embryos)

    if seeds:
        print(f"\n  ✓ 生成 {len(seeds)} Alpha Seeds")
        best = seeds[0]
        print(f"  最佳: IC={best.fitness:.4f}, IR={best.fitness_details.get('ic_ir', 0):.2f}")
    else:
        print(f"\n  ✗ 未生成Alpha Seeds")
    return len(seeds) > 0


def _cmd_civilization_acos_species():
    """Alpha文明OS V1: 物种形成"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Species Formation")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    species_list = acos.form_species()

    if species_list:
        print(f"\n  ✓ 形成 {len(species_list)} 物种:")
        for s in species_list:
            print(f"    {s.display_name}: {s.n_members} members, IC={s.avg_fitness:.4f}")
    else:
        print(f"\n  ✗ 未形成物种")
    return len(species_list) > 0


def _cmd_civilization_acos_niche():
    """Alpha文明OS V1: 生态位发现"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Niche Discovery")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    niches, profiles = acos.discover_niches()

    if niches:
        print(f"\n  ✓ 发现 {len(niches)} 生态位:")
        for n in niches:
            print(f"    {n.description}: {len(n.species_ids)} species, IC={n.avg_ic:.4f}, {n.n_days} days")
    else:
        print(f"\n  ✗ 未发现生态位")
    return len(niches) > 0


def _cmd_civilization_acos_meta(args):
    """Alpha文明OS V1: 元进化"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    n_gen = getattr(args, 'generations', 15)

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Meta Evolution")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    best_genome = acos.meta_evolve(n_generations=n_gen)

    if best_genome and best_genome.fitness > 0:
        print(f"\n  ✓ 元进化完成: fitness={best_genome.fitness:.4f}")
    else:
        print(f"\n  ✗ 元进化失败")
    return best_genome is not None and best_genome.fitness > 0


def _cmd_civilization_acos_top20(args):
    """Alpha文明OS V1: 文明Top20"""
    from engines.acos.alpha_civilization import AlphaCivilizationOS

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Top20")
    print(f"{'='*70}")

    acos = AlphaCivilizationOS()
    top20 = acos.predict_top20(date_str=date_str, n=n)

    if top20 is not None and not top20.is_empty():
        print(f"\n  ✓ Top {len(top20)} 选股结果:")
        print(top20)
    else:
        print(f"\n  ✗ Top20生成失败")
    return top20 is not None and not top20.is_empty()


def _cmd_civilization_acos_status():
    """Alpha文明OS V1: 系统状态"""
    from trainer.ecology.civilization.civilization_engine import CivilizationEngine
    from trainer.ecology.civilization.meta_evolution import MetaEvolution
    from trainer.ecology.species_formation import SpeciesFormation
    from trainer.ecology.niche_discovery import NicheDiscovery
    from trainer.ecology.embryo.embryo_lab import EmbryoLab

    print(f"\n{'='*70}")
    print(" Alpha Civilization OS V1 - Status")
    print(f"{'='*70}")

    seeds = EmbryoLab.load_seeds()
    species_list = SpeciesFormation.load_species()
    niches, profiles = NicheDiscovery.load_niches()
    civ_state = CivilizationEngine.load_latest_state()
    meta_genome = MetaEvolution.load_latest_genome()

    print(f"\n  Alpha Seeds: {len(seeds)}")
    if seeds:
        print(f"    Best IC: {max(s.fitness for s in seeds):.4f}")

    print(f"  Species: {len(species_list)}")
    for s in species_list:
        print(f"    {s.display_name}: {s.n_members} members, IC={s.avg_fitness:.4f}")

    print(f"  Niches: {len(niches)}")
    for n in niches:
        print(f"    {n.description}: {len(n.species_ids)} species")

    if civ_state:
        print(f"  Civilization: regime={civ_state.regime}, risk={civ_state.risk_appetite}")
        print(f"    Active species: {civ_state.active_species}/{civ_state.total_species}")
        top3 = sorted(civ_state.species_allocations.items(), key=lambda x: -x[1])[:3]
        for sid, w in top3:
            print(f"    {sid}: {w:.1%}")

    if meta_genome:
        print(f"  Meta Genome: fitness={meta_genome.fitness:.4f}, gen={meta_genome.generation}")

    print()
    return True


def cmd_universe(args):
    """Universe管理命令"""
    action = getattr(args, 'action', None)
    if action == "rebuild":
        return _cmd_universe_rebuild()
    else:
        print("  用法: th universe rebuild")
        return True


def _cmd_universe_rebuild():
    """重建Universe元数据"""
    from engines.universe.universe_engine import UniverseEngine

    print(f"\n{'='*60}")
    print(f" Universe Rebuild")
    print(f"{'='*60}")

    result = UniverseEngine.build_symbol_metadata(force=True)
    if result is not None and not result.is_empty():
        print(f"  ✓ 元数据重建完成: {len(result)} symbols")

        save_dir = PathGuard.get_project_root() / "storage" / "universe"
        PathGuard.ensure_dir(save_dir)
        PathGuard.write_parquet(result, save_dir / "symbol_metadata.parquet")
        print(f"  保存到: storage/universe/symbol_metadata.parquet")
    else:
        print(f"  ✗ 元数据重建失败")
        return False
    print()
    return True


def _cmd_species_reset():
    """重置所有物种数据"""
    from trainer.ecology.species.species_archive import SpeciesArchive

    print(f"\n{'='*60}")
    print(f" Species Reset — 清除所有物种数据")
    print(f"{'='*60}")

    result = SpeciesArchive.reset_all()
    n_removed = result.get("files_removed", 0)
    print(f"  ✓ 已移除 {n_removed} 个文件")
    print(f"  所有champion/elite/hall_of_fame已清除")
    print()
    return True


# ================================================================
# Guidance Commands
# ================================================================
def _cmd_guidance(args):
    """引导文明命令"""
    action = getattr(args, 'action', None)

    if action == "show":
        return _cmd_guidance_show()
    elif action == "set":
        return _cmd_guidance_set(args)
    elif action == "reset":
        return _cmd_guidance_reset()
    elif action == "evaluate":
        return _cmd_guidance_evaluate()
    else:
        print("  用法: th guidance show")
        print("        th guidance set <key> <value>")
        print("        th guidance reset")
        print("        th guidance evaluate")
        return True


def _cmd_guidance_show():
    """显示当前引导目标和阈值"""
    from trainer.civilization.guidance import GuidanceEngine

    obj_dict = GuidanceEngine.load_objectives()
    objectives = obj_dict.get("objectives", GuidanceEngine.DEFAULT_OBJECTIVES)
    thresholds = obj_dict.get("thresholds", GuidanceEngine.DEFAULT_THRESHOLDS)

    print(f"\n{'='*60}")
    print(f" Guidance Objectives & Thresholds")
    print(f"{'='*60}")

    print(f"\n  目标权重:")
    for key, value in objectives.items():
        bar_len = int(value * 40)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        print(f"    {key:<12} {value:>6.2%}  {bar}")

    total = sum(objectives.values())
    print(f"    {'TOTAL':<12} {total:>6.2%}")

    print(f"\n  阈值:")
    for key, value in thresholds.items():
        if isinstance(value, float) and value < 1.0:
            print(f"    {key:<20} {value:>8.2%}")
        else:
            print(f"    {key:<20} {value}")

    print(f"\n  默认权重 (参考):")
    for key, value in GuidanceEngine.DEFAULT_OBJECTIVES.items():
        print(f"    {key:<12} {value:>6.2%}")

    print()
    return True


def _cmd_guidance_set(args):
    """设置引导参数"""
    from trainer.civilization.guidance import GuidanceEngine

    key = getattr(args, 'key', None)
    value = getattr(args, 'value', None)

    if not key or value is None:
        print("  ✗ 用法: th guidance set <key> <value>")
        print("  示例: th guidance set profit 40")
        print("        th guidance set stability 30")
        print("        th guidance set max_drawdown 15")
        return False

    obj_dict = GuidanceEngine.load_objectives()
    objectives = obj_dict.get("objectives", GuidanceEngine.DEFAULT_OBJECTIVES.copy())
    thresholds = obj_dict.get("thresholds", GuidanceEngine.DEFAULT_THRESHOLDS.copy())

    # 尝试解析value为数值
    try:
        numeric_value = float(value)
    except (ValueError, TypeError):
        print(f"  ✗ 值必须为数字: {value}")
        return False

    # 判断是目标权重还是阈值
    objective_keys = set(objectives.keys())
    threshold_keys = set(thresholds.keys())

    if key in objective_keys:
        # 设置目标权重 (输入为百分比，如40表示0.40)
        objectives[key] = numeric_value / 100.0
        # 归一化权重
        total = sum(objectives.values())
        if total > 0 and abs(total - 1.0) > 0.001:
            print(f"  ⚠ 权重总和={total:.4f}，已自动归一化")
            objectives = {k: v / total for k, v in objectives.items()}
        obj_dict["objectives"] = objectives
        GuidanceEngine.save_objectives(obj_dict)
        print(f"  ✓ 目标权重已更新: {key} = {objectives[key]:.2%}")
    elif key in threshold_keys:
        # 设置阈值 (输入为百分比，如15表示0.15)
        thresholds[key] = numeric_value / 100.0
        obj_dict["thresholds"] = thresholds
        GuidanceEngine.save_objectives(obj_dict)
        print(f"  ✓ 阈值已更新: {key} = {thresholds[key]:.2%}")
    else:
        print(f"  ✗ 未知参数: {key}")
        print(f"  可用目标权重: {', '.join(objective_keys)}")
        print(f"  可用阈值: {', '.join(threshold_keys)}")
        return False

    return True


def _cmd_guidance_reset():
    """重置为默认引导目标"""
    from trainer.civilization.guidance import GuidanceEngine

    obj_dict = {
        "objectives": GuidanceEngine.DEFAULT_OBJECTIVES.copy(),
        "thresholds": GuidanceEngine.DEFAULT_THRESHOLDS.copy(),
    }
    GuidanceEngine.save_objectives(obj_dict)

    print(f"\n{'='*60}")
    print(f" Guidance Reset — 已恢复默认目标")
    print(f"{'='*60}")
    for key, value in GuidanceEngine.DEFAULT_OBJECTIVES.items():
        print(f"  {key:<12} {value:>6.2%}")
    print()
    return True


def _cmd_guidance_evaluate():
    """对所有物种运行引导适应度评估"""
    from trainer.civilization.guidance import GuidanceEngine

    obj_dict = GuidanceEngine.load_objectives()
    objectives = obj_dict.get("objectives", GuidanceEngine.DEFAULT_OBJECTIVES)

    # 加载预测数据
    pred_dir = PathGuard.get_project_root() / "storage" / "predictions"
    pred_log_path = PathGuard.get_project_root() / "storage" / "civilization" / "prediction_log.parquet"

    # 尝试从prediction_log加载物种级预测历史
    species_histories = {}
    if pred_log_path.exists():
        try:
            pred_log = PathGuard.read_parquet(pred_log_path)
            if not pred_log.is_empty() and "species_id" in pred_log.columns:
                for species_id in pred_log["species_id"].unique().to_list():
                    species_df = pred_log.filter(pl.col("species_id") == species_id)
                    history = []
                    for row in species_df.iter_rows(named=True):
                        entry = {
                            "date": row.get("date"),
                            "symbols": row.get("symbols", []),
                            "scores": row.get("scores"),
                            "returns": row.get("returns"),
                        }
                        history.append(entry)
                    species_histories[species_id] = history
        except Exception as e:
            logger.warning(f"Failed to load prediction_log: {e}")

    # 尝试从top20目录加载补充数据
    if not species_histories and pred_dir.exists():
        date_dirs = sorted([d for d in pred_dir.iterdir() if d.is_dir() and d.name.isdigit()])
        for date_dir in date_dirs[-60:]:  # 最近60天
            top20_path = date_dir / "top20.parquet"
            if not top20_path.exists():
                continue
            try:
                top20_df = PathGuard.read_parquet(top20_path)
                if top20_df.is_empty():
                    continue
                # 如果有species_id列，按物种分组
                if "species_id" in top20_df.columns:
                    for species_id in top20_df["species_id"].unique().to_list():
                        if species_id not in species_histories:
                            species_histories[species_id] = []
                        species_df = top20_df.filter(pl.col("species_id") == species_id)
                        symbols = species_df["symbol"].to_list() if "symbol" in species_df.columns else []
                        returns_val = None
                        if "returns" in species_df.columns:
                            returns_vals = species_df["returns"].drop_nulls().to_list()
                            if returns_vals:
                                returns_val = sum(returns_vals) / len(returns_vals)
                        entry = {
                            "date": date_dir.name,
                            "symbols": symbols,
                            "scores": None,
                            "returns": returns_val,
                        }
                        species_histories[species_id].append(entry)
                else:
                    # 无species_id，作为整体评估
                    if "_aggregate" not in species_histories:
                        species_histories["_aggregate"] = []
                    symbols = top20_df["symbol"].to_list() if "symbol" in top20_df.columns else []
                    returns_val = None
                    if "returns" in top20_df.columns:
                        returns_vals = top20_df["returns"].drop_nulls().to_list()
                        if returns_vals:
                            returns_val = sum(returns_vals) / len(returns_vals)
                    entry = {
                        "date": date_dir.name,
                        "symbols": symbols,
                        "scores": None,
                        "returns": returns_val,
                    }
                    species_histories["_aggregate"].append(entry)
            except Exception as e:
                logger.warning(f"Failed to load {top20_path}: {e}")

    if not species_histories:
        print("\n  ✗ 无预测数据可用于评估")
        print("  请先运行预测生成 top20 数据")
        return False

    print(f"\n{'='*70}")
    print(f" Guidance Evaluate — 物种适应度评估")
    print(f"{'='*70}")
    print(f"  目标权重: {', '.join(f'{k}={v:.0%}' for k, v in objectives.items())}")
    print(f"  评估物种: {len(species_histories)}")
    print(f"{'─'*70}")

    results = []
    for species_id, history in sorted(species_histories.items()):
        fitness_dict = GuidanceEngine.compute_fitness(species_id, history, objectives)
        results.append((species_id, fitness_dict))

    # 按fitness降序排列
    results.sort(key=lambda x: x[1]["fitness"], reverse=True)

    print(f"\n  {'物种':<20} {'适应度':>8} {'盈利分':>8} {'稳定分':>8} {'回撤分':>8} {'多样分':>8} {'预测数':>8}")
    print(f"  {'─'*20} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

    for species_id, fd in results:
        details = fd.get("details", {})
        n_pred = details.get("n_predictions", 0)
        print(
            f"  {species_id:<20} {fd['fitness']:>8.4f} {fd['profit_score']:>8.4f} "
            f"{fd['stability_score']:>8.4f} {fd['drawdown_score']:>8.4f} "
            f"{fd['diversity_score']:>8.4f} {n_pred:>8d}"
        )

    # 汇总
    if results:
        avg_fitness = sum(fd["fitness"] for _, fd in results) / len(results)
        avg_profit = sum(fd["profit_score"] for _, fd in results) / len(results)
        avg_stability = sum(fd["stability_score"] for _, fd in results) / len(results)
        avg_drawdown = sum(fd["drawdown_score"] for _, fd in results) / len(results)
        avg_diversity = sum(fd["diversity_score"] for _, fd in results) / len(results)

        print(f"  {'─'*20} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
        print(
            f"  {'AVERAGE':<20} {avg_fitness:>8.4f} {avg_profit:>8.4f} "
            f"{avg_stability:>8.4f} {avg_drawdown:>8.4f} {avg_diversity:>8.4f}"
        )

    print()
    return True


# ================================================================
# Status Command
# ================================================================
def status():
    logger.info("=" * 80)
    logger.info("TrainHub Alpha Operating System — Status")
    logger.info("=" * 80)

    StateManager.load()

    print("\nLast Updates:")
    for key in ["trainhub", "predict", "production_daily"]:
        last_update = StateManager.get_last_update(key)
        print(f"  {key}: {last_update or 'Never'}")

    # Model status
    print("\nProduction Models:")
    for model_name in ["daily_model", "hybrid_model"]:
        model_path = PathGuard.get_model_path("production", f"{model_name}.txt")
        version = ModelRegistry.get_production_version(model_name)
        status_str = "Production" if PathGuard.exists(model_path) else "Not found"
        ver_str = f"v{version.get('version', '?')}" if version else "N/A"
        print(f"  {model_name:<15} {status_str:<12} {ver_str}")

    # Prediction status
    store = PredictionStore()
    dates = store.get_available_dates()
    latest = store.get_latest_date()
    print(f"\nPredictions: {len(dates)} dates available, latest: {latest or 'N/A'}")

    # Research cache
    research_path = PathGuard.get_project_root() / "storage" / "research" / "daily_ic.parquet"
    print(f"Research cache: {'Exists' if research_path.exists() else 'Not found'}")

    # Regime model
    regime_model = PathGuard.get_project_root() / "storage" / "models" / "regime" / "regime_model.pkl"
    print(f"Regime model:   {'Exists' if regime_model.exists() else 'Not found'}")

    # Registered Pipelines
    print("\nRegistered Pipelines:")
    for p in list_pipelines():
        print(f"  {p['name']:<25} layer={p['layer']:<12} {p['description']}")

    MemoryManager.log_status("status")
    return True


# ================================================================
# Main CLI
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="TrainHub - 工业级 Alpha Operating System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
分层指令体系:
  Snapshot 层 (数据特征):
    snapshot incremental    每日增量snapshot
    snapshot rebuild        全量重建snapshot

  Infer 层 (生产预测):
    infer latest            每日生产预测 (无label)
    infer replay <date>     历史回放预测 (YYYY-MM-DD)

  Top 层 (查询):
    top latest              最新Top20
    top <date>              指定日期Top20
    top latest --n 100      Top100
    top latest --detail     详细信息(模型/特征/regime/诊断)

  Train 层 (训练):
    train [fast/default/strict]  训练模型
    train partial           周度增量训练
    train walkforward       月度WalkForward重训练
    train research          季度全量研究训练(重做feature selection)

  Audit 层 (审计):
    audit prediction        预测分布审计 (std/entropy/collapse)
    audit ic                IC审计 (IC/IR/pos_rate)
    audit drift             漂移审计 (feature/prediction/regime drift)
    audit regime            市场状态审计

  Model 层 (模型生命周期):
    model current           查看当前production model
    model promote <ver>     提升模型版本 (如 daily_v3)
    model rollback          回滚到上一版本
    model retire <ver>      退役模型版本

  Label 层:
    label mature            标签成熟 (T+5后计算label)

  Ecology层:
    ecology analyze          运行Alpha Ecology完整分析
    ecology status           查看Alpha Ecology状态

  Evolve层:
    evolve run               运行Alpha Ecology演化 (默认pop=24, gen=30)
    evolve run --pop-size 32 --generations 50  自定义参数演化
    evolve status            查看演化状态
    evolve champion          查看当前冠军
    evolve challengers       查看挑战者列表
    evolve promote [ID]      晋升挑战者为冠军
    evolve stress            市场环境压力测试 (Regime Stress Test)
    evolve cross-era         跨时代验证 (Cross-era Validation)

  Species层 (Alpha物种系统):
    species list             查看所有物种(含专属参数)
    species run --species-id trend_follower  分物种进化(使用物种专属参数)
    species run-all          全部物种进化(各自参数)
    species status           查看物种状态
    species champion --species-id trend_follower  查看物种冠军
    species promote --species-id trend_follower  晋升物种冠军
    species meta-replay      多物种组合回测
    species router           查看Regime路由表
    species lifecycle        生命周期检查(灭绝/衰老/存活)

  Web 层:
    web [--port 50168]      启动Web服务

  其他:
    status                  系统状态
    predict [--date]        生产预测 (兼容旧命令)
    incremental             增量更新 (兼容旧命令)
    production              每日生产 (兼容旧命令)

每日操作流程:
  1. datahub update              → 更新原始数据
  2. trainhub snapshot incremental → 增量snapshot
  3. trainhub infer latest       → 每日预测
  4. trainhub top latest         → 查看Top20
  5. trainhub web                → Web查看
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # --- Snapshot ---
    snap_parser = subparsers.add_parser("snapshot", help="Snapshot层: 特征快照管理")
    snap_parser.add_argument("action", choices=["incremental", "rebuild"],
                             help="incremental=每日增量, rebuild=全量重建")

    # --- Infer ---
    infer_parser = subparsers.add_parser("infer", help="Infer层: 生产预测")
    infer_parser.add_argument("action", choices=["latest", "replay"],
                              help="latest=每日预测, replay=历史回放")
    infer_parser.add_argument("date", nargs="?", help="回放日期 (YYYY-MM-DD)")
    infer_parser.add_argument("--target-date", help="指定预测日期")

    # --- Top ---
    top_parser = subparsers.add_parser("top", help="Top层: 预测查询")
    top_parser.add_argument("date", nargs="?", default="latest",
                            help="日期 (latest 或 YYYY-MM-DD)")
    top_parser.add_argument("--n", type=int, default=20, help="Top N (默认20)")
    top_parser.add_argument("--detail", action="store_true", help="显示详细信息")

    # --- Train ---
    train_parser = subparsers.add_parser("train", help="Train层: 模型训练")
    train_parser.add_argument("mode", nargs="?", default="default",
                              choices=["default", "fast", "strict", "partial", "walkforward", "research"],
                              help="训练模式")

    # --- Audit ---
    audit_parser = subparsers.add_parser("audit", help="Audit层: 系统审计")
    audit_parser.add_argument("type", choices=["prediction", "ic", "drift", "regime"],
                              help="审计类型")

    # --- Model ---
    model_parser = subparsers.add_parser("model", help="Model层: 模型生命周期")
    model_parser.add_argument("action", choices=["current", "promote", "rollback", "retire"],
                              help="模型操作")
    model_parser.add_argument("version", nargs="?", help="版本标识 (如 daily_v3)")

    # --- Label ---
    subparsers.add_parser("label", help="Label层: 标签管理").add_argument(
        "action", choices=["mature"], help="标签操作")

    # --- Ecology ---
    ecology_parser = subparsers.add_parser("ecology", help="Alpha Ecology分析")
    ecology_parser.add_argument("action", nargs="?", default="analyze",
                                choices=["analyze", "status"],
                                help="analyze=运行分析, status=查看状态")

    # --- Evolve ---
    evolve_parser = subparsers.add_parser("evolve", help="Alpha Ecology演化")
    evolve_parser.add_argument("action", nargs="?", default="run",
                               choices=["run", "status", "promote", "champion", "challengers", "top", "replay", "stress", "cross-era"],
                               help="run=运行演化, status=查看状态, promote=晋升冠军, champion=查看冠军, challengers=查看挑战者, top=输出Top20, replay=历史回放, stress=市场环境压力测试, cross-era=跨时代验证")
    evolve_parser.add_argument("--pop-size", type=int, default=24, help="种群大小 (默认24)")
    evolve_parser.add_argument("--generations", type=int, default=30, help="演化代数 (默认30)")
    evolve_parser.add_argument("--genome-id", type=str, default=None, help="指定Genome ID (promote用)")
    evolve_parser.add_argument("--date", type=str, default=None, help="回放日期 (replay用, YYYY-MM-DD)")

    # --- Species ---
    species_parser = subparsers.add_parser("species", help="Alpha物种系统")
    species_parser.add_argument("action", nargs="?", default="list",
                                choices=["list", "run", "run-all", "run-core", "run-hunters", "daily", "top20", "replay", "status", "champion", "promote", "meta-replay", "router", "lifecycle", "reset"],
                                help="list=物种列表, run=分物种进化, run-all=全部物种进化, run-core=核心层进化, run-hunters=猎手层进化, daily=日常快速进化, top20=物种选股Top20, replay=历史日期物种选股replay, status=物种状态, champion=查看物种冠军, promote=晋升物种冠军, meta-replay=多物种组合回测, router=查看路由表, lifecycle=生命周期检查, reset=重置所有物种数据")
    species_parser.add_argument("--species-id", type=str, default=None,
                                help="物种ID (trend_follower/mean_reverter/defensive/volatility_harvester/momentum_rider/crisis_survivor)")
    species_parser.add_argument("--pop-size", type=int, default=None, help="种群大小 (覆盖物种默认)")
    species_parser.add_argument("--generations", type=int, default=None, help="演化代数 (覆盖物种默认)")
    species_parser.add_argument("--date", type=str, default=None, help="指定日期 (top20用, YYYY-MM-DD)")
    species_parser.add_argument("--start-date", type=str, default=None, help="起始日期 (replay用, YYYY-MM-DD)")
    species_parser.add_argument("--end-date", type=str, default=None, help="结束日期 (replay用, YYYY-MM-DD)")
    species_parser.add_argument("--n", type=int, default=20, help="选股数量 (默认20)")
    species_parser.add_argument("--save", action="store_true", default=False, help="保存结果到文件 (replay用)")

    # --- Pattern Advisor ---
    pa_parser = subparsers.add_parser("pattern-advisor", help="个股形态分析: 四档交易策略建议 (buy/hold/sell/wait)")
    pa_sub = pa_parser.add_subparsers(dest="action", help="形态分析操作")
    pa_predict = pa_sub.add_parser("predict", help="单日批量分析 (当日各文明top20上榜股)")
    pa_predict.add_argument("--date", default=None, help="目标日期 (YYYYMMDD, 默认最新交易日)")
    pa_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")
    pa_refresh = pa_sub.add_parser("refresh", help="数据更新后增量刷新: 方向预测缺口 + 最新日推荐 + 扩展回测")
    pa_replay = pa_sub.add_parser("replay", help="历史重放 (按月分块)")
    pa_replay.add_argument("--start-date", default=None, help="起始日期 (YYYYMMDD)")
    pa_replay.add_argument("--end-date", default=None, help="结束日期 (YYYYMMDD)")
    pa_replay.add_argument("--save", action="store_true", default=False, help="保存重放结果到 storage/predictions/pattern_advisor/")
    pa_analyze = pa_sub.add_parser("analyze", help="单股单日查询")
    pa_analyze.add_argument("symbol", help="股票代码 (如 600000)")
    pa_analyze.add_argument("--date", default=None, help="目标日期 (YYYYMMDD, 默认最新交易日)")
    pa_bt = pa_sub.add_parser("backtest", help="形态×action×regime 回测验证 (产出报告+parquet)")
    pa_bt.add_argument("--start-date", default="2022-01-01", help="起始日期 (默认2022-01-01)")
    pa_bt.add_argument("--end-date", default=None, help="结束日期 (默认最新)")

    # --- Web ---
    web_parser = subparsers.add_parser("web", help="启动Web服务")
    web_parser.add_argument("--port", type=int, default=50168, help="端口 (默认50168)")
    web_parser.add_argument("--mode", type=str, default="streamlit", choices=["streamlit", "fastapi"], help="模式 (默认streamlit)")

    civ_parser = subparsers.add_parser("civilization", help="ACOS统一文明调度")
    civ_sub = civ_parser.add_subparsers(dest="action", help="文明操作")
    civ_top20 = civ_sub.add_parser("top20", help="唯一文明Top20")
    civ_top20.add_argument("--date", help="目标日期 (默认最新)")
    civ_top20.add_argument("--n", type=int, default=20, help="TopN (默认20)")
    civ_snap = civ_sub.add_parser("snapshot", help="市场快照")
    civ_snap.add_argument("--date", help="目标日期 (默认最新)")
    civ_sub.add_parser("snapshot-rebuild", help="重建MarketSnapshot历史")
    civ_sub.add_parser("rebuild", help="重建Civilization Allocation")
    civ_validate = civ_sub.add_parser("validate", help="验证Civilization Top20")
    civ_validate.add_argument("--date", help="目标日期 (默认最新)")
    civ_sub.add_parser("genesis", help="Civilization Genesis V1 全量重建")
    civ_sub.add_parser("evolve", help="物种微进化 + 文明重建")
    civ_sub.add_parser("retrain", help="重建文明分配 + Hunter物种进化")
    civ_ga = civ_sub.add_parser("ga-evolve", help="P3: 文明自身进化 — Core/Hunter比例GA学习")
    civ_ga.add_argument("--pop-size", type=int, default=30, help="GA种群大小")
    civ_ga.add_argument("--generations", type=int, default=20, help="GA代数")
    civ_ga.add_argument("--apply", action="store_true", help="进化后自动应用最优结果")
    civ_sub.add_parser("ga-status", help="查看文明GA进化状态")
    civ_sub.add_parser("validate-alpha", help="Alpha有效性验证 — 检查各物种IC/ICIR/WinRate")
    civ_sub.add_parser("attribution", help="物种贡献归因 — 统计各物种真实盈亏贡献")
    civ_acos_run = civ_sub.add_parser("acos-run", help="Alpha文明OS V1: 完整进化周期")
    civ_acos_run.add_argument("--embryos", type=int, default=5000, help="胚胎数量 (默认5000)")
    civ_acos_context = civ_sub.add_parser("acos-context", help="Alpha文明OS V1: 构建上下文数据")
    civ_acos_embryo = civ_sub.add_parser("acos-embryo", help="Alpha文明OS V1: 生成Alpha胚胎")
    civ_acos_embryo.add_argument("--embryos", type=int, default=5000, help="胚胎数量 (默认5000)")
    civ_sub.add_parser("acos-species", help="Alpha文明OS V1: 物种形成")
    civ_sub.add_parser("acos-niche", help="Alpha文明OS V1: 生态位发现")
    civ_acos_meta = civ_sub.add_parser("acos-meta", help="Alpha文明OS V1: 元进化")
    civ_acos_meta.add_argument("--generations", type=int, default=15, help="进化代数 (默认15)")
    civ_acos_top20 = civ_sub.add_parser("acos-top20", help="Alpha文明OS V1: 文明Top20")
    civ_acos_top20.add_argument("--date", help="目标日期 (默认最新)")
    civ_acos_top20.add_argument("--n", type=int, default=20, help="TopN (默认20)")
    civ_sub.add_parser("acos-status", help="Alpha文明OS V1: 系统状态")

    # --- ACOS 2.1 V2 Commands ---
    civ_v2_event = civ_sub.add_parser("v2-event", help="ACOS 2.1: Single Event Engine (L1+2)")
    civ_v2_event.add_argument("sub", choices=["build", "stats"], help="build=构建事件, stats=统计信息")

    civ_v2_critical = civ_sub.add_parser("v2-critical", help="ACOS 2.1: Critical Event Engine (L3)")
    civ_v2_critical.add_argument("sub", choices=["build", "stats"], help="build=构建临界事件, stats=统计信息")

    civ_v2_propagation = civ_sub.add_parser("v2-propagation", help="ACOS 2.1: Propagation Event Engine (L4)")
    civ_v2_propagation.add_argument("sub", choices=["build", "stats"], help="build=构建传播事件, stats=统计信息")

    civ_v2_combo = civ_sub.add_parser("v2-combo", help="ACOS 2.1: Combo Event Engine (4-Layer)")
    civ_v2_combo.add_argument("sub", choices=["discover", "stats"], help="discover=发现组合事件, stats=统计信息")

    civ_v2_slice = civ_sub.add_parser("v2-slice", help="ACOS 2.1-6: Reality Slice Engine")
    civ_v2_slice.add_argument("sub", choices=["build", "query"], help="build=构建切片库, query=查询日期切片")
    civ_v2_slice.add_argument("--date", help="查询日期 (YYYY-MM-DD)")

    civ_v2_genome = civ_sub.add_parser("v2-genome", help="ACOS 2.1-5: Genome Engine")
    civ_v2_genome.add_argument("sub", choices=["build", "evaluate", "mutate", "stats"], help="build=构建Genome Pool, evaluate=评估适应度, mutate=变异, stats=统计信息")

    civ_v2_embryo = civ_sub.add_parser("v2-embryo", help="ACOS 2.1-6: Embryo Engine")
    civ_v2_embryo.add_argument("sub", choices=["generate", "evaluate", "select", "mutate", "stats"], help="generate=生成胚胎, evaluate=评估, select=自然选择, mutate=变异, stats=统计信息")
    civ_v2_embryo.add_argument("--n", type=int, default=500, help="胚胎数量 (默认500)")

    civ_v2_species = civ_sub.add_parser("v2-species", help="ACOS 2.1-6: Species Engine")
    civ_v2_species.add_argument("sub", choices=["discover", "list", "monitor"], help="discover=发现物种, list=列出物种, monitor=健康检查")

    civ_v2_niche = civ_sub.add_parser("v2-niche", help="ACOS 2.1-6: Niche Engine")
    civ_v2_niche.add_argument("sub", choices=["discover", "list", "query"], help="discover=发现生态位, list=列出, query=查询当前市场适合的物种")
    civ_v2_niche.add_argument("--date", help="查询日期 (YYYY-MM-DD)")

    civ_v2_allocate = civ_sub.add_parser("v2-allocate", help="ACOS 2.1-6: Thompson Sampling分配")
    civ_v2_allocate.add_argument("--date", help="目标日期 (默认最新)")

    civ_v2_reality = civ_sub.add_parser("v2-reality", help="ACOS 2.1-6: Reality Engine")
    civ_v2_reality.add_argument("sub", choices=["record", "score", "feedback"], help="record=记录预测, score=计算Reality Score, feedback=反馈物种存活评估")
    civ_v2_reality.add_argument("--date", help="目标日期")

    civ_sub.add_parser("v2-evolve", help="ACOS 2.1-6: 执行一轮完整进化")
    civ_sub.add_parser("v2-status", help="ACOS 2.1-6: 查看文明整体状态")
    civ_sub.add_parser("v2-genesis", help="ACOS 2.1-6: 创世纪（首次初始化整个文明）")

    civ_v2_predict = civ_sub.add_parser("v2-predict", help="ACOS v2: Hunter因子排名预测Top20")
    civ_v2_predict.add_argument("--date", help="目标日期 (默认最新)")
    civ_v2_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_v2_runtime = civ_sub.add_parser("v2-runtime", help="ACOS 2.1-7: 文明运行时每日流程")
    civ_v2_runtime.add_argument("--date", help="目标日期 (默认今天)")

    civ_v2_replay = civ_sub.add_parser("v2-replay", help="ACOS v2: Hunter因子排名Replay")
    civ_v2_replay.add_argument("--n-days", type=int, default=40, help="重演天数 (默认40)")
    civ_v2_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 指定后忽略n-days)")
    civ_v2_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_sub.add_parser("v2-drift", help="ACOS 2.1-7: Reality Drift Monitor")

    civ_v21_predict = civ_sub.add_parser("v21-predict", help="ACOS 2.1: 多物种动态分配预测Top20")
    civ_v21_predict.add_argument("--date", help="目标日期 (默认最新)")
    civ_v21_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_v21_replay = civ_sub.add_parser("v21-replay", help="ACOS 2.1: 多物种动态分配Replay")
    civ_v21_replay.add_argument("--n-days", type=int, default=40, help="重演天数 (默认40)")
    civ_v21_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 指定后忽略n-days)")
    civ_v21_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 实验 V4/V8 ---
    civ_v4_predict = civ_sub.add_parser("v4-predict", help="实验V4: 事件硬过滤+Hunter排名预测")
    civ_v4_predict.add_argument("--date", help="目标日期 (默认最新)")

    civ_v4_replay = civ_sub.add_parser("v4-replay", help="实验V4: 事件硬过滤+Hunter排名Replay")
    civ_v4_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD)")
    civ_v4_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_v8_predict = civ_sub.add_parser("v8-predict", help="实验V8: 突破前夜特征预测")
    civ_v8_predict.add_argument("--date", help="目标日期 (默认最新)")

    civ_v8_replay = civ_sub.add_parser("v8-replay", help="实验V8: 突破前夜特征Replay")
    civ_v8_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD)")
    civ_v8_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 实验 Vanguard 先锋物种 ---
    civ_vanguard_predict = civ_sub.add_parser("vanguard-predict", help="实验Vanguard: 先锋突破前夜单日预测")
    civ_vanguard_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_vanguard_replay = civ_sub.add_parser("vanguard-replay", help="实验Vanguard: 先锋突破前夜Replay")
    civ_vanguard_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD)")
    civ_vanguard_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_range_v11_predict = civ_sub.add_parser("range-v11-predict", help="实验Range V1.1: 震荡物种单日预测")
    civ_range_v11_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_range_v11_replay = civ_sub.add_parser("range-v11-replay", help="实验Range V1.1: 震荡物种全量Replay (2022-2026所有交易日)")
    civ_range_v11_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2022-01-01)")
    civ_range_v11_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 实验 ACOS 2.1-MP 多周期增强 ---
    civ_acos21_mp_predict = civ_sub.add_parser("acos21-mp-predict", help="实验ACOS 2.1-MP: 多周期增强版单日预测")
    civ_acos21_mp_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")
    civ_acos21_mp_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_acos21_mp_replay = civ_sub.add_parser("acos21-mp-replay", help="实验ACOS 2.1-MP: 多周期增强版全量Replay")
    civ_acos21_mp_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2025-01-01)")
    civ_acos21_mp_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认2026-07-03)")

    civ_acos21_mp_wf_predict = civ_sub.add_parser("acos21-mp-wf-predict", help="实验ACOS 2.1-MP Walkforward (v2 4项改进) 单日预测")
    civ_acos21_mp_wf_predict.add_argument("--date", type=str, default=None, help="预测日期 (YYYY-MM-DD, 默认最新CS日期)")
    civ_acos21_mp_wf_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_acos21_mp_wf_replay = civ_sub.add_parser("acos21-mp-wf-replay", help="实验ACOS 2.1-MP Walkforward (v2 4项改进) 全量Replay")
    civ_acos21_mp_wf_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2025-01-01)")
    civ_acos21_mp_wf_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认2026-07-03)")

    # --- 实验 跨周期物种 (Cross-Period Species, 日线+60min 协同, V2 多均线趋势检测) ---
    civ_cross_mp_predict = civ_sub.add_parser("cross-mp-predict", help="实验跨周期物种: 日线+60min协同 单日预测 (V2 多均线趋势检测)")
    civ_cross_mp_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")
    civ_cross_mp_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_cross_mp_replay = civ_sub.add_parser("cross-mp-replay", help="实验跨周期物种: 日线+60min协同 全量Replay (V2 多均线趋势检测)")
    civ_cross_mp_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2022-01-01)")
    civ_cross_mp_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认2026-07-07)")

    # --- 实验 V型反转物种 V7 (V-type Reversal V7, 拐点研究状态变化条件+V6评分+DXQR/ZLCC信号) ---
    civ_vtype_predict = civ_sub.add_parser("vtype-predict", help="实验V型反转物种V7: 拐点研究状态变化条件(vol↓+zl1↑+m_jqd↓)+V6评分+DXQR/ZLCC信号 单日预测")
    civ_vtype_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_vtype_replay = civ_sub.add_parser("vtype-replay", help="实验V型反转物种V7: 拐点研究状态变化条件+V6评分+DXQR/ZLCC信号 全量Replay (2022-2026)")
    civ_vtype_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2022-01-01)")
    civ_vtype_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 实验 逆势物种 (Reversal Species V6d, V5g+SMX+33因子强共振OR硬过滤+加权) ---
    civ_rev_predict = civ_sub.add_parser("reversal-predict", help="实验逆势物种V6d: V5g+SMX+33因子强共振OR硬过滤+加权 单日预测")
    civ_rev_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_rev_replay = civ_sub.add_parser("reversal-replay", help="实验逆势物种V6d: V5g+SMX+33因子强共振OR硬过滤+加权 全量Replay")
    civ_rev_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2022-01-01)")
    civ_rev_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 实验 Smart-Gated 物种 V6 (Regime-Gated 物种融合, bear regime 严格只用 reversal) ---
    civ_sg_predict = civ_sub.add_parser("smart-gated-predict", help="实验Smart-Gated V6: Regime-Gated物种融合 单日预测")
    civ_sg_predict.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_sg_replay = civ_sub.add_parser("smart-gated-replay", help="实验Smart-Gated V6: Regime-Gated物种融合 全量Replay")
    civ_sg_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 默认2022-01-01)")
    civ_sg_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    # --- 物种自动进化 (规则驱动参数优化) ---
    civ_evolve = civ_sub.add_parser("evolve-params",
        help="物种自动进化: 基于T+N真实收益反馈, 规则驱动优化物种参数")
    civ_evolve.add_argument("--species", type=str, default=None,
        help="物种名 (多个用逗号分隔, 如 vtype,range_v11; 不指定则自动取最差N个)")
    civ_evolve.add_argument("--top-n", type=int, default=2,
        help="自动模式取最差N个物种 (默认2)")
    civ_evolve.add_argument("--window", type=int, default=20,
        help="评估窗口 (最近N个交易日, 默认20)")
    civ_evolve.add_argument("--horizon", type=int, default=5,
        help="T+N周期 (默认5, 可选3/5/10)")
    civ_evolve.add_argument("--dry-run", action="store_true",
        help="仅打印不保存参数")
    civ_evolve.add_argument("--verify", action="store_true",
        help="优化后重新 replay 验证效果 (耗时)")

    civ_show_params = civ_sub.add_parser("show-params",
        help="查看物种当前激活参数")
    civ_show_params.add_argument("--species", type=str, default=None,
        help="物种名 (默认全部)")

    civ_params_history = civ_sub.add_parser("params-history",
        help="查看物种优化历史")
    civ_params_history.add_argument("--species", type=str, default=None,
        help="物种名 (默认全部)")
    civ_params_history.add_argument("--limit", type=int, default=10,
        help="返回历史条数上限 (默认10)")

    civ_rollback = civ_sub.add_parser("rollback-params",
        help="回滚物种参数到上一次优化前")
    civ_rollback.add_argument("--species", type=str, required=True,
        help="物种名 (如 vtype / range_v11)")

    # --- Universe ---
    universe_parser = subparsers.add_parser("universe", help="Universe管理")
    universe_sub = universe_parser.add_subparsers(dest="action", help="Universe操作")
    universe_sub.add_parser("rebuild", help="重建Universe元数据")

    # --- Guidance ---
    guidance_parser = subparsers.add_parser("guidance", help="引导文明: 目标与阈值管理")
    guidance_sub = guidance_parser.add_subparsers(dest="action", help="引导操作")
    guidance_sub.add_parser("show", help="显示当前引导目标和阈值")
    guidance_set = guidance_sub.add_parser("set", help="设置引导参数")
    guidance_set.add_argument("key", help="参数名 (profit/stability/drawdown/diversity/profit_target/max_drawdown/min_win_rate/min_diversity)")
    guidance_set.add_argument("value", help="参数值 (百分比数值, 如40表示40%%)")
    guidance_sub.add_parser("reset", help="重置为默认引导目标")
    guidance_sub.add_parser("evaluate", help="评估所有物种的引导适应度")

    # --- Legacy commands (backward compatible) ---
    predict_parser = subparsers.add_parser("predict", help="生产预测 (兼容旧命令)")
    predict_parser.add_argument("sub", nargs="?", default="latest", choices=["latest"])
    predict_parser.add_argument("--date", help="指定预测日期")
    subparsers.add_parser("incremental", help="增量更新 (兼容旧命令)")
    subparsers.add_parser("mature_labels", help="标签成熟 (兼容旧命令)")
    subparsers.add_parser("prediction_audit", help="预测审计 (兼容旧命令)")
    subparsers.add_parser("research", help="研究模式 (兼容旧命令)")
    subparsers.add_parser("walkforward", help="WalkForward回测 (兼容旧命令)")
    subparsers.add_parser("production", help="每日生产 (兼容旧命令)")
    subparsers.add_parser("status", help="系统状态")

    # --- Refresh (顶层单命令, 增量刷新买入推荐/形态分析数据, 跟随文明选股每日更新) ---
    refresh_parser = subparsers.add_parser(
        "refresh",
        help="数据更新后增量刷新: 补算缺失方向预测 + 最新日形态推荐 + 扩展回测")
    refresh_parser.add_argument(
        "--date", default=None,
        help="补算指定单日方向预测 (YYYYMMDD), 供遗漏某日时追算")
    refresh_parser.add_argument(
        "--start-date", default=None,
        help="补算区间起始日 (YYYYMMDD), 留空默认从已有方向预测+1开始")
    refresh_parser.add_argument(
        "--end-date", default=None,
        help="补算区间截止日 (YYYYMMDD), 留空默认到最新交易日")

    args = parser.parse_args()

    success = False

    if args.command == "snapshot":
        if args.action == "incremental":
            success = cmd_snapshot_incremental()
        elif args.action == "rebuild":
            success = cmd_snapshot_rebuild()

    elif args.command == "infer":
        if args.action == "latest":
            kwargs = {}
            if hasattr(args, "target_date") and args.target_date:
                kwargs["target_date"] = args.target_date
            success = dispatch("predict_latest", **kwargs)
        elif args.action == "replay":
            replay_date = args.date or args.target_date
            if not replay_date:
                print("Error: replay requires a date (YYYY-MM-DD)")
                success = False
            else:
                success = cmd_infer_replay(replay_date)

    elif args.command == "top":
        target = args.date
        if target != "latest":
            # Normalize date format
            target = target.replace("/", "-")
        success = cmd_top(target_date=target, n=args.n, detail=args.detail)

    elif args.command == "train":
        if args.mode in ("fast", "default", "strict"):
            success = cmd_train(args.mode)
        elif args.mode == "partial":
            success = cmd_train_partial()
        elif args.mode == "walkforward":
            success = cmd_train_walkforward()
        elif args.mode == "research":
            success = cmd_train_research()

    elif args.command == "audit":
        if args.type == "prediction":
            success = cmd_audit_prediction()
        elif args.type == "ic":
            success = cmd_audit_ic()
        elif args.type == "drift":
            success = cmd_audit_drift()
        elif args.type == "regime":
            success = cmd_audit_regime()

    elif args.command == "model":
        if args.action == "current":
            success = cmd_model_current()
        elif args.action == "promote":
            if not args.version:
                print("Error: model promote requires a version (e.g., daily_v3)")
                success = False
            else:
                success = cmd_model_promote(args.version)
        elif args.action == "rollback":
            success = cmd_model_rollback()
        elif args.action == "retire":
            if not args.version:
                print("Error: model retire requires a version (e.g., daily_v1)")
                success = False
            else:
                success = cmd_model_retire(args.version)

    elif args.command == "label":
        if args.action == "mature":
            success = dispatch("mature_labels")

    elif args.command == "ecology":
        success = cmd_ecology(args.action)

    elif args.command == "evolve":
        success = cmd_evolve(args)

    elif args.command == "species":
        success = cmd_species(args)

    elif args.command == "pattern-advisor":
        success = cmd_pattern_advisor(args)

    elif args.command == "web":
        mode = getattr(args, "mode", "streamlit")
        success = cmd_web(args.port, mode)

    elif args.command == "civilization":
        success = cmd_civilization(args)

    elif args.command == "universe":
        success = cmd_universe(args)

    elif args.command == "guidance":
        success = _cmd_guidance(args)

    elif args.command == "refresh":
        success = _cmd_pattern_advisor_refresh(args)

    # --- Legacy commands ---
    elif args.command == "predict":
        kwargs = {}
        if hasattr(args, "date") and args.date:
            kwargs["target_date"] = args.date
        success = dispatch("predict_latest", **kwargs)
    elif args.command == "incremental":
        success = dispatch("train_incremental")
    elif args.command == "mature_labels":
        success = dispatch("mature_labels")
    elif args.command == "prediction_audit":
        success = dispatch("prediction_audit")
    elif args.command == "research":
        success = dispatch("research_feature")
    elif args.command == "walkforward":
        success = dispatch("validate_walkforward")
    elif args.command == "production":
        success = dispatch("production_daily")
    elif args.command == "status":
        success = status()
    else:
        parser.print_help()
        success = False

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
