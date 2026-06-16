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
from trainer.registry.pipeline_registry import PipelineRegistry, get_pipeline, list_pipelines
from trainer.utils.memory_manager import MemoryManager
from trainer.production.prediction_store import PredictionStore
from trainer.registry.model_registry import ModelRegistry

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


def _cmd_civilization_v2_predict(args):
    """ACOS 2.1-7: 文明预测Top20 (via CivilizationRuntime)"""
    from trainer.civilization.civilization_runtime import CivilizationRuntime

    date_str = getattr(args, 'date', None)
    n = getattr(args, 'n', 20)

    print(f"\n{'='*60}")
    print(f" ACOS 2.1-7: Civilization Predict — {date_str or 'latest'}")
    print(f"{'='*60}")

    result = CivilizationRuntime.predict(date_str=date_str, n=n)

    if result.get("extinction", False):
        print(f"  ⚠ EXTINCTION STATE — 文明灭绝")
        print(f"  建议: 保持现金，等待生态恢复")
        print()
        return True

    print(f"  Niche: {result.get('niche_signature', 'N/A')}")
    print(f"  Regime: {result.get('regime', 'N/A')}")

    strategy_name_map = {
        "Guardian": "守护者", "Hunter": "猎手",
        "Citizen": "公民", "Explorer": "探索者"
    }
    strategy_alloc = result.get("strategy_allocation", {})
    if strategy_alloc:
        print(f"\n  策略分配:")
        for st, w in sorted(strategy_alloc.items(), key=lambda x: -x[1]):
            name = strategy_name_map.get(st, st)
            print(f"    {name}: {w:.1%}")

    top_n = result.get("top_n", [])
    if top_n:
        print(f"\n  Top {len(top_n)} 推荐:")
        print(f"  {'#':<4} {'代码':<10} {'文明评分':>10}")
        print(f"  {'─'*4} {'─'*10} {'─'*10}")
        for i, stock in enumerate(top_n[:n], 1):
            code = stock.get("code", "")
            score = stock.get("civilization_score", 0)
            print(f"  {i:<4} {code:<10} {score:>10.2f}")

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


def _cmd_civilization_v2_replay(args):
    """ACOS 2.1-7: Bootstrap Replay — 使用CivilizationAllocator（ACOS正确流程）

    正确流程:
        MarketSnapshot → Ecology Pools → Species Alpha (genome进化权重) →
        IC方向校正 → Pool Boost → Portfolio Construction →
        Theme/Size/Quality Overlay → Diversification → 唯一Top20

    不再使用CivilizationRuntime的硬编码因子权重。
    """
    from engines.acos.civilization_allocator import CivilizationAllocator
    from engines.universe.symbol_name_map import SymbolNameMap
    from core.path_guard import PathGuard
    from datetime import date as date_type
    import polars as pl
    import os

    n_days = getattr(args, 'n_days', 40)
    start_date = getattr(args, 'start_date', None)
    end_date = getattr(args, 'end_date', None)

    # 获取交易日列表
    trading_dates = []
    for y in range(2022, 2027):
        for m in range(1, 13):
            f = PathGuard.get_project_root() / "storage" / "raw" / "daily" / f"year={y}" / f"month={m:02d}" / "data.parquet"
            if f.exists():
                raw = PathGuard.read_parquet(str(f))
                dates = sorted(raw["date"].unique().to_list())
                trading_dates.extend(dates)
    trading_dates = sorted(set(trading_dates))

    # 确定replay范围
    if start_date:
        sd = date_type(*[int(x) for x in start_date.split("-")])
    else:
        sd = trading_dates[-n_days] if len(trading_dates) > n_days else trading_dates[0]

    if end_date:
        ed = date_type(*[int(x) for x in end_date.split("-")])
    else:
        ed = trading_dates[-1]

    replay_dates = [d for d in trading_dates if sd <= d <= ed]

    print(f"\n{'='*60}")
    print(f" ACOS 2.1 Civilization Replay ({sd} ~ {ed})")
    print(f" 使用CivilizationAllocator（genome进化权重 + IC校正 + Pool Boost）")
    print(f"{'='*60}")
    print(f"  交易日数: {len(replay_dates)}")

    # 加载名称映射
    name_map = SymbolNameMap.get_name_map()

    n_success = 0
    n_fail = 0

    for i, d in enumerate(replay_dates):
        date_str = f"{d.year}-{d.month:02d}-{d.day:02d}"
        try:
            result = CivilizationAllocator.build_top20(date_str)

            # 保存top20到predictions
            date_key = f"{d.year}{d.month:02d}{d.day:02d}"
            pred_dir = PathGuard.get_project_root() / "storage" / "predictions" / date_key
            PathGuard.ensure_dir(pred_dir)

            rows = []
            for r in result.data:
                sym = r.get("symbol", "")
                rows.append({
                    "symbol": sym,
                    "name": name_map.get(sym, r.get("name", "")),
                    "rank": r.get("rank", 0),
                    "civilization_score": r.get("score", 0.0),
                    "size_class": r.get("size_class", ""),
                    "industry": r.get("industry", ""),
                })

            if rows:
                pred_df = pl.DataFrame(rows)
                PathGuard.write_parquet(pred_df, str(pred_dir / "top20.parquet"))
                n_success += 1

            if (i + 1) % 20 == 0 or i == len(replay_dates) - 1:
                regime = result.snapshot.market_regime
                risk = result.snapshot.risk_appetite
                theme = result.snapshot.lead_theme
                print(f"  [{i+1}/{len(replay_dates)}] {date_str} regime={regime} risk={risk} theme={theme}")

        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  [{i+1}/{len(replay_dates)}] {date_str} FAILED: {e}")

    print(f"\n  完成: {n_success} 成功, {n_fail} 失败 / {len(replay_dates)} 天")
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
        print("  ACOS 2.1 V2 (推荐):")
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
        print("        th civilization v2-predict [--date YYYY-MM-DD] [--n 20]")
        print("        th civilization v2-runtime [--date YYYY-MM-DD]")
        print("        th civilization v2-replay [--n-days 40] [--start-date 2026-01-05] [--end-date 2026-06-10]")
        print("        th civilization v2-drift")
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

    civ_v2_predict = civ_sub.add_parser("v2-predict", help="ACOS 2.1-7: 文明预测Top20")
    civ_v2_predict.add_argument("--date", help="目标日期 (默认最新)")
    civ_v2_predict.add_argument("--n", type=int, default=20, help="TopN (默认20)")

    civ_v2_runtime = civ_sub.add_parser("v2-runtime", help="ACOS 2.1-7: 文明运行时每日流程")
    civ_v2_runtime.add_argument("--date", help="目标日期 (默认今天)")

    civ_v2_replay = civ_sub.add_parser("v2-replay", help="ACOS 2.1-7: Bootstrap Replay")
    civ_v2_replay.add_argument("--n-days", type=int, default=40, help="重演天数 (默认40)")
    civ_v2_replay.add_argument("--start-date", type=str, default=None, help="起始日期 (YYYY-MM-DD, 指定后忽略n-days)")
    civ_v2_replay.add_argument("--end-date", type=str, default=None, help="结束日期 (YYYY-MM-DD, 默认最新交易日)")

    civ_sub.add_parser("v2-drift", help="ACOS 2.1-7: Reality Drift Monitor")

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

    elif args.command == "web":
        mode = getattr(args, "mode", "streamlit")
        success = cmd_web(args.port, mode)

    elif args.command == "civilization":
        success = cmd_civilization(args)

    elif args.command == "universe":
        success = cmd_universe(args)

    elif args.command == "guidance":
        success = _cmd_guidance(args)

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
