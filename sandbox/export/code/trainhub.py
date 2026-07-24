#!/usr/bin/env python3
import sys
import argparse
from datetime import date

from core.path_guard import PathGuard
from core.logger import Logger
from core.state_manager import StateManager
from trainer.registry.pipeline_registry import PipelineRegistry, get_pipeline, list_pipelines
from trainer.utils.memory_manager import MemoryManager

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
}


def dispatch(command: str, **kwargs) -> bool:
    pipeline_name = COMMAND_TO_PIPELINE.get(command)
    if pipeline_name is None:
        logger.error(f"Unknown command: {command}")
        logger.info(f"Available commands: {list(COMMAND_TO_PIPELINE.keys())}")
        return False

    pipeline = get_pipeline(pipeline_name)
    if pipeline is None:
        logger.error(f"Pipeline '{pipeline_name}' not registered. Available: {[p['name'] for p in list_pipelines()]}")
        return False

    logger.info(f"Dispatching → {pipeline_name} (layer={pipeline.layer})")
    return pipeline.run(**kwargs)


def status():
    logger.info("=" * 80)
    logger.info("TrainHub Status")
    logger.info("=" * 80)

    StateManager.load()

    print("\nLast Updates:")
    for key in ["trainhub", "predict", "production_daily"]:
        last_update = StateManager.get_last_update(key)
        print(f"  {key}: {last_update or 'Never'}")

    daily_model = PathGuard.get_model_path("production", "daily_model.txt")
    hybrid_model = PathGuard.get_model_path("production", "hybrid_model.txt")
    print(f"\nDaily model:    {'Exists' if PathGuard.exists(daily_model) else 'Not found'}")
    print(f"Hybrid model:   {'Exists' if PathGuard.exists(hybrid_model) else 'Not found'}")

    pred_path = PathGuard.get_predictions_path("latest", "top20.parquet")
    print(f"Latest prediction: {'Exists' if PathGuard.exists(pred_path) else 'Not found'}")

    research_path = PathGuard.get_project_root() / "storage" / "research" / "daily_ic.parquet"
    print(f"Research cache: {'Exists' if research_path.exists() else 'Not found'}")

    regime_model = PathGuard.get_project_root() / "storage" / "models" / "regime" / "regime_model.pkl"
    print(f"Regime model:   {'Exists' if regime_model.exists() else 'Not found'}")

    print("\nRegistered Pipelines:")
    for p in list_pipelines():
        print(f"  {p['name']:<25} layer={p['layer']:<12} {p['description']}")

    MemoryManager.log_status("status")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="TrainHub - 工业级统一训练入口 (Registry→Pipeline→Engine)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
可用命令:
  train fast         快速训练: 2yr数据, 快速IC, 快速WF
  train default      默认训练: 5yr数据, 完整feature selection, 完整walkforward
  train strict       严格训练: 8yr数据, 完整WalkForward, regime validation
  predict            生产预测: load model → predict latest → top20
  incremental        增量更新: 最近60天 online update, warm start
  research           研究模式: IC/feature audit, 不训练生产模型
  walkforward        Rolling WalkForward回测
  production         每日生产: predict + live IC + drift check
  status             显示系统状态和已注册Pipeline

架构:
  trainhub.py (命令分发器)
       ↓
  PipelineRegistry (注册中心)
       ↓
  Pipeline.run() (流程编排)
       ↓
  Engine Layer (具体算法: ic_engine, lgb_ranker, walkforward, ...)
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    train_parser = subparsers.add_parser("train", help="训练模型")
    train_parser.add_argument("mode", nargs="?", default="default",
                              choices=["default", "fast", "strict", "production_v2"],
                              help="训练模式: fast/default/strict/production_v2")

    predict_parser = subparsers.add_parser("predict", help="生产预测: load model → predict latest → top20")
    predict_parser.add_argument("--date", help="指定预测日期 (YYYY-MM-DD), 默认为最新日期")
    subparsers.add_parser("incremental", help="增量更新: matured labels → warm start update")
    subparsers.add_parser("mature_labels", help="标签成熟: 检查T+5成熟日期，计算label")
    subparsers.add_parser("research", help="研究模式: IC/feature audit, 不训练生产模型")
    subparsers.add_parser("walkforward", help="Rolling WalkForward回测")
    subparsers.add_parser("production", help="每日生产: predict + live IC + drift check")
    subparsers.add_parser("status", help="显示系统状态和已注册Pipeline")

    args = parser.parse_args()

    if args.command == "train":
        pipeline_key = f"train_{args.mode}"
        success = dispatch(pipeline_key)
    elif args.command == "predict":
        kwargs = {}
        if hasattr(args, "date") and args.date:
            kwargs["target_date"] = args.date
        success = dispatch("predict_latest", **kwargs)
    elif args.command == "incremental":
        success = dispatch("train_incremental")
    elif args.command == "mature_labels":
        success = dispatch("mature_labels")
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
