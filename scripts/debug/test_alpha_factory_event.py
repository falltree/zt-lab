#!/usr/bin/env python3
"""
测试事件驱动Alpha Factory（自动进化版）- 工业级方案
包含：Alpha组合优化 + 风险约束

核心流程：
1. Event Engine → 生成事件因子
2. Alpha Generator → 自动生成结构化组合（含事件衰减）
3. IC Engine Matrix → 矩阵级并行IC计算
4. Alpha Audit V2 → 宽松筛选 + 多轮组合评估
5. Alpha Combiner → 组合优化（选TopK + 去相关 + 权重分配）
6. Risk Manager → 风险控制（标准化 + 截断）
7. Alpha Selector → 最终输出
"""

import polars as pl
from typing import Dict
from trainer.event_engine_v2 import EventEngineV2
from trainer.alpha_generator import AlphaGenerator
from trainer.ic_engine_matrix import ICEngineMatrix
from trainer.alpha_audit import AlphaAudit
from trainer.alpha_combiner import AlphaCombiner
from trainer.risk_manager import RiskManager
from trainer.alpha_selector import AlphaSelector
from trainer.loader import Loader
from utils.config import load_config
from utils.logger import AlphaLogger

logger = AlphaLogger('test_alpha_factory_event')


def evaluate_final_alpha(df: pl.DataFrame, alpha_col: str = "alpha_final") -> Dict:
    """
    评估最终组合Alpha的IC

    Args:
        df: 数据
        alpha_col: 最终Alpha列名

    Returns:
        评估结果
    """
    logger.info(f"Evaluating final alpha: {alpha_col}...")

    # 计算IC
    ic_by_date = (
        df.group_by("date")
          .agg([pl.corr(alpha_col, "label").alias("ic")])
          .filter(pl.col("ic").is_not_nan())
    )

    if ic_by_date.height < 5:
        logger.warning("Not enough valid IC data")
        return None

    stats = ic_by_date.select([
        pl.col("ic").mean().alias("ic_mean"),
        pl.col("ic").std().alias("ic_std"),
        (pl.col("ic") > 0).mean().alias("pos_rate"),
    ])

    stats = stats.with_columns([
        (pl.col("ic_mean") / (pl.col("ic_std") + 1e-8)).alias("ic_ir")
    ])

    result = stats.to_dicts()[0]
    result["n_days"] = ic_by_date.height

    logger.info(f"✅ Final Alpha Evaluation:")
    logger.info(f"  - IC均值: {result['ic_mean']:.4f}")
    logger.info(f"  - IC_IR: {result['ic_ir']:.4f}")
    logger.info(f"  - 正率: {result['pos_rate']:.1%}")
    logger.info(f"  - 有效天数: {result['n_days']}")

    return result


def test_full_pipeline(years=[2024, 2025]):
    """测试完整的事件驱动Alpha Factory流程（工业级方案）"""
    logger.info("=" * 80)
    logger.info("Event-Driven Alpha Factory (Industrial Grade + Combo)")
    logger.info("=" * 80)

    config = load_config()
    loader = Loader(config)

    # === 1. 加载数据 ===
    logger.info("\nStep 1/8: Loading data...")
    df = loader._load_single_period('daily', years=years)

    if df is None:
        logger.error("Failed to load data")
        return None

    logger.info(f"Loaded {df.height:,} records")

    if 'label' not in df.columns:
        if 'future_return' not in df.columns and 'close' in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
            ])
        df = df.with_columns([pl.col('future_return').alias('label')])

    # === 2. Event Engine ===
    logger.info("\nStep 2/8: Generating events...")
    event_engine = EventEngineV2()
    df = event_engine.generate(df)

    event_cols = [c for c in df.columns if c.startswith('ev_')]
    logger.info(f"Generated {len(event_cols)} event factors")

    # === 3. Alpha Generator (含事件衰减) ===
    logger.info("\nStep 3/8: Generating alpha combinations (with event decay)...")
    alpha_gen = AlphaGenerator()
    df = alpha_gen.generate(df)

    alpha_summary = alpha_gen.get_alpha_summary(df)
    logger.info(f"Generated {alpha_summary['total_alphas']} alpha combinations")

    # === 4. IC Engine Matrix ===
    logger.info("\nStep 4/8: Computing IC (matrix parallel)...")
    ic_engine = ICEngineMatrix()
    ic_df = ic_engine.compute(df)

    if ic_df.is_empty():
        logger.error("No valid alpha found")
        return None

    logger.info(f"\n{ic_engine.get_report(ic_df=ic_df)}")

    # === 5. Alpha Audit (宽松筛选) ===
    logger.info("\nStep 5/8: Auditing alphas (loose filter)...")
    auditor = AlphaAudit()
    loose_filtered = auditor.filter_loose(ic_df, top_k=100)

    # === 6. Alpha Combiner (组合优化) ===
    logger.info("\nStep 6/8: Combining alphas...")
    combiner = AlphaCombiner(max_corr=0.7, top_k=30, min_ic_ir=0.1)
    df, weights, weight_map = combiner.execute(df, loose_filtered)

    # === 7. Risk Manager (风险控制) ===
    logger.info("\nStep 7/8: Applying risk control...")
    risk_mgr = RiskManager(clip_min=-3, clip_max=3)
    df, risk_stats = risk_mgr.apply_with_stats(df, "alpha_combo")

    # === 8. 评估最终结果 ===
    logger.info("\nStep 8/8: Evaluating final alpha...")
    final_eval = evaluate_final_alpha(df, "alpha_final")

    # === 保存结果 ===
    output_path = f"storage/models/output/daily/alpha/event_alpha_factory_combo_{'_'.join(map(str, years))}.parquet"
    df.write_parquet(output_path)
    logger.info(f"\n✅ Results saved to {output_path}")

    logger.info("\n" + "=" * 80)
    logger.info("Event-Driven Alpha Factory (Industrial Grade + Combo) Completed!")
    logger.info("=" * 80)

    return {
        "final_eval": final_eval,
        "weights": weights,
        "weight_map": weight_map,
        "ic_df": ic_df,
        "output_path": output_path,
    }


if __name__ == "__main__":
    result = test_full_pipeline(years=[2024, 2025])
    
    if result and result["final_eval"]:
        print("\n" + "=" * 80)
        print("🎉 TEST RESULT SUMMARY")
        print("=" * 80)
        print(f"\n📊 Final Alpha Performance:")
        print(f"  - IC均值: {result['final_eval']['ic_mean']:.4f}")
        print(f"  - IC_IR: {result['final_eval']['ic_ir']:.4f}")
        print(f"  - 正率: {result['final_eval']['pos_rate']:.1%}")
        print(f"  - 有效天数: {result['final_eval']['n_days']}")
        print(f"\n📈 Output path: {result['output_path']}")
        print("\n" + "=" * 80)
