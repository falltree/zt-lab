#!/usr/bin/env python3
"""TrainHub 快速测试脚本 - 使用少量数据验证完整流程"""

import polars as pl
import pandas as pd
from pathlib import Path

def get_sample_data(n_dates=60, n_stocks=100):
    """获取少量样本数据进行测试"""
    cs_path = Path('storage/cs/daily')

    all_dfs = []
    for year in sorted(cs_path.iterdir(), reverse=True):
        if not year.name.startswith('year='):
            continue
        for month in sorted(year.iterdir(), reverse=True):
            if not month.name.startswith('month='):
                continue
            data_file = month / 'data.parquet'
            if data_file.exists():
                df = pl.read_parquet(data_file)
                all_dfs.append(df)
        if len(all_dfs) >= 4:
            break

    if not all_dfs:
        print("ERROR: No data found!")
        return None

    full_df = pl.concat(all_dfs)

    if 'date' in full_df.columns:
        dates = sorted(full_df['date'].unique().to_list())
        if len(dates) > n_dates:
            dates = dates[-n_dates:]

        filtered = full_df.filter(pl.col('date').is_in(dates))
    else:
        filtered = full_df

    id_col = 'symbol_index' if 'symbol_index' in filtered.columns else 'stock_code'
    if id_col in filtered.columns:
        stocks = filtered[id_col].unique().to_list()[:n_stocks]
        filtered = filtered.filter(pl.col(id_col).is_in(stocks))

    print(f"Test data: {len(filtered)} records, dates={len(dates) if 'date' in filtered.columns else 'N/A'}, stocks={len(filtered[id_col].unique()) if id_col in filtered.columns else 'N/A'}")
    return filtered


def test_loader():
    """测试 Loader"""
    print("\n" + "="*60)
    print("1. 测试 Loader")
    print("="*60)

    from trainer.loader import Loader
    from utils.config import load_config

    config = load_config()
    loader = Loader(config, periods=['daily'])

    sample_df = get_sample_data()
    if sample_df is None:
        return False

    loader.cache['cs_daily'] = sample_df

    print(f"✓ Loader 初始化成功")
    print(f"  数据量: {len(sample_df)} 条")
    return True


def test_ic_engine():
    """测试 IC Engine"""
    print("\n" + "="*60)
    print("2. 测试 IC Engine")
    print("="*60)

    from trainer.ic_engine import ICEngine
    from utils.config import load_config

    config = load_config()
    ic_engine = ICEngine(config)
    ic_engine.holding_period = 5

    sample_df = get_sample_data(n_dates=60)
    if sample_df is None:
        return False

    ic_results = ic_engine.calculate_ic(sample_df, parallel=True)

    print(f"✓ IC 计算完成")
    print(f"  因子数: {len(ic_results)}")

    if ic_results:
        summary = ic_engine.get_ic_summary(ic_results)
        top_factors = summary.head(5)
        print(f"  IC 最高的前5个因子:")
        for _, row in top_factors.iterrows():
            ic_val = row['spearman_ic']
            if not pd.isna(ic_val):
                print(f"    {row['factor']}: {ic_val:.4f}")

    return True


def test_model_trainer():
    """测试 Model Trainer"""
    print("\n" + "="*60)
    print("3. 测试 Model Trainer")
    print("="*60)

    from trainer.model_trainer import ModelTrainer
    from trainer.ic_engine import ICEngine
    from utils.config import load_config

    config = load_config()
    ic_engine = ICEngine(config)
    ic_engine.holding_period = 5
    model_trainer = ModelTrainer(config)

    sample_df = get_sample_data(n_dates=60)
    if sample_df is None:
        return False

    ic_results = ic_engine.calculate_ic(sample_df)
    significant_factors = ic_engine.select_significant_factors(ic_results)

    if not significant_factors:
        print("  无显著因子，使用全部因子")
        significant_factors = list(ic_results.keys())[:10]

    print(f"  使用因子数: {len(significant_factors)}")

    X, y, dates = model_trainer.prepare_data(sample_df, significant_factors)
    print(f"  训练数据: {len(X)} 样本")

    if len(X) < 50:
        print("  数据不足，跳过训练")
        return True

    result = model_trainer.train(X, y, significant_factors, method='linear')

    if result:
        print(f"✓ 模型训练成功")
        print(f"  CV R2: {result['mean_cv_score']:.4f}")
        print(f"  样本数: {result['n_samples']}")

    return True


def test_walkforward():
    """测试 WalkForward"""
    print("\n" + "="*60)
    print("4. 测试 WalkForward")
    print("="*60)

    from trainer.walkforward import WalkForward
    from trainer.ic_engine import ICEngine
    from utils.config import load_config

    config = load_config()
    ic_engine = ICEngine(config)
    ic_engine.holding_period = 5
    wf = WalkForward(config)
    wf.holding_period = 5
    wf.n_steps = 3

    sample_df = get_sample_data(n_dates=60)
    if sample_df is None:
        return False

    ic_results = ic_engine.calculate_ic(sample_df)
    significant_factors = ic_engine.select_significant_factors(ic_results)

    if not significant_factors:
        significant_factors = list(ic_results.keys())[:5]

    results = wf.run_walkforward(sample_df, significant_factors)

    if results is not None and len(results) > 0:
        print(f"✓ WalkForward 完成")
        print(f"  步数: {len(results)}")
        summary = wf.get_summary(results)
        if summary:
            print(f"  平均IC: {summary['mean_ic']:.4f}")
            print(f"  IC IR: {summary['ic_ir']:.4f}")
    else:
        print("  (数据不足，跳过)")

    return True


def test_output_engine():
    """测试 Output Engine"""
    print("\n" + "="*60)
    print("5. 测试 Output Engine")
    print("="*60)

    from trainer.output_engine import OutputEngine
    from utils.config import load_config

    config = load_config()
    output_engine = OutputEngine(config)

    ic_results = {
        'factor1': {'spearman_ic': 0.05, 't_stat': 2.5, 'n': 1000, 'is_significant': True},
        'factor2': {'spearman_ic': -0.03, 't_stat': 1.5, 'n': 1000, 'is_significant': False},
    }

    ic_summary = pd.DataFrame([
        {'factor': 'factor1', 'spearman_ic': 0.05, 't_stat': 2.5, 'is_significant': True},
        {'factor': 'factor2', 'spearman_ic': -0.03, 't_stat': 1.5, 'is_significant': False},
    ])

    path = output_engine.export_ic_results(ic_results, period='daily')
    print(f"✓ IC结果导出: {path}")

    path = output_engine.export_ic_summary(ic_summary, period='daily')
    print(f"✓ IC摘要导出: {path}")

    return True


def test_full_pipeline():
    """测试完整流程"""
    print("\n" + "="*60)
    print("6. 测试完整训练流程")
    print("="*60)

    from trainhub import TrainHub
    from utils.config import load_config

    config = load_config()
    config['trainer']['holding_period'] = 5

    sample_df = get_sample_data(n_dates=60, n_stocks=200)
    if sample_df is None:
        print("ERROR: No sample data")
        return False

    th = TrainHub(config, periods=['daily'])
    th.ic_engine.holding_period = 5
    th.walkforward.holding_period = 5

    th.loader.cache['cs_daily'] = sample_df

    try:
        result = th._run_full_pipeline(periods=['daily'], methods=['linear'], force=True)

        if result:
            print(f"✓ 完整训练流程成功!")
            print(f"  显著因子数: {len(result.get('significant_factors', []))}")
            wf_summary = result.get('wf_summary', {})
            if wf_summary:
                print(f"  WF平均IC: {wf_summary.get('mean_ic', 0):.4f}")
        else:
            print("  训练流程返回 None (可能是无显著因子)")
    except Exception as e:
        print(f"  训练流程异常: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def main():
    print("="*60)
    print("TrainHub 快速测试")
    print("="*60)

    tests = [
        ("Loader", test_loader),
        ("IC Engine", test_ic_engine),
        ("Model Trainer", test_model_trainer),
        ("WalkForward", test_walkforward),
        ("Output Engine", test_output_engine),
        ("Full Pipeline", test_full_pipeline),
    ]

    results = []
    for name, test_func in tests:
        try:
            ok = test_func()
            results.append((name, ok))
        except Exception as e:
            print(f"✗ {name} 测试失败: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    for name, ok in results:
        status = "✓ 通过" if ok else "✗ 失败"
        print(f"  {name}: {status}")

    all_passed = all(ok for _, ok in results)
    print("\n" + ("全部测试通过!" if all_passed else "存在失败测试"))

    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
