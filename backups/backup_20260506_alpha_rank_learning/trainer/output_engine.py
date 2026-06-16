import pandas as pd
import numpy as np
import polars as pl
import os
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('output_engine')

class OutputEngine:
    """输出引擎 - 支持多周期输出"""

    def __init__(self, config):
        self.config = config
        self.output_dir = Path('storage/models/output')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    def export_ic_results(
        self,
        ic_results: Dict[str, Dict],
        period: str = 'daily',
        filename: str = None
    ) -> str:
        """导出IC分析结果"""
        if filename is None:
            filename = f"ic_results_{period}_{self.timestamp}.csv"

        df = pd.DataFrame(ic_results).T
        df = df.sort_values('spearman_ic', ascending=False)

        output_path = self.output_dir / period / 'ic'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        df.to_csv(filepath, encoding='utf-8-sig')
        logger.info(f"IC results exported to {filepath}")
        return str(filepath)

    def export_ic_summary(
        self,
        ic_summary: pd.DataFrame,
        period: str = 'daily',
        filename: str = None
    ) -> str:
        """导出IC汇总报告"""
        if filename is None:
            filename = f"ic_summary_{period}_{self.timestamp}.csv"

        output_path = self.output_dir / period / 'ic'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        ic_summary.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"IC summary exported to {filepath}")
        return str(filepath)

    def export_top_stocks(
        self,
        top_stocks: pd.DataFrame,
        period: str = 'daily',
        filename: str = None
    ) -> str:
        """导出Top N股票"""
        if filename is None:
            filename = f"top_stocks_{period}_{self.timestamp}.csv"

        output_path = self.output_dir / period / 'stocks'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        top_stocks.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"Top stocks exported to {filepath}")
        return str(filepath)

    def export_model_weights(
        self,
        weights: Dict[str, float],
        period: str = 'daily',
        method: str = 'linear',
        filename: str = None
    ) -> str:
        """导出模型权重"""
        if filename is None:
            filename = f"model_weights_{period}_{method}_{self.timestamp}.csv"

        df = pd.DataFrame({
            'factor': list(weights.keys()),
            'weight': list(weights.values())
        })
        df = df.sort_values('weight', ascending=False)

        output_path = self.output_dir / period / 'weights'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"Model weights exported to {filepath}")
        return str(filepath)

    def export_walkforward_results(
        self,
        results: pd.DataFrame,
        period: str = 'daily',
        filename: str = None
    ) -> str:
        """导出WalkForward结果"""
        if filename is None:
            filename = f"walkforward_{period}_{self.timestamp}.csv"

        output_path = self.output_dir / period / 'walkforward'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        results.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"WalkForward results exported to {filepath}")
        return str(filepath)

    def export_alpha_scores(
        self,
        factor_df: pl.DataFrame,
        alpha_col: str = 'alpha_score',
        period: str = 'daily',
        filename: str = None
    ) -> str:
        """导出Alpha预测分数"""
        if filename is None:
            filename = f"alpha_scores_{period}_{self.timestamp}.parquet"

        output_path = self.output_dir / period / 'alpha'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        if isinstance(factor_df, pl.DataFrame):
            factor_df.write_parquet(filepath)
        else:
            factor_df.to_csv(filepath, index=False, encoding='utf-8-sig')

        logger.info(f"Alpha scores exported to {filepath}")
        return str(filepath)

    def export_model(
        self,
        model_result: Dict[str, Any],
        period: str = 'daily',
        method: str = 'linear',
        tag: str = None
    ) -> str:
        """导出模型文件"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if tag:
            filename = f"model_{period}_{method}_{tag}_{timestamp}.pkl"
        else:
            filename = f"model_{period}_{method}_{timestamp}.pkl"

        output_path = self.output_dir / period / 'models'
        output_path.mkdir(parents=True, exist_ok=True)
        filepath = output_path / filename

        with open(filepath, 'wb') as f:
            pickle.dump(model_result, f)

        logger.info(f"Model exported to {filepath}")
        return str(filepath)

    def export_multi_period_results(
        self,
        results_by_period: Dict[str, Any],
        result_type: str = 'ic'
    ) -> Dict[str, str]:
        """导出多周期结果"""
        exported = {}
        for period, results in results_by_period.items():
            if result_type == 'ic':
                if isinstance(results, dict):
                    exported[period] = self.export_ic_results(results, period)
                elif isinstance(results, pd.DataFrame):
                    exported[period] = self.export_ic_summary(results, period)
            elif result_type == 'walkforward':
                exported[period] = self.export_walkforward_results(results, period)
            elif result_type == 'alpha':
                exported[period] = self.export_alpha_scores(results, period=period)
        return exported

    def generate_report(
        self,
        ic_summary: pd.DataFrame,
        top_stocks: pd.DataFrame,
        model_weights: pd.DataFrame = None,
        walkforward_summary: Dict = None,
        walkforward_results: pd.DataFrame = None,
        period: str = 'daily'
    ) -> str:
        """生成综合报告"""
        report = f"""
================================================================================
AlphaMine 量化研究报告
================================================================================

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
周期: {period}

--------------------------------------------------------------------------------
1. 因子IC分析结果
--------------------------------------------------------------------------------
共分析 {len(ic_summary)} 个因子
显著因子数量: {ic_summary['is_significant'].sum() if 'is_significant' in ic_summary.columns else 'N/A'}

IC最高的前10个因子:
{ic_summary[['factor', 'spearman_ic', 't_stat']].head(10).to_string(index=False) if len(ic_summary) > 0 else 'N/A'}

"""

        if model_weights is not None and len(model_weights) > 0:
            report += f"""
--------------------------------------------------------------------------------
2. 模型权重
--------------------------------------------------------------------------------
{model_weights.to_string(index=False)}

"""

        if top_stocks is not None and len(top_stocks) > 0:
            report += f"""
--------------------------------------------------------------------------------
3. Top {len(top_stocks)} 股票
--------------------------------------------------------------------------------
{top_stocks[['stock_code', 'alpha_score', 'weight']].head(50).to_string(index=False) if 'stock_code' in top_stocks.columns else top_stocks.head(50).to_string(index=False)}

"""

        if walkforward_summary:
            report += f"""
--------------------------------------------------------------------------------
4. WalkForward 回测结果
--------------------------------------------------------------------------------
回测步数: {walkforward_summary.get('n_steps', 'N/A')}
平均IC: {walkforward_summary.get('mean_ic', 0):.4f}
IC标准差: {walkforward_summary.get('std_ic', 0):.4f}
IC信息比率: {walkforward_summary.get('ic_ir', 0):.4f}
正IC比例: {walkforward_summary.get('positive_ic_ratio', 0):.2%}
最佳IC: {walkforward_summary.get('best_ic', 0):.4f}
最差IC: {walkforward_summary.get('worst_ic', 0):.4f}
平均多空收益: {walkforward_summary.get('mean_long_short', 0):.4f}

"""

        if walkforward_results is not None and len(walkforward_results) > 0:
            report += f"""
--------------------------------------------------------------------------------
5. WalkForward 详细结果
--------------------------------------------------------------------------------
{walkforward_results[['step', 'test_start', 'test_end', 'ic', 'long_short_return']].to_string(index=False)}

"""

        report += """
================================================================================
                              报告结束
================================================================================
"""

        output_path = self.output_dir / period / 'reports'
        output_path.mkdir(parents=True, exist_ok=True)
        report_path = output_path / f"report_{period}_{self.timestamp}.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        logger.info(f"Report generated: {report_path}")
        return str(report_path)

    def load_latest_alpha(self, period: str = 'daily') -> Optional[str]:
        """获取最新Alpha文件路径"""
        alpha_dir = self.output_dir / period / 'alpha'
        if not alpha_dir.exists():
            return None

        files = list(alpha_dir.glob('alpha_scores_*.parquet'))
        if not files:
            return None

        latest = max(files, key=lambda p: p.stat().st_mtime)
        return str(latest)

    def load_alpha_scores(self, period: str = 'daily', date: str = None) -> Optional[pl.DataFrame]:
        """加载Alpha分数"""
        latest_path = self.load_latest_alpha(period)
        if latest_path is None:
            return None

        try:
            df = pl.read_parquet(latest_path)
            if date is not None:
                df = df.filter(pl.col('date') == date)
            return df
        except Exception as e:
            logger.error(f"Failed to load alpha scores: {e}")
            return None

    def get_output_summary(self, period: str = 'daily') -> Dict:
        """获取输出目录摘要"""
        summary = {}
        period_dir = self.output_dir / period

        if not period_dir.exists():
            return {'exists': False}

        for subdir in ['ic', 'stocks', 'weights', 'walkforward', 'alpha', 'models', 'reports']:
            subdir_path = period_dir / subdir
            if subdir_path.exists():
                files = list(subdir_path.glob('*'))
                summary[subdir] = {
                    'count': len(files),
                    'latest': max(files, key=lambda p: p.stat().st_mtime).name if files else None
                }

        return {'exists': True, **summary}

    def cleanup_old_files(self, period: str = 'daily', keep_latest: int = 5):
        """清理旧文件"""
        period_dir = self.output_dir / period
        if not period_dir.exists():
            return

        for subdir in ['ic', 'stocks', 'weights', 'walkforward', 'alpha', 'models']:
            subdir_path = period_dir / subdir
            if not subdir_path.exists():
                continue

            files = sorted(subdir_path.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True)
            for f in files[keep_latest:]:
                try:
                    f.unlink()
                    logger.debug(f"Deleted old file: {f}")
                except Exception as e:
                    logger.warning(f"Failed to delete {f}: {e}")
