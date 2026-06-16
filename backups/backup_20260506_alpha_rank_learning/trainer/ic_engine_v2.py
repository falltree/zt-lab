"""
IC分析引擎 v2 - 基于因子状态变化的IC计算

核心思想：因子预测能力来自于"状态变化"而不是"绝对值"
- 因子从高位→低位的变化
- 因子从低位→高位的变化
- 金叉/死叉信号
- 方向变化信号
- 穿越关键阈值（0线、超买超卖线）
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('ic_engine_v2')

class ICEngineV2:
    """IC分析引擎 v2 - 基于因子状态变化"""

    def __init__(self, config):
        self.config = config
        self.ic_threshold = config['trainer']['ic_threshold']
        self.t_stat_threshold = config['trainer']['t_stat_threshold']
        self.holding_period = config['trainer']['holding_period']
        self.max_workers = config.get('engines', {}).get('num_processes', 6)
        self.sample_size = 30000

    def calculate_ic(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str] = None,
        holding_period: int = None,
        parallel: bool = True
    ) -> Dict[str, Dict]:
        """计算所有因子的IC - 使用状态变化"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return(df, holding_period)

        if factor_list is None:
            factor_list = self._get_factor_columns(df)

        if not factor_list:
            logger.warning("No factor columns found")
            return {}

        logger.info(f"Calculating IC for {len(factor_list)} factors (state-change mode)")

        ic_results = {}
        for factor in factor_list:
            # 计算因子的状态变化IC
            state_change_ic = self._calculate_state_change_ic(df, factor)
            if state_change_ic is not None:
                ic_results[factor] = state_change_ic

        ic_results = self._add_stability_metrics(ic_results)
        logger.info(f"State-change IC calculation completed for {len(ic_results)} factors")
        return ic_results

    def _calculate_state_change_ic(
        self,
        df: pl.DataFrame,
        factor: str
    ) -> Optional[Dict]:
        """计算单个因子的状态变化IC"""
        valid_data = df.drop_nulls(subset=[factor, 'future_return'])

        n = len(valid_data)
        if n < 100:
            return self._empty_ic_result(factor)

        if n > self.sample_size:
            valid_data = valid_data.sample(n=self.sample_size)
            n = self.sample_size

        factor_vals = valid_data[factor].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        valid_mask = np.isfinite(factor_vals) & np.isfinite(future_returns)
        factor_vals = factor_vals[valid_mask]
        future_returns = future_returns[valid_mask]

        n = len(factor_vals)
        if n < 50:
            return self._empty_ic_result(factor)

        # ========== 核心：计算状态变化 ==========

        # 方法1：变化率（今日-昨日）
        change = np.diff(factor_vals, prepend=factor_vals[0])
        change = change[1:]  # 去掉第一个（无效）
        future_returns_adj = future_returns[1:]

        if len(change) < 50:
            return self._empty_ic_result(factor)

        # 计算变化率与未来收益的相关性
        change_corr = np.corrcoef(change, future_returns_adj)[0, 1]

        # 方法2：方向信号（向上=1，向下=-1）
        direction = np.sign(change)
        direction_corr = np.corrcoef(direction, future_returns_adj)[0, 1]

        # 方法3：极端值变化（从极端位置回归）
        # 高于75%分位数 → 低位（负向信号）
        # 低于25%分位数 → 高位（正向信号）
        pct_75 = np.percentile(factor_vals, 75)
        pct_25 = np.percentile(factor_vals, 25)
        position_signal = np.zeros_like(factor_vals)
        position_signal[factor_vals > pct_75] = -1  # 高位→看跌
        position_signal[factor_vals < pct_25] = 1   # 低位→看涨

        position_corr = np.corrcoef(position_signal[1:], future_returns_adj)[0, 1]

        # 综合评分：取绝对值最大的相关性
        all_corrs = [change_corr, direction_corr, position_corr]
        abs_corrs = [abs(c) for c in all_corrs if not np.isnan(c)]

        if not abs_corrs:
            return self._empty_ic_result(factor)

        best_corr_idx = np.argmax(abs_corrs)
        best_corr = all_corrs[best_corr_idx]

        # 计算t统计量
        t_stat = best_corr * np.sqrt(n - 2) / np.sqrt(1 - best_corr**2 + 1e-10) if not np.isnan(best_corr) and abs(best_corr) < 1 else np.nan

        return {
            'factor': factor,
            'spearman_ic': best_corr,
            'spearman_pval': 0.0,
            'pearson_ic': change_corr,
            'pearson_pval': 0.0,
            't_stat': t_stat,
            'n': n,
            'is_significant': abs(best_corr) >= self.ic_threshold,
            'ic_abs': abs(best_corr),
            'change_ic': change_corr,
            'direction_ic': direction_corr,
            'position_ic': position_corr
        }

    def _add_future_return(self, df: pl.DataFrame, holding_period: int) -> pl.DataFrame:
        """添加未来收益列"""
        id_col = 'symbol_index' if 'symbol_index' in df.columns else 'stock_code'

        df = df.sort([id_col, 'date'])

        df = df.with_columns([
            (pl.col('close').shift(-holding_period) / pl.col('close') - 1.0)
                .over(id_col)
                .alias('future_return')
        ])

        return df

    def _empty_ic_result(self, factor: str) -> Dict:
        """返回空的IC结果"""
        return {
            'factor': factor,
            'spearman_ic': np.nan,
            'spearman_pval': 1.0,
            'pearson_ic': np.nan,
            'pearson_pval': 1.0,
            't_stat': np.nan,
            'n': 0,
            'is_significant': False,
            'ic_abs': 0.0
        }

    def _get_factor_columns(self, df: pl.DataFrame) -> List[str]:
        """只使用原始的46个因子"""
        ORIGINAL_46_FACTORS = [
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'mb', 'ub', 'lb', 'bb', 'band_width',
            'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
            'vol', 'mavol5', 'mavol35',
            'dif', 'dea', 'macd',
            'mtm', 'mtmma',
            'cci',
            'pdi', 'mdi', 'adx',
            'br', 'ar',
            'cr',
            'vr',
            'psy',
            'adtm',
            'k', 'd', 'j',
            'rsi1', 'rsi2', 'rsi3'
        ]
        return [c for c in ORIGINAL_46_FACTORS if c in df.columns]

    def _add_stability_metrics(self, ic_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """添加稳定性指标"""
        for result in ic_results.values():
            result['ic_abs'] = abs(result.get('spearman_ic', 0))
        return ic_results

    def select_significant_factors(
        self,
        ic_results: Dict[str, Dict],
        min_ic: float = None,
        min_tstat: float = None
    ) -> List[str]:
        """选择显著因子"""
        if min_ic is None:
            min_ic = self.ic_threshold
        if min_tstat is None:
            min_tstat = self.t_stat_threshold

        significant = [
            factor for factor, result in ic_results.items()
            if abs(result.get('spearman_ic', 0)) >= min_ic
            and abs(result.get('t_stat', 0)) >= min_tstat
        ]

        logger.info(f"Selected {len(significant)} significant factors out of {len(ic_results)}")
        return significant

    def get_ic_summary(self, ic_results: Dict[str, Dict]) -> pd.DataFrame:
        """获取IC汇总报告"""
        summary = []
        for factor, result in ic_results.items():
            summary.append({
                'factor': factor,
                'spearman_ic': result.get('spearman_ic', np.nan),
                'pearson_ic': result.get('pearson_ic', np.nan),
                't_stat': result.get('t_stat', np.nan),
                'n': result.get('n', 0),
                'is_significant': result.get('is_significant', False),
                'ic_abs': result.get('ic_abs', np.nan),
                'change_ic': result.get('change_ic', np.nan),
                'direction_ic': result.get('direction_ic', np.nan),
                'position_ic': result.get('position_ic', np.nan)
            })

        df = pd.DataFrame(summary)
        return df.sort_values('ic_abs', ascending=False)

    def calculate_ic_by_factor_family(
        self,
        factor_df: pl.DataFrame,
        holding_period: int = None
    ) -> Dict[str, Dict[str, Dict]]:
        """按因子族计算IC - 针对各因子族的特定逻辑"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone()
        if 'future_return' not in df.columns:
            df = self._add_future_return(df, holding_period)

        results = {}

        # 1. ZLCC族：聚合/发散状态
        zlcc_factors = ['zl1', 'zl2', 'zl3', 'zl6', 'zl12']
        results['zlcc'] = self._calculate_zlcc_ic(df, zlcc_factors)

        # 2. DXQR族：位置状态变化
        dxqr_factors = ['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd']
        results['dxqr'] = self._calculate_dxqr_ic(df, dxqr_factors)

        # 3. 布林带族：穿越信号
        boll_factors = ['mb', 'ub', 'lb', 'bb', 'band_width']
        results['boll'] = self._calculate_boll_ic(df, boll_factors)

        # 4. MA族：趋势方向
        ma_factors = ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135']
        results['ma'] = self._calculate_ma_ic(df, ma_factors)

        # 5. MACD族：交叉信号
        macd_factors = ['dif', 'dea', 'macd']
        results['macd'] = self._calculate_macd_ic(df, macd_factors)

        # 6. DMI族：ADX位置和交叉
        dmi_factors = ['pdi', 'mdi', 'adx']
        results['dmi'] = self._calculate_dmi_ic(df, dmi_factors)

        # 7. KDJ族：超买超卖
        kdj_factors = ['k', 'd', 'j']
        results['kdj'] = self._calculate_kdj_ic(df, kdj_factors)

        # 8. RSI族：超买超卖
        rsi_factors = ['rsi1', 'rsi2', 'rsi3']
        results['rsi'] = self._calculate_rsi_ic(df, rsi_factors)

        return results

    def _calculate_zlcc_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """ZLCC族：计算聚合/发散状态变化的IC"""
        results = {}
        for factor in factors:
            if factor not in df.columns:
                continue

            # 穿越0的信号：从负转正（买入信号）
            valid_data = df.drop_nulls(subset=[factor, 'future_return'])
            if len(valid_data) < 100:
                continue

            factor_vals = valid_data[factor].to_numpy()
            future_returns = valid_data['future_return'].to_numpy()

            # 穿越0信号：factor从负变正
            cross_zero = np.zeros(len(factor_vals))
            cross_zero[1:] = np.where(
                (factor_vals[1:] >= 0) & (factor_vals[:-1] < 0), 1,
                np.where(
                    (factor_vals[1:] < 0) & (factor_vals[:-1] >= 0), -1, 0
                )
            )

            if len(cross_zero) > 0:
                corr = np.corrcoef(cross_zero[1:], future_returns[1:])[0, 1]
                results[factor] = {
                    'ic': corr,
                    'signal_type': 'cross_zero',
                    'logic': 'zl从负上穿0→买入，从正下穿0→卖出'
                }

        return results

    def _calculate_dxqr_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """DXQR族：计算位置状态变化的IC"""
        results = {}
        for factor in factors:
            if factor not in df.columns:
                continue

            valid_data = df.drop_nulls(subset=[factor, 'future_return'])
            if len(valid_data) < 100:
                continue

            factor_vals = valid_data[factor].to_numpy()
            future_returns = valid_data['future_return'].to_numpy()

            # 位置状态变化：从低位向上/从高位向下
            pct_30 = np.percentile(factor_vals, 30)
            pct_70 = np.percentile(factor_vals, 70)

            state_change = np.zeros(len(factor_vals))
            state_change[1:] = np.where(
                (factor_vals[1:] > pct_70) & (factor_vals[:-1] <= pct_70), -1,  # 从高位向下
                np.where(
                    (factor_vals[1:] < pct_30) & (factor_vals[:-1] >= pct_30), 1,  # 从低位向上
                    0
                )
            )

            if len(state_change) > 0:
                corr = np.corrcoef(state_change[1:], future_returns[1:])[0, 1]
                results[factor] = {
                    'ic': corr,
                    'signal_type': 'position_change',
                    'logic': 'qd/sd从低位向上→买入，从高位向下→卖出'
                }

        return results

    def _calculate_boll_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """布林带族：计算穿越信号的IC"""
        results = {}
        for factor in factors:
            if factor not in df.columns:
                continue

            valid_data = df.drop_nulls(subset=[factor, 'future_return'])
            if len(valid_data) < 100:
                continue

            factor_vals = valid_data[factor].to_numpy()
            future_returns = valid_data['future_return'].to_numpy()

            if factor == 'band_width':
                # 带宽收窄信号（低于阈值）
                threshold = np.percentile(factor_vals, 10)
                signal = np.zeros(len(factor_vals))
                signal[1:] = np.where(factor_vals[1:] < threshold, 1, 0)
            else:
                # 穿越布林带上下限
                threshold_high = np.percentile(factor_vals, 95)
                threshold_low = np.percentile(factor_vals, 5)
                signal = np.zeros(len(factor_vals))
                signal[1:] = np.where(
                    factor_vals[1:] > threshold_high, -1,
                    np.where(factor_vals[1:] < threshold_low, 1, 0)
                )

            if len(signal) > 0:
                corr = np.corrcoef(signal[1:], future_returns[1:])[0, 1]
                results[factor] = {
                    'ic': corr,
                    'signal_type': 'boll_cross',
                    'logic': 'band_width收窄→变盘信号'
                }

        return results

    def _calculate_ma_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """MA族：计算趋势方向变化的IC"""
        results = {}
        for factor in factors:
            if factor not in df.columns:
                continue

            valid_data = df.drop_nulls(subset=[factor, 'future_return'])
            if len(valid_data) < 100:
                continue

            factor_vals = valid_data[factor].to_numpy()
            future_returns = valid_data['future_return'].to_numpy()

            # 趋势变化：均线向上→向下 或 向下→向上
            trend = np.zeros(len(factor_vals))
            trend[1:] = np.sign(factor_vals[1:] - factor_vals[:-1])

            if len(trend) > 0:
                corr = np.corrcoef(trend[1:], future_returns[1:])[0, 1]
                results[factor] = {
                    'ic': corr,
                    'signal_type': 'trend_change',
                    'logic': 'ma向上→继续涨，ma向下→继续跌'
                }

        return results

    def _calculate_macd_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """MACD族：计算交叉信号的IC"""
        results = {}
        if 'dif' not in df.columns or 'dea' not in df.columns:
            return results

        valid_data = df.drop_nulls(subset=['dif', 'dea', 'future_return'])
        if len(valid_data) < 100:
            return results

        dif_vals = valid_data['dif'].to_numpy()
        dea_vals = valid_data['dea'].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        # 金叉/死叉信号：DIF上穿DEA买入，下穿DEA卖出
        cross = np.zeros(len(dif_vals))
        cross[1:] = np.where(
            (dif_vals[1:] > dea_vals[1:]) & (dif_vals[:-1] <= dea_vals[:-1]), 1,  # 金叉
            np.where(
                (dif_vals[1:] < dea_vals[1:]) & (dif_vals[:-1] >= dea_vals[:-1]), -1,  # 死叉
                0
            )
        )

        if len(cross) > 0:
            corr = np.corrcoef(cross[1:], future_returns[1:])[0, 1]
            results['dif_dea_cross'] = {
                'ic': corr,
                'signal_type': 'cross',
                'logic': 'DIF上穿DEA→买入，下穿DEA→卖出'
            }

        return results

    def _calculate_dmi_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """DMI族：计算ADX位置和交叉的IC"""
        results = {}
        if 'pdi' not in df.columns or 'mdi' not in df.columns or 'adx' not in df.columns:
            return results

        valid_data = df.drop_nulls(subset=['pdi', 'mdi', 'adx', 'future_return'])
        if len(valid_data) < 100:
            return results

        pdi_vals = valid_data['pdi'].to_numpy()
        mdi_vals = valid_data['mdi'].to_numpy()
        adx_vals = valid_data['adx'].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        # PDI上穿MDI买入信号
        cross = np.zeros(len(pdi_vals))
        cross[1:] = np.where(
            (pdi_vals[1:] > mdi_vals[1:]) & (pdi_vals[:-1] <= mdi_vals[:-1]), 1,
            np.where(
                (pdi_vals[1:] < mdi_vals[1:]) & (pdi_vals[:-1] >= mdi_vals[:-1]), -1,
                0
            )
        )

        if len(cross) > 0:
            corr = np.corrcoef(cross[1:], future_returns[1:])[0, 1]
            results['pdi_mdi_cross'] = {
                'ic': corr,
                'signal_type': 'cross',
                'logic': 'PDI上穿MDI→买入，下穿MDI→卖出'
            }

        # ADX高位（>60）反转信号
        adx_high = 60
        adx_signal = np.zeros(len(adx_vals))
        adx_signal[1:] = np.where(adx_vals[1:] > adx_high, -1, 1)

        if len(adx_signal) > 0:
            corr = np.corrcoef(adx_signal[1:], future_returns[1:])[0, 1]
            results['adx_high'] = {
                'ic': corr,
                'signal_type': 'adx_position',
                'logic': 'ADX>60高位→趋势可能反转'
            }

        return results

    def _calculate_kdj_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """KDJ族：计算超买超卖和交叉的IC"""
        results = {}
        if 'k' not in df.columns or 'd' not in df.columns or 'j' not in df.columns:
            return results

        valid_data = df.drop_nulls(subset=['k', 'd', 'j', 'future_return'])
        if len(valid_data) < 100:
            return results

        k_vals = valid_data['k'].to_numpy()
        d_vals = valid_data['d'].to_numpy()
        j_vals = valid_data['j'].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        # KDJ金叉/死叉
        cross = np.zeros(len(k_vals))
        cross[1:] = np.where(
            (k_vals[1:] > d_vals[1:]) & (k_vals[:-1] <= d_vals[:-1]), 1,
            np.where(
                (k_vals[1:] < d_vals[1:]) & (k_vals[:-1] >= d_vals[:-1]), -1,
                0
            )
        )

        if len(cross) > 0:
            corr = np.corrcoef(cross[1:], future_returns[1:])[0, 1]
            results['k_d_cross'] = {
                'ic': corr,
                'signal_type': 'cross',
                'logic': 'K上穿D→买入，下穿D→卖出'
            }

        # J值超买超卖
        j_signal = np.zeros(len(j_vals))
        j_signal[1:] = np.where(
            j_vals[1:] > 100, -1,  # 超买
            np.where(j_vals[1:] < 0, 1, 0)  # 超卖
        )

        if len(j_signal) > 0:
            corr = np.corrcoef(j_signal[1:], future_returns[1:])[0, 1]
            results['j_extreme'] = {
                'ic': corr,
                'signal_type': 'extreme',
                'logic': 'J>100超买→看跌，J<0超卖→看涨'
            }

        return results

    def _calculate_rsi_ic(self, df: pl.DataFrame, factors: List[str]) -> Dict[str, Dict]:
        """RSI族：计算超买超卖的IC"""
        results = {}
        if 'rsi1' not in df.columns:
            return results

        valid_data = df.drop_nulls(subset=['rsi1', 'future_return'])
        if len(valid_data) < 100:
            return results

        rsi_vals = valid_data['rsi1'].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        # RSI超买超卖
        rsi_signal = np.zeros(len(rsi_vals))
        rsi_signal[1:] = np.where(
            rsi_vals[1:] > 80, -1,  # 超买
            np.where(rsi_vals[1:] < 20, 1, 0)  # 超卖
        )

        if len(rsi_signal) > 0:
            corr = np.corrcoef(rsi_signal[1:], future_returns[1:])[0, 1]
            results['rsi_extreme'] = {
                'ic': corr,
                'signal_type': 'extreme',
                'logic': 'RSI>80超买→看跌，RSI<20超卖→看涨'
            }

        return results

    def compute_stable_ic(self, factor, ret):
        """
        计算稳定的IC - 添加稳定性和Regime分析

        Args:
            factor: factor序列
            ret: 收益序列

        Returns:
            dict: 包含IC、IR、正率和regime信息
        """
        # 计算IC序列
        ic_series = factor.groupby(level=0).corr(ret)

        if len(ic_series) < 20:
            return {
                'ic': 0,
                'ir': 0,
                'pos_rate': 0,
                'regime': [0, 0, 0],
                'stable': False
            }

        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        ir = ic_mean / (ic_std + 1e-8)
        pos_rate = (ic_series > 0).mean()

        # Regime稳定性：按时间分段检查
        n = len(ic_series)
        split_1 = ic_series[: n//3].mean()
        split_2 = ic_series[n//3: 2*n//3].mean()
        split_3 = ic_series[2*n//3:].mean()

        return {
            'ic': ic_mean,
            'ir': ir,
            'pos_rate': pos_rate,
            'regime': [split_1, split_2, split_3],
            'stable': min(split_1, split_2, split_3) > -0.02
        }

    def compute_transparent(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        """
        完全透明的IC计算 - 可解释化输出

        输出包含：
        - ic_mean: IC均值
        - ic_std: IC标准差
        - ic_ir: IC_IR（信息比率）
        - pos_rate: 正IC率
        - stable_score: 稳定性得分
        - intuitive: 是否符合直觉

        Args:
            df: DataFrame（需要包含 date, factor_cols, label 列）
            factor_cols: 因子列表

        Returns:
            pl.DataFrame: 每个因子的透明IC统计
        """
        if 'label' not in df.columns:
            if 'future_return' in df.columns:
                df = df.with_columns([pl.col('future_return').alias('label')])

        results = []

        for col in factor_cols:
            if col not in df.columns:
                continue

            ic_series = (
                df.group_by('date')
                .agg([
                    pl.corr(col, 'label').alias('ic')
                ])
                .filter(pl.col('ic').is_not_nan())
            )

            if len(ic_series) < 20:
                continue

            ic_mean = ic_series.select(pl.col('ic').mean()).item()
            ic_std = ic_series.select(pl.col('ic').std()).item()
            ic_ir = ic_mean / (ic_std + 1e-8) if ic_std > 0 else 0
            pos_rate = ic_series.filter(pl.col('ic') > 0).height / ic_series.height

            ic_values = ic_series['ic'].to_list()
            n = len(ic_values)
            split_1 = sum(ic_values[:n//3]) / (n//3)
            split_2 = sum(ic_values[n//3:2*n//3]) / (n//3) if n > 2 else 0
            split_3 = sum(ic_values[2*n//3:]) / (n - 2*n//3) if n > 2 else 0
            stable_score = min(split_1, split_2, split_3) > -0.02

            intuitive = ic_mean > 0

            results.append({
                'factor': col,
                'ic_mean': ic_mean,
                'ic_std': ic_std,
                'ic_ir': ic_ir,
                'pos_rate': pos_rate,
                'n_days': len(ic_series),
                'stable_score': stable_score,
                'intuitive': intuitive,
                'split_1': split_1,
                'split_2': split_2,
                'split_3': split_3,
                'factor_type': self._classify_factor(col)
            })

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)

        result_df = result_df.with_columns([
            pl.col('ic_mean').abs().alias('ic_abs'),
            pl.when(pl.col('intuitive') & pl.col('stable_score'))
              .then(pl.lit('✅ 优质'))
            .when(pl.col('intuitive'))
              .then(pl.lit('⚠️ 待观察'))
            .otherwise(pl.lit('❌ 不稳定'))
            .alias('evaluation')
        ])

        return result_df.sort('ic_ir', descending=True)

    def _classify_factor(self, factor: str) -> str:
        """因子分类"""
        if factor.startswith('event_'):
            return '事件因子'
        elif factor.endswith('_rank'):
            return '排名因子'
        elif factor.endswith('_std'):
            return '波动因子'
        elif any(x in factor for x in ['zl', 'zd', 'qd']):
            return '趋势因子'
        elif any(x in factor for x in ['vol', 'mavol', 'vr']):
            return '成交量因子'
        elif any(x in factor for x in ['rsi', 'kdj', 'cci']):
            return '超买超卖因子'
        elif any(x in factor for x in ['ma', 'dif', 'dea', 'macd']):
            return '趋势类因子'
        else:
            return '其他因子'

    def compute_weights(self, ic_df: pl.DataFrame) -> Dict[str, float]:
        """
        基于透明IC计算权重

        权重 = IC_IR / sum(IC_IR) * 归一化系数

        Args:
            ic_df: compute_transparent输出的DataFrame

        Returns:
            Dict[str, float]: 因子权重字典
        """
        if ic_df.is_empty():
            return {}

        total_ir = ic_df.select(pl.col('ic_ir').sum()).item()
        if total_ir <= 0:
            return {}

        weights = {}
        for row in ic_df.iter_rows(named=True):
            factor = row['factor']
            weight = row['ic_ir'] / total_ir
            if row['ic_mean'] < 0:
                weight = -weight
            weights[factor] = weight

        return weights

    def get_ic_explanation(self, ic_df: pl.DataFrame, top_n: int = 10) -> str:
        """
        生成IC分析报告

        Args:
            ic_df: compute_transparent输出的DataFrame
            top_n: 显示前N个因子

        Returns:
            str: 格式化报告
        """
        if ic_df.is_empty():
            return "无有效IC数据"

        lines = []
        lines.append("=" * 80)
        lines.append("IC 透明分析报告")
        lines.append("=" * 80)

        top_df = ic_df.sort('ic_ir', descending=True).head(top_n)

        lines.append(f"\n📊 Top {top_n} 因子（按IC_IR排序）：")
        lines.append("-" * 80)
        lines.append(f"{'因子':<20} {'IC均值':>10} {'IC_IR':>10} {'正率':>10} {'评估':>10}")
        lines.append("-" * 80)

        for row in top_df.iter_rows(named=True):
            lines.append(
                f"{row['factor']:<20} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['pos_rate']:>10.1%} "
                f"{row['evaluation']:>10}"
            )

        stable_count = ic_df.filter(pl.col('stable_score')).height
        intuitive_count = ic_df.filter(pl.col('intuitive')).height
        total_count = ic_df.height

        lines.append("\n📈 统计摘要：")
        lines.append(f"  - 有效因子数: {total_count}")
        lines.append(f"  - 稳定因子数: {stable_count} ({stable_count/total_count:.1%})")
        lines.append(f"  - 符合直觉因子: {intuitive_count} ({intuitive_count/total_count:.1%})")

        good_factors = ic_df.filter(
            pl.col('stable_score') & pl.col('intuitive')
        )
        if not good_factors.is_empty():
            lines.append(f"\n✅ 优质因子（稳定+符合直觉）：{good_factors.height}个")
            for row in good_factors.head(5).iter_rows(named=True):
                lines.append(f"   - {row['factor']}: IC={row['ic_mean']:.4f}, IR={row['ic_ir']:.4f}")

        return "\n".join(lines)
