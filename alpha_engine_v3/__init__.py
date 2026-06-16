"""Alpha Engine v3 - 工业级Alpha系统（修正版）"""

import pandas as pd
import numpy as np
import random
from joblib import Parallel, delayed


DEFAULT_CONFIG = {
    "decay_halflife": [2, 3, 5],
    "windows": [5, 10, 20],
    "max_factors_per_alpha": 3,
    "max_candidates": 5000,
    "corr_threshold": 0.6,
    "selection": {
        "min_ic": 0.005,
        "min_ir": 0.2,
        "min_pos_rate": 0.52,
        "min_regime_ic": -0.01
    },
    "parallel": {
        "n_jobs": -1,
        "verbose": 1
    }
}


class AlphaGeneratorV3:
    """修正版Alpha生成器 - 工业级约束"""
    
    def __init__(self, factors: pd.DataFrame, config=None):
        self.factors = factors
        self.factor_names = list(factors.columns)
        self.config = config or DEFAULT_CONFIG
        self.valid_factors = self._validate_factors()
    
    def _validate_factors(self):
        """验证因子，去除异常"""
        valid = []
        for name in self.factor_names:
            x = self.factors[name].dropna()
            if x.std() > 1e-6:
                valid.append(name)
        return valid
    
    def build_simple_alpha(self, n_factors=2):
        """生成简单的Alpha（限制复杂度）"""
        if len(self.valid_factors) < n_factors:
            return None
        
        names = random.sample(self.valid_factors, n_factors)
        
        a = self.factors[names[0]]
        for name in names[1:]:
            b = self.factors[name]
            if random.random() < 0.5:
                a = a + b
            else:
                a = a - b
        
        return a


class SelectorV3:
    """工业级筛选器"""
    
    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG
    
    def evaluate(self, alpha, ret):
        """严格评估单个Alpha"""
        try:
            if alpha.isna().mean() > 0.3:
                return None
            
            ic_series = alpha.groupby(level=0).corr(ret)
            
            if len(ic_series) < 20:
                return None
            
            ic_mean = ic_series.mean()
            ic_std = ic_series.std()
            
            ir = ic_mean / (ic_std + 1e-8) if ic_std > 0 else 0
            pos_rate = (ic_series > 0).mean()
            
            min_ic = self.config['selection']['min_ic']
            min_ir = self.config['selection']['min_ir']
            min_pos = self.config['selection']['min_pos_rate']
            
            if ic_mean < min_ic:
                return None
            if ir < min_ir:
                return None
            if pos_rate < min_pos:
                return None
            
            n = len(ic_series)
            split = max(1, n // 3)
            ic_1 = ic_series[:split].mean()
            ic_2 = ic_series[split:2*split].mean()
            ic_3 = ic_series[2*split:].mean()
            
            if min(ic_1, ic_2, ic_3) < -0.01:
                return None
            
            return {
                'alpha': alpha,
                'ic': ic_mean,
                'ir': ir,
                'pos_rate': pos_rate,
                'ic_by_period': [ic_1, ic_2, ic_3],
                'n_days': len(ic_series)
            }
            
        except Exception:
            return None
    
    def select(self, alphas, ret, max_final=10):
        """严格筛选"""
        results = Parallel(n_jobs=self.config['parallel']['n_jobs'], verbose=0)(
            delayed(self.evaluate)(a, ret) for a in alphas
        )
        
        valid = [r for r in results if r is not None]
        
        if not valid:
            return []
        
        valid.sort(key=lambda x: x['ic'], reverse=True)
        
        selected = []
        for r in valid:
            if len(selected) >= max_final:
                break
            
            is_redundant = False
            for s in selected:
                corr = r['alpha'].corr(s['alpha'])
                if abs(corr) > self.config['corr_threshold']:
                    is_redundant = True
                    break
            
            if not is_redundant:
                selected.append(r)
        
        return selected


def permutation_test(alphas, ret_real, ret_shuffled, selector):
    """Permutation Test"""
    print("\n" + "="*60)
    print("【Permutation Test】")
    print("="*60)
    
    results_real = selector.select(alphas, ret_real, max_final=20)
    results_shuffled = selector.select(alphas, ret_shuffled, max_final=20)
    
    print(f"\n真实标签有效Alpha: {len(results_real)}")
    print(f"打乱标签有效Alpha: {len(results_shuffled)}")
    
    if results_real:
        ic_real = np.mean([r['ic'] for r in results_real])
        ir_real = np.mean([r['ir'] for r in results_real])
        print(f"真实标签平均IC: {ic_real:+.4f}")
        print(f"真实标签平均IR: {ir_real:+.4f}")
    
    if results_shuffled:
        ic_shuffled = np.mean([r['ic'] for r in results_shuffled])
        ir_shuffled = np.mean([r['ir'] for r in results_shuffled])
        print(f"打乱标签平均IC: {ic_shuffled:+.4f}")
        print(f"打乱标签平均IR: {ir_shuffled:+.4f}")
    
    print("\n【判断】")
    if results_shuffled and len(results_shuffled) > 0:
        if results_real and len(results_real) > 0:
            if ic_shuffled > 0.01:
                print("❌ 严重问题：打乱标签后仍有Alpha有效")
                print("   → 系统存在严重问题（泄露或过拟合）")
            elif ic_real > 0.05:
                print("⚠️  警告：IC过高，可能存在问题")
            else:
                print("✅ 系统基本正常")
        else:
            print("⚠️  真实标签无有效Alpha，请检查")
    elif not results_shuffled:
        print("✅ 打乱标签无有效Alpha（正常）")
        if results_real:
            print("✅ 真实标签有有效Alpha（正常）")
    
    return results_real, results_shuffled
