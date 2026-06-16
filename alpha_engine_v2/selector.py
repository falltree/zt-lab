
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from .config import CONFIG
from .evaluator import compute_metrics, compute_regime_ic


def evaluate_single_alpha(alpha, ret):
    try:
        # 快速检查NaN比例
        nan_ratio = alpha.isna().mean()
        if nan_ratio > 0.5:
            return None
        
        # 计算IC序列
        ic_series = alpha.groupby(level=0).corr(ret)
        
        # 快速筛选
        if len(ic_series) < 10:
            return None
        
        ic, ir, pos = compute_metrics(ic_series)
        
        # 提前筛选，减少后续计算
        if ic <= CONFIG['selection']['min_ic']:
            return None
        if ir <= CONFIG['selection']['min_ir']:
            return None
        if pos <= CONFIG['selection']['min_pos_rate']:
            return None
        
        regime_ic = compute_regime_ic(ic_series)
        if min(regime_ic) <= CONFIG['selection']['min_regime_ic']:
            return None
        
        return {
            'alpha': alpha,
            'ic': ic,
            'ir': ir,
            'pos': pos,
            'regime_ic': regime_ic
        }
    except Exception:
        return None


def select(alphas, ret):
    results = Parallel(
        n_jobs=CONFIG['parallel']['n_jobs'],
        verbose=0,
        batch_size=50
    )(
        delayed(evaluate_single_alpha)(a, ret) for a in alphas
    )
    
    selected = [r for r in results if r is not None]
    selected.sort(key=lambda x: x['ir'], reverse=True)
    return selected
