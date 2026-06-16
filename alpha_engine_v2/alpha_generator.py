
import random
import pandas as pd
import numpy as np
from .structure_templates import TEMPLATES
from .feature_ops import ts_diff, ts_decay
from .event_ops import soft_cross, soft_extreme, event_decay
from .config import CONFIG


class AlphaGenerator:
    def __init__(self, factors: pd.DataFrame):
        self.factors = factors
        self.factor_names = list(factors.columns)
        # 预计算一些常用变换，加速生成
        self._precomputed = {}
        for name in self.factor_names:
            x = factors[name]
            self._precomputed[(name, 'diff')] = ts_diff(x)
            for hl in CONFIG['decay_halflife']:
                self._precomputed[(name, f'decay_{hl}')] = ts_decay(x, halflife=hl)
    
    def sample_factors(self, k=2):
        return random.sample(self.factor_names, k)
    
    def build_feature(self, name):
        x = self.factors[name]
        
        # 50%概率用diff
        if random.random() < 0.5:
            x = self._precomputed[(name, 'diff')]
        
        # 50%概率用decay
        if random.random() < 0.5:
            hl = random.choice(CONFIG['decay_halflife'])
            x = self._precomputed[(name, f'decay_{hl}')]
        
        # 50%概率用soft_cross
        if random.random() < 0.5:
            x = soft_cross(x)
        
        # 50%概率用soft_extreme
        if random.random() < 0.5:
            x = soft_extreme(x)
        
        return x
    
    def generate_one(self):
        n = random.randint(2, CONFIG['max_factors_per_alpha'])
        names = self.sample_factors(n)
        feats = [self.build_feature(nm) for nm in names]
        
        out = feats[0]
        for f in feats[1:]:
            op_name, op = random.choice(TEMPLATES)
            if op_name == 'cond':
                out = op(feats[0], out, f)
            elif op_name == 'filter':
                out = op(out, f)
            else:
                out = op(out, f)
        
        return out
    
    def generate_batch(self, n=1000):
        return [self.generate_one() for _ in range(n)]
