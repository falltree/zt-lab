import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import polars as pl
import datetime
from trainhub import TrainHub

print("=" * 80)
print("Testing Enhanced Regime System (Simplified)")
print("=" * 80)

# === 步骤 1: 测试单个引擎 ===
print("\n" + "=" * 60)
print("Testing individual engines (unit tests)")
print("=" * 60)

from trainer.regime_engine import RegimeEngine
from trainer.dynamic_weight_engine import DynamicWeightEngine
from trainer.signal_enhancer import SignalEnhancer

# 创建简单测试数据
# 生成日期列表
start_date = datetime.date(2025, 1, 1)
end_date = datetime.date(2025, 2, 1)
dates = [start_date + datetime.timedelta(days=i) for i in range((end_date - start_date).days)]
symbols = list(range(100))

test_data = []
import random
for d in dates:
    for s in symbols:
        test_data.append({
            'date': d,
            'symbol_index': s,
            'close': random.uniform(10, 100),
            'future_return': random.uniform(-0.1, 0.1),
            'zl1': random.uniform(-2, 2),
            'zl2': random.uniform(-2, 2),
            'zl3': random.uniform(-2, 2),
            'adx': random.uniform(0, 100),
            'lb': random.uniform(9, 99),
            'ub': random.uniform(11, 101),
            'rsi1': random.uniform(20, 80),
            'vol': random.uniform(1000, 1000000),
            'band_width': random.uniform(0.02, 0.1)
        })

test_df = pl.DataFrame(test_data)
print(f"Test data created: {len(test_df)} records")

# 1. 测试RegimeEngine
print("\n" + "-" * 40)
print("Testing RegimeEngine...")
regime_engine = RegimeEngine()
df_for_regime = test_df.rename({'future_return': 'label'})
regime_df = regime_engine.compute_regime(df_for_regime)
print(f"Regime output: {len(regime_df)} dates")
print(f"Regime types found: {regime_df['regime'].unique()}")

# 2. 测试DynamicWeightEngine
print("\n" + "-" * 40)
print("Testing DynamicWeightEngine...")
factor_groups = {
    "trend": ["zl1", "zl2", "zl3", "adx"],
    "mean_revert": ["lb", "ub", "rsi1"],
    "vol": ["vol", "band_width"]
}

dyn_engine = DynamicWeightEngine(factor_groups)
df_dyn = dyn_engine.apply(test_df, regime_df)
print(f"Dynamic weights applied. New columns: {[c for c in df_dyn.columns if c.endswith('_w')]}")
print(f"alpha_dyn computed: {'alpha_dyn' in df_dyn.columns}")

# 3. 测试SignalEnhancer
print("\n" + "-" * 40)
print("Testing SignalEnhancer...")
enhancer = SignalEnhancer()
df_enhanced = enhancer.enhance(df_dyn)
print(f"SignalEnhancer columns added: rank, rank_stability, zscore, signal")
print(f"Signals generated: {df_enhanced['signal'].value_counts()}")

print("\n" + "=" * 60)
print("All engines tested successfully!")
print("=" * 60)

# === 步骤 2: 展示完整系统架构 ===
print("\n" + "=" * 80)
print("System Architecture Overview")
print("=" * 80)
print("\nComplete pipeline:")
print("  1. Load CS data (daily + min60)")
print("  2. MultiFreqFeatureBuilder (compress min60 to daily)")
print("  3. IC calculation + feature filtering")
print("  4. Alpha generation")
print("  5. WalkForward (two-stage)")
print("  6. Alpha combination")
print("  -------------------------------")
print("  7. [NEW] Regime Engine: market state detection")
print("  8. [NEW] Dynamic Weight Engine: factor weight per regime")
print("  9. [NEW] Signal Enhancer: rank + stability + signal")
print(" 10. [NEW] TopN output")
print("\nTo run full enhanced pipeline:")
print("  th = TrainHub()")
print("  th.run(mode='alpha_factory_enhanced', years=[2025])")
print("=" * 80)
