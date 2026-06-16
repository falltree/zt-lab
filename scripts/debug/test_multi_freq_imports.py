#!/usr/bin/env python3
"""
快速测试多周期Alpha Factory的导入
"""

print("=" * 60)
print("Testing Multi-Frequency Alpha Factory imports")
print("=" * 60)

import sys
print(f"Python: {sys.version}")

print("\n1. Testing TrainHub import...")
from trainhub import TrainHub
print("   ✓ TrainHub imported")

print("\n2. Testing Loader multi-frequency methods...")
from trainer.loader import Loader
print("   ✓ Loader imported")
import inspect
loader_methods = [m for m in dir(Loader) if not m.startswith('_')]
print(f"   Loader methods: {[m for m in loader_methods if 'multi' in m.lower() or 'freq' in m.lower()]}")

print("\n3. Testing Alpha Generator multi-frequency...")
from alpha.alpha_generator import AlphaGenerator
print("   ✓ AlphaGenerator imported")
ag = AlphaGenerator()
print(f"   AlphaGenerator has generate_multi: {'generate_multi' in dir(ag)}")

print("\n4. Testing Alpha Combiner multi...")
from alpha.alpha_combiner import combine_alphas, combine_multi
print("   ✓ combine_alphas and combine_multi imported")

print("\n5. Testing WalkForward extended...")
from trainer.walkforward import WalkForward
print("   ✓ WalkForward imported")
wf = WalkForward(None)
print(f"   WalkForward has run_alpha_selection with min_ic/min_ir: {'run_alpha_selection' in dir(wf)}")

print("\n" + "=" * 60)
print("All imports successful!")
print("=" * 60)

print("\n" + "Quick test creating TrainHub instance...")
th = TrainHub()
print("   ✓ TrainHub created successfully")

print("\n" + "=" * 60)
print("Testing complete!")
print("=" * 60)
