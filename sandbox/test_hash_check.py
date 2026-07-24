"""测试因子哈希检查功能"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from engines.factor.factor_engine import FactorEngine

print("=" * 80)
print("TESTING FACTOR HASH CHECK")
print("=" * 80)

print("\n1. Testing hash check for frozen factors...")
result = FactorEngine._check_factor_hashes()
print(f"\nResult: {'PASSED' if result else 'FAILED'}")

print("\n2. Listing available snapshots...")
snapshots = FactorEngine.list_snapshots('daily')
print(f"Found {len(snapshots)} daily snapshots")
for s in snapshots[:3]:
    print(f"  - {s['id']} ({s['created_at'][:19]})")

print("\n3. Checking dxqr in factor manifest...")
from engines.factors.registry.factor_registry import get_registry
registry = get_registry()
dxqr_info = registry.get_factor_info('dxqr')
if dxqr_info:
    print(f"  Name: {dxqr_info.name}")
    print(f"  Version: {dxqr_info.version}")
    print(f"  Validated: {dxqr_info.validated}")
    print(f"  Locked: {dxqr_info.locked}")
    print(f"  Hash: {dxqr_info.hash[:32]}...")

print("\n" + "=" * 80)
print("TEST COMPLETE!")
print("=" * 80)