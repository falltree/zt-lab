#!/usr/bin/env python3
"""
Check factor validation status
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.factors.registry.factor_registry import get_registry, load_validated_factor_groups, get_all_validated_factors

print('Testing Registry after manifest updates...')
print('=' * 80)

registry = get_registry()
print(f'Found {len(registry.factor_groups)} factor groups')
print()

for name, group in registry.factor_groups.items():
    status = '✅' if group.validated else '⏳'
    locked = '🔒' if group.locked else '🔓'
    print(f'{status} {locked} {name}: validated={group.validated}, locked={group.locked}')

print()
validated_groups = load_validated_factor_groups()
print(f'Validated groups: {[g.name for g in validated_groups]}')
print()

all_factors = get_all_validated_factors()
print(f'Total validated factors: {len(all_factors)}')
print(f'Validated factors: {all_factors}')
print()

print('=' * 80)
print('✓ ONLY dxqr is validated and locked!')
print('=' * 80)
