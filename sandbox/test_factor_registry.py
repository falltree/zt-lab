"""验证已注册因子"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.factors.registry.factor_registry import get_registry, register_factor, validate_factor, verify_factor

# 初始化注册中心
registry = get_registry()

print("=" * 80)
print("因子注册与验证系统测试")
print("=" * 80)

# 注册已验证的因子
factors_to_register = [
    ("rsi", "相对强弱指标", "momentum", 24, ["tdx_sma_v1"]),
    ("dmi", "趋向指标", "trend", 14, ["tdx_sum_v1", "tdx_ma_v1"]),
    ("macd", "指数平滑异同移动平均线", "trend", 26, ["tdx_ema_v1"]),
    ("zlcc", "主力筹码", "volume", 250, ["tdx_sum_v1"]),
    ("dxqr", "动向期望", "momentum", 27, ["tdx_ema_v1", "tdx_llv_v1", "tdx_hhv_v1"]),
]

print("\n1. 注册因子...")
for name, desc, family, window, deps in factors_to_register:
    version = register_factor(name, desc, family, window, deps)
    print(f"   ✅ {name} -> v{version}")

print("\n2. 验证并冻结因子...")
for name, _, _, _, _ in factors_to_register:
    validate_factor(name)

print("\n3. 校验因子哈希...")
all_passed = True
for name, _, _, _, _ in factors_to_register:
    passed = verify_factor(name)
    if not passed:
        all_passed = False

print("\n4. 列出已验证因子...")
validated_factors = registry.list_factors(validated_only=True)
print(f"\n   已验证因子数量: {len(validated_factors)}")
for factor in validated_factors:
    status = "🔒" if factor.locked else "🔓"
    print(f"   {status} {factor.name:10} v{factor.version:8} {factor.family:10} ws={factor.window_size:4}")

print("\n" + "=" * 80)
if all_passed:
    print("✅ 所有因子验证通过！")
else:
    print("❌ 部分因子校验失败！")
print("=" * 80)
