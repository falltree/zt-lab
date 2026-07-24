"""注册并冻结DXQR因子"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from engines.factors.registry.factor_registry import get_registry

# 获取注册中心
registry = get_registry()

# 注册DXQR因子
print("="*80)
print("注册并冻结DXQR因子")
print("="*80)

# 注册因子
version = registry.register_factor(
    factor_name="dxqr",
    description="DXQR动量因子组，包含QD/SD/ZD/JQD/JSD/JZD六个因子",
    family="momentum",
    window_size=27,
    dependencies=["tdx_sma", "tdx_ema", "tdx_llv", "tdx_hhv", "tdx_ref"]
)

# 验证并冻结因子
success = registry.validate_factor("dxqr")

if success:
    print("\n" + "="*80)
    print("✅ DXQR因子已成功注册并冻结！")
    print("="*80)

    # 显示因子信息
    info = registry.get_factor_info("dxqr")
    print(f"\n因子名称: {info.name}")
    print(f"版本: {info.version}")
    print(f"家族: {info.family}")
    print(f"窗口大小: {info.window_size}")
    print(f"依赖: {info.dependencies}")
    print(f"输出: qd, sd, zd, jqd, jsd, jzd")
    print(f"哈希: {info.hash}")
    print(f"已验证: {info.validated}")
    print(f"已冻结: {info.locked}")
else:
    print("\n❌ DXQR因子注册失败！")
