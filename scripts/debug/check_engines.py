import sys
from pathlib import Path
from utils.config import load_config
from utils.logger import AlphaLogger

logger = AlphaLogger('check_engines')

print("=" * 80)
print("检查 DataHub 和各个引擎健康检查")
print("=" * 80)

print("\n[1/5] 加载配置...")
try:
    config = load_config()
    print("✅ 配置加载成功")
except Exception as e:
    print(f"❌ 配置加载失败: {e}")
    sys.exit(1)

print("\n[2/5] 导入引擎...")
try:
    from engines.raw_engine import RawEngine
    print("✅ RawEngine 导入成功")
except Exception as e:
    print(f"❌ RawEngine 导入失败: {e}")
    sys.exit(1)

try:
    from engines.factor_engine import FactorEngine
    print("✅ FactorEngine 导入成功")
except Exception as e:
    print(f"❌ FactorEngine 导入失败: {e}")
    sys.exit(1)

try:
    from engines.cs_engine import CSEngine
    print("✅ CSEngine 导入成功")
except Exception as e:
    print(f"❌ CSEngine 导入失败: {e}")
    sys.exit(1)

try:
    from datahub import DataHub
    print("✅ DataHub 导入成功")
except Exception as e:
    print(f"❌ DataHub 导入失败: {e}")
    sys.exit(1)

print("\n[3/5] 初始化引擎...")
try:
    raw_engine = RawEngine(config)
    print("✅ RawEngine 初始化成功")
except Exception as e:
    print(f"❌ RawEngine 初始化失败: {e}")
    sys.exit(1)

try:
    factor_engine = FactorEngine(config)
    print("✅ FactorEngine 初始化成功")
except Exception as e:
    print(f"❌ FactorEngine 初始化失败: {e}")
    sys.exit(1)

try:
    cs_engine = CSEngine(config)
    print("✅ CSEngine 初始化成功")
except Exception as e:
    print(f"❌ CSEngine 初始化失败: {e}")
    sys.exit(1)

try:
    datahub = DataHub(config)
    print("✅ DataHub 初始化成功")
except Exception as e:
    print(f"❌ DataHub 初始化失败: {e}")
    sys.exit(1)

print("\n[4/5] 检查数据文件...")
try:
    raw_path = Path(config['storage']['raw_path'])
    factors_path = Path(config['storage']['factors_path'])
    cs_path = Path(config['storage']['cs_path'])
    
    print(f"Raw目录: {raw_path.absolute()}")
    print(f"Factor目录: {factors_path.absolute()}")
    print(f"CS目录: {cs_path.absolute()}")
    
    if raw_path.exists():
        print("✅ Raw数据目录存在")
        daily_raw = raw_path / 'daily'
        min60_raw = raw_path / 'min60'
        if daily_raw.exists():
            print(f"  - daily数据: {daily_raw.exists()}")
        if min60_raw.exists():
            print(f"  - min60数据: {min60_raw.exists()}")
    else:
        print("⚠️ Raw数据目录不存在")
    
    if factors_path.exists():
        print("✅ Factor数据目录存在")
    else:
        print("⚠️ Factor数据目录不存在")
    
    if cs_path.exists():
        print("✅ CS数据目录存在")
    else:
        print("⚠️ CS数据目录不存在")
except Exception as e:
    print(f"❌ 检查数据文件失败: {e}")
    sys.exit(1)

print("\n[5/5] 检查通达信数据源...")
try:
    tdx_path = Path(config['data_source']['tdx_path'])
    print(f"通达信数据目录: {tdx_path.absolute()}")
    if tdx_path.exists():
        print("✅ 通达信数据目录存在")
        # 计算文件数量
        file_count = len(list(tdx_path.glob('*.txt')))
        print(f"  - TXT文件数量: {file_count}")
    else:
        print("❌ 通达信数据目录不存在")
except Exception as e:
    print(f"❌ 检查通达信数据源失败: {e}")
    sys.exit(1)

print("\n" + "=" * 80)
print("✅ 所有引擎和DataHub检查通过！")
print("=" * 80)
