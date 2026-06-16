import sys
import pandas as pd
from datetime import datetime
from pathlib import Path
from engines.raw_engine import RawEngine
from utils.config import load_config
from utils.logger import AlphaLogger

logger = AlphaLogger('test_min60')

print("=" * 80)
print("测试 min60 数据处理流程")
print("=" * 80)

config = load_config()
engine = RawEngine(config)

# 测试一个文件
test_file = Path("/home/falltree/tdxraw/5min/SZ#300125.txt")
if not test_file.exists():
    print(f"❌ 测试文件不存在: {test_file}")
    sys.exit(1)

print(f"\n✅ 测试文件存在: {test_file}")

# 1. 解析5分钟数据
print("\n[1/4] 解析5分钟数据...")
df5 = engine.parse_minute5_txt_file(str(test_file))
if df5 is None:
    print("❌ 解析失败")
    sys.exit(1)
print(f"✅ 解析成功，共 {len(df5)} 条记录")
print(f"   列: {df5.columns.tolist()}")
print(f"   前3条:")
print(df5.head(3))

# 2. 转换为60分钟
print("\n[2/4] 转换为60分钟...")
df60 = engine.minute5_to_minute60(df5)
if df60 is None:
    print("❌ 转换失败")
    sys.exit(1)
print(f"✅ 转换成功，共 {len(df60)} 条记录")
print(f"   列: {df60.columns.tolist()}")
print(f"   前3条:")
print(df60.head(3))
print(f"   date 列类型: {type(df60['date'].iloc[0])}")

# 检查 date 列类型
print(f"\n   date 列类型详情:")
print(f"      类型: {df60['date'].dtype}")
print(f"      示例值: {df60['date'].iloc[0]}")
print(f"      示例类型: {type(df60['date'].iloc[0])}")

# 3. 修复 date 列（如果需要）
if isinstance(df60['date'].iloc[0], datetime.date) and not isinstance(df60['date'].iloc[0], datetime):
    print("\n[3/4] 修复 date 列类型...")
    df60['date'] = pd.to_datetime(df60['date'])
    print(f"✅ 修复成功")
    print(f"   新类型: {df60['date'].dtype}")

# 4. 测试保存逻辑
print("\n[4/4] 测试保存逻辑...")
print(f"   可以访问 .dt.year: {hasattr(df60['date'], 'dt')}")
if hasattr(df60['date'], 'dt'):
    print(f"   year 示例: {df60['date'].dt.year.iloc[0]}")
    print(f"   month 示例: {df60['date'].dt.month.iloc[0]}")

print("\n" + "=" * 80)
print("✅ 测试完成！")
print("=" * 80)
