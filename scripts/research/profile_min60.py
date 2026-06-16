import time
import cProfile
import pstats
from io import StringIO
from pathlib import Path
from engines.raw_engine import RawEngine
from utils.config import load_config

config = load_config()
engine = RawEngine(config)

test_file = "/home/falltree/tdxraw/5min/SZ#300125.txt"

print("=" * 80)
print("性能分析：找出真正的瓶颈")
print("=" * 80)

# 测试解析速度
print("\n[1] 测试解析5分钟文件...")
start = time.time()
df5 = engine.parse_minute5_txt_file(test_file)
parse_time = time.time() - start
print(f"   解析耗时: {parse_time:.3f}秒")
print(f"   记录数: {len(df5)}")

# 测试转换速度
print("\n[2] 测试5分钟转60分钟...")
start = time.time()
df60 = engine.minute5_to_minute60(df5)
convert_time = time.time() - start
print(f"   转换耗时: {convert_time:.3f}秒")
print(f"   输出记录数: {len(df60)}")

# 测试保存速度（模拟）
print("\n[3] 测试保存逻辑...")
import pandas as pd
start = time.time()
df60['year'] = df60['date'].dt.year
df60['month'] = df60['date'].dt.month
save_prep_time = time.time() - start
print(f"   准备耗时: {save_prep_time:.3f}秒")

# 总计
print("\n" + "=" * 80)
print(f"单支股票总耗时: {parse_time + convert_time:.3f}秒")
print(f"5522支股票串行耗时: {5522 * (parse_time + convert_time) / 60:.1f}分钟")
print("=" * 80)

# profiling详细分析
print("\n进行Profiling分析...")
profiler = cProfile.Profile()
profiler.enable()

# 执行100次解析+转换
for i in range(100):
    df5 = engine.parse_minute5_txt_file(test_file)
    df60 = engine.minute5_to_minute60(df5)

profiler.disable()

s = StringIO()
ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
ps.print_stats(20)
print(s.getvalue())
