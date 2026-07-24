import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.raw.raw_engine import RawEngine
import shutil
import glob

tdx_path = "/home/falltree/tdxraw/5min"
test_storage_path = "/home/falltree/zt-lab/sandbox/test_factor_update/output_min60_debug"

if os.path.exists(test_storage_path):
    shutil.rmtree(test_storage_path)

print(f"📊 测试串行处理 min60 数据")
print(f"输入目录: {tdx_path}")
print(f"输出目录: {test_storage_path}")

txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))
print(f"📁 待处理文件数: {len(txt_files)}")

# 只测试第一个文件
if txt_files:
    test_file = txt_files[0]
    print(f"\n🔍 调试第一个文件: {test_file}")
    
    basename = os.path.basename(test_file).replace(".txt", "")
    if "#" in basename:
        symbol = basename.split("#")[1]
    else:
        symbol = basename
    print(f"📈 股票代码: {symbol}")
    
    with open(test_file, 'r', encoding='gbk', errors='ignore') as f:
        lines = f.readlines()
    
    print(f"📝 文件行数: {len(lines)}")
    if len(lines) > 2:
        print(f"🔸 前3行数据:")
        for i in range(min(5, len(lines))):
            print(f"  行{i+1}: {lines[i][:100]}")
    
    # 调用处理方法
    print(f"\n🔄 处理单个文件...")
    RawEngine._process_min60_batch_single([test_file], test_storage_path)
    
    # 检查输出
    parquet_files = glob.glob(os.path.join(test_storage_path, "year=*", "month=*", "data.parquet"))
    print(f"\n📦 生成的Parquet文件数: {len(parquet_files)}")
    
    if parquet_files:
        import polars as pl
        df = pl.read_parquet(parquet_files[0])
        print(f"📊 第一个文件记录数: {len(df)}")
        print(f"📋 列名: {df.columns}")
        if len(df) > 0:
            print(f"🔸 前3行数据:")
            print(df.head(3))
else:
    print("❌ 没有找到txt文件")
