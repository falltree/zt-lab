import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.raw.raw_engine import RawEngine
import tempfile
import glob
import shutil

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"
test_storage_path = "/home/falltree/zt-lab/sandbox/test_factor_update/output_debug"

if os.path.exists(test_storage_path):
    shutil.rmtree(test_storage_path)

print(f"📊 调试并行处理 min60 数据")
print(f"输入目录: {tdx_path}")
print(f"输出目录: {test_storage_path}")

# 获取测试文件（取前20个）
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))[:20]
print(f"📁 待处理文件数: {len(txt_files)}")

# 分批处理
stocks_per_worker = 10
total_batches = (len(txt_files) + stocks_per_worker - 1) // stocks_per_worker
print(f"📦 分成 {total_batches} 批处理，每批 {stocks_per_worker} 只股票")

batches = []
for i in range(0, len(txt_files), stocks_per_worker):
    batches.append(txt_files[i:i + stocks_per_worker])

# 创建临时目录
with tempfile.TemporaryDirectory() as tmpdir:
    print(f"\n🔄 使用临时目录: {tmpdir}")
    
    # 模拟并行处理：每个批次写入独立文件
    for i, batch in enumerate(batches):
        print(f"  处理批 {i+1}/{total_batches} ({len(batch)}只股票)")
        RawEngine._process_min60_batch(batch, tmpdir, i)
    
    # 检查临时文件
    temp_parquet_files = glob.glob(os.path.join(tmpdir, "year=*", "month=*", "data_*.parquet"))
    print(f"\n📦 临时文件数: {len(temp_parquet_files)}")
    
    # 统计临时文件中的股票数
    import polars as pl
    all_symbols = set()
    for temp_file in temp_parquet_files:
        df = pl.read_parquet(temp_file)
        symbols = df["symbol"].unique().to_list()
        all_symbols.update(symbols)
    print(f"📈 临时文件中的股票数: {len(all_symbols)}")
    print(f"📋 股票列表: {sorted(list(all_symbols))}")
    
    # 合并到最终位置
    print("\n🔄 合并临时文件...")
    RawEngine._merge_min60_batches(tmpdir, test_storage_path)

print("\n✅ 处理完成!")

# 验证结果
parquet_files = glob.glob(os.path.join(test_storage_path, "year=*", "month=*", "data.parquet"))
print(f"\n📦 生成的Parquet文件数: {len(parquet_files)}")

total_records = 0
total_symbols = set()
for pq_file in parquet_files:
    df = pl.read_parquet(pq_file)
    total_records += len(df)
    total_symbols.update(df["symbol"].unique().to_list())

print(f"📊 总记录数: {total_records}")
print(f"📈 股票数量: {len(total_symbols)}")
print(f"📋 股票列表: {sorted(list(total_symbols))}")

if len(total_symbols) == len(txt_files):
    print("✅ 验证通过!")
else:
    print(f"❌ 验证失败! 期望 {len(txt_files)} 只股票，实际 {len(total_symbols)} 只")
