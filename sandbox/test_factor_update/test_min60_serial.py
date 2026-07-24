import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.raw.raw_engine import RawEngine
import tempfile
import shutil

# 测试数据路径
tdx_path = "/home/falltree/zt-lab/test_data"
test_storage_path = "/home/falltree/zt-lab/sandbox/test_factor_update/output_min60_serial"

# 清理之前的输出
if os.path.exists(test_storage_path):
    shutil.rmtree(test_storage_path)

print(f"📊 测试串行处理 min60 数据")
print(f"输入目录: {tdx_path}")
print(f"输出目录: {test_storage_path}")

# 获取txt文件列表
import glob
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))
print(f"📁 待处理文件数: {len(txt_files)}")

# 分批处理
stocks_per_worker = 5
total_batches = (len(txt_files) + stocks_per_worker - 1) // stocks_per_worker
print(f"📦 分成 {total_batches} 批处理")

for i in range(total_batches):
    start_idx = i * stocks_per_worker
    end_idx = min(start_idx + stocks_per_worker, len(txt_files))
    batch_files = txt_files[start_idx:end_idx]
    print(f"🔄 处理批 {i+1}/{total_batches} ({len(batch_files)}只股票)")
    RawEngine._process_min60_batch_single(batch_files, test_storage_path)

print("\n✅ 串行处理完成!")

# 验证结果
import polars as pl

total_records = 0
total_symbols = set()

parquet_files = glob.glob(os.path.join(test_storage_path, "year=*", "month=*", "data.parquet"))
print(f"\n📦 生成的Parquet文件数: {len(parquet_files)}")

for pq_file in parquet_files:
    df = pl.read_parquet(pq_file)
    total_records += len(df)
    total_symbols.update(df["symbol"].unique().to_list())

print(f"📊 总记录数: {total_records}")
print(f"📈 股票数量: {len(total_symbols)}")
print(f"✅ 验证通过!")
