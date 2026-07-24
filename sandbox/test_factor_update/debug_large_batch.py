import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.raw.raw_engine import RawEngine
import tempfile
import glob
import shutil
import polars as pl

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"
test_storage_path = "/home/falltree/zt-lab/sandbox/test_factor_update/output_large_batch"

if os.path.exists(test_storage_path):
    shutil.rmtree(test_storage_path)

print(f"📊 测试大批次处理")
print(f"输入目录: {tdx_path}")

# 获取测试文件（取前20个）
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))[:20]
print(f"📁 待处理文件数: {len(txt_files)}")

# 分批处理（2批，每批10只）
stocks_per_worker = 10
batches = []
for i in range(0, len(txt_files), stocks_per_worker):
    batches.append(txt_files[i:i + stocks_per_worker])

print(f"📦 分成 {len(batches)} 批处理，每批 {stocks_per_worker} 只股票")

# 创建临时目录
with tempfile.TemporaryDirectory() as tmpdir:
    print(f"\n🔄 使用临时目录: {tmpdir}")
    
    # 处理每个批次
    for i, batch in enumerate(batches):
        print(f"\n  处理批 {i+1}/{len(batches)} ({len(batch)}只股票)")
        RawEngine._process_min60_batch(batch, tmpdir, i)
    
    # 检查临时文件结构
    print(f"\n📦 临时文件结构:")
    temp_parquet_files = sorted(glob.glob(os.path.join(tmpdir, "year=*", "month=*", "data_*.parquet")))
    print(f"   临时文件总数: {len(temp_parquet_files)}")
    
    # 统计每批的文件数
    for batch_id in range(len(batches)):
        batch_files = [f for f in temp_parquet_files if f"data_{batch_id}" in f]
        print(f"   批{batch_id} 文件数: {len(batch_files)}")
    
    # 检查每个文件中的股票
    print(f"\n📈 各文件中的股票:")
    all_symbols = {}
    for temp_file in temp_parquet_files:
        df = pl.read_parquet(temp_file)
        symbols = df["symbol"].unique().to_list()
        batch_id = int(temp_file.split("data_")[1].replace(".parquet", ""))
        for s in symbols:
            if s not in all_symbols:
                all_symbols[s] = []
            if batch_id not in all_symbols[s]:
                all_symbols[s].append(batch_id)
    
    print(f"   发现股票数: {len(all_symbols)}")
    for symbol, batches_found in sorted(all_symbols.items())[:5]:  # 只显示前5个
        print(f"   {symbol}: 出现在批 {batches_found}")
    if len(all_symbols) > 5:
        print(f"   ... 还有 {len(all_symbols) - 5} 只股票")
    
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
    print("\n✅ 验证通过!")
else:
    print(f"\n❌ 验证失败! 期望 {len(txt_files)} 只股票，实际 {len(total_symbols)} 只")
    
    # 找出丢失的股票
    expected_symbols = set()
    for f in txt_files:
        basename = os.path.basename(f).replace(".txt", "")
        symbol = basename.split("#")[1] if "#" in basename else basename
        expected_symbols.add(symbol)
    
    missing = expected_symbols - total_symbols
    print(f"❌ 丢失的股票: {sorted(list(missing))}")
