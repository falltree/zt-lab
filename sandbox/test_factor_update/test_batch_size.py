import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import psutil
import time

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"

# 获取测试文件
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))
print(f"📁 总文件数: {len(txt_files)}")

# 测试不同批次大小
test_batch_sizes = [100, 200, 300, 400, 500, 600]

print(f"\n{'='*70}")
print(f"系统配置: {psutil.cpu_count()}核CPU, {psutil.virtual_memory().available/(1024**3):.1f}GB可用内存")
print(f"{'='*70}")

for batch_size in test_batch_sizes:
    print(f"\n🔍 测试批次大小: {batch_size}")
    
    # 取第一批测试
    test_files = txt_files[:batch_size]
    print(f"   测试文件数: {len(test_files)}")
    
    # 记录开始时间和内存
    start_time = time.time()
    start_mem = psutil.virtual_memory().used
    
    # 读取文件内容（模拟处理过程）
    total_lines = 0
    for txt_file in test_files:
        try:
            with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
                total_lines += len(lines)
        except:
            pass
    
    # 记录结束时间和内存
    end_time = time.time()
    end_mem = psutil.virtual_memory().used
    
    # 计算指标
    elapsed = end_time - start_time
    mem_used = (end_mem - start_mem) / (1024**3)
    mem_per_stock = mem_used / batch_size * 1024  # MB per stock
    
    print(f"   读取行数: {total_lines:,}")
    print(f"   耗时: {elapsed:.2f}秒")
    print(f"   内存增加: {mem_used:.2f}GB")
    print(f"   每只股票内存: {mem_per_stock:.2f}MB")
    
    # 评估可行性
    available_mem = psutil.virtual_memory().available / (1024**3)
    workers = 4
    required_mem = mem_used * workers
    feasible = "✅" if required_mem < available_mem * 0.8 else "❌"
    
    print(f"   {feasible} 4 workers需要: {required_mem:.2f}GB (可用: {available_mem:.2f}GB)")
    
    # 如果内存使用过高，提前停止
    if mem_used > available_mem * 0.5:
        print(f"   ⚠️ 内存使用过高，停止测试")
        break

print(f"\n{'='*70}")
print("测试完成!")
```

