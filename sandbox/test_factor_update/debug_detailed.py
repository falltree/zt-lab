import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import polars as pl

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"

# 获取测试文件（取前5个）
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))[:5]
print(f"📁 待处理文件数: {len(txt_files)}")

for idx, txt_file in enumerate(txt_files):
    basename = os.path.basename(txt_file).replace(".txt", "")
    if "#" in basename:
        symbol = basename.split("#")[1]
    else:
        symbol = basename
    
    print(f"\n{'='*50}")
    print(f"🔍 文件 {idx+1}: {basename}")
    print(f"📈 股票代码: {symbol}")
    
    try:
        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        print(f"📝 文件行数: {len(lines)}")
        
        if len(lines) > 2:
            print(f"🔸 第1行 (表头): {lines[0].strip()[:80]}")
            print(f"🔸 第2行 (列名): {lines[1].strip()[:80]}")
            print(f"🔸 第3行 (数据): {lines[2].strip()[:80]}")
            
            # 检查数据格式
            data_lines = lines[2:]
            print(f"📊 数据行数: {len(data_lines)}")
            
            # 解析前3行数据
            for i, line in enumerate(data_lines[:3]):
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    print(f"   数据行{i+1}: {len(parts)}列 -> {parts[:5]}...")
                    
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*50}")
print("✅ 调试完成")
