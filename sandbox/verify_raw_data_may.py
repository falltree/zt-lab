
"""
验证 2026 年 5 月的 raw 数据和原始通达信 txt 数据是否一致！
"""
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import polars as pl
from datetime import date
from core.path_guard import PathGuard
from core.config_loader import ConfigLoader

print("=" * 80)
print("验证 2026 年 5 月的 raw 数据和原始通达信 txt 数据一致性")
print("=" * 80)

# 1. 读取配置
cfg = ConfigLoader.load('paths')
tdx_path = Path(cfg['tdx_raw']['daily'])
print(f"\n通达信原始数据路径: {tdx_path}")

# 2. 读取 2026 年 5 月的 raw 数据
print("\n步骤 1: 读取已处理的 raw 数据 (2026年5月)...")
raw_path = PathGuard.get_raw_path("daily", 2026, 5)
data_file = raw_path / "data.parquet"

if not data_file.exists():
    print(f"  ❌ 文件不存在: {data_file}")
    sys.exit(1)

raw_may = pl.read_parquet(data_file)
print(f"  ✅ 已读取, 共 {len(raw_may):,} 条记录")

# 获取 2026 年 5 月的所有日期
all_dates = raw_may["date"].unique().sort()
print(f"  日期范围: {all_dates[0]} 到 {all_dates[-1]}")

# 3. 随机选择几只股票进行验证
symbols = raw_may["symbol"].unique().sort()
test_symbols = symbols[:5]  # 选前5只进行验证
print(f"\n步骤 2: 选择 {len(test_symbols)} 只股票进行验证: {test_symbols}")

# 4. 逐个验证
total_ok = 0
total_error = 0

for symbol in test_symbols:
    print(f"\n验证股票 {symbol}...")
    
    # 找到对应的通达信 txt 文件
    txt_file = None
    for prefix in ['SH#', 'SZ#', '']:
        if prefix:
            candidate = tdx_path / f"{prefix}{symbol}.txt"
        else:
            candidate = tdx_path / f"{symbol}.txt"
        if candidate.exists():
            txt_file = candidate
            break
    
    if not txt_file:
        print(f"  ⚠️  未找到原始 txt 文件")
        continue
    
    # 解析 txt 文件（使用 RawEngine 的方式直接解析）
    try:
        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        
        if not data_lines:
            print(f"  ⚠️  没有数据")
            continue
        
        # 解析数据（和 RawEngine 相同的方式）
        dates = []
        opens = []
        highs = []
        lows = []
        closes = []
        volumes = []
        amounts = []
        
        for line in data_lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) >= 7:
                try:
                    dates.append(parts[0])
                    opens.append(float(parts[1]))
                    highs.append(float(parts[2]))
                    lows.append(float(parts[3]))
                    closes.append(float(parts[4]))
                    volumes.append(int(parts[5]))  # 和 RawEngine 一样！不乘以100！
                    amounts.append(float(parts[6]))
                except:
                    continue
        
        if not dates:
            print(f"  ⚠️  没有有效数据")
            continue
        
        # 创建 DataFrame
        txt_data = pl.DataFrame({
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts,
            "symbol": [symbol] * len(dates)
        })
        
        # 转换日期格式和金额单位（和 RawEngine 一样）
        txt_data = txt_data.with_columns([
            pl.col("date").str.to_date("%Y/%m/%d"),
            (pl.col("amount") / 10000).alias("amount")
        ])
        
    except Exception as e:
        print(f"  ⚠️  解析错误: {e}")
        continue
    
    # 筛选 2026 年 5 月的数据
    txt_may = txt_data.filter(
        (pl.col("date") >= date(2026, 5, 1)) & 
        (pl.col("date") <= date(2026, 5, 31))
    )
    
    # 筛选 raw 数据中的这只股票
    raw_symbol = raw_may.filter(pl.col("symbol") == symbol).sort("date")
    
    if len(txt_may) != len(raw_symbol):
        print(f"  ❌ 记录数量不匹配: txt={len(txt_may)}, raw={len(raw_symbol)}")
        total_error += 1
        continue
    
    # 逐个字段验证
    all_match = True
    for i in range(len(txt_may)):
        txt_row = txt_may.row(i, named=True)
        raw_row = raw_symbol.row(i, named=True)
        
        for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
            if abs(txt_row[col] - raw_row[col]) > 0.001:
                print(f"  ❌ {txt_row['date']}: {col} 不匹配: txt={txt_row[col]}, raw={raw_row[col]}")
                all_match = False
                break
        
        if not all_match:
            break
    
    if all_match:
        print(f"  ✅ {symbol} 完全一致, 共 {len(txt_may)} 条记录")
        total_ok += 1
    else:
        total_error += 1

print("\n" + "=" * 80)
print(f"验证结果: {total_ok} 只股票完全一致, {total_error} 只股票存在差异")
print("=" * 80)

if total_error == 0:
    print("\n🎉 2026年5月的原始数据完全正确！")
else:
    print("\n⚠️  发现不一致的数据！")

