
"""
抽样验证 2026 年 5 月的 raw 数据和原始通达信 txt 数据的一致性 - 10个股票
"""
import sys
import random
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import polars as pl
from core.config_loader import ConfigLoader
from core.path_guard import PathGuard

print("=" * 80)
print("抽样验证 2026 年 5 月的 raw 数据和原始通达信 txt 数据 - 10个股票")
print("=" * 80)

# 1. 读取配置，找到通达信数据路径
cfg = ConfigLoader.load('paths')
tdx_path = Path(cfg['tdx_raw']['daily'])
print(f"\n通达信原始数据路径: {tdx_path}")

# 2. 读取 2026 年 5 月的 raw data
print("\n读取存储的 2026 年 5 月 raw 数据...")
raw_path = PathGuard.get_raw_path("daily", 2026, 5)
data_file = raw_path / "data.parquet"

if not data_file.exists():
    print(f"  文件不存在: {data_file}")
    sys.exit(1)

raw_may = pl.read_parquet(data_file)
print(f"  读取成功! 共 {len(raw_may):,} 条记录")

# 3. 获取所有 symbol
all_symbols = raw_may['symbol'].unique().sort().to_list()
print(f"  总共有 {len(all_symbols)} 只股票有 2026-05 的数据")

# 4. 随机抽取 10 个股票
random.seed(42)
sample_symbols = random.sample(all_symbols, min(10, len(all_symbols)))
print(f"\n抽样验证 10 个股票: {sample_symbols}")

# 5. 逐个验证
total_ok = 0
total_error = 0
error_details = []

for symbol in sample_symbols:
    print(f"\n{'='*60}")
    print(f"验证股票: {symbol}")
    print(f"{'='*60}")
    
    # 找到对应的通达信原始 txt 文件
    txt_file = None
    for prefix in ['SZ#', 'SH#', '']:
        candidate = tdx_path / f"{prefix}{symbol}.txt"
        if candidate.exists():
            txt_file = candidate
            break
    
    if not txt_file:
        print(f"  未找到原始 txt 文件: {symbol}")
        total_error += 1
        error_details.append((symbol, "未找到原始文件"))
        continue
    
    print(f"  原始 txt 文件: {txt_file.name}")
    
    # 读取 raw data 里该股票的 2026-05 数据
    raw_symbol = raw_may.filter(pl.col('symbol') == symbol).sort('date')
    print(f"  Raw data 记录数: {len(raw_symbol)}")
    
    # 解析 txt 文件
    try:
        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        
        # 转换为 DataFrame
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
                    volumes.append(int(parts[5]))  # Raw 数据没有乘以100!
                    amounts.append(float(parts[6]))
                except:
                    continue
        
        if not dates:
            print(f"  Txt 文件没有数据")
            total_error += 1
            error_details.append((symbol, "Txt 文件无数据"))
            continue
        
        # 创建 DataFrame
        txt_df = pl.DataFrame({
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts
        })
        
        # 转换日期格式
        txt_df = txt_df.with_columns([
            pl.col("date").str.to_date("%Y/%m/%d"),
            (pl.col("amount") / 10000).alias("amount")  # 转换为万元
        ])
        
        # 筛选 2026 年 5 月的数据
        txt_may = txt_df.filter(
            (pl.col("date") >= pl.date(2026, 5, 1)) & 
            (pl.col("date") <= pl.date(2026, 5, 31))
        ).sort('date')
        
        print(f"  Txt 数据记录数: {len(txt_may)}")
        
        # 比较记录数
        if len(txt_may) != len(raw_symbol):
            print(f"  记录数不匹配!")
            print(f"     Txt 日期范围: {txt_may['date'].min()} ~ {txt_may['date'].max()}")
            print(f"     Raw 日期范围: {raw_symbol['date'].min()} ~ {raw_symbol['date'].max()}")
            total_error += 1
            error_details.append((symbol, "记录数不匹配"))
            continue
        
        # 比较数据一致性
        match_count = 0
        mismatch_count = 0
        first_mismatch = None
        
        for i in range(len(txt_may)):
            txt_row = txt_may.row(i, named=True)
            raw_row = raw_symbol.row(i, named=True)
            
            match = True
            mismatch_cols = []
            
            for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
                val_txt = txt_row[col]
                val_raw = raw_row[col]
                
                if col in ['amount']:
                    # 浮点数比较
                    if abs(val_txt - val_raw) > 0.01:
                        match = False
                        mismatch_cols.append(f"{col}: {val_txt:.2f} vs {val_raw:.2f}")
                elif col in ['volume']:
                    if val_txt != val_raw:
                        match = False
                        mismatch_cols.append(f"{col}: {val_txt} vs {val_raw}")
                else:
                    # 价格比较
                    if abs(val_txt - val_raw) > 0.001:
                        match = False
                        mismatch_cols.append(f"{col}: {val_txt} vs {val_raw}")
            
            if match:
                match_count += 1
            else:
                mismatch_count += 1
                if first_mismatch is None:
                    first_mismatch = f"{txt_row['date']}: {', '.join(mismatch_cols)}"
        
        if mismatch_count == 0:
            print(f"  完全一致! {match_count} 条记录全部匹配")
            total_ok += 1
        else:
            print(f"  有 {mismatch_count} 条记录不匹配")
            if first_mismatch:
                print(f"     第一个不匹配: {first_mismatch}")
            total_error += 1
            error_details.append((symbol, f"{mismatch_count} 条不匹配"))
        
    except Exception as e:
        print(f"  验证失败: {e}")
        import traceback
        print(f"    {traceback.format_exc()}")
        total_error += 1
        error_details.append((symbol, f"异常: {e}"))

# 最终总结
print("\n" + "=" * 80)
print("最终总结")
print("=" * 80)
print(f"完全一致: {total_ok} 只")
print(f"有问题: {total_error} 只")

if error_details:
    print("\n问题详情:")
    for symbol, err in error_details:
        print(f"   {symbol}: {err}")

print("\n" + "=" * 80)

if total_error == 0:
    print("全部 10 只股票验证通过！数据完全一致！")
else:
    print("部分股票验证失败！")

