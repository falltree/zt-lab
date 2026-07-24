"""测试已验证因子的计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from core.path_guard import PathGuard

def load_single_stock(symbol):
    """加载单股票数据"""
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2021, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    df = pl.concat(all_dfs, rechunk=True)
    df = df.sort("date")
    df = df.unique(subset=["date"], keep="last")
    
    return df

# 加载已验证的因子模块
from engines.factors.validated.rsi.factor import compute_rsi
from engines.factors.validated.macd.factor import compute_macd
from engines.factors.validated.dmi.factor import compute_dmi
from engines.factors.validated.zlcc.factor import compute_zlcc
from engines.factors.validated.dxqr.factor import compute_dxqr

# 测试数据
symbol = "600519"
target_date = pl.date(2024, 1, 31)

print("=" * 80)
print(f"测试已验证因子 - 股票: {symbol}, 日期: {target_date}")
print("=" * 80)

# 加载数据
df = load_single_stock(symbol)
print(f"\n数据行数: {len(df)}")
print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")

# 计算所有已验证因子
print("\n计算已验证因子...")
df = compute_rsi(df)
df = compute_macd(df)
df = compute_dmi(df)
df = compute_zlcc(df)
df = compute_dxqr(df)

# 获取目标日期数据
target_df = df.filter(pl.col("date") == target_date)

if len(target_df) > 0:
    row = target_df.to_dicts()[0]
    
    print(f"\n{'=' * 80}")
    print("已验证因子计算结果:")
    print(f"{'=' * 80}")
    
    factors_to_show = [
        ('rsi1', 'rsi2', 'rsi3'),
        ('dif', 'dea', 'macd'),
        ('pdi', 'mdi', 'adx'),
        ('zl1', 'zl2', 'zl3'),
        ('qd', 'sd', 'zd'),
        ('jqd', 'jsd', 'jzd'),
    ]
    
    for group in factors_to_show:
        line = ""
        for factor in group:
            if factor in row:
                val = row[factor]
                if val is not None and not (isinstance(val, float) and val != val):
                    if abs(val) > 1e6:
                        line += f"{factor}: {val:.2e}  "
                    else:
                        line += f"{factor}: {val:.4f}  "
                else:
                    line += f"{factor}: NA  "
        print(line)
    
    print(f"\n{'=' * 80}")
    print("✅ 已验证因子计算完成！")
else:
    print(f"\n❌ 没有找到 {target_date} 的数据")
