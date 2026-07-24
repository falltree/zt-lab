
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import polars as pl
from core.path_guard import PathGuard

def load_daily_factors(symbol, dates):
    """从日线因子缓存中读取指定股票在指定日期的数据"""
    storage_path = PathGuard.get_factor_path("daily")
    all_dfs = []
    
    for year_dir in sorted(Path(storage_path).glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            data_path = month_dir / "data.parquet"
            if data_path.exists():
                try:
                    df = pl.read_parquet(data_path)
                    df = df.filter(pl.col("symbol") == symbol)
                    if len(df) > 0:
                        all_dfs.append(df)
                except Exception as e:
                    print(f"Error reading {data_path}: {e}")
                    continue
    
    if not all_dfs:
        return None
    
    combined = pl.concat(all_dfs).sort("date")
    
    result = []
    for date in dates:
        filtered = combined.filter(pl.col("date") == date)
        if len(filtered) > 0:
            result.append(filtered)
    
    if result:
        return pl.concat(result)
    return None

def load_min60_factors(symbol, dates):
    """从60分钟因子缓存中读取指定股票在指定日期的数据"""
    storage_path = PathGuard.get_factor_path("min60")
    all_dfs = []
    
    for year_dir in sorted(Path(storage_path).glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            data_path = month_dir / "data.parquet"
            if data_path.exists():
                try:
                    df = pl.read_parquet(data_path)
                    df = df.filter(pl.col("symbol") == symbol)
                    if len(df) > 0:
                        # 添加date列（从datetime提取）
                        df = df.with_columns(df["datetime"].dt.date().alias("date"))
                        all_dfs.append(df)
                except Exception as e:
                    print(f"Error reading {data_path}: {e}")
                    continue
    
    if not all_dfs:
        return None
    
    combined = pl.concat(all_dfs).sort("datetime")
    
    result = []
    for date in dates:
        filtered = combined.filter(pl.col("date") == date)
        if len(filtered) > 0:
            result.append(filtered)
    
    if result:
        return pl.concat(result)
    return None

def main():
    print("=" * 80)
    print("读取因子数据并输出到表格文件")
    print("=" * 80)
    
    # 任务1：日线因子
    print("\n[任务1] 读取日线因子数据")
    print("-" * 60)
    
    # 上海股票：600000 浦发银行
    sh_stock = "600000"
    # 深圳股票：000001 平安银行
    sz_stock = "000001"
    
    daily_dates = [pl.date(2023, 1, 3), pl.date(2026, 1, 5)]
    
    print(f"上海股票: {sh_stock}")
    sh_df = load_daily_factors(sh_stock, daily_dates)
    if sh_df is not None:
        print(f"  找到 {len(sh_df)} 条记录")
        sh_df = sh_df.with_columns(pl.lit("daily").alias("freq"), pl.lit(sh_stock).alias("market"), pl.lit("上海").alias("market_name"))
    else:
        print(f"  未找到数据")
        sh_df = pl.DataFrame()
    
    print(f"深圳股票: {sz_stock}")
    sz_df = load_daily_factors(sz_stock, daily_dates)
    if sz_df is not None:
        print(f"  找到 {len(sz_df)} 条记录")
        sz_df = sz_df.with_columns(pl.lit("daily").alias("freq"), pl.lit(sz_stock).alias("market"), pl.lit("深圳").alias("market_name"))
    else:
        print(f"  未找到数据")
        sz_df = pl.DataFrame()
    
    daily_result = pl.concat([sh_df, sz_df]) if len(sh_df) > 0 or len(sz_df) > 0 else None
    
    # 任务2：60分钟因子
    print("\n[任务2] 读取60分钟因子数据")
    print("-" * 60)
    
    # 另外不同的上海股票：601398 工商银行
    sh_stock_min60 = "601398"
    # 另外不同的深圳股票：000002 万科A
    sz_stock_min60 = "000002"
    
    min60_dates = [pl.date(2022, 1, 4), pl.date(2025, 1, 2)]
    
    print(f"上海股票: {sh_stock_min60}")
    sh_min60_df = load_min60_factors(sh_stock_min60, min60_dates)
    if sh_min60_df is not None:
        print(f"  找到 {len(sh_min60_df)} 条记录")
        sh_min60_df = sh_min60_df.with_columns(pl.lit("min60").alias("freq"), pl.lit(sh_stock_min60).alias("market"), pl.lit("上海").alias("market_name"))
    else:
        print(f"  未找到数据")
        sh_min60_df = pl.DataFrame()
    
    print(f"深圳股票: {sz_stock_min60}")
    sz_min60_df = load_min60_factors(sz_stock_min60, min60_dates)
    if sz_min60_df is not None:
        print(f"  找到 {len(sz_min60_df)} 条记录")
        sz_min60_df = sz_min60_df.with_columns(pl.lit("min60").alias("freq"), pl.lit(sz_stock_min60).alias("market"), pl.lit("深圳").alias("market_name"))
    else:
        print(f"  未找到数据")
        sz_min60_df = pl.DataFrame()
    
    min60_result = pl.concat([sh_min60_df, sz_min60_df]) if len(sh_min60_df) > 0 or len(sz_min60_df) > 0 else None
    
    # 合并结果
    all_results = []
    if daily_result is not None and len(daily_result) > 0:
        # 日线数据添加空的datetime列（使用datetime类型）
        daily_result = daily_result.with_columns(pl.lit(None).cast(pl.Datetime).alias("datetime"))
        all_results.append(daily_result)
    if min60_result is not None and len(min60_result) > 0:
        all_results.append(min60_result)
    
    if all_results:
        # 确保列顺序一致
        combined_cols = set()
        for df in all_results:
            combined_cols.update(df.columns)
        
        # 确保所有数据框有相同的列
        for i, df in enumerate(all_results):
            for col in combined_cols:
                if col not in df.columns:
                    all_results[i] = df.with_columns(pl.lit(None).alias(col))
        
        # 确保列顺序一致
        all_columns = list(combined_cols)
        for i, df in enumerate(all_results):
            all_results[i] = df.select(all_columns)
        
        final_df = pl.concat(all_results)
        
        # 整理列顺序
        common_cols = ["freq", "market", "market_name", "symbol", "date"]
        if "datetime" in final_df.columns:
            common_cols.insert(4, "datetime")
        
        other_cols = [col for col in final_df.columns if col not in common_cols]
        final_df = final_df.select(common_cols + other_cols)
        
        # 保存到文件
        output_path = Path(project_root) / "output" / "factor_data_output.parquet"
        final_df.write_parquet(output_path)
        print(f"\n✅ 数据已保存到: {output_path}")
        
        # 也保存一份CSV便于查看
        csv_path = Path(project_root) / "output" / "factor_data_output.csv"
        final_df.write_csv(csv_path)
        print(f"✅ CSV格式已保存到: {csv_path}")
        
        # 打印预览
        print("\n📊 数据预览:")
        print("-" * 80)
        print(final_df.head(20))
        
    else:
        print("\n❌ 没有找到任何数据")

if __name__ == "__main__":
    main()
