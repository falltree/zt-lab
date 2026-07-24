"""删除并重建raw数据"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import shutil
from pathlib import Path
from datetime import datetime


def delete_raw_data():
    """删除现有的raw数据"""
    from core.path_guard import PathGuard
    
    daily_path = PathGuard.get_raw_path("daily")
    
    print("🗑️ 删除现有raw数据...")
    
    # 删除所有year目录
    for year_dir in daily_path.glob("year=*"):
        if year_dir.is_dir():
            shutil.rmtree(year_dir)
            print(f"   删除: {year_dir}")
    
    print("✅ 删除完成")


def rebuild_raw_data():
    """重建raw数据"""
    from core.path_guard import PathGuard
    
    tdx_path = Path("/home/falltree/tdx_data")  # TDX数据目录
    daily_path = PathGuard.get_raw_path("daily")
    
    print(f"\n🔨 重建raw数据")
    print(f"TDX路径: {tdx_path}")
    print(f"存储路径: {daily_path}")
    
    # 检查TDX数据是否存在
    lday_path = tdx_path / "lday"
    if not lday_path.exists():
        print("❌ TDX数据目录不存在！")
        print("请设置正确的TDX数据路径")
        return False
    
    # 获取股票列表
    txt_files = list(lday_path.glob("*.txt"))
    if not txt_files:
        print("❌ 没有找到txt文件！")
        return False
    
    print(f"📊 找到 {len(txt_files)} 个股票txt文件")
    
    # 使用Polars批量导入
    import polars as pl
    
    # 分批处理（每批300个股票）
    batch_size = 300
    batches = [txt_files[i:i+batch_size] for i in range(0, len(txt_files), batch_size)]
    
    print(f"📦 分成 {len(batches)} 批处理")
    
    for batch_idx, batch in enumerate(batches):
        print(f"\n🔄 处理第 {batch_idx+1} 批 ({len(batch)} 个股票)")
        
        dfs = []
        for txt_file in batch:
            symbol = txt_file.stem
            
            try:
                df = pl.read_csv(
                    txt_file,
                    has_header=False,
                    separator="\t",
                    new_columns=["date", "open", "high", "low", "close", "volume", "amount"],
                    dtypes={
                        "date": pl.Utf8,
                        "open": pl.Float64,
                        "high": pl.Float64,
                        "low": pl.Float64,
                        "close": pl.Float64,
                        "volume": pl.Float64,
                        "amount": pl.Float64,
                    }
                )
                
                if len(df) > 0:
                    df = df.with_columns([
                        pl.lit(symbol).alias("symbol"),
                        pl.col("date").str.to_date("%Y%m%d").alias("date"),
                        (pl.col("amount") / 100).alias("amount"),
                        pl.col("volume").cast(pl.Int64).alias("volume")
                    ])
                    dfs.append(df)
            
            except Exception as e:
                print(f"   ⚠️ 跳过 {symbol}: {e}")
        
        if dfs:
            combined = pl.concat(dfs)
            combined = combined.with_columns([
                combined["date"].dt.year().alias("year"),
                combined["date"].dt.month().alias("month")
            ])
            
            # 按月份写入
            for (year, month), group_df in combined.group_by(["year", "month"], maintain_order=True):
                month_path = daily_path / f"year={year}" / f"month={month:02d}"
                month_path.mkdir(parents=True, exist_ok=True)
                group_df.write_parquet(month_path / "data.parquet")
        
        print(f"   ✅ 完成")
    
    print("\n✅ 重建完成")
    return True


def verify_rebuild():
    """验证重建后的数据"""
    from core.path_guard import PathGuard
    
    daily_path = PathGuard.get_raw_path("daily")
    
    print(f"\n{'='*70}")
    print("📋 验证重建结果")
    print(f"{'='*70}")
    
    total_rows = 0
    total_files = 0
    symbols = set()
    
    for year_dir in daily_path.glob("year=*"):
        for month_dir in year_dir.glob("month=*"):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                total_rows += len(df)
                total_files += 1
                symbols.update(df["symbol"].unique().to_list())
    
    print(f"文件数: {total_files}")
    print(f"股票数: {len(symbols)}")
    print(f"数据行数: {total_rows:,}")
    
    return len(symbols), total_rows


def test_dxqr_after_rebuild():
    """重建后测试DXQR"""
    from engines.factors.validated.dxqr.factor import compute_dxqr
    import polars as pl
    
    symbol = "600036"
    
    from core.path_guard import PathGuard
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2020, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        print("❌ 没有找到数据")
        return
    
    df = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    
    print(f"\n📊 {symbol} 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算DXQR
    df = compute_dxqr(df)
    
    expected = {
        "2025-01-02": {"qd": 42.81, "sd": 85.45, "zd": 82.83},
    }
    
    print(f"\n{'='*70}")
    print("DXQR验证结果")
    print(f"{'='*70}")
    
    for date_str, expected_vals in expected.items():
        target_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        row = df.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) > 0:
            row = row[0]
            
            print(f"\n📆 {date_str}:")
            for key in ["qd", "sd", "zd"]:
                computed = row[key]
                expected_val = expected_vals[key]
                diff = computed - expected_val
                status = "✅" if abs(diff) < 0.5 else "❌"
                
                print(f"    {status} {key}: {computed:8.4f} (期望: {expected_val:.2f})")


def main():
    """主函数"""
    # 步骤1: 删除现有数据
    delete_raw_data()
    
    # 步骤2: 重建数据
    success = rebuild_raw_data()
    
    if not success:
        print("❌ 重建失败")
        return
    
    # 步骤3: 验证重建
    num_symbols, num_rows = verify_rebuild()
    
    # 步骤4: 测试DXQR
    test_dxqr_after_rebuild()


if __name__ == "__main__":
    main()
