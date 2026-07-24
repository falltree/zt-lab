"""检查和修复现有raw数据"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from datetime import datetime
from pathlib import Path


def check_and_fix_raw_data():
    """检查并修复raw数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    print("🔍 检查现有raw数据...")
    
    # 统计各年数据
    yearly_data = {}
    
    for year_dir in raw_path.glob("year=*"):
        year = int(year_dir.name.split("=")[1])
        
        yearly_data[year] = {
            "months": 0,
            "rows": 0,
            "symbols": set()
        }
        
        for month_dir in year_dir.glob("month=*"):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                yearly_data[year]["months"] += 1
                yearly_data[year]["rows"] += len(df)
                yearly_data[year]["symbols"].update(df["symbol"].unique().to_list())
    
    print(f"\n{'='*80}")
    print("📊 现有raw数据统计")
    print(f"{'='*80}")
    
    total_symbols = set()
    total_rows = 0
    
    for year in sorted(yearly_data.keys()):
        stats = yearly_data[year]
        total_symbols.update(stats["symbols"])
        total_rows += stats["rows"]
        
        print(f"\n📅 {year}:")
        print(f"   月份数: {stats['months']}")
        print(f"   数据行数: {stats['rows']:,}")
        print(f"   股票数: {len(stats['symbols'])}")
    
    print(f"\n{'='*80}")
    print(f"总计: {len(yearly_data)}年, {len(total_symbols)}股票, {total_rows:,}行")
    
    # 检查600036的数据完整性
    print(f"\n{'='*80}")
    print("🔍 检查600036的数据")
    print(f"{'='*80}")
    
    all_dfs = []
    for year in range(2018, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == "600036")
                if len(df) > 0:
                    all_dfs.append(df)
    
    if all_dfs:
        df = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
        
        print(f"\n📊 600036 数据:")
        print(f"   行数: {len(df)}")
        print(f"   日期范围: {df['date'].min()} 到 {df['date'].max()}")
        
        # 计算期望交易日
        start_date = df["date"].min()
        end_date = df["date"].max()
        total_days = (end_date - start_date).days
        expected = int(total_days * 5 / 7)
        
        print(f"   期望交易日: ~{expected}")
        print(f"   实际交易日: {len(df)}")
        print(f"   完整度: {len(df)/expected*100:.1f}%")
        
        return df
    
    return None


def test_dxqr(df):
    """测试DXQR"""
    from engines.factors.validated.dxqr.factor import compute_dxqr
    
    print(f"\n{'='*80}")
    print("🧪 测试DXQR因子")
    print(f"{'='*80}")
    
    df = compute_dxqr(df)
    
    expected = {
        "2025-01-02": {"qd": 42.81, "sd": 85.45, "zd": 82.83},
    }
    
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
    df = check_and_fix_raw_data()
    
    if df is not None:
        test_dxqr(df)


if __name__ == "__main__":
    main()
