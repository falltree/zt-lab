"""验证修正后的DXQR计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from datetime import datetime
from engines.factors.validated.dxqr.factor import compute_dxqr


def load_single_stock(symbol, start_date, end_date):
    """加载单股票数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    all_dfs = []
    current_dt = start_dt
    
    while current_dt <= end_dt:
        year = current_dt.year
        month = current_dt.month
        
        data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
        
        if data_file.exists():
            df = pl.read_parquet(data_file)
            df = df.filter(pl.col("symbol") == symbol)
            
            if len(df) > 0:
                df = df.filter(
                    (pl.col("date") >= start_dt) & 
                    (pl.col("date") <= end_dt)
                )
                
                if len(df) > 0:
                    all_dfs.append(df)
        
        if current_dt.month == 12:
            current_dt = datetime(current_dt.year + 1, 1, 1)
        else:
            current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs, rechunk=True)
    df = df.sort("date")
    df = df.unique(subset=["date"], keep="last")
    
    return df


def test_dxqr():
    """测试DXQR计算"""
    symbol = "600036"
    
    # 加载足够的数据（2023-01-01 到 2026-04-01）
    df = load_single_stock(symbol, "2023-01-01", "2026-04-01")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 加载 {len(df)} 行数据 ({df['date'].min()} 到 {df['date'].max()})")
    
    # 计算DXQR
    df = compute_dxqr(df)
    
    # 参考值
    expected = {
        "2025-01-02": {"qd": 42.81, "sd": 85.45, "zd": 82.83, "jqd": -77.04, "jsd": -20.36, "jzd": 14.70},
        "2026-04-01": {"qd": 60.56, "sd": 62.43, "zd": 63.25, "jqd": 70.69, "jsd": 15.47, "jzd": -4.71},
    }
    
    print(f"\n{'='*70}")
    print("DXQR计算结果验证 (v1.0.5 - 精确匹配通达信源码)")
    print(f"{'='*70}")
    
    for date_str, expected_vals in expected.items():
        target_dt = datetime.strptime(date_str, "%Y-%m-%d")
        
        row = df.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) == 0:
            print(f"\n❌ {date_str}: 没有找到数据")
            continue
        
        row = row[0]
        
        print(f"\n📆 {date_str}:")
        print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
        
        print(f"\n    计算值 vs 期望值:")
        for key in ["qd", "sd", "zd", "jqd", "jsd", "jzd"]:
            computed = row[key]
            expected_val = expected_vals[key]
            diff = computed - expected_val
            status = "✅" if abs(diff) < 0.5 else "❌"
            
            print(f"    {status} {key}: {computed:8.4f} (期望: {expected_val:.2f}, 差: {diff:+.4f})")


if __name__ == "__main__":
    test_dxqr()
