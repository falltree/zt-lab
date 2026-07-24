"""修复版 - 状态感知的DXQR计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from datetime import datetime, timedelta
from pathlib import Path
from engines.factors.registry.factor_state_manager import get_state_manager
from engines.factors.validated.dxqr.factor import compute_dxqr_stateful, compute_dxqr


def load_single_stock(symbol, start_date, end_date):
    """加载单股票数据（修复版）"""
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
                # 过滤日期范围
                df = df.filter(
                    (pl.col("date") >= start_dt) & 
                    (pl.col("date") <= end_dt)
                )
                
                if len(df) > 0:
                    all_dfs.append(df)
        
        # 移到下一个月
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


def clear_all_states(symbol):
    """清理所有状态"""
    state_dir = Path("/home/falltree/zt-lab/storage/meta/factor_states")
    
    for f in state_dir.glob(f"{symbol}_*"):
        f.unlink()


def test_with_preload():
    """测试带preload和状态管理的连续计算"""
    print("="*80)
    print("🔬 带状态管理的DXQR连续计算测试")
    print("="*80)
    
    stocks = [
        ("600036", "上海"),
        ("000001", "深圳"),
    ]
    
    test_dates = [
        ("2024-06-03", "2024年6月"),
        ("2025-01-02", "2025年1月"),
        ("2026-04-01", "2026年4月"),
    ]
    
    for symbol, market in stocks:
        print(f"\n\n{'#'*80}")
        print(f"# 📊 测试股票: {symbol} ({market})")
        print(f"# 使用300天preload + 状态管理")
        print(f"{'#'*80}")
        
        clear_all_states(symbol)
        state_mgr = get_state_manager()
        
        for target_date, desc in test_dates:
            target_dt = datetime.strptime(target_date, "%Y-%m-%d")
            
            print(f"\n{'='*70}")
            print(f"📅 计算 {desc} ({target_date})")
            print(f"{'='*70}")
            
            # preload 300天
            preload_start = target_dt - timedelta(days=300)
            start_date = preload_start.strftime("%Y-%m-%d")
            end_date = target_date
            
            print(f"📊 加载数据: {start_date} 到 {end_date}")
            
            df = load_single_stock(symbol, start_date, end_date)
            
            if df is None or len(df) == 0:
                print(f"❌ 没有找到数据")
                continue
            
            print(f"✅ 实际加载 {len(df)} 行 ({df['date'].min()} 到 {df['date'].max()})")
            
            # 检查状态
            prev_state = state_mgr.get_latest_state(symbol, "dxqr")
            if prev_state:
                print(f"✅ 恢复之前状态: {prev_state.date}")
            else:
                print(f"🆕 初始化新状态")
            
            # 计算DXQR
            df = compute_dxqr_stateful(df, symbol)
            
            # 获取目标日期数据
            row = df.filter(pl.col("date") == target_dt).to_dicts()
            
            if len(row) == 0:
                print(f"❌ 没有找到 {target_date} 的数据")
                continue
            
            row = row[0]
            
            print(f"\n📆 基础数据: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
            print(f"    DXQR: qd={row['qd']:8.4f}  sd={row['sd']:8.4f}  zd={row['zd']:8.4f}")
            print(f"    J系列: jqd={row['jqd']:8.4f}  jsd={row['jsd']:8.4f}  jzd={row['jzd']:8.4f}")
            
            # 显示状态
            curr_state = state_mgr.get_latest_state(symbol, "dxqr")
            if curr_state:
                print(f"💾 状态已保存: {curr_state.date}")


def test_without_preload():
    """对比测试：无preload无状态"""
    print("\n\n" + "="*80)
    print("⚠️ 对比测试：无preload无状态（原始方法）")
    print("="*80)
    
    stocks = [
        ("600036", "上海"),
        ("000001", "深圳"),
    ]
    
    test_dates = [
        ("2024-06-03", "2024年6月"),
        ("2025-01-02", "2025年1月"),
        ("2026-04-01", "2026年4月"),
    ]
    
    for symbol, market in stocks:
        print(f"\n\n{'#'*80}")
        print(f"# ⚠️ 对比股票: {symbol} ({market})")
        print(f"# 无preload无状态")
        print(f"{'#'*80}")
        
        for target_date, desc in test_dates:
            target_dt = datetime.strptime(target_date, "%Y-%m-%d")
            
            print(f"\n{'-'*70}")
            print(f"📅 {desc} ({target_date})")
            print(f"{'-'*70}")
            
            # 只加载目标日期（无preload）
            start_date = target_date
            end_date = target_date
            
            print(f"📊 加载数据: {start_date} 到 {end_date}")
            
            df = load_single_stock(symbol, start_date, end_date)
            
            if df is None or len(df) == 0:
                print(f"❌ 没有找到数据")
                continue
            
            print(f"✅ 实际加载 {len(df)} 行 ({df['date'].min()} 到 {df['date'].max()})")
            
            # 用原始方法计算
            df = compute_dxqr(df)
            
            # 获取数据
            row = df.filter(pl.col("date") == target_dt).to_dicts()
            
            if len(row) == 0:
                continue
            
            row = row[0]
            
            print(f"📆 基础数据: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
            print(f"    DXQR: qd={row['qd']:8.4f}  sd={row['sd']:8.4f}  zd={row['zd']:8.4f}")
            print(f"    J系列: jqd={row['jqd']:8.4f}  jsd={row['jsd']:8.4f}  jzd={row['jzd']:8.4f}")


if __name__ == "__main__":
    test_with_preload()
    test_without_preload()
    
    print("\n" + "="*80)
    print("✅ 测试完成")
    print("="*80)
