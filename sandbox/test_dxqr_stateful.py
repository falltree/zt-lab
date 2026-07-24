"""测试状态感知的DXQR计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from engines.factors.registry.factor_state_manager import get_state_manager
from engines.factors.registry.factor_data_loader import get_data_loader
from engines.factors.validated.dxqr.factor import compute_dxqr_stateful, compute_dxqr

def clear_all_states(symbol):
    """清理所有状态"""
    import shutil
    from pathlib import Path
    
    state_dir = Path("/home/falltree/zt-lab/storage/meta/factor_states")
    
    # 删除该股票的所有状态文件
    for f in state_dir.glob(f"{symbol}_*"):
        f.unlink()
    
    print(f"🗑️ 已清理 {symbol} 的所有状态")

def print_dxqr_row(symbol, date, row):
    """格式化打印DXQR结果"""
    print(f"\n{'='*70}")
    print(f"📊 {symbol} @ {date}")
    print(f"{'='*70}")
    print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
    print(f"    DXQR: qd={row['qd']:.4f}  sd={row['sd']:.4f}  zd={row['zd']:.4f}")
    print(f"    J系列: jqd={row['jqd']:.4f}  jsd={row['jsd']:.4f}  jzd={row['jzd']:.4f}")

def test_continuous_calculation():
    """测试连续计算"""
    stocks = [
        ("600036", "上海"),
        ("000001", "深圳"),
    ]
    
    # 测试日期
    test_dates = [
        (2024, 6, "2024年6月"),
        (2025, 1, "2025年1月"),
        (2026, 4, "2026年4月"),
    ]
    
    for symbol, market in stocks:
        print(f"\n\n{'#'*80}")
        print(f"# 测试股票: {symbol} ({market})")
        print(f"{'#'*80}")
        
        # 清理状态
        clear_all_states(symbol)
        
        data_loader = get_data_loader()
        state_mgr = get_state_manager()
        
        # 依次计算每个月份
        for year, month, desc in test_dates:
            print(f"\n\n{'='*80}")
            print(f"📅 计算 {desc}")
            print(f"{'='*80}")
            
            # 加载数据（带preload）
            start_date = f"{year}-{month:02d}-01"
            df = data_loader.load_with_preload(symbol, start_date, preload_days=300)
            
            # 检查是否有之前的状态
            prev_state = state_mgr.get_latest_state(symbol, "dxqr")
            if prev_state:
                print(f"✅ 发现之前状态: {prev_state.date}")
            else:
                print(f"⚠️ 没有之前状态，将从头计算")
            
            # 计算DXQR（状态感知）
            df = compute_dxqr_stateful(df, symbol)
            
            # 获取目标日期的数据
            target_date = None
            for d in df["date"].to_list():
                if d.year == year and d.month == month:
                    target_date = d
                    break
            
            if target_date is None:
                print(f"❌ 没有找到 {year}-{month:02d} 的数据")
                continue
            
            row = df.filter(pl.col("date") == target_date).to_dicts()[0]
            print_dxqr_row(symbol, target_date, row)
            
            # 显示当前状态
            curr_state = state_mgr.get_latest_state(symbol, "dxqr")
            if curr_state:
                print(f"💾 已保存状态到: {curr_state.date}")

def test_without_preload():
    """对比测试：不带preload的计算"""
    print("\n\n" + "="*80)
    print("⚠️ 对比测试：原始方法（无preload无状态）")
    print("="*80)
    
    stocks = [
        ("600036", "上海"),
        ("000001", "深圳"),
    ]
    
    test_dates = [
        (2024, 6, "2024年6月"),
        (2025, 1, "2025年1月"),
        (2026, 4, "2026年4月"),
    ]
    
    for symbol, market in stocks:
        print(f"\n\n{'#'*80}")
        print(f"# 对比股票: {symbol} ({market})")
        print(f"{'#'*80}")
        
        data_loader = get_data_loader()
        
        for year, month, desc in test_dates:
            print(f"\n{'-'*70}")
            print(f"📅 {desc}")
            print(f"{'-'*70}")
            
            # 只加载当月数据（模拟partition边界问题）
            start_date = f"{year}-{month:02d}-01"
            df = data_loader.load_with_preload(symbol, start_date, preload_days=27)  # 最小preload
            
            # 用原始方法计算
            df = compute_dxqr(df)
            
            # 获取数据
            target_date = None
            for d in df["date"].to_list():
                if d.year == year and d.month == month:
                    target_date = d
                    break
            
            if target_date is None:
                continue
            
            row = df.filter(pl.col("date") == target_date).to_dicts()[0]
            print(f"    DXQR: qd={row['qd']:.4f}  sd={row['sd']:.4f}  zd={row['zd']:.4f}")
            print(f"    J系列: jqd={row['jqd']:.4f}  jsd={row['jsd']:.4f}  jzd={row['jzd']:.4f}")

if __name__ == "__main__":
    print("="*80)
    print("🔬 状态感知DXQR计算测试")
    print("="*80)
    
    # 先测试带状态管理的连续计算
    test_continuous_calculation()
    
    # 再对比无状态管理的方法
    test_without_preload()
