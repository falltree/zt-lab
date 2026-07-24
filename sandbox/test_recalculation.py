"""完全清理状态后重新计算 - 验证计算过程"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from engines.factors.registry.factor_state_manager import get_state_manager
from engines.factors.validated.dxqr.factor import compute_dxqr_stateful, compute_dxqr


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


def clear_all_states():
    """清理所有状态文件"""
    state_dir = Path("/home/falltree/zt-lab/storage/meta/factor_states")
    
    if state_dir.exists():
        for f in state_dir.glob("*.json"):
            f.unlink()
            print(f"🗑️ 删除状态文件: {f.name}")


def test_full_recalculation():
    """完全重新计算，不使用任何缓存"""
    print("="*80)
    print("🔬 完全重新计算测试（清理所有状态后）")
    print("="*80)
    
    # 清理所有状态
    clear_all_states()
    
    symbol = "600036"
    print(f"\n📊 股票: {symbol}")
    
    # 一次性加载完整数据（2023-01-01 到 2026-04-01）
    start_date = "2023-01-01"
    end_date = "2026-04-01"
    
    print(f"\n📥 加载完整数据: {start_date} 到 {end_date}")
    
    df = load_single_stock(symbol, start_date, end_date)
    
    if df is None or len(df) == 0:
        print("❌ 没有找到数据")
        return
    
    print(f"✅ 加载 {len(df)} 行数据")
    
    # 使用无状态方法计算整个时间段
    print("\n🔄 开始计算DXQR（无状态，一次性计算整个时间段）")
    df = compute_dxqr(df)  # 使用无状态版本，一次性计算所有数据
    
    # 提取关键日期的数据
    key_dates = [
        ("2024-06-03", "2024年6月"),
        ("2025-01-02", "2025年1月"),
        ("2026-04-01", "2026年4月"),
    ]
    
    print(f"\n{'='*70}")
    print("📈 一次性完整计算结果")
    print(f"{'='*70}")
    
    for target_date, desc in key_dates:
        target_dt = datetime.strptime(target_date, "%Y-%m-%d")
        
        row = df.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) == 0:
            print(f"\n❌ {desc}: 没有找到数据")
            continue
        
        row = row[0]
        
        print(f"\n📆 {desc} ({target_date}):")
        print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
        print(f"    DXQR: qd={row['qd']:8.4f}  sd={row['sd']:8.4f}  zd={row['zd']:8.4f}")
        print(f"    J系列: jqd={row['jqd']:8.4f}  jsd={row['jsd']:8.4f}  jzd={row['jzd']:8.4f}")
    
    # 现在测试带状态管理的分段计算
    print(f"\n{'='*70}")
    print("📊 带状态管理的分段计算结果")
    print(f"{'='*70}")
    
    # 清理状态
    clear_all_states()
    
    state_mgr = get_state_manager()
    
    # 分段计算
    segments = [
        ("2023-01-01", "2024-06-03", "第一阶段"),
        ("2024-06-04", "2025-01-02", "第二阶段"),
        ("2025-01-03", "2026-04-01", "第三阶段"),
    ]
    
    for seg_start, seg_end, desc in segments:
        print(f"\n🔄 {desc}: {seg_start} 到 {seg_end}")
        
        df_seg = load_single_stock(symbol, seg_start, seg_end)
        
        if df_seg is None:
            continue
        
        df_seg = compute_dxqr_stateful(df_seg, symbol)
    
    # 验证关键日期
    for target_date, desc in key_dates:
        target_dt = datetime.strptime(target_date, "%Y-%m-%d")
        
        # 重新加载数据并计算到目标日期
        preload_start = target_dt - timedelta(days=300)
        df_target = load_single_stock(symbol, preload_start.strftime("%Y-%m-%d"), target_date)
        
        if df_target is None:
            continue
        
        df_target = compute_dxqr(df_target)
        
        row = df_target.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) == 0:
            continue
        
        row = row[0]
        
        print(f"\n📆 {desc} ({target_date}):")
        print(f"    DXQR: qd={row['qd']:8.4f}  sd={row['sd']:8.4f}  zd={row['zd']:8.4f}")


if __name__ == "__main__":
    test_full_recalculation()
