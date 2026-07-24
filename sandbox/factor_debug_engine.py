"""
独立的factor_debug_engine - 直接调用已修复的引擎函数！

核心原则：
- ✅ 只计算单只股票
- ✅ 使用已修复的引擎函数
- ✅ 显示完整46个因子！
"""

import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def run_debug(symbol: str, target_dates: List[str] = None):
    """
    单只股票调试入口
    """
    print("=" * 100)
    print(f"FACTOR DEBUG ENGINE: {symbol}")
    print("=" * 100)
    
    if target_dates is None:
        target_dates = ["2025-01-02", "2026-01-05"]
    
    print(f"\n[1/3] 加载单只股票数据...")
    raw_path = PathGuard.get_raw_path("daily")
    df = (
        pl.scan_parquet(raw_path / "**/*.parquet")
        .filter(pl.col("symbol") == symbol)
        .collect()
    )
    df = df.sort(["symbol", "date"])
    print(f"加载完成！共 {len(df)} 条记录")
    
    print(f"\n[2/3] 计算全部46个因子...")
    df_factors = compute_all_factors(df, "daily")
    print(f"计算完成！")
    
    print(f"\n[3/3] 显示目标日期的因子值...")
    time_col = "datetime" if "datetime" in df_factors.columns else "date"
    
    for target_date_str in target_dates:
        target_date = pl.lit(target_date_str).str.strptime(pl.Date, "%Y-%m-%d")
        df_target = df_factors.filter(pl.col(time_col) == target_date)
        
        if len(df_target) == 0:
            print(f"\n{target_date_str}: 无数据")
            continue
        
        row = df_target.to_dicts()[0]
        
        print(f"\n" + "=" * 100)
        print(f"{symbol} @ {target_date_str}")
        print(f"=" * 100)
        
        print(f"\n价格信息:")
        print(f"  Close: {row['close']:.4f}")
        
        print(f"\n完整46个因子值:")
        all_46_factors = [
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'mb', 'ub', 'lb', 'bb', 'band_width',
            'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
            'vol', 'mavol5', 'mavol35',
            'dif', 'dea', 'macd',
            'mtm', 'mtmma',
            'cci',
            'pdi', 'mdi', 'adx',
            'br', 'ar', 'cr', 'vr', 'psy', 'adtm',
            'k', 'd', 'j',
            'rsi1', 'rsi2', 'rsi3',
            'boll_up', 'boll_mid', 'boll_down',
        ]
        
        for factor in all_46_factors:
            val = row.get(factor)
            if val is not None:
                if isinstance(val, float) and val != val:  # isNaN
                    print(f"  {factor:12s}: {'—':20s}")
                else:
                    try:
                        print(f"  {factor:12s}: {val:20.4f}")
                    except:
                        print(f"  {factor:12s}: {val:20s}")
            else:
                print(f"  {factor:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("FACTOR DEBUG FINISHED!")
    print("=" * 100)


if __name__ == "__main__":
    run_debug("600000", ["2025-01-02"])
