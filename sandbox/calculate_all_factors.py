"""
计算单个股票的46个因子并显示
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
from engines.factor.factor_debug_engine import FactorDebugEngine


def calculate_all_factors():
    """计算并显示所有因子"""
    fd = FactorDebugEngine()

    symbol = "600519"

    print("=" * 80)
    print(f"计算股票 {symbol} 的全部46个因子")
    print("=" * 80)

    all_factors = ["rsi", "macd", "kdj", "dmi", "cci", "zlcc", "bollinger", "ma", "vol", "mtm", "brar", "cr", "vr", "psy", "adtm", "dxqr"]

    df = fd.load_single_stock(symbol, "2023-01-01", "2024-01-31")
    df = fd.run(symbol, all_factors, "2023-01-01", "2024-01-31")

    last_row = df.tail(1)

    print(f"\n股票: {symbol}")
    print(f"日期: {last_row['date'][0]}")
    print(f"OHLCV: 开={last_row['open'][0]:.2f}, 高={last_row['high'][0]:.2f}, 低={last_row['low'][0]:.2f}, 收={last_row['close'][0]:.2f}, 量={last_row['volume'][0]:,}")

    print("\n" + "=" * 80)
    print("46个因子计算结果")
    print("=" * 80)

    factor_names = {
        'rsi': ['rsi1', 'rsi2', 'rsi3'],
        'macd': ['dif', 'dea', 'macd'],
        'kdj': ['k', 'd', 'j'],
        'dmi': ['pdi', 'mdi', 'adx'],
        'cci': ['cci'],
        'zlcc': ['zl1', 'zl2', 'zl3', 'zl6', 'zl12'],
        'bollinger': ['mb', 'ub', 'lb', 'bb', 'band_width'],
        'ma': ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135'],
        'vol': ['vol', 'mavol5', 'mavol35'],
        'mtm': ['mtm', 'mtmma'],
        'brar': ['br', 'ar'],
        'cr': ['cr'],
        'vr': ['vr'],
        'psy': ['psy'],
        'adtm': ['adtm'],
        'dxqr': ['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd'],
    }

    print(f"\n{'因子类别':<15} {'因子名称':<15} {'数值':<20}")
    print("-" * 50)

    for factor, cols in factor_names.items():
        for col in cols:
            if col in last_row.columns:
                val = last_row[col][0]
                if val is not None and not (isinstance(val, float) and (val != val)):  # NaN check
                    if abs(val) > 1e6:
                        val_str = f"{val:.2e}"
                    else:
                        val_str = f"{val:.4f}"
                    print(f"{factor:<15} {col:<15} {val_str:<20}")

    print("\n" + "=" * 80)
    print("中间计算过程 (ZLCC示例)")
    print("=" * 80)

    zlcc_cols = ['date', 'close', 'amount', 'jj', 'spread', 'qj0', 'min_oc', 'max_oc', 'buy1', 'buy2', 'sell1', 'sell2', 'dt', 'zl1', 'zl12']
    available_cols = [c for c in zlcc_cols if c in df.columns]

    print("\n前5行 ZLCC 计算过程:")
    print(df.select(available_cols).head(5))

    print("\n最后5行 ZLCC 计算过程:")
    print(df.select(available_cols).tail(5))

    print("\n" + "=" * 80)
    print("全部46个因子列表")
    print("=" * 80)

    all_factor_names = []
    for cols in factor_names.values():
        all_factor_names.extend(cols)

    print(f"\n总因子数: {len(all_factor_names)}")
    print("\n因子列表:")
    for i, name in enumerate(all_factor_names, 1):
        print(f"  {i:2d}. {name}")


if __name__ == "__main__":
    calculate_all_factors()
