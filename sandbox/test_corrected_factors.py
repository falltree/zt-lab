"""
测试修正后的46因子计算
验证 ZLCC (SUM累计模式) 和其他因子的正确性
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
import numpy as np
from pathlib import Path

from engines.factors_46 import (
    compute_all_factors,
    compute_zlcc,
    compute_ma,
    compute_macd,
    compute_kdj,
    compute_rsi,
    compute_cci,
    compute_dmi,
    FACTOR_LIST
)

def load_test_data():
    """加载测试数据 - 少量股票"""
    raw_path = Path("/home/falltree/zt-lab/storage/raw/daily")

    test_data = []

    for year in [2024]:
        for month in [1, 2]:
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                test_data.append(df)

    if not test_data:
        print("No data found!")
        return None

    combined = pl.concat(test_data, rechunk=True)
    print(f"Total raw data: {len(combined)} rows")

    symbols = combined["symbol"].unique().to_list()
    print(f"Total symbols: {len(symbols)}")

    test_symbols = symbols[:3]
    print(f"Testing with symbols: {test_symbols}")

    filtered = combined.filter(pl.col("symbol").is_in(test_symbols))
    filtered = filtered.sort(["symbol", "datetime" if "datetime" in filtered.columns else "date"])

    return filtered


def test_zlcc_accumulation():
    """测试 ZLCC 的累计行为是否符合通达信"""
    print("\n" + "=" * 60)
    print("TEST: ZLCC Accumulation Behavior")
    print("=" * 60)

    df = load_test_data()
    if df is None:
        return

    id_col = "symbol"
    time_col = "datetime" if "datetime" in df.columns else "date"

    result = compute_zlcc(df)

    print(f"\nColumns in result: {result.columns}")

    for symbol in result[id_col].unique().to_list():
        symbol_data = result.filter(pl.col(id_col) == symbol).sort(time_col)

        print(f"\n--- {symbol} ---")
        print(f"Total rows: {len(symbol_data)}")

        print("\nAll rows (zl1 should accumulate, then become fixed window at 22 days):")
        for row in symbol_data.iter_rows(named=True):
            date_val = row.get(time_col)
            zl1_val = row.get("zl1")
            zl2_val = row.get("zl2")
            zl12_val = row.get("zl12")

            zl1_str = f"{zl1_val:.4f}" if zl1_val is not None and not (isinstance(zl1_val, float) and np.isnan(zl1_val)) else "NaN"
            zl2_str = f"{zl2_val:.4f}" if zl2_val is not None and not (isinstance(zl2_val, float) and np.isnan(zl2_val)) else "NaN"
            zl12_str = f"{zl12_val:.4f}" if zl12_val is not None and not (isinstance(zl12_val, float) and np.isnan(zl12_val)) else "NaN"

            print(f"  {date_val}: zl1={zl1_str}, zl2={zl2_str}, zl12={zl12_str}")


def test_dt_calculation():
    """详细测试 DT 计算"""
    print("\n" + "=" * 60)
    print("TEST: DT Calculation Details")
    print("=" * 60)

    df = load_test_data()
    if df is None:
        return

    id_col = "symbol"
    time_col = "datetime" if "datetime" in df.columns else "date"

    for symbol in df[id_col].unique().to_list()[:1]:
        symbol_data = df.filter(pl.col(id_col) == symbol).sort(time_col).head(10)

        print(f"\n--- {symbol} OHLCV Data (first 10 rows) ---")

        for row in symbol_data.iter_rows(named=True):
            date = row.get(time_col)
            open_val = row.get("open")
            high_val = row.get("high")
            low_val = row.get("low")
            close_val = row.get("close")
            amount_val = row.get("amount")
            volume_val = row.get("volume")

            print(f"  {date}: O={open_val:.2f}, H={high_val:.2f}, L={low_val:.2f}, C={close_val:.2f}, V={volume_val:.0f}, AMT={amount_val:.0f}")

        print("\n--- DT Calculation ---")
        print("Formula:")
        print("  JJ = (HIGH + LOW + CLOSE) / 3")
        print("  IF(HIGH==LOW, SPREAD=4, SPREAD=HIGH-LOW)")
        print("  QJ0 = AMOUNT / SPREAD")
        print("  BUY1 = QJ0 * (MIN(OPEN,CLOSE) - LOW)")
        print("  BUY2 = QJ0 * (JJ - MIN(CLOSE,OPEN))")
        print("  SELL1 = QJ0 * (MAX(CLOSE,OPEN) - JJ)")
        print("  SELL2 = QJ0 * (HIGH - MAX(OPEN,CLOSE))")
        print("  DT = ((BUY1+BUY2)-(SELL1+SELL2)) / 10000")

        print("\nManual calculation for first 3 rows:")
        for i, row in enumerate(symbol_data.iter_rows(named=True)):
            high = row.get("high")
            low = row.get("low")
            close = row.get("close")
            open_val = row.get("open")
            amount = row.get("amount")

            jj = (high + low + close) / 3
            spread = 4.0 if high == low else high - low
            qj0 = amount / spread
            min_oc = min(open_val, close)
            max_oc = max(open_val, close)
            buy1 = qj0 * (min_oc - low)
            buy2 = qj0 * (jj - min_oc)
            sell1 = qj0 * (max_oc - jj)
            sell2 = qj0 * (high - max_oc)
            dt = ((buy1 + buy2) - (sell1 + sell2)) / 10000

            print(f"  Row {i+1}: JJ={jj:.4f}, SPREAD={spread:.2f}, QJ0={qj0:.4f}, DT={dt:.4f}")


def test_all_factors():
    """测试所有46个因子"""
    print("\n" + "=" * 60)
    print("TEST: All 46 Factors")
    print("=" * 60)

    df = load_test_data()
    if df is None:
        return

    print("\nComputing all factors...")
    result = compute_all_factors(df)

    id_col = "symbol"
    time_col = "datetime" if "datetime" in df.columns else "date"

    print(f"\nResult columns: {result.columns}")

    factor_cols = [c for c in result.columns if c not in [id_col, time_col, 'open', 'high', 'low', 'close', 'volume', 'amount']]
    print(f"\nFactor count: {len(factor_cols)}")
    print(f"FACTOR_LIST count: {len(FACTOR_LIST)}")

    for symbol in result[id_col].unique().to_list():
        symbol_data = result.filter(pl.col(id_col) == symbol).sort(time_col)

        print(f"\n{'='*60}")
        print(f"SYMBOL: {symbol}")
        print(f"{'='*60}")
        print(f"Total rows: {len(symbol_data)}")

        last_row = symbol_data.tail(1)

        print("\nLatest row - OHLCV:")
        for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
            val = last_row[col][0]
            print(f"  {col}: {val}")

        print("\nLatest row - ZL series:")
        for col in ['zl1', 'zl2', 'zl3', 'zl6', 'zl12']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - DXQR series:")
        for col in ['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - Bollinger:")
        for col in ['mb', 'ub', 'lb', 'bb', 'band_width']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - MA:")
        for col in ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - VOL:")
        for col in ['vol', 'mavol5', 'mavol35']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - MACD:")
        for col in ['dif', 'dea', 'macd']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - Momentum & Others:")
        for col in ['mtm', 'mtmma', 'cci']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - DMI:")
        for col in ['pdi', 'mdi', 'adx']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - BRAR/CR/VR/PSY/ADTM:")
        for col in ['br', 'ar', 'cr', 'vr', 'psy', 'adtm']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - KDJ:")
        for col in ['k', 'd', 'j']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")

        print("\nLatest row - RSI:")
        for col in ['rsi1', 'rsi2', 'rsi3']:
            if col in last_row.columns:
                val = last_row[col][0]
                val_str = f"{val:.4f}" if val is not None and not np.isnan(val) else "NaN"
                print(f"  {col}: {val_str}")


if __name__ == "__main__":
    test_zlcc_accumulation()
    test_dt_calculation()
    test_all_factors()

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
