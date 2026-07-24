"""
检查 AMOUNT 单位
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
import numpy as np
from pathlib import Path

def check_amount_unit():
    """检查 AMOUNT 的单位"""
    raw_path = Path("/home/falltree/zt-lab/storage/raw/daily")
    data_file = raw_path / "year=2024" / "month=01" / "data.parquet"

    df = pl.read_parquet(data_file)

    # 取一只股票的前几行
    symbol = df["symbol"].unique()[0]
    stock = df.filter(pl.col("symbol") == symbol).head(5)

    print(f"Stock: {symbol}")
    print(f"Columns: {df.columns}")
    print()

    for row in stock.iter_rows(named=True):
        date = row.get("date")
        open_val = row.get("open")
        high_val = row.get("high")
        low_val = row.get("low")
        close_val = row.get("close")
        volume_val = row.get("volume")
        amount_val = row.get("amount")

        # 验证成交额 = 成交量 * 平均价格
        avg_price = (open_val + high_val + low_val + close_val) / 4
        calculated_amount = volume_val * avg_price

        print(f"Date: {date}")
        print(f"  O={open_val:.2f}, H={high_val:.2f}, L={low_val:.2f}, C={close_val:.2f}")
        print(f"  V={volume_val:,}, AMOUNT={amount_val:,}")
        print(f"  Avg Price: {avg_price:.4f}")
        print(f"  V * AvgPrice = {calculated_amount:,.0f}")
        print(f"  AMOUNT / (V * AvgPrice) = {amount_val / calculated_amount:.6f}" if calculated_amount > 0 else "  N/A")
        print()


if __name__ == "__main__":
    check_amount_unit()
