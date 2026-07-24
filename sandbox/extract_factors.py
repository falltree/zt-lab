
"""
从日线因子缓存提取股票数据
显示上海和深圳股票在指定日期的全部46个因子
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl


def load_factor_cache():
    """加载日线因子缓存"""
    factor_path = PathGuard.get_factor_path("daily")
    print(f"因子缓存路径: {factor_path}")
    
    # 加载所有分区
    df = pl.scan_parquet(factor_path / "**/*.parquet").collect()
    print(f"总记录数: {len(df):,}")
    print(f"列数: {len(df.columns)}")
    
    return df


def get_trading_dates(df):
    """找到2025年1月和2026年1月的第一个交易日"""
    if "date" not in df.columns:
        if "datetime" in df.columns:
            df = df.with_columns(pl.col("datetime").dt.date().alias("date"))
        else:
            print("错误: 找不到日期列")
            return None, None
    
    # 筛选2025年1月
    df_2025 = df.filter(
        (pl.col("date").dt.year() == 2025) &
        (pl.col("date").dt.month() == 1)
    )
    if len(df_2025) == 0:
        print("2025年1月无数据")
        return None, None
    
    first_date_2025 = df_2025["date"].min()
    print(f"2025年1月第一个交易日: {first_date_2025}")
    
    # 筛选2026年1月
    df_2026 = df.filter(
        (pl.col("date").dt.year() == 2026) &
        (pl.col("date").dt.month() == 1)
    )
    if len(df_2026) == 0:
        print("2026年1月无数据")
        return None, None
    
    first_date_2026 = df_2026["date"].min()
    print(f"2026年1月第一个交易日: {first_date_2026}")
    
    return first_date_2025, first_date_2026


def select_stocks(df):
    """选择一个上海股票和一个深圳股票"""
    # 筛选有数据的股票
    stocks_with_data = df.select(pl.col("symbol")).unique().sort("symbol")["symbol"].to_list()
    
    # 找上海股票（6开头）
    sh_stock = None
    for stock in stocks_with_data:
        if stock.startswith("6"):
            sh_stock = stock
            break
    
    # 找深圳股票（0或3开头）
    sz_stock = None
    for stock in stocks_with_data:
        if stock.startswith(("0", "3")):
            sz_stock = stock
            break
    
    print(f"上海股票: {sh_stock}")
    print(f"深圳股票: {sz_stock}")
    
    return sh_stock, sz_stock


def display_factors(df, stock, date, title):
    """显示指定股票在指定日期的全部因子"""
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"股票代码: {stock}")
    print(f"日期: {date}")
    print('='*80)
    
    # 筛选数据
    if "datetime" in df.columns:
        df_stock = df.filter(
            (pl.col("symbol") == stock) &
            (pl.col("datetime").dt.date() == date)
        )
    else:
        df_stock = df.filter(
            (pl.col("symbol") == stock) &
            (pl.col("date") == date)
        )
    
    if len(df_stock) == 0:
        print("无数据")
        return
    
    # 显示全部因子
    print(f"总列数: {len(df_stock.columns)}")
    
    # 显示所有列名
    print(f"\n全部列名:")
    for i, col in enumerate(sorted(df_stock.columns), 1):
        print(f"{i:2d}. {col}")
    
    # 显示数据
    print(f"\n因子数据:")
    
    # 获取一行数据
    row = df_stock.head(1).to_dict(as_series=False)
    
    # 按列显示
    for col in sorted(row.keys()):
        value = row[col][0]
        print(f"  {col:30s} = {value}")


def main():
    print("="*80)
    print("从日线因子缓存提取股票因子数据")
    print("="*80)
    
    # 1. 加载因子缓存
    df = load_factor_cache()
    
    # 2. 找到交易日
    first_date_2025, first_date_2026 = get_trading_dates(df)
    if not first_date_2025 or not first_date_2026:
        return
    
    # 3. 选择股票
    sh_stock, sz_stock = select_stocks(df)
    if not sh_stock or not sz_stock:
        return
    
    # 4. 显示因子数据
    display_factors(df, sh_stock, first_date_2025, "上海股票 - 2025年1月第一个交易日")
    display_factors(df, sh_stock, first_date_2026, "上海股票 - 2026年1月第一个交易日")
    display_factors(df, sz_stock, first_date_2025, "深圳股票 - 2025年1月第一个交易日")
    display_factors(df, sz_stock, first_date_2026, "深圳股票 - 2026年1月第一个交易日")


if __name__ == "__main__":
    main()

