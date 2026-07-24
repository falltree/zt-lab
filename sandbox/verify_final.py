"""最终验证脚本：绝对不修改引擎，只计算和显示600000的46个因子"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_all_factors


def main():
    print("=" * 100)
    print("最终验证：计算600000的46个因子（不修改引擎）")
    print("=" * 100)
    
    # Step 1: 加载600000的原始日线数据
    print("\n加载600000原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df_raw = lf.filter(pl.col("symbol") == "600000").collect()
    df_raw = df_raw.sort(["symbol", "date"])
    
    print(f"原始数据加载完成：{len(df_raw)}条")
    print(f"日期范围：{df_raw['date'].min()} ~ {df_raw['date'].max()}")
    
    # Step 2: 计算全部46个因子
    print("\n计算全部46个因子...")
    df_factors = compute_all_factors(df_raw, "daily")
    print(f"因子计算完成！")
    
    # Step 3: 检查列数
    print(f"\n最终数据列数：{len(df_factors.columns)}")
    print(f"所有列：")
    for col in sorted(df_factors.columns):
        print(f"  {col}")
    
    # Step 4: 找一个日期显示所有因子值（数据最多的那天）
    # 找最后一个有最多非空值的日期
    last_row = df_factors.tail(1).to_dicts()[0]
    target_date = last_row['date']
    print(f"\n目标日期：{target_date}")
    
    # 筛选目标日期
    df_target = df_factors.filter(pl.col("date") == target_date)
    row = df_target.to_dicts()[0]
    
    print(f"\n" + "=" * 100)
    print(f"600000 @ {target_date}")
    print("=" * 100)
    
    # 显示价格信息
    print(f"\n【价格信息】")
    print(f"  Open:  {row['open']:.4f}")
    print(f"  High:  {row['high']:.4f}")
    print(f"  Low:   {row['low']:.4f}")
    print(f"  Close: {row['close']:.4f}")
    
    # 按类型分组显示所有因子
    factor_categories = {
        "主力筹码": ["zl1", "zl2", "zl3", "zl6", "zl12"],
        "强弱指标": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
        "布林带": ["ub", "mb", "lb", "bb", "band_width", "boll_up", "boll_mid", "boll_down"],
        "均线": ["ma5", "ma10", "ma20", "ma30", "ma60", "ma135"],
        "成交量": ["vol", "mavol5", "mavol35"],
        "MACD": ["dif", "dea", "macd"],
        "动量": ["mtm", "mtmma"],
        "CCI": ["cci"],
        "DMI": ["pdi", "mdi", "adx"],
        "BRAR": ["br", "ar"],
        "CR": ["cr"],
        "VR": ["vr"],
        "PSY": ["psy"],
        "ADTM": ["adtm"],
        "KDJ": ["k", "d", "j"],
        "RSI": ["rsi1", "rsi2", "rsi3"],
    }
    
    # 收集所有因子列
    all_factor_cols = set()
    for cols in factor_categories.values():
        all_factor_cols.update(cols)
    
    print(f"\n【全部46个因子值】")
    for category, cols in factor_categories.items():
        print(f"\n{category}：")
        for col in cols:
            if col in df_factors.columns:
                val = row[col]
                if val is not None and not (isinstance(val, float) and pl.is_nan(val)):
                    print(f"  {col:12s}: {val:20.4f}")
                else:
                    print(f"  {col:12s}: {'—':20s}")
    
    # 显示剩余因子（可能有遗漏）
    remaining_factors = []
    for col in df_factors.columns:
        if col not in ['symbol', 'date', 'year', 'month', 
                      'open', 'high', 'low', 'close', 'volume', 'amount'] and \
           col not in all_factor_cols:
            remaining_factors.append(col)
    
    if remaining_factors:
        print(f"\n其他因子：")
        for col in sorted(remaining_factors):
            val = row[col]
            if val is not None and not (isinstance(val, float) and pl.is_nan(val)):
                print(f"  {col:12s}: {val:20.4f}")
            else:
                print(f"  {col:12s}: {'—':20s}")
    
    print("\n" + "=" * 100)
    print("验证完成！未修改因子引擎！")
    print("=" * 100)


if __name__ == "__main__":
    main()
