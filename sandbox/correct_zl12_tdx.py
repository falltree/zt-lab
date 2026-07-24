#!/usr/bin/env python3
"""
真正正确的通达兼容ZL12实现
"""

import polars as pl
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def calculate_correct_zl12():
    """真正正确的通达信兼容ZL12实现"""
    print("🔧 实现真正正确的通达信兼容ZL12...")
    
    # 读取600000数据
    daily_path = PathGuard.get_raw_path("daily")
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == "600000")
        .filter(pl.col("date") >= pl.lit("2024-01-01").cast(pl.Date))
        .filter(pl.col("date") <= pl.lit("2025-01-02").cast(pl.Date))
        .collect()
    )
    df = df.sort("date")
    
    print(f"读取了 {len(df)} 天数据，从 {df['date'][0]} 到 {df['date'][-1]}")
    
    # 按照通达信标准计算DT
    print("\n🔢 计算DT（通达信标准）:")
    
    # 严格按照通达信公式 - 分步计算
    df_correct = df.with_columns([
        # JJ = (HIGH + LOW + CLOSE) / 3
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("jj"),
        
        # spread = IF(HIGH=LOW, 4, HIGH-LOW)
        pl.when(pl.col("high") == pl.col("low"))
        .then(4.0)
        .otherwise(pl.col("high") - pl.col("low"))
        .alias("spread"),
        
        # QJ0 = AMOUNT / spread  
        (pl.col("amount") / pl.when(pl.col("high") == pl.col("low")).then(4.0).otherwise(pl.col("high") - pl.col("low"))).alias("qj0"),
        
        # MIN_OC = MIN(OPEN, CLOSE) - 行内min
        pl.min_horizontal([pl.col("open"), pl.col("close")]).alias("min_oc"),
        
        # MAX_OC = MAX(OPEN, CLOSE) - 行内max  
        pl.max_horizontal([pl.col("open"), pl.col("close")]).alias("max_oc"),
    ])
    
    df_correct = df_correct.with_columns([
        # 买1 = QJ0 * (MIN_OC - LOW)
        (pl.col("qj0") * (pl.col("min_oc") - pl.col("low"))).alias("buy1"),
        
        # 买2 = QJ0 * (JJ - MIN_OC)
        (pl.col("qj0") * (pl.col("jj") - pl.col("min_oc"))).alias("buy2"),
        
        # 卖1 = QJ0 * (MAX_OC - JJ)
        (pl.col("qj0") * (pl.col("max_oc") - pl.col("jj"))).alias("sell1"),
        
        # 卖2 = QJ0 * (HIGH - MAX_OC)
        (pl.col("qj0") * (pl.col("high") - pl.col("max_oc"))).alias("sell2"),
        
        # DT = ((买1+买2)-(卖1+卖2))/10000.0
        (((pl.col("buy1") + pl.col("buy2")) - (pl.col("sell1") + pl.col("sell2"))) / 10000.0).alias("dt"),
    ])
    
    # 通达信兼容SUM - 关键：min_periods=1
    df_correct = df_correct.with_columns([
        # ZL12 = SUM(DT,250) - 通达信兼容版本
        pl.col("dt").rolling_sum(window_size=250, min_periods=1).alias("zl12_tdx_compatible"),
        
        # 旧版本（用于对比）
        pl.col("dt").rolling_sum(window_size=250, min_periods=250).alias("zl12_old_version"),
    ])
    
    print(f"\n📊 ZL12计算结果对比 (最后几天):")
    
    # 显示最后几天的结果
    for i in range(max(0, len(df_correct)-5), len(df_correct)):
        row = df_correct.row(i)
        date = row[0]
        
        dt = row[df_correct.columns.index("dt")]
        zl12_new = row[df_correct.columns.index("zl12_tdx_compatible")]
        zl12_old = row[df_correct.columns.index("zl12_old_version")]
        
        print(f"{date}: DT={dt:8.1f}, ZL12(通达兼容)={zl12_new:10.1f}, ZL12(旧版)={zl12_old:10.1f}")
    
    # 查看第一个有非空值的日期
    first_valid_zl12 = df_correct.filter(
        pl.col("zl12_tdx_compatible").is_not_null()
    ).select("date", "zl12_tdx_compatible").row(0)
    
    first_valid_old = df_correct.filter(
        pl.col("zl12_old_version").is_not_null()
    ).select("date", "zl12_old_version").row(0)
    
    print(f"\n🎯 关键差异:")
    print(f"通达兼容SUM第一个有效值: {first_valid_zl12[0]} = {first_valid_zl12[1]:.1f}")
    print(f"旧版本SUM第一个有效值: {first_valid_old[0]} = {first_valid_old[1]:.1f}")
    print(f"通达兼容从第1天就开始累计，老版本需要250天才开始")
    
    # 与期望值对比
    last_date = "2025-01-02"
    last_row = df_correct.filter(pl.col("date") == pl.lit(last_date).cast(pl.Date))
    
    if len(last_row) > 0:
        last_dt = last_row.select("dt").item()
        last_zl12 = last_row.select("zl12_tdx_compatible").item()
        
        print(f"\n📅 {last_date} 最终结果:")
        print(f"DT: {last_dt:.1f}")
        print(f"ZL12 (通达兼容): {last_zl12:.1f}")
        print(f"期望ZL12: 191249.88")
        print(f"差距: {last_zl12 - 191249.88:.1f}")
        print(f"误差百分比: {(last_zl12 / 191249.88 - 1) * 100:.2f}%")
    
    return df_correct

if __name__ == "__main__":
    result = calculate_correct_zl12()