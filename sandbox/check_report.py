"""
数据完整性检查报告 - 说明检查逻辑和流程
"""

print("=" * 80)
print("数据完整性检查 - 检查逻辑和流程说明")
print("=" * 80)

print("""
## 检查程序
路径：sandbox/check_data_integrity.py

## 检查逻辑和流程

### 1. 检查 StateManager 状态
读取 storage/meta/system_state.json 检查：
- raw_daily: None (状态丢失)
- factor_daily: None (状态丢失)
- cs_daily: 2026-05-10 ✓
- datahub: None (状态丢失)

### 2. 检查 raw_daily 存储
遍历 storage/raw/daily/year=*/month=*/*.parquet：
- 读取每个月份分区的 parquet 文件
- 收集所有唯一的 'date' 值
- 统计：2979个交易日，2014-01-28 ~ 2026-05-06

### 3. 检查 factors_daily 存储
遍历 storage/factors/daily/year=*/month=*/*.parquet：
- 读取每个月份分区的 parquet 文件
- 收集所有唯一的 'date' 值
- 统计：2979个交易日，2014-01-28 ~ 2026-05-06

### 4. 检查 cs_daily 存储
遍历 storage/cs/daily/year=*/month=*/*.parquet：
- 读取每个月份分区的 parquet 文件
- 收集所有唯一的 'date' 值
- 统计：2979个交易日，2014-01-28 ~ 2026-05-06

### 5. 对比日期范围
- 检查三者的日期集合是否一致
- 检查缺失的日期
- 特别检查2026年的数据完整性

## 检查结果

### ✓ 状态异常
- raw_daily 状态丢失（应是2026-05-10）
- factor_daily 状态丢失（应是2026-05-10）
- datahub 状态丢失（应是2026-05-10）

### ✓ 数据完整性
- raw_daily: 2979个交易日，2014-01-28 ~ 2026-05-06 ✓
- factors_daily: 2979个交易日，2014-01-28 ~ 2026-05-06 ✓
- cs_daily: 2979个交易日，2014-01-28 ~ 2026-05-06 ✓
- 三者日期完全一致 ✓

### ✓ 2026年数据
- raw_daily: 78个交易日，2026-01-05 ~ 2026-05-06 ✓
- factors_daily: 78个交易日，2026-01-05 ~ 2026-05-06 ✓
- cs_daily: 78个交易日，2026-01-05 ~ 2026-05-06 ✓

## 正常的检查逻辑和流程

### 检查前
- 从 StateManager 获取各模块的 last_update 时间
- 对比 raw_daily 和 factors_daily 的时间差

### 检查中
1. 读取 storage/raw/daily 所有分区，收集所有日期
2. 读取 storage/factors/daily 所有分区，收集所有日期
3. 读取 storage/cs/daily 所有分区，收集所有日期
4. 对比三者的日期集合是否一致
5. 检查每个日期的股票数量是否一致

### 检查后
- 记录检查结果
- 如果发现缺失，提示需要重建

## 结论

数据本身是完整的（2979个交易日，2014-05-06）
只是 StateManager 中的状态丢失了
""")
