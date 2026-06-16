# AI 强制规则

## 核心规则（绝对禁止）

### 0. 未经用户确认：
- 禁止直接修改AGENTS.md
- 禁止生成agents.md等不同名字同样性质的文件

### 1. 禁止在根目录创建临时文件
- 所有临时文件必须放在 `sandbox/` 目录下
- 所有debug文件必须放在 `sandbox/debug/` 目录下
- 所有实验代码必须放在 `sandbox/experiments/` 目录下
- 根目录只允许：datahub.py, trainhub.py, agents.md, requirements.txt, README.md

### 2. 禁止直接 `open()`
- 所有文件读写必须通过 `core.path_guard.PathGuard`
- 使用 `PathGuard.write_parquet()`、`PathGuard.read_parquet()` 等
- 禁止使用内置 `open()` 函数读写文件
- 程序修改必须遵循git版本控制，确保能够回滚善意版本

### 3. 禁止直接 `mkdir()`
- 所有目录创建必须通过 `PathGuard.ensure_dir()`
- 禁止使用 `os.makedirs()` 或 `Path.mkdir()`

### 4. 所有路径必须通过 PathGuard
```python
# 正确
from core.path_guard import PathGuard
path = PathGuard.get_raw_path("daily")
output_path = PathGuard.get_predictions_path("latest", "top20.parquet")

# 错误
import os
path = os.path.join("storage", "raw", "daily")
```

### 5. 通达信源数据 
- 转化数据时，成交量统一单位转换为 手，1手=100股，成交金额统一转换为万元
- 日线：       /home/falltree/tdxraw/daily    ---> GBK编码的txt 日线前复权文件
  日线文件示例： SH#688160.txt，文件名含义SH=上海交易所，688160等于股票代码
  示例文件内容：
  第一行股票代码、名称、数据周期，复权信息： 
            688160 步科股份 日线 前复权    

  第二行是表头信息：   
           日期      开盘      最高      最低      收盘      成交量     成交额

  第三行是历史数据  
  2020/11/12    53.65   60.80   52.11   55.15   14238898    829311744.00

- 5分钟数据：  /home/falltree/tdxraw/5min    ---> GBK编码的txt前复权文件，供给生成60min parquet时转换使用
  5分钟文件示例：BJ#920012.txt   文件名含义BJ=北京交易所，920012等于股票代码
  示例文件内容：
  第一行股票代码、名称、数据周期，复权信息： 
  920012 创达新材 5分钟线 前复权

  第二行是表头信息： 
      日期        时间      开盘      最高      最低      收盘      成交量     成交额

  第三行是历史数据：
  2026/04/13  0935    43.06   45.48   42.50   44.00   3156700 138429760.00
  2026/04/13  0940    43.96   44.00   42.00   42.98   779100  33529462.00
  2026/04/13  0945    42.99   43.23   42.65   43.23   637100  27425072.00


## 模块开发规则

### 5. 所有正式模块必须注册
- 在 `core.registry.Registry` 中注册
- 注册信息包括：name, version, description, callback
- 禁止临时脚本绕过正式流程

### 6. 禁止 pandas
- 所有数据处理使用 polars
- 统一导入：`import polars as pl`
- 禁止 `import pandas as pd`
- ❌ `pd.read_csv()` pandas 操作

### 7. 禁止串行计算
- 优先使用向量化操作
- 使用并行处理（multiprocessing）

### 8. 默认 Polars
- 所有表格数据使用 polars DataFrame
- ✅ `pl.read_parquet()` polars 必须使用polars操作
- 使用 LazyFrame 优化大文件处理
- 数据读写统一使用 PathGuard

### 9. 默认并行计算原则
- 大批量处理使用并行
- **spawn模式**: 使用 `multiprocessing.get_context('spawn')` 避免fork死锁
- **单层并行**: 只允许symbol级并行，禁止嵌套并行
- **状态连续**: 每个symbol由同一worker完整处理（2014→2026连续时间序列）
- **临时文件**: 每个worker写入独立临时文件，最后合并
- `N_WORKERS = 4` - 并行worker数量，最大不超过5

### 10. 默认增量更新
- 优先实现增量更新逻辑
- 全量重建作为备选方案

## 执行上下文规则

### 11. 模块必须使用 ExecutionGuard
```python
from core.execution_guard import ExecutionGuard

with ExecutionGuard.enter("module_name"):
    # 执行逻辑
```

### 12. 写入路径必须受保护
- 写入路径必须在模块允许的路径列表中
- 禁止跨模块写入
- 模块权限定义在 `ExecutionGuard._allowed_write_paths`

## 目录结构规则

### 13. 正式代码位置
- 核心系统：`core/`
- 数据引擎：`engines/`
- 训练系统：`trainer/`
- 配置文件：`config/`
- 统一入口：`datahub.py`, `trainhub.py`

### 14. 实验代码位置
- 所有实验代码：`sandbox/`
- 临时模型：`sandbox/temp_models/`
- 临时输出：`sandbox/temp_output/`
- 临时notebook：`sandbox/notebooks/`

### 15. 测试代码位置
- 单元测试：`tests/unit/`
- 集成测试：`tests/integration/`
- 回归测试：`tests/regression/`
- 性能测试：`tests/performance/`
- 回放测试：`tests/replay/`

### 16. 日志位置
- DataHub日志：`logs/datahub/`
- TrainHub日志：`logs/trainhub/`
- 更新日志：`logs/update/`
- 重建日志：`logs/rebuild/`
- 预测日志：`logs/predict/`
- 错误日志：`logs/errors/`

## DataHub 流程数据处理规则
- 禁止跳过DataHub直接处理数据
- 在根目录创建调试脚本
- 禁止逐文件读取
- 必须使用 Polars 向量化
- 必须按月分区写入

### 简化命令入口
```bash
dh <command> [options]  # 等价于 python3 datahub.py <command> [options]
```

### 核心指令

| 指令 | 说明 |
|------|------|
| `dh update` | 增量更新日线+min60 全部数据到最新日期（通达信源数据最新日期一致） |
| `dh rebuild factor_cs daily` | 重建日线因子和CS缓存 |
| `dh rebuild raw min60` | 重建60分钟raw+数据 |
| `dh rebuild min60` | 重建60分钟全部数据，raw+因子+CS缓存 |
| `dh rebuild all` | 重建全部数据 日线+min60 |
| `dh check` | 检查数据完整性 |
| `dh repair` | 修复指定日期或日期范围的指定数据 例如：dh repair 202504-202506 raw daily  |
| `dh rebuild factor_cs daily` | 重建因子和CS缓存 |
| `dh rebuild factor_cs min60` | 重建60分钟因子和CS缓存 |

### 参数层级
- **第一层**: `update` / `rebuild` / `check` / `repair`
- **第二层**: `daily` / `min60` / `all`
- **第三层**: `factor_cs` / `factor` / `cs` / `raw`

### 4️⃣ 版本控制

- 生产代码只能有一个版本
- 禁止 v1/v2/v3 命名
- 旧版本必须移动到 `archive/`

### 17. 更新流程
```
dh update layer freq  例如 dh update raw min60, dh update factor_cs daily等
→ raw (增量)
→ symbol map (更新)
→ factor (增量)
→ cs (增量)
→ validate
→ snapshot (可选)
→ save state
```

### 18. 重建流程
```
dh <command> [options]  # 等价于 python3 datahub.py <command> [options]
dh.rebuild daily
→ 全量处理日线数据
→ symbol map (重建)
→ 验证
→ save state

dh.rebuild min60
→ 全量处理60分钟数据
→ 验证
→ save state

dh.rebuild all
→ 执行以上所有
```

### 19. 检查和修复流程
```
dh.check
→ 检查所有最后更新时间
→ 验证数据完整性
→ 报告状态

```

## TrainHub 流程规则

### 20. 训练流程
```
th.train
↓
load daily cs
↓
load min60 cs
↓
feature builder
↓
cross-sectional features
↓
temporal decay features
↓
regime features
↓
event features
↓
feature selection
↓
multi-frequency fusion
↓
alpha continuous
↓
lgb ranker
↓
walkforward
↓
ensemble
↓
predict
↓
top20
```

### 21. 预测流程
```
th.predict
→ load latest model
→ load latest cs
→ generate predictions
→ output top20
→ save to storage/predictions/
```

### 22. 训练模式
- `th.train` 或 `th.train default`: 2年训练+1年测试+多频融合+regime+动态权重
- `th.train fast`: 1年训练+0.5年测试，简单模式
- `th.train strict`: 3年训练+1年测试+WalkForward，严格模式

## 因子开发规则

### 23. 因子必须注册
- 所有因子在 `core.registry.Registry` 中注册
- 必须提供元信息：
  - 名称（唯一标识）
  - 类型（trend/momentum/volatility/volume/breakout/reversion）
  - 依赖列
  - 窗口大小
  - 计算公式
  - `validated: true` - 允许进入生产
  - `locked: true` - 禁止AI修改
  - 只加载同时满足 `validated=true` AND `locked=true` 的因子组


### 24. 因子计算使用 Polars 表达式
```python
# 正确示例
exprs = [
    pl.col('close').rolling_mean(5).over('symbol').alias('ma5'),
    pl.col('close').rolling_mean(10).over('symbol').alias('ma10'),
    pl.col('close').pct_change(20).over('symbol').alias('mom20'),
    pl.col('close').pct_change().rolling_std(20).over('symbol').alias('std20'),
]
df = df.with_columns(exprs)

# 错误示例
for symbol in symbols:
    df.loc[df.symbol == symbol, 'ma5'] = df.loc[df.symbol == symbol, 'close'].rolling(5).mean()
```

### 25. 因子族共享计算
- 相关因子放在同一个因子族（family）
- 共享中间计算结果
- 避免重复扫描原始数据
- 因子族定义在 `config/factors.yaml`

### 已验证因子组 (10组33个因子)

| 因子组 | 因子数 | 因子名称 | 状态 |
|--------|--------|----------|------|
| **DMI** | 3 | pdi, mdi, adx | ✅ 验证通过 |
| **DXQR** | 6 | qd, sd, zd, jqd, jsd, jzd | ✅ 验证通过 |
| **ZLCC** | 5 | zl1, zl2, zl3, zl6, zl12 | ✅ 验证通过 |
| **RSI** | 3 | rsi1, rsi2, rsi3 | ✅ 验证通过 |
| **KDJ** | 3 | k, d, j | ✅ 验证通过 |
| **CCI** | 1 | cci | ✅ 验证通过 |
| **ADTM** | 1 | adtm | ✅ 验证通过 |
| **VOL** | 3 | vol, mavol5, mavol35 | ✅ 验证通过 |
| **BOLL** | 5 | ub, lb, mb, band_width, bb | ✅ 验证通过 |
| **MACD** | 3 | dif, dea, macd | ✅ 验证通过 |
| **合计** | **33** | | |


## 日志规则

### 26. 使用统一日志系统
```python
from core.logger import Logger

logger = Logger.get_logger("module_name", "datahub")  # DataHub相关模块
logger = Logger.get_logger("module_name", "trainhub")  # TrainHub相关模块

logger.info("信息日志")
logger.warning("警告日志")
logger.error("错误日志")
logger.debug("调试日志")
```

### 27. 日志文件命名
- 格式：`{module_name}_{YYYYMMDD}.log`
- 按日期自动轮转
- 保留30天

## 状态管理规则

### 28. 使用 StateManager
```python
from core.state_manager import StateManager

# 加载状态
StateManager.load()

# 设置最后更新时间
StateManager.set_last_update("raw_daily", "2026-05-08")
StateManager.set_last_update("factor_daily", "2026-05-08")

# 获取最后更新时间
last_update = StateManager.get_last_update("raw_daily")

# 保存状态
StateManager.save()
```

### 29. 状态文件位置
- 状态文件：`storage/meta/system_state.json`
- 符号映射：`storage/meta/symbol_map.parquet`
- 可交易股票池：`storage/meta/tradable_universe.parquet`


### 31. 快照存储位置
- 快照根目录：`storage/snapshots/`
- 快照命名：`{data_type}_{YYYYMMDD_HHMMSS}/`

## 配置规则

### 32. 配置文件位置
- 所有配置文件：`config/*.yaml`
- 禁止在代码中硬编码配置
- 配置读取使用 `core.config_loader.ConfigLoader`

### 33. 配置文件规范
- `runtime.yaml`: 运行时配置
- `paths.yaml`: 路径配置
- `train.yaml`: 训练配置
- `factors.yaml`: 因子配置
- `regimes.yaml`: 市场状态配置
- `execution.yaml`: 执行配置
- `logging.yaml`: 日志配置

## 违反规则的后果

### 34. 惩罚措施
- 代码将被拒绝合并
- 需要重写以符合规则
- 重复违反将限制执行权限
- 严重违反将清除污染代码

### 35. 防污染检查
DataHub 和 TrainHub 在每次运行时自动检查：
- 根目录禁止出现 debug/build/fix/test 相关脚本
- 禁止出现 v1/v2/v3 等版本命名文件
- 禁止出现多版本 alpha_engineering 文件
- 所有临时脚本必须在 sandbox/ 目录下

