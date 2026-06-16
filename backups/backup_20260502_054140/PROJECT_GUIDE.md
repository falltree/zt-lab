# zt-lab 量化研究系统

个人量化研究系统，支持多因子计算、Alpha训练、IC分析、Top N股票筛选。

---

## 项目结构

```
zt-lab/
├── config/
│   └── config.yaml              # 系统配置文件
├── engines/                     # 核心引擎层
│   ├── raw_engine.py            # 原始数据解析引擎
│   ├── resampler.py             # 数据重采样引擎
│   ├── factor_engine.py         # 因子计算引擎
│   ├── factors_46.py            # 46个因子实现（Polars+Numba）
│   ├── cs_engine.py              # 横截面数据引擎
│   └── validator.py             # 数据验证引擎
├── trainer/                      # 训练引擎层
│   ├── loader.py                 # 数据加载器
│   ├── ic_engine.py              # IC分析引擎
│   ├── model_trainer.py           # 模型训练器
│   ├── walkforward.py             # Walk-forward分析
│   ├── output_engine.py           # 结果输出引擎
│   └── state_manager.py           # 状态管理器
├── utils/                        # 工具层
│   ├── config.py                 # 配置加载工具
│   ├── logger.py                 # 日志工具
│   ├── cache.py                  # LRU缓存
│   └── retry.py                  # 重试装饰器
├── scheduler/
│   └── task_scheduler.py         # 任务调度器
├── storage/                      # 数据存储目录
│   ├── raw/                      # 原始数据（Parquet格式）
│   │   └── daily/
│   │       └── year=YYYY/month=MM/data.parquet
│   ├── factors/                  # 因子数据
│   │   └── daily/
│   │       └── year=YYYY/month=MM/data.parquet
│   └── cs/                       # 横截面数据
│       └── daily/
│           └── year=YYYY/month=MM/data.parquet
├── datahub.py                    # 数据处理中心
├── trainhub.py                   # 训练中心
├── main.py                       # 主入口
├── test_pipeline.py              # 全流程测试脚本
└── requirements.txt              # Python依赖
```

---

## 模块功能说明

### 1. engines/ 核心引擎层

| 模块 | 功能 |
|------|------|
| **raw_engine.py** | 通达信原始数据解析。解析日线(.day)、分钟线(.min)、TXT导出文件(GBK编码)。支持按交易所代码(SH/BJ)和文件名格式(SH#600000.txt)自动识别股票。 |
| **resampler.py** | 5分钟→60分钟数据重采样。按A股交易时段(9:35-10:30,10:35-11:30,13:05-14:00,14:05-15:00)拼接5分钟K线为60分钟K线，按交易日聚合而非自然日。 |
| **factor_engine.py** | 因子计算引擎。调用factors_46.py计算所有因子，生成因子缓存数据。 |
| **factors_46.py** | **46个因子实现**。使用Polars DataFrame作为主计算容器，Numba JIT实现通达信特定函数(SMA/EMA/AVEDEV/LLV/HHV/REF)，所有计算支持并行向量计算。 |
| **cs_engine.py** | 横截面数据引擎。按日期分组构建横截面数据，支持因子排名、标准化、中性化处理。 |
| **validator.py** | 数据验证引擎。检查数据完整性、异常值、缺失率等。 |

### 2. trainer/ 训练引擎层

| 模块 | 功能 |
|------|------|
| **loader.py** | 数据加载器。从Parquet文件加载原始数据、因子数据、横截面数据，支持增量更新。 |
| **ic_engine.py** | IC分析引擎。计算因子的Spearman/Pearson相关系数、IC_IR、t统计量，进行因子筛选(IC阈值0.05，t阈值2.0)。 |
| **model_trainer.py** | 模型训练器。支持线性回归/Ridge/Lasso，时序交叉验证，Walk-forward样本外测试。 |
| **walkforward.py** | Walk-forward分析。滚动窗口分析，评估模型在不同时间段的稳定性。 |
| **output_engine.py** | 结果输出引擎。输出Top N股票、模型权重、因子重要性等。 |
| **state_manager.py** | 状态管理器。管理训练状态、检查点、断点续训。 |

### 3. utils/ 工具层

| 模块 | 功能 |
|------|------|
| **config.py** | 配置加载工具。解析YAML配置文件，支持环境变量覆盖。 |
| **logger.py** | 日志工具。统一日志格式，支持多级别输出(DEBUG/INFO/WARNING/ERROR)。 |
| **cache.py** | LRU缓存。对频繁访问的数据(如因子数据)进行缓存，支持LRU淘汰策略。 |
| **retry.py** | 重试装饰器。对IO操作(文件读写、网络请求)进行自动重试，默认3次。 |

### 4. scheduler/ 任务调度

| 模块 | 功能 |
|------|------|
| **task_scheduler.py** | 任务调度器。支持定时任务、依赖任务、并行任务调度。 |

---

## 46个因子列表

| 类别 | 因子 | 说明 |
|------|------|------|
| **主力筹码** | zl1,zl2,zl3,zl6,zl12 | 资金流向指标，22/44/66/135/250日求和 |
| **短线去向** | qd,sd,zd,jqd,jsd,jzd | 短期/中长期走向及角度 |
| **布林带** | mb,ub,lb | 中轨、上轨、下轨 |
| **布林极限** | bb | (close-lb)/(ub-lb)，0-1之间 |
| **布林极限宽** | band_width | (ub-lb)/mb*100 |
| **均线** | ma5,ma10,ma20,ma30,ma60,ma135 | 简单移动平均 |
| **成交量** | vol,mavol5,mavol35 | 成交量及其均量 |
| **MACD** | dif,dea,macd | 12/26/9参数EMA差值 |
| **动量** | mtm,mtmma | MTM及其均值 |
| **CCI** | cci | 商品通道指标，14日 |
| **DMI** | pdi,mdi,adx | 趋向指标 |
| **BRAR** | br,ar | 买卖气势指标 |
| **CR** | cr | 价格动量指标 |
| **VR** | vr | 量VR指标 |
| **PSY** | psy | 心理线指标 |
| **ADTM** | adtm | 动态买卖指标 |
| **KDJ** | k,d,j | 随机指标 |
| **RSI** | rsi1,rsi2,rsi3 | 相对强弱指标(6/12/24日) |

---

## 数据流程

```
TXT源文件(D:\TDX_data\TDXraw)
    │
    ▼
raw_engine.py 解析
    │ (GBK编码, SH#600000.txt格式)
    ▼
Parquet原始数据
    │ (按年/月分区)
    ▼
factors_46.py 计算因子
    │ (Polars+Numba, 270日warmup)
    ▼
Parquet因子数据
    │
    ▼
cs_engine.py 构建横截面
    │ (按日期分组, 排名/标准化)
    ▼
Parquet横截面数据
    │
    ▼
trainer/ 训练模块
    │ (IC分析/模型训练/Walk-forward)
    ▼
Top N股票输出
```

---

## 配置文件说明 (config/config.yaml)

```yaml
system:
  name: "zt-lab"
  version: "1.0.0"

storage:
  raw_path: "storage/raw"      # 原始数据路径
  factors_path: "storage/factors"  # 因子数据路径
  cs_path: "storage/cs"       # 横截面数据路径
  cache_size: 10               # LRU缓存大小
  compression: "snappy"        # Parquet压缩格式

data_source:
  tdx_path: "D:\\TDX_data\\TDXraw"  # 通达信导出文件目录
  file_pattern: "*.txt"
  recursive: false

engines:
  num_processes: 6             # 并行进程数
  chunk_size: "256MB"          # 分块大小
  factor_window: 60             # 因子窗口

trainer:
  ic_threshold: 0.05           # IC显著性阈值
  t_stat_threshold: 2.0         # t统计量阈值
  holding_period: 20            # 持仓周期
  top_n: 50                    # Top N股票数
  cv_folds: 5                  # 交叉验证折数
  walkforward_steps: 12         # Walk-forward步数
```

---

## 依赖说明 (requirements.txt)

```
pandas>=2.0.0
numpy>=1.24.0
polars>=0.20.0       # 高性能DataFrame
numba>=0.58.0        # JIT加速
scipy>=1.10.0
scikit-learn>=1.2.0
pyyaml>=6.0
python-dateutil>=2.8.0
pytz>=2023.0
```

---

## 运行方式

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 全流程测试(100只股票)
python test_pipeline.py

# 3. 完整训练
python main.py --mode full

# 4. 仅计算因子
python main.py --mode factor

# 5. 仅训练模型
python main.py --mode train
```

---

## 通达信函数实现 (Numba JIT)

所有通达信特定函数均使用Numba实现，支持并行加速：

| 函数 | 说明 |
|------|------|
| `_sma_tdx()` | 通达信SMA算法 |
| `_ema_tdx()` | EMA指数移动平均 |
| `_avedev_tdx()` | 平均绝对偏差 |
| `_llv_tdx()` | N日最低值 |
| `_hhv_tdx()` | N日最高值 |
| `_ref_tdx()` | N日前的值 |
| `_sum_tdx()` | N日求和 |
| `_zlcc_dt()` | 主力筹码计算(并行) |
| `_bollinger_bands_numba()` | 布林带计算(并行) |
| `_kdj_numba()` | KDJ计算(并行) |
| `_cci_tdx()` | CCI计算 |
| `_dmi_tdx()` | DMI计算(并行) |

---

## 注意事项

1. **Warmup期**: 因子计算需要270根K线预热(最大窗口250+buffer20)
2. **数据格式**: TXT文件必须为GBK编码，格式为"SH#600000.txt"
3. **复权数据**: 使用通达信导出的前复权数据，无需额外复权处理
4. **交易日历**: 系统使用简单的工作日日历，实际应用应使用真实交易日历
5. **并行计算**: 所有因子计算均支持向量化和多核并行
