# Top20 股票查询系统 - 技术架构文档

## 1. 技术选型

| 分类 | 技术 | 说明 |
|------|-----|------|
| 前端框架 | 原生 HTML + CSS + JavaScript | 轻量级，无需复杂构建 |
| 后端服务 | Python Flask | 轻量级，快速开发，支持局域网访问 |
| 数据处理 | Polars | 项目已使用，与现有代码保持一致 |
| 数据文件 | Parquet | 高效存储格式 |

## 2. 文件结构

```
/home/falltree/zt-lab/
├── web/
│   ├── server.py          # Flask后端服务
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css  # 样式文件
│   │   └── js/
│   │       └── main.js    # 前端逻辑
│   └── templates/
│       └── index.html     # 主页面
└── storage/predictions/top20/    # 数据源目录
```

## 3. 系统架构设计

### 3.1 架构图

```mermaid
graph TB
    User[用户浏览器] -->|HTTP请求| Flask[Flask后端服务]
    Flask -->|API响应| User
    Flask -->|读取parquet| PathGuard[PathGuard]
    PathGuard -->|文件访问| Parquet[Parquet文件]
    Flask -->|返回JSON| User
```

### 3.2 前端架构

- **技术实现**：原生 HTML/CSS/JS，无框架依赖
- **核心模块**：
  - Calendar：日历组件，支持月份切换
  - DataTable：表格展示组件
  - APIClient：API调用模块
- **通信方式**：Fetch API，JSON数据格式

### 3.3 后端架构

- **核心文件**：`web/server.py`
- **API端点**：
  - GET `/` - 首页，返回HTML
  - GET `/api/available-dates` - 获取可用日期列表
  - GET `/api/top20/<date>` - 获取指定日期的Top20数据
- **数据读取**：使用Polars读取parquet文件，通过PathGuard访问

## 4. 数据结构

### 4.1 日期列表API响应

```json
{
  "success": true,
  "dates": [
    "2026-05-06",
    "2026-05-07",
    "2026-05-08"
  ]
}
```

### 4.2 Top20数据API响应

```json
{
  "success": true,
  "date": "2026-05-06",
  "data": [
    {
      "rank": 1,
      "symbol": "000001",
      "name": "平安银行",
      "score": 0.85,
      "close": 12.5,
      "regime_trend": 1,
      "regime_vol": 0,
      "regime_liquidity": 2
    }
  ]
}
```

## 5. API接口定义

| 接口名 | 方法 | 路径 | 说明 |
|-------|-----|------|-----|
| 首页 | GET | `/` | 返回主页面 |
| 获取可用日期 | GET | `/api/available-dates` | 返回所有有数据的日期 |
| 获取Top20 | GET | `/api/top20/<date>` | 返回指定日期的Top20数据 |

## 6. 关键模块设计

### 6.1 日历组件 (Calendar)

- 显示月份网格
- 高亮有数据的日期
- 月份切换功能
- 点击日期触发数据加载

### 6.2 表格组件 (DataTable)

- 显示股票排名、代码、名称、分数、收盘价等
- 动态加载数据
- 视觉化显示市场状态

### 6.3 后端服务 (Flask)

- 监听 0.0.0.0:5000 支持局域网访问
- 使用PathGuard读取parquet文件
- Polars处理数据并返回JSON

## 7. 部署方式

### 7.1 开发部署

```bash
# 启动服务
cd /home/falltree/zt-lab
python web/server.py
```

### 7.2 访问地址

- 本地访问：http://localhost:5000
- 局域网访问：http://[服务器IP]:5000

## 8. 核心实现细节

### 8.1 数据读取流程

1. 接收日期参数
2. 验证日期格式
3. 检查对应parquet文件是否存在
4. 使用Polars读取文件
5. 转换为JSON格式
6. 返回响应

### 8.2 前端交互流程

1. 页面加载
2. 获取可用日期列表
3. 渲染日历
4. 绑定日历点击事件
5. 点击日期时加载数据
6. 显示股票表格
