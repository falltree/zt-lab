import os
import shutil
from pathlib import Path

ROOT = Path(".").resolve()

# =========================
# 目录结构
# =========================

DIRS = {
    "scripts": ROOT / "scripts",
    "debug": ROOT / "scripts/debug",
    "build": ROOT / "scripts/build",
    "fix": ROOT / "scripts/fix",
    "research": ROOT / "scripts/research",
    "archive": ROOT / "archive",
}

# =========================
# 分类规则
# =========================

RULES = {
    "debug": ["debug", "check", "verify", "test", "validate"],
    "build": ["build", "generate", "extract", "final", "run_"],
    "fix": ["fix", "repair"],
}

# =========================
# 创建目录
# =========================

def ensure_dirs():
    """确保所有必需目录存在"""
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
        print(f"✓ 确保目录: {d.relative_to(ROOT)}")

# =========================
# 移动文件
# =========================

def move_file(src, dst_dir):
    """安全移动文件（幂等）"""
    dst = dst_dir / src.name
    
    # 如果目标已存在，跳过（幂等性）
    if dst.exists():
        return False
    
    print(f"→ 移动: {src.name} → {dst_dir.relative_to(ROOT)}")
    shutil.move(str(src), str(dst))
    return True

# =========================
# 分类脚本
# =========================

def classify_scripts():
    """自动分类根目录的脚本文件"""
    core_files = [
        "datahub.py",
        "trainhub.py",
        "run.py",
        "sanitize.py",
        "__init__.py"
    ]
    
    moved_count = 0
    
    for f in ROOT.glob("*.py"):
        name = f.name.lower()
        
        # 跳过核心文件
        if f.name in core_files:
            continue
        
        moved = False
        
        # 版本文件（优先级最高）
        if "_v" in name:
            moved = move_file(f, DIRS["archive"])
            if moved:
                moved_count += 1
            continue
        
        # 按规则分类
        for category, keywords in RULES.items():
            if any(keyword in name for keyword in keywords):
                moved = move_file(f, DIRS[category])
                if moved:
                    moved_count += 1
                break
        
        # 未识别的脚本 → research
        if not moved:
            moved = move_file(f, DIRS["research"])
            if moved:
                moved_count += 1
    
    if moved_count == 0:
        print("✓ 无需移动任何文件")
    else:
        print(f"✓ 已移动 {moved_count} 个文件")

# =========================
# config修复
# =========================

def fix_config():
    """确保config.yaml在根目录"""
    root_cfg = ROOT / "config.yaml"
    util_cfg = ROOT / "utils/config.yaml"
    
    if root_cfg.exists():
        print("✓ config.yaml 已在根目录")
        return
    
    if util_cfg.exists():
        print("→ 修复 config.yaml 到根目录")
        shutil.copy(str(util_cfg), str(root_cfg))
        return
    
    print("⚠️ 未找到 config.yaml")

# =========================
# Agents.md恢复
# =========================

def ensure_agents():
    """确保Agents.md存在"""
    path = ROOT / "agents.md"
    
    if path.exists():
        print("✓ Agents.md 已存在")
        return
    
    print("→ 创建 Agents.md")
    
    content = """# Agents.md

## 🎯 系统目标

本项目为工业级量化训练系统，所有执行必须可自动完成，不依赖人工解释。

---

## 🚨 核心原则

### 1️⃣ 唯一入口

只允许执行：
- `dh.update("daily")` 或 `dh.update("min60")`
- `th.run()`
- `python run.py`

禁止直接运行任何 scripts 文件

---

### 2️⃣ 数据处理规则

- 禁止逐文件读取
- 禁止逐股票循环
- 必须使用 Polars 向量化
- 必须按月分区写入

---

### 3️⃣ 目录规范

- `engines/`：核心引擎
- `trainer/`：训练模块
- `scripts/`：临时工具
- `archive/`：历史版本
- `storage/`：数据

---

### 4️⃣ 版本控制

- 生产代码只能有一个版本
- 禁止 v1/v2/v3 命名
- 旧版本必须移动到 `archive/`

---

### 5️⃣ 输出规范

- `storage/models/`：模型输出
- `storage/alpha/`：Alpha分数（全市场）
- `storage/signals/`：最终可用信号（TopN）
- `storage/reports/`：回测与评估报告

---

## ✅ 执行示例

```python
dh.update("daily", confirm=True)
dh.update("min60", confirm=True)
th.run(mode='lgb_ranker_nextgen')
```

---

## ❌ 禁止行为

- scripts文件进入主流程
- 使用pandas串行计算
- 手动拼接路径
- AI生成新版本文件

---

## 📁 目录结构

```
zt-lab/
├─ datahub.py
├─ trainhub.py
├─ run.py
├─ config.yaml
├─ agents.md
├─ sanitize.py
├─ engines/
├─ trainer/
├─ scripts/
│  ├─ debug/
│  ├─ build/
│  ├─ fix/
│  └─ research/
├─ archive/
└─ storage/
```
"""
    
    path.write_text(content, encoding='utf-8')

# =========================
# 危险文件检测
# =========================

def check_pollution():
    """检测根目录是否有污染文件"""
    bad_files = []
    pollution_patterns = ["debug", "fix", "test_", "temp_", "_temp", "_test"]
    
    for f in ROOT.glob("*.py"):
        name = f.name.lower()
        
        # 跳过核心文件
        if f.name in ["datahub.py", "trainhub.py", "run.py", "sanitize.py"]:
            continue
        
        # 检查污染模式
        if any(pattern in name for pattern in pollution_patterns):
            bad_files.append(f.name)
    
    if bad_files:
        print("\n⚠️ 检测到潜在污染文件:")
        for bad in bad_files:
            print(f"  - {bad}")
        print("  建议运行 sanitize.py 清理")
    else:
        print("✓ 根目录干净，无污染文件")

# =========================
# 检查目录结构
# =========================

def check_structure():
    """检查项目结构完整性"""
    required_dirs = [
        "engines",
        "trainer",
        "storage",
        "scripts",
        "scripts/debug",
        "scripts/build",
        "scripts/fix",
        "scripts/research",
        "archive",
        "logs"
    ]
    
    print("\n=== 检查项目结构 ===")
    for d in required_dirs:
        if (ROOT / d).exists():
            print(f"✓ {d}")
        else:
            print(f"✗ {d} (缺失)")

# =========================
# 主入口
# =========================

def run():
    """运行完整清理流程"""
    print("\n" + "=" * 60)
    print("=== Project Sanitizer (全自动项目清理器) ===")
    print("=" * 60)
    
    print("\n[1/5] 确保目录结构...")
    ensure_dirs()
    
    print("\n[2/5] 修复配置文件...")
    fix_config()
    
    print("\n[3/5] 分类脚本文件...")
    classify_scripts()
    
    print("\n[4/5] 确保Agents.md...")
    ensure_agents()
    
    print("\n[5/5] 检测污染...")
    check_pollution()
    
    check_structure()
    
    print("\n" + "=" * 60)
    print("=== 清理完成 ===")
    print("=" * 60)
    print("\n提示：清理器是幂等的，可以安全重复执行")

if __name__ == "__main__":
    run()
