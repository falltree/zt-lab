import time
import polars as pl
from typing import Optional, List, Dict, Any

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class DebugDashboard:
    """
    轻量级Debug Dashboard - 工业级性能监控

    核心功能：
    - 每步耗时统计
    - 数据规模监控
    - Alpha数量安全保护
    - IC分布监控
    - 相关性矩阵监控
    - 内存使用监控
    - 运行时长保护

    特点：
    - 全Polars兼容
    - 轻量日志
    - 可嵌入TrainHub
    """

    MAX_ALPHA_COUNT = 2000
    MAX_ROWS = 50_000_000
    MAX_RUNTIME = 600  # 10分钟

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.start_time = time.time()
        self.last_time = self.start_time
        self.step_times: List[Dict[str, Any]] = []

    def _now(self) -> float:
        return time.time()

    def step(self, name: str) -> None:
        """记录步骤开始时间"""
        if not self.enabled:
            return

        now = self._now()
        elapsed = now - self.last_time
        total_elapsed = now - self.start_time

        print(f"\n{'='*60}")
        print(f"[DEBUG] Step: {name}")
        print(f"{'-'*60}")
        print(f"  ⏱️  Step Time: {elapsed:.2f}s")
        print(f"  ⏱️  Total Time: {total_elapsed:.2f}s")

        self.step_times.append({
            'step': name,
            'step_time': elapsed,
            'total_time': total_elapsed
        })

        self.last_time = now

        if total_elapsed > self.MAX_RUNTIME:
            raise Exception(f"🚨 运行超时 ({total_elapsed:.0f}s > {self.MAX_RUNTIME}s)，可能进入死循环")

    def df_info(self, df: pl.DataFrame, label: str = "") -> None:
        """输出DataFrame基本信息"""
        if not self.enabled:
            return

        if label:
            print(f"  📊 {label}")

        print(f"  📊 Rows: {df.height:,}")
        print(f"  📊 Columns: {df.width}")

        alpha_cols = [c for c in df.columns if c.startswith("a_")]
        event_cols = [c for c in df.columns if c.startswith("ev_")]

        print(f"  📊 Alpha Count: {len(alpha_cols)}")
        print(f"  📊 Event Count: {len(event_cols)}")

        self._check_alpha_safety(len(alpha_cols), df.height)

    def _check_alpha_safety(self, alpha_count: int, row_count: int) -> None:
        """安全检查"""
        if alpha_count > self.MAX_ALPHA_COUNT:
            raise Exception(f"🚨 Alpha数量异常 ({alpha_count} > {self.MAX_ALPHA_COUNT})，可能进入循环生成")

        if row_count > self.MAX_ROWS:
            raise Exception(f"🚨 数据量异常膨胀 ({row_count:,} > {self.MAX_ROWS:,})")

        if alpha_count > 800:
            print(f"  ⚠️  Alpha数量较高 ({alpha_count})，建议检查是否正常")

    def ic_info(self, ic_df: pl.DataFrame, label: str = "") -> None:
        """输出IC统计信息"""
        if not self.enabled:
            return

        if label:
            print(f"  📈 {label}")

        if ic_df is None or ic_df.is_empty():
            print("  ⚠️  No Alpha passed audit")
            return

        print(f"  📈 Alpha Tested: {ic_df.height}")

        avg_ic_mean = ic_df.select(pl.col("ic_mean").mean()).item()
        avg_ic_ir = ic_df.select(pl.col("ic_ir").mean()).item()
        avg_pos_rate = ic_df.select(pl.col("pos_rate").mean()).item()

        print(f"  📈 IC Mean (avg): {avg_ic_mean:.4f}")
        print(f"  📈 IC IR (avg): {avg_ic_ir:.4f}")
        print(f"  📈 Pos Rate (avg): {avg_pos_rate:.1%}")

        top = ic_df.sort("ic_ir", descending=True).head(1)
        if top.height > 0:
            top_alpha = top.select("alpha").item()
            top_ic = top.select("ic_mean").item()
            print(f"  🏆 Top Alpha: {top_alpha} (IC: {top_ic:.4f})")

        self._check_ic_safety(avg_ic_ir)

    def _check_ic_safety(self, avg_ic_ir: float) -> None:
        """IC安全检查"""
        if avg_ic_ir > 1.5:
            print(f"  ⚠️  IC_IR异常偏高 ({avg_ic_ir:.2f})，可能存在过拟合")

    def corr_info(self, corr_matrix, label: str = "") -> None:
        """输出相关性矩阵信息"""
        if not self.enabled:
            return

        if label:
            print(f"  🔗 {label}")

        import numpy as np
        corr_array = np.array(corr_matrix)
        n = corr_array.shape[0]

        if n < 2:
            print(f"  🔗 Matrix too small: {n}x{n}")
            return

        np.fill_diagonal(corr_array, 0)
        max_corr = float(np.max(np.abs(corr_array)))
        avg_corr = float(np.mean(np.abs(corr_array)))

        print(f"  🔗 Matrix Size: {n}x{n}")
        print(f"  🔗 Max Corr: {max_corr:.2f}")
        print(f"  🔗 Avg Corr: {avg_corr:.2f}")

        if max_corr > 0.95:
            print(f"  🚨 极高相关风险 (>0.95)，Alpha重复严重")
        elif max_corr > 0.8:
            print(f"  ⚠️  高相关风险 (>0.8)")

    def memory_usage(self) -> None:
        """输出内存使用情况"""
        if not self.enabled or not HAS_PSUTIL:
            return

        mem = psutil.virtual_memory()
        print(f"  💾 Memory: {mem.percent}% used ({mem.used / 1024**3:.1f}GB / {mem.total / 1024**3:.1f}GB)")

        if mem.percent > 90:
            print(f"  🚨 内存使用率极高 ({mem.percent}%)，建议减少数据量")

    def data_dates_info(self, df: pl.DataFrame) -> None:
        """输出数据日期范围"""
        if not self.enabled:
            return

        if "date" in df.columns:
            dates = df.select("date").unique()
            print(f"  📅 Date Range: {dates['date'].min()} ~ {dates['date'].max()}")
            print(f"  📅 Trading Days: {dates.height}")

    def combo_info(self, n_selected: int, n_after_prune: int, label: str = "") -> None:
        """输出组合信息"""
        if not self.enabled:
            return

        if label:
            print(f"  🎯 {label}")

        print(f"  🎯 Selected: {n_selected}")
        print(f"  🎯 After Prune: {n_after_prune}")
        print(f"  🎯 Pruned: {n_selected - n_after_prune}")

    def summary(self) -> Dict[str, Any]:
        """输出总耗时摘要"""
        if not self.enabled:
            return {}

        total = self._now() - self.start_time

        print(f"\n{'='*60}")
        print(f"[DEBUG] TOTAL TIME SUMMARY")
        print(f"{'='*60}")

        for st in self.step_times:
            print(f"  {st['step']:<25} {st['step_time']:>8.2f}s")

        print(f"{'-'*60}")
        print(f"  {'TOTAL':<25} {total:>8.2f}s")
        print(f"{'='*60}")

        return {
            'total_time': total,
            'steps': self.step_times
        }

    def reset(self) -> None:
        """重置计时器"""
        self.start_time = time.time()
        self.last_time = self.start_time
        self.step_times = []

    def checkpoint(self, name: str) -> float:
        """检查点，记录中间时间"""
        now = self._now()
        elapsed = now - self.last_time
        total = now - self.start_time
        print(f"  ⏱️  [{name}] +{elapsed:.2f}s (total: {total:.2f}s)")
        self.last_time = now
        return elapsed
