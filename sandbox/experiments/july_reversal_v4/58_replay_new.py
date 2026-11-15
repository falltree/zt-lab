"""58号: 重放历史生成新 top20 (vtype v8 + reversal 自适应)

调用 vtype_species.replay_vtype (v8) 和 reversal_species.replay_reversal,
生成全量历史 top20 并保存, 供 web 展示与后续分析。

输出:
  vtype: sandbox/experiments/vtype_top20.parquet
  reversal: sandbox/experiments/reversal_top20.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from pathlib import Path

import polars as pl

from sandbox.experiments import vtype_species, reversal_species

START = "2022-01-01"
END = "2026-08-25"

OUTPUT_DIR = Path("/home/falltree/zt-lab/sandbox/experiments")


def main():
    # ---- vtype v8 ----
    print("===== vtype v8 replay =====", flush=True)
    t0 = time.time()
    v = vtype_species.replay_vtype(START, END, version="v8")
    print(f"vtype v8: {len(v):,} 行, 耗时 {time.time()-t0:.0f}s")
    if not v.is_empty():
        v.write_parquet(str(OUTPUT_DIR / "vtype_top20.parquet"))
        print(f"  保存: {OUTPUT_DIR / 'vtype_top20.parquet'}")
        # 汇总候选天数
        days = v["date"].n_unique()
        print(f"  有候选 {days} 天")

    gc.collect()

    # ---- reversal ----
    print("\n===== reversal replay =====", flush=True)
    t0 = time.time()
    r = reversal_species.replay_reversal(START, END)
    print(f"reversal: {len(r):,} 行, 耗时 {time.time()-t0:.0f}s")
    if not r.is_empty():
        r.write_parquet(str(OUTPUT_DIR / "reversal_top20.parquet"))
        print(f"  保存: {OUTPUT_DIR / 'reversal_top20.parquet'}")
        days = r["date"].n_unique()
        print(f"  有候选 {days} 天")


if __name__ == "__main__":
    main()
