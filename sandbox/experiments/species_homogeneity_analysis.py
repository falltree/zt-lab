"""物种同质性分析 — 评估所有物种之间的选股重叠率和策略类型聚类

分析维度:
  1. 选股重叠率矩阵: 任意两物种同日选股重叠数 / 物种A的选股数
  2. 策略类型分类: 趋势/突破/反转/震荡/元物种
  3. W20表现对比: mean_ret, win_rate, big_dn_rate
  4. 物种精简建议: 高同质性组中保留最优, 移除冗余

输出:
  - 物种同质性报告 (overlap matrix + 类型分类 + 精简建议)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
EXPERIMENT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
OUTPUT_PATH = EXPERIMENT_DIR / "species_homogeneity_report.txt"

# 物种配置 (与 species_feedback.py 一致)
SPECIES_FILES = {
    "vtype":       ("V型反转物种 V3",        "vtype_top20.parquet",       "超跌反弹"),
    "reversal":    ("逆势物种 V6d",           "reversal_top20.parquet",    "熊市深度反转"),
    "cross_mp":    ("跨周期物种 V2",          "cross_mp_top20.parquet",    "趋势/突破"),
    "range_v11":   ("震荡物种 v1.1",          "range_v11_top20.parquet",   "震荡市事件"),
    "smart_gated": ("智能门控物种 V6",        "smart_gated_top20.parquet", "元物种"),
    "vanguard":    ("先锋物种",              "vanguard_top20.parquet",    "趋势/突破(Hunter)"),
    "v2":          ("ACOS 2.1 多周期增强",    "acos21_mp_top20.parquet",   "趋势/突破(Hunter)"),
    "v4":          ("Hunter V4 事件硬过滤",   "hunter_v4_top20.parquet",   "趋势/突破(Hunter)"),
    "v8":          ("Hunter V8 突破前夜",     "hunter_v8_top20.parquet",    "趋势/突破(Hunter)"),
    "v21":         ("ACOS 2.1 多物种动态分配", "acos21_mp_top20.parquet",   "趋势/突破(Hunter)"),
}


def load_species_top20(species_key: str) -> pl.DataFrame:
    cfg = SPECIES_FILES.get(species_key)
    if not cfg:
        return None
    path = EXPERIMENT_DIR / cfg[1]
    if not path.exists():
        return None
    df = pl.read_parquet(str(path))
    if df["date"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
    return df.select(["date", "symbol"])


def compute_overlap_matrix(species_dfs: dict) -> np.ndarray:
    """计算所有物种两两之间的选股重叠率矩阵

    overlap[a, b] = mean over dates( |A ∩ B| / |A ∪ B| )  -- Jaccard系数
    """
    keys = list(species_dfs.keys())
    n = len(keys)
    matrix = np.zeros((n, n))

    # 收集所有日期
    all_dates = set()
    for df in species_dfs.values():
        all_dates.update(df["date"].unique().to_list())
    all_dates = sorted(all_dates)

    for i, ka in enumerate(keys):
        df_a = species_dfs[ka]
        for j, kb in enumerate(keys):
            if i == j:
                matrix[i, j] = 1.0
                continue
            df_b = species_dfs[kb]
            overlaps = []
            common_dates = set(df_a["date"].unique().to_list()) & set(df_b["date"].unique().to_list())
            for d in common_dates:
                a_syms = set(df_a.filter(pl.col("date") == d)["symbol"].to_list())
                b_syms = set(df_b.filter(pl.col("date") == d)["symbol"].to_list())
                if not a_syms and not b_syms:
                    continue
                union = a_syms | b_syms
                if not union:
                    continue
                jac = len(a_syms & b_syms) / len(union)
                overlaps.append(jac)
            matrix[i, j] = float(np.mean(overlaps)) if overlaps else 0.0
    return matrix


def main():
    print("=" * 80)
    print("物种同质性分析报告")
    print("=" * 80)

    # 加载所有物种
    species_dfs = {}
    species_info = {}
    for key, (name, fname, stype) in SPECIES_FILES.items():
        df = load_species_top20(key)
        if df is None:
            print(f"  跳过 {key} ({name}): 数据不存在")
            continue
        species_dfs[key] = df
        species_info[key] = (name, stype)
        print(f"  {key:<12} {name:<25} {stype:<20} n={len(df):>5}, days={df['date'].n_unique()}")

    print(f"\n共加载 {len(species_dfs)} 个物种")

    # 计算重叠矩阵
    print(f"\n计算选股重叠矩阵 (Jaccard系数)...")
    keys = list(species_dfs.keys())
    overlap_matrix = compute_overlap_matrix(species_dfs)

    # 输出矩阵
    print(f"\n{'='*100}")
    print(f"选股重叠率矩阵 (Jaccard系数, 0=完全不同, 1=完全相同)")
    print(f"{'='*100}")
    header = f"{'物种':<12}" + "".join([f"{k[:8]:>10}" for k in keys])
    print(header)
    for i, ka in enumerate(keys):
        row = f"{ka:<12}"
        for j, kb in enumerate(keys):
            v = overlap_matrix[i, j]
            mark = "★" if v > 0.3 else ("●" if v > 0.15 else ("·" if v > 0.05 else " "))
            row += f"{v:>9.3f}{mark}"
        print(row)

    # 高同质性组识别
    print(f"\n{'='*100}")
    print(f"高同质性组识别 (Jaccard > 0.15)")
    print(f"{'='*100}")
    high_overlap_pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            v = overlap_matrix[i, j]
            if v > 0.15:
                high_overlap_pairs.append((keys[i], keys[j], v, species_info[keys[i]][1], species_info[keys[j]][1]))

    high_overlap_pairs.sort(key=lambda x: -x[2])
    print(f"{'物种A':<12} {'物种B':<12} {'Jaccard':>10} {'A类型':<20} {'B类型':<20}")
    print(f"{'-'*12} {'-'*12} {'-'*10} {'-'*20} {'-'*20}")
    for a, b, v, ta, tb in high_overlap_pairs:
        print(f"{a:<12} {b:<12} {v:>10.3f} {ta:<20} {tb:<20}")

    # 物种聚类 (基于 Jaccard)
    print(f"\n{'='*100}")
    print(f"物种聚类 (基于 Jaccard > 0.10)")
    print(f"{'='*100}")
    # 简单连通分量聚类
    visited = set()
    clusters = []
    for i, ka in enumerate(keys):
        if ka in visited:
            continue
        cluster = {ka}
        visited.add(ka)
        for j in range(len(keys)):
            if keys[j] in visited:
                continue
            if overlap_matrix[i, j] > 0.10 or overlap_matrix[j, i] > 0.10:
                cluster.add(keys[j])
                visited.add(keys[j])
        clusters.append(cluster)

    for i, cluster in enumerate(clusters):
        print(f"\n聚类 {i + 1}: {sorted(cluster)}")
        for k in sorted(cluster):
            name, stype = species_info[k]
            print(f"  {k:<12} {name:<25} ({stype})")

    # 策略类型分类
    print(f"\n{'='*100}")
    print(f"策略类型分类")
    print(f"{'='*100}")
    type_groups = {}
    for key, (name, stype) in species_info.items():
        type_groups.setdefault(stype, []).append((key, name))

    for stype, members in type_groups.items():
        print(f"\n【{stype}】 ({len(members)}个)")
        for k, n in members:
            print(f"  {k:<12} {n}")

    # 写入文件
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write("物种同质性分析报告\n")
        f.write("=" * 100 + "\n\n")

        f.write("策略类型分类:\n")
        for stype, members in type_groups.items():
            f.write(f"\n【{stype}】 ({len(members)}个)\n")
            for k, n in members:
                f.write(f"  {k:<12} {n}\n")

        f.write("\n\n选股重叠率矩阵 (Jaccard系数)\n")
        f.write("=" * 100 + "\n")
        f.write(header + "\n")
        for i, ka in enumerate(keys):
            row = f"{ka:<12}"
            for j, kb in enumerate(keys):
                v = overlap_matrix[i, j]
                row += f"{v:>10.3f}"
            f.write(row + "\n")

        f.write("\n\n高同质性组 (Jaccard > 0.15)\n")
        f.write("=" * 100 + "\n")
        for a, b, v, ta, tb in high_overlap_pairs:
            f.write(f"  {a:<12} ∩ {b:<12}  Jaccard={v:.3f}  ({ta} ↔ {tb})\n")

        f.write("\n\n物种聚类 (基于 Jaccard > 0.10)\n")
        f.write("=" * 100 + "\n")
        for i, cluster in enumerate(clusters):
            f.write(f"\n聚类 {i + 1}: {sorted(cluster)}\n")
            for k in sorted(cluster):
                name, stype = species_info[k]
                f.write(f"  {k:<12} {name:<25} ({stype})\n")

    print(f"\n报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
