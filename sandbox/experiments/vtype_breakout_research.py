"""V型反转拐点研究 — 分析真反转vs假反转的因子状态变化差异

研究目标:
  1. 定义真反转(T+5>5%)和假反转(T+5<-5%)样本
  2. 计算拐点当天及前5天的因子状态变化
  3. 找出能区分真反转和假反转的状态变化特征
  4. 为重新设计vtype条件提供数据支撑

研究维度:
  - 日线DXQR: qd, sd, jqd, jsd (方向变化、阈值穿越)
  - 日线ZLCC: zl1, zl2, zl3, zl6, zl12 (排列变化、方向翻转)
  - 60min DXQR: m_qd, m_sd, m_jsd, m_jqd (短周期状态变化)
  - 60min ZLCC: m_zl1, m_zl2, m_zl3 (短周期排列变化)
  - 其他因子: rsi, k, d, j, cci, macd, vol, mavol5, mavol35
"""
import polars as pl
from datetime import date, timedelta
from pathlib import Path
import sys

sys.path.insert(0, "/home/falltree/zt-lab")


def load_closes(symbols: set, start: date, end: date) -> pl.DataFrame:
    """从通达信raw daily加载收盘价"""
    raw = Path("/home/falltree/tdxraw/daily")
    frames = []
    for sf in raw.glob("*.txt"):
        name = sf.name
        if "#" not in name:
            continue
        sym = name.split("#")[1].replace(".txt", "")
        if sym not in symbols:
            continue
        try:
            df = pl.read_csv(
                str(sf), skip_rows=2, encoding="gbk",
                separator=",", has_header=False,
                new_columns=["date", "open", "high", "low", "close", "volume", "amount"]
            )
            df = df.with_columns([
                pl.lit(sym).alias("symbol"),
                pl.col("date").str.strptime(pl.Date, "%Y/%m/%d", strict=False)
            ])
            df = df.filter(pl.col("date").is_not_null())
            df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
            if df.height > 0:
                frames.append(df.select(["date", "symbol", "close"]))
        except:
            pass
    return pl.concat(frames) if frames else pl.DataFrame()


def load_cs_daily(start: date, end: date) -> pl.DataFrame:
    """加载CS日线数据"""
    cs_base = Path("/home/falltree/zt-lab/storage/cs/daily")
    frames = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        fp = cs_base / f"year={cur.year}" / f"month={cur.month:02d}" / "data.parquet"
        if fp.exists():
            try:
                df = pl.read_parquet(str(fp))
                frames.append(df)
            except:
                pass
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)
    return pl.concat(frames) if frames else pl.DataFrame()


def load_cs_min60(start: date, end: date) -> pl.DataFrame:
    """加载CS 60min数据 (取每日最后一根K线代表当天状态)"""
    cs_base = Path("/home/falltree/zt-lab/storage/cs/min60")
    frames = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        fp = cs_base / f"year={cur.year}" / f"month={cur.month:02d}" / "data.parquet"
        if fp.exists():
            try:
                df = pl.read_parquet(str(fp))
                # 60min数据用datetime列, 转为date
                if "datetime" in df.columns and "date" not in df.columns:
                    df = df.with_columns(pl.col("datetime").cast(pl.Date).alias("date"))
                # 给60min因子加m_前缀, 避免与日线冲突
                rename_map = {}
                for c in df.columns:
                    if c not in ["symbol", "date", "datetime", "year", "month"] and not c.startswith("m_"):
                        rename_map[c] = f"m_{c}"
                if rename_map:
                    df = df.rename(rename_map)
                # 取每天最后一根K线
                df = df.sort(["symbol", "date"]).group_by("symbol", "date").last()
                frames.append(df)
            except:
                pass
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)
    return pl.concat(frames) if frames else pl.DataFrame()


def main():
    print("=" * 70)
    print("  V型反转拐点研究 — 真反转vs假反转因子状态变化分析")
    print("=" * 70)

    # 1. 加载旧版vtype候选
    print("\n[1] 加载vtype候选股票...")
    vtype_df = pl.read_parquet("sandbox/experiments/vtype_top20.parquet")
    if vtype_df["date"].dtype != pl.Date:
        vtype_df = vtype_df.with_columns(pl.col("date").cast(pl.Date))
    print(f"  候选: {vtype_df.height}只, {vtype_df['date'].n_unique()}天")

    # 2. 加载收盘价计算T+5收益
    print("\n[2] 加载收盘价计算T+5收益...")
    symbols = set(vtype_df["symbol"].to_list())
    min_d = vtype_df["date"].min()
    max_d = vtype_df["date"].max() + timedelta(days=15)
    closes = load_closes(symbols, min_d, max_d)
    print(f"  收盘价: {closes.height}行")

    closes = closes.sort(["symbol", "date"])
    closes = closes.with_columns(
        pl.col("close").shift(-5).over("symbol").alias("close_t5")
    )

    # join计算T+5收益
    candidates = vtype_df.select(["date", "symbol", "rank", "score"]).join(
        closes.select(["date", "symbol", "close", "close_t5"]),
        on=["date", "symbol"], how="inner"
    )
    candidates = candidates.with_columns(
        ((pl.col("close_t5") - pl.col("close")) / pl.col("close")).alias("ret_t5")
    )
    candidates = candidates.filter(pl.col("ret_t5").is_not_null())
    print(f"  有效候选(T+5可计算): {candidates.height}只")

    # 3. 定义真反转和假反转
    true_rev = candidates.filter(pl.col("ret_t5") > 0.05)
    false_rev = candidates.filter(pl.col("ret_t5") < -0.05)
    print(f"\n[3] 样本定义:")
    t_mean_ret = true_rev["ret_t5"].mean() if true_rev.height > 0 else None
    f_mean_ret = false_rev["ret_t5"].mean() if false_rev.height > 0 else None
    print(f"  真反转(T+5>5%): {true_rev.height}只, 均值{t_mean_ret:.2%}" if t_mean_ret else f"  真反转: {true_rev.height}只")
    print(f"  假反转(T+5<-5%): {false_rev.height}只, 均值{f_mean_ret:.2%}" if f_mean_ret else f"  假反转: {false_rev.height}只")

    if true_rev.height < 20 or false_rev.height < 20:
        print("  样本不足, 无法进行统计分析")
        return

    # 4. 加载CS数据
    print("\n[4] 加载CS日线+60min数据...")
    cs_daily = load_cs_daily(min_d - timedelta(days=15), max_d)
    cs_min60 = load_cs_min60(min_d - timedelta(days=15), max_d)
    print(f"  CS日线: {cs_daily.height}行, 列: {len(cs_daily.columns)}")
    print(f"  CS60min: {cs_min60.height}行, 列: {len(cs_min60.columns)}")

    # 合并日线和60min数据
    if cs_min60.height > 0:
        cs_all = cs_daily.join(cs_min60, on=["symbol", "date"], how="left", suffix="_m60")
        print(f"  合并后: {cs_all.height}行, 列: {len(cs_all.columns)}")
    else:
        cs_all = cs_daily

    # 5. 计算因子状态变化
    print("\n[5] 计算拐点前后因子状态变化...")

    # 关注的因子列表
    daily_factors = [c for c in cs_daily.columns if c in [
        "qd", "sd", "jqd", "jsd", "zd", "jzd",  # DXQR
        "zl1", "zl2", "zl3", "zl6", "zl12",  # ZLCC
        "rsi1", "rsi2", "rsi3", "k", "d", "j", "cci",  # RSI/KDJ/CCI
        "dif", "dea", "macd",  # MACD
        "pdi", "mdi", "adx",  # DMI
        "vol", "mavol5", "mavol35",  # VOL
        "ub", "lb", "mb", "band_width", "bb",  # BOLL
    ]]
    min60_factors = [c for c in cs_min60.columns if c.startswith("m_") and c in [
        "m_qd", "m_sd", "m_jsd", "m_jqd", "m_zd", "m_jzd",  # 60min DXQR
        "m_zl1", "m_zl2", "m_zl3", "m_zl6", "m_zl12",  # 60min ZLCC
        "m_rsi1", "m_rsi2", "m_rsi3", "m_k", "m_d", "m_j", "m_cci",
        "m_dif", "m_dea", "m_macd", "m_vol", "m_mavol5", "m_mavol35",
    ]]
    all_factors = daily_factors + min60_factors

    print(f"  日线因子({len(daily_factors)}): {daily_factors[:10]}...")
    print(f"  60min因子({len(min60_factors)}): {min60_factors[:10]}...")

    # 对真反转和假反转, 分别计算拐点当天和前5天的因子值
    def compute_factor_changes(samples: pl.DataFrame, cs_df: pl.DataFrame, label: str) -> pl.DataFrame:
        """计算每个样本在拐点当天和前5天的因子值及变化"""
        if samples.is_empty() or cs_df.is_empty():
            return pl.DataFrame()

        available = [c for c in all_factors if c in cs_df.columns]
        if not available:
            return pl.DataFrame()

        # 获取每个symbol在拐点当天和前5天的因子值
        cs_sorted = cs_df.sort(["symbol", "date"])
        for factor in available:
            cs_sorted = cs_sorted.with_columns([
                pl.col(factor).shift(1).over("symbol").alias(f"{factor}_prev1"),
                pl.col(factor).shift(3).over("symbol").alias(f"{factor}_prev3"),
                pl.col(factor).shift(5).over("symbol").alias(f"{factor}_prev5"),
            ])

        # join到样本
        result = samples.select(["date", "symbol", "ret_t5"]).join(
            cs_sorted,
            on=["date", "symbol"],
            how="inner"
        )
        return result

    true_changes = compute_factor_changes(true_rev, cs_all, "真反转")
    false_changes = compute_factor_changes(false_rev, cs_all, "假反转")

    print(f"\n  真反转因子数据: {true_changes.height}行")
    print(f"  假反转因子数据: {false_changes.height}行")

    # 6. 统计分析: 真反转vs假反转的因子状态变化差异
    print("\n[6] 因子状态变化差异分析 (真反转 vs 假反转):")
    print(f"{'因子':<12} {'真反转均值':>12} {'假反转均值':>12} {'差异':>10} {'区分度':>8}")
    print("-" * 60)

    results = []
    for factor in all_factors:
        col_today = factor
        col_prev1 = f"{factor}_prev1"
        col_prev5 = f"{factor}_prev5"

        if col_today not in true_changes.columns or col_prev1 not in true_changes.columns:
            continue

        # 变化量: today - prev1 (1天变化)
        true_delta = (true_changes[col_today] - true_changes[col_prev1]).drop_nulls()
        false_delta = (false_changes[col_today] - false_changes[col_prev1]).drop_nulls()

        if true_delta.len() < 10 or false_delta.len() < 10:
            continue

        t_mean = true_delta.mean()
        f_mean = false_delta.mean()
        diff = t_mean - f_mean
        # 区分度: 归一化的均值差
        pooled_std = ((true_delta.std() + false_delta.std()) / 2)
        discrim = abs(diff) / pooled_std if pooled_std and pooled_std > 0 else 0

        results.append({
            "factor": factor,
            "true_mean": t_mean,
            "false_mean": f_mean,
            "diff": diff,
            "discrim": discrim,
        })

    # 按区分度排序
    results.sort(key=lambda x: x["discrim"], reverse=True)

    for r in results[:15]:
        print(f"{r['factor']:<12} {r['true_mean']:>12.4f} {r['false_mean']:>12.4f} {r['diff']:>+10.4f} {r['discrim']:>8.3f}")

    # 7. 方向翻转分析
    print("\n[7] 方向翻转分析 (前1天→今天):")
    print(f"{'因子':<12} {'真反转上升%':>12} {'假反转上升%':>12} {'差异':>10}")
    print("-" * 50)

    flip_results = []
    for factor in all_factors:
        col_today = factor
        col_prev1 = f"{factor}_prev1"

        if col_today not in true_changes.columns:
            continue

        # 上升比例
        true_up = ((true_changes[col_today] > true_changes[col_prev1]).mean())
        false_up = ((false_changes[col_today] > false_changes[col_prev1]).mean())

        if true_up is None or false_up is None:
            continue

        diff = true_up - false_up
        flip_results.append({
            "factor": factor,
            "true_up": true_up,
            "false_up": false_up,
            "diff": diff,
        })

    flip_results.sort(key=lambda x: abs(x["diff"]), reverse=True)

    for r in flip_results[:15]:
        print(f"{r['factor']:<12} {r['true_up']*100:>11.1f}% {r['false_up']*100:>11.1f}% {r['diff']*100:>+9.1f}%")

    # 8. 总结
    print("\n[8] 研究结论:")
    print("  最具区分度的因子(变化量):")
    for r in results[:5]:
        direction = "↑" if r["diff"] > 0 else "↓"
        print(f"    {r['factor']}: 真反转{direction}更明显 (区分度={r['discrim']:.3f})")

    print("\n  最具区分度的因子(方向翻转):")
    for r in flip_results[:5]:
        direction = "更倾向上升" if r["diff"] > 0 else "更倾向下降"
        print(f"    {r['factor']}: 真反转{direction} (差异={r['diff']*100:+.1f}%)")


if __name__ == "__main__":
    main()
