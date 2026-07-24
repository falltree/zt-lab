#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DataHub - 数据统一入口（工业级流式分块版）
核心思想：按月流式分块 + 严格内存控制 + 60分钟全流程打通
"""
import sys
import argparse
from datetime import date, datetime
from pathlib import Path
import time

from core.logger import Logger
from core.state_manager import StateManager
from core.snapshot import Snapshot
from engines.raw.raw_engine import RawEngine
from engines.factors.factor_engine import FactorEngine
from engines.cs.cs_engine import CSEngine
from engines.universe.universe_engine import UniverseEngine
from engines.market_state.market_state_engine import MarketStateEngine
import polars as pl

logger = Logger.get_logger("datahub", "datahub")

def format_duration(seconds):
    """格式化时间显示"""
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:.0f}h {minutes:.0f}m {secs:.2f}s"
    elif minutes > 0:
        return f"{minutes:.0f}m {secs:.2f}s"
    else:
        return f"{secs:.2f}s"


class DataHub:
    """数据统一入口 - 工业级流式分块实现"""

    @staticmethod
    def _rebuild_freq_pipeline(freq: str) -> bool:
        """
        重建单频率全流程（raw → factor → cs）

        Args:
            freq: 'daily' 或 'min60'

        Returns:
            是否成功
        """
        logger.info(f"\n{'=' * 80}")
        logger.info(f"REBUILDING {freq.upper()} FULL PIPELINE")
        logger.info(f"{'=' * 80}")

        total_start = time.time()

        # 1. 重建原始数据
        logger.info(f"\n[1/3] Rebuilding {freq} raw data...")
        raw_start = time.time()
        if freq == "daily":
            success = RawEngine.rebuild_daily(force=True)
        else:
            success = RawEngine.rebuild_min60(force=True)
        raw_duration = time.time() - raw_start
        logger.info(f"✓ {freq} raw rebuilt in {format_duration(raw_duration)}")

        if not success:
            logger.error(f"{freq} raw rebuild failed")
            return False

        # 2. 重建因子
        logger.info(f"\n[2/3] Rebuilding {freq} factors...")
        factor_start = time.time()
        if freq == "daily":
            success = FactorEngine.rebuild_daily(force=True)
        else:
            success = FactorEngine.rebuild_min60(force=True)
        factor_duration = time.time() - factor_start
        logger.info(f"✓ {freq} factors rebuilt in {format_duration(factor_duration)}")

        if not success:
            logger.error(f"{freq} factor rebuild failed")
            return False

        # 3. 重建横截面
        logger.info(f"\n[3/3] Rebuilding {freq} CS...")
        cs_start = time.time()
        if freq == "daily":
            success = CSEngine.rebuild_daily(force=True)
        else:
            success = CSEngine.rebuild_min60(force=True)
        cs_duration = time.time() - cs_start
        logger.info(f"✓ {freq} CS rebuilt in {format_duration(cs_duration)}")

        if not success:
            logger.error(f"{freq} CS rebuild failed")
            return False

        total_duration = time.time() - total_start
        logger.info(f"\n✓ {freq.upper()} FULL PIPELINE COMPLETE!")
        logger.info(f"  Raw: {format_duration(raw_duration)}")
        logger.info(f"  Factors: {format_duration(factor_duration)}")
        logger.info(f"  CS: {format_duration(cs_duration)}")
        logger.info(f"  Total: {format_duration(total_duration)}")
        return True

    @staticmethod
    def _rebuild_factors_only(freq: str) -> bool:
        """
        只重建因子缓存（不重建 raw 和 CS）

        Args:
            freq: 'daily' 或 'min60'

        Returns:
            是否成功
        """
        logger.info(f"\n{'=' * 80}")
        logger.info(f"REBUILDING {freq.upper()} FACTORS ONLY (Raw & CS preserved)")
        logger.info(f"{'=' * 80}")

        # 重建因子
        logger.info(f"\n[1/1] Rebuilding {freq} factors...")
        if freq == "daily":
            success = FactorEngine.rebuild_daily(force=True)
        else:
            success = FactorEngine.rebuild_min60(force=True)

        if not success:
            logger.error(f"{freq} factor rebuild failed")
            return False

        logger.info(f"\n✓ {freq.upper()} FACTORS REBUILD COMPLETE!")
        return True

    @staticmethod
    def _rebuild_cs_only(freq: str) -> bool:
        """
        只重建 CS 缓存（不重建 raw 和 factor）

        Args:
            freq: 'daily' 或 'min60'

        Returns:
            是否成功
        """
        logger.info(f"\n{'=' * 80}")
        logger.info(f"REBUILDING {freq.upper()} CS ONLY (Raw & Factors preserved)")
        logger.info(f"{'=' * 80}")

        # 重建横截面
        logger.info(f"\n[1/1] Rebuilding {freq} CS...")
        if freq == "daily":
            success = CSEngine.rebuild_daily(force=True)
        else:
            success = CSEngine.rebuild_min60(force=True)

        if not success:
            logger.error(f"{freq} CS rebuild failed")
            return False

        logger.info(f"\n✓ {freq.upper()} CS REBUILD COMPLETE!")
        return True

    @staticmethod
    def _rebuild_factor_cs(freq: str) -> bool:
        """
        重建因子和 CS 缓存（不重建 raw）

        Args:
            freq: 'daily' 或 'min60'

        Returns:
            是否成功
        """
        logger.info(f"\n{'=' * 80}")
        logger.info(f"REBUILDING {freq.upper()} FACTORS + CS (Raw preserved)")
        logger.info(f"{'=' * 80}")

        total_start = time.time()

        # 1. 重建因子
        logger.info(f"\n[1/2] Rebuilding {freq} factors...")
        factor_start = time.time()
        if freq == "daily":
            success = FactorEngine.rebuild_daily(force=True)
        else:
            success = FactorEngine.rebuild_min60(force=True)
        factor_duration = time.time() - factor_start
        logger.info(f"✓ {freq} factors rebuilt in {format_duration(factor_duration)}")

        if not success:
            logger.error(f"{freq} factor rebuild failed")
            return False

        # 2. 重建横截面
        logger.info(f"\n[2/2] Rebuilding {freq} CS...")
        cs_start = time.time()
        if freq == "daily":
            success = CSEngine.rebuild_daily(force=True)
        else:
            success = CSEngine.rebuild_min60(force=True)
        cs_duration = time.time() - cs_start
        logger.info(f"✓ {freq} CS rebuilt in {format_duration(cs_duration)}")

        if not success:
            logger.error(f"{freq} CS rebuild failed")
            return False

        total_duration = time.time() - total_start
        logger.info(f"\n✓ {freq.upper()} FACTORS + CS REBUILD COMPLETE!")
        logger.info(f"  Factors: {format_duration(factor_duration)}")
        logger.info(f"  CS: {format_duration(cs_duration)}")
        logger.info(f"  Total: {format_duration(total_duration)}")
        return True
    
    @staticmethod
    def update(freq: str = "all"):
        """
        增量更新数据
        
        Args:
            freq: 更新频率，"daily"（仅日线）、"min60"（仅60分钟）、"all"（默认，都更新）
        """
        logger.info("=" * 80)
        logger.info(f"Starting DataHub update ({freq.upper()})")
        logger.info("=" * 80)
        
        # 加载状态
        StateManager.load()
        
        # 更新原始数据
        if freq in ["all", "daily"]:
            logger.info("\n[1/3] Updating raw daily...")
            if not RawEngine.update_daily():
                logger.error("Raw daily update failed")
                return False
        
        if freq in ["all", "min60"]:
            logger.info("\n[1/3] Updating raw min60...")
            if not RawEngine.update_min60():
                logger.error("Raw min60 update failed")
                return False
        
        # 构建股票元数据 (force=True: 每次update都重建，确保新上市股票被正确识别)
        logger.info("\n[2/4] Building symbol metadata...")
        UniverseEngine.build_symbol_metadata(force=True)

        from engines.universe.symbol_name_map import SymbolNameMap
        SymbolNameMap.rebuild()
        logger.info("Symbol name map rebuilt")
        
        # 更新日线（factor + cs）
        if freq in ["all", "daily"]:
            logger.info("\n[3/4] Updating daily pipeline...")
            if not FactorEngine.update_daily():
                logger.error("Daily factor update failed")
                return False
            if not CSEngine.update_daily():
                logger.error("Daily CS update failed")
                return False
        
        # 更新60分钟（factor + cs）
        if freq in ["all", "min60"]:
            logger.info("\n[3/4] Updating min60 pipeline...")
            if not FactorEngine.update_min60():
                logger.error("Min60 factor update failed")
                return False
            if not CSEngine.update_min60():
                logger.error("Min60 CS update failed")
                return False
        
        # 更新市场状态快照 (Tradability Layer)
        logger.info("\n[4/4] Updating market state snapshots...")
        ms_result = MarketStateEngine.build_incremental()
        if not ms_result:
            logger.warning("Market state update failed (non-fatal)")

        # 报告Market State状态（无论是否更新都报告）
        raw_latest = MarketStateEngine._get_latest_raw_date()
        if raw_latest:
            snap = MarketStateEngine.load_snapshot(raw_latest)
            if snap is not None and not snap.is_empty():
                n_total = snap.height
                n_suspend = snap.filter(pl.col("is_suspend")).height
                n_limit_up = snap.filter(pl.col("is_limit_up")).height
                n_untradable = snap.filter(pl.col("is_untradable_limit_up")).height
                n_tradable = snap.filter(pl.col("universe_flag")).height
                universe = UniverseEngine.build_production_universe(target_date=raw_latest)
                logger.info(f"\n{'='*60}")
                logger.info(f"  Market State Report ({raw_latest})")
                logger.info(f"{'='*60}")
                logger.info(f"    Total symbols:    {n_total}")
                logger.info(f"    Suspended:        {n_suspend}")
                logger.info(f"    Limit up:         {n_limit_up} (untradable 一字板: {n_untradable})")
                logger.info(f"    Tradable:         {n_tradable}")
                logger.info(f"    Production universe: {len(universe)} (after ST/新股/流动性 filter)")
                logger.info(f"{'='*60}")
            else:
                logger.warning(f"Market state snapshot not available for {raw_latest}")
        else:
            logger.warning("No raw data available for market state report")

        # 验证
        logger.info("\nValidating data...")
        if freq == "daily":
            RawEngine.validate("daily")
        elif freq == "min60":
            RawEngine.validate("min60")
        else:
            RawEngine.validate("daily")
        
        # 保存状态
        StateManager.set_last_update("datahub", date.today().isoformat())
        StateManager.save()
        
        logger.info("\n" + "=" * 80)
        logger.info("DataHub update completed successfully!")
        logger.info("=" * 80)
        return True
    
    @staticmethod
    def rebuild(layer: str = "all", freq: str = "daily"):
        """
        分层重建数据 - 工业级流式分块

        Args:
            layer: 数据层级
                - 'all': 重建全流程 (raw → factor → cs)
                - 'raw': 只重建原始数据
                - 'factor': 只重建因子缓存
                - 'cs': 只重建横截面缓存
                - 'factor_cs': 重建因子 + CS 缓存（不重建 raw）
            freq: 数据频率
                - 'daily': 日线数据
                - 'min60': 60分钟数据

        示例:
            DataHub.rebuild("all", "daily")      # 重建日线全流程
            DataHub.rebuild("factor", "daily")    # 只重建日线因子
            DataHub.rebuild("cs", "daily")        # 只重建日线 CS
            DataHub.rebuild("factor_cs", "daily") # 重建日线因子 + CS
        """
        logger.info("=" * 80)
        logger.info(f"Starting DataHub rebuild: layer={layer}, freq={freq}")
        logger.info("=" * 80)

        # 加载状态
        StateManager.load()

        overall_success = True

        freqs = ["daily", "min60"] if freq == "all" else [freq]

        for f in freqs:
            # 全流程重建
            if layer == "all":
                if not DataHub._rebuild_freq_pipeline(f):
                    overall_success = False

            # 只重建原始数据
            elif layer == "raw":
                logger.info(f"\n{'=' * 80}")
                logger.info(f"REBUILDING {f.upper()} RAW DATA ONLY")
                logger.info(f"{'=' * 80}")
                if f == "daily":
                    success = RawEngine.rebuild_daily(force=True)
                else:
                    success = RawEngine.rebuild_min60(force=True)
                if not success:
                    logger.error(f"{f} raw rebuild failed")
                    overall_success = False

            # 只重建因子缓存
            elif layer == "factor":
                if not DataHub._rebuild_factors_only(f):
                    overall_success = False

            # 只重建 CS 缓存
            elif layer == "cs":
                if not DataHub._rebuild_cs_only(f):
                    overall_success = False

            # 重建因子 + CS（不重建 raw）
            elif layer == "factor_cs":
                if not DataHub._rebuild_factor_cs(f):
                    overall_success = False

            else:
                logger.error(f"Unknown layer: {layer}")
                return False

        # symbol map 构建（仅在日线相关操作时）
        if "daily" in freqs and layer in ["all", "factor_cs"]:
            logger.info("\nBuilding symbol map...")
            try:
                result = UniverseEngine.build_symbol_metadata(force=True)
                if result is not None and not result.is_empty():
                    logger.info(f"✓ Symbol metadata built: {len(result)} symbols")
                else:
                    logger.warning("Symbol metadata build returned empty")
            except Exception as e:
                logger.warning(f"Symbol metadata build failed: {e}")

        # market state 快照重建（仅在日线相关操作时）
        if "daily" in freqs and layer in ["all", "raw", "factor_cs"]:
            logger.info("\nBuilding market state snapshots...")
            try:
                ms_result = MarketStateEngine.build_incremental()
                if ms_result:
                    logger.info("✓ Market state snapshots built")
                else:
                    logger.warning("Market state build failed (non-fatal)")
            except Exception as e:
                logger.warning(f"Market state build failed: {e}")

        # 保存状态
        StateManager.set_last_update("datahub", date.today().isoformat())
        StateManager.save()

        logger.info("\n" + "=" * 80)
        if overall_success:
            logger.info("DataHub rebuild completed successfully!")
        else:
            logger.warning("DataHub rebuild completed with some issues")
        logger.info("=" * 80)
        return overall_success
    
    @staticmethod
    def check():
        """检查数据状态"""
        logger.info("=" * 80)
        logger.info("DataHub Status Check")
        logger.info("=" * 80)
        
        StateManager.load()
        
        print("\nLast Updates:")
        for key in ["raw_daily", "raw_min60", "factor_daily", "factor_min60", "cs_daily", "cs_min60", "datahub"]:
            last_update = StateManager.get_last_update(key)
            print(f"  {key:15s}: {last_update or 'Never'}")
        
        print("\nValidation:")
        RawEngine.validate("daily")
        RawEngine.validate("min60")
        
        return True
    
    @staticmethod
    def status():
        """显示状态（同check）"""
        return DataHub.check()
    
    @staticmethod
    def repair():
        """修复数据 - 重建所有"""
        logger.info("=" * 80)
        logger.info("DataHub Repair")
        logger.info("=" * 80)
        logger.info("Rebuilding all data as repair...")
        return DataHub.rebuild("all")

    @staticmethod
    def snapshot_create(layer: str, freq: str = None, description: str = ""):
        snapshot_name = Snapshot.create(layer, freq, description)
        if snapshot_name:
            print(f"✅ Snapshot created: {snapshot_name}")
            return True
        else:
            print(f"❌ Failed to create snapshot for {layer}_{freq}")
            return False

    @staticmethod
    def snapshot_list(layer: str = None, freq: str = None):
        snapshots = Snapshot.list_snapshots(layer, freq)
        if not snapshots:
            print("No snapshots found.")
            return True

        print(f"\n{'Name':<45} {'Layer':<10} {'Freq':<10} {'Size':<10} {'Description'}")
        print("-" * 100)
        for s in snapshots:
            layer = s.get('layer', '')
            freq = s.get('freq', '')
            desc = s.get('description', '')
            print(f"{s['name']:<45} {layer:<10} {freq:<10} {s['size_mb']+'MB':<10} {desc}")

        total_mb = sum(float(s['size_mb']) for s in snapshots)
        print(f"\nTotal: {len(snapshots)} snapshots, {total_mb:.1f} MB")
        return True

    @staticmethod
    def snapshot_delete(snapshot_name: str):
        if Snapshot.delete(snapshot_name):
            print(f"✅ Deleted snapshot: {snapshot_name}")
            return True
        else:
            print(f"❌ Failed to delete snapshot: {snapshot_name}")
            return False

    @staticmethod
    def snapshot_restore(snapshot_name: str):
        print(f"⚠️  WARNING: This will replace current data with snapshot {snapshot_name}")
        confirm = input("Type 'yes' to confirm: ")
        if confirm != "yes":
            print("Cancelled.")
            return False

        if Snapshot.restore(snapshot_name):
            print(f"✅ Restored snapshot: {snapshot_name}")
            return True
        else:
            print(f"❌ Failed to restore snapshot: {snapshot_name}")
            return False

    @staticmethod
    def query(layer: str, freq: str, date_str: str, stock_prefix: str = None, n: int = 1) -> bool:
        """查询数据 - 只读层
        支持单日期：20260520
        支持日期范围：20260520-20260522
        """
        import random
        from datetime import date as dt_date, timedelta
        from core.path_guard import PathGuard
        import polars as pl
        
        # 解析日期
        target_dates = []
        try:
            if '-' in date_str:
                # 日期范围格式：20260520-20260522
                start_str, end_str = date_str.split('-', 1)
                
                def parse_single_date(s):
                    if len(s) == 8:
                        return dt_date(int(s[:4]), int(s[4:6]), int(s[6:8]))
                    else:
                        return dt_date.fromisoformat(s)
                
                start_date = parse_single_date(start_str)
                end_date = parse_single_date(end_str)
                
                # 生成日期列表
                current = start_date
                while current <= end_date:
                    target_dates.append(current)
                    current += timedelta(days=1)
                
                if not target_dates:
                    print(f"❌ 日期范围无效: {date_str}")
                    return False
            else:
                # 单日期
                if len(date_str) == 8:
                    target_date = dt_date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
                else:
                    target_date = dt_date.fromisoformat(date_str)
                target_dates = [target_date]
        except ValueError as e:
            print(f"❌ 日期格式错误: {date_str}，请使用YYYYMMDD或YYYYMMDD-YYYYMMDD格式")
            return False
        
        # 确定要加载的分区
        partitions = set()
        for d in target_dates:
            partitions.add((d.year, d.month))
        
        # 加载所有需要的分区
        # min60用datetime，daily用date
        time_col = "datetime" if freq == "min60" else "date"
        df = pl.DataFrame()
        
        for year, month in sorted(partitions):
            # 确定数据路径
            if layer == "raw":
                data_path = Path(PathGuard.get_raw_path(freq)) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            elif layer == "factor":
                data_path = Path(PathGuard.get_factor_path(freq)) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            elif layer == "cs":
                data_path = Path(PathGuard.get_cs_path(freq)) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            else:
                print(f"❌ 未知层级: {layer}")
                return False
            
            if not data_path.exists():
                continue
            
            # Lazy scan + predicate pushdown
            df_part = pl.scan_parquet(data_path)
            
            if time_col == "date":
                df_part = df_part.filter(pl.col("date").is_in(target_dates))
            else:
                df_part = df_part.filter(pl.col("datetime").dt.date().is_in(target_dates))
            
            df_part = df_part.collect()
            if len(df_part) > 0:
                df = pl.concat([df, df_part], rechunk=True)
        
        if len(df) == 0:
            print(f"❌ 无数据: {layer} {freq} {date_str}")
            return False
        
        # 解析股票前缀，随机抽取
        prefixes = stock_prefix.split(",") if stock_prefix else None
        all_symbols = df["symbol"].unique().to_list()
        
        if prefixes:
            matched = [s for s in all_symbols if any(str(s).startswith(p) for p in prefixes)]
        else:
            matched = all_symbols
        
        if not matched:
            print(f"❌ 无匹配股票 (前缀: {stock_prefix})")
            return False
        
        selected = random.sample(matched, min(n, len(matched)))
        
        # RAW查询
        if layer == "raw":
            for sym in selected:
                sub = df.filter(pl.col("symbol") == sym).sort(time_col)
                print(f"\n{'='*80}")
                print(f"  {sym} - {layer.upper()} {freq.upper()} {date_str}")
                print(f"{'='*80}")
                print(sub.select(["symbol", time_col, "open", "high", "low", "close", "volume", "amount"]))
        
        # FACTOR / CS 查询
        else:
            # 自动识别因子列
            ignore_cols = {"symbol", "date", "datetime", "year", "month"}
            factor_cols = [c for c in df.columns if c not in ignore_cols]
            
            # 判断是小数位数：daily/min60显示2位，cs显示4位
            decimal_places = 2 if freq == "daily" or freq == "min60" else 4
            fmt_str = f"{{:.{decimal_places}f}}"
            
            is_multi_date = len(target_dates) > 1
            
            if freq == "min60" and not is_multi_date:
                # min60：单个日期，显示多只股票的多时间点
                print(f"\n{'='*80}")
                print(f"  {layer.upper()} {freq.upper()} {date_str} - 股票: {', '.join(selected)}")
                print(f"{'='*80}")
                
                for sym in selected:
                    sub = df.filter(pl.col("symbol") == sym).sort(time_col)
                    times = sub[time_col].to_list()
                    n_bars = min(4, len(times))
                    
                    # 显示每个股票的时间点
                    print(f"\n  {sym}:")
                    header = f"  {'因子':<15}" + "".join(f"  {str(t)[11:16]:>12}" for t in times[:n_bars])
                    print(header)
                    print(f"  {'-'*15}" + "".join(f"  {'-'*12}" for _ in range(n_bars)))
                    
                    for col in factor_cols:
                        vals = sub[col].to_list()[:n_bars]
                        row = f"  {col:<15}"
                        for v in vals:
                            if v is not None and not (isinstance(v, float) and (v != v)):
                                row += f"  {fmt_str.format(float(v)):>12}"
                            else:
                                row += f"  {'NaN':>12}"
                        print(row)
                    print()
            
            elif not is_multi_date:
                # daily单日期：多个股票并列显示
                print(f"\n{'='*80}")
                print(f"  {layer.upper()} {freq.upper()} {date_str} - 股票: {', '.join(selected)}")
                print(f"{'='*80}")
                
                # 分组显示，每组最多4个股票
                for group_start in range(0, len(selected), 4):
                    group = selected[group_start:group_start+4]
                    
                    # 打印表头
                    header = f"  {'因子':<15}"
                    for sym in group:
                        header += f"  {sym:>12}"
                    print(header)
                    print(f"  {'-'*15}" + "".join(f"  {'-'*12}" for _ in group))
                    
                    # 打印因子行
                    for col in factor_cols:
                        row = f"  {col:<15}"
                        for sym in group:
                            sub = df.filter((pl.col("symbol") == sym))
                            if len(sub) > 0:
                                val = sub[col][0]
                                if val is not None and not pl.Series([val]).is_null()[0]:
                                    row += f"  {fmt_str.format(float(val)):>12}"
                                else:
                                    row += f"  {'NaN':>12}"
                            else:
                                row += f"  {'N/A':>12}"
                        print(row)
                    
                    # 空行分隔组
                    if group_start + 4 < len(selected):
                        print()
            else:
                # 多个日期：每个股票单独表格，多日期并列
                for sym in selected:
                    sub = df.filter(pl.col("symbol") == sym).sort(time_col)
                    sym_dates = sub[time_col].unique().to_list() if time_col == "date" else sub[time_col].dt.date().unique().to_list()
                    sym_dates.sort()
                    
                    print(f"\n{'='*80}")
                    print(f"  {sym} - {layer.upper()} {freq.upper()} {date_str}")
                    print(f"{'='*80}")
                    
                    # 分组显示日期，每组最多4个
                    for date_group_start in range(0, len(sym_dates), 4):
                        date_group = sym_dates[date_group_start:date_group_start+4]
                        
                        # 打印表头
                        header = f"  {'因子':<15}"
                        for d in date_group:
                            date_display = d.strftime("%Y-%m-%d") if isinstance(d, dt_date) else str(d)[:10]
                            header += f"  {date_display:>12}"
                        print(header)
                        print(f"  {'-'*15}" + "".join(f"  {'-'*12}" for _ in date_group))
                        
                        # 打印因子行
                        for col in factor_cols:
                            row = f"  {col:<15}"
                            for d in date_group:
                                if time_col == "date":
                                    sub_date = sub.filter(pl.col("date") == d)
                                else:
                                    sub_date = sub.filter(pl.col("datetime").dt.date() == d)
                                
                                if len(sub_date) > 0:
                                    val = sub_date[col][0]
                                    if val is not None and not pl.Series([val]).is_null()[0]:
                                        row += f"  {fmt_str.format(float(val)):>12}"
                                    else:
                                        row += f"  {'NaN':>12}"
                                else:
                                    row += f"  {'N/A':>12}"
                            print(row)
                        
                        # 空行分隔组
                        if date_group_start + 4 < len(sym_dates):
                            print()
        
        return True

    # ==================== Index Ecology Commands ====================

    @staticmethod
    def rebuild_index(layer: str = "all") -> bool:
        """重建指数数据（raw → factor → market_features → rotation → RS矩阵 → market_style → index_meta）"""
        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.ecology.index_factor_engine import IndexFactorEngine
        from engines.ecology.rs_matrix import RSMatrixEngine
        from engines.ecology.market_feature_engine import MarketFeatureEngine
        from engines.ecology.rotation_engine import RotationEngine
        from engines.ecology.market_style_engine import MarketStyleEngine
        from engines.ecology.index_classifier import build_full_registry

        print(f"\n{'='*70}")
        print(f" Index Ecology Rebuild — layer={layer}")
        print(f"{'='*70}")

        t0 = time.time()

        if layer in ("all", "raw"):
            print(f"\n  [1/7] Rebuilding index raw data...")
            result = IndexRawEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ Index raw rebuild failed: {result.get('message')}")
                return False
            print(f"  ✓ Index raw: {result['n_indices']} indices, "
                  f"{result['n_rows']} rows, {result['date_range'][0]} ~ {result['date_range'][1]}")

        if layer in ("all", "meta"):
            print(f"\n  [2/7] Building index metadata...")
            catalog = IndexRawEngine.load_index_catalog()
            n_classified = len(build_full_registry(catalog))
            print(f"  ✓ Index meta: {n_classified} indices classified")
            DataHub._save_index_meta()

        if layer in ("all", "factor"):
            print(f"\n  [3/7] Rebuilding index factors...")
            result = IndexFactorEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ Index factor rebuild failed: {result.get('message')}")
                return False
            print(f"  ✓ Index factors: {result['n_indices']} indices, "
                  f"{result['n_factors']} factors, {result['n_rows']} rows")

        if layer in ("all", "market"):
            print(f"\n  [4/7] Rebuilding market features...")
            result = MarketFeatureEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ Market features rebuild failed: {result.get('message')}")
                return False
            print(f"  ✓ Market features: {result['n_indices']} indices, "
                  f"{result['n_rows']} rows, {result['date_range'][0]} ~ {result['date_range'][1]}")

        if layer in ("all", "rotation"):
            print(f"\n  [5/7] Rebuilding rotation data...")
            result = RotationEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ Rotation rebuild failed: {result.get('message')}")
                return False
            print(f"  ✓ Rotation: {result.get('n_rows', 0)} days, "
                  f"{result.get('date_range', ('N/A', 'N/A'))[0]} ~ "
                  f"{result.get('date_range', ('N/A', 'N/A'))[1]}")

        if layer in ("all", "rs_matrix"):
            print(f"\n  [6/7] Rebuilding RS matrix...")
            result = RSMatrixEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ RS matrix rebuild failed: {result.get('message')}")
                return False
            print(f"  ✓ RS matrix: {result['n_pairs']} pairs, "
                  f"{result['n_days']} days, {result['date_range'][0]} ~ {result['date_range'][1]}")

        if layer in ("all", "market_style"):
            print(f"\n  [7/7] Rebuilding market style V2...")
            result = MarketStyleEngine.rebuild()
            if result.get("status") != "ok":
                print(f"  ✗ Market style rebuild failed: {result.get('message')}")
            else:
                print(f"  ✓ Market style: {result['n_days']} days, "
                      f"{result['date_range'][0]} ~ {result['date_range'][1]}")

        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"  ✓ Index Ecology Rebuild complete ({format_duration(elapsed)})")
        print(f"{'='*70}")
        return True

    @staticmethod
    def _save_index_meta():
        """保存指数元数据到storage/raw/index_meta/"""
        from engines.ecology.index_classifier import INDEX_REGISTRY, build_full_registry
        from engines.ecology.index_raw_engine import IndexRawEngine
        from core.path_guard import PathGuard as PG
        import polars as pl

        catalog = IndexRawEngine.load_index_catalog()
        if catalog is not None:
            build_full_registry(catalog)

        meta_dir = PG.get_project_root() / "storage" / "raw" / "index_meta"
        PG.ensure_dir(meta_dir)

        rows = []
        for code, meta in INDEX_REGISTRY.items():
            rows.append({
                "index_code": code,
                "index_name": meta.name,
                "category": meta.category,
                "sub_category": meta.sub_category,
                "index_type": meta.index_type,
                "style": meta.style,
                "theme_tags": meta.theme_tags,
                "is_sector": meta.is_sector,
                "is_hunter_sensitive": meta.is_hunter_sensitive,
                "rs_role": meta.rs_role,
                "description": meta.description,
            })

        if rows:
            meta_df = pl.DataFrame(rows)
            PG.write_parquet(meta_df, meta_dir / "index_meta.parquet")

    @staticmethod
    def update_index() -> bool:
        """增量更新指数数据"""
        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.ecology.index_factor_engine import IndexFactorEngine
        from engines.ecology.rs_matrix import RSMatrixEngine
        from engines.ecology.market_feature_engine import MarketFeatureEngine
        from engines.ecology.rotation_engine import RotationEngine

        print(f"\n{'='*70}")
        print(f" Index Ecology Update")
        print(f"{'='*70}")

        t0 = time.time()

        print(f"\n  [1/5] Updating index raw data...")
        result = IndexRawEngine.update()
        print(f"  ✓ Index raw: {result.get('n_new_rows', 0)} new rows")

        print(f"\n  [2/5] Updating index factors...")
        result = IndexFactorEngine.update()
        print(f"  ✓ Index factors updated")

        print(f"\n  [3/5] Updating market features...")
        result = MarketFeatureEngine.update()
        print(f"  ✓ Market features updated")

        print(f"\n  [4/5] Updating rotation data...")
        result = RotationEngine.update()
        print(f"  ✓ Rotation updated")

        print(f"\n  [5/5] Updating RS matrix...")
        result = RSMatrixEngine.update()
        print(f"  ✓ RS matrix updated")

        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"  ✓ Index Ecology Update complete ({format_duration(elapsed)})")
        print(f"{'='*70}")
        return True

    @staticmethod
    def rebuild_metadata() -> bool:
        """重建全A股元数据（行业/概念/指数归属/大小盘分类/主题暴露度）"""
        from engines.ecology.metadata_engine import MetadataEngine
        from engines.ecology.theme_engine import ThemeEngine

        print(f"\n{'='*70}")
        print(f" Stock Metadata Rebuild")
        print(f"{'='*70}")

        t0 = time.time()

        print(f"\n  [1/3] Rebuilding stock metadata...")
        result = MetadataEngine.rebuild()
        if result.get("status") != "ok":
            print(f"  ✗ Metadata rebuild failed: {result.get('message')}")
            return False

        print(f"  ✓ 全A股: {result['n_stocks']} 只")
        print(f"  ✓ 行业归属: {result['n_industries']} 条")
        print(f"  ✓ 概念归属: {result['n_concepts']} 条")
        print(f"  ✓ 指数成分: {result['n_index_members']} 条")

        print(f"\n  [2/3] Rebuilding theme exposure...")
        theme_result = ThemeEngine.rebuild()
        if theme_result.get("status") != "ok":
            print(f"  ✗ Theme rebuild failed: {theme_result.get('message')}")
        else:
            print(f"  ✓ 主题暴露度: {theme_result['n_stocks']} 只股票, {theme_result['n_themes']} 个主题")

        print(f"\n  [3/3] Rebuilding meta factors...")
        try:
            from engines.ecology.meta_factor_engine import MetaFactorEngine
            mf_result = MetaFactorEngine.rebuild()
            if mf_result.get("success", False):
                print(f"  ✓ Meta因子: {mf_result.get('n_rows', 0)} 行, {mf_result.get('n_factors', 0)} 个因子")
            else:
                print(f"  ✗ Meta因子重建失败: {mf_result.get('error', 'unknown')}")
        except Exception as e:
            print(f"  ✗ Meta因子重建异常: {e}")

        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"  ✓ Metadata Rebuild complete ({format_duration(elapsed)})")
        print(f"{'='*70}")
        return True

    @staticmethod
    def query_index(index_code: str, date_str: str = None,
                    show_rs: bool = False, show_risk: bool = False,
                    show_rotation: bool = False, show_hot: bool = False) -> bool:
        """查询指数数据"""
        from engines.ecology.index_classifier import (
            INDEX_REGISTRY, get_indices_by_category, get_indices_by_type,
            RS_PAIRS, get_sector_clusters,
        )
        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.ecology.rs_matrix import RSMatrixEngine

        if show_rs:
            signals = RSMatrixEngine.get_latest_signals()
            if not signals:
                print("  ✗ RS矩阵数据不可用，请先运行 dh rebuild-index")
                return False
            print(f"\n{'='*70}")
            print(f" RS Matrix Signals — {signals.get('date', 'N/A')}")
            print(f"{'='*70}")
            for pair_name, data in signals.get("signals", {}).items():
                pair_info = RS_PAIRS.get(pair_name, ("?", "?", pair_name))
                desc = pair_info[2] if len(pair_info) > 2 else pair_name
                val = data.get("value", 0)
                zs = data.get("zscore", 0)
                trend = data.get("trend", 0)
                accel = data.get("accel", 0)
                bar_len = int(min(30, max(-30, zs * 10)))
                bar = "█" * abs(bar_len) if bar_len > 0 else "░" * abs(bar_len)
                direction = "↑" if trend > 0 else "↓" if trend < 0 else "→"
                print(f"  {desc:<25} RS={val:.4f}  z={zs:+.2f}  {direction}  {bar}")
            return True

        if show_risk:
            risk_vector = RSMatrixEngine.get_risk_vector(date_str)
            if not risk_vector:
                print("  ✗ 风险偏好数据不可用，请先运行 dh rebuild-index")
                return False
            print(f"\n{'='*70}")
            print(f" Risk Appetite Vector — {date_str or 'latest'}")
            print(f"{'='*70}")
            for name, val in risk_vector.items():
                bar_len = int(min(30, max(0, (val + 3) * 5)))
                bar = "█" * bar_len
                print(f"  {name:<25} {val:+.4f}  {bar}")
            return True

        if show_rotation:
            from engines.ecology.rotation_engine import RotationEngine

            for rot_type in ["industry", "concept"]:
                rot_df = RotationEngine.get_latest_rotation(rotation_type=rot_type)
                if rot_df is None or rot_df.is_empty():
                    print(f"  ✗ {rot_type}轮动数据不可用，请先运行 dh rebuild-index")
                    continue

                row = rot_df.row(0, named=True)
                print(f"\n{'='*70}")
                print(f" Sector Rotation — {rot_type.upper()} — {row.get('date', 'N/A')}")
                print(f"{'='*70}")
                print(f"  轮动速度: {row.get('rotation_speed', 'N/A')}")
                print(f"  行业广度: {row.get('sector_breadth', 'N/A')}")
                print(f"  热门行业数: {row.get('hot_sector_count', 'N/A')}")
                for i in range(1, 4):
                    code = row.get(f"top{i}_code", "")
                    name = row.get(f"top{i}_name", "")
                    mom = row.get(f"top{i}_momentum", "")
                    if code:
                        print(f"  Top{i}: {code} {name} (momentum={mom})")
                for cluster_name in ["AI_CLUSTER", "SMALLCAP_CLUSTER", "DEFENSIVE_CLUSTER",
                                     "RESOURCE_CLUSTER", "NEW_ENERGY_CLUSTER", "MILITARY_CLUSTER",
                                     "SEMICONDUCTOR_CLUSTER", "HEALTHCARE_CLUSTER", "CONSUMER_CLUSTER"]:
                    val = row.get(cluster_name)
                    if val is not None:
                        bar_len = int(min(20, max(0, (float(val) + 5) * 2)))
                        bar = "█" * bar_len
                        print(f"    {cluster_name:<25} {float(val):+.4f}  {bar}")
            return True

        if show_hot:
            from engines.ecology.sector_context import SectorContext
            hot = SectorContext.get_hot_sectors(10)
            if not hot:
                print("  ✗ 热门行业数据不可用，请先运行 dh rebuild-index")
                return False
            print(f"\n{'='*70}")
            print(f" Hot Sectors — Top 10")
            print(f"{'='*70}")
            for i, s in enumerate(hot, 1):
                bar_len = int(min(30, max(0, (s['momentum'] + 5) * 3)))
                bar = "█" * bar_len
                cluster_str = f"[{s['cluster']}]" if s['cluster'] else ""
                print(f"  {i:>2}. {s['code']} {s['name']:<12} momentum={s['momentum']:+.4f} {cluster_str} {bar}")

            clusters = SectorContext.get_hot_clusters(5)
            if clusters:
                print(f"\n  Hot Clusters:")
                for c in clusters:
                    bar_len = int(min(20, max(0, (c.get('momentum', 0) + 5) * 2)))
                    bar = "█" * bar_len
                    print(f"    {c.get('cluster', ''):<25} {c.get('name', ''):<12} "
                          f"momentum={c.get('momentum', 0):+.4f} {bar}")
            return True

        category_map = {
            "broad_market": "broad_market",
            "style": "style",
            "tech": "tech",
            "cyclical": "cyclical",
            "defensive": "defensive",
            "industry": "industry",
            "concept": "concept",
            "all": None,
        }

        if index_code in category_map:
            cat = category_map[index_code]
            if cat:
                indices = get_indices_by_category(cat)
            else:
                indices = INDEX_REGISTRY
            print(f"\n{'='*70}")
            print(f" Index Category: {index_code} ({len(indices)} indices)")
            print(f"{'='*70}")
            for code, meta in sorted(indices.items()):
                tags = f" [{meta.theme_tags}]" if meta.theme_tags else ""
                print(f"  {code:<10} {meta.name:<15} [{meta.category:<12}] "
                      f"type={meta.index_type:<8} {meta.rs_role:<20}{tags}")
            return True

        if index_code == "clusters":
            clusters = get_sector_clusters()
            print(f"\n{'='*70}")
            print(f" Sector Clusters ({len(clusters)})")
            print(f"{'='*70}")
            for name, info in sorted(clusters.items()):
                codes = info["codes"]
                print(f"\n  {name}: {info['name']} ({len(codes)} indices)")
                print(f"    {info['description']}")
                code_list = sorted(codes)
                for i in range(0, len(code_list), 8):
                    batch = code_list[i:i+8]
                    print(f"    {' '.join(batch)}")
            return True

        meta = INDEX_REGISTRY.get(index_code)
        if meta is None:
            print(f"  ✗ 未知指数代码: {index_code}")
            print(f"  可用类别: broad_market, style, tech, cyclical, defensive, industry, concept, all, clusters")
            print(f"  或使用: --hot / --rotation / --rs / --risk")
            return False

        df = IndexRawEngine.load_index_data(index_code, start_date=date_str)
        if df is None or df.is_empty():
            print(f"  ✗ 无 {meta.name}({index_code}) 数据，请先运行 dh rebuild-index")
            return False

        print(f"\n{'='*70}")
        print(f" {meta.name} ({index_code}) — {meta.description}")
        print(f" Category: {meta.category} | Type: {meta.index_type} | RS Role: {meta.rs_role}")
        print(f"{'='*70}")

        if date_str:
            from datetime import date as dt_date
            try:
                if len(date_str) == 8 and date_str.isdigit():
                    target_d = dt_date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
                else:
                    target_d = dt_date.fromisoformat(date_str)
            except (ValueError, IndexError):
                target_d = None

            if target_d:
                day_data = df.filter(pl.col("date") == target_d)
            else:
                day_data = df.filter(pl.col("date") == date_str)
            if day_data.is_empty():
                print(f"  ✗ 无 {date_str} 数据")
                return False
            for row in day_data.iter_rows(named=True):
                print(f"  日期: {row['date']}")
                print(f"  开盘: {row.get('open', 'N/A')}  最高: {row.get('high', 'N/A')}")
                print(f"  最低: {row.get('low', 'N/A')}  收盘: {row.get('close', 'N/A')}")
                print(f"  成交量: {row.get('volume', 'N/A')}手  成交额: {row.get('amount', 'N/A')}万")
        else:
            n_rows = df.height
            date_min = df["date"].min()
            date_max = df["date"].max()
            latest = df.sort("date", descending=True).head(1)
            print(f"  数据范围: {date_min} ~ {date_max} ({n_rows}天)")
            if not latest.is_empty():
                row = latest.row(0, named=True)
                print(f"  最新收盘: {row.get('close', 'N/A')} ({row.get('date', 'N/A')})")

        return True


def main():
    parser = argparse.ArgumentParser(description="DataHub - 数据统一入口（工业级流式分块版）")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # update
    update_parser = subparsers.add_parser("update", help="增量更新数据")
    update_parser.add_argument(
        "freq",
        nargs="?",
        default="all",
        choices=["daily", "min60", "all"],
        help="""更新频率（默认: all）
        - daily: 仅更新日线
        - min60: 仅更新60分钟
        - all: 更新所有频率
        """
    )
    
    # rebuild
    rebuild_parser = subparsers.add_parser("rebuild", help="分层重建数据（流式分块）")
    rebuild_parser.add_argument(
        "layer",
        nargs="?",
        default="all",
        choices=["all", "raw", "factor", "cs", "factor_cs"],
        help="""数据层级（默认: all）
        - all: 全流程 (raw → factor → cs)
        - raw: 只重建原始数据
        - factor: 只重建因子缓存
        - cs: 只重建横截面缓存
        - factor_cs: 重建因子+CS（不重建raw）
        """
    )
    rebuild_parser.add_argument(
        "freq",
        nargs="?",
        default="daily",
        choices=["daily", "min60", "all"],
        help="""数据频率（默认: daily）
        - daily: 日线数据
        - min60: 60分钟数据
        - all: 日线+60分钟
        """
    )
    
    # check/status
    subparsers.add_parser("check", help="检查数据状态")
    subparsers.add_parser("status", help="显示状态（同check）")
    
    # repair
    subparsers.add_parser("repair", help="修复数据（重建所有）")
    
    # query
    query_parser = subparsers.add_parser("query", help="查询数据（只读）")
    query_parser.add_argument("layer", choices=["raw", "factor", "cs"], help="数据层级")
    query_parser.add_argument("freq", choices=["daily", "min60"], help="数据频率")
    query_parser.add_argument("date", help="查询日期 (YYYYMMDD)")
    query_parser.add_argument("--stock", "--prefix", default=None, dest="stock", help="股票前缀 (600/300/000/688)，逗号分隔")
    query_parser.add_argument("-n", "--num", type=int, default=1, dest="num", help="随机抽取股票数")
    
    # snapshot
    snapshot_parser = subparsers.add_parser("snapshot", help="快照管理（手动）")
    snapshot_sub = snapshot_parser.add_subparsers(dest="snapshot_action", help="快照操作")
    
    snap_create = snapshot_sub.add_parser("create", help="创建快照")
    snap_create.add_argument(
        "layer",
        choices=["raw", "factor", "cs", "model", "all"],
        help="快照 layer (raw/factor/cs/model/all)"
    )
    snap_create.add_argument(
        "freq",
        nargs="?",
        choices=["daily", "min60"],
        help="快照 freq (daily/min60)，当 layer=all/model 时不需要"
    )
    snap_create.add_argument("-d", "--description", default="", help="快照描述")
    
    snap_list = snapshot_sub.add_parser("list", help="列出快照")
    snap_list.add_argument(
        "layer",
        nargs="?",
        choices=["raw", "factor", "cs", "model", "all"],
        help="按 layer 过滤"
    )
    snap_list.add_argument(
        "freq",
        nargs="?",
        choices=["daily", "min60"],
        help="按 freq 过滤"
    )
    
    snap_delete = snapshot_sub.add_parser("delete", help="删除快照")
    snap_delete.add_argument("snapshot_name", help="快照名称")
    
    snap_restore = snapshot_sub.add_parser("restore", help="恢复快照")
    snap_restore.add_argument("snapshot_name", help="快照名称")

    # rebuild-index
    rebuild_index_parser = subparsers.add_parser("rebuild-index", help="重建指数数据（raw→factor→market→rotation→RS矩阵→market_style→meta）")
    rebuild_index_parser.add_argument(
        "layer",
        nargs="?",
        default="all",
        choices=["all", "raw", "meta", "factor", "market", "rotation", "rs_matrix", "market_style"],
        help="""数据层级（默认: all）
        - all: 全流程 (raw → meta → factor → market → rotation → RS矩阵 → market_style)
        - raw: 只重建指数原始数据
        - meta: 只重建指数元数据
        - factor: 只重建指数因子
        - market: 只重建市场特征
        - rotation: 只重建轮动数据
        - rs_matrix: 只重建RS矩阵
        - market_style: 只重建市场风格V2
        """
    )

    # update-index
    subparsers.add_parser("update-index", help="增量更新指数数据")

    # rebuild-metadata
    subparsers.add_parser("rebuild-metadata", help="重建全A股元数据（行业/概念/指数归属/大小盘）")

    # query-index
    query_index_parser = subparsers.add_parser("query-index", help="查询指数数据（只读）")
    query_index_parser.add_argument("index_code", help="指数代码/类别/clusters")
    query_index_parser.add_argument("--date", default=None, help="查询日期 (YYYY-MM-DD)")
    query_index_parser.add_argument("--rs", action="store_true", help="显示RS矩阵信号")
    query_index_parser.add_argument("--risk", action="store_true", help="显示风险偏好向量")
    query_index_parser.add_argument("--rotation", action="store_true", help="显示行业轮动信号")
    query_index_parser.add_argument("--hot", action="store_true", help="显示热门行业/概念")

    args = parser.parse_args()
    
    if args.command == "update":
        success = DataHub.update(args.freq)
    elif args.command == "rebuild":
        success = DataHub.rebuild(args.layer, args.freq)
    elif args.command in ["check", "status"]:
        success = DataHub.check()
    elif args.command == "repair":
        success = DataHub.repair()
    elif args.command == "query":
        success = DataHub.query(args.layer, args.freq, args.date, args.stock, args.num)
    elif args.command == "snapshot":
        if args.snapshot_action == "create":
            success = DataHub.snapshot_create(args.layer, args.freq, args.description)
        elif args.snapshot_action == "list":
            success = DataHub.snapshot_list(args.layer, args.freq)
        elif args.snapshot_action == "delete":
            success = DataHub.snapshot_delete(args.snapshot_name)
        elif args.snapshot_action == "restore":
            success = DataHub.snapshot_restore(args.snapshot_name)
        else:
            print("Usage: datahub snapshot <create|list|delete|restore> ...")
            success = False
    elif args.command == "rebuild-index":
        success = DataHub.rebuild_index(args.layer)
    elif args.command == "update-index":
        success = DataHub.update_index()
    elif args.command == "rebuild-metadata":
        success = DataHub.rebuild_metadata()
    elif args.command == "query-index":
        success = DataHub.query_index(args.index_code, args.date, args.rs, args.risk, args.rotation, args.hot)
    else:
        parser.print_help()
        success = False
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
