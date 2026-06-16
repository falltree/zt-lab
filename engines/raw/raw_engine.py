"""
Raw Engine - 工业级TDX数据导入引擎
高性能实现：
- 多进程并行（spawn模式）
- 每批500个股票，4个进程
- 避免多进程写入同一文件冲突
- 100%正确的min60转换逻辑
- 尾部seek增量读取（只读最后N天数据）
"""
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime, date, timedelta
import multiprocessing as mp


_global_start_date = None

BYTES_PER_DAY_DAILY = 60
BYTES_PER_DAY_5MIN = 3000
TAIL_READ_MIN_BYTES = 4096
TAIL_READ_SAFETY_MARGIN = 5
TAIL_READ_FALLBACK_MULTIPLIER = 4


def _calc_tail_read_size(freq: str, start_date: date) -> int:
    """
    根据日期差距动态计算尾部读取字节数。
    
    日线: ~60 bytes/天/股票
    5min: ~3000 bytes/天/股票 (48个bar × ~60 bytes)
    
    额外加5天安全余量，确保覆盖周末/节假日等非交易日。
    """
    today = date.today()
    gap_days = (today - start_date).days
    if gap_days < 1:
        gap_days = 1
    
    effective_days = gap_days + TAIL_READ_SAFETY_MARGIN
    
    if freq == "daily":
        bytes_needed = effective_days * BYTES_PER_DAY_DAILY
    else:
        bytes_needed = effective_days * BYTES_PER_DAY_5MIN
    
    return max(bytes_needed, TAIL_READ_MIN_BYTES)


def _tail_read_lines(filepath: str, start_date: date, freq: str) -> list:
    """
    从TDX txt文件尾部seek读取，只返回start_date及之后的数据行。
    
    策略：根据日期差距动态计算初始读取大小，倒序解析直到日期<start_date。
    如果尾部数据不足以覆盖start_date，则扩大读取范围重试。
    """
    file_size = os.path.getsize(filepath)
    if file_size == 0:
        return []
    
    initial_bytes = _calc_tail_read_size(freq, start_date)
    read_size = min(initial_bytes, file_size)
    max_read_size = file_size
    
    while read_size <= max_read_size:
        with open(filepath, 'rb') as fh:
            fh.seek(file_size - read_size)
            raw = fh.read().decode('gbk', errors='ignore')
        
        lines = raw.split('\n')
        
        result_lines = []
        found_old_date = False
        
        for line in reversed(lines):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) < 7:
                continue
            try:
                line_date = datetime.strptime(parts[0].strip(), '%Y/%m/%d').date()
                if line_date < start_date:
                    found_old_date = True
                    break
                result_lines.append(line)
            except (ValueError, IndexError):
                continue
        
        if found_old_date or read_size >= max_read_size:
            result_lines.reverse()
            return result_lines
        
        read_size = min(read_size * TAIL_READ_FALLBACK_MULTIPLIER, max_read_size)
    
    return []


def _process_single_stock_min60_incremental_worker(args):
    """处理单个min60股票的增量数据的worker函数（全局函数，可序列化）
    
    使用尾部seek读取，只解析start_date之后的数据行，避免全文件读取。
    通过参数传递start_date，避免spawn模式下全局变量不传递的问题。
    """
    txt_file, start_date = args
    try:
        basename = os.path.basename(txt_file).replace(".txt", "")
        if "#" in basename:
            symbol = basename.split("#")[1]
        else:
            symbol = basename
        
        if start_date is None:
            return None
        
        data_lines = _tail_read_lines(txt_file, start_date, "5min")
        if not data_lines:
            return None
        
        daily_data = {}
        
        for line in data_lines:
            parts = line.split(',')
            if len(parts) >= 8:
                try:
                    date_str = parts[0]
                    time_str = parts[1].strip().zfill(4)
                    hour = int(time_str[:2])
                    minute = int(time_str[2:4])
                    
                    if date_str not in daily_data:
                        daily_data[date_str] = []
                    
                    daily_data[date_str].append({
                        'hour': hour,
                        'minute': minute,
                        'open': float(parts[2]),
                        'high': float(parts[3]),
                        'low': float(parts[4]),
                        'close': float(parts[5]),
                        'volume': int(parts[6]),
                        'amount': float(parts[7])
                    })
                except:
                    continue
        
        if not daily_data:
            return None
        
        # 定义四个时间段
        sessions = [
            {'start_h': 9, 'start_m': 35, 'end_h': 10, 'end_m': 30, 'kline_time': (10, 30)},
            {'start_h': 10, 'start_m': 35, 'end_h': 11, 'end_m': 30, 'kline_time': (11, 30)},
            {'start_h': 13, 'start_m': 5, 'end_h': 14, 'end_m': 0, 'kline_time': (14, 0)},
            {'start_h': 14, 'start_m': 5, 'end_h': 15, 'end_m': 0, 'kline_time': (15, 0)}
        ]
        
        # 存储所有60分钟K线
        all_min60 = []
        
        # 追踪最后一个有效收盘价（用于填充）
        last_valid_close = None
        
        for date_str in sorted(daily_data.keys()):
            day_data = daily_data[date_str]
            
            for session in sessions:
                # 收集该时间段内的所有5分钟数据
                session_data = []
                
                for item in day_data:
                    h, m = item['hour'], item['minute']
                    
                    # 判断是否在时间段内
                    if h == session['start_h'] and m >= session['start_m']:
                        session_data.append(item)
                    elif h > session['start_h'] and h < session['end_h']:
                        session_data.append(item)
                    elif h == session['end_h'] and m <= session['end_m']:
                        session_data.append(item)
                
                # 更新最后一个有效收盘价
                if session_data:
                    last_valid_close = session_data[-1]['close']
                
                # 如果完全没有数据，向前取最后一个有效收盘价
                if not session_data:
                    if last_valid_close is None:
                        continue  # 完全没有数据，跳过
                    # 用最后有效收盘价填充整个时间段
                    session_data = [{
                        'hour': session['kline_time'][0],
                        'minute': session['kline_time'][1],
                        'open': last_valid_close,
                        'high': last_valid_close,
                        'low': last_valid_close,
                        'close': last_valid_close,
                        'volume': 0,
                        'amount': 0.0
                    }]
                else:
                    # 如果不足12个，用最后一个有效数据填充
                    while len(session_data) < 12:
                        last_item = session_data[-1]
                        session_data.append({
                            'hour': last_item['hour'],
                            'minute': last_item['minute'],
                            'open': last_item['close'],
                            'high': last_item['close'],
                            'low': last_item['close'],
                            'close': last_item['close'],
                            'volume': 0,
                            'amount': 0.0
                        })
                
                # 生成60分钟K线
                kline_h, kline_m = session['kline_time']
                kline_datetime = f"{date_str} {kline_h:02d}:{kline_m:02d}:00"
                
                opens = [d['open'] for d in session_data]
                highs = [d['high'] for d in session_data]
                lows = [d['low'] for d in session_data]
                closes = [d['close'] for d in session_data]
                volumes = [d['volume'] for d in session_data]
                amounts = [d['amount'] for d in session_data]
                
                # 单位转换
                total_volume = int(sum(volumes) / 100)
                total_amount = sum(amounts) / 10000
                
                all_min60.append({
                    'datetime': kline_datetime,
                    'open': opens[0],
                    'high': max(highs),
                    'low': min(lows),
                    'close': closes[-1],
                    'volume': total_volume,
                    'amount': total_amount,
                    'symbol': symbol
                })
        
        if not all_min60:
            return None
        
        df = pl.DataFrame(all_min60)
        
        df = df.with_columns([
            pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
        ])
        
        df = df.with_columns([
            df["datetime"].dt.year().alias("year"),
            df["datetime"].dt.month().alias("month")
        ])
        
        return df
        
    except Exception:
        return None


class RawEngine:
    """工业级TDX原始数据引擎"""

    @staticmethod
    def _get_tdx_path(data_type: str) -> str:
        """从配置文件获取TDX路径"""
        from core.config_loader import ConfigLoader
        cfg = ConfigLoader.load('paths')
        return cfg['tdx_raw'][data_type]

    @staticmethod
    def _get_storage_path(data_type: str) -> str:
        """从配置文件获取存储路径"""
        from core.config_loader import ConfigLoader
        cfg = ConfigLoader.load('paths')
        if data_type == 'daily':
            return cfg['storage']['raw']['daily']
        elif data_type == 'min60':
            return cfg['storage']['raw']['min60']
        return None

    @staticmethod
    def _count_txt_files(tdx_path: str) -> dict:
        """统计TDX原始文件"""
        tdx_path = Path(tdx_path)
        files = list(tdx_path.glob("*.txt"))

        total_files = len(files)
        total_lines = 0
        symbols = set()

        for f in files:
            try:
                with open(f, 'r', encoding='gbk', errors='ignore') as fp:
                    lines = fp.readlines()
                    data_lines = len(lines) - 2
                    total_lines += data_lines

                basename = os.path.basename(f.name).replace(".txt", "")
                if "#" in basename:
                    symbol = basename.split("#")[1]
                else:
                    symbol = basename
                symbols.add(symbol)
            except:
                continue

        return {
            "files": total_files,
            "lines": total_lines,
            "symbols": len(symbols)
        }

    @staticmethod
    def _count_parquet_files(storage_path: str) -> dict:
        """统计Parquet文件"""
        storage_path = Path(storage_path)

        if not storage_path.exists():
            return {"files": 0, "partitions": 0, "rows": 0, "symbols": set()}

        files = list(storage_path.glob("**/data.parquet"))
        partitions = len(files)
        total_rows = 0
        symbols = set()

        for f in files:
            try:
                df = pl.read_parquet(f)
                total_rows += len(df)
                symbol_col = df["symbol"]
                if symbol_col.dtype == pl.List:
                    for s in symbol_col:
                        if isinstance(s, list):
                            symbols.update(s)
                        else:
                            symbols.add(s)
                else:
                    symbols.update(symbol_col.unique().to_list())
            except:
                continue

        return {
            "files": len(files),
            "partitions": partitions,
            "rows": total_rows,
            "symbols": symbols
        }

    @staticmethod
    def _verify_data(tdx_path: str, storage_path: str, data_type: str) -> bool:
        """验证数据完整性"""
        from core.logger import Logger
        logger = Logger.get_logger("raw_engine", "datahub")

        logger.info(f"\n{'='*70}")
        logger.info(f"📋 数据验证报告 ({data_type})")
        logger.info(f"{'='*70}")

        tdx_stats = RawEngine._count_txt_files(tdx_path)

        logger.info(f"\n📁 TDX原始文件:")
        logger.info(f"   文件数: {tdx_stats['files']}")
        logger.info(f"   数据行数: {tdx_stats['lines']:,}")
        logger.info(f"   股票数: {tdx_stats['symbols']}")

        pq_stats = RawEngine._count_parquet_files(storage_path)

        logger.info(f"\n📦 Parquet存储:")
        logger.info(f"   分区文件数: {pq_stats['files']}")
        logger.info(f"   数据行数: {pq_stats['rows']:,}")
        logger.info(f"   股票数: {len(pq_stats['symbols'])}")

        logger.info(f"\n🔍 验证结果:")

        success = True

        if pq_stats['files'] < 10:
            logger.error(f"   ❌ 分区文件数异常: {pq_stats['files']}")
            success = False
        else:
            logger.info(f"   ✅ 分区文件数: {pq_stats['files']}")

        line_diff = abs(pq_stats['rows'] - tdx_stats['lines'])
        line_ratio = line_diff / tdx_stats['lines'] if tdx_stats['lines'] > 0 else 1

        if data_type == "min60":
            expected_ratio = 12
            expected_rows = tdx_stats['lines'] // expected_ratio
            logger.info(f"   ℹ️ 60分钟数据: 原始{tdx_stats['lines']:,}行 → 期望~{expected_rows:,}行 (1/{expected_ratio})")
            line_diff = abs(pq_stats['rows'] - expected_rows)
            line_ratio = line_diff / expected_rows if expected_rows > 0 else 1
        else:
            line_diff = abs(pq_stats['rows'] - tdx_stats['lines'])
            line_ratio = line_diff / tdx_stats['lines'] if tdx_stats['lines'] > 0 else 1

        if line_ratio > 0.05:
            logger.warning(f"   ⚠️ 数据行数差异: {line_diff:,} ({line_ratio*100:.1f}%)")
        else:
            logger.info(f"   ✅ 数据行数: {pq_stats['rows']:,} (差异: {line_ratio*100:.2f}%)")

        symbol_diff = abs(len(pq_stats['symbols']) - tdx_stats['symbols'])
        if symbol_diff > tdx_stats['symbols'] * 0.1:
            logger.warning(f"   ⚠️ 股票数差异: {symbol_diff}")
        else:
            logger.info(f"   ✅ 股票数: {len(pq_stats['symbols'])}")

        logger.info(f"\n🔬 抽样验证:")
        sample_symbols = list(pq_stats['symbols'])[:3]

        for symbol in sample_symbols:
            all_dfs = []
            for year_dir in sorted(Path(storage_path).glob("year=*")):
                for month_dir in sorted(year_dir.glob("month=*")):
                    f = month_dir / "data.parquet"
                    if f.exists():
                        df = pl.read_parquet(f)
                        symbol_col = df["symbol"]
                        if symbol_col.dtype == pl.List:
                            mask = df["symbol"].list.contains(symbol)
                        else:
                            mask = df["symbol"] == symbol
                        df = df.filter(mask)
                        if len(df) > 0:
                            all_dfs.append(df)

            if all_dfs:
                df = pl.concat(all_dfs).sort("date" if "date" in df.columns else "datetime")
                logger.info(f"   {symbol}: {len(df)} 行")

        logger.info(f"\n{'='*70}")

        if success:
            logger.info("✅ 数据验证通过！")
        else:
            logger.warning("⚠️ 数据验证有问题，请检查！")

        logger.info(f"{'='*70}\n")

        return success

    @staticmethod
    def rebuild_daily(force: bool = False) -> bool:
        """重建日线原始数据"""
        from core.logger import Logger
        logger = Logger.get_logger("raw_engine", "datahub")

        logger.info("🔨 重建日线原始数据")

        tdx_path = RawEngine._get_tdx_path("daily")
        storage_path = RawEngine._get_storage_path("daily")

        if not Path(tdx_path).exists():
            logger.error(f"❌ TDX路径不存在: {tdx_path}")
            return False

        if force:
            storage = Path(storage_path)
            if storage.exists():
                import shutil
                for item in storage.glob("year=*"):
                    shutil.rmtree(item)

        txt_files = sorted(glob.glob(str(Path(tdx_path) / "*.txt")))

        if not txt_files:
            logger.error("❌ 没有找到日线txt文件")
            return False

        logger.info(f"📊 待处理文件: {len(txt_files)}")

        batch_size = 500
        total_batches = (len(txt_files) + batch_size - 1) // batch_size
        logger.info(f"📦 分成 {total_batches} 批处理")

        start_time = datetime.now()

        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(txt_files))
            batch_files = txt_files[start_idx:end_idx]

            logger.info(f"🔄 处理批 {batch_idx+1}/{total_batches} ({len(batch_files)} 文件)")

            all_dfs = []

            for txt_file in batch_files:
                try:
                    basename = os.path.basename(txt_file).replace(".txt", "")
                    if "#" in basename:
                        symbol = basename.split("#")[1]
                    else:
                        symbol = basename

                    with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                        lines = f.readlines()

                    data_lines = lines[2:]

                    if not data_lines:
                        continue

                    dates = []
                    opens = []
                    highs = []
                    lows = []
                    closes = []
                    volumes = []
                    amounts = []

                    for line in data_lines:
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split(',')
                        if len(parts) >= 7:
                            try:
                                dates.append(parts[0])
                                opens.append(float(parts[1]))
                                highs.append(float(parts[2]))
                                lows.append(float(parts[3]))
                                closes.append(float(parts[4]))
                                volumes.append(int(parts[5]))
                                amounts.append(float(parts[6]))
                            except:
                                continue

                    if not dates:
                        continue

                    df = pl.DataFrame({
                        "date": dates,
                        "open": opens,
                        "high": highs,
                        "low": lows,
                        "close": closes,
                        "volume": volumes,
                        "amount": amounts,
                        "symbol": [symbol] * len(dates)
                    })

                    all_dfs.append(df)

                except Exception:
                    continue

            if not all_dfs:
                continue

            combined = pl.concat(all_dfs, rechunk=True)

            combined = combined.with_columns([
                pl.col("date").str.to_date("%Y/%m/%d"),
                (pl.col("volume") / 100).cast(pl.Int64).alias("volume"),
                (pl.col("amount") / 10000).alias("amount")
            ])

            combined = combined.with_columns([
                combined["date"].dt.year().alias("year"),
                combined["date"].dt.month().alias("month")
            ])

            for (year, month), group_df in combined.group_by(["year", "month"], maintain_order=True):
                partition_path = Path(storage_path) / f"year={year}" / f"month={month:02d}"
                partition_path.mkdir(parents=True, exist_ok=True)

                data_path = partition_path / "data.parquet"

                if data_path.exists():
                    existing_df = pl.read_parquet(data_path)
                    combined_df = pl.concat([existing_df, group_df], rechunk=True)
                    combined_df = combined_df.unique(subset=["symbol", "date"], keep="last")
                    combined_df.write_parquet(data_path)
                else:
                    group_df.write_parquet(data_path)

        elapsed = (datetime.now() - start_time).total_seconds()

        logger.info(f"✅ 日线原始数据重建完成 (耗时: {elapsed:.1f}秒)")

        RawEngine._verify_data(tdx_path, storage_path, "daily")

        return True

    @staticmethod
    def _process_single_stock_min60(txt_file):
        """处理单个min60股票（worker函数）
        
        严格按照A股规则转换：
        - 第一份：09:35 ~ 10:30 → 第1根60分钟K线
        - 第二份：10:35 ~ 11:30 → 第2根60分钟K线
        - 第三份：13:05 ~ 14:00 → 第3根60分钟K线
        - 第四份：14:05 ~ 15:00 → 第4根60分钟K线
        """
        try:
            basename = os.path.basename(txt_file).replace(".txt", "")
            if "#" in basename:
                symbol = basename.split("#")[1]
            else:
                symbol = basename

            with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
            
            data_lines = lines[2:]
            if not data_lines:
                return None
            
            # 按日期分组存储5分钟数据
            daily_data = {}
            
            for line in data_lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(',')
                if len(parts) >= 8:
                    try:
                        date_str = parts[0]
                        time_str = parts[1].strip().zfill(4)
                        hour = int(time_str[:2])
                        minute = int(time_str[2:4])
                        
                        if date_str not in daily_data:
                            daily_data[date_str] = []
                        
                        daily_data[date_str].append({
                            'hour': hour,
                            'minute': minute,
                            'open': float(parts[2]),
                            'high': float(parts[3]),
                            'low': float(parts[4]),
                            'close': float(parts[5]),
                            'volume': int(parts[6]),
                            'amount': float(parts[7])
                        })
                    except:
                        continue
            
            if not daily_data:
                return None
            
            # 定义四个时间段
            # 时间段定义：开始时间(包含), 结束时间(包含), 60分钟K线时间戳(使用结束时间)
            sessions = [
                {'start_h': 9, 'start_m': 35, 'end_h': 10, 'end_m': 30, 'kline_time': (10, 30)},
                {'start_h': 10, 'start_m': 35, 'end_h': 11, 'end_m': 30, 'kline_time': (11, 30)},
                {'start_h': 13, 'start_m': 5, 'end_h': 14, 'end_m': 0, 'kline_time': (14, 0)},
                {'start_h': 14, 'start_m': 5, 'end_h': 15, 'end_m': 0, 'kline_time': (15, 0)}
            ]
            
            # 存储所有60分钟K线
            all_min60 = []
            
            # 追踪最后一个有效收盘价（用于填充）
            last_valid_close = None
            
            for date_str in sorted(daily_data.keys()):
                day_data = daily_data[date_str]
                
                for session in sessions:
                    # 收集该时间段内的所有5分钟数据
                    session_data = []
                    
                    for item in day_data:
                        h, m = item['hour'], item['minute']
                        
                        # 判断是否在时间段内
                        if h == session['start_h'] and m >= session['start_m']:
                            session_data.append(item)
                        elif h > session['start_h'] and h < session['end_h']:
                            session_data.append(item)
                        elif h == session['end_h'] and m <= session['end_m']:
                            session_data.append(item)
                    
                    # 更新最后一个有效收盘价
                    if session_data:
                        last_valid_close = session_data[-1]['close']
                    
                    # 如果完全没有数据，向前取最后一个有效收盘价
                    if not session_data:
                        if last_valid_close is None:
                            continue  # 完全没有数据，跳过
                        # 用最后有效收盘价填充整个时间段
                        session_data = [{
                            'hour': session['kline_time'][0],
                            'minute': session['kline_time'][1],
                            'open': last_valid_close,
                            'high': last_valid_close,
                            'low': last_valid_close,
                            'close': last_valid_close,
                            'volume': 0,
                            'amount': 0.0
                        }]
                    else:
                        # 如果不足12个，用最后一个有效数据填充
                        while len(session_data) < 12:
                            last_item = session_data[-1]
                            session_data.append({
                                'hour': last_item['hour'],
                                'minute': last_item['minute'],
                                'open': last_item['close'],
                                'high': last_item['close'],
                                'low': last_item['close'],
                                'close': last_item['close'],
                                'volume': 0,
                                'amount': 0.0
                            })
                    
                    # 生成60分钟K线
                    kline_h, kline_m = session['kline_time']
                    kline_datetime = f"{date_str} {kline_h:02d}:{kline_m:02d}:00"
                    
                    opens = [d['open'] for d in session_data]
                    highs = [d['high'] for d in session_data]
                    lows = [d['low'] for d in session_data]
                    closes = [d['close'] for d in session_data]
                    volumes = [d['volume'] for d in session_data]
                    amounts = [d['amount'] for d in session_data]
                    
                    # 单位转换：
                    # volume: 股 → 手 (除以100)
                    # amount: 元 → 万元 (除以10000)
                    total_volume = int(sum(volumes) / 100)
                    total_amount = sum(amounts) / 10000
                    
                    all_min60.append({
                        'datetime': kline_datetime,
                        'open': opens[0],
                        'high': max(highs),
                        'low': min(lows),
                        'close': closes[-1],
                        'volume': total_volume,
                        'amount': total_amount,
                        'symbol': symbol
                    })
            
            if not all_min60:
                return None
            
            df = pl.DataFrame(all_min60)
            
            df = df.with_columns([
                pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
            ])
            
            df = df.with_columns([
                df["datetime"].dt.year().alias("year"),
                df["datetime"].dt.month().alias("month")
            ])
            
            return df
        
        except Exception:
            return None

    @staticmethod
    def rebuild_min60(force: bool = False) -> bool:
        """重建60分钟原始数据（高性能多进程实现）"""
        from core.logger import Logger
        logger = Logger.get_logger("raw_engine", "datahub")
        
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

        logger.info("🔨 重建60分钟原始数据")

        tdx_path = RawEngine._get_tdx_path("min5")
        storage_path = RawEngine._get_storage_path("min60")

        if not Path(tdx_path).exists():
            logger.error(f"❌ TDX路径不存在: {tdx_path}")
            return False

        if force:
            storage = Path(storage_path)
            if storage.exists():
                import shutil
                for item in storage.glob("year=*"):
                    shutil.rmtree(item)

        txt_files = sorted(glob.glob(str(Path(tdx_path) / "*.txt")))

        if not txt_files:
            logger.error("❌ 没有找到5分钟txt文件")
            return False

        logger.info(f"📊 待处理文件: {len(txt_files)}")

        batch_size = 500
        total_batches = (len(txt_files) + batch_size - 1) // batch_size
        logger.info(f"🚀 使用4个进程，分成 {total_batches} 批处理，每批{batch_size}个文件")

        start_time = datetime.now()
        all_results = []
        processed_count = 0

        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(txt_files))
            batch_files = txt_files[start_idx:end_idx]

            logger.info(f"🔄 处理批 {batch_idx+1}/{total_batches} ({len(batch_files)} 文件)")
            
            with mp.Pool(processes=4) as pool:
                batch_results = pool.map(RawEngine._process_single_stock_min60, batch_files)
            
            batch_results = [r for r in batch_results if r is not None]
            
            if batch_results:
                all_results.extend(batch_results)
                processed_count += len(batch_results)
                logger.info(f"✅ 批{batch_idx+1}完成，已处理{len(batch_results)}个，累计{processed_count}个")

        if not all_results:
            logger.error("❌ 没有成功处理任何文件！")
            return False

        logger.info("🔗 合并所有结果...")
        all_data = pl.concat(all_results)
        logger.info(f"📈 合并后总数据行数: {len(all_data):,}")

        logger.info("💾 按月份分区写入...")
        for (year, month), group_df in all_data.group_by(["year", "month"], maintain_order=True):
            partition_path = Path(storage_path) / f"year={year}" / f"month={month:02d}"
            partition_path.mkdir(parents=True, exist_ok=True)
            group_df.write_parquet(partition_path / "data.parquet")
            logger.info(f"   {year}-{month:02d}: {len(group_df):,} 行")

        elapsed = (datetime.now() - start_time).total_seconds()

        logger.info(f"✅ 60分钟原始数据重建完成 (耗时: {elapsed:.1f}秒)")

        RawEngine._verify_data(tdx_path, storage_path, "min60")

        return True

    @staticmethod
    def _find_tdx_latest_date(tdx_path_str: str, data_type: str):
        """查找通达信源数据中的最新日期"""
        tdx_path = Path(tdx_path_str)
        txt_files = sorted(tdx_path.glob("*.txt"))
        if not txt_files:
            return None
        
        latest_date = None
        
        for txt_file in txt_files[:5]:
            try:
                with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                    lines = f.readlines()
                
                if len(lines) < 3:
                    continue
                
                for line in reversed(lines[2:]):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(',')
                    if len(parts) >= 1:
                        try:
                            from datetime import datetime
                            date_str = parts[0]
                            current_date = datetime.strptime(date_str, "%Y/%m/%d").date()
                            if latest_date is None or current_date > latest_date:
                                latest_date = current_date
                            break
                        except:
                            continue
            except Exception:
                continue
        
        return latest_date
    
    @staticmethod
    def _find_raw_latest_date(freq: str):
        """查找系统raw数据中的最新日期"""
        from core.path_guard import PathGuard
        raw_path = PathGuard.get_raw_path(freq)
        
        if not raw_path.exists():
            return None
        
        year_dirs = sorted(raw_path.glob("year=*"), reverse=True)
        if not year_dirs:
            return None
        
        for year_dir in year_dirs:
            month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
            for month_dir in month_dirs:
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    try:
                        import polars as pl
                        df = pl.read_parquet(data_file)
                        if "datetime" in df.columns:
                            latest_datetime = df['datetime'].max()
                            return latest_datetime.date()
                        elif "date" in df.columns:
                            latest_date = df['date'].max()
                            return latest_date
                    except Exception:
                        continue
        
        return None
    
    @staticmethod
    def _process_single_stock_daily_incremental(txt_file: str, start_date: date = None):
        """处理单个日线股票的增量数据
        
        使用尾部seek读取，只解析start_date之后的数据行，避免全文件读取。
        
        Args:
            txt_file: 通达信源文件路径
            start_date: 只处理>=此日期的数据
            
        Returns:
            增量数据的DataFrame
        """
        try:
            basename = os.path.basename(txt_file).replace(".txt", "")
            if "#" in basename:
                symbol = basename.split("#")[1]
            else:
                symbol = basename
            
            if start_date is None:
                return None
            
            data_lines = _tail_read_lines(txt_file, start_date, "daily")
            if not data_lines:
                return None
            
            dates = []
            opens = []
            highs = []
            lows = []
            closes = []
            volumes = []
            amounts = []
            
            for line in data_lines:
                parts = line.split(',')
                if len(parts) >= 7:
                    try:
                        dates.append(parts[0])
                        opens.append(float(parts[1]))
                        highs.append(float(parts[2]))
                        lows.append(float(parts[3]))
                        closes.append(float(parts[4]))
                        volumes.append(int(parts[5]))
                        amounts.append(float(parts[6]))
                    except:
                        continue
            
            if not dates:
                return None
            
            df = pl.DataFrame({
                "date": dates,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "amount": amounts,
                "symbol": [symbol] * len(dates)
            })
            
            df = df.with_columns([
                pl.col("date").str.to_date("%Y/%m/%d"),
                (pl.col("volume") / 100).cast(pl.Int64).alias("volume"),
                (pl.col("amount") / 10000).alias("amount")
            ])
            
            df = df.with_columns([
                df["date"].dt.year().alias("year"),
                df["date"].dt.month().alias("month")
            ])
            
            return df
            
        except Exception:
            return None
    
    @staticmethod
    def update_daily() -> bool:
        """
        增量更新日线数据 - 只处理缺失的日期
        
        Returns:
            是否成功
        """
        from core.logger import Logger
        from core.state_manager import StateManager
        logger = Logger.get_logger("raw_engine", "datahub")
        
        logger.info("🔄 增量更新日线数据")
        
        tdx_path = RawEngine._get_tdx_path("daily")
        storage_path = RawEngine._get_storage_path("daily")
        
        if not Path(tdx_path).exists():
            logger.error(f"❌ TDX路径不存在: {tdx_path}")
            return False
        
        # 找到最新日期
        tdx_latest = RawEngine._find_tdx_latest_date(tdx_path, "daily")
        raw_latest = RawEngine._find_raw_latest_date("daily")
        
        logger.info(f"   TDX源最新日期: {tdx_latest}")
        logger.info(f"   系统RAW最新日期: {raw_latest}")
        
        if tdx_latest is None:
            logger.error("❌ 无法读取TDX数据日期")
            return False
        
        if raw_latest and tdx_latest <= raw_latest:
            logger.info("✅ 系统数据已是最新，无需更新")
            return True
        
        # 确定增量更新的起始日期（从raw_latest + 1天开始）
        start_date = None
        if raw_latest:
            from datetime import timedelta
            start_date = raw_latest + timedelta(days=1)
            logger.info(f"   增量更新范围: {start_date} → {tdx_latest}")
        
        if start_date and start_date > tdx_latest:
            logger.info("✅ 系统数据已是最新，无需更新")
            return True
        
        # 如果没有历史数据，执行完整重建
        if raw_latest is None:
            logger.info("⚠️ 无历史数据，执行完整重建")
            success = RawEngine.rebuild_daily(force=True)
        else:
            # 执行增量更新
            logger.info("🚀 执行增量更新")
            
            txt_files = sorted(glob.glob(str(Path(tdx_path) / "*.txt")))
            if not txt_files:
                logger.error("❌ 没有找到日线txt文件")
                return False
            
            logger.info(f"📊 待处理文件: {len(txt_files)}")
            
            batch_size = 500
            total_batches = (len(txt_files) + batch_size - 1) // batch_size
            logger.info(f"📦 分成 {total_batches} 批处理")
            
            start_time = datetime.now()
            total_records = 0
            
            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(txt_files))
                batch_files = txt_files[start_idx:end_idx]
                
                logger.info(f"🔄 处理批 {batch_idx+1}/{total_batches} ({len(batch_files)} 文件)")
                
                all_dfs = []
                
                for txt_file in batch_files:
                    df = RawEngine._process_single_stock_daily_incremental(txt_file, start_date)
                    if df is not None and len(df) > 0:
                        all_dfs.append(df)
                
                if all_dfs:
                    combined = pl.concat(all_dfs, rechunk=True)
                    
                    # 按月份分区保存
                    for (year, month), group_df in combined.group_by(["year", "month"], maintain_order=True):
                        partition_path = Path(storage_path) / f"year={year}" / f"month={month:02d}"
                        partition_path.mkdir(parents=True, exist_ok=True)
                        
                        data_file = partition_path / "data.parquet"
                        
                        if data_file.exists():
                            existing_df = pl.read_parquet(data_file)
                            combined_df = pl.concat([existing_df, group_df], rechunk=True)
                            combined_df = combined_df.unique(subset=["symbol", "date"], keep="last")
                            combined_df.write_parquet(data_file)
                        else:
                            group_df.write_parquet(data_file)
                        
                        total_records += len(group_df)
                        logger.info(f"   更新 {year}-{month:02d}: +{len(group_df)} 条记录")
            
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"✅ 日线增量更新完成! 共更新 {total_records:,} 条记录, 耗时 {elapsed:.1f}秒")
            success = True
        
        if success:
            StateManager.set_last_update("raw_daily", tdx_latest.isoformat())
            StateManager.save()
        
        return success


    
    @staticmethod
    def update_min60() -> bool:
        """
        增量更新60分钟数据 - 只处理缺失的日期
        
        Returns:
            是否成功
        """
        from core.logger import Logger
        from core.state_manager import StateManager
        logger = Logger.get_logger("raw_engine", "datahub")
        
        logger.info("🔄 增量更新60分钟数据")
        
        tdx_path = RawEngine._get_tdx_path("min5")
        storage_path = RawEngine._get_storage_path("min60")
        
        if not Path(tdx_path).exists():
            logger.error(f"❌ TDX路径不存在: {tdx_path}")
            return False
        
        # 找到最新日期
        tdx_latest = RawEngine._find_tdx_latest_date(tdx_path, "min5")
        raw_latest = RawEngine._find_raw_latest_date("min60")
        
        logger.info(f"   TDX源(5min)最新日期: {tdx_latest}")
        logger.info(f"   系统RAW(min60)最新日期: {raw_latest}")
        
        if tdx_latest is None:
            logger.error("❌ 无法读取TDX数据日期")
            return False
        
        if raw_latest and tdx_latest <= raw_latest:
            logger.info("✅ 系统数据已是最新，无需更新")
            return True
        
        # 确定增量更新的起始日期
        start_date = None
        if raw_latest:
            from datetime import timedelta
            start_date = raw_latest + timedelta(days=1)
            logger.info(f"   增量更新范围: {start_date} → {tdx_latest}")
        
        if start_date and start_date > tdx_latest:
            logger.info("✅ 系统数据已是最新，无需更新")
            return True
        
        # 如果没有历史数据，执行完整重建
        if raw_latest is None:
            logger.info("⚠️ 无历史数据，执行完整重建")
            success = RawEngine.rebuild_min60(force=True)
        else:
            # 执行增量更新
            logger.info("🚀 执行增量更新")
            
            txt_files = sorted(glob.glob(str(Path(tdx_path) / "*.txt")))
            if not txt_files:
                logger.error("❌ 没有找到5分钟txt文件")
                return False
            
            logger.info(f"📊 待处理文件: {len(txt_files)}")
            
            batch_size = 500
            total_batches = (len(txt_files) + batch_size - 1) // batch_size
            logger.info(f"🚀 使用4个进程，分成 {total_batches} 批处理")
            
            start_time = datetime.now()
            all_results = []
            processed_count = 0
            total_records = 0
            
            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(txt_files))
                batch_files = txt_files[start_idx:end_idx]
                
                logger.info(f"🔄 处理批 {batch_idx+1}/{total_batches} ({len(batch_files)} 文件)")
                
                worker_args = [(f, start_date) for f in batch_files]
                
                import multiprocessing as mp
                ctx = mp.get_context('spawn')
                
                with ctx.Pool(processes=4) as pool:
                    batch_results = pool.map(_process_single_stock_min60_incremental_worker, worker_args)
                
                batch_results = [r for r in batch_results if r is not None]
                
                if batch_results:
                    all_results.extend(batch_results)
                    processed_count += len(batch_results)
                    logger.info(f"✅ 批{batch_idx+1}完成，已处理{len(batch_results)}个，累计{processed_count}个")
            
            if all_results:
                logger.info("🔗 合并所有结果...")
                all_data = pl.concat(all_results)
                
                logger.info("💾 按月份分区保存...")
                for (year, month), group_df in all_data.group_by(["year", "month"], maintain_order=True):
                    partition_path = Path(storage_path) / f"year={year}" / f"month={month:02d}"
                    partition_path.mkdir(parents=True, exist_ok=True)
                    
                    data_file = partition_path / "data.parquet"
                    
                    if data_file.exists():
                        existing_df = pl.read_parquet(data_file)
                        combined_df = pl.concat([existing_df, group_df], rechunk=True)
                        combined_df = combined_df.unique(subset=["symbol", "datetime"], keep="last")
                        combined_df.write_parquet(data_file)
                    else:
                        group_df.write_parquet(data_file)
                    
                    total_records += len(group_df)
                    logger.info(f"   更新 {year}-{month:02d}: +{len(group_df)} 条记录")
                
                elapsed = (datetime.now() - start_time).total_seconds()
                logger.info(f"✅ 60分钟增量更新完成! 共更新 {total_records:,} 条记录, 耗时 {elapsed:.1f}秒")
            
            success = True
        
        if success:
            StateManager.set_last_update("raw_min60", tdx_latest.isoformat())
            StateManager.save()
        
        return success

    @staticmethod
    def validate(freq: str) -> bool:
        """验证数据"""
        from core.logger import Logger
        logger = Logger.get_logger("raw_engine", "datahub")

        tdx_path = RawEngine._get_tdx_path("min5" if freq == "min60" else "daily")
        storage_path = RawEngine._get_storage_path(freq)

        RawEngine._verify_data(tdx_path, storage_path, freq)

        return True
