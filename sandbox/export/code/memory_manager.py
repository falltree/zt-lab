import psutil
from core.logger import Logger

logger = Logger.get_logger("memory_manager", "trainhub")

MIN_AVAILABLE_GB = 2.0
MAX_USAGE_PCT = 80.0


class MemoryManager:

    @staticmethod
    def check_available(label: str = "", required_gb: float = 1.0) -> bool:
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        used_pct = mem.percent

        if available_gb < MIN_AVAILABLE_GB:
            logger.error(f"Memory check FAILED [{label}]: available={available_gb:.1f}GB < {MIN_AVAILABLE_GB}GB, used={used_pct:.0f}%")
            return False

        if available_gb < required_gb:
            logger.warning(f"Memory check WARNING [{label}]: available={available_gb:.1f}GB < required={required_gb:.1f}GB")

        logger.info(f"Memory check OK [{label}]: available={available_gb:.1f}GB, used={used_pct:.0f}%")
        return True

    @staticmethod
    def get_available_gb() -> float:
        return psutil.virtual_memory().available / (1024 ** 3)

    @staticmethod
    def log_status(label: str = ""):
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)
        used_pct = mem.percent
        logger.info(f"Memory [{label}]: {available_gb:.1f}GB / {total_gb:.1f}GB available ({used_pct:.0f}% used)")

    @staticmethod
    def safe_max_features(n_rows: int, n_bytes_per_col: int = 8) -> int:
        mem = psutil.virtual_memory()
        available_bytes = mem.available * 0.3
        max_cols = int(available_bytes / (n_rows * n_bytes_per_col))
        return max(max_cols, 10)
