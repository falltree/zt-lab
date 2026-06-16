import logging
import os
import tempfile
from datetime import datetime
from collections import defaultdict

class AlphaLogger:
    _config_log_path = None

    @classmethod
    def set_config_path(cls, path):
        cls._config_log_path = path

    def __init__(self, name='zt-lab', log_dir=None, level=logging.INFO):
        if log_dir is None:
            log_dir = self._config_log_path or 'logs'

        log_dir_writable = False
        try:
            os.makedirs(log_dir, exist_ok=True)
            test_file = os.path.join(log_dir, f'.write_test_{os.getpid()}')
            with open(test_file, 'w') as f:
                f.write('test')
            os.remove(test_file)
            log_dir_writable = True
        except (PermissionError, OSError):
            log_dir = tempfile.gettempdir()

        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        if not self.logger.handlers:
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

            if log_dir_writable:
                try:
                    file_handler = logging.FileHandler(
                        os.path.join(log_dir, f'{name}_{datetime.now().strftime("%Y%m%d")}.log')
                    )
                    file_handler.setFormatter(formatter)
                    self.logger.addHandler(file_handler)
                except (PermissionError, OSError):
                    pass

            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        self.metrics = defaultdict(list)

    def info(self, message):
        self.logger.info(message)

    def warning(self, message):
        self.logger.warning(message)

    def error(self, message, exc_info=False):
        self.logger.error(message)

    def debug(self, message):
        self.logger.debug(message)

    def log_metric(self, name, value, timestamp=None):
        if timestamp is None:
            timestamp = datetime.now()
        self.metrics[name].append((timestamp, value))

    def get_metrics(self, name=None):
        if name:
            return self.metrics.get(name, [])
        return dict(self.metrics)
