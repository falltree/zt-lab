import time
import functools
import logging

def get_logger():
    return logging.getLogger('retry')

def retry(times=3, delay=1, backoff=2):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            last_exception = None
            for attempt in range(times):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    wait_time = delay * (backoff ** attempt)
                    logger.warning(f"Attempt {attempt + 1}/{times} failed: {str(e)}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
            logger.error(f"All {times} attempts failed: {str(last_exception)}")
            raise last_exception
        return wrapper
    return decorator