from __future__ import annotations
import time
import random
from typing import Callable, Any


def retry_with_backoff(func: Callable, max_retries: int = 4, base_delay: float = 15.0) -> Any:
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            err = str(e)
            is_rate_limit = "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower()
            if is_rate_limit and attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt) * (0.8 + 0.4 * random.random())
                print(f"[Retry] Rate limited. Waiting {delay:.0f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(delay)
            else:
                raise