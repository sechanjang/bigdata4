import sys
import time
import tracemalloc


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def peak_traced(fn, *args, **kwargs):
    tracemalloc.start()
    tracemalloc.reset_peak()
    result = fn(*args, **kwargs)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak


def deep_sizeof(obj, _seen=None):
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return 0
    _seen.add(oid)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            size += deep_sizeof(k, _seen) + deep_sizeof(v, _seen)
    elif isinstance(obj, (set, frozenset, list, tuple)):
        for item in obj:
            size += deep_sizeof(item, _seen)
    return size


def throughput(records, seconds):
    return records / seconds if seconds > 0 else float("nan")
