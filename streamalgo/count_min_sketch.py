import math
from array import array

from .hashing import derive, hash128, to_bytes


class CountMinSketch:
    def __init__(self, width=None, depth=None, epsilon=None, delta=None,
                 conservative=False):
        if width is None:
            width = int(math.ceil(math.e / epsilon))
        if depth is None:
            depth = int(math.ceil(math.log(1.0 / delta)))
        self.width = int(width)
        self.depth = int(depth)
        self.conservative = conservative
        self.table = array("I", [0]) * (self.width * self.depth)
        self.total = 0

    def _positions(self, h1, h2):
        w = self.width
        return [r * w + derive(h1, h2, r) % w for r in range(self.depth)]

    def add(self, key, count=1):
        h1, h2 = hash128(to_bytes(key))
        self.add_hashed(h1, h2, count)

    def add_hashed(self, h1, h2, count=1):
        t = self.table
        pos = self._positions(h1, h2)
        if self.conservative:
            cur = min(t[p] for p in pos)
            target = cur + count
            for p in pos:
                if t[p] < target:
                    t[p] = target
        else:
            for p in pos:
                t[p] += count
        self.total += count

    def estimate(self, key):
        h1, h2 = hash128(to_bytes(key))
        return self.estimate_hashed(h1, h2)

    def estimate_hashed(self, h1, h2):
        t = self.table
        return min(t[p] for p in self._positions(h1, h2))

    def nbytes(self):
        return self.table.itemsize * len(self.table)

    def error_bound(self):
        return math.e / self.width * self.total

    def params(self):
        return {"width": self.width, "depth": self.depth,
                "conservative": self.conservative, "bytes": self.nbytes()}
