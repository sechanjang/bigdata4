import math

from .hashing import derive, hash128, to_bytes


class BloomFilter:
    def __init__(self, capacity=None, error_rate=0.01, m=None, k=None):
        if m is None:
            if capacity is None:
                raise ValueError("capacity 또는 m 필요")
            m = int(math.ceil(-capacity * math.log(error_rate) / (math.log(2) ** 2)))
        if k is None:
            if capacity is None:
                raise ValueError("capacity 또는 k 필요")
            k = max(1, int(round(m / capacity * math.log(2))))
        self.m = int(m)
        self.k = int(k)
        self.bits = bytearray((self.m + 7) // 8)
        self.n = 0

    def add(self, key):
        h1, h2 = hash128(to_bytes(key))
        self.add_hashed(h1, h2)

    def add_hashed(self, h1, h2):
        bits = self.bits
        m = self.m
        for i in range(self.k):
            p = derive(h1, h2, i) % m
            bits[p >> 3] |= 1 << (p & 7)
        self.n += 1

    def __contains__(self, key):
        h1, h2 = hash128(to_bytes(key))
        return self.contains_hashed(h1, h2)

    def contains_hashed(self, h1, h2):
        bits = self.bits
        m = self.m
        for i in range(self.k):
            p = derive(h1, h2, i) % m
            if not bits[p >> 3] & (1 << (p & 7)):
                return False
        return True

    def fill_ratio(self):
        return sum(bin(b).count("1") for b in self.bits) / self.m

    def expected_fpr(self, n=None):
        n = self.n if n is None else n
        return (1.0 - math.exp(-self.k * n / self.m)) ** self.k

    def fpr_from_fill(self):
        return self.fill_ratio() ** self.k

    def nbytes(self):
        return len(self.bits)

    def params(self):
        return {"m": self.m, "k": self.k, "n": self.n, "bytes": self.nbytes()}
