import math

from .hashing import hash128, to_bytes


def _alpha(m):
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    def __init__(self, p=14):
        if not 4 <= p <= 18:
            raise ValueError("p는 4~18")
        self.p = p
        self.m = 1 << p
        self.alpha = _alpha(self.m)
        self.registers = bytearray(self.m)
        self.w_bits = 64 - p

    def add(self, key):
        h1, _ = hash128(to_bytes(key))
        self.add_hashed(h1)

    def add_hashed(self, h):
        idx = h & (self.m - 1)
        w = h >> self.p
        rho = self.w_bits - w.bit_length() + 1 if w else self.w_bits + 1
        if self.registers[idx] < rho:
            self.registers[idx] = rho

    def count(self):
        regs = self.registers
        m = self.m
        z = 0.0
        zeros = 0
        for r in regs:
            z += 1.0 / (1 << r)
            if r == 0:
                zeros += 1
        est = self.alpha * m * m / z
        if est <= 2.5 * m and zeros:
            return m * math.log(m / zeros)
        return est

    def nbytes(self):
        return len(self.registers)

    def std_error(self):
        return 1.04 / math.sqrt(self.m)

    def params(self):
        return {"p": self.p, "m": self.m, "bytes": self.nbytes()}


class FlajoletMartinPCSA:
    """확률적 카운팅 + 추계적 평균화(원 FM 알고리즘 계열)."""

    PHI = 0.77351

    def __init__(self, num_maps=1024):
        self.num_maps = num_maps
        self.bits = [0] * num_maps
        self.sel_bits = max(1, num_maps.bit_length() - 1)

    def add(self, key):
        h1, _ = hash128(to_bytes(key))
        self.add_hashed(h1)

    def add_hashed(self, h):
        idx = h & (self.num_maps - 1)
        w = h >> self.sel_bits
        r = (w & -w).bit_length() - 1 if w else 63
        self.bits[idx] |= 1 << r

    def count(self):
        total = 0
        for b in self.bits:
            inv = ~b
            total += (inv & -inv).bit_length() - 1
        return self.num_maps / self.PHI * (2 ** (total / self.num_maps))

    def nbytes(self):
        return self.num_maps * 8

    def params(self):
        return {"num_maps": self.num_maps, "bytes": self.nbytes()}
