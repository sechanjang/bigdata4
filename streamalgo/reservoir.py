import math
import random


class ReservoirR:
    """Vitter Algorithm R."""

    def __init__(self, k, seed=None):
        self.k = k
        self.rng = random.Random(seed)
        self.reservoir = []
        self.seen = 0

    def add(self, item):
        self.seen += 1
        if len(self.reservoir) < self.k:
            self.reservoir.append(item)
            return
        j = self.rng.randint(0, self.seen - 1)
        if j < self.k:
            self.reservoir[j] = item

    def nbytes(self):
        return 8 * self.k

    def params(self):
        return {"algorithm": "R", "k": self.k}


class ReservoirL:
    """Li Algorithm L: 건너뛸 개수를 기하분포로 계산."""

    def __init__(self, k, seed=None):
        self.k = k
        self.rng = random.Random(seed)
        self.reservoir = []
        self.seen = 0
        self.w = 1.0
        self.next_idx = k

    def add(self, item):
        self.seen += 1
        if len(self.reservoir) < self.k:
            self.reservoir.append(item)
            if len(self.reservoir) == self.k:
                self._draw()
            return
        if self.seen - 1 == self.next_idx:
            self.reservoir[self.rng.randrange(self.k)] = item
            self._draw()

    def _draw(self):
        self.w *= math.exp(math.log(self.rng.random()) / self.k)
        gap = math.floor(math.log(self.rng.random()) / math.log1p(-self.w))
        self.next_idx = self.seen + gap

    def nbytes(self):
        return 8 * self.k

    def params(self):
        return {"algorithm": "L", "k": self.k}
