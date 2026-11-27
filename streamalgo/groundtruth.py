"""정확한 결과를 전부 메모리에 올려 계산하는 비교 기준."""

from collections import Counter

from .measure import deep_sizeof


class MovieLensGroundTruth:
    def __init__(self):
        self.pairs = set()
        self.movie_counts = Counter()
        self.user_counts = Counter()
        self.rating_hist = Counter()
        self.records = 0

    def feed(self, user, movie, rating, ts):
        self.pairs.add((user, movie))
        self.movie_counts[movie] += 1
        self.user_counts[user] += 1
        self.rating_hist[rating] += 1
        self.records += 1

    def build(self, stream):
        for rec in stream:
            self.feed(*rec)
        return self

    def distinct_pairs(self):
        return len(self.pairs)

    def distinct_movies(self):
        return len(self.movie_counts)

    def distinct_users(self):
        return len(self.user_counts)

    def rating_distribution(self):
        total = sum(self.rating_hist.values())
        return {r: c / total for r, c in sorted(self.rating_hist.items())}

    def sizes(self):
        return {
            "pairs_set_bytes": deep_sizeof(self.pairs),
            "movie_counts_bytes": deep_sizeof(self.movie_counts),
            "user_counts_bytes": deep_sizeof(self.user_counts),
        }


class RetailGroundTruth:
    def __init__(self):
        self.invoices = set()
        self.stock_counts = Counter()
        self.pairs = set()
        self.records = 0

    def feed(self, invoice, stock, customer):
        self.invoices.add(invoice)
        self.stock_counts[stock] += 1
        self.pairs.add((customer, stock))
        self.records += 1

    def build(self, stream):
        for rec in stream:
            self.feed(*rec)
        return self

    def sizes(self):
        return {
            "invoices_set_bytes": deep_sizeof(self.invoices),
            "stock_counts_bytes": deep_sizeof(self.stock_counts),
            "pairs_set_bytes": deep_sizeof(self.pairs),
        }
