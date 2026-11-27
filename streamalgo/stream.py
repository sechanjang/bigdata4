"""스트림 리더: 파일을 한 줄씩 읽어 레코드를 하나씩 내보낸다."""

import csv


def movielens(path, limit=None):
    with open(path, "r", encoding="latin-1") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                return
            parts = line.rstrip("\n").split("::")
            if len(parts) != 4:
                continue
            yield int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])


def online_retail(path, limit=None):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                return
            if len(row) < 8:
                continue
            yield row[0], row[1], row[6]


def count_records(iterator):
    n = 0
    for _ in iterator:
        n += 1
    return n
