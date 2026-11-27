"""파라미터 비교 실험.

정확도·메모리 측정은 한 번의 스트림 통과에서 여러 설정에 같은 해시를 공유해
계산한다. 설정별 처리시간은 해시 공유의 영향을 받지 않도록 별도 단독 통과로
측정한다.
"""

import argparse
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamalgo import BloomFilter, CountMinSketch, HyperLogLog, ReservoirR
from streamalgo.groundtruth import MovieLensGroundTruth
from streamalgo.hashing import hash128
from streamalgo.measure import throughput
from streamalgo.stream import movielens

BITS_PER_ELEMENT = [4, 6, 8, 10, 12, 16]
BLOOM_K = [1, 2, 3, 5, 7, 10]
CMS_WIDTH = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
CMS_DEPTH = [1, 2, 3, 5, 7]
HLL_P = [4, 6, 8, 10, 12, 14, 16]
HLL_SALTS = 5
RESERVOIR_K = [100, 1_000, 10_000, 50_000, 100_000]
RESERVOIR_TRIALS = 10
ABSENT_QUERIES = 100_000


def bloom_sweep(path, gt):
    n = gt.distinct_pairs()
    filters = {}
    for bpe in BITS_PER_ELEMENT:
        for k in BLOOM_K:
            filters[(bpe, k)] = BloomFilter(m=bpe * n, k=k)

    for u, mv, _r, _ts in movielens(path):
        h1, h2 = hash128(f"{u}:{mv}".encode())
        for bf in filters.values():
            bf.add_hashed(h1, h2)

    rng = random.Random(777)
    absent = []
    while len(absent) < ABSENT_QUERIES:
        u = rng.randint(1, 6040)
        mv = rng.randint(3953, 12000)
        if (u, mv) not in gt.pairs:
            absent.append(f"{u}:{mv}".encode())
    absent_hashes = [hash128(key) for key in absent]

    rows = []
    for (bpe, k), bf in filters.items():
        fp = sum(1 for h1, h2 in absent_hashes if bf.contains_hashed(h1, h2))
        rows.append({
            "bits_per_element": bpe,
            "k": k,
            "m": bf.m,
            "memory_bytes": bf.nbytes(),
            "fill_ratio": bf.fill_ratio(),
            "fpr_measured": fp / len(absent_hashes),
            "fpr_theoretical": bf.expected_fpr(),
            "k_optimal": round(bpe * 0.693147),
        })
    return rows


def bloom_time_sweep(path, gt, ks=(1, 3, 5, 7, 10), bpe=10):
    rows = []
    for k in ks:
        bf = BloomFilter(m=bpe * gt.distinct_pairs(), k=k)
        t0 = time.perf_counter()
        for u, mv, _r, _ts in movielens(path):
            bf.add(f"{u}:{mv}")
        elapsed = time.perf_counter() - t0
        rows.append({"k": k, "bits_per_element": bpe, "time_sec": elapsed,
                     "throughput_rps": throughput(gt.records, elapsed)})
    return rows


def cms_sweep(path, gt):
    sketches = {}
    for w in CMS_WIDTH:
        for d in CMS_DEPTH:
            sketches[(w, d)] = CountMinSketch(width=w, depth=d)
    conservative = {(w, 3): CountMinSketch(width=w, depth=3, conservative=True)
                    for w in CMS_WIDTH}

    for _u, mv, _r, _ts in movielens(path):
        h1, h2 = hash128(str(mv).encode())
        for cms in sketches.values():
            cms.add_hashed(h1, h2)
        for cms in conservative.values():
            cms.add_hashed(h1, h2)

    exact = gt.movie_counts
    ranked = sorted(exact.items(), key=lambda kv: -kv[1])
    exact_top20 = [i for i, _ in ranked[:20]]
    head = ranked[:max(1, len(ranked) // 10)]
    tail = ranked[-max(1, len(ranked) // 10):]
    hashes = {item: hash128(str(item).encode()) for item in exact}

    def report(cms, w, d, cons):
        rel = []
        for item, true_c in exact.items():
            h1, h2 = hashes[item]
            rel.append((cms.estimate_hashed(h1, h2) - true_c) / true_c)
        est_top = [i for i, _ in sorted(
            ((i, cms.estimate_hashed(*hashes[i])) for i in exact),
            key=lambda kv: -kv[1])[:20]]
        return {
            "width": w,
            "depth": d,
            "conservative": cons,
            "memory_bytes": cms.nbytes(),
            "rel_err_mean": statistics.mean(rel),
            "rel_err_median": statistics.median(rel),
            "rel_err_max": max(rel),
            "rel_err_head10pct_mean": statistics.mean(
                (cms.estimate_hashed(*hashes[i]) - c) / c for i, c in head),
            "rel_err_tail10pct_mean": statistics.mean(
                (cms.estimate_hashed(*hashes[i]) - c) / c for i, c in tail),
            "top20_overlap": len(set(exact_top20) & set(est_top)),
            "error_bound_eN": cms.error_bound(),
        }

    rows = [report(cms, w, d, False) for (w, d), cms in sketches.items()]
    rows += [report(cms, w, d, True) for (w, d), cms in conservative.items()]
    return rows


def cms_time_sweep(path, gt, depths=(1, 3, 5, 7), width=2048):
    rows = []
    for d in depths:
        cms = CountMinSketch(width=width, depth=d)
        t0 = time.perf_counter()
        for _u, mv, _r, _ts in movielens(path):
            cms.add(mv)
        elapsed = time.perf_counter() - t0
        rows.append({"depth": d, "width": width, "time_sec": elapsed,
                     "throughput_rps": throughput(gt.records, elapsed)})
    return rows


def hll_sweep(path, gt):
    sketches = {(p, s): HyperLogLog(p=p) for p in HLL_P for s in range(HLL_SALTS)}
    for u, mv, _r, _ts in movielens(path):
        base = f"{u}:{mv}"
        for s in range(HLL_SALTS):
            h1, _ = hash128(f"{s}|{base}".encode())
            for p in HLL_P:
                sketches[(p, s)].add_hashed(h1)

    exact = gt.distinct_pairs()
    rows = []
    for p in HLL_P:
        errs = [(sketches[(p, s)].count() - exact) / exact for s in range(HLL_SALTS)]
        hll = sketches[(p, 0)]
        rows.append({
            "p": p,
            "registers": hll.m,
            "memory_bytes": hll.nbytes(),
            "exact": exact,
            "estimate_mean": statistics.mean(
                sketches[(p, s)].count() for s in range(HLL_SALTS)),
            "rel_err_mean": statistics.mean(errs),
            "rel_err_abs_mean": statistics.mean(abs(e) for e in errs),
            "rel_err_abs_max": max(abs(e) for e in errs),
            "rel_err_stdev": statistics.stdev(errs) if HLL_SALTS > 1 else 0.0,
            "std_error_theoretical": hll.std_error(),
        })
    return rows


def hll_time_sweep(path, gt, ps=(8, 12, 14, 16)):
    rows = []
    for p in ps:
        hll = HyperLogLog(p=p)
        t0 = time.perf_counter()
        for u, mv, _r, _ts in movielens(path):
            hll.add(f"{u}:{mv}")
        elapsed = time.perf_counter() - t0
        rows.append({"p": p, "time_sec": elapsed,
                     "throughput_rps": throughput(gt.records, elapsed)})
    return rows


def _tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(x, 0.0) - q.get(x, 0.0)) for x in keys)


def reservoir_sweep(path, gt):
    samplers = {(k, t): ReservoirR(k, seed=5000 + t)
                for k in RESERVOIR_K for t in range(RESERVOIR_TRIALS)}
    for _u, mv, r, _ts in movielens(path):
        item = (mv, r)
        for rs in samplers.values():
            rs.add(item)

    exact_dist = gt.rating_distribution()
    exact_mean = sum(r * p for r, p in exact_dist.items())
    rows = []
    for k in RESERVOIR_K:
        tvds, mean_errs, coverage = [], [], []
        for t in range(RESERVOIR_TRIALS):
            res = samplers[(k, t)].reservoir
            hist = {}
            for _mv, r in res:
                hist[r] = hist.get(r, 0) + 1
            dist = {r: c / len(res) for r, c in hist.items()}
            tvds.append(_tvd(exact_dist, dist))
            mean_errs.append(abs(sum(r * p for r, p in dist.items()) - exact_mean))
            coverage.append(len({mv for mv, _r in res}) / gt.distinct_movies())
        rows.append({
            "k": k,
            "memory_bytes_payload": k * 16,
            "sample_fraction": k / gt.records,
            "tvd_mean": statistics.mean(tvds),
            "tvd_stdev": statistics.stdev(tvds),
            "tvd_max": max(tvds),
            "mean_rating_abs_err_mean": statistics.mean(mean_errs),
            "movie_coverage_mean": statistics.mean(coverage),
        })
    return rows


def reservoir_time_sweep(path, gt, ks=(1_000, 10_000, 100_000)):
    rows = []
    for k in ks:
        rs = ReservoirR(k, seed=42)
        t0 = time.perf_counter()
        for _u, mv, r, _ts in movielens(path):
            rs.add((mv, r))
        elapsed = time.perf_counter() - t0
        rows.append({"k": k, "time_sec": elapsed,
                     "throughput_rps": throughput(gt.records, elapsed)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default="data/ml-1m/ratings.dat")
    ap.add_argument("--out", default="results/params_movielens.json")
    args = ap.parse_args()

    gt = MovieLensGroundTruth().build(movielens(args.ratings))
    print(f"ground truth ready: {gt.records:,} records")

    out = {"records": gt.records, "distinct_pairs": gt.distinct_pairs()}
    out["bloom"] = bloom_sweep(args.ratings, gt)
    print("bloom sweep done")
    out["bloom_time"] = bloom_time_sweep(args.ratings, gt)
    out["cms"] = cms_sweep(args.ratings, gt)
    print("cms sweep done")
    out["cms_time"] = cms_time_sweep(args.ratings, gt)
    out["hll"] = hll_sweep(args.ratings, gt)
    print("hll sweep done")
    out["hll_time"] = hll_time_sweep(args.ratings, gt)
    out["reservoir"] = reservoir_sweep(args.ratings, gt)
    out["reservoir_time"] = reservoir_time_sweep(args.ratings, gt)
    print("reservoir sweep done")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
