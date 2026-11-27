"""본 실험: 기본 파라미터에서 4개 알고리즘의 정확도·메모리·처리시간을 측정한다."""

import argparse
import json
import os
import random
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamalgo import (BloomFilter, CountMinSketch, FlajoletMartinPCSA,
                        HyperLogLog, ReservoirL, ReservoirR)
from streamalgo.groundtruth import MovieLensGroundTruth
from streamalgo.measure import deep_sizeof, throughput
from streamalgo.stream import movielens

ABSENT_QUERIES = 200_000
PRESENT_QUERIES = 200_000


def baseline_pass(path):
    t0 = time.perf_counter()
    n = 0
    for _ in movielens(path):
        n += 1
    return n, time.perf_counter() - t0


def run_ground_truth(path):
    t0 = time.perf_counter()
    gt = MovieLensGroundTruth().build(movielens(path))
    elapsed = time.perf_counter() - t0

    tracemalloc.start()
    tracemalloc.reset_peak()
    gt2 = MovieLensGroundTruth().build(movielens(path, limit=200_000))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del gt2

    sizes = gt.sizes()
    return gt, {
        "records": gt.records,
        "time_sec": elapsed,
        "throughput_rps": throughput(gt.records, elapsed),
        "structure_bytes": sizes,
        "traced_peak_bytes_200k": peak,
        "distinct_pairs": gt.distinct_pairs(),
        "distinct_movies": gt.distinct_movies(),
        "distinct_users": gt.distinct_users(),
        "rating_distribution": gt.rating_distribution(),
    }


def bloom_experiment(path, gt, m=None, k=None, capacity=1_000_000, error_rate=0.01,
                     seed=20243568):
    bf = BloomFilter(capacity=capacity, error_rate=error_rate, m=m, k=k)
    t0 = time.perf_counter()
    for u, mv, _r, _ts in movielens(path):
        bf.add(f"{u}:{mv}")
    insert_time = time.perf_counter() - t0

    rng = random.Random(seed)
    present = gt.pairs if len(gt.pairs) <= PRESENT_QUERIES else rng.sample(
        sorted(gt.pairs), PRESENT_QUERIES)
    false_negatives = sum(1 for u, mv in present if f"{u}:{mv}" not in bf)

    absent = []
    while len(absent) < ABSENT_QUERIES:
        u = rng.randint(1, 6040)
        mv = rng.randint(3953, 12000)
        if (u, mv) not in gt.pairs:
            absent.append((u, mv))
    t0 = time.perf_counter()
    false_positives = sum(1 for u, mv in absent if f"{u}:{mv}" in bf)
    query_time = time.perf_counter() - t0

    return {
        "params": bf.params(),
        "insert_time_sec": insert_time,
        "insert_throughput_rps": throughput(gt.records, insert_time),
        "query_time_sec": query_time,
        "query_throughput_rps": throughput(len(absent), query_time),
        "memory_bytes": bf.nbytes(),
        "false_negatives": false_negatives,
        "present_queries": len(present),
        "absent_queries": len(absent),
        "false_positives": false_positives,
        "fpr_measured": false_positives / len(absent),
        "fpr_theoretical": bf.expected_fpr(),
        "fpr_from_fill": bf.fpr_from_fill(),
        "fill_ratio": bf.fill_ratio(),
        "bits_per_element": bf.m / bf.n,
    }


def _cms_error_report(cms, exact):
    abs_err, rel_err = [], []
    for item, true_c in exact.items():
        est = cms.estimate(item)
        abs_err.append(est - true_c)
        rel_err.append((est - true_c) / true_c)
    ranked = sorted(exact.items(), key=lambda kv: -kv[1])
    head = ranked[:max(1, len(ranked) // 10)]
    tail = ranked[-max(1, len(ranked) // 10):]
    head_rel = [(cms.estimate(i) - c) / c for i, c in head]
    tail_rel = [(cms.estimate(i) - c) / c for i, c in tail]

    exact_top = [i for i, _ in ranked[:20]]
    est_top = [i for i, _ in sorted(
        ((i, cms.estimate(i)) for i in exact), key=lambda kv: -kv[1])[:20]]
    return {
        "items": len(exact),
        "underestimates": sum(1 for e in abs_err if e < 0),
        "exact_hits": sum(1 for e in abs_err if e == 0),
        "abs_err_mean": statistics.mean(abs_err),
        "abs_err_median": statistics.median(abs_err),
        "abs_err_max": max(abs_err),
        "rel_err_mean": statistics.mean(rel_err),
        "rel_err_median": statistics.median(rel_err),
        "rel_err_p95": sorted(rel_err)[int(0.95 * (len(rel_err) - 1))],
        "rel_err_max": max(rel_err),
        "rel_err_head10pct_mean": statistics.mean(head_rel),
        "rel_err_tail10pct_mean": statistics.mean(tail_rel),
        "top20_overlap": len(set(exact_top) & set(est_top)),
        "top20_rank_identical": exact_top == est_top,
        "error_bound_eN": cms.error_bound(),
    }


def cms_experiment(path, gt, width=2048, depth=5, conservative=False):
    cms = CountMinSketch(width=width, depth=depth, conservative=conservative)
    t0 = time.perf_counter()
    for _u, mv, _r, _ts in movielens(path):
        cms.add(mv)
    insert_time = time.perf_counter() - t0
    report = _cms_error_report(cms, gt.movie_counts)
    report.update({
        "params": cms.params(),
        "insert_time_sec": insert_time,
        "insert_throughput_rps": throughput(gt.records, insert_time),
        "memory_bytes": cms.nbytes(),
        "exact_dict_bytes": deep_sizeof(gt.movie_counts),
    })
    return report


def hll_experiment(path, gt, p=14, pcsa_maps=1024):
    hll = HyperLogLog(p=p)
    t0 = time.perf_counter()
    for u, mv, _r, _ts in movielens(path):
        hll.add(f"{u}:{mv}")
    insert_time = time.perf_counter() - t0
    est = hll.count()
    exact = gt.distinct_pairs()

    pcsa = FlajoletMartinPCSA(num_maps=pcsa_maps)
    t0 = time.perf_counter()
    for u, mv, _r, _ts in movielens(path):
        pcsa.add(f"{u}:{mv}")
    pcsa_time = time.perf_counter() - t0
    pcsa_est = pcsa.count()

    hll_movie = HyperLogLog(p=p)
    hll_user = HyperLogLog(p=p)
    for u, mv, _r, _ts in movielens(path):
        hll_movie.add(mv)
        hll_user.add(u)

    return {
        "params": hll.params(),
        "insert_time_sec": insert_time,
        "insert_throughput_rps": throughput(gt.records, insert_time),
        "memory_bytes": hll.nbytes(),
        "exact_distinct_pairs": exact,
        "estimate_pairs": est,
        "rel_error_pairs": (est - exact) / exact,
        "std_error_theoretical": hll.std_error(),
        "exact_set_bytes": deep_sizeof(gt.pairs),
        "movies_exact": gt.distinct_movies(),
        "movies_estimate": hll_movie.count(),
        "movies_rel_error": (hll_movie.count() - gt.distinct_movies()) / gt.distinct_movies(),
        "users_exact": gt.distinct_users(),
        "users_estimate": hll_user.count(),
        "users_rel_error": (hll_user.count() - gt.distinct_users()) / gt.distinct_users(),
        "pcsa": {
            "params": pcsa.params(),
            "estimate": pcsa_est,
            "rel_error": (pcsa_est - exact) / exact,
            "insert_time_sec": pcsa_time,
            "memory_bytes": pcsa.nbytes(),
        },
    }


def _tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(x, 0.0) - q.get(x, 0.0)) for x in keys)


def reservoir_experiment(path, gt, k=10_000, trials=10, algorithm="R"):
    cls = ReservoirR if algorithm == "R" else ReservoirL
    exact_dist = gt.rating_distribution()
    exact_mean = sum(r * p for r, p in exact_dist.items())
    tvds, mean_errs, times, distinct_movies = [], [], [], []

    for t in range(trials):
        rs = cls(k, seed=1000 + t)
        t0 = time.perf_counter()
        for _u, mv, r, _ts in movielens(path):
            rs.add((mv, r))
        times.append(time.perf_counter() - t0)

        hist = {}
        for _mv, r in rs.reservoir:
            hist[r] = hist.get(r, 0) + 1
        dist = {r: c / len(rs.reservoir) for r, c in hist.items()}
        tvds.append(_tvd(exact_dist, dist))
        mean_errs.append(sum(r * p for r, p in dist.items()) - exact_mean)
        distinct_movies.append(len({mv for mv, _r in rs.reservoir}))

    return {
        "params": {"k": k, "algorithm": algorithm, "trials": trials},
        "memory_bytes_payload": k * 16,
        "insert_time_sec_mean": statistics.mean(times),
        "insert_throughput_rps": throughput(gt.records, statistics.mean(times)),
        "tvd_mean": statistics.mean(tvds),
        "tvd_max": max(tvds),
        "tvd_stdev": statistics.stdev(tvds) if trials > 1 else 0.0,
        "mean_rating_exact": exact_mean,
        "mean_rating_abs_err_mean": statistics.mean(abs(e) for e in mean_errs),
        "mean_rating_err_stdev": statistics.stdev(mean_errs) if trials > 1 else 0.0,
        "distinct_movies_in_sample_mean": statistics.mean(distinct_movies),
        "distinct_movies_exact": gt.distinct_movies(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default="data/ml-1m/ratings.dat")
    ap.add_argument("--out", default="results/main_movielens.json")
    args = ap.parse_args()

    records, base_time = baseline_pass(args.ratings)
    print(f"[baseline] {records:,} records in {base_time:.2f}s "
          f"({throughput(records, base_time):,.0f} rec/s)")

    gt, gt_report = run_ground_truth(args.ratings)
    print(f"[ground truth] {gt_report['time_sec']:.2f}s, "
          f"pairs={gt_report['distinct_pairs']:,}, "
          f"set={gt_report['structure_bytes']['pairs_set_bytes']/2**20:.1f} MiB")

    out = {
        "dataset": "MovieLens 1M (ratings.dat)",
        "records": records,
        "baseline": {"time_sec": base_time,
                     "throughput_rps": throughput(records, base_time)},
        "ground_truth": gt_report,
    }

    out["bloom"] = bloom_experiment(args.ratings, gt)
    print(f"[bloom] FPR={out['bloom']['fpr_measured']:.4f} "
          f"(theory {out['bloom']['fpr_theoretical']:.4f}), "
          f"{out['bloom']['memory_bytes']/2**10:.0f} KiB")

    out["cms"] = cms_experiment(args.ratings, gt)
    out["cms_conservative"] = cms_experiment(args.ratings, gt, conservative=True)
    print(f"[cms] rel_err_mean={out['cms']['rel_err_mean']:.4f} "
          f"top20={out['cms']['top20_overlap']}/20")

    out["hll"] = hll_experiment(args.ratings, gt)
    print(f"[hll] est={out['hll']['estimate_pairs']:,.0f} "
          f"err={out['hll']['rel_error_pairs']*100:.2f}%")

    out["reservoir_R"] = reservoir_experiment(args.ratings, gt, algorithm="R")
    out["reservoir_L"] = reservoir_experiment(args.ratings, gt, algorithm="L")
    print(f"[reservoir] TVD={out['reservoir_R']['tvd_mean']:.5f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
