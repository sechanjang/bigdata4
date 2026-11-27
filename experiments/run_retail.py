"""두 번째 데이터셋(Online Retail)에서 같은 설정을 재검증한다.

MovieLens의 영화 키 공간은 3,706개뿐이어서 CMS의 메모리 이득이 작다. 여기서는
(고객, 상품) 쌍이라는 고차원 키 공간에서 같은 스케치를 돌려 비교한다.
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamalgo import BloomFilter, CountMinSketch, HyperLogLog
from streamalgo.measure import deep_sizeof, throughput
from streamalgo.stream import online_retail


def build_ground_truth(path):
    invoices = set()
    stock_counts = Counter()
    pair_counts = Counter()
    records = 0
    t0 = time.perf_counter()
    for invoice, stock, customer in online_retail(path):
        invoices.add(invoice)
        stock_counts[stock] += 1
        pair_counts[(customer, stock)] += 1
        records += 1
    elapsed = time.perf_counter() - t0
    return {
        "records": records,
        "time_sec": elapsed,
        "throughput_rps": throughput(records, elapsed),
        "distinct_invoices": len(invoices),
        "distinct_stock": len(stock_counts),
        "distinct_pairs": len(pair_counts),
        "invoices_set_bytes": deep_sizeof(invoices),
        "stock_counts_bytes": deep_sizeof(stock_counts),
        "pair_counts_bytes": deep_sizeof(pair_counts),
    }, invoices, stock_counts, pair_counts


def cms_report(cms, exact, encode=str):
    rel = [(cms.estimate(encode(i)) - c) / c for i, c in exact.items()]
    ranked = sorted(exact.items(), key=lambda kv: -kv[1])
    head = ranked[:max(1, len(ranked) // 10)]
    tail = ranked[-max(1, len(ranked) // 10):]
    exact_top20 = [i for i, _ in ranked[:20]]
    est_top20 = [i for i, _ in sorted(((i, cms.estimate(encode(i))) for i in exact),
                                      key=lambda kv: -kv[1])[:20]]
    return {
        "params": cms.params(),
        "items": len(exact),
        "underestimates": sum(1 for e in rel if e < 0),
        "exact_hits": sum(1 for e in rel if e == 0),
        "rel_err_mean": statistics.mean(rel),
        "rel_err_median": statistics.median(rel),
        "rel_err_max": max(rel),
        "rel_err_head10pct_mean": statistics.mean(
            (cms.estimate(encode(i)) - c) / c for i, c in head),
        "rel_err_tail10pct_mean": statistics.mean(
            (cms.estimate(encode(i)) - c) / c for i, c in tail),
        "top20_overlap": len(set(exact_top20) & set(est_top20)),
        "memory_bytes": cms.nbytes(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/retail/online_retail.csv")
    ap.add_argument("--out", default="results/main_retail.json")
    args = ap.parse_args()

    gt, invoices, stock_counts, pair_counts = build_ground_truth(args.csv)
    print(f"[ground truth] {gt['records']:,} records, "
          f"pairs={gt['distinct_pairs']:,}, stock={gt['distinct_stock']:,}")
    out = {"dataset": "Online Retail (UCI)", "ground_truth": gt}

    bf = BloomFilter(capacity=gt["distinct_pairs"], error_rate=0.01)
    t0 = time.perf_counter()
    for invoice, stock, customer in online_retail(args.csv):
        bf.add(f"{customer}|{stock}")
    insert_time = time.perf_counter() - t0
    rng = random.Random(20243568)
    stock_list = sorted(stock_counts)
    absent = []
    while len(absent) < 100_000:
        customer = str(rng.randint(90000, 120000))
        stock = stock_list[rng.randrange(len(stock_list))]
        if (customer, stock) not in pair_counts:
            absent.append(f"{customer}|{stock}")
    fp = sum(1 for key in absent if key in bf)
    fn = sum(1 for (c, s) in pair_counts if f"{c}|{s}" not in bf)
    out["bloom"] = {
        "params": bf.params(),
        "insert_time_sec": insert_time,
        "insert_throughput_rps": throughput(gt["records"], insert_time),
        "memory_bytes": bf.nbytes(),
        "exact_set_bytes": gt["pair_counts_bytes"],
        "false_negatives": fn,
        "false_positives": fp,
        "absent_queries": len(absent),
        "insertions": bf.n,
        "distinct_keys": gt["distinct_pairs"],
        "fpr_measured": fp / len(absent),
        "fpr_theoretical": bf.expected_fpr(n=gt["distinct_pairs"]),
        "fill_ratio": bf.fill_ratio(),
    }
    print(f"[bloom] FPR={out['bloom']['fpr_measured']:.4f}")

    cms_stock = CountMinSketch(width=2048, depth=5)
    cms_pair = CountMinSketch(width=2048, depth=5)
    cms_pair_wide = CountMinSketch(width=65536, depth=5)
    t0 = time.perf_counter()
    for invoice, stock, customer in online_retail(args.csv):
        cms_stock.add(stock)
    stock_time = time.perf_counter() - t0
    for invoice, stock, customer in online_retail(args.csv):
        cms_pair.add(f"{customer}|{stock}")
        cms_pair_wide.add(f"{customer}|{stock}")

    out["cms_stock"] = cms_report(cms_stock, stock_counts)
    out["cms_stock"]["insert_time_sec"] = stock_time
    out["cms_stock"]["exact_dict_bytes"] = gt["stock_counts_bytes"]
    pair_key = lambda kv: f"{kv[0]}|{kv[1]}"
    out["cms_pair"] = cms_report(cms_pair, pair_counts, encode=pair_key)
    out["cms_pair"]["exact_dict_bytes"] = gt["pair_counts_bytes"]
    out["cms_pair_wide"] = cms_report(cms_pair_wide, pair_counts, encode=pair_key)
    out["cms_pair_wide"]["exact_dict_bytes"] = gt["pair_counts_bytes"]
    print(f"[cms] stock rel_err_mean={out['cms_stock']['rel_err_mean']:.3f}, "
          f"pair(w=65536) rel_err_mean={out['cms_pair_wide']['rel_err_mean']:.3f}")

    hll = HyperLogLog(p=14)
    t0 = time.perf_counter()
    for invoice, stock, customer in online_retail(args.csv):
        hll.add(invoice)
    hll_time = time.perf_counter() - t0
    est = hll.count()
    exact = gt["distinct_invoices"]
    out["hll_invoices"] = {
        "params": hll.params(),
        "insert_time_sec": hll_time,
        "insert_throughput_rps": throughput(gt["records"], hll_time),
        "memory_bytes": hll.nbytes(),
        "exact": exact,
        "estimate": est,
        "rel_error": (est - exact) / exact,
        "std_error_theoretical": hll.std_error(),
        "exact_set_bytes": gt["invoices_set_bytes"],
    }
    print(f"[hll] invoices est={est:,.0f} exact={exact:,} "
          f"err={(est-exact)/exact*100:.2f}%")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
