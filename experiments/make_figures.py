"""실험 결과 JSON에서 보고서용 그림을 생성한다."""

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MIB = 2 ** 20
KIB = 2 ** 10


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fig_bloom(params, outdir):
    rows = params["bloom"]
    ks = sorted({r["k"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for k in ks:
        sub = sorted((r for r in rows if r["k"] == k),
                     key=lambda r: r["bits_per_element"])
        axes[0].plot([r["bits_per_element"] for r in sub],
                     [max(r["fpr_measured"], 1e-6) for r in sub],
                     marker="o", ms=3.5, label=f"k={k}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("bits per element (m/n)")
    axes[0].set_ylabel("false positive rate")
    axes[0].set_title("Bloom filter: FPR vs memory budget")
    axes[0].legend(fontsize=7, ncol=2)

    best = {}
    for r in rows:
        bpe = r["bits_per_element"]
        if bpe not in best or r["fpr_measured"] < best[bpe]["fpr_measured"]:
            best[bpe] = r
    bpes = sorted(best)
    axes[1].plot(bpes, [best[b]["fpr_measured"] for b in bpes],
                 marker="o", ms=4, label="measured (best k)")
    axes[1].plot(bpes, [best[b]["fpr_theoretical"] for b in bpes],
                 ls="--", marker="x", ms=4, label="theoretical")
    for b in bpes:
        axes[1].annotate(f"k={best[b]['k']}", (b, best[b]["fpr_measured"]),
                         textcoords="offset points", xytext=(4, 5), fontsize=7)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("bits per element (m/n)")
    axes[1].set_ylabel("false positive rate")
    axes[1].set_title("Measured vs theoretical FPR")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_bloom.png"))
    plt.close(fig)


def fig_cms(params, outdir):
    rows = [r for r in params["cms"] if not r["conservative"]]
    cons = [r for r in params["cms"] if r["conservative"]]
    depths = sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for d in depths:
        sub = sorted((r for r in rows if r["depth"] == d),
                     key=lambda r: r["memory_bytes"])
        axes[0].plot([r["memory_bytes"] / KIB for r in sub],
                     [max(r["rel_err_mean"], 1e-6) for r in sub],
                     marker="o", ms=3.5, label=f"depth={d}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("sketch size (KiB)")
    axes[0].set_ylabel("mean relative error")
    axes[0].set_title("Count-Min Sketch: error vs memory")
    axes[0].legend(fontsize=7)

    sub = sorted((r for r in rows if r["depth"] == 3), key=lambda r: r["width"])
    subc = sorted(cons, key=lambda r: r["width"])
    axes[1].plot([r["width"] for r in sub],
                 [r["rel_err_head10pct_mean"] for r in sub],
                 marker="o", ms=3.5, label="top 10% items")
    axes[1].plot([r["width"] for r in sub],
                 [r["rel_err_tail10pct_mean"] for r in sub],
                 marker="s", ms=3.5, label="bottom 10% items")
    axes[1].plot([r["width"] for r in subc],
                 [r["rel_err_tail10pct_mean"] for r in subc],
                 marker="^", ms=3.5, ls="--",
                 label="bottom 10%, conservative update")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("width (depth=3)")
    axes[1].set_ylabel("mean relative error")
    axes[1].set_title("Head vs tail items")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_cms.png"))
    plt.close(fig)


def fig_hll(params, outdir):
    rows = sorted(params["hll"], key=lambda r: r["p"])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ps = [r["p"] for r in rows]
    ax.errorbar(ps, [abs(r["rel_err_mean"]) for r in rows],
                yerr=[r["rel_err_stdev"] for r in rows],
                marker="o", ms=4, capsize=3, label="measured |error| (5 hash seeds)")
    ax.plot(ps, [r["std_error_theoretical"] for r in rows], ls="--",
            marker="x", ms=4, label=r"theoretical $1.04/\sqrt{m}$")
    ax2 = ax.twinx()
    ax2.plot(ps, [r["memory_bytes"] / KIB for r in rows], color="gray",
             ls=":", marker=".", label="memory")
    ax2.set_ylabel("registers (KiB)")
    ax2.set_yscale("log")
    ax2.grid(False)
    ax.set_yscale("log")
    ax.set_xlabel("precision p")
    ax.set_ylabel("relative error of distinct count")
    ax.set_title("HyperLogLog: precision vs error and memory")
    lines, labels = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(lines + l2, labels + lb2, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_hll.png"))
    plt.close(fig)


def fig_reservoir(params, outdir):
    rows = sorted(params["reservoir"], key=lambda r: r["k"])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ks = [r["k"] for r in rows]
    ax.errorbar(ks, [r["tvd_mean"] for r in rows],
                yerr=[r["tvd_stdev"] for r in rows], marker="o", ms=4,
                capsize=3, label="measured TVD (10 seeds)")
    ax.plot(ks, [0.5 * math.sqrt(1.0 / k) for k in ks], ls="--",
            label=r"$\propto 1/\sqrt{k}$ reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("reservoir size k")
    ax.set_ylabel("total variation distance (rating distribution)")
    ax.set_title("Reservoir sampling: sample size vs distribution error")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_reservoir.png"))
    plt.close(fig)


def fig_throughput_memory(main, params, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = ["stream parse\n(baseline)", "exact\n(ground truth)", "Bloom\nm/n=9.6, k=7",
              "CMS\n2048x5", "HLL\np=14", "Reservoir\nk=10,000"]
    values = [
        main["baseline"]["throughput_rps"],
        main["ground_truth"]["throughput_rps"],
        main["bloom"]["insert_throughput_rps"],
        main["cms"]["insert_throughput_rps"],
        main["hll"]["insert_throughput_rps"],
        main["reservoir_R"]["insert_throughput_rps"],
    ]
    colors = ["#999999", "#444444", "#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    axes[0].bar(range(len(values)), [v / 1000 for v in values], color=colors)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=6.5)
    axes[0].set_ylabel("throughput (thousand records/s)")
    axes[0].set_title("Single-pass ingestion throughput")
    for i, v in enumerate(values):
        axes[0].annotate(f"{v/1000:,.0f}k", (i, v / 1000),
                         ha="center", va="bottom", fontsize=7)

    tasks = ["membership\n(1M pairs)", "frequency\n(3,706 movies)",
             "distinct count\n(1M pairs)", "uniform sample\n(k=10,000)"]
    exact_mem = [
        main["ground_truth"]["structure_bytes"]["pairs_set_bytes"],
        main["cms"]["exact_dict_bytes"],
        main["hll"]["exact_set_bytes"],
        main["ground_truth"]["structure_bytes"]["pairs_set_bytes"],
    ]
    approx_mem = [
        main["bloom"]["memory_bytes"],
        main["cms"]["memory_bytes"],
        main["hll"]["memory_bytes"],
        main["reservoir_R"]["memory_bytes_payload"],
    ]
    x = range(len(tasks))
    axes[1].bar([i - 0.2 for i in x], [v / KIB for v in exact_mem], width=0.4,
                label="exact structure", color="#444444")
    axes[1].bar([i + 0.2 for i in x], [v / KIB for v in approx_mem], width=0.4,
                label="streaming structure", color="#4c72b0")
    axes[1].set_yscale("log")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(tasks, fontsize=6.5)
    axes[1].set_ylabel("memory (KiB, log scale)")
    axes[1].set_title("Memory footprint by task")
    for i, (e, a) in enumerate(zip(exact_mem, approx_mem)):
        axes[1].annotate(f"x{e/a:,.0f}", (i, max(e, a) / KIB),
                         ha="center", va="bottom", fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_throughput_memory.png"))
    plt.close(fig)


def fig_param_time(params, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2))
    b = sorted(params["bloom_time"], key=lambda r: r["k"])
    axes[0].plot([r["k"] for r in b], [r["throughput_rps"] / 1000 for r in b],
                 marker="o", ms=4)
    axes[0].set_xlabel("number of hash functions k")
    axes[0].set_title("Bloom filter")
    c = sorted(params["cms_time"], key=lambda r: r["depth"])
    axes[1].plot([r["depth"] for r in c], [r["throughput_rps"] / 1000 for r in c],
                 marker="o", ms=4, color="#dd8452")
    axes[1].set_xlabel("depth (rows)")
    axes[1].set_title("Count-Min Sketch")
    h = sorted(params["hll_time"], key=lambda r: r["p"])
    axes[2].plot([r["p"] for r in h], [r["throughput_rps"] / 1000 for r in h],
                 marker="o", ms=4, color="#55a868")
    axes[2].set_xlabel("precision p")
    axes[2].set_title("HyperLogLog")
    for ax in axes:
        ax.set_ylabel("throughput (k records/s)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_param_time.png"))
    plt.close(fig)


def fig_retail(retail, outdir):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cases = [
        ("stock code\n4,070 keys\n2048x5", retail["cms_stock"]),
        ("(customer, stock)\n266k keys\n2048x5", retail["cms_pair"]),
        ("(customer, stock)\n266k keys\n65536x5", retail["cms_pair_wide"]),
    ]
    labels = [c[0] for c in cases]
    head = [c[1]["rel_err_head10pct_mean"] for c in cases]
    tail = [c[1]["rel_err_tail10pct_mean"] for c in cases]
    x = range(len(cases))
    ax.bar([i - 0.2 for i in x], head, width=0.4, label="top 10% items",
           color="#4c72b0")
    ax.bar([i + 0.2 for i in x], tail, width=0.4, label="bottom 10% items",
           color="#c44e52")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("mean relative error (log scale)")
    ax.set_title("Online Retail: key-space size drives CMS error")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_retail_cms.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/main_movielens.json")
    ap.add_argument("--params", default="results/params_movielens.json")
    ap.add_argument("--retail", default="results/main_retail.json")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    main_res = load(args.main)
    params = load(args.params)
    fig_bloom(params, args.outdir)
    fig_cms(params, args.outdir)
    fig_hll(params, args.outdir)
    fig_reservoir(params, args.outdir)
    fig_throughput_memory(main_res, params, args.outdir)
    fig_param_time(params, args.outdir)
    if os.path.exists(args.retail):
        fig_retail(load(args.retail), args.outdir)
    print(f"figures -> {args.outdir}")


if __name__ == "__main__":
    main()
