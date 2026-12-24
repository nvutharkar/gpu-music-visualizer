"""Generate FFT benchmark curves and CPU/GPU crossover heatmap from bench_fft.csv."""

import csv
import os
import sys
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


def load_csv(path: str):
    data = {}
    sizes = set()
    batches = set()
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            impl = row["impl"]
            mode = row["mode"]
            n = int(row["n"])
            b = int(row["batch"])
            us = float(row["median_per_fft_us"])
            data[(impl, mode, n, b)] = us
            sizes.add(n)
            batches.add(b)
    return data, sorted(sizes), sorted(batches)


def plot_curves(data, sizes, batches, out_path: str):
    cols = min(3, len(sizes))
    rows = (len(sizes) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    series = [
        ("cpu_scalar", "compute", "CPU scalar", "--", "o"),
        ("cpu_pffft", "compute", "CPU PFFFT (SIMD)", "-", "s"),
        ("gpu_stage", "compute", "GPU stage (compute)", "-", "^"),
        ("gpu_shared", "compute", "GPU shared (compute)", "-", "v"),
        ("gpu_stage", "with_transfer", "GPU stage (+transfer)", ":", "^"),
        ("gpu_shared", "with_transfer", "GPU shared (+transfer)", ":", "v"),
        ("cufft", "compute", "cuFFT (compute)", "-", "d"),
        ("cufft", "with_transfer", "cuFFT (+transfer)", ":", "d"),
    ]

    for idx, n in enumerate(sizes):
        ax = axes[idx // cols][idx % cols]
        for impl, mode, label, ls, marker in series:
            xs, ys = [], []
            for b in batches:
                key = (impl, mode, n, b)
                if key in data:
                    xs.append(b)
                    ys.append(data[key])
            if xs:
                ax.plot(xs, ys, linestyle=ls, marker=marker, markersize=4, label=label)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"N = {n}")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Median time per FFT (µs)")
        ax.grid(True, which="both", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7)

    for idx in range(len(sizes), rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.suptitle("FFT Time per Transform vs Batch Size (lower is faster)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_speedup_heatmap(data, sizes, batches, impl: str, mode: str, out_path: str):
    mat = np.full((len(sizes), len(batches)), np.nan)
    for i, n in enumerate(sizes):
        for j, b in enumerate(batches):
            k_cpu = ("cpu_pffft", "compute", n, b)
            k_gpu = (impl, mode, n, b)
            if k_cpu in data and k_gpu in data and data[k_gpu] > 0:
                mat[i, j] = data[k_cpu] / data[k_gpu]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(np.log2(np.where(mat > 0, mat, np.nan)), aspect="auto",
                   cmap="coolwarm", vmin=-4, vmax=4)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([str(n) for n in sizes])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("FFT size N")
    ax.set_title(f"Speedup vs PFFFT: {impl} ({mode}) — >1x means GPU wins")

    for i in range(len(sizes)):
        for j in range(len(batches)):
            val = mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}x", ha="center", va="center", fontsize=8, color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("log2(speedup vs PFFFT)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> int:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "bench_fft.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "docs"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.", file=sys.stderr)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    data, sizes, batches = load_csv(csv_path)
    plot_curves(data, sizes, batches, os.path.join(out_dir, "bench_fft_curves.png"))
    plot_speedup_heatmap(data, sizes, batches, "gpu_stage", "compute",
                         os.path.join(out_dir, "bench_fft_crossover_stage.png"))
    plot_speedup_heatmap(data, sizes, batches, "gpu_shared", "compute",
                         os.path.join(out_dir, "bench_fft_crossover_shared.png"))
    plot_speedup_heatmap(data, sizes, batches, "cufft", "compute",
                         os.path.join(out_dir, "bench_fft_crossover_cufft.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
