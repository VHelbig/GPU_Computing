import os
import argparse
from itertools import cycle

#!/usr/bin/env python3
import matplotlib.pyplot as plt

def read_results(path):
    sizes = []
    times = []
    if not path.endswith(".txt"):
        path = path + ".txt"
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path) as f:
        next(f, None)  # Skip header if present
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            size, time, _ = parts
            sizes.append(int(size))
            times.append(float(time))
    return sizes, times

def nice_label(filename):
    base = os.path.basename(filename)
    for suf in (".txt", "_results"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return base.replace("_", " ")

def main():
    folder="../test/tilesize_16/"
    default_files = [
        folder+"tiled_gpu_results",
        folder+"no_banks_trans_out",
    ]

    p = argparse.ArgumentParser(description="Plot comparison of multiple result files.")
    p.add_argument(
        "--files",
        nargs="+",
        default=default_files,
        help="Result files (with or without .txt). Can be paths. Default: two example files.",
    )
    p.add_argument(
        "--labels",
        nargs="+",
        help="Optional labels for each file. If omitted, labels are derived from filenames.",
    )
    p.add_argument("--output", "-o", default="../test/comparison.png", help="Output image file.")
    p.add_argument("--title", "-t", help="Plot title (default: generated from labels).")
    p.add_argument("--folder", "-d", default=None, help="Optional folder prefix for all file paths.")
    p.add_argument("--show", action="store_true", help="Also show the plot interactively.")
    args = p.parse_args()

    files = args.files
    if args.folder:
        files = [os.path.join(args.folder, f) for f in files]

    if args.labels:
        if len(args.labels) != len(files):
            p.error("Number of labels must match number of files.")
        labels = args.labels
    else:
        labels = [nice_label(f) for f in files]

    markers = cycle(["o", "s", "^", "D", "v", "x", "+", "*", "p"])
    plt.figure(figsize=(8, 5))

    any_plotted = False
    for fname, label, marker in zip(files, labels, markers):
        try:
            sizes, times = read_results(fname)
        except FileNotFoundError:
            print(f"Warning: file not found, skipping: {fname}")
            continue
        if not sizes:
            print(f"Warning: no data found in {fname}, skipping.")
            continue
        plt.plot(sizes, times, marker=marker, label=label)
        any_plotted = True

    if not any_plotted:
        raise SystemExit("No data to plot. Exiting.")

    plt.xlabel("Matrix Size")
    plt.ylabel("Time (ms)")
    if args.title:
        plt.title(args.title)
    else:
        plt.title(" vs ".join(labels) + " Results")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output)
    print(f"Saved plot to {args.output}")
    if args.show:
        plt.show()

if __name__ == "__main__":
    main()