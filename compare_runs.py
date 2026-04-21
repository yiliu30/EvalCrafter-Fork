#!/usr/bin/env python3
"""Compare multiple EvalCrafter evaluation runs.

Reads *_per_video.csv files from results/ and produces comparison tables.
Output: results/comparison_table.md and results/comparison_table.csv
"""

import os
import csv
import sys

METRICS = ["clip_score", "clip_temp_score", "flow_score", "VQA_A", "VQA_T"]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load_per_video_csv(filepath):
    """Load a per_video.csv and return the AVERAGE row as a dict."""
    averages = {}
    with open(filepath) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("video", "").strip() == "AVERAGE":
                for m in METRICS:
                    val = row.get(m, "").strip()
                    if val:
                        try:
                            averages[m] = float(val)
                        except ValueError:
                            pass
    return averages


def main():
    # Find all *_per_video.csv files
    if not os.path.isdir(RESULTS_DIR):
        print(f"No results directory found at {RESULTS_DIR}")
        sys.exit(1)

    csv_files = sorted(
        f for f in os.listdir(RESULTS_DIR) if f.endswith("_per_video.csv")
    )

    if not csv_files:
        print(f"No *_per_video.csv files found in {RESULTS_DIR}")
        sys.exit(1)

    # Load all runs
    runs = {}
    for fname in csv_files:
        run_name = fname.replace("_per_video.csv", "")
        avg = load_per_video_csv(os.path.join(RESULTS_DIR, fname))
        if avg:
            runs[run_name] = avg

    if not runs:
        print("No valid runs with AVERAGE rows found.")
        sys.exit(1)

    run_names = list(runs.keys())

    # Find best values per metric (for bolding)
    best = {}
    for m in METRICS:
        vals = [(name, runs[name].get(m)) for name in run_names if runs[name].get(m) is not None]
        if vals:
            # flow_score: higher is better (more motion)
            # All metrics: higher is better
            best[m] = max(vals, key=lambda x: x[1])[0]

    # Write markdown table
    md_path = os.path.join(RESULTS_DIR, "comparison_table.md")
    with open(md_path, "w") as f:
        # Header
        f.write("| Metric |")
        for name in run_names:
            f.write(f" {name} |")
        f.write("\n")

        # Separator
        f.write("|--------|")
        for _ in run_names:
            f.write(":-:|")
        f.write("\n")

        # Rows
        for m in METRICS:
            f.write(f"| {m} |")
            for name in run_names:
                val = runs[name].get(m)
                if val is not None:
                    formatted = f"{val:.4f}"
                    if best.get(m) == name:
                        formatted = f"**{formatted}**"
                    f.write(f" {formatted} |")
                else:
                    f.write(" - |")
            f.write("\n")

    # Write CSV table
    csv_path = os.path.join(RESULTS_DIR, "comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric"] + run_names)
        for m in METRICS:
            row = [m]
            for name in run_names:
                val = runs[name].get(m)
                row.append(f"{val:.4f}" if val is not None else "")
            writer.writerow(row)

    # Print to stdout
    print(f"\nComparison of {len(runs)} runs:")
    print(open(md_path).read())
    print(f"\nSaved: {md_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
