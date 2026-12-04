"""Run the whole evaluation end to end and regenerate the figures.

    python scripts/evaluate.py          # ~12 minutes on a laptop

Steps: index vs scan (bench_index) -> exact vs ANN, scaling, granularity
(bench_vector) -> hybrid strategies (bench_hybrid) -> buffer pool sweep (bench_buffer)
-> near-duplicate frames (bench_samevideo) -> figures + summary table
(make_charts). Each step is also runnable on its own.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["bench_index.py", "bench_vector.py", "bench_hybrid.py", "bench_buffer.py", "bench_samevideo.py", "make_charts.py"]


def main() -> None:
    root = os.path.dirname(HERE)
    for s in STEPS:
        t = time.time()
        print(f"== {s}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=root, check=True)
        print(f"   ({time.time() - t:.0f} s)", flush=True)
    print("done: see results/summary.md and results/figures/")


if __name__ == "__main__":
    main()
