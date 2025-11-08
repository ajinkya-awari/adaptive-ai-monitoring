"""
run_all.py

Master script — runs the full Adaptive AI Monitoring experiment in order:

  1. PID hardware simulation   (no dependencies beyond numpy/matplotlib)
  2. RL training + monitoring  (requires gymnasium, stable-baselines3, torch)
  3. Dashboard generation      (reads from outputs/, no ML dependencies)

Intermediate artefacts are saved to outputs/ after each stage so individual
stages can be re-run independently if needed.

Usage:
    python run_all.py
    python run_all.py --skip-training   # regenerate dashboard from existing results
"""

import argparse
import os
import sys
import time

OUTPUT_DIR = "outputs"


def _banner(title: str):
    width = 62
    print()
    print("═" * width)
    print(f"  {title}")
    print("═" * width)


def run_pid_simulation():
    _banner("Stage 1 / 3 — PID Adaptive Hardware Simulation")
    from pid_controller import simulate, plot_results
    results = simulate()
    plot_results(results, out_dir=OUTPUT_DIR)
    print("  Stage 1 complete.\n")
    return results


def run_rl_experiment():
    _banner("Stage 2 / 3 — PPO Training + Shadow Behavior Monitoring")
    print("  This stage requires: gymnasium, stable-baselines3, torch")
    print("  Expected runtime on CPU: ~5-10 minutes")
    print()

    # experiment.py also calls pid internally, but it's fast so no issue
    from experiment import run_experiment
    summary = run_experiment(output_dir=OUTPUT_DIR)
    print("  Stage 2 complete.\n")
    return summary


def run_dashboard():
    _banner("Stage 3 / 3 — Dashboard Generation")
    from monitoring_dashboard import create_dashboard
    create_dashboard(out_dir=OUTPUT_DIR)
    print("  Stage 3 complete.\n")


def main():
    parser = argparse.ArgumentParser(description="Run the full AI monitoring experiment.")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip RL training (use existing outputs/) and just rebuild the dashboard.",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    _banner("Adaptive AI Monitoring — Full Pipeline")
    print(f"  Output directory: {os.path.abspath(OUTPUT_DIR)}")
    print()

    t_start = time.time()

    if args.skip_training:
        print("  --skip-training: skipping Stages 1 & 2, rebuilding dashboard only\n")
        run_dashboard()
    else:
        run_pid_simulation()
        run_rl_experiment()
        run_dashboard()

    elapsed = time.time() - t_start
    m, s    = divmod(int(elapsed), 60)

    print()
    print("═" * 62)
    print(f"  All stages complete in {m}m {s}s")
    print(f"  Results: {os.path.abspath(OUTPUT_DIR)}/")
    print("  Key outputs:")
    for fname in [
        "monitoring_dashboard.png",
        "pid_comparison.png",
        "anomaly_log.csv",
        "experiment_results.json",
    ]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        exists = "✓" if os.path.exists(fpath) else "✗ missing"
        print(f"    {exists}  {fname}")
    print("═" * 62)
    print()


if __name__ == "__main__":
    main()
