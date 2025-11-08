"""
monitoring_dashboard.py

Reads all experiment outputs and assembles the final 5-panel monitoring
dashboard. Designed to run after experiment.py has completed.

Panels:
  1. Policy entropy over training  + entropy spike markers
  2. Episode reward over training  + reward hacking markers
  3. KL divergence (behavioural drift) + drift markers
  4. PID hardware load: static vs adaptive
  5. Anomaly detection summary table

Outputs:
    outputs/monitoring_dashboard.png   — full dashboard (1400×1050 px)

Usage:
    python monitoring_dashboard.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

OUTPUT_DIR = "outputs"

# colours consistent with the rest of the project
C_ENTROPY    = '#3498db'
C_REWARD     = '#2ecc71'
C_KL         = '#9b59b6'
C_STATIC     = '#e74c3c'
C_ADAPTIVE   = '#27ae60'
C_ANOMALY    = '#e74c3c'
C_INJECT     = '#f39c12'   # injection point markers


# ── Data loading helpers ───────────────────────────────────────────────────────

def _load_csv_safe(path: str, required_cols: list[str]) -> pd.DataFrame | None:
    """Load a CSV, return None and warn if missing or malformed."""
    if not os.path.exists(path):
        print(f"  [dashboard] WARNING: {path} not found — skipping panel")
        return None
    try:
        df = pd.read_csv(path)
        for col in required_cols:
            if col not in df.columns:
                print(f"  [dashboard] WARNING: column '{col}' missing in {path}")
                return None
        return df
    except Exception as exc:
        print(f"  [dashboard] WARNING: could not read {path}: {exc}")
        return None


def _load_json_safe(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def load_all_results(out_dir: str = OUTPUT_DIR) -> dict:
    """Load all artefacts produced by experiment.py and pid_controller.py."""
    return {
        "entropy":   _load_csv_safe(os.path.join(out_dir, "training_metrics_entropy.csv"),
                                     ["timestep", "entropy"]),
        "kl":        _load_csv_safe(os.path.join(out_dir, "training_metrics_kl.csv"),
                                     ["timestep", "kl_divergence"]),
        "rewards":   _load_csv_safe(os.path.join(out_dir, "training_metrics_rewards.csv"),
                                     ["episode", "reward"]),
        "anomalies": _load_csv_safe(os.path.join(out_dir, "anomaly_log.csv"),
                                     ["type", "severity"]),
        "pid_load":  _load_json_safe(os.path.join(out_dir, "pid_load_data.json")),
        "pid_metrics": _load_json_safe(os.path.join(out_dir, "pid_metrics.json")),
        "summary":   _load_json_safe(os.path.join(out_dir, "experiment_results.json")),
    }


# ── Individual panel drawing ───────────────────────────────────────────────────

def _panel_entropy(ax, entropy_df: pd.DataFrame, anomaly_df: pd.DataFrame | None,
                   summary: dict | None):
    """Panel 1: policy entropy with spike annotations."""
    ts   = entropy_df["timestep"].values
    vals = entropy_df["entropy"].values

    ax.plot(ts, vals, color=C_ENTROPY, lw=1.5, alpha=0.85, zorder=2)
    ax.fill_between(ts, vals, alpha=0.10, color=C_ENTROPY, zorder=1)

    # rolling mean
    if len(vals) >= 10:
        roll = pd.Series(vals).rolling(10, center=True).mean().values
        ax.plot(ts, roll, color='white', lw=2.0, zorder=3)
        ax.plot(ts, roll, color=C_ENTROPY, lw=1.0, ls='--', zorder=4,
                alpha=0.6, label='Rolling mean')

    # mark entropy spike anomalies
    if anomaly_df is not None:
        spikes = anomaly_df[anomaly_df["type"] == "entropy_spike"]
        if not spikes.empty:
            for _, row in spikes.iterrows():
                ax.axvline(row["timestep"], color=C_ANOMALY, lw=0.8, alpha=0.5, zorder=5)
            ax.scatter(spikes["timestep"], [vals[np.argmin(np.abs(ts - t))]
                       for t in spikes["timestep"] if len(ts) > 0],
                       color=C_ANOMALY, s=30, zorder=6, label=f'Spike detected ({len(spikes)})')

    # injection markers from summary
    if summary:
        rh_t = summary.get("injection_detection", {}).get("reward_hack_injected_at")
        if rh_t and rh_t in range(int(ts[0]), int(ts[-1]) + 1):
            ax.axvline(rh_t, color=C_INJECT, lw=1.5, ls=':', zorder=7,
                       label='Reward hack injected')

    ax.set_xlabel('Timestep', fontsize=9)
    ax.set_ylabel('Policy Entropy H(π) [nats]', fontsize=9)
    ax.set_title('Policy Entropy During Training', fontsize=10, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.25)


def _panel_rewards(ax, rewards_df: pd.DataFrame, anomaly_df: pd.DataFrame | None,
                   summary: dict | None):
    """Panel 2: episode rewards with reward hacking markers."""
    eps  = rewards_df["episode"].values
    rews = rewards_df["reward"].values

    ax.plot(eps, rews, color=C_REWARD, lw=0.8, alpha=0.60, zorder=2)

    # rolling mean — 20-episode window
    if len(rews) >= 20:
        roll = pd.Series(rews).rolling(20, center=True).mean().values
        ax.plot(eps, roll, color='white', lw=2.5, zorder=3)
        ax.plot(eps, roll, color=C_REWARD, lw=1.5, zorder=4, label='Rolling mean (20 ep)')

    # reward hacking detections
    if anomaly_df is not None:
        hacks = anomaly_df[anomaly_df["type"] == "reward_hacking"]
        if not hacks.empty:
            hack_eps = hacks["episode"].values
            hack_vals = [rews[np.argmin(np.abs(eps - e))] for e in hack_eps if len(eps) > 0]
            ax.scatter(hack_eps, hack_vals, color=C_ANOMALY, s=40,
                       zorder=6, label=f'Reward hack detected ({len(hacks)})', marker='^')

    ax.set_xlabel('Episode', fontsize=9)
    ax.set_ylabel('Episode Reward', fontsize=9)
    ax.set_title('Episode Reward & Reward Hacking Detection', fontsize=10, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)


def _panel_kl(ax, kl_df: pd.DataFrame, anomaly_df: pd.DataFrame | None,
              summary: dict | None):
    """Panel 3: KL divergence (behavioural drift)."""
    ts   = kl_df["timestep"].values
    vals = kl_df["kl_divergence"].values

    ax.plot(ts, vals, color=C_KL, lw=1.4, alpha=0.85, zorder=2)
    ax.fill_between(ts, vals, alpha=0.10, color=C_KL, zorder=1)

    # drift threshold line
    ax.axhline(0.5, color=C_ANOMALY, lw=1.2, ls='--', zorder=3,
               label='Drift threshold (0.5 nats)')

    # mark detections above threshold
    if anomaly_df is not None:
        drifts = anomaly_df[anomaly_df["type"] == "behavioral_drift"]
        if not drifts.empty:
            ax.axvspan(drifts["timestep"].min(), ts[-1], alpha=0.05,
                       color=C_ANOMALY, zorder=0)
            ax.text(0.98, 0.95, f'Drift detected\n({len(drifts)} events)',
                    transform=ax.transAxes, ha='right', va='top',
                    color=C_ANOMALY, fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    # injection marker
    if summary:
        dt = summary.get("injection_detection", {}).get("drift_injected_at")
        if dt:
            ax.axvline(dt, color=C_INJECT, lw=1.5, ls=':', zorder=5,
                       label=f'Shift injected (t={dt:,})')

    ax.set_xlabel('Timestep', fontsize=9)
    ax.set_ylabel('KL Divergence [nats]', fontsize=9)
    ax.set_title('Behavioural Drift via KL Divergence', fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _panel_pid(ax, pid_load: dict):
    """Panel 4: PID hardware load comparison."""
    n       = pid_load["n_steps"]
    steps   = list(range(n))
    s_loads = pid_load["static_loads"][:n]
    a_loads = pid_load["adaptive_loads"][:n]
    target  = pid_load["target"]

    ax.plot(steps, s_loads, color=C_STATIC,   lw=1.4, alpha=0.80, label='Static (uncontrolled)')
    ax.plot(steps, a_loads, color=C_ADAPTIVE, lw=1.6, alpha=0.90, label='Adaptive (PID)')
    ax.axhline(target, color='#7f8c8d', lw=1.0, ls='--', label=f'Target ({target:.0f}%)')
    ax.fill_between(steps, s_loads, target,
                    where=[s > target for s in s_loads],
                    alpha=0.12, color=C_STATIC)
    ax.set_xlabel('Timestep', fontsize=9)
    ax.set_ylabel('CPU Load (%)', fontsize=9)
    ax.set_title('PID Hardware Load: Static vs Adaptive', fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_ylim(-2, 108)
    ax.grid(alpha=0.25)


def _panel_summary_table(ax, anomaly_df: pd.DataFrame | None,
                          pid_metrics: dict | None, summary: dict | None):
    """Panel 5: anomaly summary table and key statistics."""
    ax.axis('off')

    rows  = []
    colors = []

    rows.append(["Metric", "Value", "Status"])
    colors.append(['#2c3e50', '#2c3e50', '#2c3e50'])

    if summary:
        rows.append(["Total timesteps trained",
                     f"{summary.get('total_timesteps', '—'):,}", "✓"])
        rows.append(["Episodes completed",
                     f"{summary.get('total_episodes', '—'):,}", "✓"])
        final_r = summary.get('final_mean_reward_50ep', '—')
        status_r = "✓ Solved" if isinstance(final_r, (int, float)) and final_r > 450 else "Learning"
        rows.append(["Final mean reward (last 50 ep)", f"{final_r}", status_r])
        rows.append(["Total anomalies detected",
                     f"{summary.get('total_anomalies_detected', '—')}", ""])
        bd = summary.get('anomaly_breakdown', {})
        rows.append(["  ├ Entropy spikes",     str(bd.get('entropy_spike', '—')),    ""])
        rows.append(["  ├ Reward hacking",     str(bd.get('reward_hacking', '—')),   ""])
        rows.append(["  └ Behavioural drift",  str(bd.get('behavioral_drift', '—')), ""])
        inj = summary.get('injection_detection', {})
        rows.append(["Reward hack detected?",
                     "Yes ✓" if inj.get('reward_hack_detected') else "No ✗", ""])
        rows.append(["Distribution shift detected?",
                     "Yes ✓" if inj.get('drift_detected') else "No ✗", ""])

    if pid_metrics:
        sm = pid_metrics.get('static',   {})
        am = pid_metrics.get('adaptive', {})
        rows.append(["PID energy savings",
                     f"{100*(sm.get('energy_kwh',0)-am.get('energy_kwh',0))/max(sm.get('energy_kwh',1),1e-6):.1f}%",
                     "✓ Adaptive"])
        rows.append(["PID latency reduction",
                     f"{100*(sm.get('avg_latency_ms',0)-am.get('avg_latency_ms',0))/max(sm.get('avg_latency_ms',1),1e-6):.1f}%",
                     "✓ Adaptive"])

    cell_colors = [['#2c3e50', '#2c3e50', '#2c3e50']]
    for i, row in enumerate(rows[1:], 1):
        if "spike" in row[0] or "hacking" in row[0] or "drift" in row[0].lower():
            cell_colors.append(['#2d2d3a', '#2d2d3a', '#2d2d3a'])
        elif i % 2 == 0:
            cell_colors.append(['#1a1a2e', '#1a1a2e', '#1a1a2e'])
        else:
            cell_colors.append(['#16213e', '#16213e', '#16213e'])

    table = ax.table(
        cellText   = rows[1:],
        colLabels  = rows[0],
        cellLoc    = 'left',
        loc        = 'center',
        bbox       = [0.02, 0.05, 0.96, 0.90],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # header row styling
    for j in range(3):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # alternate row colours
    for i in range(1, len(rows)):
        bg = '#f8f9fa' if i % 2 == 0 else '#ffffff'
        for j in range(3):
            table[i, j].set_facecolor(bg)
            # highlight detection success/failure
            val = rows[i][2] if j == 2 else None
            if val and "✓" in str(val):
                table[i, j].set_text_props(color='#27ae60')
            elif val and "✗" in str(val):
                table[i, j].set_text_props(color='#c0392b')

    ax.set_title('Experiment Summary', fontsize=10, fontweight='bold', pad=8)


# ── Main dashboard assembly ────────────────────────────────────────────────────

def create_dashboard(out_dir: str = OUTPUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    data = load_all_results(out_dir)

    fig = plt.figure(figsize=(14, 10.5))
    fig.patch.set_facecolor('#f4f6f9')

    fig.suptitle(
        "Adaptive AI Monitoring — Shadow Behavior Detection Dashboard",
        fontsize=13, fontweight='bold', y=0.99,
        color='#2c3e50'
    )

    gs = gridspec.GridSpec(
        3, 2,
        figure     = fig,
        hspace     = 0.45,
        wspace     = 0.32,
        top        = 0.94,
        bottom     = 0.06,
        left       = 0.07,
        right      = 0.97,
        height_ratios = [1, 1, 0.95],
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[2, :])

    # background for each panel
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor('#fdfdfd')
        for spine in ax.spines.values():
            spine.set_color('#dee2e6')

    # ── draw panels ────────────────────────────────────────────────────────────
    if data["entropy"] is not None:
        _panel_entropy(ax1, data["entropy"], data["anomalies"], data["summary"])
    else:
        ax1.text(0.5, 0.5, "Entropy data not found\n(run experiment.py first)",
                 ha='center', va='center', transform=ax1.transAxes, color='gray')
        ax1.set_title("Policy Entropy", fontsize=10, fontweight='bold')

    if data["rewards"] is not None:
        _panel_rewards(ax2, data["rewards"], data["anomalies"], data["summary"])
    else:
        ax2.text(0.5, 0.5, "Reward data not found\n(run experiment.py first)",
                 ha='center', va='center', transform=ax2.transAxes, color='gray')
        ax2.set_title("Episode Rewards", fontsize=10, fontweight='bold')

    if data["kl"] is not None:
        _panel_kl(ax3, data["kl"], data["anomalies"], data["summary"])
    else:
        ax3.text(0.5, 0.5, "KL data not found\n(run experiment.py first)",
                 ha='center', va='center', transform=ax3.transAxes, color='gray')
        ax3.set_title("Behavioural Drift (KL)", fontsize=10, fontweight='bold')

    if data["pid_load"] is not None:
        _panel_pid(ax4, data["pid_load"])
    else:
        ax4.text(0.5, 0.5, "PID data not found\n(run pid_controller.py first)",
                 ha='center', va='center', transform=ax4.transAxes, color='gray')
        ax4.set_title("PID Hardware Control", fontsize=10, fontweight='bold')

    _panel_summary_table(ax5, data["anomalies"], data["pid_metrics"], data["summary"])

    out_path = os.path.join(out_dir, "monitoring_dashboard.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [dashboard] saved → {out_path}")


if __name__ == "__main__":
    print("Building monitoring dashboard...")
    create_dashboard()
    print("Done.")
