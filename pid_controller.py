"""
pid_controller.py

Implements a discrete-time PID controller for adaptive AI hardware load management,
modelling the 'Conscious Hardware Loop' concept from adaptive systems theory.
The controller maintains computational load within safe operating bounds by
responding to workload disturbances in real time.

Based on classical PID theory (Åström & Hägglund, 1995) applied to AI system
resource management, motivated by energy-efficiency concerns in AI safety research.

Outputs:
    outputs/pid_comparison.png   — static vs adaptive system plots (4 panels)
    outputs/pid_metrics.json     — energy, latency, temperature summary
    outputs/pid_load_data.json   — raw time-series for dashboard consumption

Usage:
    python pid_controller.py
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ── Simulation constants ───────────────────────────────────────────────────────

RANDOM_SEED   = 42
N_STEPS       = 200
TARGET_LOAD   = 60.0        # percent — the sweet spot for our simulated hardware
INITIAL_LOAD  = 50.0

# PID gains tuned empirically for a system with ~3-step lag
# bump Kp if response is too sluggish, drop Ki if you see oscillation
DEFAULT_KP = 0.50
DEFAULT_KI = 0.10
DEFAULT_KD = 0.05

# simple energy model: each load-unit above baseline costs proportionally
ENERGY_COEFF        = 0.020   # kWh per load-unit per timestep
LATENCY_BASELINE_MS = 80.0    # ms at zero excess load
LATENCY_COEFF       = 2.0     # ms per load-unit above target
TEMP_BASELINE_C     = 40.0    # °C at zero load
TEMP_COEFF          = 0.35    # °C per load-unit

OUTPUT_DIR = "outputs"


class PIDController:
    """
    Discrete-time PID controller for hardware load regulation.

    Implements the standard incremental update equation:
        x_{t+1} = x_t + Kp*e_t + Ki*Σe_i + Kd*(e_t - e_{t-1})

    Anti-windup is applied to the integral term to prevent runaway accumulation
    during sustained disturbances — essential for real deployments.

    Reference:
        Åström, K.J. & Hägglund, T. (1995). PID Controllers:
        Theory, Design and Tuning (2nd ed.). ISA Press.
    """

    def __init__(
        self,
        kp: float = DEFAULT_KP,
        ki: float = DEFAULT_KI,
        kd: float = DEFAULT_KD,
        target: float = TARGET_LOAD,
        output_min: float = 0.0,
        output_max: float = 100.0,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target = target
        self.output_min = output_min
        self.output_max = output_max

        self._integral = 0.0
        self._prev_error = 0.0

        self._states: list[float] = []
        self._errors: list[float] = []
        self._control_signals: list[float] = []

    def update(self, current_state: float) -> float:
        """Compute next state given the current measured load."""
        error = self.target - current_state

        self._integral += error
        # anti-windup clamp — without this, sustained spikes cause huge overshoots
        self._integral = float(np.clip(self._integral, -60.0, 60.0))

        derivative = error - self._prev_error
        control = (self.kp * error
                   + self.ki * self._integral
                   + self.kd * derivative)

        self._prev_error = error
        new_state = float(np.clip(current_state + control, self.output_min, self.output_max))

        self._states.append(new_state)
        self._errors.append(error)
        self._control_signals.append(control)

        return new_state

    def get_history(self) -> dict:
        return {
            "states": self._states.copy(),
            "errors": self._errors.copy(),
            "control_signals": self._control_signals.copy(),
        }

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._states.clear()
        self._errors.clear()
        self._control_signals.clear()


# ── Simulation helpers ─────────────────────────────────────────────────────────

def _generate_workload(n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """
    Synthetic workload disturbances: slightly positive-biased random walk with
    large upward spikes. Without feedback control, load drifts toward saturation —
    a common pattern in AI inference servers under sustained query load.
    """
    # positive drift mimics increasing request rate over time
    disturbances = rng.normal(1.8, 3.0, n_steps)
    n_spikes = max(10, n_steps // 18)
    spike_times = rng.choice(n_steps, size=n_spikes, replace=False)
    for t in spike_times:
        # spikes are mostly upward — burst traffic events
        disturbances[t] += float(rng.choice([20.0, 25.0, 28.0, -12.0]))
    return disturbances


def _compute_metrics(loads: np.ndarray) -> dict:
    """Summarize a load trace into energy, latency and temperature metrics."""
    energy = float(np.sum(loads) * ENERGY_COEFF)
    excess = np.maximum(loads - TARGET_LOAD, 0.0)
    latency = float(np.mean(excess) * LATENCY_COEFF + LATENCY_BASELINE_MS)
    peak_temp = float(TEMP_BASELINE_C + TEMP_COEFF * np.max(loads))
    return {
        "energy_kwh":     round(energy, 4),
        "avg_latency_ms": round(latency, 2),
        "peak_temp_c":    round(peak_temp, 2),
        "mean_load_pct":  round(float(np.mean(loads)), 2),
        "load_std":       round(float(np.std(loads)), 2),
        "max_load_pct":   round(float(np.max(loads)), 2),
    }


def simulate(n_steps: int = N_STEPS, seed: int = RANDOM_SEED) -> dict:
    """
    Run static (uncontrolled) and PID-adaptive simulations side by side.

    Returns a dict containing load traces, PID history, and computed metrics.
    Designed to be called both standalone and from run_all.py.
    """
    rng = np.random.default_rng(seed)
    disturbances = _generate_workload(n_steps, rng)

    # ── Uncontrolled (static) system ───────────────────────────────────────────
    static_loads = [INITIAL_LOAD]
    for d in disturbances:
        new_load = float(np.clip(static_loads[-1] + d, 0.0, 100.0))
        static_loads.append(new_load)
    static_loads = static_loads[:n_steps]

    # ── PID-controlled (adaptive) system ──────────────────────────────────────
    pid = PIDController(kp=DEFAULT_KP, ki=DEFAULT_KI, kd=DEFAULT_KD, target=TARGET_LOAD)
    adaptive_loads = [INITIAL_LOAD]
    current = INITIAL_LOAD
    for d in disturbances:
        disturbed = float(np.clip(current + d, 0.0, 100.0))
        current = pid.update(disturbed)
        adaptive_loads.append(current)
    adaptive_loads = adaptive_loads[:n_steps]

    static_arr  = np.array(static_loads)
    adaptive_arr = np.array(adaptive_loads)

    return {
        "static":       {"loads": static_loads,   "metrics": _compute_metrics(static_arr)},
        "adaptive":     {"loads": adaptive_loads,  "metrics": _compute_metrics(adaptive_arr)},
        "pid_history":  pid.get_history(),
        "target":       TARGET_LOAD,
        "n_steps":      n_steps,
        "kp": DEFAULT_KP, "ki": DEFAULT_KI, "kd": DEFAULT_KD,
    }


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(results: dict, out_dir: str = OUTPUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

    static_loads   = results["static"]["loads"]
    adaptive_loads = results["adaptive"]["loads"]
    pid_history    = results["pid_history"]
    sm             = results["static"]["metrics"]
    am             = results["adaptive"]["metrics"]
    n              = results["n_steps"]
    steps          = list(range(n))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "PID Adaptive Hardware Load Management\nConscious Hardware Loop — Static vs Adaptive",
        fontsize=13, fontweight='bold', y=0.98
    )

    # ── load traces ───────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(steps, static_loads,   color='#e74c3c', lw=1.5, alpha=0.85, label='Static (uncontrolled)')
    ax.plot(steps, adaptive_loads, color='#2ecc71', lw=1.8, alpha=0.90, label='Adaptive (PID)')
    ax.axhline(results["target"], color='#7f8c8d', lw=1.2, ls='--',
               label=f'Target ({results["target"]}%)')
    ax.fill_between(steps, adaptive_loads, results["target"],
                    where=[a > results["target"] for a in adaptive_loads],
                    alpha=0.12, color='#e74c3c', label='_')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('CPU Load (%)')
    ax.set_title('System Load: Static vs Adaptive')
    ax.legend(fontsize=9)
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)

    # ── PID control signal ────────────────────────────────────────────────────
    ax = axes[0, 1]
    cs = pid_history["control_signals"]
    ax.plot(steps, cs, color='#3498db', lw=1.3, alpha=0.85)
    ax.axhline(0, color='#7f8c8d', lw=1.0, ls='--')
    ax.fill_between(steps, cs, 0, where=[c > 0 for c in cs], alpha=0.15, color='#2ecc71')
    ax.fill_between(steps, cs, 0, where=[c <= 0 for c in cs], alpha=0.15, color='#e74c3c')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Control Output')
    ax.set_title('PID Control Signal')
    ax.grid(alpha=0.3)

    # ── metrics comparison bar chart ──────────────────────────────────────────
    ax = axes[1, 0]
    labels  = ['Energy\n(kWh)', 'Latency\n(ms / 10)', 'Peak Temp\n(°C / 5)']
    s_vals  = [sm["energy_kwh"], sm["avg_latency_ms"] / 10.0, sm["peak_temp_c"] / 5.0]
    a_vals  = [am["energy_kwh"], am["avg_latency_ms"] / 10.0, am["peak_temp_c"] / 5.0]
    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax.bar(x - w/2, s_vals, w, color='#e74c3c', alpha=0.80, label='Static',   zorder=3)
    bars2 = ax.bar(x + w/2, a_vals, w, color='#2ecc71', alpha=0.80, label='Adaptive', zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title('System Performance Metrics')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y', zorder=0)
    for bar, val in zip(bars1, [sm["energy_kwh"], sm["avg_latency_ms"], sm["peak_temp_c"]]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8, color='#c0392b')
    for bar, val in zip(bars2, [am["energy_kwh"], am["avg_latency_ms"], am["peak_temp_c"]]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8, color='#27ae60')

    # ── tracking error ────────────────────────────────────────────────────────
    ax = axes[1, 1]
    errors = pid_history["errors"]
    ax.plot(steps, errors, color='#9b59b6', lw=1.2, alpha=0.85)
    ax.axhline(0, color='#7f8c8d', lw=1.0, ls='--')
    ax.fill_between(steps, errors, 0, alpha=0.15, color='#9b59b6')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Error  (Target − Current Load)')
    ax.set_title('PID Tracking Error')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "pid_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [pid] plot saved  → {out_path}")

    # save metrics
    metrics_path = os.path.join(out_dir, "pid_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"static": sm, "adaptive": am}, f, indent=2)
    print(f"  [pid] metrics saved → {metrics_path}")

    # save load data for dashboard
    load_path = os.path.join(out_dir, "pid_load_data.json")
    with open(load_path, "w") as f:
        json.dump({
            "static_loads":    static_loads,
            "adaptive_loads":  adaptive_loads,
            "control_signals": cs,
            "errors":          errors,
            "target":          results["target"],
            "n_steps":         n,
        }, f, indent=2)
    print(f"  [pid] load data saved → {load_path}")

    # ── summary table ──────────────────────────────────────────────────────────
    static_reduce  = (sm["energy_kwh"] - am["energy_kwh"])  / sm["energy_kwh"]  * 100
    latency_reduce = (sm["avg_latency_ms"] - am["avg_latency_ms"]) / sm["avg_latency_ms"] * 100
    temp_reduce    = (sm["peak_temp_c"]   - am["peak_temp_c"])    / sm["peak_temp_c"]    * 100

    print()
    print("  ┌──────────────────────────────────────────────────────────┐")
    print("  │              PID Controller Results (Table 1)           │")
    print("  ├──────────────────────┬────────────┬────────────┬────────┤")
    print("  │ Metric               │   Static   │  Adaptive  │  Δ (%) │")
    print("  ├──────────────────────┼────────────┼────────────┼────────┤")
    print(f"  │ Energy (kWh)         │ {sm['energy_kwh']:>10.4f} │ {am['energy_kwh']:>10.4f} │ {-static_reduce:>+6.1f}% │")
    print(f"  │ Avg Latency (ms)     │ {sm['avg_latency_ms']:>10.2f} │ {am['avg_latency_ms']:>10.2f} │ {-latency_reduce:>+6.1f}% │")
    print(f"  │ Peak Temperature (°C)│ {sm['peak_temp_c']:>10.2f} │ {am['peak_temp_c']:>10.2f} │ {-temp_reduce:>+6.1f}% │")
    print(f"  │ Mean Load (%)        │ {sm['mean_load_pct']:>10.2f} │ {am['mean_load_pct']:>10.2f} │          │")
    print(f"  │ Load Std Dev         │ {sm['load_std']:>10.2f} │ {am['load_std']:>10.2f} │          │")
    print("  └──────────────────────┴────────────┴────────────┴────────┘")
    print()


if __name__ == "__main__":
    print("Running PID hardware simulation...")
    results = simulate()
    plot_results(results)
    print("Done.\n")
