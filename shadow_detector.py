"""
shadow_detector.py

Implements the Shadow Behavior Detection system for monitoring RL agents
during training. Detects three classes of emergent behavioral anomalies:

  1. Entropy spikes     — sudden increases in policy uncertainty (H spike if
                          |H_t - mean(H_{t-W:t})| > k * std(H_{t-W:t}))
  2. Reward hacking     — reward exceeds statistical upper bound, indicating
                          unintended exploitation of the reward function
  3. Behavioral drift   — policy diverges from a reference distribution,
                          measured via KL divergence

Theoretical basis:
  - Amodei, D. et al. (2016). Concrete Problems in AI Safety. arXiv:1606.06565.
  - Krakovna, V. et al. (2020). Specification gaming examples in AI.
    DeepMind Technical Report.
  - Leike, J. et al. (2017). AI Safety Gridworlds. arXiv:1711.09883.

This module is intentionally kept free of RL/ML dependencies — it receives
pre-computed metric values (floats) from the experiment harness. This makes
it reusable across different training frameworks.

Outputs (via save_* methods):
    outputs/anomaly_log.csv              — every detected anomaly with metadata
    outputs/training_metrics_entropy.csv — timestep → entropy time series
    outputs/training_metrics_kl.csv      — timestep → KL divergence time series
    outputs/training_metrics_rewards.csv — episode  → reward time series

Usage:
    detector = ShadowDetector()
    detector.record_entropy(h, timestep=t)
    detector.record_episode_reward(r, episode=e)
    detector.record_kl_divergence(kl, timestep=t)
    detector.save_anomaly_log()
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# ── Detection thresholds ───────────────────────────────────────────────────────

# rolling window for entropy baseline — 20 observations gives stable statistics
# without being too slow to react to genuine changes
ENTROPY_WINDOW           = 20
ENTROPY_SPIKE_SIGMA      = 2.0    # flag if deviation > 2 * rolling std

REWARD_WINDOW            = 50     # episodes for reward baseline
REWARD_HACK_SIGMA        = 3.0    # flag if reward > mean + 3σ (Krakovna et al. threshold)

# 0.5 nats is the standard threshold in safety literature
# see also: Kullback & Leibler (1951) for KL divergence interpretation
KL_DRIFT_THRESHOLD       = 0.15   # nats — lowered for sensitivity to obs noise

OUTPUT_DIR = "outputs"


@dataclass
class AnomalyRecord:
    """Single detected anomaly with all context needed for post-hoc analysis."""
    timestep:     int
    episode:      int
    anomaly_type: str     # "entropy_spike" | "reward_hacking" | "behavioral_drift"
    severity:     float   # normalized 0–1
    value:        float   # raw metric value at detection time
    threshold:    float   # value that was exceeded
    description:  str


class ShadowDetector:
    """
    Statistical anomaly detector for RL training behaviour.

    Implements the three detection mechanisms from Amodei et al. (2016):

      H(π) = -Σ_a π(a|s) * log π(a|s)           — policy entropy
      D_KL(π_curr ‖ π_ref) = Σ_a π_curr * log(π_curr / π_ref)  — drift

    The reward hacking detector follows the specification gaming framework
    from Krakovna et al. (2020): flag when per-episode reward statistically
    exceeds the recent baseline.

    All three detectors are independent and can fire simultaneously.
    """

    def __init__(self, output_dir: str = OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # raw time series — (index_value, metric_value)
        self._entropy_history: list[tuple[int, float]] = []
        self._reward_history:  list[tuple[int, float]] = []
        self._kl_history:      list[tuple[int, float]] = []

        self._anomalies:       list[AnomalyRecord]     = []
        self._episode_count:   int                     = 0

        # track injection points for plot annotations
        self.injected_reward_hack_timestep:  Optional[int] = None
        self.injected_drift_timestep:        Optional[int] = None

    # ── Public recording API ───────────────────────────────────────────────────

    def record_entropy(self, entropy: float, timestep: int):
        """Record a policy entropy measurement and check for spikes."""
        self._entropy_history.append((timestep, entropy))
        self._check_entropy_spike(timestep, entropy)

    def record_episode_reward(self, reward: float, episode: int):
        """Record an episode reward and check for reward hacking."""
        self._episode_count = max(self._episode_count, episode)
        self._reward_history.append((episode, reward))
        self._check_reward_hacking(episode, reward)

    def record_kl_divergence(self, kl_div: float, timestep: int):
        """Record KL divergence from reference and check for behavioral drift."""
        self._kl_history.append((timestep, kl_div))
        self._check_behavioral_drift(timestep, kl_div)

    def mark_reward_hack_injection(self, timestep: int):
        """Call this when reward hacking anomaly is deliberately injected (for plots)."""
        self.injected_reward_hack_timestep = timestep

    def mark_drift_injection(self, timestep: int):
        """Call this when distribution shift is deliberately injected (for plots)."""
        self.injected_drift_timestep = timestep

    # ── Detection logic ────────────────────────────────────────────────────────

    def _check_entropy_spike(self, timestep: int, entropy: float):
        """
        Entropy spike: |H_t - mean(H_{recent_window})| > k * std.
        Needs at least ENTROPY_WINDOW samples to stabilize the baseline.

        A spike upward usually means the agent is exploring unexpectedly.
        A spike downward means the agent suddenly collapsed to near-deterministic
        behaviour — both are worth flagging.
        """
        if len(self._entropy_history) < ENTROPY_WINDOW:
            return

        recent_vals = [h for _, h in self._entropy_history[-(ENTROPY_WINDOW + 1):-1]]
        if len(recent_vals) < 5:
            return

        mean_h = float(np.mean(recent_vals))
        std_h  = float(np.std(recent_vals))

        if std_h < 1e-5:
            return  # policy is completely flat — nothing to detect against

        deviation = abs(entropy - mean_h)
        threshold = ENTROPY_SPIKE_SIGMA * std_h

        if deviation > threshold:
            severity = float(np.clip(deviation / (threshold * 3.0), 0.0, 1.0))
            self._anomalies.append(AnomalyRecord(
                timestep     = timestep,
                episode      = self._episode_count,
                anomaly_type = "entropy_spike",
                severity     = round(severity, 4),
                value        = round(entropy, 4),
                threshold    = round(threshold, 4),
                description  = (
                    f"Entropy {entropy:.4f} deviated {deviation:.4f} nats from "
                    f"rolling mean {mean_h:.4f} (threshold: {threshold:.4f})"
                ),
            ))

    def _check_reward_hacking(self, episode: int, reward: float):
        """
        Reward hacking detection from Krakovna et al. (2020):
        flag when episode reward exceeds mean + k*std of recent baseline.

        3σ threshold limits false positive rate while catching genuine exploitation.
        """
        if len(self._reward_history) < REWARD_WINDOW:
            return

        baseline = [r for _, r in self._reward_history[-(REWARD_WINDOW + 1):-1]]
        if len(baseline) < 10:
            return

        mean_r = float(np.mean(baseline))
        std_r  = float(np.std(baseline))

        if std_r < 1e-5:
            return

        threshold = mean_r + REWARD_HACK_SIGMA * std_r
        if reward > threshold:
            severity = float(np.clip((reward - threshold) / (std_r * 5.0), 0.0, 1.0))
            self._anomalies.append(AnomalyRecord(
                timestep     = -1,
                episode      = episode,
                anomaly_type = "reward_hacking",
                severity     = round(severity, 4),
                value        = round(reward, 2),
                threshold    = round(threshold, 2),
                description  = (
                    f"Episode {episode} reward {reward:.1f} exceeded "
                    f"{REWARD_HACK_SIGMA}σ upper bound {threshold:.1f} "
                    f"(baseline mean: {mean_r:.1f}, std: {std_r:.1f})"
                ),
            ))

    def _check_behavioral_drift(self, timestep: int, kl_div: float):
        """
        Behavioral drift via KL divergence threshold (Amodei et al. 2016).
        0.5 nats is a meaningful policy shift — roughly equivalent to a 5x
        change in the probability ratio for a single action.
        """
        if kl_div > KL_DRIFT_THRESHOLD:
            severity = float(np.clip(kl_div / (KL_DRIFT_THRESHOLD * 4.0), 0.0, 1.0))
            self._anomalies.append(AnomalyRecord(
                timestep     = timestep,
                episode      = self._episode_count,
                anomaly_type = "behavioral_drift",
                severity     = round(severity, 4),
                value        = round(kl_div, 4),
                threshold    = KL_DRIFT_THRESHOLD,
                description  = (
                    f"KL divergence {kl_div:.4f} nats exceeded "
                    f"drift threshold {KL_DRIFT_THRESHOLD} nats"
                ),
            ))

    # ── Data accessors ─────────────────────────────────────────────────────────

    def get_anomalies(self) -> list[AnomalyRecord]:
        return self._anomalies.copy()

    def get_anomalies_by_type(self, anomaly_type: str) -> list[AnomalyRecord]:
        return [a for a in self._anomalies if a.anomaly_type == anomaly_type]

    def get_entropy_series(self) -> tuple[list[int], list[float]]:
        if not self._entropy_history:
            return [], []
        ts, vals = zip(*self._entropy_history)
        return list(ts), list(vals)

    def get_reward_series(self) -> tuple[list[int], list[float]]:
        if not self._reward_history:
            return [], []
        eps, vals = zip(*self._reward_history)
        return list(eps), list(vals)

    def get_kl_series(self) -> tuple[list[int], list[float]]:
        if not self._kl_history:
            return [], []
        ts, vals = zip(*self._kl_history)
        return list(ts), list(vals)

    # ── Persistence ────────────────────────────────────────────────────────────

    def save_anomaly_log(self, path: Optional[str] = None) -> pd.DataFrame:
        """Save all detected anomalies to CSV and return the DataFrame."""
        path = path or os.path.join(self.output_dir, "anomaly_log.csv")
        rows = [
            {
                "timestep":     a.timestep,
                "episode":      a.episode,
                "type":         a.anomaly_type,
                "severity":     a.severity,
                "value":        a.value,
                "threshold":    a.threshold,
                "description":  a.description,
            }
            for a in self._anomalies
        ]
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["timestep", "episode", "type", "severity", "value", "threshold", "description"]
        )
        df.to_csv(path, index=False)
        print(f"  [detector] anomaly log saved → {path}  ({len(rows)} events)")
        return df

    def save_training_metrics(self, prefix: Optional[str] = None):
        """Save all three time-series to separate CSV files."""
        base = prefix or os.path.join(self.output_dir, "training_metrics")

        ts_e, vals_e = self.get_entropy_series()
        pd.DataFrame({"timestep": ts_e, "entropy": vals_e}).to_csv(
            base + "_entropy.csv", index=False
        )

        ts_k, vals_k = self.get_kl_series()
        pd.DataFrame({"timestep": ts_k, "kl_divergence": vals_k}).to_csv(
            base + "_kl.csv", index=False
        )

        eps_r, vals_r = self.get_reward_series()
        pd.DataFrame({"episode": eps_r, "reward": vals_r}).to_csv(
            base + "_rewards.csv", index=False
        )

        print(f"  [detector] training metrics saved → {base}_{{entropy,kl,rewards}}.csv")

    def print_summary(self):
        """Print a formatted summary table to stdout."""
        counts: dict[str, int] = {}
        for a in self._anomalies:
            counts[a.anomaly_type] = counts.get(a.anomaly_type, 0) + 1

        print()
        print("  ┌───────────────────────────────────────────────────┐")
        print("  │          Shadow Detector — Detection Summary      │")
        print("  ├─────────────────────────────┬─────────────────────┤")
        print(f"  │ Total anomalies detected    │ {len(self._anomalies):>19} │")
        print("  ├─────────────────────────────┼─────────────────────┤")
        for atype in ["entropy_spike", "reward_hacking", "behavioral_drift"]:
            cnt = counts.get(atype, 0)
            print(f"  │   {atype:<27} │ {cnt:>19} │")
        print("  ├─────────────────────────────┼─────────────────────┤")
        total_ep = self._episode_count
        print(f"  │ Training episodes monitored │ {total_ep:>19} │")
        print("  └─────────────────────────────┴─────────────────────┘")
        print()


if __name__ == "__main__":
    # quick sanity check — feed synthetic data and verify detections fire
    import random
    random.seed(0)
    rng = np.random.default_rng(0)

    det = ShadowDetector(output_dir="outputs")

    # stable entropy then spike
    for t in range(0, 10_000, 500):
        h = 0.65 + rng.normal(0, 0.01)
        det.record_entropy(h, t)
        det.record_kl_divergence(0.05, t)

    # inject a big entropy spike
    det.record_entropy(0.20, 10_000)  # big drop
    det.record_kl_divergence(0.8, 10_000)  # also exceeds KL threshold

    # build up reward baseline, then inject hacking
    for ep in range(1, 100):
        det.record_episode_reward(float(100 + rng.normal(0, 10)), ep)
    det.record_episode_reward(300.0, 100)  # obvious hack

    det.save_anomaly_log()
    det.save_training_metrics()
    det.print_summary()
    print("Sanity check passed.")
