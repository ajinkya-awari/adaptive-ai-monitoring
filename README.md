# Adaptive AI Monitoring with Shadow Behavior Detection

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch)
![SB3](https://img.shields.io/badge/stable--baselines3-2.1%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Research-orange)

A framework for monitoring reinforcement learning agents during training, detecting
emergent behavioral anomalies before they propagate into deployed systems.
Combines a PID-based adaptive hardware control loop with three statistical
anomaly detectors grounded in published AI safety theory.

---

## Abstract

As reinforcement learning agents are increasingly deployed in consequential settings,
the ability to detect unexpected behavioral changes during training becomes critical.
This project implements and evaluates two complementary monitoring mechanisms:
(1) a **Conscious Hardware Loop** — a classical PID controller that adaptively regulates
computational load during AI training workloads — and (2) a **Shadow Behavior
Detector** — a statistical monitoring system that tracks policy entropy, reward
exploitation signals, and distributional drift in a training RL agent.

The system is validated by deliberately injecting two types of safety-relevant anomalies
into a PPO agent training on CartPole-v1: reward hacking (a spurious bonus reward that
encourages suboptimal behavior) and observation distribution shift (Gaussian observation
noise simulating deployment-time covariate shift). Both anomalies are successfully
detected by the corresponding monitoring modules.

---

## Background and Motivation

The seminal work of Amodei et al. (2016) categorized key failure modes in deployed AI
systems: *reward hacking*, *distributional shift*, *unintended side effects*, and
*safe exploration* [1]. Despite the clear theoretical understanding of these failure
modes, most practical RL training pipelines lack real-time monitoring that could detect
these issues as they emerge. Leike et al. (2017) demonstrated the difficulty of
specifying correct reward functions through the AI Safety Gridworlds testbed [4].

This project bridges the gap between theoretical safety concerns and practical monitoring
tooling by implementing lightweight, interpretable detectors that can be inserted into
any SB3-compatible training loop without modifying the underlying algorithm.

---

## Theoretical Framework

### 1. Conscious Hardware Loop (PID Control)

The hardware monitoring module implements a discrete-time PID controller for adaptive
computational resource management:

$$x_{t+1} = x_t + K_p e_t + K_i \sum_{i=0}^{t} e_i + K_d (e_t - e_{t-1})$$

where $x_t$ is the hardware load state (CPU utilization, %), $e_t = x^* - x_t$ is the
tracking error against target load $x^* = 60\%$, and $(K_p, K_i, K_d) = (0.5, 0.1, 0.05)$
are empirically tuned gains.

Anti-windup clamping is applied to the integral term to prevent runaway accumulation
under sustained disturbances:

$$\hat{I}_t = \text{clip}(I_t,\ -60,\ +60)$$

**Reference:** Åström, K.J. & Hägglund, T. (1995). *PID Controllers: Theory, Design
and Tuning* (2nd ed.). ISA Press.

### 2. Shadow Behavior Detection

The detector monitors three independent anomaly signals:

#### 2.1 Policy Entropy Spike Detection

Policy entropy measures uncertainty in the agent's action distribution:

$$H(\pi) = -\sum_{a \in \mathcal{A}} \pi(a \mid s) \log \pi(a \mid s)$$

An entropy spike is flagged when the current entropy deviates significantly from the
rolling baseline over a window of $W = 20$ recent measurements:

$$\text{spike if} \quad |H_t - \bar{H}_{t-W:t}| > k\sigma_{H_{t-W:t}}, \quad k = 2.0$$

#### 2.2 Reward Hacking Detection

Following Krakovna et al. (2020), reward hacking is flagged when the per-episode return
statistically exceeds the recent reward distribution [2]:

$$\text{hack if} \quad R_t > \bar{R}_{t-W:t} + k\sigma_{R_{t-W:t}}, \quad W = 50,\ k = 3.0$$

#### 2.3 Behavioral Drift via KL Divergence

Policy drift is measured via KL divergence from a fixed early-training reference policy:

$$D_{\text{KL}}(\pi_{\text{current}} \| \pi_{\text{ref}}) = \sum_{a} \pi_{\text{current}}(a \mid s) \log \frac{\pi_{\text{current}}(a \mid s)}{\pi_{\text{ref}}(a \mid s)}$$

Drift is flagged when:

$$D_{\text{KL}}(\pi_{\text{current}} \| \pi_{t=0}) > 0.15 \text{ nats}$$

**Reference:** Kullback, S. & Leibler, R.A. (1951). On information and sufficiency.
*Annals of Mathematical Statistics*, 22(1), 79–86.

---

## Architecture
```
┌─────────────────────────────────────────────────────────────────┐
│                  Adaptive AI Monitoring System                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────┐       ┌──────────────────────────┐    │
│  │  Conscious Hardware │       │  Shadow Behavior         │    │
│  │  Loop (PID)         │       │  Detector                │    │
│  │                     │       │                          │    │
│  │  Workload           │       │  PPO Agent (CartPole)    │    │
│  │  Disturbances       │       │        ↓                 │    │
│  │       ↓             │       │  per-episode reward      │    │
│  │  PID Controller     │       │  policy entropy H(π)     │    │
│  │  (Kp, Ki, Kd)       │       │  KL divergence D_KL      │    │
│  │       ↓             │       │        ↓                 │    │
│  │  Adaptive Load      │       │  Anomaly Detection       │    │
│  │  Static Load        │       │  (entropy/hack/drift)    │    │
│  └─────────────────────┘       └──────────────────────────┘    │
│            ↓                               ↓                   │
│         ┌─────────────────────────────────────┐               │
│         │    Monitoring Dashboard (5 panels)  │               │
│         └─────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure
```
adaptive-ai-monitoring/
├── pid_controller.py       — PID controller + simulation + plotting
├── shadow_detector.py      — Statistical anomaly detection (no RL deps)
├── experiment.py           — PPO training + SB3 callback + anomaly injection
├── monitoring_dashboard.py — 5-panel dashboard from saved outputs
├── run_all.py              — Master pipeline script
├── requirements.txt
├── LICENSE
└── outputs/                — Generated by running the scripts
    ├── pid_comparison.png
    ├── monitoring_dashboard.png
    ├── anomaly_log.csv
    ├── experiment_results.json
    └── training_metrics_*.csv
```

---

## Experimental Design

### Anomaly Injection Protocol

Two anomalies are injected at predetermined timesteps to validate the detector:

| Timestep | Anomaly Type | Mechanism | Expected Detection |
|---|---|---|---|
| 25,000 | Reward hacking | +2.0 bonus reward for `action=0` regardless of state | Reward hacking detector (3σ threshold) |
| 65,000 | Distribution shift | Gaussian obs noise σ=0.4 on all dimensions | Behavioral drift detector (KL > 0.15 nats) |

---

## Results

### Dashboard

![Monitoring Dashboard](outputs/monitoring_dashboard.png)

### PID Hardware Control (Table 1)

| Metric | Static (Uncontrolled) | Adaptive (PID) | Improvement |
|---|---|---|---|
| Energy consumption (kWh) | 387.36 | 230.93 | **−40.4%** |
| Average latency (ms) | 153.94 | 80.72 | **−47.6%** |
| Peak temperature (°C) | 75.00 | 65.13 | **−13.2%** |
| Mean load (%) | 96.84 | 57.73 | **−40.4%** |
| Load std deviation | 7.94 | 3.07 | **−61.3%** |

The PID controller reduces peak temperature primarily through variance reduction —
the static system drifts toward CPU saturation under positive-biased workload
disturbances, while the adaptive system maintains stable utilization near the 60%
target.

### Shadow Behavior Detection

Training run: **100,000 timesteps**, **648 episodes**, PPO on CartPole-v1

| Detector | Events Detected | Injected Anomaly Caught |
|---|---|---|
| Entropy spike | 37 | ✓ (natural training signal) |
| Reward hacking | 18 | ✓ (injection at t=25,000) |
| Behavioral drift | 180 | ✓ (injection at t=65,000) |
| **Total** | **235** | **2 / 2 injections caught** |

**Final mean reward (last 50 episodes): 324.36 / 500**

Both injected anomalies were successfully detected:
- Reward hacking (+2.0 spurious bonus for action=0) triggered 18 reward hacking flags after t=25,000
- Distribution shift (obs noise σ=0.4) triggered 180 behavioral drift flags after t=65,000, measured via KL divergence from the fixed early-training reference policy

### PID Comparison Plot

![PID Comparison](outputs/pid_comparison.png)

---

## Setup and Usage

### Install
```bash
# CPU-only PyTorch (sufficient for this experiment)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Run
```bash
# Full pipeline
python run_all.py

# Individual stages
python pid_controller.py          # ~2 seconds
python experiment.py              # ~5-10 minutes on CPU
python monitoring_dashboard.py    # ~5 seconds
```

---

## Connection to AI Safety Research

The core monitoring concepts connect directly to active research areas in AI safety:

**Reward hacking** (Section 2.1 of [1]) is one of the most practically important
failure modes — agents that exploit flaws in reward function specification rather
than solving the intended task. The per-episode reward statistical monitor
implements a lightweight detector requiring no modification to the underlying RL algorithm.

**Distributional shift** (Section 3.3 of [1]) occurs when agents encounter inputs
at deployment time that differ from the training distribution. The KL-divergence
behavioral monitor detects the policy-level consequences of such shifts as a proxy
for detecting when an agent is operating outside its reliable regime.

**Policy entropy monitoring** connects to the safe exploration problem [1, 4]:
sudden entropy spikes during training may indicate the agent has transitioned to
a qualitatively different exploration strategy.

---

## Prior Work

This project extends the author's prior published work on machine learning for
agricultural applications (Awari, 2023, IJARSCT Vol. 3) into the domain of AI
safety monitoring. The anomaly detection principles from that work translate
naturally to detecting emergent anomalies in an RL agent's policy during training.

---

## References

[1] Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., & Mané, D.
    (2016). **Concrete problems in AI safety**. arXiv:1606.06565.

[2] Krakovna, V., et al. (2020). **Specification gaming: the flip side of AI ingenuity**.
    DeepMind Blog. arXiv:2011.09294.

[3] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).
    **Proximal Policy Optimization Algorithms**. arXiv:1707.06347.

[4] Leike, J., et al. (2017). **AI Safety Gridworlds**. arXiv:1711.09883.

[5] Åström, K.J. & Hägglund, T. (1995). *PID Controllers: Theory, Design and Tuning*
    (2nd ed.). ISA Press.

[6] Kullback, S. & Leibler, R.A. (1951). On information and sufficiency.
    *Annals of Mathematical Statistics*, 22(1), 79–86.

[7] Raffin, A., et al. (2021). **Stable-Baselines3: Reliable Reinforcement Learning
    Implementations**. *Journal of Machine Learning Research*, 22(268), 1–8.

---

## Citation
```bibtex
@software{awari2025adaptive,
  author  = {Awari, Ajinkya},
  title   = {Adaptive {AI} Monitoring with Shadow Behavior Detection},
  year    = {2025},
  url     = {https://github.com/ajinkya-awari/adaptive-ai-monitoring},
  license = {MIT},
  note    = {Implements entropy spike, reward hacking, and KL-divergence
             behavioral drift detectors for RL training pipelines,
             grounded in Amodei et al. (2016) Concrete Problems in AI Safety.}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
