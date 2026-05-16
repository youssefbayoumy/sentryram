# 🛡️ SENTRY RAM 3.0 - Adaptive Detection Engine

![Version](https://img.shields.io/badge/version-3.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.7+-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)
![AI](https://img.shields.io/badge/AI-Isolation%20Forest-orange.svg)

**Production-grade RAM analyzer with an unsupervised AI anomaly detection engine that learns your system's behavioral baseline and adapts over time.**

SENTRY RAM 3.0 builds on the rule-based engine of v2.0 by integrating a lightweight **Isolation Forest** model. The scanner now distinguishes between "universally suspicious" (rule violations) and "anomalous for *this host*" (AI-scored deviations from your machine's learned baseline) — without requiring any labeled malware dataset, internet access, or GPU.

---

## ✨ What's New in 3.0

| | Version 2.0 | Version 3.0 |
|---|---|---|
| Detection approach | Static rules + fixed thresholds | Rules **+** adaptive AI scoring |
| CPU/Memory thresholds | Fixed (`80%`, `500 MB`) | Per-host baseline (learned) |
| Port detection | Fixed suspicious-port set | Fixed set + anomalous connection count |
| Process name analysis | Fixed entropy cutoff (`> 5.0`) | Fixed cutoff + behavioral deviation |
| System adaptation | Never adapts | Retrains every 30 minutes |
| Cross-session learning | No memory | Model persisted to `sentry_model.pkl` |
| Cold-start safety | N/A | Silent during 60-second warm-up |

---

## ✨ Key Features

### 🤖 AI Anomaly Detection (New in 3.0)
- **Unsupervised Learning**: An `IsolationForest` model trains on live process observations — no labeled data needed.
- **7-Dimensional Feature Vector**: `cpu%`, `memory_mb`, `runtime_hours`, `name_entropy`, `is_temp_path`, `has_suspicious_port`, `open_connections`.
- **Warm-up Phase**: Collects ≥ 300 process snapshots over ≥ 60 seconds before activating. The dashboard shows `🤖 AI:LEARNING` until ready.
- **Active Scoring**: Every process gets a score from `0.0` (normal) to `1.0` (highly anomalous). Scores ≥ `0.60` are injected into the threat pipeline.
- **Periodic Retraining**: Re-fits on a rolling 500-sample window every 30 minutes to adapt to new software, workload changes, and time-of-day patterns.
- **Model Persistence**: Fitted model is saved to `sentry_model.pkl` and reloaded on the next launch — skipping warm-up entirely on restart.
- **Graceful Degradation**: If `scikit-learn` is not installed, `AI_AVAILABLE = False` and the AI layer is silently skipped. All existing rules continue to operate normally.

### 🎯 Smart Detection Engine (Rules)
- **Context-Aware Analysis**: Distinguishes legitimate installers from actual threats.
- **Process Whitelist**: Validates critical Windows system processes and their allowed paths.
- **Parent-Child Analysis**: Detects suspicious process spawning (e.g., `svchost` → `cmd`).
- **Imposter Detection**: Identifies processes masquerading as system files in wrong locations.

### 🔍 Advanced Threat Detection
- **Cryptominer Detection**: Flags high CPU + high memory processes running for extended periods.
- **Entropy Analysis**: Shannon entropy detects obfuscated or randomly-named executables.
- **Network Monitoring**: Flags suspicious port usage (C2 servers, backdoors).
- **Temporary Directory Execution**: Identifies malware running from temp folders.

### 💾 RAM Health Monitoring
- **Memory Leak Detection**: Identifies processes consuming > 15% of total RAM.
- **Real-time Metrics**: Live tracking of RAM usage, availability, and caching.
- **Health Score**: Dynamic rating (0–100%) based on RAM pressure and threat count.
- **Actionable Advice**: Smart recommendations to optimize memory usage.

### 🎨 Premium Terminal UI
- **Color-Coded Display**: ANSI severity-based colors with live status updates.
- **AI Status Indicator**: Dashboard header shows `🤖 AI:LEARNING (Xs remaining)` → `🤖 AI:ACTIVE (N samples)`.
- **Auto-Refresh**: Dashboard updates every 5 seconds.

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.7+**
- **Administrator/Root privileges** (recommended for full process visibility)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/youssefbayoumy/sentryram.git
   cd sentryram
   ```

2. **Install dependencies**
   ```bash
   pip3 install -r requirements.txt
   ```

3. **Run SENTRY RAM**
   ```bash
   python3 sentry_ram.py
   ```

> **Note:** On first launch the AI engine enters a 60-second warm-up phase. The dashboard shows `🤖 AI:LEARNING` during this time — this is expected. After warm-up, the model fits automatically and the status changes to `🤖 AI:ACTIVE`.

---

## 🧠 Technical Deep Dive

### Detection Pipeline (8 Steps)

Every non-whitelisted process passes through eight sequential checks per scan cycle:

| Step | Check | Severity if triggered |
|---|---|---|
| 1 | **Whitelist enforcement** — wrong-path imposters | Critical |
| 2 | **Installer recognition** — downgrade to INFO | — |
| 3 | **Parent-child relationship** — e.g. `svchost` → `cmd` | Critical |
| 4 | **Cryptominer pattern** — high CPU + memory + long runtime | High |
| 5 | **Temp directory execution** | High |
| 6 | **Suspicious name entropy** (Shannon H > 5.0) | High |
| 7 | **Network anomaly** — known bad port listening | Critical |
| **8** | **🤖 AI anomaly score** — Isolation Forest deviation ≥ 0.60 | High |

### AI Architecture: Isolation Forest

```
Process snapshot → 7-float feature vector → StandardScaler → IsolationForest
                                                                     │
                                              score_samples() → normalize to [0,1]
                                                                     │
                                              score ≥ 0.60 → threat indicator added
```

**Why Isolation Forest?**
- **Unsupervised** — requires no labeled malware dataset; learns normality from live observations.
- **Lightweight** — 100 trees, ~KB of serialized model data, < 1 ms inference per process.
- **Novelty-friendly** — directly answers "is this process anomalous for *this host*?" without pre-defined rules.
- **Interpretable** — outputs a continuous anomaly score (0–1) rather than a black-box decision.

**Feature Vector**

| Index | Feature | Why it matters |
|---|---|---|
| 0 | `cpu_percent` | Cryptominers and worms spike this |
| 1 | `memory_mb` | Leaks and injectors grow this abnormally |
| 2 | `runtime_hours` (capped 720 h) | Short-lived spikes are suspicious |
| 3 | `name_entropy` | Obfuscated names have high entropy |
| 4 | `is_temp_path` (0/1) | Malware often runs from temp directories |
| 5 | `has_suspicious_port` (0/1) | Unusual for most desktop processes |
| 6 | `open_connections` | High connection counts indicate beaconing |

**Model Lifecycle**

```
Launch ──► LEARNING (60s + ≥300 samples)
               │
               ▼ first fit
           ACTIVE ──────────────────────► scores every process
               │                                │
               │◄── retrain every 30 min ───────┘
               │
         sentry_model.pkl (persisted)
               │
           Next launch ──► ACTIVE immediately (skip warm-up)
```

### Shannon Entropy Algorithm
$$H = -\sum_{i=1}^{n} P(x_i) \log_2 P(x_i)$$
Where $P(x_i)$ is the probability of each character. Names with entropy > 5.0 are flagged.

### Memory Leak Analysis
- **Formula**: `(Process_RSS / Total_System_RAM) × 100`
- **Threshold**: > 15% flags a potential leak.

### System Health Scoring
- **Starting score**: 100%
- **RAM deductions**: −10% (>70%), −20% (>80%), −30% (>90%)
- **Threat deductions**: −15% per suspicious process (max −50%)

---

## 🔧 Configuration

### AI Tuning
Edit `AnomalyDetector` constants in `sentry_ram.py`:

```python
WARMUP_SAMPLES   = 300    # Minimum process observations before first fit
WARMUP_SECONDS   = 60     # Minimum elapsed time before first fit
RETRAIN_INTERVAL = 1800   # Seconds between periodic re-fits (30 min)
HISTORY_MAX      = 500    # Rolling window size (samples)
THRESHOLD        = 0.60   # Anomaly score threshold (0.0–1.0)
```

### Rule-Based Tuning
```python
CRITICAL_RAM_THRESHOLD = 80.0      # RAM warning level (%)
HIGH_CPU_THRESHOLD     = 80.0      # CPU usage threshold (%)
MEMORY_LEAK_THRESHOLD  = 15.0      # Memory leak detection (% of total RAM)
SUSPICIOUS_PORTS       = {4444, 3333, 6667, 1337, 31337, 8080, 8888, 5555, 7777}
```

---

## 📋 Requirements

| Package | Version | Purpose |
|---|---|---|
| `psutil` | ≥ 5.9.0 | Process and RAM metrics |
| `scikit-learn` | ≥ 1.3.0 | Isolation Forest model |
| `numpy` | ≥ 1.24.0 | Feature vector operations |
| `joblib` | ≥ 1.3.0 | Model serialization (`sentry_model.pkl`) |

Install all at once:
```bash
pip3 install -r requirements.txt
```

> **Note:** `scikit-learn`, `numpy`, and `joblib` are optional in the sense that the tool still runs without them — the AI layer is automatically disabled and a `🤖 AI:DISABLED` notice appears in the dashboard header.

---

## 👨‍💻 Authors

This project was developed by:
- **Youssef Ossama Zakaria Bayoumy** — 320220006
- **Abdelrahmen Ayman Zakaria** — 320220018
- **Marwan Hamdy Mohyeldin** — 320220173
- **Abdelrahmen Mohamed Fayez ELkady** — 320220085

---

## ⚠️ Disclaimer
SENTRY RAM is a **defensive security tool**. It is intended for personal system protection, security research, and educational purposes. Use responsibly on systems you own or have explicit permission to monitor.

---

**⭐ If you find SENTRY RAM useful, please consider giving it a star on GitHub!**
