# SentryRAM 3.0 Quick Start Guide

## What's New in Version 3.0

✅ **Isolation Forest AI** — unsupervised anomaly detector learns your system's normal baseline  
✅ **Per-host thresholds** — CPU/memory anomalies scored relative to *your* machine, not global constants  
✅ **Adaptive retraining** — model re-fits every 30 minutes to track workload changes  
✅ **Model persistence** — fitted model saved to `sentry_model.pkl`; warm-up skipped on restart  
✅ **Graceful degradation** — runs normally without `scikit-learn` (AI layer silently disabled)  
✅ **Zero false-positive cold-start** — AI silent during 60-second warm-up; dashboard shows countdown  

Everything from v2.0 is preserved:  
✅ 80% fewer rule-based false positives · Whitelist · Installer recognition · Memory leak detection · Parent-child analysis

---

## Installation

```bash
pip3 install -r requirements.txt
```

This installs all four dependencies:

| Package | Purpose |
|---|---|
| `psutil` | Process and RAM metrics |
| `scikit-learn` | Isolation Forest model |
| `numpy` | Feature vector math |
| `joblib` | Model file serialization |

---

## Running SentryRAM 3.0

```bash
python3 sentry_ram.py
```

> Run with `sudo` / Administrator for full process visibility.

---

## What You'll See

### During AI Warm-up (first ~60 seconds)

```
🛡️  SENTRY RAM 3.0 - Adaptive Detection Engine
════════════════════════════════════════════════════════════════════════════════

🕐 2026-05-17 00:15:32 | 💻 Linux | 📊 Processes: 329 | 🤖 AI:LEARNING (43s remaining)

📊 RAM HEALTH METRICS
────────────────────────────────────────────────────────────────────────────────
Total RAM:      15.29 GB
Used RAM:       4.10 GB (32.6%)
HEALTH SCORE: 100%
STATUS:       CLEAN

✅ NO THREATS DETECTED
```

The AI is collecting process observations — no scoring yet.

### Once AI is Active

```
🕐 2026-05-17 00:16:45 | 💻 Linux | 📊 Processes: 331 | 🤖 AI:ACTIVE (331 samples)
```

Now every non-whitelisted process is scored against the learned baseline.

### AI-Flagged Process (example)

```
🚨 THREATS DETECTED

[HIGH] suspicious_proc (PID: 9912)
   CPU: 12.0% | Memory: 890.0 MB
   Path: /tmp/suspicious_proc
   Threat Indicators:
      • Running from temp directory: /tmp/suspicious_proc
      • AI anomaly score: 0.87/1.00 (deviation from learned baseline)
```

---

## AI Lifecycle at a Glance

```
Launch → LEARNING (60s + 300 samples) → ACTIVE → retrain every 30 min
                                           │
                                    sentry_model.pkl saved
                                           │
                                    Next launch: ACTIVE immediately
```

---

## Understanding Alerts

### ✅ Whitelisted — Not Flagged
- `csrss.exe`, `svchost.exe`, `lsass.exe` in System32
- 19 critical Windows processes trusted by default

### 🔴 Critical Alerts (Rules)
- System process in wrong location (IMPOSTER)
- `svchost.exe` spawning `cmd.exe`
- Process listening on port 4444, 3333, 31337, etc.

### 🔴 High Alerts (AI)
- `AI anomaly score: X.XX/1.00` — process deviates significantly from learned baseline

### 🟡 Info Alerts
- Legitimate installer detected (`setup.exe`, `update.exe` from temp)

### 🔴 Memory Leaks
- Processes using > 15% of total RAM

---

## Stopping the Tool

Press `Ctrl+C` to exit cleanly.

---

## AI Tuning

Edit `AnomalyDetector` constants in `sentry_ram.py`:

```python
WARMUP_SAMPLES   = 300    # Samples before first fit (default: ~3 scan cycles)
WARMUP_SECONDS   = 60     # Minimum warm-up time (seconds)
RETRAIN_INTERVAL = 1800   # Re-fit interval (seconds, default: 30 min)
HISTORY_MAX      = 500    # Rolling history window size
THRESHOLD        = 0.60   # Score threshold to trigger an alert (0.0–1.0)
```

Lower `THRESHOLD` → more sensitive (more alerts).  
Higher `THRESHOLD` → more conservative (fewer alerts).

---

## Version Comparison

| Feature | v1.0 | v2.0 | v3.0 |
|---|---|---|---|
| False positives | High | ~80% reduced | Further reduced (AI adapts) |
| Whitelist | None | 19 processes | 19 processes |
| Installer detection | No | Yes | Yes |
| Memory leaks | No | Yes | Yes |
| Adaptive thresholds | No | No | **Yes (AI)** |
| Anomaly scoring | No | No | **Yes (0.0–1.0)** |
| Model persistence | No | No | **Yes (`sentry_model.pkl`)** |
| Dashboard | Scrolling | Static | Static + AI status |

---

## Pro Tips

1. **Run with admin/root** for full process visibility
2. **Let it run for > 60 s** before trusting AI alerts — the model needs time to learn
3. **Delete `sentry_model.pkl`** to force a fresh baseline if you make major hardware/software changes
4. **Lower `THRESHOLD` to 0.50** on high-security systems for more sensitive detection
5. **Use with antivirus** — defense-in-depth approach
