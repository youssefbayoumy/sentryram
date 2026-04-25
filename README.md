# 🛡️ SENTRY RAM 2.0 - Smart Detection Engine

![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.7+-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)

**Production-grade RAM analyzer with intelligent threat detection and minimal false positives.**

SENTRY RAM 2.0 is a sophisticated real-time memory monitoring tool that identifies suspicious processes, potential malware, cryptominers, and memory leaks using context-aware heuristics and smart whitelisting.

---

## ✨ Key Features

### 🎯 Smart Detection Engine
- **Context-Aware Analysis**: Distinguishes between legitimate installers and actual threats.
- **Process Whitelist**: Validates critical Windows system processes and their locations.
- **Parent-Child Analysis**: Detects suspicious process spawning patterns (e.g., `svchost` -> `cmd`).
- **Imposter Detection**: Identifies malicious processes masquerading as system files in non-standard paths.

### 🔍 Advanced Threat Detection
- **Cryptominer Detection**: Identifies high CPU/memory processes running for extended periods.
- **Entropy Analysis**: Uses Shannon entropy to detect obfuscated or randomly-named malicious executables.
- **Network Monitoring**: Flags suspicious port usage (C2 servers, backdoors, etc.).
- **Temporary Directory Execution**: Identifies malware running from temp folders.

### 💾 RAM Health Monitoring
- **Memory Leak Detection**: Automatically identifies processes consuming >15% of total RAM.
- **Real-time Metrics**: Live tracking of RAM usage, availability, and caching.
- **Health Score**: Dynamic system health rating (0-100%) based on RAM and threat analysis.
- **Actionable Advice**: Smart recommendations to optimize memory usage.

### 🎨 Premium Terminal UI
- **Fixed ASCII Art**: High-visibility "SENTRY RAM" branding.
- **Color-Coded Display**: Instant visual status with severity-based colors (ANSI support).
- **Static Dashboard**: Professional, easy-to-read layout that auto-refreshes every 5 seconds.
- **Unicode Support**: Fixed encoding issues for cross-platform visual consistency.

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
   pip install -r requirements.txt
   ```

3. **Run SENTRY RAM**
   ```bash
   python sentry_ram.py
   ```

---

## 🧠 Technical Deep Dive

### 1. The Detection Pipeline
SENTRY RAM uses a multi-layered verification pipeline to minimize false positives while maximizing detection rates:

*   **Step 1: Whitelist Enforcement**: Every process is checked against a database of known system processes. If the process name matches but the executable path is incorrect (e.g., `lsass.exe` in `C:\Users\Public`), it is immediately flagged as a **Critical Imposter**.
*   **Step 2: Installer Recognition**: Processes running from temp directories with keywords like `setup`, `update`, or `patch` are automatically downgraded to "Informational" alerts to prevent annoying false alarms during software updates.
*   **Step 3: Relationship Analysis**: The engine monitors the process tree. If a system process like `winlogon.exe` spawns a command shell (`cmd.exe`), it triggers a critical threat alert.

### 2. Shannon Entropy Algorithm
To detect malicious processes with randomly generated names (common in polymorphic malware), SENTRY RAM calculates the **Shannon Entropy** of every unknown process name:
$$H = -\sum_{i=1}^{n} P(x_i) \log_2 P(x_i)$$
Where $P(x_i)$ is the probability of a character appearing in the string. A name with entropy $> 5.0$ is flagged as suspicious.

### 3. Memory Leak Analysis
The tool calculates a process's memory impact relative to total system RAM.
- **Formula**: `(Process_RSS / Total_System_RAM) * 100`
- **Threshold**: Processes exceeding `15.0%` are flagged as potential leaks, provided they aren't whitelisted system processes.

### 4. System Health Scoring
The health score (0-100%) is calculated dynamically based on system pressure and threat counts:
- **Starting Score**: 100%
- **RAM Pressure Deductions**: -10% for >70%, -20% for >80%, -30% for >90% usage.
- **Threat Deductions**: -15% for every suspicious process found (capped at 50% total deduction).
- **Status Mapping**:
    - `0 Critical Threats`: CLEAN
    - `>0 Medium/High Threats`: SUSPICIOUS
    - `>0 Critical Threats`: INFECTED

### 5. Network Heuristics
SENTRY RAM monitors active network listeners. It maintains a list of `SUSPICIOUS_PORTS` commonly used by malware (e.g., `4444` for Metasploit, `31337` for BackOrifice).

---

## 🔧 Configuration

### Customizing Detection Thresholds
Edit `sentry_ram.py` to modify forensic constants:
```python
CRITICAL_RAM_THRESHOLD = 80.0      # RAM warning level (%)
HIGH_CPU_THRESHOLD = 80.0          # CPU usage threshold (%)
MEMORY_LEAK_THRESHOLD = 15.0       # Memory leak detection (% of total RAM)
SUSPICIOUS_PORTS = {4444, 3333, 6667, 1337, 31337, 8080, 8888, 5555, 7777}
```

---

## 📋 Requirements
- `psutil` (>=5.9.0)
- Python 3.7 or higher
- Windows (CMD/PowerShell with ANSI support), Linux, or macOS

---

## 👨‍💻 Authors

This project was developed by:
- **youssef ossama zakaria bayoumy** - 320220006
- **Abdelrahmen Ayman Zakaria** - 320220018
- **Marwan Hamdy Mohyeldin** - 320220173
- **Abdelrahmen Mohamed Fayez ELkady** - 320220085

---

## ⚠️ Disclaimer
SENTRY RAM is a **defensive security tool**. It is intended for personal system protection, security research, and educational purposes. Use responsibly on systems you own or have explicit permission to monitor.

---

**⭐ If you find SENTRY RAM useful, please consider giving it a star on GitHub!**
