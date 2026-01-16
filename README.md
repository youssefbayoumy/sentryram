# 🛡️ SentryRAM 2.0 - Smart Detection Engine

![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.7+-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)

**Production-grade RAM analyzer with intelligent threat detection and minimal false positives.**

SentryRAM 2.0 is a sophisticated real-time memory monitoring tool that identifies suspicious processes, potential malware, cryptominers, and memory leaks using context-aware heuristics and smart whitelisting.

---

## ✨ Key Features

### 🎯 Smart Detection Engine
- **Context-Aware Analysis**: Distinguishes between legitimate installers and actual threats
- **Process Whitelist**: Validates critical Windows system processes and their locations
- **Parent-Child Analysis**: Detects suspicious process spawning patterns
- **Imposter Detection**: Identifies malicious processes masquerading as system files

### 🔍 Advanced Threat Detection
- **Cryptominer Detection**: Identifies high CPU/memory processes running for extended periods
- **Entropy Analysis**: Detects obfuscated or randomly-named malicious executables
- **Network Monitoring**: Flags suspicious port usage (C2 servers, backdoors)
- **Temporary Directory Execution**: Identifies malware running from temp folders

### 💾 RAM Health Monitoring
- **Memory Leak Detection**: Automatically identifies processes consuming >15% of total RAM
- **Real-time Metrics**: Live tracking of RAM usage, availability, and caching
- **Health Score**: Dynamic system health rating based on RAM and threat analysis
- **Actionable Advice**: Smart recommendations to optimize memory usage

### 🎨 Clean Dashboard Interface
- **Color-Coded Display**: Instant visual status with severity-based colors
- **Static Terminal UI**: Professional, easy-to-read dashboard layout
- **Silent Error Handling**: No clutter from permission errors
- **Auto-Refresh**: Updates every 5 seconds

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

3. **Run SentryRAM**
   ```bash
   python sentry_ram.py
   ```

### First Run
```bash
# On Windows (Run as Administrator for best results)
python sentry_ram.py

# On Linux/macOS (Use sudo for full access)
sudo python3 sentry_ram.py
```

---

## 📊 Usage

Once running, SentryRAM will display a real-time dashboard with:

### Dashboard Sections
1. **RAM Health Metrics**: Total, used, available, and cached memory
2. **Health Score**: 0-100% system health rating
3. **System Status**: CLEAN, SUSPICIOUS, or INFECTED
4. **System Recommendations**: Actionable advice for optimization
5. **Potential Memory Leaks**: Processes using excessive RAM
6. **Threats Detected**: Suspicious processes with severity levels
7. **Informational Alerts**: Legitimate installers and low-risk items

### Threat Severity Levels
- 🔴 **Critical**: System process imposters, suspicious parent-child spawning, malicious network activity
- 🟣 **High**: Cryptominers, temp directory execution, suspicious naming
- 🟡 **Medium**: General anomalies and heuristic matches
- ℹ️ **Info**: Legitimate installers and updaters

### Controls
- **Auto-refresh**: Every 5 seconds
- **Exit**: Press `Ctrl+C`

---

## 🧠 How It Works

### Detection Pipeline

1. **Whitelist Validation** (Highest Priority)
   - Checks if process is a known Windows system file
   - Validates executable path matches expected location
   - Flags imposters (e.g., `svchost.exe` in `C:\Temp`)

2. **Installer Recognition**
   - Identifies legitimate software installers
   - Reduces false positives for setup/update processes
   - Uses keyword and path-based heuristics

3. **Parent-Child Analysis**
   - Detects suspicious process relationships
   - Example: `svchost.exe` spawning `cmd.exe` or `powershell.exe`

4. **Behavioral Detection**
   - **Cryptominer Pattern**: High CPU + High RAM + Long runtime
   - **Entropy Analysis**: Detects randomly-named executables
   - **Network Anomalies**: Suspicious port listeners

5. **Path Analysis**
   - Flags execution from temporary directories
   - Identifies uncommon executable locations

6. **Memory Analysis**
   - Tracks RAM consumption per process
   - Identifies potential memory leaks (>15% total RAM)

---

## 📋 Requirements

### Dependencies
- `psutil` - Cross-platform process and system monitoring

### System Requirements
- **OS**: Windows 10/11, Linux (any distro), macOS 10.14+
- **RAM**: Minimal overhead (~10-20 MB)
- **Python**: 3.7 or higher
- **Permissions**: Administrator/root recommended (not required)

---

## 🔧 Configuration

### Customizing Detection Thresholds

Edit `sentry_ram.py` to modify detection parameters:

```python
# Forensic Constants (lines 87-91)
CRITICAL_RAM_THRESHOLD = 80.0      # RAM warning level (%)
HIGH_CPU_THRESHOLD = 80.0          # CPU usage threshold (%)
HIGH_MEMORY_MB = 500               # Memory threshold (MB)
MEMORY_LEAK_THRESHOLD = 15.0       # Memory leak detection (% of total RAM)
SUSPICIOUS_PORTS = {4444, 3333, 6667, 1337, 31337, 8080, 8888, 5555, 7777}
```

### Adding Custom Whitelisted Processes

```python
# Process Whitelist (lines 43-63)
PROCESS_WHITELIST = {
    'your_process.exe': r'c:\expected\path',
    # Add more trusted processes here
}
```

---

## 🛠️ Troubleshooting

### "Access Denied" Warnings
- **Solution**: Run with Administrator (Windows) or `sudo` (Linux/macOS)
- **Note**: SentryRAM silently handles these errors to keep the dashboard clean

### No Threats Detected (But You Suspect Malware)
- Ensure you're running as Administrator/root
- Check if the process is whitelisted
- Review `PROCESS_WHITELIST` for false negatives

### High False Positives
- Version 2.0 significantly reduces false positives
- Installers are automatically recognized
- Adjust entropy threshold in `is_suspicious_name()` (line 290)

---

## 📈 Roadmap

- [ ] Machine learning-based threat scoring
- [ ] Export threat reports to JSON/CSV
- [ ] Integration with VirusTotal API
- [ ] Process quarantine/termination capabilities
- [ ] Historical trend analysis
- [ ] Web-based dashboard

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

SentryRAM is a **defensive security tool** designed for legitimate system monitoring and threat detection. It is intended for:
- Personal system protection
- Security research and education
- IT administrators managing endpoints

**Use responsibly and only on systems you own or have explicit permission to monitor.**

---

## 👨‍💻 Author

**Youssef Bayoumy**
- GitHub: [@youssefbayoumy](https://github.com/youssefbayoumy)

---

## 🙏 Acknowledgments

- Built with [psutil](https://github.com/giampaolo/psutil) - Cross-platform library for system monitoring
- Inspired by production-grade endpoint security solutions

---

## 📞 Support

If you encounter any issues or have questions:
- Open an [issue](https://github.com/youssefbayoumy/sentryram/issues)
- Check the [troubleshooting section](#-troubleshooting)

---

**⭐ If you find SentryRAM useful, please consider giving it a star on GitHub!**
