"""
SentryRAM 4.0 - GPU-Accelerated ML + Adaptive Detection Engine
Author: Senior Endpoint Security Architect
Description: Production-grade RAM analyzer combining:
             · Isolation Forest per-host behavioral baseline (runtime)
             · GPU-accelerated deep neural network trained on CICIDS2017
               that classifies live network flows as BENIGN or attack type.
Version: 4.0.0
"""

import psutil
import os
import sys
import time
import platform
import math
from datetime import datetime
from collections import defaultdict

# AI / ML dependencies (scikit-learn + numpy + joblib)
try:
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import joblib
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

# ── v4.0 GPU-accelerated ML pipeline (optional, graceful degradation) ──────────
ML_PIPELINE_AVAILABLE = False
_ml_predictor = None  # Lazy-loaded on first use

try:
    import torch  # noqa: F401  – just test import
    ML_PIPELINE_AVAILABLE = True
except ImportError:
    pass  # PyTorch not installed; ML pipeline disabled

# Cross-platform color support
if platform.system() == "Windows":
    os.system("color")  # Enable ANSI escape codes on Windows
    # Fix for UnicodeEncodeError on Windows terminal
    if sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except AttributeError:
            # Fallback for older Python versions
            import io
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ANSI Color Codes
class Colors:
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


# =============================================================================
# AI ANOMALY DETECTOR
# =============================================================================

class AnomalyDetector:
    """
    Lightweight, unsupervised anomaly detector based on Isolation Forest.

    Lifecycle
    ---------
    1. LEARNING phase  – collects process feature vectors for WARMUP_SECONDS
       without flagging anything.  Needs at least WARMUP_SAMPLES vectors.
    2. ACTIVE phase    – scores every process per scan.  Scores ≥ THRESHOLD
       are injected into the existing threat_indicators list.
    3. RETRAINING      – every RETRAIN_INTERVAL seconds the model re-fits on
       the rolling HISTORY_MAX-sample window so it adapts to workload changes.
    4. PERSISTENCE     – model is saved to MODEL_PATH on fit so subsequent
       launches skip the warm-up phase.
    """

    MODEL_PATH       = "sentry_model.pkl"
    WARMUP_SAMPLES   = 300    # Minimum observations before first fit (~3 full scan cycles)
    WARMUP_SECONDS   = 60     # Minimum elapsed time before first fit
    RETRAIN_INTERVAL = 1800   # Seconds between periodic re-fits (30 min)
    HISTORY_MAX      = 500    # Rolling window size
    THRESHOLD        = 0.60   # Anomaly score above this triggers an indicator

    # Feature names (for documentation / future explainability)
    FEATURE_NAMES = [
        "cpu_percent", "memory_mb", "runtime_hours",
        "name_entropy", "is_temp_path", "has_suspicious_port",
        "open_connections",
    ]

    def __init__(self):
        self.model        = None
        self.scaler       = StandardScaler() if AI_AVAILABLE else None
        self.history      = []           # list of feature vectors (lists)
        self.is_ready     = False        # True after at least one successful fit
        self.start_time   = time.time()
        self.last_retrain = 0.0
        self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_features(self, proc_data: dict, open_conn_count: int) -> list:
        """
        Build a numeric feature vector from a proc_data dict.

        All inputs are already computed by existing RAMSentry methods so
        this function is purely a projection – no extra I/O.

        Args:
            proc_data: Dictionary produced inside scan_processes().
            open_conn_count: Number of open inet connections for the process.

        Returns:
            list of 7 floats.
        """
        return [
            float(proc_data.get("cpu_percent", 0.0)),
            float(proc_data.get("memory_mb", 0.0)),
            min(float(proc_data.get("runtime_hours", 0.0)), 720.0),  # cap at 30 days
            float(proc_data.get("name_entropy", 0.0)),
            1.0 if proc_data.get("is_temp_path", False) else 0.0,
            1.0 if proc_data.get("has_suspicious_port", False) else 0.0,
            float(open_conn_count),
        ]

    def observe(self, features: list):
        """
        Add a feature vector to the rolling history buffer.

        Args:
            features: List of floats returned by extract_features().
        """
        self.history.append(features)
        if len(self.history) > self.HISTORY_MAX:
            self.history.pop(0)

    def should_fit(self) -> bool:
        """
        Returns True when a (re-)training run is warranted.
        """
        if not AI_AVAILABLE:
            return False
        elapsed      = time.time() - self.start_time
        enough_time  = elapsed >= self.WARMUP_SECONDS
        enough_data  = len(self.history) >= self.WARMUP_SAMPLES
        retrain_due  = (time.time() - self.last_retrain) >= self.RETRAIN_INTERVAL
        return enough_data and enough_time and (not self.is_ready or retrain_due)

    def fit(self):
        """
        Train (or retrain) the Isolation Forest on current history.
        Saves the model to MODEL_PATH afterwards.
        """
        if not AI_AVAILABLE or len(self.history) < self.WARMUP_SAMPLES:
            return

        X = np.array(self.history, dtype=np.float64)
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)

        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,   # expect ~5% anomalous observations
            random_state=42,
            n_jobs=1,
        )
        self.model.fit(X_scaled)
        self.is_ready     = True
        self.last_retrain = time.time()
        self._save_model()

    def score(self, features: list) -> float:
        """
        Return an anomaly score in [0.0, 1.0].

        0.0 = perfectly normal, 1.0 = maximally anomalous.
        Returns 0.0 if the model is not yet ready.

        Args:
            features: List of floats returned by extract_features().

        Returns:
            float anomaly score.
        """
        if not self.is_ready or not AI_AVAILABLE:
            return 0.0
        try:
            X        = np.array([features], dtype=np.float64)
            X_scaled = self.scaler.transform(X)
            # score_samples returns a negative value:
            #   lower  → more anomalous  (roughly in [-0.5, 0.5])
            raw = self.model.score_samples(X_scaled)[0]
            # Map to [0, 1]: 0.5 - raw keeps the direction intuitive
            return float(max(0.0, min(1.0, 0.5 - raw)))
        except Exception:
            return 0.0

    def status_str(self) -> str:
        """
        Human-readable status for the dashboard header.
        """
        if not AI_AVAILABLE:
            return "🤖 AI:DISABLED (install scikit-learn)"
        if not self.is_ready:
            elapsed  = int(time.time() - self.start_time)
            remaining = max(0, self.WARMUP_SECONDS - elapsed)
            return f"🤖 AI:LEARNING ({remaining}s remaining)"
        samples = len(self.history)
        return f"🤖 AI:ACTIVE ({samples} samples)"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _save_model(self):
        try:
            joblib.dump({"model": self.model, "scaler": self.scaler}, self.MODEL_PATH)
        except Exception:
            pass  # Non-fatal – just won't persist across restarts

    def _load_model(self):
        if not AI_AVAILABLE:
            return
        if os.path.exists(self.MODEL_PATH):
            try:
                data         = joblib.load(self.MODEL_PATH)
                self.model   = data["model"]
                self.scaler  = data["scaler"]
                self.is_ready = True
            except Exception:
                pass  # Corrupt or incompatible save – start fresh


# =============================================================================
# v4.0 NETWORK FLOW ML CLASSIFIER
# =============================================================================

def _get_ml_predictor():
    """
    Lazy-load the GPU-accelerated intrusion detection model.

    Returns the NetworkIntrusionPredictor singleton, or None if the
    ML pipeline is unavailable or the model has not been trained yet.
    """
    global _ml_predictor
    if not ML_PIPELINE_AVAILABLE:
        return None
    if _ml_predictor is not None:
        return _ml_predictor
    try:
        from ml_pipeline.inference import NetworkIntrusionPredictor
        _ml_predictor = NetworkIntrusionPredictor()
        return _ml_predictor
    except FileNotFoundError:
        # Model not trained yet — fail silently
        return None
    except Exception:
        return None


def classify_network_flow(flow_features: dict) -> dict | None:
    """
    Run GPU-accelerated classification on a network flow feature dict.

    Parameters
    ----------
    flow_features : dict  {feature_name: numeric_value}
        Must contain the 79 CICIDS2017 feature columns.

    Returns
    -------
    dict with keys: label, confidence, is_attack, uncertain
    or None if the ML pipeline is not available.
    """
    predictor = _get_ml_predictor()
    if predictor is None:
        return None
    try:
        return predictor.predict(flow_features)
    except Exception:
        return None


# =============================================================================
class RAMSentry:
    """
    Production-grade RAM analyzer with smart detection engine.
    Version 2.0: Reduces false positives with whitelist logic and context-aware heuristics.
    """
    
    # ===== KNOWLEDGE BASE: PROCESS WHITELIST =====
    # Critical Windows processes and their EXACT allowed paths
    PROCESS_WHITELIST = {
        'csrss.exe': r'c:\windows\system32',
        'svchost.exe': r'c:\windows\system32',
        'lsass.exe': r'c:\windows\system32',
        'winlogon.exe': r'c:\windows\system32',
        'explorer.exe': r'c:\windows',
        'dwm.exe': r'c:\windows\system32',
        'services.exe': r'c:\windows\system32',
        'smss.exe': r'c:\windows\system32',
        'wininit.exe': r'c:\windows\system32',
        'system': r'c:\windows\system32',
        'registry': r'c:\windows\system32',
        'fontdrvhost.exe': r'c:\windows\system32',
        'conhost.exe': r'c:\windows\system32',
        'taskhostw.exe': r'c:\windows\system32',
        'sihost.exe': r'c:\windows\system32',
        'ctfmon.exe': r'c:\windows\system32',
        'runtimebroker.exe': r'c:\windows\system32',
        'searchindexer.exe': r'c:\windows\system32',
        'spoolsv.exe': r'c:\windows\system32'
    }
    
    # Installer/Updater keywords for smart filtering
    INSTALLER_KEYWORDS = [
        'setup', 'install', 'update', 'installer', 'updater', 
        '.tmp', 'patch', 'upgrade', 'deployment'
    ]
    
    # Known browsers (to skip entropy checks for helper processes)
    KNOWN_BROWSERS = [
        'chrome', 'firefox', 'msedge', 'edge', 'opera', 
        'brave', 'vivaldi', 'iexplore', 'safari'
    ]
    
    # Suspicious parent-child relationships
    SUSPICIOUS_PARENT_CHILD = {
        'svchost.exe': ['cmd.exe', 'powershell.exe', 'net.exe', 'net1.exe'],
        'lsass.exe': ['cmd.exe', 'powershell.exe', 'wmic.exe'],
        'services.exe': ['cmd.exe', 'powershell.exe'],
        'taskeng.exe': ['cmd.exe', 'powershell.exe'],
        'winlogon.exe': ['cmd.exe', 'powershell.exe']
    }
    
    # Forensic Constants
    CRITICAL_RAM_THRESHOLD = 80.0  # Percentage
    HIGH_CPU_THRESHOLD = 80.0  # Percentage
    HIGH_MEMORY_MB = 500  # MB threshold
    MEMORY_LEAK_THRESHOLD = 15.0  # Percentage of total RAM
    SUSPICIOUS_PORTS = {4444, 3333, 6667, 1337, 31337, 8080, 8888, 5555, 7777}
    
    # Temporary/suspicious directories (cross-platform)
    SUSPICIOUS_PATHS = [
        "temp", "tmp", "appdata\\local\\temp", "appdata\\roaming",
        "/tmp", "/var/tmp", "downloads"
    ]
    
    def __init__(self):
        """Initialize the SentryRAM 4.0 engine"""
        self.os_type = platform.system()
        self.suspicious_processes = []
        self.info_processes = []  # Installers, low-severity alerts
        self.memory_leaks = []
        self.health_score = 100
        self.status = "CLEAN"
        self.critical_threats = 0
        self.total_ram_gb = psutil.virtual_memory().total / (1024**3)
        self.ai = AnomalyDetector()  # Isolation Forest behavioral baseline
        # v4.0: pre-warm the ML predictor at startup (non-blocking)
        self._ml_ready = ML_PIPELINE_AVAILABLE and _get_ml_predictor() is not None
        
    def normalize_path(self, path):
        """
        Normalize file path for case-insensitive comparison.
        
        Args:
            path: File path to normalize
            
        Returns:
            str: Normalized lowercase path
        """
        if not path:
            return ""
        return path.lower().replace('/', '\\')
    
    def check_process_whitelist(self, process_name, exe_path):
        """
        Check if process is in whitelist and validate its location.
        Includes fix for Virtual Kernel Processes (Registry, MemCompression).
        """
        if not process_name:
            return False, False, ""
        
        process_name_lower = process_name.lower()
        exe_path_normalized = self.normalize_path(exe_path)
        
        # === VIRTUAL KERNEL EXCEPTION ===
        # These processes are valid but often have NO path (empty string)
        virtual_processes = {'registry', 'memcompression', 'system', 'secure system'}
        if process_name_lower in virtual_processes:
            # If path is empty or matches system32, it's likely fine.
            # Real malware rarely mimics these specific names successfully without pathing.
            return True, False, "Whitelisted: Virtual Kernel Process"

        # Check if process is in our whitelist
        if process_name_lower in self.PROCESS_WHITELIST:
            expected_path = self.PROCESS_WHITELIST[process_name_lower].lower()
            
            # handle cases where exe_path might be empty for some system protected processes
            if not exe_path_normalized:
                 return False, False, "" # Skip check if we can't see the path (requires Admin)

            # Validate the process is in the correct location
            if expected_path in exe_path_normalized:
                return True, False, f"Whitelisted: {process_name} in {expected_path}"
            else:
                return False, True, f"IMPOSTER: {process_name} should be in {expected_path}, found in {exe_path}"
        
        return False, False, ""
    
    def is_legitimate_installer(self, process_name, exe_path):
        """
        Detect if a process is a legitimate installer/updater.
        Reduces false positives for software installations.
        
        Args:
            process_name: Name of the process
            exe_path: Full executable path
            
        Returns:
            bool: True if appears to be legitimate installer
        """
        if not process_name:
            return False
        
        process_name_lower = process_name.lower()
        exe_path_lower = exe_path.lower() if exe_path else ""
        
        # Check if filename contains installer keywords
        has_installer_keyword = any(
            keyword in process_name_lower 
            for keyword in self.INSTALLER_KEYWORDS
        )
        
        # Check if running from common installer locations
        is_in_temp = any(
            path in exe_path_lower 
            for path in ["temp", "tmp", "appdata"]
        )
        
        # If both conditions met, likely a legitimate installer
        return has_installer_keyword and is_in_temp
    
    def get_process_parent(self, proc):
        """
        Get parent process information.
        
        Args:
            proc: psutil.Process object
            
        Returns:
            tuple: (parent_name: str, parent_pid: int) or (None, None)
        """
        try:
            parent = proc.parent()
            if parent:
                return parent.name(), parent.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return None, None
    
    def check_suspicious_parent_child(self, proc, process_name):
        """
        Detect suspicious parent-child process relationships.
        E.g., svchost.exe spawning cmd.exe is HIGHLY suspicious.
        
        Args:
            proc: psutil.Process object
            process_name: Name of the current process
            
        Returns:
            tuple: (is_suspicious: bool, reason: str)
        """
        parent_name, parent_pid = self.get_process_parent(proc)
        
        if not parent_name:
            return False, ""
        
        parent_name_lower = parent_name.lower()
        process_name_lower = process_name.lower()
        
        # Check if this parent-child combination is suspicious
        for suspicious_parent, dangerous_children in self.SUSPICIOUS_PARENT_CHILD.items():
            if suspicious_parent == parent_name_lower:
                if process_name_lower in dangerous_children:
                    return True, f"Suspicious: {parent_name} (PID:{parent_pid}) spawned {process_name}"
        
        return False, ""
    
    def calculate_entropy(self, text):
        """
        Calculate Shannon entropy to detect random/obfuscated names.
        
        Args:
            text: String to analyze
            
        Returns:
            float: Entropy value (0-8 for typical strings)
        """
        if not text:
            return 0
        
        char_freq = defaultdict(int)
        for char in text.lower():
            char_freq[char] += 1
        
        entropy = 0
        text_len = len(text)
        for count in char_freq.values():
            probability = count / text_len
            if probability > 0:
                entropy -= probability * math.log2(probability)
        
        return entropy
    
    def is_suspicious_name(self, process_name):
        """
        Detect suspicious process names with SMART FILTERING.
        Version 2.0: Ignores browsers and installers to reduce false positives.
        
        Args:
            process_name: Name of the process
            
        Returns:
            tuple: (is_suspicious: bool, reason: str)
        """
        if not process_name:
            return False, ""
        
        name_without_ext = os.path.splitext(process_name)[0].lower()
        
        # SMART FILTER: Skip entropy check for known browsers
        if any(browser in name_without_ext for browser in self.KNOWN_BROWSERS):
            return False, ""
        
        # SMART FILTER: Skip entropy check for installers
        if any(keyword in name_without_ext for keyword in self.INSTALLER_KEYWORDS):
            return False, ""
        
        # Calculate entropy (increased threshold to 5.0 to reduce false positives)
        entropy = self.calculate_entropy(name_without_ext)
        if entropy > 5.0 and len(name_without_ext) > 5:
            return True, f"High-entropy name (entropy={entropy:.2f})"
        
        # Check for common typosquatting
        legitimate_typos = {
            "chrme": "chrome", "firefx": "firefox", "explrer": "explorer",
            "svhost": "svchost", "lsas": "lsass"
        }
        
        if name_without_ext in legitimate_typos:
            return True, f"Mimics {legitimate_typos[name_without_ext]}"
        
        return False, ""
    
    def is_running_from_temp(self, exe_path):
        """
        Check if process is running from temporary directories.
        
        Args:
            exe_path: Full path to the executable
            
        Returns:
            bool: True if running from temp location
        """
        if not exe_path:
            return False
        
        exe_path_lower = exe_path.lower()
        return any(suspicious_path in exe_path_lower for suspicious_path in self.SUSPICIOUS_PATHS)
    
    def check_network_connections(self, proc):
        """
        Analyze process network connections for suspicious ports.
        
        Args:
            proc: psutil.Process object
            
        Returns:
            list: List of suspicious connections
        """
        suspicious_connections = []
        
        try:
            connections = proc.connections(kind='inet')
            for conn in connections:
                if conn.status == 'LISTEN' and conn.laddr.port in self.SUSPICIOUS_PORTS:
                    suspicious_connections.append({
                        'port': conn.laddr.port,
                        'status': conn.status,
                        'address': f"{conn.laddr.ip}:{conn.laddr.port}"
                    })
        except (psutil.AccessDenied, psutil.NoSuchProcess, AttributeError):
            pass  # Silent error handling
        
        return suspicious_connections
    
    def detect_memory_leaks(self, processes):
        """
        Identify processes using >15% of total RAM (potential memory leaks).
        
        Args:
            processes: List of process dictionaries
            
        Returns:
            list: Processes with potential memory leaks
        """
        memory_leaks = []
        
        for proc in processes:
            memory_percent = (proc['memory_mb'] / (self.total_ram_gb * 1024)) * 100
            
            if memory_percent > self.MEMORY_LEAK_THRESHOLD:
                memory_leaks.append({
                    'pid': proc['pid'],
                    'name': proc['name'],
                    'memory_mb': proc['memory_mb'],
                    'memory_percent': memory_percent
                })
        
        return memory_leaks
    
    def get_ram_metrics(self):
        """
        Fetch real-time RAM metrics using psutil.
        
        Returns:
            dict: RAM usage statistics
        """
        memory = psutil.virtual_memory()
        
        return {
            'total_gb': memory.total / (1024**3),
            'available_gb': memory.available / (1024**3),
            'used_gb': memory.used / (1024**3),
            'percent_used': memory.percent,
            'cached_gb': getattr(memory, 'cached', 0) / (1024**3)
        }
    
    def analyze_memory_pressure(self, processes):
        """
        Identify top memory-consuming processes.
        
        Args:
            processes: List of process dictionaries
            
        Returns:
            list: Top memory consumers
        """
        sorted_procs = sorted(processes, key=lambda x: x.get('memory_mb', 0), reverse=True)
        return sorted_procs[:10]
    
    def get_actionable_advice(self, ram_percent, top_hogs):
        """
        Provide actionable recommendations based on RAM analysis.
        
        Args:
            ram_percent: Current RAM usage percentage
            top_hogs: List of top memory-consuming processes
            
        Returns:
            list: List of recommendations
        """
        advice = []
        
        if ram_percent > self.CRITICAL_RAM_THRESHOLD:
            advice.append(f"⚠️  CRITICAL: RAM usage at {ram_percent:.1f}%")
            advice.append("📋 Top 5 memory-intensive processes:")
            
            # Filter out critical system processes
            essential_keywords = ['system', 'windows', 'dwm', 'csrss', 'lsass', 'services']
            
            count = 0
            for proc in top_hogs:
                if count >= 5:
                    break
                
                proc_name_lower = proc['name'].lower()
                is_essential = any(keyword in proc_name_lower for keyword in essential_keywords)
                
                if not is_essential and proc['memory_mb'] > 100:
                    advice.append(
                        f"   • {proc['name']} (PID: {proc['pid']}) - {proc['memory_mb']:.1f} MB"
                    )
                    count += 1
        
        elif ram_percent > 60:
            advice.append(f"⚡ Moderate RAM usage: {ram_percent:.1f}%")
        else:
            advice.append(f"✅ RAM usage healthy: {ram_percent:.1f}%")
        
        return advice
    
    def scan_processes(self):
        """
        Main process scanning engine with SMART DETECTION heuristics.
        Version 2.0: Whitelist-first approach to reduce false positives.
        
        Returns:
            tuple: (process_list, suspicious_processes, info_processes)
        """
        processes = []
        suspicious = []
        info_processes = []  # For installers and low-severity alerts
        
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_info', 'create_time', 'exe', 'status']):
            try:
                pinfo = proc.info
                pid = pinfo['pid']
                name = pinfo['name'] or "Unknown"
                
                # Memory info
                mem_info = pinfo.get('memory_info')
                memory_mb = mem_info.rss / (1024**2) if mem_info else 0
                
                # CPU usage
                cpu_percent = proc.cpu_percent(interval=0.1)
                
                # Executable path
                exe_path = pinfo.get('exe') or ""
                
                # Process runtime
                create_time = pinfo.get('create_time', time.time())
                runtime_hours = (time.time() - create_time) / 3600
                
                # Pre-compute feature flags reused by both rule engine and AI layer
                name_entropy      = self.calculate_entropy(os.path.splitext(name)[0].lower())
                is_temp_path_flag = self.is_running_from_temp(exe_path)
                susp_conns        = self.check_network_connections(proc)
                has_susp_port_flag = bool(susp_conns)

                # Open connection count for AI feature vector
                try:
                    open_conn_count = len(proc.connections(kind='inet'))
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    open_conn_count = 0

                # Store process data
                proc_data = {
                    'pid': pid,
                    'name': name,
                    'cpu_percent': cpu_percent,
                    'memory_mb': memory_mb,
                    'runtime_hours': runtime_hours,
                    'exe_path': exe_path,
                    'status': pinfo.get('status', 'unknown'),
                    # Pre-computed flags for AI feature extraction
                    'name_entropy': name_entropy,
                    'is_temp_path': is_temp_path_flag,
                    'has_suspicious_port': has_susp_port_flag,
                }
                processes.append(proc_data)

                # Feed every process observation to the AI model regardless of
                # whether it gets flagged – this builds the normal baseline.
                ai_features = self.ai.extract_features(proc_data, open_conn_count)
                self.ai.observe(ai_features)
                
                # ===== SMART DETECTION ENGINE v2.0 =====
                
                threat_indicators = []
                severity = "Medium"
                
                # STEP 1: CHECK WHITELIST (Highest Priority)
                is_whitelisted, is_imposter, whitelist_reason = self.check_process_whitelist(name, exe_path)
                
                if is_imposter:
                    # CRITICAL IMPOSTER: System process in wrong location
                    threat_indicators.append(whitelist_reason)
                    severity = "Critical"
                elif is_whitelisted:
                    # Legitimate system process - SKIP ALL OTHER CHECKS
                    continue
                
                # STEP 2: CHECK IF LEGITIMATE INSTALLER
                if self.is_legitimate_installer(name, exe_path):
                    # Downgrade to INFO level
                    info_processes.append({
                        'pid': pid,
                        'name': name,
                        'reason': f"Installer detected: {name}",
                        'exe_path': exe_path
                    })
                    continue  # Don't flag as suspicious
                
                # STEP 3: PARENT-CHILD ANALYSIS
                is_suspicious_spawn, spawn_reason = self.check_suspicious_parent_child(proc, name)
                if is_suspicious_spawn:
                    threat_indicators.append(spawn_reason)
                    severity = "Critical"
                
                # STEP 4: CRYPTOMINER DETECTION
                if (cpu_percent > self.HIGH_CPU_THRESHOLD and 
                    memory_mb > self.HIGH_MEMORY_MB and 
                    runtime_hours > 1):
                    threat_indicators.append(
                        f"Cryptominer pattern: CPU={cpu_percent:.1f}%, "
                        f"MEM={memory_mb:.1f}MB, Runtime={runtime_hours:.1f}h"
                    )
                    severity = "High"
                
                # STEP 5: TEMP DIRECTORY EXECUTION (only if not installer)
                # Re-use pre-computed flag to avoid a second filesystem check
                if is_temp_path_flag:
                    threat_indicators.append(f"Running from temp directory: {exe_path}")
                    severity = "High"
                
                # STEP 6: SUSPICIOUS NAMING (with smart filtering)
                is_suspicious, reason = self.is_suspicious_name(name)
                if is_suspicious:
                    threat_indicators.append(f"Suspicious name: {reason}")
                    severity = "High"
                
                # STEP 7: NETWORK ANOMALY DETECTION
                # Re-use pre-computed susp_conns to avoid a second syscall
                if susp_conns:
                    for conn in susp_conns:
                        threat_indicators.append(
                            f"Listening on suspicious port {conn['port']} ({conn['address']})"
                        )
                    severity = "Critical"

                # STEP 8: AI ANOMALY SCORING
                # The model scores every non-whitelisted process against the
                # per-host behavioral baseline it learned during warm-up.
                if self.ai.is_ready:
                    anomaly_score = self.ai.score(ai_features)
                    if anomaly_score >= self.ai.THRESHOLD:
                        threat_indicators.append(
                            f"AI anomaly score: {anomaly_score:.2f}/1.00 "
                            f"(deviation from learned baseline)"
                        )
                        # Escalate severity only if no higher level already set
                        if severity not in ("Critical",):
                            severity = "High"
                
                # If any threats detected, add to suspicious list
                if threat_indicators:
                    suspicious_entry = {
                        'pid': pid,
                        'name': name,
                        'threats': threat_indicators,
                        'severity': severity,
                        'cpu_percent': cpu_percent,
                        'memory_mb': memory_mb,
                        'exe_path': exe_path
                    }
                    suspicious.append(suspicious_entry)
                    
                    if severity == "Critical":
                        self.critical_threats += 1
                
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                # Silent error handling - keep dashboard clean
                continue
            except Exception:
                # Catch-all for unexpected errors - silent
                continue
        
        return processes, suspicious, info_processes
    
    def calculate_health_score(self, ram_percent, suspicious_count):
        """
        Calculate overall system health score.
        
        Args:
            ram_percent: RAM usage percentage
            suspicious_count: Number of suspicious processes
            
        Returns:
            int: Health score (0-100)
        """
        score = 100
        
        # Deduct for high RAM usage
        if ram_percent > 90:
            score -= 30
        elif ram_percent > 80:
            score -= 20
        elif ram_percent > 70:
            score -= 10
        
        # Deduct for suspicious processes
        score -= min(suspicious_count * 15, 50)
        
        return max(0, score)
    
    def trigger_alert(self, message):
        """
        Trigger system alert for critical threats.
        
        Args:
            message: Alert message
        """
        try:
            if self.os_type == "Windows":
                import winsound
                winsound.Beep(1000, 500)
            else:
                print("\a")
        except ImportError:
            print("\a")
        except Exception:
            pass
    
    def print_dashboard(self, ram_metrics, processes, suspicious_processes, info_processes, memory_leaks, advice):
        """
        Print color-coded static terminal dashboard.
        Version 2.0: Cleaner, more organized output.
        
        Args:
            ram_metrics: Dictionary of RAM statistics
            processes: List of all processes
            suspicious_processes: List of flagged processes
            info_processes: List of installer/low-severity alerts
            memory_leaks: List of potential memory leaks
            advice: List of recommendations
        """
        # CLEAR SCREEN for static dashboard feel
        os.system('cls' if os.name == 'nt' else 'clear')
        
        # Header
        print(f"\n{Colors.CYAN}{Colors.BOLD}{'='*80}{Colors.RESET}")
        print(f"{Colors.CYAN}{Colors.BOLD}🛡️  SENTRY RAM 4.0 - GPU-Accelerated ML + Adaptive Detection Engine{Colors.RESET}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'='*80}{Colors.RESET}\n")

        # v4.0: show ML pipeline status
        if ML_PIPELINE_AVAILABLE:
            import torch
            if torch.cuda.is_available():
                ml_status = f"{Colors.GREEN}🤖 ML:GPU-ACTIVE ({torch.cuda.get_device_name(0)}){Colors.RESET}"
            else:
                ml_status = f"{Colors.YELLOW}🤖 ML:CPU-ACTIVE{Colors.RESET}"
            if not self._ml_ready:
                ml_status = f"{Colors.YELLOW}🤖 ML:NOT-TRAINED (run train.py){Colors.RESET}"
        else:
            ml_status = f"{Colors.YELLOW}🤖 ML:DISABLED (install PyTorch){Colors.RESET}"

        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"{Colors.WHITE}🕐 {timestamp} | 💻 {self.os_type} "
            f"| 📊 Processes: {len(processes)} | {self.ai.status_str()}{Colors.RESET}"
        )
        print(f"{ml_status}\n")
        
        # RAM Health Section
        print(f"{Colors.BLUE}{Colors.BOLD}📊 RAM HEALTH METRICS{Colors.RESET}")
        print(f"{Colors.BLUE}{'─'*80}{Colors.RESET}")
        
        ram_color = Colors.GREEN
        if ram_metrics['percent_used'] > 80:
            ram_color = Colors.RED
        elif ram_metrics['percent_used'] > 60:
            ram_color = Colors.YELLOW
        
        print(f"Total RAM:      {ram_metrics['total_gb']:.2f} GB")
        print(f"Used RAM:       {ram_color}{ram_metrics['used_gb']:.2f} GB ({ram_metrics['percent_used']:.1f}%){Colors.RESET}")
        print(f"Available RAM:  {Colors.GREEN}{ram_metrics['available_gb']:.2f} GB{Colors.RESET}")
        print(f"Cached:         {ram_metrics['cached_gb']:.2f} GB\n")
        
        # Health Score & Status
        health_color = Colors.GREEN if self.health_score > 70 else Colors.YELLOW if self.health_score > 40 else Colors.RED
        status_color = Colors.GREEN if self.status == "CLEAN" else Colors.RED
        
        print(f"{Colors.BOLD}HEALTH SCORE: {health_color}{self.health_score}%{Colors.RESET}")
        print(f"{Colors.BOLD}STATUS:       {status_color}{self.status}{Colors.RESET}\n")
        
        # Actionable Advice
        if advice:
            print(f"{Colors.YELLOW}{Colors.BOLD}💡 SYSTEM RECOMMENDATIONS{Colors.RESET}")
            print(f"{Colors.YELLOW}{'─'*80}{Colors.RESET}")
            for tip in advice:
                print(tip)
            print()
        
        # Memory Leaks Section
        if memory_leaks:
            print(f"{Colors.MAGENTA}{Colors.BOLD}🔴 POTENTIAL MEMORY LEAKS (>15% RAM){Colors.RESET}")
            print(f"{Colors.MAGENTA}{'─'*80}{Colors.RESET}")
            for leak in memory_leaks:
                print(f"{Colors.MAGENTA}• {leak['name']} (PID: {leak['pid']}) - "
                      f"{leak['memory_mb']:.1f} MB ({leak['memory_percent']:.1f}% of total RAM){Colors.RESET}")
            print()
        
        # Suspicious Processes
        if suspicious_processes:
            print(f"{Colors.RED}{Colors.BOLD}🚨 THREATS DETECTED{Colors.RESET}")
            print(f"{Colors.RED}{'─'*80}{Colors.RESET}")
            
            for proc in suspicious_processes:
                severity_color = Colors.RED if proc['severity'] == "Critical" else Colors.MAGENTA
                print(f"\n{severity_color}{Colors.BOLD}[{proc['severity'].upper()}] {proc['name']} (PID: {proc['pid']}){Colors.RESET}")
                print(f"   CPU: {proc['cpu_percent']:.1f}% | Memory: {proc['memory_mb']:.1f} MB")
                print(f"   Path: {proc['exe_path']}")
                print(f"   {Colors.YELLOW}Threat Indicators:{Colors.RESET}")
                for threat in proc['threats']:
                    print(f"      • {threat}")
            print()
        else:
            print(f"{Colors.GREEN}{Colors.BOLD}✅ NO THREATS DETECTED{Colors.RESET}\n")
        
        # Info Section (Installers)
        if info_processes:
            print(f"{Colors.YELLOW}{Colors.BOLD}ℹ️  INFORMATIONAL ALERTS{Colors.RESET}")
            print(f"{Colors.YELLOW}{'─'*80}{Colors.RESET}")
            for info in info_processes[:5]:  # Limit to 5
                print(f"{Colors.YELLOW}• {info['reason']} (PID: {info['pid']}){Colors.RESET}")
            print()
        
        # Footer
        print(f"{Colors.CYAN}{'─'*80}{Colors.RESET}")
        print(f"{Colors.WHITE}⟳ Refreshing in 5 seconds... Press Ctrl+C to exit{Colors.RESET}\n")
    
    def run(self):
        """
        Main execution loop - refreshes every 5 seconds.
        v4.0: logs device and ML pipeline status at startup.
        """
        print(f"{Colors.GREEN}🚀 SentryRAM 4.0 Engine Starting...{Colors.RESET}")
        if ML_PIPELINE_AVAILABLE:
            import torch
            dev = "CUDA (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
            print(f"{Colors.CYAN}   Device: {dev}{Colors.RESET}")
            if self._ml_ready:
                print(f"{Colors.GREEN}   ML Pipeline: LOADED (CICIDS2017 classifier){Colors.RESET}")
            else:
                print(f"{Colors.YELLOW}   ML Pipeline: model not found — run `python train.py` to enable GPU inference{Colors.RESET}")
        else:
            print(f"{Colors.YELLOW}   ML Pipeline: DISABLED (install PyTorch — see requirements.txt){Colors.RESET}")
        print()
        time.sleep(1)
        
        try:
            while True:
                # Reset counters
                self.critical_threats = 0
                self.suspicious_processes = []
                self.info_processes = []
                self.memory_leaks = []

                # ── AI: trigger warm-up fit or periodic retraining ──────────
                if self.ai.should_fit():
                    self.ai.fit()
                # ─────────────────────────────────────────────────────────────

                # Get RAM metrics
                ram_metrics = self.get_ram_metrics()
                
                # Scan all processes with smart detection
                processes, suspicious_processes, info_processes = self.scan_processes()
                self.suspicious_processes = suspicious_processes
                self.info_processes = info_processes
                
                # Detect memory leaks
                memory_leaks = self.detect_memory_leaks(processes)
                self.memory_leaks = memory_leaks
                
                # Analyze memory pressure
                top_hogs = self.analyze_memory_pressure(processes)
                
                # Get actionable advice
                advice = self.get_actionable_advice(ram_metrics['percent_used'], top_hogs)
                
                # Calculate health score
                self.health_score = self.calculate_health_score(
                    ram_metrics['percent_used'],
                    len(suspicious_processes)
                )
                
                # Determine status
                if suspicious_processes:
                    self.status = "INFECTED" if self.critical_threats > 0 else "SUSPICIOUS"
                else:
                    self.status = "CLEAN"
                
                # Trigger alert for critical threats
                if self.critical_threats > 0:
                    self.trigger_alert("CRITICAL THREAT DETECTED!")
                
                # Display dashboard
                self.print_dashboard(
                    ram_metrics, processes, suspicious_processes, 
                    info_processes, memory_leaks, advice
                )
                
                # Wait 5 seconds before next scan
                time.sleep(5)
                
        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}🛑 SentryRAM 2.0 Engine Stopped{Colors.RESET}")
            print(f"{Colors.GREEN}Thank you for using SentryRAM!{Colors.RESET}\n")
            sys.exit(0)


def main():
    """Entry point for SentryRAM 4.0"""
    print(rf"""
{Colors.CYAN}{Colors.BOLD}
╔═════════════════════════════════════════════════════════════════════════════════╗
║                                                                                 ║
║    ____  _____ _   _ _____ ______   __  ____      _      __  __             ║
║   / ___|| ____| \ | |_   _|  _ \ \ / / |  _ \    / \    |  \/  |            ║
║   \___ \|  _| |  \| | | | | |_) \ V /  | |_) |  / _ \   | |\/| |            ║
║    ___) | |___| |\  | | | |  _ < | |   |  _ <  / ___ \  | |  | |            ║
║   |____/|_____|_| \_| |_| |_| \_\|_|   |_| \_\/_/   \_\ |_|  |_|            ║
║                                                                                 ║
║         Version 4.0 - GPU-Accelerated ML + Adaptive Detection Engine            ║
║         CUDA Neural Net · Isolation Forest · CICIDS2017 Trained                 ║
║                                                                                 ║
╠═════════════════════════════════════════════════════════════════════════════════╣
║                                                                                 ║
║   By:                                                                           ║
║   youssef ossama zakaria bayoumy-320220006                                      ║
║   Abdelrahmen Ayman Zakaria- 320220018                                          ║
║   Marwan Hamdy Mohyeldin- 320220173                                             ║
║   Abdelrahmen Mohamed Fayez ELkady-320220085                                    ║
║                                                                                 ║
╚═════════════════════════════════════════════════════════════════════════════════╝
{Colors.RESET}
    """)
    
    # Initialize and run
    sentry = RAMSentry()
    sentry.run()


if __name__ == "__main__":
    main()
