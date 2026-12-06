
"""
Validation & Monitoring System for Diana 3.0
Provides comprehensive metrics tracking and system validation
"""
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# matplotlib is only needed for visualization, not core monitoring.
# Make it a lazy import so the module works without it installed.
try:
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:
    plt = None
    _MPL_AVAILABLE = False

import numpy as np

class ValidationMonitoring:
    def __init__(self, base_path: str = "/tmp/diana_v3"):
        """Initialize monitoring system with base path"""
        self.base_path = Path(base_path)
        self.metrics_dir = self.base_path / "monitoring" / "metrics"
        self.reports_dir = self.base_path / "monitoring" / "reports"
        self.config_path = self.base_path / "monitoring" / "config.json"

        # Create directories
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Initialize metrics database
        self.metrics_db = {
            "memory_fidelity": [],
            "routing_accuracy": [],
            "response_time": [],
            "system_uptime": 0,
            "task_throughput": [],
            "error_rate": [],
            "component_health": {}
        }

        # Load or create config
        self._load_config()

    def _load_config(self):
        """Load monitoring configuration"""
        default_config = {
            "sampling_interval": 1.0,
            "alert_thresholds": {
                "memory_fidelity": 0.95,
                "routing_accuracy": 0.90,
                "error_rate": 0.05
            },
            "retention_days": 30,
            "enable_visualization": True
        }

        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                config = json.load(f)
                # Merge with defaults
                for k, v in default_config.items():
                    if k not in config:
                        config[k] = v
                self.config = config
        else:
            self.config = default_config
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)

    def record_metric(self, metric_name: str, value: float, timestamp: Optional[float] = None):
        """Record a metric value with timestamp"""
        if timestamp is None:
            timestamp = time.time()

        metric_record = {
            "timestamp": timestamp,
            "value": value,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }

        if metric_name in self.metrics_db:
            self.metrics_db[metric_name].append(metric_record)
        else:
            self.metrics_db[metric_name] = [metric_record]

        # Save to file
        self._save_metric_file(metric_name)

        # Check for alerts
        self._check_alerts(metric_name, value)

    def _save_metric_file(self, metric_name: str):
        """Save metric data to file"""
        file_path = self.metrics_dir / f"{metric_name}.json"
        with open(file_path, 'w') as f:
            json.dump(self.metrics_db[metric_name], f, indent=2)

    def _check_alerts(self, metric_name: str, value: float):
        """Check if metric value triggers an alert"""
        if metric_name in self.config["alert_thresholds"]:
            threshold = self.config["alert_thresholds"][metric_name]

            # Different logic for different metrics
            if metric_name in ["memory_fidelity", "routing_accuracy"]:
                if value < threshold:
                    self.trigger_alert(
                        f"LOW_PERFORMANCE", 
                        f"{metric_name} below threshold: {value:.4f} < {threshold:.4f}"
                    )
            elif metric_name == "error_rate":
                if value > threshold:
                    self.trigger_alert(
                        f"HIGH_ERROR_RATE", 
                        f"{metric_name} above threshold: {value:.4f} > {threshold:.4f}"
                    )

    def trigger_alert(self, alert_type: str, message: str):
        """Trigger an alert with type and message"""
        alert = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "type": alert_type,
            "message": message,
            "acknowledged": False
        }

        # Save alert
        alerts_file = self.base_path / "monitoring" / "alerts.json"
        if alerts_file.exists():
            with open(alerts_file, 'r') as f:
                alerts = json.load(f)
        else:
            alerts = []

        alerts.append(alert)
        with open(alerts_file, 'w') as f:
            json.dump(alerts, f, indent=2)

        # Print alert (in real system, this might send notifications)
        print(f" ALERT [{alert_type}]: {message}")

        return alert["id"]

# Module-level instantiation removed — was causing import-time crashes
# when /tmp/diana_v3/monitoring/ didn't exist. Instantiate explicitly in tests.
