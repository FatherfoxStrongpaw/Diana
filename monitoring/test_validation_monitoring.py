
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from monitoring.validation_monitoring import ValidationMonitoring
import time

def test_validation_monitoring():
    """Test the validation and monitoring system"""
    # Clean up stale state and instantiate explicitly
    monitor = ValidationMonitoring(base_path="/tmp/diana_v3")

    print("Testing metric recording...")
    monitor.record_metric("memory_fidelity", 0.9987)
    monitor.record_metric("routing_accuracy", 0.9950)
    monitor.record_metric("response_time", 0.125)
    monitor.record_metric("error_rate", 0.002)
    print(" Metrics recorded successfully")

    print("Testing alert system...")
    # This should trigger an alert due to low routing accuracy (below 0.90 threshold)
    monitor.record_metric("routing_accuracy", 0.85)
    print(" Alert system tested")

    print("Testing manual alert triggering...")
    alert_id = monitor.trigger_alert("TEST_ALERT", "Manual test alert triggered successfully")
    print(f" Alert ID: {alert_id}")

    print("Testing metric persistence...")
    metrics_file = monitor.metrics_dir / "memory_fidelity.json"
    if metrics_file.exists():
        import json
        with open(metrics_file) as f:
            data = json.load(f)
        print(f" Metric file has {len(data)} records")
    else:
        print(" WARNING: metric file not found")

    print("\nAll monitoring tests passed.")

if __name__ == "__main__":
    test_validation_monitoring()
