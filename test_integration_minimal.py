#!/usr/bin/env python3
"""Minimal test script for Cognitive Integration System"""

import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the CognitiveIntegrationSystem
from integration.cognitive_integration import CognitiveIntegrationSystem

# Create an instance of the integration system
print("Creating Cognitive Integration System...")
cis = CognitiveIntegrationSystem()

# Print basic system status
status = cis.get_system_status()
print(f"System initialized with {status['memory_system']} memory")
print(f"Available modules: {', '.join(status['reasoning_modules'])}")

# Execute a simple task to test integration
print("\nExecuting simple Bayesian task...")
result = cis.execute_reasoning_task(
    module='bayesian',
    task='inference',
    input_data={'data': [1, 1, 0, 1]},
    params={'prior_alpha': 1, 'prior_beta': 1}
)

if result['success']:
    print(f"Task completed successfully")
    print(f"Memory key: {result['memory_key']}")
else:
    print(f"Task failed: {result['error']}")

print("\nTest completed.")
