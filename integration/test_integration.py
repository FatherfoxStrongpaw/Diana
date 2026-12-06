
#!/usr/bin/env python3
"""Test script for Cognitive Integration System"""

import sys
import os

# Add the project root to path to enable imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from integration.cognitive_integration import CognitiveIntegrationSystem

if __name__ == '__main__':
    print('Initializing Cognitive Integration System...')
    cis = CognitiveIntegrationSystem()

    print('Running example usage...')
    cis.example_usage()

    print('\\nTest completed successfully.')
