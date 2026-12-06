#!/usr/bin/env python3
"""Test script for Cognitive Integration System"""

import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the CognitiveIntegrationSystem
from integration.cognitive_integration import CognitiveIntegrationSystem

def main():
    """Main function to test the integration system"""
    print("Starting Cognitive Integration System test...")

    # Create an instance of the integration system
    cis = CognitiveIntegrationSystem()

    # Run example usage
    cis.example_usage()

    print("\nIntegration test completed.")

if __name__ == "__main__":
    main()
