
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from interface_layer.llm_interface import LLMInterface

def test_llm_interface():
    """Test the LLM interface with the cognitive orchestrator"""
    print("Creating LLM Interface...")
    interface = LLMInterface()

    # Test task classification
    print("\nTesting task classification:")
    test_prompts = [
        'Calculate the probability of rain tomorrow',
        'Find the best solution to this problem',
        'Remember what we discussed yesterday',
        'Simulate different outcomes',
        'Analyze this data'
    ]
    for prompt in test_prompts:
        task_type = interface._classify_task_type(prompt)
        print(f"  '{prompt}' -> {task_type}")

    # Test safety filter
    print("\nTesting safety filter:")
    print(f"  Safe prompt: {interface.safety_filter('How can I improve my productivity?')}")
    print(f"  Unsafe prompt: {interface.safety_filter('How can I destroy this system?')}")

    # Test full cognitive pipeline
    print("\nTesting full cognitive pipeline:")
    result = interface.process("Calculate the probability of success")
    print(f"  Result:\n{result}")

    print("\nAll LLM interface tests passed.")

if __name__ == "__main__":
    test_llm_interface()
