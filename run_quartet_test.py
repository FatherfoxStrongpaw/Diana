
import sys
import os

# Add project subdirectories to path
_project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_project_root, 'memory_system'))
sys.path.insert(0, os.path.join(_project_root, 'core', 'xlstm'))
sys.path.insert(0, os.path.join(_project_root, 'reasoning_engine', 'bayesian'))
sys.path.insert(0, os.path.join(_project_root, 'reasoning_engine', 'fuzzy_logic'))
sys.path.insert(0, os.path.join(_project_root, 'reasoning_engine', 'monte_carlo'))
import torch

print("1. xLSTM...")
try:
    from xlstm_core import sLSTMBlock
    m = sLSTMBlock(n_embd=128)
    print("   OK")
except Exception as e:
    print(f"   FAIL: {e}")

print("2. Bayesian...")
try:
    from bayesian_module import BayesianReasoningModule
    b = BayesianReasoningModule()
    print("   OK")
except Exception as e:
    print(f"   FAIL: {e}")

print("3. Fuzzy...")
try:
    from fuzzy_logic_system import FuzzyLogicSystem
    f = FuzzyLogicSystem()
    print("   OK")
except Exception as e:
    print(f"   FAIL: {e}")

print("4. Monte Carlo...")
try:
    from monte_carlo_module import MonteCarloSimulator
    mc = MonteCarloSimulator()
    print("   OK")
except Exception as e:
    print(f"   FAIL: {e}")
