
"""Monte Carlo System for Diana_v3 with comprehensive simulation capabilities"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Callable
import time
from datetime import datetime

@dataclass
class SimulationResult:
    """Result of a Monte Carlo simulation"""
    name: str
    description: str
    statistics: Dict[str, float]
    confidence_intervals: Dict[str, Tuple[float, float]]
    samples: np.ndarray
    execution_time: float
    timestamp: str
    parameters: Dict[str, Any]

    def __str__(self) -> str:
        """String representation of the simulation result"""
        return (f"SimulationResult(name='{self.name}', mean={self.statistics['mean']:.4f}, " +
                f"ci_95=({self.confidence_intervals['95%'][0]:.4f}, {self.confidence_intervals['95%'][1]:.4f}), " +
                f"time={self.execution_time:.4f}s)")


class MonteCarloSystem:
    """A comprehensive Monte Carlo simulation system for probabilistic modeling"""

    def __init__(self):
        self.name = "Monte Carlo System"
        self.description = "Performs advanced probabilistic modeling using Monte Carlo methods"
        self.simulations_run = 0

    def estimate_pi(self, n_samples: int = 10000) -> SimulationResult:
        """Estimate  using Monte Carlo method"""
        start_time = time.time()

        # Generate random points in unit square
        x = np.random.uniform(-1, 1, n_samples)
        y = np.random.uniform(-1, 1, n_samples)

        # Count points inside unit circle
        inside = x**2 + y**2 <= 1
        pi_estimate = 4 * np.sum(inside) / n_samples

        # Calculate statistics
        mean = pi_estimate
        std = np.std(4 * inside)  # Standard deviation of the estimator

        # 95% confidence interval (z = 1.96 for 95%)
        margin = 1.96 * std / np.sqrt(n_samples)
        ci_95 = (mean - margin, mean + margin)

        execution_time = time.time() - start_time

        result = SimulationResult(
            name="Pi Estimation",
            description="Monte Carlo estimation of ",
            statistics={
                "mean": float(mean),
                "std": float(std),
                "variance": float(std**2)
            },
            confidence_intervals={
                "95%": ci_95
            },
            samples=np.array([pi_estimate]),
            execution_time=execution_time,
            timestamp=datetime.now().isoformat(),
            parameters={
                "n_samples": n_samples,
                "method": "unit_circle"
            }
        )

        return result

    def simulate_normal_distribution(self, n_samples: int = 10000,
                                     dist_mean: float = 0.0,
                                     dist_std: float = 1.0) -> SimulationResult:
        """Simulate a normal distribution (default: standard normal N(0,1)).

        dist_mean/dist_std (2026-11-25): optional distribution parameters so
        the corpus can cover N(mu, sigma) shapes, not just the standard
        normal. Defaults preserve the original behaviour exactly."""
        start_time = time.time()

        # Generate samples from the normal distribution
        samples = np.random.normal(dist_mean, dist_std, n_samples)

        # Calculate statistics
        mean = np.mean(samples)
        std = np.std(samples)

        # 95% confidence interval for mean
        margin = 1.96 * std / np.sqrt(n_samples)
        ci_95 = (mean - margin, mean + margin)

        execution_time = time.time() - start_time

        result = SimulationResult(
            name="Normal Distribution Simulation",
            description="Simulation of standard normal distribution N(0,1)",
            statistics={
                "mean": float(mean),
                "std": float(std),
                "variance": float(std**2),
                "skewness": float(0.0),  # Placeholder
                "kurtosis": float(0.0)    # Placeholder
            },
            confidence_intervals={
                "95%": ci_95
            },
            samples=samples,
            execution_time=execution_time,
            timestamp=datetime.now().isoformat(),
            parameters={
                "n_samples": n_samples,
                "distribution": "normal",
                "mean": 0,
                "std": 1
            }
        )

        return result

    def value_at_risk(self, returns: np.ndarray, confidence: float = 0.95) -> SimulationResult:
        """Calculate Value at Risk using Monte Carlo simulation"""
        start_time = time.time()

        # Sort returns
        sorted_returns = np.sort(returns)

        # Calculate VaR at specified confidence level
        var_index = int((1 - confidence) * len(sorted_returns))
        var = sorted_returns[var_index] if var_index < len(sorted_returns) else sorted_returns[-1]

        # Expected Shortfall (CVaR)
        cvar = np.mean(sorted_returns[:var_index]) if var_index > 0 else sorted_returns[0]

        execution_time = time.time() - start_time

        result = SimulationResult(
            name="Value at Risk Calculation",
            description=f"Monte Carlo VaR at {confidence*100:.1f}% confidence level",
            statistics={
                "var": float(var),
                "cvar": float(cvar),
                "confidence": confidence
            },
            confidence_intervals={},
            samples=returns,
            execution_time=execution_time,
            timestamp=datetime.now().isoformat(),
            parameters={
                "n_samples": len(returns),
                "confidence": confidence,
                "method": "historical_simulation"
            }
        )

        return result

    def numerical_integration(self, func: Callable[[float], float], 
                             a: float, b: float, n_samples: int = 10000) -> SimulationResult:
        """Perform numerical integration using Monte Carlo method"""
        start_time = time.time()

        # Generate random points in [a,b]
        x = np.random.uniform(a, b, n_samples)

        # Evaluate function at random points
        y = np.array([func(xi) for xi in x])

        # Monte Carlo integration: (b-a) * mean(f(x))
        integral_estimate = (b - a) * np.mean(y)

        # Calculate statistics
        mean = integral_estimate
        std = (b - a) * np.std(y) / np.sqrt(n_samples)

        # 95% confidence interval
        margin = 1.96 * std
        ci_95 = (mean - margin, mean + margin)

        execution_time = time.time() - start_time

        result = SimulationResult(
            name="Numerical Integration",
            description=f"Monte Carlo integration of function from {a} to {b}",
            statistics={
                "integral": float(mean),
                "std_error": float(std),
                "variance": float(std**2)
            },
            confidence_intervals={
                "95%": ci_95
            },
            samples=np.array([mean]),
            execution_time=execution_time,
            timestamp=datetime.now().isoformat(),
            parameters={
                "n_samples": n_samples,
                "interval": (a, b),
                "method": "monte_carlo"
            }
        )

        return result
