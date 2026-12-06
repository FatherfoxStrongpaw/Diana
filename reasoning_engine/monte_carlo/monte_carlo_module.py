import torch
import numpy as np
from typing import Dict, Any, Callable, Optional
import time

class MonteCarloSimulator:
    """GPU-accelerated Monte Carlo simulation engine for cognitive reasoning"""

    def __init__(self, device: str = None):
        # Automatically detect GPU availability
        if device is None:
            if torch.cuda.is_available():
                try:
                    # Test if CUDA actually works (Blackwell sm_120 etc.)
                    test = torch.zeros(1, device='cuda')
                    _ = test.cpu()
                    self.device = torch.device('cuda')
                except RuntimeError:
                    self.device = torch.device('cpu')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        self.results = None
        self.statistics = {}

        print(f"Monte Carlo Simulator initialized on {self.device}")

    def simulate(self,
                objective_function: Callable,
                param_distributions: Dict[str, Any],
                n_samples: int = 10000,
                random_seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Run Monte Carlo simulation with GPU acceleration"""
        if random_seed:
            torch.manual_seed(random_seed)
            np.random.seed(random_seed)

        start_time = time.time()

        # Generate samples on GPU if available
        samples = {}
        for param_name, dist_config in param_distributions.items():
            dist_type = dist_config["type"]
            params = dist_config["params"]

            if dist_type == "normal":
                mean, std = params["mean"], params["std"]
                samples[param_name] = torch.normal(
                    mean=mean, 
                    std=std, 
                    size=(n_samples, 1),
                    device=self.device
                )

            elif dist_type == "uniform":
                low, high = params["low"], params["high"]
                samples[param_name] = torch.rand(
                    n_samples, 1, 
                    device=self.device
                ) * (high - low) + low

            elif dist_type == "lognormal":
                mean, std = params["mean"], params["std"]
                normal_samples = torch.normal(
                    mean=mean, 
                    std=std, 
                    size=(n_samples, 1),
                    device=self.device
                )
                samples[param_name] = torch.exp(normal_samples)

            elif dist_type == "beta":
                alpha, beta = params["alpha"], params["beta"]
                # Approximate beta distribution using gamma
                gamma1 = torch.distributions.Gamma(alpha, 1.0).sample((n_samples, 1)).to(self.device)
                gamma2 = torch.distributions.Gamma(beta, 1.0).sample((n_samples, 1)).to(self.device)
                samples[param_name] = gamma1 / (gamma1 + gamma2)

        # Apply objective function to samples
        try:
            # Stack samples for batch processing
            param_tensor = torch.cat([samples[p] for p in param_distributions.keys()], dim=1)

            # Apply objective function
            if hasattr(objective_function, '__call__'):
                results = objective_function(param_tensor)
            else:
                raise ValueError("Objective function must be callable")

            # Ensure results are on the correct device
            if results.device != self.device:
                results = results.to(self.device)

        except Exception as e:
            print(f"Error in objective function: {e}")
            # Fallback to CPU for complex functions
            self.device = torch.device('cpu')
            print(f"Switching to CPU execution")
            return self.simulate(objective_function, param_distributions, n_samples, random_seed)

        # Calculate statistics
        mean_result = torch.mean(results)
        std_result = torch.std(results)
        quantiles = torch.quantile(results, torch.tensor([0.025, 0.5, 0.975], device=self.device))

        # Store results
        self.results = results.cpu().numpy() if self.device.type == 'cuda' else results.numpy()
        self.statistics = {
            'mean': mean_result.item(),
            'std': std_result.item(),
            'median': quantiles[1].item(),
            'lower_95': quantiles[0].item(),
            'upper_95': quantiles[2].item(),
            'n_samples': n_samples,
            'device': str(self.device),
            'execution_time': time.time() - start_time
        }

        return {
            'samples': samples,
            'results': results,
            'statistics': self.statistics
        }

    def get_confidence_interval(self, alpha: float = 0.05) -> tuple:
        """Get confidence interval from simulation results"""
        if self.results is None:
            raise ValueError("No simulation results available. Run simulate() first.")

        q = alpha / 2
        lower = np.quantile(self.results, q)
        upper = np.quantile(self.results, 1 - q)

        return (lower, upper)

    def get_probability(self, condition: Callable) -> float:
        """Calculate probability of a condition being true"""
        if self.results is None:
            raise ValueError("No simulation results available. Run simulate() first.")

        condition_results = condition(self.results)
        return np.mean(condition_results)

    def optimize(self,
                objective_function: Callable,
                param_distributions: Dict[str, Any],
                n_iterations: int = 1000,
                learning_rate: float = 0.1) -> Dict[str, Any]:
        """Perform Monte Carlo optimization using stochastic gradient descent"""
        start_time = time.time()

        # Initialize parameters
        params = {}
        for param_name, dist_config in param_distributions.items():
            if dist_config["type"] == "normal":
                params[param_name] = torch.tensor(
                    [dist_config["params"]["mean"]], 
                    requires_grad=True,
                    device=self.device
                )
            else:
                # For non-normal distributions, use the mean
                params[param_name] = torch.tensor([0.5], requires_grad=True, device=self.device)

        optimizer = torch.optim.Adam(list(params.values()), lr=learning_rate)
        losses = []

        for i in range(n_iterations):
            optimizer.zero_grad()

            # Sample around current parameters
            samples = {}
            for param_name, param_value in params.items():
                # Use current parameter as mean
                samples[param_name] = torch.normal(
                    mean=param_value.item(),
                    std=0.1,  # Fixed std for optimization
                    size=(100, 1),
                    device=self.device
                )

            # Stack samples
            param_tensor = torch.cat([samples[p] for p in param_distributions.keys()], dim=1)

            # Calculate objective
            try:
                results = objective_function(param_tensor)
                loss = -torch.mean(results)  # Maximize objective
            except Exception as e:
                print(f"Error in optimization objective: {e}")
                loss = torch.tensor(0.0, requires_grad=True, device=self.device)

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if i % 200 == 0:
                print(f"Optimization Step {i}, Loss: {-loss.item():.4f}")

        # Get optimized parameter values
        optimized_params = {k: v.item() for k, v in params.items()}

        self.statistics.update({
            'optimized_params': optimized_params,
            'optimal_value': -losses[-1],
            'optimization_time': time.time() - start_time,
            'n_optimization_steps': n_iterations
        })

        return {
            'optimized_params': optimized_params,
            'optimal_value': -losses[-1],
            'losses': losses,
            'statistics': self.statistics
        }

# Example usage and testing
def example_usage():
    """Run example usage and testing of the Monte Carlo simulator"""
    # Create simulator
    simulator = MonteCarloSimulator()

    # Define objective function (e.g., portfolio return)
    def portfolio_return(params):
        # params: [weight_stock, weight_bond, volatility]
        weights = torch.softmax(params[:, :2], dim=1)  # Ensure weights sum to 1
        volatility = params[:, 2:3]

        # Expected returns
        expected_return = weights[:, 0:1] * 0.08 + weights[:, 1:2] * 0.03

        # Risk-adjusted return
        risk_adjusted = expected_return - 0.5 * volatility * weights[:, 0:1]**2

        return risk_adjusted

    # Define parameter distributions
    param_distributions = {
        'weight_stock': {
            'type': 'uniform',
            'params': {'low': 0.0, 'high': 1.0}
        },
        'weight_bond': {
            'type': 'uniform',
            'params': {'low': 0.0, 'high': 1.0}
        },
        'volatility': {
            'type': 'normal',
            'params': {'mean': 0.2, 'std': 0.05}
        }
    }

    # Run simulation
    print("Running Monte Carlo simulation...")
    results = simulator.simulate(
        objective_function=portfolio_return,
        param_distributions=param_distributions,
        n_samples=5000
    )

    print(f"Simulation completed in {results['statistics']['execution_time']:.2f} seconds")
    print(f"Mean risk-adjusted return: {results['statistics']['mean']:.4f}")
    print(f"95% Confidence Interval: ({results['statistics']['lower_95']:.4f}, {results['statistics']['upper_95']:.4f})")

    # Run optimization
    print("\nRunning Monte Carlo optimization...")
    optimization_results = simulator.optimize(
        objective_function=portfolio_return,
        param_distributions=param_distributions,
        n_iterations=500
    )

    print(f"Optimization completed")
    print(f"Optimal parameters: {optimization_results['optimized_params']}")
    print(f"Optimal value: {optimization_results['optimal_value']:.4f}")

    return simulator, results, optimization_results

if __name__ == "__main__":
    simulator, results, optimization_results = example_usage()
