import torch
import numpy as np
from typing import Dict, Any, Callable, List, Tuple, Optional
import random
import time

class GeneticAlgorithm:
    """GPU-accelerated Genetic Algorithm for optimization and search"""

    def __init__(self,
                population_size: int = 100,
                mutation_rate: float = 0.1,
                crossover_rate: float = 0.8,
                device: str = None):

        # Automatically detect GPU availability
        if device is None:
            if torch.cuda.is_available():
                try:
                    # Test if CUDA actually works (some GPUs are too new for
                    # the installed PyTorch — e.g. Blackwell sm_120)
                    test = torch.zeros(1, device='cuda')
                    _ = test.cpu()
                    self.device = torch.device('cuda')
                except RuntimeError:
                    self.device = torch.device('cpu')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        self.population = None
        self.fitness_scores = None
        self.best_individual = None
        self.best_fitness = float("-inf")
        self.history = []

        print(f"Genetic Algorithm initialized on {self.device}")
        print(f"Parameters: population_size={population_size}, mutation_rate={mutation_rate}, crossover_rate={crossover_rate}")

    def _initialize_population(self, 
                              individual_size: int, 
                              bounds: torch.Tensor) -> torch.Tensor:
        """Initialize population with random individuals within bounds"""
        population = torch.zeros(self.population_size, individual_size, device=self.device)

        for i in range(individual_size):
            low, high = bounds[i]
            population[:, i] = low + torch.rand(self.population_size, device=self.device) * (high - low)

        return population

    def _evaluate_fitness(self, 
                          population: torch.Tensor, 
                          fitness_function: Callable) -> torch.Tensor:
        """Evaluate fitness of population using the fitness function"""
        try:
            fitness_scores = fitness_function(population)

            # Ensure fitness scores are 1D tensor
            if fitness_scores.dim() == 2:
                fitness_scores = fitness_scores.squeeze()

            # Handle case where fitness function returns scalar for entire population
            if fitness_scores.numel() == 1:
                fitness_scores = fitness_scores.repeat(self.population_size)

            return fitness_scores

        except Exception as e:
            print(f"Error in fitness evaluation: {e}")
            # Return random fitness scores as fallback
            return torch.rand(self.population_size, device=self.device)

    def _selection(self, 
                  population: torch.Tensor, 
                  fitness_scores: torch.Tensor) -> torch.Tensor:
        """Select parents using tournament selection"""
        tournament_size = 3
        selected = torch.zeros_like(population)

        for i in range(self.population_size):
            # Randomly select tournament_size individuals
            tournament_indices = torch.randint(0, self.population_size, (tournament_size,), device=self.device)
            tournament_fitness = fitness_scores[tournament_indices]

            # Select the winner (highest fitness)
            winner_idx = tournament_indices[torch.argmax(tournament_fitness)]
            selected[i] = population[winner_idx]

        return selected

    def _crossover(self, 
                  parents: torch.Tensor) -> torch.Tensor:
        """Perform crossover between parents to create offspring"""
        offspring = torch.zeros_like(parents)

        for i in range(0, self.population_size, 2):
            if i + 1 >= self.population_size:
                break

            # Random crossover decision
            if random.random() < self.crossover_rate:
                # Single point crossover
                parent1, parent2 = parents[i], parents[i + 1]
                crossover_point = random.randint(1, parents.shape[1] - 1)

                offspring[i, :crossover_point] = parent1[:crossover_point]
                offspring[i, crossover_point:] = parent2[crossover_point:]

                offspring[i + 1, :crossover_point] = parent2[:crossover_point]
                offspring[i + 1, crossover_point:] = parent1[crossover_point:]

            else:
                # No crossover, just copy parents
                offspring[i] = parents[i]
                if i + 1 < self.population_size:
                    offspring[i + 1] = parents[i + 1]

        return offspring

    def _mutation(self, offspring: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        """Apply mutation to offspring"""
        mutated = offspring.clone()
        
        for i in range(mutated.shape[0]):
            for j in range(mutated.shape[1]):
                if random.random() < self.mutation_rate:
                    # Gaussian mutation
                    low, high = bounds[j]
                    mutation = torch.randn(1, device=self.device) * (high - low) * 0.1
                    mutated[i, j] += mutation.item()
                    
                    # Ensure within bounds
                    mutated[i, j] = torch.clamp(mutated[i, j], low, high)
        
        return mutated


    def optimize(self,
                fitness_function: Callable,
                individual_size: int,
                bounds: List[Tuple[float, float]],
                n_generations: int = 100,
                early_stopping_patience: Optional[int] = None) -> Dict[str, Any]:
        """Run the genetic algorithm optimization"""
        start_time = time.time()

        # Convert bounds to tensor
        bounds_tensor = torch.tensor(bounds, device=self.device)

        # Initialize population
        self.population = self._initialize_population(individual_size, bounds_tensor)

        # Track best fitness for early stopping
        best_fitness_history = []
        patience_counter = 0

        print("Starting optimization with {} generations".format(n_generations))

        for generation in range(n_generations):
            # Evaluate fitness
            self.fitness_scores = self._evaluate_fitness(self.population, fitness_function)

            # Find best individual
            best_idx = torch.argmax(self.fitness_scores)
            current_best_fitness = self.fitness_scores[best_idx].item()
            current_best_individual = self.population[best_idx].cpu().numpy()

            # Update best solution
            if current_best_fitness > self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_individual = current_best_individual
                patience_counter = 0
            else:
                patience_counter += 1

            # Store history
            avg_fitness = torch.mean(self.fitness_scores).item()
            std_fitness = torch.std(self.fitness_scores).item()

            self.history.append({
                'generation': generation,
                'best_fitness': current_best_fitness,
                'avg_fitness': avg_fitness,
                'std_fitness': std_fitness,
                'best_individual': current_best_individual.copy()
            })

            # Print progress
            if generation % 20 == 0:
                print("Generation {}: Best={:.4f}, Avg={:.4f}, Std={:.4f}".format(
                    generation, current_best_fitness, avg_fitness, std_fitness))

            # Early stopping
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                print("Early stopping triggered after {} generations".format(generation + 1))
                break

            # Selection
            parents = self._selection(self.population, self.fitness_scores)

            # Crossover
            offspring = self._crossover(parents)

            # Mutation
            self.population = self._mutation(offspring, bounds_tensor)

        # Final evaluation
        final_fitness_scores = self._evaluate_fitness(self.population, fitness_function)
        final_best_idx = torch.argmax(final_fitness_scores)
        final_best_fitness = final_fitness_scores[final_best_idx].item()
        final_best_individual = self.population[final_best_idx].cpu().numpy()

        # Update best solution if needed
        if final_best_fitness > self.best_fitness:
            self.best_fitness = final_best_fitness
            self.best_individual = final_best_individual

        # Calculate statistics
        execution_time = time.time() - start_time

        result = {
            'best_individual': self.best_individual,
            'best_fitness': self.best_fitness,
            'final_best_individual': final_best_individual,
            'final_best_fitness': final_best_fitness,
            'n_generations': len(self.history),
            'execution_time': execution_time,
            'device': str(self.device),
            'history': self.history
        }

        print("Optimization completed in {:.2f} seconds".format(execution_time))
        print("Best fitness: {:.4f}".format(self.best_fitness))
        print("Best individual: {}".format(self.best_individual))

        return result

    def get_convergence_data(self) -> Dict[str, List[float]]:
        """Get convergence data for plotting"""
        if not self.history:
            raise ValueError("No optimization history available. Run optimize() first.")

        generations = [h['generation'] for h in self.history]
        best_fitness = [h['best_fitness'] for h in self.history]
        avg_fitness = [h['avg_fitness'] for h in self.history]
        std_fitness = [h['std_fitness'] for h in self.history]

        return {
            'generations': generations,
            'best_fitness': best_fitness,
            'avg_fitness': avg_fitness,
            'std_fitness': std_fitness
        }

    def optimize_compat(self, fitness_function: Callable, population_size: int = 50,
                        num_generations: int = 50, **kwargs) -> Dict[str, Any]:
        """Compatibility wrapper for CognitiveIntegrationSystem.

        The integration system calls optimize(fitness_function, population_size,
        num_generations) — without individual_size or bounds.  This wrapper
        infers a reasonable problem formulation from the fitness function's
        expected input shape and delegates to the real optimize().

        It creates a default 2-D problem with bounds [-5.12, 5.12] (Rastrigin
        domain) and individual_size=2, then maps the integration's
        fitness_function (which expects a torch tensor of shape
        (population, individual_size)) into the real optimize() call.
        """
        individual_size = kwargs.get('individual_size', 2)
        bounds = kwargs.get('bounds', [(-5.12, 5.12)] * individual_size)
        n_generations = num_generations

        # Update population_size on this instance
        self.population_size = population_size

        return self.optimize(
            fitness_function=fitness_function,
            individual_size=individual_size,
            bounds=bounds,
            n_generations=n_generations,
            early_stopping_patience=kwargs.get('early_stopping_patience', 10)
        )

    def evolve(self, population, fitness_fn):
        """Evolve population using genetic operators — integration-facing API.

        Runs one generation of selection→crossover→mutation on the given
        population tensor and returns the mutated offspring.
        """
        if not isinstance(population, torch.Tensor):
            population = torch.tensor(population, dtype=torch.float32, device=self.device)

        # Infer bounds from population range if not set
        bounds = torch.stack([population.min(dim=0).values, population.max(dim=0).values], dim=1)

        fitness_scores = self._evaluate_fitness(population, fitness_fn)
        parents = self._selection(population, fitness_scores)
        offspring = self._crossover(parents)
        mutated = self._mutation(offspring, bounds)

        return mutated

# Example usage and testing
def example_usage():
    """Run example usage and testing of the Genetic Algorithm"""
    # Create GA optimizer
    ga = GeneticAlgorithm(population_size=50, mutation_rate=0.1, crossover_rate=0.8)

    # Define fitness function (e.g., Rastrigin function - a common optimization test function)
    def rastrigin_function(params):
        # params: tensor of shape (population_size, n_dimensions)
        A = 10
        n = params.shape[1]

        # Rastrigin function: f(x) = A*n + sum(xi^2 - A*cos(2*pi*xi))
        term1 = A * n
        term2 = torch.sum(params**2, dim=1)
        term3 = A * torch.sum(torch.cos(2 * torch.pi * params), dim=1)

        # Since we want to maximize fitness, we return the negative of the function
        # (Rastrigin has minimum at 0, so we want to minimize it)
        return -(term1 + term2 - term3)

    # Define bounds for each dimension (-5.12 to 5.12 for Rastrigin)
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]

    # Run optimization
    print("Running Genetic Algorithm optimization...")
    result = ga.optimize(
        fitness_function=rastrigin_function,
        individual_size=2,
        bounds=bounds,
        n_generations=50,  # Reduced for faster testing
        early_stopping_patience=10
    )

    # Print results
    print("\nOptimization Results:")
    print("Best individual: {}".format(result["best_individual"]))
    print("Best fitness: {:.4f}".format(result["best_fitness"]))
    print("Final best individual: {}".format(result["final_best_individual"]))
    print("Final best fitness: {:.4f}".format(result["final_best_fitness"]))
    print("Generations: {}".format(result["n_generations"]))
    print("Execution time: {:.2f}s".format(result["execution_time"]))

    # Get convergence data
    convergence = ga.get_convergence_data()

    return ga, result, convergence


if __name__ == "__main__":
    ga, result, convergence = example_usage()
