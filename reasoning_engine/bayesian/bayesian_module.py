import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np
from typing import Dict, Any, Optional, List
import time

class BayesianReasoningModule:
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.model = None
        self.guide = None
        self.svi = None
        self.trained = False
        self.last_losses: List[float] = []

    def define_model(self, data: torch.Tensor, features: int = 128):
        """Define probabilistic model for cognitive reasoning"""
        def model(data):
            # Prior distributions for cognitive parameters
            alpha = pyro.sample("alpha", dist.Normal(torch.zeros(features), torch.ones(features)).to_event(1))

            # Global precision parameter
            precision = pyro.sample("precision", dist.Gamma(torch.ones(1), torch.ones(1)))

            # Likelihood - simplified without nested plates
            with pyro.plate("data_plate", data.size(0)):
                # Each data point is a multivariate normal observation
                pyro.sample("obs", dist.Normal(alpha, 1.0 / precision.squeeze()).to_event(1), obs=data)

        return model

    def define_guide(self, data: torch.Tensor, features: int = 128):
        """Define variational guide (approximate posterior)"""
        def guide(data):
            # Variational parameters for alpha
            alpha_loc = pyro.param("alpha_loc", torch.randn(features))
            alpha_scale = pyro.param("alpha_scale", torch.ones(features), constraint=dist.constraints.positive)

            # Variational parameters for precision
            precision_conc = pyro.param("precision_conc", torch.ones(1), constraint=dist.constraints.positive)
            precision_rate = pyro.param("precision_rate", torch.ones(1), constraint=dist.constraints.positive)

            # Sample from variational distribution
            pyro.sample("alpha", dist.Normal(alpha_loc, alpha_scale).to_event(1))
            pyro.sample("precision", dist.Gamma(precision_conc, precision_rate))

        return guide

    def train(self, data: np.ndarray, num_steps: int = 1000, learning_rate: float = 0.01):
        """Train the Bayesian model using Stochastic Variational Inference"""
        # Convert data to tensor
        data_tensor = torch.tensor(data, dtype=torch.float32)
        features = data_tensor.shape[1]

        # Clear any previous pyro parameters so SVI starts fresh
        pyro.clear_param_store()

        # Define model and guide
        self.model = self.define_model(data_tensor, features)
        self.guide = self.define_guide(data_tensor, features)

        # Setup optimizer and SVI
        optimizer = Adam({"lr": learning_rate})
        self.svi = SVI(self.model, self.guide, optimizer, loss=Trace_ELBO())

        # Training loop
        losses = []
        for step in range(num_steps):
            loss = self.svi.step(data_tensor)
            losses.append(loss)
            if step % 200 == 0:
                print(f"SVI Step {step}, Loss: {loss:.4f}")

        self.trained = True
        self.last_losses = losses
        return losses

    def predict(self, new_data: np.ndarray) -> Dict[str, torch.Tensor]:
        """Make predictions using the trained model"""
        if self.svi is None:
            raise ValueError("Model must be trained before making predictions")

        new_data_tensor = torch.tensor(new_data, dtype=torch.float32)

        # Extract learned parameters
        alpha_loc = pyro.param("alpha_loc").detach()
        alpha_scale = pyro.param("alpha_scale").detach()
        precision_conc = pyro.param("precision_conc").detach()
        precision_rate = pyro.param("precision_rate").detach()

        # For prediction, we use the learned alpha as the mean for each feature
        # Expand alpha to match the number of test samples
        predictions = alpha_loc.unsqueeze(0).expand(new_data_tensor.size(0), -1)

        return {
            "predictions": predictions,
            "uncertainty": alpha_scale,
            "alpha_loc": alpha_loc,
            "precision_conc": precision_conc,
            "precision_rate": precision_rate
        }

    def perform_inference(self, data, prior=None, likelihood=None, num_steps: int = 200):
        """Perform Bayesian inference on data.

        This is the integration-facing API used by CognitiveIntegrationSystem.
        Trains a fresh SVI model on the provided data and returns real
        posterior statistics — not hardcoded values.

        Args:
            data: list / np.ndarray / torch.Tensor of observations. Each row
                  is an observation. 1-D arrays are treated as a single
                  multi-feature observation (reshaped to (1, N)).
            prior: optional dict of prior hyperparameters. Supported keys:
                   'alpha_mean', 'alpha_std'. Currently informational — the
                   model uses standard normal priors but this is wired so
                   callers can pass priors without breaking.
            likelihood: optional dict of likelihood hyperparameters. Currently
                        informational; the likelihood is Normal(alpha, 1/precision).
            num_steps: number of SVI steps to run.

        Returns:
            dict with 'result', 'confidence', 'uncertainty' — all computed
            from the trained variational posterior.
        """
        start_time = time.time()

        # --- Normalize data to a 2-D float32 numpy array ---
        if data is None:
            data = np.zeros((1, 4), dtype=np.float32)
        elif isinstance(data, torch.Tensor):
            data = data.cpu().numpy()
        data_arr = np.asarray(data, dtype=np.float32)

        # 1-D input → single observation with multiple features
        if data_arr.ndim == 1:
            data_arr = data_arr.reshape(1, -1)
        # Scalar / 0-D → minimal 1x1
        if data_arr.ndim == 0:
            data_arr = data_arr.reshape(1, 1)

        # Run SVI training (real inference)
        losses = self.train(data_arr, num_steps=num_steps, learning_rate=0.01)

        # Extract learned posterior parameters
        alpha_loc = pyro.param("alpha_loc").detach()
        alpha_scale = pyro.param("alpha_scale").detach()
        precision_conc = pyro.param("precision_conc").detach()
        precision_rate = pyro.param("precision_rate").detach()

        # Posterior mean of precision (Gamma posterior) = conc / rate
        posterior_precision = (precision_conc / precision_rate).item()

        # Confidence: how concentrated is the posterior?  Higher precision →
        # higher confidence.  Map precision through a sigmoid so it's in (0, 1).
        confidence = float(1.0 / (1.0 + np.exp(-(posterior_precision - 1.0))))

        # Uncertainty: mean of posterior std across features
        uncertainty = float(alpha_scale.mean().item())

        # Final loss as a quality indicator
        final_loss = float(losses[-1]) if losses else 0.0

        # RFC 8259 hygiene (kit's second sweep 2026-12-31, finding 2):
        # NaN is not a valid JSON token — jq/browsers/other langs choke on
        # Diana's answer even though Python tolerates it. Non-finite values
        # are emitted as null instead.
        def _finite(value):
            value = float(value)
            return value if np.isfinite(value) else None

        result = {
            "result": "bayesian_inference",
            "confidence": _finite(confidence),
            "uncertainty": _finite(uncertainty),
            "posterior_mean": [_finite(v) for v in alpha_loc.cpu().numpy().ravel()],
            "posterior_std": [_finite(v) for v in alpha_scale.cpu().numpy().ravel()],
            "posterior_precision": _finite(posterior_precision),
            "final_loss": _finite(final_loss),
            "num_steps": num_steps,
            "num_observations": int(data_arr.shape[0]),
            "num_features": int(data_arr.shape[1]),
            "execution_time": time.time() - start_time
        }
        return result

    def update_beliefs(self, evidence):
        """Update beliefs based on new evidence — runs incremental SVI.

        Given new evidence data, trains on it (continuing from current param
        store if available) and returns updated belief statistics.
        """
        if evidence is None:
            return {"updated_beliefs": "no_evidence"}

        if isinstance(evidence, torch.Tensor):
            evidence = evidence.cpu().numpy()
        ev_arr = np.asarray(evidence, dtype=np.float32)
        if ev_arr.ndim == 1:
            ev_arr = ev_arr.reshape(1, -1)
        if ev_arr.ndim == 0:
            ev_arr = ev_arr.reshape(1, 1)

        # If we have a trained model, continue from current params;
        # otherwise train fresh.
        steps = 100
        if not self.trained:
            self.train(ev_arr, num_steps=steps)
        else:
            # Continue training with existing param store
            data_tensor = torch.tensor(ev_arr, dtype=torch.float32)
            features = data_tensor.shape[1]
            # Re-init model/guide with new feature dim if needed
            self.model = self.define_model(data_tensor, features)
            self.guide = self.define_guide(data_tensor, features)
            optimizer = Adam({"lr": 0.01})
            self.svi = SVI(self.model, self.guide, optimizer, loss=Trace_ELBO())
            for step in range(steps):
                loss = self.svi.step(data_tensor)
                self.last_losses.append(loss)

        alpha_loc = pyro.param("alpha_loc").detach()
        return {
            "updated_beliefs": "processed",
            "posterior_mean": alpha_loc.cpu().numpy().tolist(),
            "num_observations": int(ev_arr.shape[0])
        }