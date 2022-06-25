"""
core differential privacy mechanisms

implements:
- Laplace mechanism (epsilon-DP)
- Gaussian mechanism (epsilon,delta-DP)
- Exponential mechanism (for discrete outputs)
"""

import numpy as np
from typing import Callable, List, Any


class LaplaceMechanism:
    """
    Adds Laplace noise calibrated to the sensitivity and epsilon.
    Satisfies pure epsilon-differential privacy.

    noise ~ Laplace(0, sensitivity / epsilon)
    """

    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        if sensitivity <= 0:
            raise ValueError(f"sensitivity must be positive, got {sensitivity}")

        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.scale = sensitivity / epsilon

    def release(self, true_value: float) -> float:
        """add calibrated noise to the true value"""
        noise = np.random.laplace(0, self.scale)
        return true_value + noise

    def variance(self) -> float:
        """variance of the noise distribution"""
        return 2 * self.scale ** 2

    def confidence_interval(self, true_value: float, confidence: float = 0.95) -> tuple:
        """compute confidence interval for the noisy release"""
        from scipy.stats import laplace as laplace_dist
        margin = laplace_dist.ppf((1 + confidence) / 2, scale=self.scale)
        return (true_value - margin, true_value + margin)

    def __repr__(self):
        return f"LaplaceMechanism(epsilon={self.epsilon}, sensitivity={self.sensitivity})"


class GaussianMechanism:
    """
    Adds Gaussian noise calibrated to the sensitivity, epsilon, and delta.
    Satisfies (epsilon, delta)-differential privacy.

    Useful when you want tighter concentration than Laplace
    (noise is less likely to be extreme).

    noise ~ N(0, sigma^2) where sigma = sensitivity * sqrt(2 * ln(1.25/delta)) / epsilon
    """

    def __init__(self, epsilon: float, delta: float, sensitivity: float = 1.0):
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        if delta <= 0 or delta >= 1:
            raise ValueError(f"delta must be in (0, 1), got {delta}")

        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon

    def release(self, true_value: float) -> float:
        noise = np.random.normal(0, self.sigma)
        return true_value + noise

    def variance(self) -> float:
        return self.sigma ** 2

    def confidence_interval(self, true_value: float, confidence: float = 0.95) -> tuple:
        from scipy.stats import norm
        margin = norm.ppf((1 + confidence) / 2) * self.sigma
        return (true_value - margin, true_value + margin)

    def __repr__(self):
        return f"GaussianMechanism(epsilon={self.epsilon}, delta={self.delta}, sigma={self.sigma:.4f})"


class ExponentialMechanism:
    """
    For selecting from discrete options based on a quality/score function.
    Satisfies pure epsilon-differential privacy.

    Probability of selecting option i is proportional to:
        exp(epsilon * score(i) / (2 * sensitivity))

    Use this when your output is categorical (e.g., "which category has
    the most users?") rather than numeric.
    """

    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        self.epsilon = epsilon
        self.sensitivity = sensitivity

    def select(self, options: List[Any], scores: List[float]) -> Any:
        """
        select an option with probability proportional to exp(epsilon * score / 2*sensitivity)
        """
        if len(options) != len(scores):
            raise ValueError("options and scores must have the same length")

        scores = np.array(scores, dtype=float)

        # compute log-probabilities (using log-sum-exp for numerical stability)
        log_probs = self.epsilon * scores / (2 * self.sensitivity)
        log_probs -= np.max(log_probs)  # shift for numerical stability
        probs = np.exp(log_probs)
        probs /= probs.sum()

        idx = np.random.choice(len(options), p=probs)
        return options[idx]

    def __repr__(self):
        return f"ExponentialMechanism(epsilon={self.epsilon}, sensitivity={self.sensitivity})"
