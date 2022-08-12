"""
private aggregation functions

these are the main interface — call them with your data and get
noisy-but-private results back. each call consumes privacy budget.
"""

import numpy as np
from typing import Callable, Optional, List
from .mechanisms import LaplaceMechanism, GaussianMechanism
from .budget import PrivacyBudget


class PrivateAggregator:
    """
    performs common aggregations with differential privacy.

    usage:
        agg = PrivateAggregator(epsilon=1.0)
        count = agg.count(users)
        avg = agg.mean(users['revenue'], lower=0, upper=10000)
    """

    def __init__(self, epsilon: float, delta: float = 0.0, mechanism: str = 'laplace'):
        self.budget = PrivacyBudget(total_epsilon=epsilon, total_delta=delta)
        self.mechanism_type = mechanism

    @property
    def remaining_budget(self) -> float:
        return self.budget.remaining_epsilon

    def count(self, data, predicate: Optional[Callable] = None,
              epsilon: Optional[float] = None) -> float:
        """
        private count. sensitivity is 1 (adding/removing one record
        changes the count by at most 1).
        """
        eps = epsilon or self.budget.split_evenly(1)
        self.budget.allocate(eps, query_name='count')

        if predicate is not None:
            true_count = sum(1 for x in data if predicate(x))
        elif hasattr(data, '__len__'):
            true_count = len(data)
        else:
            true_count = sum(1 for _ in data)

        mechanism = LaplaceMechanism(epsilon=eps, sensitivity=1.0)
        noisy_count = mechanism.release(true_count)

        # counts can't be negative
        return max(0, round(noisy_count))

    def sum(self, values, lower: float, upper: float,
            epsilon: Optional[float] = None) -> float:
        """
        private sum. must specify bounds on individual values to
        determine sensitivity.

        sensitivity = upper - lower (clamp values to [lower, upper] first)
        """
        eps = epsilon or self.budget.split_evenly(1)
        self.budget.allocate(eps, query_name='sum')

        values = np.array(values, dtype=float)
        clipped = np.clip(values, lower, upper)
        true_sum = clipped.sum()

        sensitivity = upper - lower
        mechanism = LaplaceMechanism(epsilon=eps, sensitivity=sensitivity)
        return mechanism.release(true_sum)

    def mean(self, values, lower: float, upper: float,
             epsilon: Optional[float] = None) -> float:
        """
        private mean using noisy sum / noisy count.
        splits epsilon between the two sub-queries.
        """
        eps = epsilon or self.budget.split_evenly(1)
        half_eps = eps / 2

        # noisy count (don't double-count budget — manual allocation)
        self.budget.allocate(half_eps, query_name='mean_count')
        n = len(values)
        count_mechanism = LaplaceMechanism(epsilon=half_eps, sensitivity=1.0)
        noisy_n = max(1, count_mechanism.release(n))

        # noisy sum
        self.budget.allocate(half_eps, query_name='mean_sum')
        values = np.array(values, dtype=float)
        clipped = np.clip(values, lower, upper)
        true_sum = clipped.sum()
        sensitivity = upper - lower
        sum_mechanism = LaplaceMechanism(epsilon=half_eps, sensitivity=sensitivity)
        noisy_sum = sum_mechanism.release(true_sum)

        result = noisy_sum / noisy_n
        return np.clip(result, lower, upper)

    def histogram(self, values, bins: List, epsilon: Optional[float] = None) -> dict:
        """
        private histogram. each bin count has sensitivity 1 since each
        record falls in exactly one bin.

        uses parallel composition: all bin counts share the same epsilon
        (not sequential composition, which would multiply by num_bins).
        """
        eps = epsilon or self.budget.split_evenly(1)
        self.budget.allocate(eps, query_name='histogram')

        values = np.array(values)
        mechanism = LaplaceMechanism(epsilon=eps, sensitivity=1.0)

        result = {}
        for i in range(len(bins) - 1):
            bin_label = f'{bins[i]}-{bins[i+1]}'
            true_count = int(((values >= bins[i]) & (values < bins[i+1])).sum())
            noisy_count = max(0, round(mechanism.release(true_count)))
            result[bin_label] = noisy_count

        return result

    def quantile(self, values, q: float, lower: float, upper: float,
                 epsilon: Optional[float] = None, n_candidates: int = 100) -> float:
        """
        approximate private quantile using the exponential mechanism.
        generates candidate values and scores them by how close they are
        to the true quantile.
        """
        from .mechanisms import ExponentialMechanism

        eps = epsilon or self.budget.split_evenly(1)
        self.budget.allocate(eps, query_name=f'quantile_{q}')

        values = np.array(values, dtype=float)
        values = np.clip(values, lower, upper)

        # generate candidate values
        candidates = np.linspace(lower, upper, n_candidates).tolist()

        # score each candidate: negative distance from true quantile rank
        target_rank = q * len(values)
        scores = []
        for c in candidates:
            rank = np.sum(values <= c)
            scores.append(-abs(rank - target_rank))

        exp_mech = ExponentialMechanism(epsilon=eps, sensitivity=1.0)
        return exp_mech.select(candidates, scores)
