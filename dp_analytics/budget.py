"""
privacy budget tracking

implements sequential composition: if you make k queries each with epsilon_i,
the total privacy cost is sum(epsilon_i) for pure DP.

for (epsilon, delta)-DP, advanced composition gives tighter bounds but
for simplicity we use basic sequential composition here.
"""

import warnings
from typing import List, Tuple


class PrivacyBudget:
    """
    tracks cumulative privacy expenditure across multiple queries.

    basic sequential composition theorem:
    if M1 is epsilon1-DP and M2 is epsilon2-DP, then running both
    on the same data is (epsilon1 + epsilon2)-DP.
    """

    def __init__(self, total_epsilon: float, total_delta: float = 0.0):
        if total_epsilon <= 0:
            raise ValueError("total epsilon must be positive")

        self.total_epsilon = total_epsilon
        self.total_delta = total_delta
        self.spent_epsilon = 0.0
        self.spent_delta = 0.0
        self.query_log: List[Tuple[str, float, float]] = []

    @property
    def remaining_epsilon(self) -> float:
        return self.total_epsilon - self.spent_epsilon

    @property
    def remaining_delta(self) -> float:
        return self.total_delta - self.spent_delta

    @property
    def is_exhausted(self) -> bool:
        return self.spent_epsilon >= self.total_epsilon

    def allocate(self, epsilon: float, delta: float = 0.0, query_name: str = '') -> bool:
        """
        allocate budget for a query. returns True if budget is available.
        raises warning if budget would be exceeded.
        """
        if self.spent_epsilon + epsilon > self.total_epsilon:
            warnings.warn(
                f"budget exceeded: requesting epsilon={epsilon} but only "
                f"{self.remaining_epsilon:.4f} remaining. query will still execute "
                f"but total privacy guarantee is degraded.",
                UserWarning,
            )
            self._record(query_name, epsilon, delta)
            return False

        self._record(query_name, epsilon, delta)
        return True

    def _record(self, query_name: str, epsilon: float, delta: float):
        self.spent_epsilon += epsilon
        self.spent_delta += delta
        self.query_log.append((query_name or f'query_{len(self.query_log) + 1}', epsilon, delta))

    def summary(self):
        """print budget usage summary"""
        print(f"\n=== Privacy Budget Summary ===")
        print(f"total:     epsilon={self.total_epsilon}, delta={self.total_delta}")
        print(f"spent:     epsilon={self.spent_epsilon:.4f}, delta={self.spent_delta:.6f}")
        print(f"remaining: epsilon={self.remaining_epsilon:.4f}")
        print(f"queries:   {len(self.query_log)}")

        if self.query_log:
            print(f"\nquery log:")
            for name, eps, delta in self.query_log:
                print(f"  {name:30s}  epsilon={eps:.4f}  delta={delta:.6f}")

    def split_evenly(self, n_queries: int) -> float:
        """calculate per-query epsilon for n equally-weighted queries"""
        return self.remaining_epsilon / n_queries

    def __repr__(self):
        return (f"PrivacyBudget(total={self.total_epsilon}, "
                f"spent={self.spent_epsilon:.4f}, "
                f"remaining={self.remaining_epsilon:.4f})")
