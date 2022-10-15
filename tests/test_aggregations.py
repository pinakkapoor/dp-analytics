"""
tests for private aggregations
"""

import numpy as np
from dp_analytics import PrivateAggregator


def test_private_count_unbiased():
    """private count should be close to true count on average"""
    data = list(range(1000))
    counts = []
    for _ in range(100):
        agg = PrivateAggregator(epsilon=1.0)
        counts.append(agg.count(data))

    assert abs(np.mean(counts) - 1000) < 50


def test_private_count_non_negative():
    """count should never be negative"""
    data = [1, 2, 3]
    for _ in range(100):
        agg = PrivateAggregator(epsilon=0.1)  # low epsilon = lots of noise
        assert agg.count(data) >= 0


def test_private_sum_bounded():
    """private sum should respect the bounds"""
    values = [10, 20, 30, 40, 50]
    sums = []
    for _ in range(100):
        agg = PrivateAggregator(epsilon=1.0)
        sums.append(agg.sum(values, lower=0, upper=100))

    # true sum is 150, should be roughly there
    assert abs(np.mean(sums) - 150) < 50


def test_private_mean_reasonable():
    """private mean should be in the right ballpark"""
    np.random.seed(42)
    values = np.random.normal(100, 20, size=1000)

    means = []
    for _ in range(50):
        agg = PrivateAggregator(epsilon=2.0)
        means.append(agg.mean(values, lower=0, upper=200))

    assert abs(np.mean(means) - 100) < 10


def test_private_histogram():
    values = np.random.normal(50, 10, size=1000)
    agg = PrivateAggregator(epsilon=1.0)

    bins = [0, 25, 50, 75, 100]
    hist = agg.histogram(values, bins)

    assert len(hist) == 4  # 4 bin ranges
    assert all(v >= 0 for v in hist.values())


def test_budget_tracking():
    """aggregator should track budget usage"""
    agg = PrivateAggregator(epsilon=1.0)
    assert agg.remaining_budget == 1.0

    agg.count([1, 2, 3], epsilon=0.3)
    assert abs(agg.remaining_budget - 0.7) < 0.001


if __name__ == '__main__':
    test_private_count_unbiased()
    test_private_count_non_negative()
    test_private_sum_bounded()
    test_private_mean_reasonable()
    test_private_histogram()
    test_budget_tracking()
    print("all aggregation tests passed")
