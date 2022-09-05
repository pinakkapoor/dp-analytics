"""
tests for DP mechanisms

key properties to verify:
1. unbiasedness: E[noisy_value] = true_value
2. correct noise scale
3. privacy parameter validation
"""

import numpy as np
import pytest
from dp_analytics.mechanisms import LaplaceMechanism, GaussianMechanism, ExponentialMechanism


def test_laplace_unbiased():
    """laplace mechanism should be unbiased (mean of many samples ≈ true value)"""
    mechanism = LaplaceMechanism(epsilon=1.0, sensitivity=1.0)
    true_value = 100.0

    samples = [mechanism.release(true_value) for _ in range(10000)]
    sample_mean = np.mean(samples)

    # should be close to true value (within 1 for 10k samples)
    assert abs(sample_mean - true_value) < 1.0, f"mean {sample_mean} too far from {true_value}"


def test_laplace_scale():
    """noise scale should be sensitivity / epsilon"""
    mechanism = LaplaceMechanism(epsilon=2.0, sensitivity=4.0)
    assert mechanism.scale == 2.0  # 4/2


def test_laplace_variance():
    """variance should be 2 * scale^2"""
    mechanism = LaplaceMechanism(epsilon=1.0, sensitivity=1.0)
    assert mechanism.variance() == 2.0


def test_gaussian_unbiased():
    mechanism = GaussianMechanism(epsilon=1.0, delta=1e-5, sensitivity=1.0)
    true_value = 50.0

    samples = [mechanism.release(true_value) for _ in range(10000)]
    assert abs(np.mean(samples) - true_value) < 1.0


def test_gaussian_sigma():
    """sigma should scale with sensitivity and inversely with epsilon"""
    m1 = GaussianMechanism(epsilon=1.0, delta=1e-5, sensitivity=1.0)
    m2 = GaussianMechanism(epsilon=1.0, delta=1e-5, sensitivity=2.0)
    assert m2.sigma > m1.sigma  # higher sensitivity = more noise

    m3 = GaussianMechanism(epsilon=2.0, delta=1e-5, sensitivity=1.0)
    assert m3.sigma < m1.sigma  # higher epsilon = less noise


def test_exponential_mechanism():
    """exponential mechanism should usually select the highest-scoring option"""
    mechanism = ExponentialMechanism(epsilon=10.0)

    options = ['a', 'b', 'c', 'd']
    scores = [1.0, 5.0, 2.0, 0.5]  # 'b' has highest score

    selections = [mechanism.select(options, scores) for _ in range(1000)]
    b_count = selections.count('b')

    # with epsilon=10 and clear score gap, should select 'b' most of the time
    assert b_count > 800, f"selected 'b' only {b_count}/1000 times"


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        LaplaceMechanism(epsilon=-1.0)

    with pytest.raises(ValueError):
        LaplaceMechanism(epsilon=0)


def test_invalid_delta():
    with pytest.raises(ValueError):
        GaussianMechanism(epsilon=1.0, delta=0)

    with pytest.raises(ValueError):
        GaussianMechanism(epsilon=1.0, delta=1.5)


if __name__ == '__main__':
    test_laplace_unbiased()
    test_laplace_scale()
    test_laplace_variance()
    test_gaussian_unbiased()
    test_gaussian_sigma()
    test_exponential_mechanism()
    test_invalid_epsilon()
    print("all mechanism tests passed")
