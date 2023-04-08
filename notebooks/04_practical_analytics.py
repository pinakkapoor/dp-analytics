"""
04 — Practical DP Analytics

real-world-ish examples: how to use dp-analytics for
the kinds of queries you'd actually run at work.
"""

import numpy as np
from dp_analytics import PrivateAggregator


def user_metrics_example():
    """
    scenario: report daily active users and average session duration
    with differential privacy. this is the kind of thing you'd do
    if you need to publish metrics but can't reveal individual user behavior.
    """
    print("=== User Metrics (DP) ===\n")

    # simulate user data
    np.random.seed(42)
    n_users = 50000
    session_durations = np.random.lognormal(mean=3.0, sigma=1.0, size=n_users)

    # non-private (ground truth)
    print(f"ground truth:")
    print(f"  DAU: {n_users:,}")
    print(f"  avg session: {session_durations.mean():.1f} min")
    print(f"  median session: {np.median(session_durations):.1f} min")

    # private version
    # total budget of epsilon=2.0, split across 3 queries
    agg = PrivateAggregator(epsilon=2.0)

    private_dau = agg.count(range(n_users), epsilon=0.5)
    private_avg = agg.mean(session_durations, lower=0, upper=120, epsilon=0.5)
    private_median = agg.quantile(session_durations, q=0.5, lower=0, upper=120, epsilon=1.0)

    print(f"\nprivate (ε=2.0 total):")
    print(f"  DAU: ~{private_dau:,}")
    print(f"  avg session: ~{private_avg:.1f} min")
    print(f"  median session: ~{private_median:.1f} min")

    agg.budget.summary()


def revenue_histogram_example():
    """
    scenario: publish a histogram of transaction amounts without
    revealing individual purchases.
    """
    print("\n\n=== Revenue Histogram (DP) ===\n")

    np.random.seed(123)
    transactions = np.random.exponential(scale=50, size=10000)
    transactions = np.clip(transactions, 0, 500)

    agg = PrivateAggregator(epsilon=1.0)
    bins = [0, 10, 25, 50, 100, 200, 500]

    # true histogram
    true_hist, _ = np.histogram(transactions, bins=bins)
    print("true histogram:")
    for i in range(len(bins) - 1):
        print(f"  ${bins[i]:>3} - ${bins[i+1]:>3}: {true_hist[i]:>5}")

    # private histogram
    private_hist = agg.histogram(transactions, bins=bins, epsilon=1.0)
    print("\nprivate histogram (ε=1.0):")
    for label, count in private_hist.items():
        print(f"  ${label:>9}: {count:>5}")


if __name__ == '__main__':
    user_metrics_example()
    revenue_histogram_example()
