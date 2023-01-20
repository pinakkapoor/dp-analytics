"""
01 — What is Differential Privacy?

intuition and visual explanation of what DP gives you and what it costs.
aimed at analysts, not theorists.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dp_analytics.mechanisms import LaplaceMechanism


def demonstrate_dp_intuition():
    """
    core idea: the output of a DP query shouldn't change much whether
    or not any single person is in the dataset.

    visually: run the same query with and without one person.
    the distributions of possible outputs should overlap heavily.
    """

    # simulate: 999 people with some value
    np.random.seed(42)
    base_data = np.random.normal(50, 10, size=999)

    # dataset A: without the target person
    dataset_a = base_data.copy()

    # dataset B: with the target person (who has value 200 — an outlier)
    dataset_b = np.append(base_data, 200)

    true_mean_a = dataset_a.mean()
    true_mean_b = dataset_b.mean()

    print(f"true mean without target: {true_mean_a:.2f}")
    print(f"true mean with target:    {true_mean_b:.2f}")
    print(f"difference:               {true_mean_b - true_mean_a:.2f}")
    print(f"\nwithout DP, you can tell if the outlier person is in the data")
    print(f"just by looking at the mean. that's a privacy leak.\n")

    # now with DP
    epsilon = 1.0
    sensitivity = (200 - 0) / len(dataset_b)  # max impact of one person on the mean
    mechanism = LaplaceMechanism(epsilon=epsilon, sensitivity=sensitivity)

    n_samples = 5000
    dp_means_a = [mechanism.release(true_mean_a) for _ in range(n_samples)]
    dp_means_b = [mechanism.release(true_mean_b) for _ in range(n_samples)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # without DP
    axes[0].axvline(true_mean_a, color='blue', linewidth=2, label=f'without target ({true_mean_a:.2f})')
    axes[0].axvline(true_mean_b, color='red', linewidth=2, label=f'with target ({true_mean_b:.2f})')
    axes[0].set_title('Without DP: Means are distinguishable')
    axes[0].legend()
    axes[0].set_xlabel('Mean value')

    # with DP
    axes[1].hist(dp_means_a, bins=50, alpha=0.5, color='blue', label='without target', density=True)
    axes[1].hist(dp_means_b, bins=50, alpha=0.5, color='red', label='with target', density=True)
    axes[1].set_title(f'With DP (ε={epsilon}): Distributions overlap')
    axes[1].legend()
    axes[1].set_xlabel('Noisy mean value')

    plt.tight_layout()
    plt.savefig('dp_intuition.png', dpi=150)
    print("saved dp_intuition.png")
    print("\nthe key insight: with DP, the noisy outputs from both datasets")
    print("are almost indistinguishable. the outlier person's presence is hidden.")


def epsilon_comparison():
    """show how different epsilon values affect noise"""
    true_value = 100
    sensitivity = 1.0
    epsilons = [0.1, 0.5, 1.0, 5.0, 10.0]

    fig, axes = plt.subplots(1, len(epsilons), figsize=(20, 4), sharey=True)

    for ax, eps in zip(axes, epsilons):
        mechanism = LaplaceMechanism(epsilon=eps, sensitivity=sensitivity)
        samples = [mechanism.release(true_value) for _ in range(3000)]

        ax.hist(samples, bins=40, color='#1976d2', alpha=0.7, density=True)
        ax.axvline(true_value, color='red', linewidth=1, linestyle='--')
        ax.set_title(f'ε = {eps}')
        ax.set_xlim(true_value - 30, true_value + 30)

    plt.suptitle('Effect of Epsilon on Noise (true value = 100)', fontsize=14)
    plt.tight_layout()
    plt.savefig('epsilon_comparison.png', dpi=150)
    print("\nsaved epsilon_comparison.png")
    print("smaller epsilon → more noise → more privacy → less accuracy")
    print("larger epsilon → less noise → less privacy → more accuracy")


if __name__ == '__main__':
    demonstrate_dp_intuition()
    print()
    epsilon_comparison()
