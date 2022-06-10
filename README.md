# dp-analytics

differential privacy library for common analytics operations. implements the core DP mechanisms and wraps them in an interface that data analysts can actually use without reading academic papers first.

most DP libraries are either academic reference implementations or Google's massive C++ framework. this sits in the middle — correct implementations of the mechanisms you actually need for analytics, with Python ergonomics and educational notebooks that explain what's happening.

## what's included

**mechanisms:**
- Laplace mechanism (for counts, sums)
- Gaussian mechanism (for means, when you need tighter bounds)
- Exponential mechanism (for categorical/selection queries)

**aggregations:**
- Private count
- Private sum
- Private mean
- Private histogram
- Private quantiles (approx)

**privacy budget:**
- Sequential composition tracking
- Per-query epsilon allocation
- Budget exhaustion warnings

**notebooks:**
- `01_what_is_dp.py` — intuition behind differential privacy, with visuals
- `02_mechanisms.py` — how Laplace/Gaussian noise works, parameter tuning
- `03_budget.py` — composition theorems and why they matter
- `04_practical_analytics.py` — real-world examples: user counts, revenue aggregation

## install

```bash
pip install -e .
```

## quick start

```python
from dp_analytics import PrivateAggregator

# create an aggregator with total privacy budget
agg = PrivateAggregator(epsilon=1.0)

# private count
count = agg.count(data, predicate=lambda x: x['status'] == 'active')
print(f"active users: ~{count}")  # noisy but unbiased

# private mean
avg_revenue = agg.mean(data['revenue'], lower=0, upper=10000)
print(f"avg revenue: ~${avg_revenue:.2f}")

# check remaining budget
print(f"budget remaining: {agg.remaining_budget:.2f}")
```

## accuracy vs privacy

the fundamental tradeoff: smaller epsilon = more privacy = more noise = less accuracy. the notebooks walk through how to choose epsilon for different use cases. rule of thumb:

| epsilon | privacy level | typical use |
|---------|--------------|-------------|
| 0.1     | very strong  | sensitive medical/financial data |
| 1.0     | strong       | most analytics, user metrics |
| 5.0     | moderate     | aggregate business metrics |
| 10+     | weak         | barely private, mostly for testing |

## why i built this

worked on a project that used differential privacy for product analytics. the existing tools were either too academic or too heavyweight for what we needed. wanted something where an analyst could do `private_count(users)` and get a correct answer without needing to understand Renyi divergence.

## references

- Dwork & Roth, "The Algorithmic Foundations of Differential Privacy" (2014)
- Google's DP library: https://github.com/google/differential-privacy
- OpenDP: https://github.com/opendp/opendp
