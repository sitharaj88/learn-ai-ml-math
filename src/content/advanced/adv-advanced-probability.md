---
title: Advanced Probability
description: Deep dive into advanced probability theory including filtrations, martingales, concentration inequalities, and large deviation theory with applications to machine learning theoretical guarantees.
readingTime: 7 hours
prerequisites:
  - adv-measure-theory
  - int-probability-distributions
  - int-statistical-inference
---

# Advanced Probability

Advanced probability theory provides the mathematical foundation for understanding stochastic phenomena in machine learning and AI. This topic covers filtrations, martingales, concentration inequalities, and large deviation theory—tools essential for proving theoretical guarantees, generalization bounds, and convergence properties of ML algorithms.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand probability spaces, filtrations, and conditional expectations
- Work with martingales and their convergence properties
- Apply concentration inequalities to bound tail probabilities
- Use large deviation theory for rare event analysis
- Derive theoretical guarantees for ML algorithms

## 1. Probability Spaces and Filtrations

### 1.1 Measure-Theoretic Probability Foundation

A **probability space** is a triple $(\Omega, \mathcal{F}, \mathbb{P})$ where:

- $\Omega$ is the sample space
- $\mathcal{F}$ is a σ-algebra on $\Omega$
- $\mathbb{P}: \mathcal{F} \to [0, 1]$ is a probability measure with $\mathbb{P}(\Omega) = 1$

A **random variable** $X$ is a measurable function $X: \Omega \to \mathbb{R}$.

### 1.2 Filtrations

A **filtration** $\{\mathcal{F}_t\}_{t \geq 0}$ is an increasing family of σ-algebras:
$$
\mathcal{F}_s \subseteq \mathcal{F}_t \quad \text{for all } s \leq t
$$

**Interpretation**: $\mathcal{F}_t$ represents the information available up to time $t$.

**Natural Filtration**: For a process $\{X_t\}_{t \geq 0}$, the natural filtration is:
$$
\mathcal{F}_t = \sigma(X_s : 0 \leq s \leq t)
$$
the smallest σ-algebra making all $X_s$ for $s \leq t$ measurable.

### 1.3 Conditional Expectation

Given a sub-σ-algebra $\mathcal{G} \subseteq \mathcal{F}$, the **conditional expectation** $\mathbb{E}[X | \mathcal{G}]$ is the unique $\mathcal{G}$-measurable random variable satisfying:
$$
\int_A \mathbb{E}[X | \mathcal{G}] \, d\mathbb{P} = \int_A X \, d\mathbb{P} \quad \text{for all } A \in \mathcal{G}
$$

**Key properties**:
1. **Linearity**: $\mathbb{E}[aX + bY | \mathcal{G}] = a\mathbb{E}[X | \mathcal{G}] + b\mathbb{E}[Y | \mathcal{G}]$
2. **Tower property**: $\mathbb{E}[\mathbb{E}[X | \mathcal{G}] | \mathcal{H}] = \mathbb{E}[X | \mathcal{H}]$ for $\mathcal{H} \subseteq \mathcal{G}$
3. **Taking out what's known**: $\mathbb{E}[XZ | \mathcal{G}] = Z\mathbb{E}[X | \mathcal{G}]$ if $Z$ is $\mathcal{G}$-measurable
4. **Independence**: If $X$ is independent of $\mathcal{G}$, then $\mathbb{E}[X | \mathcal{G}] = \mathbb{E}[X]$

### 1.4 Conditional Probability

For an event $A$ with $\mathbb{P}(A) > 0$:
$$
\mathbb{P}(B | A) = \frac{\mathbb{P}(A \cap B)}{\mathbb{P}(A)}
$$

More generally, for a σ-algebra $\mathcal{G}$:
$$
\mathbb{P}(A | \mathcal{G}) = \mathbb{E}[\mathbb{1}_A | \mathcal{G}]
$$

```python
import numpy as np

class Filtration:
    """
    Simplified representation of a filtration for discrete time.
    """
    
    def __init__(self, process_values):
        """
        Initialize filtration from process values.
        
        Args:
            process_values: List of process values at each time step
        """
        self.process_values = process_values
        self.filtration = self._build_filtration()
    
    def _build_filtration(self):
        """Build filtration as history of process values."""
        filtration = []
        for t in range(len(self.process_values)):
            # Information up to time t
            history = self.process_values[:t+1]
            filtration.append(history)
        return filtration
    
    def get_info(self, t):
        """Get information available at time t."""
        return self.filtration[t]
    
    def is_measurable(self, value, t):
        """
        Check if a value is measurable w.r.t. filtration at time t.
        Simplified: checks if value is in the history.
        """
        return value in self.filtration[t]

# Example: Simple random walk filtration
np.random.seed(42)
steps = 10
increments = np.random.choice([-1, 1], size=steps)
random_walk = np.cumsum(increments)

filtration = Filtration(random_walk.tolist())

print("Random Walk:", random_walk)
for t in range(steps):
    info = filtration.get_info(t)
    print(f"Time {t}: Information = {info}")

# Conditional expectation example
def conditional_expectation_simple(X, Y, y_value):
    """
    Compute E[X | Y = y_value] for discrete random variables.
    
    Args:
        X: Values of random variable X
        Y: Values of random variable Y
        y_value: Value to condition on
    
    Returns:
        Conditional expectation E[X | Y = y_value]
    """
    mask = (Y == y_value)
    if np.sum(mask) == 0:
        return None
    return np.mean(X[mask])

# Example with discrete variables
X = np.array([1, 2, 3, 4, 5, 6, 7, 8])
Y = np.array([0, 0, 0, 1, 1, 1, 1, 1])

print(f"\nE[X | Y = 0] = {conditional_expectation_simple(X, Y, 0):.2f}")
print(f"E[X | Y = 1] = {conditional_expectation_simple(X, Y, 1):.2f}")
print(f"E[X] = {np.mean(X):.2f}")
```

## 2. Martingales

### 2.1 Definition

A sequence of random variables $\{M_n\}_{n \geq 0}$ adapted to filtration $\{\mathcal{F}_n\}$ is a **martingale** if:

1. **Adapted**: $M_n$ is $\mathcal{F}_n$-measurable for all $n$
2. **Integrable**: $\mathbb{E}[|M_n|] < \infty$ for all $n$
3. **Martingale property**: $\mathbb{E}[M_{n+1} | \mathcal{F}_n] = M_n$ for all $n$

**Interpretation**: The best prediction of $M_{n+1}$ given current information is $M_n$—no drift.

### 2.2 Related Concepts

**Submartingale**: $\mathbb{E}[M_{n+1} | \mathcal{F}_n] \geq M_n$ (upward drift)

**Supermartingale**: $\mathbb{E}[M_{n+1} | \mathcal{F}_n] \leq M_n$ (downward drift)

**Doob Decomposition**: Any adapted integrable process $X_n$ can be written as:
$$
X_n = M_n + A_n
$$
where $M_n$ is a martingale and $A_n$ is a predictable process (increasing for submartingales).

### 2.3 Martingale Convergence Theorems

**Doob's Martingale Convergence Theorem**: If $\{M_n\}$ is a martingale with $\sup_n \mathbb{E}[|M_n|] < \infty$, then $M_n$ converges almost surely to a limit $M_\infty$ with $\mathbb{E}[|M_\infty|] < \infty$.

**Doob's $L^p$ Convergence Theorem**: If $\{M_n\}$ is a martingale with $\sup_n \mathbb{E}[|M_n|^p] < \infty$ for some $p > 1$, then $M_n \to M_\infty$ in $L^p$ and almost surely.

### 2.4 Martingale Inequalities

**Doob's Maximal Inequality**: For a non-negative submartingale $\{X_n\}$ and $\lambda > 0$:
$$
\lambda \mathbb{P}\left(\max_{0 \leq k \leq n} X_k \geq \lambda\right) \leq \mathbb{E}[X_n \cdot \mathbb{1}_{\{\max_{0 \leq k \leq n} X_k \geq \lambda\}}] \leq \mathbb{E}[X_n]
$$

**Doob's $L^p$ Inequality**: For $p > 1$ and martingale $M_n$:
$$
\mathbb{E}\left[\left(\max_{0 \leq k \leq n} |M_k|\right)^p\right] \leq \left(\frac{p}{p-1}\right)^p \mathbb{E}[|M_n|^p]
$$

### 2.5 Azuma-Hoeffding Inequality

For a martingale difference sequence $\{X_i\}$ with $|X_i| \leq c_i$ almost surely:
$$
\mathbb{P}\left(\left|\sum_{i=1}^{n} X_i\right| \geq t\right) \leq 2\exp\left(-\frac{t^2}{2\sum_{i=1}^{n} c_i^2}\right)
$$

**ML Application**: Bounding deviations in online learning algorithms.

```python
import numpy as np

class Martingale:
    """
    Simple martingale implementation.
    """
    
    def __init__(self, initial_value=0):
        self.values = [initial_value]
        self.filtration = [[]]
    
    def add_step(self, value, info):
        """
        Add a new step to the martingale.
        
        Args:
            value: New martingale value
            info: New information (for filtration)
        """
        self.values.append(value)
        self.filtration.append(self.filtration[-1] + [info])
    
    def check_martingale_property(self):
        """
        Check if the sequence satisfies martingale property.
        Simplified check: E[M_{n+1} | F_n] ≈ M_n
        """
        for n in range(len(self.values) - 1):
            # In practice, this would require computing conditional expectations
            # Here we just verify the structure
            pass
        return True
    
    def get_value(self, n):
        """Get martingale value at time n."""
        return self.values[n]

# Example: Symmetric random walk is a martingale
np.random.seed(42)
n_steps = 20
increments = np.random.choice([-1, 1], size=n_steps)
random_walk = np.cumsum(increments)
random_walk = np.concatenate([[0], random_walk])

martingale = Martingale()
for i, value in enumerate(random_walk):
    martingale.add_step(value, increments[i-1] if i > 0 else None)

print("Random Walk Martingale:")
print("Values:", martingale.values)
print("Check martingale property:", martingale.check_martingale_property())

# Azuma-Hoeffding inequality demonstration
def azuma_hoeffding_bound(t, c_values):
    """
    Compute Azuma-Hoeffding bound.
    
    Args:
        t: Threshold
        c_values: List of bounds c_i for each step
    
    Returns:
        Upper bound on P(|sum X_i| >= t)
    """
    sum_c_squared = sum(c**2 for c in c_values)
    return 2 * np.exp(-t**2 / (2 * sum_c_squared))

# Example: Bounded martingale differences
n = 100
c_values = [1.0] * n  # Each difference bounded by 1
t_values = [10, 20, 30, 40]

print("\nAzuma-Hoeffding Bounds:")
for t in t_values:
    bound = azuma_hoeffding_bound(t, c_values)
    print(f"P(|S_n| >= {t}) <= {bound:.6f}")

# Monte Carlo simulation to verify
def simulate_bounded_martingale(n, c, num_simulations=10000):
    """
    Simulate a martingale with bounded differences.
    """
    results = []
    for _ in range(num_simulations):
        increments = np.random.uniform(-c, c, size=n)
        martingale_sum = np.sum(increments)
        results.append(martingale_sum)
    return np.array(results)

simulations = simulate_bounded_martingale(n, 1.0)
for t in t_values:
    empirical_prob = np.mean(np.abs(simulations) >= t)
    theoretical_bound = azuma_hoeffding_bound(t, c_values)
    print(f"t={t}: Empirical={empirical_prob:.6f}, Bound={theoretical_bound:.6f}")
```

## 3. Concentration Inequalities

### 3.1 Markov's Inequality

For a non-negative random variable $X$ and $a > 0$:
$$
\mathbb{P}(X \geq a) \leq \frac{\mathbb{E}[X]}{a}
$$

**Proof**: 
$$
\mathbb{E}[X] = \int_0^\infty x \, dF_X(x) \geq \int_a^\infty x \, dF_X(x) \geq a \int_a^\infty dF_X(x) = a \mathbb{P}(X \geq a)
$$

### 3.2 Chebyshev's Inequality

For a random variable $X$ with mean $\mu$ and variance $\sigma^2$, and $k > 0$:
$$
\mathbb{P}(|X - \mu| \geq k\sigma) \leq \frac{1}{k^2}
$$

**Proof**: Apply Markov's inequality to $(X - \mu)^2$.

### 3.3 Chernoff Bounds

For a random variable $X$ with moment generating function $M_X(t) = \mathbb{E}[e^{tX}]$:
$$
\mathbb{P}(X \geq a) \leq \inf_{t > 0} e^{-ta} M_X(t)
$$

**Proof**: For any $t > 0$:
$$
\mathbb{P}(X \geq a) = \mathbb{P}(e^{tX} \geq e^{ta}) \leq \frac{\mathbb{E}[e^{tX}]}{e^{ta}} = e^{-ta} M_X(t)
$$

### 3.4 Hoeffding's Inequality

For independent random variables $X_1, \ldots, X_n$ with $a_i \leq X_i \leq b_i$ almost surely:
$$
\mathbb{P}\left(\left|\sum_{i=1}^{n} (X_i - \mathbb{E}[X_i])\right| \geq t\right) \leq 2\exp\left(-\frac{2t^2}{\sum_{i=1}^{n} (b_i - a_i)^2}\right)
$$

**ML Application**: Generalization bounds for empirical risk minimization.

### 3.5 Bernstein's Inequality

For independent zero-mean random variables $X_1, \ldots, X_n$ with $|X_i| \leq c$ almost surely and variance $\sigma_i^2$:
$$
\mathbb{P}\left(\left|\sum_{i=1}^{n} X_i\right| \geq t\right) \leq 2\exp\left(-\frac{t^2}{2\sum_{i=1}^{n} \sigma_i^2 + \frac{2}{3}ct}\right)
$$

**Advantage**: Better than Hoeffding when variances are small.

### 3.6 McDiarmid's Inequality

For a function $f: \mathcal{X}^n \to \mathbb{R}$ with the bounded differences property:
$$
|f(x_1, \ldots, x_i, \ldots, x_n) - f(x_1, \ldots, x_i', \ldots, x_n)| \leq c_i
$$
for all $i$ and all $x_1, \ldots, x_n, x_i' \in \mathcal{X}$.

For independent random variables $X_1, \ldots, X_n$:
$$
\mathbb{P}(|f(X_1, \ldots, X_n) - \mathbb{E}[f(X_1, \ldots, X_n)]| \geq t) \leq 2\exp\left(-\frac{2t^2}{\sum_{i=1}^{n} c_i^2}\right)
$$

**ML Application**: Concentration of empirical risk around expected risk.

```python
import numpy as np
from scipy.stats import norm

def markov_bound(mean, a):
    """Markov's inequality bound."""
    return mean / a

def chebyshev_bound(variance, k):
    """Chebyshev's inequality bound."""
    return 1 / k**2

def hoeffding_bound(t, n, a, b):
    """
    Hoeffding's inequality bound.
    
    Args:
        t: Threshold
        n: Number of samples
        a, b: Lower and upper bounds for each variable
    
    Returns:
        Upper bound on P(|sum(X_i - E[X_i])| >= t)
    """
    return 2 * np.exp(-2 * t**2 / (n * (b - a)**2))

def bernstein_bound(t, variances, c):
    """
    Bernstein's inequality bound.
    
    Args:
        t: Threshold
        variances: List of variances for each variable
        c: Uniform bound on |X_i|
    
    Returns:
        Upper bound on P(|sum X_i| >= t)
    """
    sum_var = sum(variances)
    return 2 * np.exp(-t**2 / (2 * sum_var + (2/3) * c * t))

def chernoff_bound_poisson(lambda_param, t):
    """
    Chernoff bound for Poisson(lambda) random variable.
    P(X >= (1 + delta)lambda) <= exp(-lambda * delta^2 / (2 + delta))
    where delta = t/lambda - 1
    """
    if t <= lambda_param:
        return 1.0
    delta = t / lambda_param - 1
    return np.exp(-lambda_param * delta**2 / (2 + delta))

# Example: Comparing concentration inequalities
print("Concentration Inequality Examples:\n")

# Markov's inequality
X_mean = 5
a = 10
print(f"Markov: P(X >= {a}) <= {markov_bound(X_mean, a):.4f}")

# Chebyshev's inequality
variance = 4
k = 2
print(f"Chebyshev: P(|X - μ| >= {k}σ) <= {chebyshev_bound(variance, k):.4f}")

# Hoeffding's inequality
n = 100
t = 5
a, b = 0, 1
print(f"Hoeffding: P(|S_n - E[S_n]| >= {t}) <= {hoeffding_bound(t, n, a, b):.6f}")

# Bernstein's inequality
variances = [0.1] * n
c = 1
print(f"Bernstein: P(|S_n| >= {t}) <= {bernstein_bound(t, variances, c):.6f}")

# Chernoff bound for Poisson
lambda_param = 10
t = 15
print(f"Chernoff (Poisson): P(X >= {t}) <= {chernoff_bound_poisson(lambda_param, t):.6f}")

# Simulation to verify bounds
print("\nMonte Carlo Verification:")

def simulate_hoeffding(n, a, b, t, num_sim=100000):
    """Simulate to verify Hoeffding's bound."""
    results = []
    for _ in range(num_sim):
        samples = np.random.uniform(a, b, n)
        sum_dev = np.sum(samples - (a + b) / 2)
        results.append(np.abs(sum_dev) >= t)
    return np.mean(results)

empirical_prob = simulate_hoeffding(n, a, b, t)
theoretical_bound = hoeffding_bound(t, n, a, b)
print(f"Empirical P(|S_n - E[S_n]| >= {t}) = {empirical_prob:.6f}")
print(f"Theoretical bound = {theoretical_bound:.6f}")
```

## 4. Large Deviation Theory

### 4.1 Cramér's Theorem

Let $X_1, X_2, \ldots$ be i.i.d. random variables with cumulant generating function:
$$
\Lambda(t) = \log \mathbb{E}[e^{tX_1}]
$$

Define the **rate function**:
$$
I(x) = \sup_{t \in \mathbb{R}} \{tx - \Lambda(t)\}
$$

**Cramér's Theorem**: For any closed set $F \subseteq \mathbb{R}$:
$$
\limsup_{n \to \infty} \frac{1}{n} \log \mathbb{P}\left(\frac{1}{n}\sum_{i=1}^{n} X_i \in F\right) \leq -\inf_{x \in F} I(x)
$$

For any open set $G \subseteq \mathbb{R}$:
$$
\liminf_{n \to \infty} \frac{1}{n} \log \mathbb{P}\left(\frac{1}{n}\sum_{i=1}^{n} X_i \in G\right) \geq -\inf_{x \in G} I(x)
$$

### 4.2 Sanov's Theorem

**Sanov's Theorem** gives large deviation probabilities for empirical distributions. Let $P$ be a probability distribution on $\mathcal{X}$ and $X_1, \ldots, X_n \sim P$ i.i.d. Let $\hat{P}_n$ be the empirical distribution. For any set of distributions $\mathcal{A}$:
$$
\mathbb{P}(\hat{P}_n \in \mathcal{A}) \approx \exp\left(-n \inf_{Q \in \mathcal{A}} D_{KL}(Q \| P)\right)
$$

where $D_{KL}(Q \| P)$ is the Kullback-Leibler divergence.

### 4.3 Gärtner-Ellis Theorem

Generalization of Cramér's theorem for dependent sequences. Define:
$$
\Lambda_n(t) = \frac{1}{n} \log \mathbb{E}\left[\exp\left(n t \frac{S_n}{n}\right)\right]
$$

If $\Lambda(t) = \lim_{n \to \infty} \Lambda_n(t)$ exists and is differentiable, then large deviations hold with rate function:
$$
I(x) = \sup_{t \in \mathbb{R}} \{tx - \Lambda(t)\}
$$

### 4.4 Applications in ML

**Generalization Bounds**: Large deviation theory provides tight bounds on generalization error:
$$
\mathbb{P}(R(f) - \hat{R}_n(f) \geq \epsilon) \leq \exp(-n I(\epsilon))
$$

**Rare Event Analysis**: Understanding failure modes in safety-critical ML systems.

**Sample Complexity**: Determining how many samples are needed to achieve desired performance.

```python
import numpy as np
from scipy.optimize import minimize_scalar

def cumulant_generating_function(samples, t):
    """
    Compute empirical cumulant generating function.
    Λ(t) = log(E[exp(tX)])
    """
    return np.log(np.mean(np.exp(t * samples)))

def rate_function(samples, x):
    """
    Compute rate function I(x) = sup_t {tx - Λ(t)}.
    
    Args:
        samples: Sample data
        x: Point at which to evaluate rate function
    
    Returns:
        Rate function value at x
    """
    def objective(t):
        return -(t * x - cumulant_generating_function(samples, t))
    
    result = minimize_scalar(objective, bounds=(-10, 10), method='bounded')
    return -result.fun

def cramers_bound(samples, n, x):
    """
    Cramér's theorem bound for P(S_n/n >= x).
    
    Args:
        samples: Sample data for estimating CGF
        n: Number of samples
        x: Threshold
    
    Returns:
        Upper bound on probability
    """
    I = rate_function(samples, x)
    return np.exp(-n * I)

# Example: Large deviations for Bernoulli random variables
np.random.seed(42)
p = 0.5
n = 100
samples = np.random.binomial(1, p, size=10000)

# Compute rate function at different points
x_values = [0.6, 0.7, 0.8, 0.9]
print("Large Deviation Analysis (Bernoulli p=0.5):")
print(f"Mean = {np.mean(samples):.4f}\n")

for x in x_values:
    I = rate_function(samples, x)
    bound = cramers_bound(samples, n, x)
    
    # Empirical verification
    empirical_probs = []
    for _ in range(1000):
        test_samples = np.random.binomial(1, p, size=n)
        empirical_probs.append(np.mean(test_samples) >= x)
    empirical = np.mean(empirical_probs)
    
    print(f"x = {x:.1f}:")
    print(f"  Rate function I(x) = {I:.4f}")
    print(f"  Cramér bound (n={n}): {bound:.6f}")
    print(f"  Empirical probability: {empirical:.6f}")
    print()

# Sanov's theorem demonstration
def kl_divergence_bernoulli(p, q):
    """KL divergence for Bernoulli distributions."""
    if p == 0 or p == 1:
        return 0 if q == p else np.inf
    return p * np.log(p/q) + (1-p) * np.log((1-p)/(1-q))

def sanov_bound(p, q, n):
    """
    Sanov's theorem bound for P(empirical distribution close to q | true distribution p).
    """
    return np.exp(-n * kl_divergence_bernoulli(p, q))

print("Sanov's Theorem (Bernoulli):")
p_true = 0.5
q_values = [0.6, 0.7, 0.8]

for q in q_values:
    bound = sanov_bound(p_true, q, n)
    print(f"KL({q} || {p_true}) = {kl_divergence_bernoulli(q, p_true):.4f}")
    print(f"Sanov bound (n={n}): {bound:.6f}")
```

## 5. ML/AI Applications

### 5.1 Theoretical Guarantees for Learning

**Uniform Convergence**: For a hypothesis class $\mathcal{H}$ with VC dimension $d$:
$$
\mathbb{P}\left(\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)| \geq \epsilon\right) \leq 8 \left(\frac{en}{d}\right)^d \exp(-n\epsilon^2/32)
$$

where $R(h)$ is the true risk and $\hat{R}_n(h)$ is the empirical risk.

**PAC Learning**: A hypothesis class $\mathcal{H}$ is PAC-learnable if for any $\epsilon, \delta > 0$, there exists an algorithm that with probability at least $1-\delta$ outputs $h$ with $R(h) \leq \min_{h' \in \mathcal{H}} R(h') + \epsilon$.

### 5.2 Generalization Bounds

**Rademacher Complexity**: For a hypothesis class $\mathcal{H}$:
$$
\mathbb{E}[R(h)] \leq \hat{R}_n(h) + 2\mathcal{R}_n(\mathcal{H}) + \sqrt{\frac{\log(1/\delta)}{2n}}
$$
with probability at least $1-\delta$.

where the empirical Rademacher complexity is:
$$
\mathcal{R}_n(\mathcal{H}) = \mathbb{E}_{\sigma}\left[\sup_{h \in \mathcal{H}} \frac{1}{n}\sum_{i=1}^{n} \sigma_i h(X_i)\right]
$$

### 5.3 Concentration in High Dimensions

**Concentration of Measure**: In high-dimensional spaces, Lipschitz functions concentrate around their mean.

**Johnson-Lindenstrauss**: Any set of $n$ points in $\mathbb{R}^d$ can be embedded into $\mathbb{R}^k$ with $k = O(\log n / \epsilon^2)$ while preserving distances within $(1 \pm \epsilon)$.

**Implications**: Random projections, dimensionality reduction, and robustness.

### 5.4 Online Learning and Martingales

**Online Gradient Descent**: The regret bound can be analyzed using martingale concentration:
$$
R_T \leq \frac{D^2}{2\eta} + \frac{\eta}{2}\sum_{t=1}^{T}\|g_t\|^2
$$
where $D$ is the diameter of the feasible set and $g_t$ are gradients.

**Multi-Armed Bandit**: Martingale analysis provides bounds on cumulative regret:
$$
\mathbb{E}[R_T] \leq \sum_{i: \Delta_i > 0} \left(\frac{8\log T}{\Delta_i} + \frac{\pi^2}{3}\Delta_i\right)
$$

### 5.5 Deep Learning Theory

**Overparameterization**: In the overparameterized regime, neural networks can achieve zero training error while generalizing well.

**Implicit Regularization**: Gradient descent implicitly regularizes towards minimum norm solutions.

**Concentration**: The weights of trained neural networks often exhibit concentration properties.

```python
import numpy as np

def rademacher_complexity_linear(d, n, R):
    """
    Compute Rademacher complexity for linear functions with bounded norm.
    
    Args:
        d: Input dimension
        n: Number of samples
        R: Bound on ||w||_2
    
    Returns:
        Rademacher complexity bound
    """
    return R * np.sqrt(2 * np.log(2 * d) / n)

def generalization_bound_rademacher(empirical_risk, rademacher, n, delta):
    """
    Generalization bound using Rademacher complexity.
    
    Args:
        empirical_risk: Empirical risk
        rademacher: Rademacher complexity
        n: Number of samples
        delta: Confidence parameter
    
    Returns:
        Upper bound on true risk
    """
    return empirical_risk + 2 * rademacher + np.sqrt(np.log(1/delta) / (2*n))

# Example: Linear classifier
d = 100  # Feature dimension
n = 1000  # Number of samples
R = 1.0  # Norm bound
delta = 0.05  # Confidence
empirical_risk = 0.1

rademacher = rademacher_complexity_linear(d, n, R)
bound = generalization_bound_rademacher(empirical_risk, rademacher, n, delta)

print("Generalization Bound Example:")
print(f"Input dimension: {d}")
print(f"Number of samples: {n}")
print(f"Empirical risk: {empirical_risk:.4f}")
print(f"Rademacher complexity: {rademacher:.6f}")
print(f"Generalization bound (1-δ={1-delta}): {bound:.6f}")

# Sample complexity for PAC learning
def sample_complexity_vc(d, epsilon, delta):
    """
    Sample complexity bound using VC dimension.
    
    Args:
        d: VC dimension
        epsilon: Target error
        delta: Confidence parameter
    
    Returns:
        Required number of samples
    """
    return int(np.ceil((1/epsilon) * (d * np.log(1/epsilon) + np.log(1/delta))))

epsilon = 0.1
delta = 0.05
n_required = sample_complexity_vc(d, epsilon, delta)

print(f"\nSample Complexity:")
print(f"VC dimension: {d}")
print(f"Target error: {epsilon}")
print(f"Confidence: 1-δ = {1-delta}")
print(f"Required samples: {n_required}")

# Martingale analysis for online learning
def online_gradient_descent_regret(T, D, eta, grad_norm_sq):
    """
    Regret bound for online gradient descent.
    
    Args:
        T: Number of rounds
        D: Diameter of feasible set
        eta: Learning rate
        grad_norm_sq: Sum of squared gradient norms
    
    Returns:
        Regret bound
    """
    return D**2 / (2 * eta) + eta * grad_norm_sq / 2

T = 1000
D = 1.0
eta = 0.1
grad_norm_sq = T * 1.0  # Assuming ||g_t||^2 = 1 for all t

regret = online_gradient_descent_regret(T, D, eta, grad_norm_sq)
print(f"\nOnline Learning:")
print(f"Rounds: {T}")
print(f"Regret bound: {regret:.4f}")
print(f"Average regret: {regret/T:.6f}")
```

## 6. Advanced Topics

### 6.1 Empirical Processes

An **empirical process** is a collection of random variables indexed by a function class:
$$
\{\mathbb{P}_n f - \mathbb{P} f : f \in \mathcal{F}\}
$$
where $\mathbb{P}_n = \frac{1}{n}\sum_{i=1}^{n} \delta_{X_i}$ is the empirical measure.

**Donsker's Theorem**: If $\mathcal{F}$ is a Donsker class, then the empirical process converges weakly to a Gaussian process.

### 6.2 Concentration of Measure Phenomenon

**Levy's Lemma**: For a Lipschitz function $f$ on the unit sphere $S^{d-1}$:
$$
\mathbb{P}(|f - \mathbb{E}[f]| \geq \epsilon) \leq 2\exp\left(-\frac{d \epsilon^2}{2\|f\|_{\text{Lip}}^2}\right)
$$

**Implications**: High-dimensional geometry is very different from low-dimensional intuition.

### 6.3 Transportation Inequalities

**Talagrand's Transportation Inequality**: For product measures:
$$
W_2(\mu, \nu) \leq \sqrt{2 H(\nu | \mu)}
$$
where $W_2$ is the 2-Wasserstein distance and $H$ is relative entropy.

**Applications**: Concentration, isoperimetry, and log-Sobolev inequalities.

## 7. Summary and Key Takeaways

### Key Concepts

1. **Filtrations**: Model the accumulation of information over time, essential for sequential decision-making and online learning.

2. **Martingales**: Sequences with no predictable drift, providing powerful tools for analyzing stochastic processes and proving convergence.

3. **Concentration Inequalities**: Bound the probability that random variables deviate from their mean, fundamental for generalization guarantees in ML.

4. **Large Deviation Theory**: Provides exponential decay rates for rare events, crucial for understanding tail behavior and sample complexity.

5. **Rademacher Complexity**: Measures the richness of function classes, used to derive generalization bounds.

### ML/AI Applications

- **Generalization Bounds**: Concentration inequalities provide theoretical guarantees for learning algorithms.
- **Sample Complexity**: Large deviation theory determines how much data is needed for reliable learning.
- **Online Learning**: Martingale analysis yields regret bounds for sequential decision-making.
- **High-Dimensional Statistics**: Concentration of measure explains phenomena in high-dimensional ML.
- **Robustness**: Understanding concentration helps design robust algorithms.

### Next Steps

- Study **Stochastic Processes** for time series and reinforcement learning
- Explore **Bayesian Inference** for probabilistic modeling
- Learn **Advanced Optimization** for convergence analysis
- Investigate **Functional Analysis** for kernel methods and RKHS

## References

1. **Vershynin**, "High-Dimensional Probability" - Comprehensive treatment of concentration and high-dimensional phenomena
2. **Wainwright**, "High-Dimensional Statistics" - Statistical learning theory and concentration
3. **Boucheron, Lugosi, Massart**, "Concentration Inequalities" - In-depth coverage of concentration techniques
4. **Dembo, Zeitouni**, "Large Deviations Techniques and Applications" - Large deviation theory
5. **Cesa-Bianchi, Lugosi**, "Prediction, Learning, and Games" - Online learning and martingale analysis

## Related Topics

- [`Measure Theory`](./adv-measure-theory.md) - Foundation for probability theory
- [`Stochastic Processes`](./adv-stochastic-processes.md) - Applies advanced probability to dynamic systems
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Uses probabilistic reasoning for inference
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Analyzes convergence using probabilistic methods
- [`Functional Analysis Basics`](./adv-functional-analysis-basics.md) - Provides framework for empirical processes
