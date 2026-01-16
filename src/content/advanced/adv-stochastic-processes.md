---
title: Stochastic Processes
description: Comprehensive coverage of Markov chains, Poisson processes, Brownian motion, and stochastic differential equations with applications to reinforcement learning and time series analysis.
readingTime: 6 hours
prerequisites:
  - adv-advanced-probability
  - adv-measure-theory
  - int-probability-distributions
---

# Stochastic Processes

Stochastic processes model systems that evolve randomly over time. They are fundamental to understanding sequential decision-making, time series data, and dynamic systems in machine learning and AI. This topic covers Markov chains, Poisson processes, Brownian motion, and stochastic differential equations—the mathematical backbone of reinforcement learning, financial modeling, and many other ML applications.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand Markov chains and their properties
- Analyze Poisson processes and counting processes
- Work with Brownian motion and its properties
- Solve stochastic differential equations
- Apply stochastic processes to reinforcement learning and time series analysis

## 1. Markov Chains

### 1.1 Definition and Basic Properties

A **Markov chain** is a stochastic process $\{X_t\}_{t \geq 0}$ with the **Markov property**:
$$
\mathbb{P}(X_{t+1} = x_{t+1} | X_t = x_t, X_{t-1} = x_{t-1}, \ldots, X_0 = x_0) = \mathbb{P}(X_{t+1} = x_{t+1} | X_t = x_t)
$$

**Interpretation**: The future depends only on the present, not on the past.

### 1.2 Transition Probabilities

For a discrete-time Markov chain with state space $\mathcal{S}$:

- **One-step transition probability**: $P_{ij} = \mathbb{P}(X_{t+1} = j | X_t = i)$
- **Transition matrix**: $P = [P_{ij}]_{i,j \in \mathcal{S}}$
- **n-step transition probability**: $P_{ij}^{(n)} = \mathbb{P}(X_{t+n} = j | X_t = i) = (P^n)_{ij}$

**Chapman-Kolmogorov equations**:
$$
P_{ij}^{(m+n)} = \sum_{k \in \mathcal{S}} P_{ik}^{(m)} P_{kj}^{(n)}
$$

### 1.3 Classification of States

**Communicating states**: States $i$ and $j$ communicate if $i \leftrightarrow j$ (both $i \to j$ and $j \to i$).

**Irreducible chain**: All states communicate with each other.

**Period**: $d(i) = \gcd\{n \geq 1 : P_{ii}^{(n)} > 0\}$

- **Aperiodic**: $d(i) = 1$
- **Periodic**: $d(i) > 1$

**Recurrent vs. Transient**:
- **Recurrent**: State $i$ is visited infinitely often with probability 1
- **Transient**: State $i$ is visited only finitely many times

**Positive recurrent vs. Null recurrent**:
- **Positive recurrent**: Expected return time is finite
- **Null recurrent**: Expected return time is infinite

### 1.4 Stationary Distribution

A probability distribution $\pi = (\pi_i)_{i \in \mathcal{S}}$ is **stationary** if:
$$
\pi_j = \sum_{i \in \mathcal{S}} \pi_i P_{ij} \quad \text{for all } j \in \mathcal{S}
$$
or in matrix form: $\pi P = \pi$

**Existence**: Every finite irreducible Markov chain has a unique stationary distribution.

**Convergence**: For an irreducible, aperiodic Markov chain:
$$
\lim_{n \to \infty} P_{ij}^{(n)} = \pi_j \quad \text{for all } i, j \in \mathcal{S}
$$

```python
import numpy as np

class MarkovChain:
    """
    Discrete-time Markov chain implementation.
    """
    
    def __init__(self, transition_matrix, states=None):
        """
        Initialize Markov chain.
        
        Args:
            transition_matrix: Transition probability matrix
            states: List of state names (optional)
        """
        self.P = np.array(transition_matrix)
        self.states = states if states is not None else list(range(len(self.P)))
        self.n_states = len(self.P)
        
        # Validate transition matrix
        if not np.allclose(self.P.sum(axis=1), 1.0):
            raise ValueError("Rows of transition matrix must sum to 1")
    
    def n_step_transition(self, n):
        """Compute n-step transition matrix."""
        return np.linalg.matrix_power(self.P, n)
    
    def stationary_distribution(self, max_iter=1000, tol=1e-10):
        """
        Compute stationary distribution using power iteration.
        
        Returns:
            Stationary distribution vector
        """
        pi = np.ones(self.n_states) / self.n_states
        
        for _ in range(max_iter):
            pi_new = pi @ self.P
            if np.linalg.norm(pi_new - pi) < tol:
                break
            pi = pi_new
        
        return pi
    
    def simulate(self, initial_state, n_steps):
        """
        Simulate the Markov chain.
        
        Args:
            initial_state: Starting state index
            n_steps: Number of steps to simulate
        
        Returns:
            List of visited states
        """
        states = [initial_state]
        current_state = initial_state
        
        for _ in range(n_steps):
            next_state = np.random.choice(
                self.n_states,
                p=self.P[current_state]
            )
            states.append(next_state)
            current_state = next_state
        
        return states
    
    def is_irreducible(self):
        """Check if the Markov chain is irreducible."""
        # Check if all states communicate
        n_step = self.n_step_transition(self.n_states)
        return np.all(n_step > 0)
    
    def is_aperiodic(self):
        """Check if the Markov chain is aperiodic."""
        # Simplified check: if diagonal entries are positive, chain is aperiodic
        return np.all(np.diag(self.P) > 0)

# Example: Weather model
transition_matrix = [
    [0.7, 0.3],  # Sunny -> [Sunny, Rainy]
    [0.4, 0.6]   # Rainy -> [Sunny, Rainy]
]

mc = MarkovChain(transition_matrix, states=['Sunny', 'Rainy'])

print("Weather Markov Chain:")
print("Transition Matrix:")
print(mc.P)

print("\nStationary Distribution:")
pi = mc.stationary_distribution()
for state, prob in zip(mc.states, pi):
    print(f"  {state}: {prob:.4f}")

print("\n3-step Transition Matrix:")
print(mc.n_step_transition(3))

print("\nSimulation (10 steps starting from Sunny):")
simulation = mc.simulate(initial_state=0, n_steps=10)
print([mc.states[s] for s in simulation])

print(f"\nIrreducible: {mc.is_irreducible()}")
print(f"Aperiodic: {mc.is_aperiodic()}")
```

### 1.5 Continuous-Time Markov Chains

A **continuous-time Markov chain** $\{X_t\}_{t \geq 0}$ with state space $\mathcal{S}$ has:

- **Transition rates**: $q_{ij}$ for $i \neq j$, where $q_{ij} = \lim_{h \to 0} \frac{\mathbb{P}(X_{t+h} = j | X_t = i)}{h}$
- **Rate matrix** (generator matrix): $Q = [q_{ij}]$ where $q_{ii} = -\sum_{j \neq i} q_{ij}$

**Transition probabilities**: $P(t) = e^{Qt}$ where $P_{ij}(t) = \mathbb{P}(X_t = j | X_0 = i)$

**Kolmogorov equations**:
- **Forward**: $\frac{d}{dt}P(t) = P(t)Q$
- **Backward**: $\frac{d}{dt}P(t) = QP(t)$

## 2. Poisson Processes

### 2.1 Definition

A **Poisson process** $\{N(t)\}_{t \geq 0}$ with rate $\lambda > 0$ is a counting process satisfying:

1. $N(0) = 0$
2. **Independent increments**: $N(t) - N(s)$ is independent of $\{N(u) : u \leq s\}$ for $s < t$
3. **Stationary increments**: $N(t) - N(s) \sim \text{Poisson}(\lambda(t-s))$ for $s < t$
4. $N(t)$ is right-continuous with left limits

### 2.2 Properties

**Distribution**: $N(t) \sim \text{Poisson}(\lambda t)$, so:
$$
\mathbb{P}(N(t) = k) = \frac{e^{-\lambda t}(\lambda t)^k}{k!}
$$

**Inter-arrival times**: Let $T_1, T_2, \ldots$ be the times between events. Then $T_i \sim \text{Exponential}(\lambda)$ i.i.d.

**Arrival times**: $S_n = T_1 + \cdots + T_n \sim \text{Gamma}(n, \lambda)$

**Conditional distribution**: Given $N(t) = n$, the arrival times $S_1, \ldots, S_n$ are distributed as order statistics of $n$ i.i.d. Uniform$(0, t)$ random variables.

### 2.3 Non-Homogeneous Poisson Processes

A **non-homogeneous Poisson process** has rate function $\lambda(t)$:
$$
\mathbb{P}(N(t) - N(s) = k) = \frac{e^{-\int_s^t \lambda(u) du}\left(\int_s^t \lambda(u) du\right)^k}{k!}
$$

**Mean function**: $m(t) = \mathbb{E}[N(t)] = \int_0^t \lambda(u) du$

### 2.4 Compound Poisson Processes

A **compound Poisson process** is:
$$
X(t) = \sum_{i=1}^{N(t)} Y_i
$$
where $\{N(t)\}$ is a Poisson process and $\{Y_i\}$ are i.i.d. random variables independent of $\{N(t)\}$.

**Moments**:
- $\mathbb{E}[X(t)] = \lambda t \mathbb{E}[Y_1]$
- $\text{Var}(X(t)) = \lambda t \mathbb{E}[Y_1^2]$

```python
import numpy as np

class PoissonProcess:
    """
    Poisson process implementation.
    """
    
    def __init__(self, rate):
        """
        Initialize Poisson process.
        
        Args:
            rate: Rate parameter λ > 0
        """
        self.rate = rate
    
    def sample_inter_arrival(self, n):
        """
        Sample n inter-arrival times (Exponential distribution).
        """
        return np.random.exponential(1/self.rate, n)
    
    def sample_arrival_times(self, n):
        """
        Sample n arrival times (Gamma distribution).
        """
        inter_arrivals = self.sample_inter_arrival(n)
        return np.cumsum(inter_arrivals)
    
    def sample_count(self, t):
        """
        Sample N(t) ~ Poisson(λt).
        """
        return np.random.poisson(self.rate * t)
    
    def sample_path(self, t_max):
        """
        Sample a complete path up to time t_max.
        
        Returns:
            arrival_times: Array of arrival times
            counts: Array of counts at each arrival
        """
        n = self.sample_count(t_max)
        arrival_times = self.sample_arrival_times(n)
        arrival_times = arrival_times[arrival_times <= t_max]
        counts = np.arange(1, len(arrival_times) + 1)
        return arrival_times, counts

class NonHomogeneousPoissonProcess:
    """
    Non-homogeneous Poisson process implementation.
    """
    
    def __init__(self, rate_function):
        """
        Initialize with rate function λ(t).
        
        Args:
            rate_function: Function λ(t) returning rate at time t
        """
        self.rate_function = rate_function
    
    def mean_function(self, t):
        """Compute mean function m(t) = ∫₀ᵗ λ(u) du."""
        # Numerical integration
        u = np.linspace(0, t, 1000)
        return np.trapz(self.rate_function(u), u)
    
    def sample_thinning(self, t_max, lambda_max):
        """
        Sample using thinning algorithm.
        
        Args:
            t_max: Maximum time
            lambda_max: Upper bound on rate function
        """
        arrival_times = []
        t = 0
        
        while t < t_max:
            # Sample from homogeneous Poisson process with rate lambda_max
            inter_arrival = np.random.exponential(1/lambda_max)
            t += inter_arrival
            
            if t > t_max:
                break
            
            # Accept with probability λ(t)/λ_max
            acceptance_prob = self.rate_function(t) / lambda_max
            if np.random.random() < acceptance_prob:
                arrival_times.append(t)
        
        return np.array(arrival_times)

# Example: Poisson process
np.random.seed(42)
rate = 2.0
pp = PoissonProcess(rate)

print("Poisson Process (λ = 2.0):")
print(f"Expected count at t=5: {rate * 5:.2f}")
print(f"Sample count at t=5: {pp.sample_count(5)}")

print("\nFirst 10 inter-arrival times:")
inter_arrivals = pp.sample_inter_arrival(10)
print(inter_arrivals)

print("\nFirst 10 arrival times:")
arrival_times = pp.sample_arrival_times(10)
print(arrival_times)

# Example: Non-homogeneous Poisson process
def rate_function(t):
    """Example rate function: λ(t) = 2 + sin(t)"""
    return 2 + np.sin(t)

nhpp = NonHomogeneousPoissonProcess(rate_function)
lambda_max = 3.0  # Upper bound on rate function

print("\nNon-Homogeneous Poisson Process:")
print(f"Mean at t=10: {nhpp.mean_function(10):.4f}")

arrival_times_nh = nhpp.sample_thinning(10, lambda_max)
print(f"Number of arrivals in [0,10]: {len(arrival_times_nh)}")
print(f"Arrival times: {arrival_times_nh}")
```

## 3. Brownian Motion

### 3.1 Definition

**Brownian motion** (Wiener process) $\{W_t\}_{t \geq 0}$ is a continuous-time stochastic process with:

1. $W_0 = 0$ almost surely
2. **Independent increments**: $W_t - W_s$ is independent of $\{W_u : u \leq s\}$ for $s < t$
3. **Gaussian increments**: $W_t - W_s \sim \mathcal{N}(0, t-s)$ for $s < t$
4. **Continuous paths**: $t \mapsto W_t$ is almost surely continuous

### 3.2 Properties

**Distribution**: $W_t \sim \mathcal{N}(0, t)$

**Covariance**: $\text{Cov}(W_s, W_t) = \min(s, t)$

**Scaling**: For any $c > 0$, $\{c^{-1/2} W_{c^2 t}\}_{t \geq 0}$ is also a Brownian motion (self-similarity).

**Time inversion**: $\{t W_{1/t}\}_{t > 0}$ with $W_0 = 0$ is a Brownian motion.

**Reflection principle**: For $a > 0$:
$$
\mathbb{P}(\max_{0 \leq s \leq t} W_s \geq a) = 2\mathbb{P}(W_t \geq a) = 2(1 - \Phi(a/\sqrt{t}))
$$

### 3.3 Geometric Brownian Motion

**Geometric Brownian motion** is:
$$
S_t = S_0 \exp\left(\mu t + \sigma W_t\right)
$$

**Properties**:
- $\mathbb{E}[S_t] = S_0 e^{\mu t + \sigma^2 t/2}$
- $\text{Var}(S_t) = S_0^2 e^{2\mu t + \sigma^2 t}(e^{\sigma^2 t} - 1)$

**Application**: Stock price modeling in the Black-Scholes model.

```python
import numpy as np
from scipy.stats import norm

class BrownianMotion:
    """
    Brownian motion implementation.
    """
    
    def __init__(self):
        """Initialize Brownian motion."""
        pass
    
    def sample_path(self, t_max, n_steps):
        """
        Sample a Brownian motion path.
        
        Args:
            t_max: Maximum time
            n_steps: Number of time steps
        
        Returns:
            times: Array of time points
            values: Array of Brownian motion values
        """
        dt = t_max / n_steps
        increments = np.random.normal(0, np.sqrt(dt), n_steps)
        values = np.concatenate([[0], np.cumsum(increments)])
        times = np.linspace(0, t_max, n_steps + 1)
        return times, values
    
    def sample_multi_path(self, t_max, n_steps, n_paths):
        """
        Sample multiple Brownian motion paths.
        """
        dt = t_max / n_steps
        increments = np.random.normal(0, np.sqrt(dt), (n_paths, n_steps))
        values = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
        times = np.linspace(0, t_max, n_steps + 1)
        return times, values

class GeometricBrownianMotion:
    """
    Geometric Brownian motion implementation.
    """
    
    def __init__(self, mu, sigma):
        """
        Initialize GBM.
        
        Args:
            mu: Drift parameter
            sigma: Volatility parameter
        """
        self.mu = mu
        self.sigma = sigma
    
    def sample_path(self, S0, t_max, n_steps):
        """
        Sample a GBM path.
        
        Args:
            S0: Initial value
            t_max: Maximum time
            n_steps: Number of time steps
        
        Returns:
            times: Array of time points
            values: Array of GBM values
        """
        dt = t_max / n_steps
        times = np.linspace(0, t_max, n_steps + 1)
        
        # Generate Brownian motion increments
        dW = np.random.normal(0, np.sqrt(dt), n_steps)
        
        # Compute GBM path using exact solution
        W = np.concatenate([[0], np.cumsum(dW)])
        values = S0 * np.exp(self.mu * times + self.sigma * W)
        
        return times, values
    
    def expected_value(self, S0, t):
        """Compute expected value E[S_t]."""
        return S0 * np.exp(self.mu * t + self.sigma**2 * t / 2)
    
    def variance(self, S0, t):
        """Compute variance Var(S_t)."""
        mean = self.expected_value(S0, t)
        return mean**2 * (np.exp(self.sigma**2 * t) - 1)

# Example: Brownian motion
np.random.seed(42)
bm = BrownianMotion()

print("Brownian Motion:")
times, values = bm.sample_path(t_max=1, n_steps=100)
print(f"Final value at t=1: {values[-1]:.4f}")
print(f"Expected value at t=1: {0:.4f}")
print(f"Standard deviation at t=1: {np.sqrt(1):.4f}")

# Reflection principle
def max_brownian_probability(a, t):
    """
    P(max_{0≤s≤t} W_s ≥ a) using reflection principle.
    """
    return 2 * (1 - norm.cdf(a / np.sqrt(t)))

print(f"\nReflection Principle:")
print(f"P(max W_s ≥ 2 for s ∈ [0,1]): {max_brownian_probability(2, 1):.6f}")
print(f"P(W_1 ≥ 2): {1 - norm.cdf(2):.6f}")

# Example: Geometric Brownian Motion
gbm = GeometricBrownianMotion(mu=0.1, sigma=0.2)
S0 = 100
t_max = 1

print(f"\nGeometric Brownian Motion (μ={gbm.mu}, σ={gbm.sigma}):")
times, values = gbm.sample_path(S0, t_max, n_steps=252)  # Trading days
print(f"Initial value: {S0}")
print(f"Final value: {values[-1]:.2f}")
print(f"Expected value at t=1: {gbm.expected_value(S0, 1):.2f}")
print(f"Standard deviation at t=1: {np.sqrt(gbm.variance(S0, 1)):.2f}")
```

## 4. Stochastic Differential Equations

### 4.1 Itô Calculus

**Itô integral**: For a process $X_t$ adapted to filtration $\{\mathcal{F}_t\}$:
$$
I_t = \int_0^t X_s dW_s = \lim_{n \to \infty} \sum_{i=0}^{n-1} X_{t_i}(W_{t_{i+1}} - W_{t_i})
$$

**Itô's Lemma**: If $f(t, W_t)$ is twice differentiable in $W$ and once in $t$, then:
$$
df(t, W_t) = \frac{\partial f}{\partial t} dt + \frac{\partial f}{\partial W} dW_t + \frac{1}{2}\frac{\partial^2 f}{\partial W^2} dt
$$

**Key difference from ordinary calculus**: The term $\frac{1}{2}\frac{\partial^2 f}{\partial W^2} dt$ appears due to the quadratic variation of Brownian motion.

### 4.2 Stochastic Differential Equations

A **stochastic differential equation** (SDE) has the form:
$$
dX_t = \mu(t, X_t) dt + \sigma(t, X_t) dW_t
$$

where:
- $\mu(t, X_t)$ is the drift term
- $\sigma(t, X_t)$ is the diffusion term
- $W_t$ is Brownian motion

**Existence and uniqueness**: If $\mu$ and $\sigma$ satisfy Lipschitz and growth conditions, there exists a unique strong solution.

### 4.3 Common SDEs

**Ornstein-Uhlenbeck process** (mean-reverting):
$$
dX_t = \theta(\mu - X_t) dt + \sigma dW_t
$$

Solution:
$$
X_t = X_0 e^{-\theta t} + \mu(1 - e^{-\theta t}) + \sigma \int_0^t e^{-\theta(t-s)} dW_s
$$

**Black-Scholes SDE** (geometric Brownian motion):
$$
dS_t = \mu S_t dt + \sigma S_t dW_t
$$

Solution:
$$
S_t = S_0 \exp\left((\mu - \sigma^2/2)t + \sigma W_t\right)
$$

### 4.4 Numerical Methods

**Euler-Maruyama method**: Discretize time $t_0, t_1, \ldots, t_n$ with step size $\Delta t$:
$$
X_{k+1} = X_k + \mu(t_k, X_k) \Delta t + \sigma(t_k, X_k) \Delta W_k
$$
where $\Delta W_k = W_{t_{k+1}} - W_{t_k} \sim \mathcal{N}(0, \Delta t)$

**Milstein method** (better accuracy):
$$
X_{k+1} = X_k + \mu \Delta t + \sigma \Delta W_k + \frac{1}{2}\sigma \frac{\partial \sigma}{\partial X}((\Delta W_k)^2 - \Delta t)
$$

```python
import numpy as np

class SDESolver:
    """
    Stochastic differential equation solver.
    """
    
    def __init__(self, mu_func, sigma_func):
        """
        Initialize SDE solver.
        
        Args:
            mu_func: Drift function μ(t, X)
            sigma_func: Diffusion function σ(t, X)
        """
        self.mu = mu_func
        self.sigma = sigma_func
    
    def euler_maruyama(self, X0, t_max, n_steps):
        """
        Solve SDE using Euler-Maruyama method.
        
        Args:
            X0: Initial value
            t_max: Maximum time
            n_steps: Number of time steps
        
        Returns:
            times: Array of time points
            values: Array of SDE solution values
        """
        dt = t_max / n_steps
        times = np.linspace(0, t_max, n_steps + 1)
        values = np.zeros(n_steps + 1)
        values[0] = X0
        
        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt))
            values[i+1] = values[i] + self.mu(times[i], values[i]) * dt + \
                         self.sigma(times[i], values[i]) * dW
        
        return times, values
    
    def milstein(self, X0, t_max, n_steps):
        """
        Solve SDE using Milstein method.
        """
        dt = t_max / n_steps
        times = np.linspace(0, t_max, n_steps + 1)
        values = np.zeros(n_steps + 1)
        values[0] = X0
        
        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt))
            sigma_val = self.sigma(times[i], values[i])
            
            # Numerical derivative of sigma
            epsilon = 1e-6
            sigma_deriv = (self.sigma(times[i], values[i] + epsilon) - sigma_val) / epsilon
            
            values[i+1] = values[i] + self.mu(times[i], values[i]) * dt + \
                         sigma_val * dW + 0.5 * sigma_val * sigma_deriv * (dW**2 - dt)
        
        return times, values

# Example: Ornstein-Uhlenbeck process
def ou_mu(t, x, theta=1.0, mu=0.0, sigma=0.2):
    """Drift for OU process."""
    return theta * (mu - x)

def ou_sigma(t, x, sigma=0.2):
    """Diffusion for OU process."""
    return sigma

np.random.seed(42)
sde = SDESolver(lambda t, x: ou_mu(t, x), lambda t, x: ou_sigma(t, x))

print("Ornstein-Uhlenbeck Process:")
times, values_em = sde.euler_maruyama(X0=1.0, t_max=10, n_steps=1000)
times, values_mil = sde.milstein(X0=1.0, t_max=10, n_steps=1000)

print(f"Initial value: 1.0")
print(f"Final value (Euler-Maruyama): {values_em[-1]:.4f}")
print(f"Final value (Milstein): {values_mil[-1]:.4f}")

# Example: Geometric Brownian Motion
def gbm_mu(t, x, mu=0.1):
    """Drift for GBM."""
    return mu * x

def gbm_sigma(t, x, sigma=0.2):
    """Diffusion for GBM."""
    return sigma * x

sde_gbm = SDESolver(lambda t, x: gbm_mu(t, x), lambda t, x: gbm_sigma(t, x))
times, values_gbm = sde_gbm.euler_maruyama(X0=100, t_max=1, n_steps=252)

print(f"\nGeometric Brownian Motion:")
print(f"Initial value: 100")
print(f"Final value: {values_gbm[-1]:.2f}")
```

## 5. ML/AI Applications

### 5.1 Reinforcement Learning

**Markov Decision Processes (MDPs)**: An MDP is a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ where:
- $\mathcal{S}$ is the state space
- $\mathcal{A}$ is the action space
- $P(s' | s, a)$ is the transition probability
- $R(s, a)$ is the reward function
- $\gamma \in [0, 1]$ is the discount factor

**Bellman Equation**:
$$
V^\pi(s) = \mathbb{E}_\pi\left[\sum_{t=0}^\infty \gamma^t R_t | S_0 = s\right] = \mathbb{E}_{a \sim \pi(\cdot|s)}\left[R(s, a) + \gamma V^\pi(S')\right]
$$

**Q-Learning**: Update rule:
$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]
$$

### 5.2 Time Series Analysis

**ARMA Models**: Autoregressive Moving Average models:
$$
X_t = c + \sum_{i=1}^p \phi_i X_{t-i} + \sum_{j=1}^q \theta_j \epsilon_{t-j} + \epsilon_t
$$
where $\epsilon_t$ is white noise.

**State Space Models**: Represent time series as latent Markov processes with observations:
$$
\begin{aligned}
x_t &= f(x_{t-1}, \theta) + \eta_t \quad \text{(state transition)} \\
y_t &= g(x_t, \theta) + \epsilon_t \quad \text{(observation)}
\end{aligned}
$$

**Kalman Filter**: Recursive algorithm for state estimation in linear Gaussian state space models.

### 5.3 Diffusion Models

**Forward Process**: Gradually add noise to data:
$$
q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I)
$$

**Reverse Process**: Learn to denoise:
$$
p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))
$$

**Training objective**: Minimize variational lower bound (ELBO).

### 5.4 Stochastic Optimization

**Stochastic Gradient Descent**: Update rule:
$$
\theta_{t+1} = \theta_t - \eta_t \nabla L(\theta_t; \xi_t)
$$
where $\xi_t$ is a random mini-batch.

**Convergence analysis**: Uses martingale theory and concentration inequalities.

```python
import numpy as np

class MarkovDecisionProcess:
    """
    Simple Markov Decision Process implementation.
    """
    
    def __init__(self, states, actions, transition_prob, rewards, gamma=0.9):
        """
        Initialize MDP.
        
        Args:
            states: List of states
            actions: List of actions
            transition_prob: Function P(s' | s, a)
            rewards: Function R(s, a)
            gamma: Discount factor
        """
        self.states = states
        self.actions = actions
        self.transition_prob = transition_prob
        self.rewards = rewards
        self.gamma = gamma
    
    def value_iteration(self, max_iter=1000, tol=1e-6):
        """
        Solve MDP using value iteration.
        
        Returns:
            Optimal value function V*
        """
        V = {s: 0 for s in self.states}
        
        for _ in range(max_iter):
            V_new = {}
            for s in self.states:
                max_value = -np.inf
                for a in self.actions:
                    # Expected value of taking action a in state s
                    expected_value = self.rewards(s, a)
                    for s_prime in self.states:
                        prob = self.transition_prob(s_prime, s, a)
                        expected_value += self.gamma * prob * V[s_prime]
                    max_value = max(max_value, expected_value)
                V_new[s] = max_value
            
            # Check convergence
            max_diff = max(abs(V_new[s] - V[s]) for s in self.states)
            if max_diff < tol:
                break
            
            V = V_new
        
        return V
    
    def policy_iteration(self, max_iter=1000, tol=1e-6):
        """
        Solve MDP using policy iteration.
        
        Returns:
            Optimal policy π* and value function V*
        """
        # Initialize random policy
        policy = {s: np.random.choice(self.actions) for s in self.states}
        
        for _ in range(max_iter):
            # Policy evaluation
            V = self._policy_evaluation(policy, tol=tol)
            
            # Policy improvement
            policy_stable = True
            for s in self.states:
                old_action = policy[s]
                best_action = None
                best_value = -np.inf
                
                for a in self.actions:
                    expected_value = self.rewards(s, a)
                    for s_prime in self.states:
                        prob = self.transition_prob(s_prime, s, a)
                        expected_value += self.gamma * prob * V[s_prime]
                    
                    if expected_value > best_value:
                        best_value = expected_value
                        best_action = a
                
                policy[s] = best_action
                if best_action != old_action:
                    policy_stable = False
            
            if policy_stable:
                break
        
        return policy, V
    
    def _policy_evaluation(self, policy, max_iter=1000, tol=1e-6):
        """Evaluate a given policy."""
        V = {s: 0 for s in self.states}
        
        for _ in range(max_iter):
            V_new = {}
            for s in self.states:
                a = policy[s]
                expected_value = self.rewards(s, a)
                for s_prime in self.states:
                    prob = self.transition_prob(s_prime, s, a)
                    expected_value += self.gamma * prob * V[s_prime]
                V_new[s] = expected_value
            
            max_diff = max(abs(V_new[s] - V[s]) for s in self.states)
            if max_diff < tol:
                break
            
            V = V_new
        
        return V

# Example: Grid world MDP
states = [(i, j) for i in range(3) for j in range(3)]
actions = ['up', 'down', 'left', 'right']

def transition_prob(s_prime, s, a):
    """Deterministic transitions with boundary conditions."""
    i, j = s
    if a == 'up':
        s_next = (max(0, i-1), j)
    elif a == 'down':
        s_next = (min(2, i+1), j)
    elif a == 'left':
        s_next = (i, max(0, j-1))
    else:  # right
        s_next = (i, min(2, j+1))
    
    return 1.0 if s_prime == s_next else 0.0

def rewards(s, a):
    """Reward function: -1 for each step, 0 for goal state."""
    if s == (2, 2):  # Goal state
        return 0
    return -1

mdp = MarkovDecisionProcess(states, actions, transition_prob, rewards, gamma=0.9)

print("Grid World MDP:")
print("States:", len(states))
print("Actions:", actions)

V_star = mdp.value_iteration()
print("\nOptimal Value Function:")
for i in range(3):
    for j in range(3):
        print(f"{V_star[(i,j)]:6.2f}", end=" ")
    print()

policy_star, V_star_pi = mdp.policy_iteration()
print("\nOptimal Policy:")
for i in range(3):
    for j in range(3):
        print(f"{policy_star[(i,j)]:4s}", end=" ")
    print()
```

## 6. Advanced Topics

### 6.1 Martingale Problems

**Martingale problem**: Given an operator $\mathcal{L}$, find a process $X_t$ such that for all $f$ in a suitable class:
$$
M_t^f = f(X_t) - f(X_0) - \int_0^t \mathcal{L}f(X_s) ds
$$
is a martingale.

**Stroock-Varadhan theory**: Existence and uniqueness of solutions to martingale problems.

### 6.2 Lévy Processes

A **Lévy process** is a stochastic process with stationary independent increments and stochastically continuous paths.

**Lévy-Khintchine formula**: Characteristic function:
$$
\mathbb{E}[e^{i\theta X_t}] = \exp\left(t\left[i\gamma\theta - \frac{\sigma^2\theta^2}{2} + \int_{\mathbb{R}\setminus\{0\}}(e^{i\theta x} - 1 - i\theta x\mathbb{1}_{|x|<1})\nu(dx)\right]\right)
$$

### 6.3 Jump Processes

**Poisson jump process**: Combines diffusion and jumps:
$$
dX_t = \mu dt + \sigma dW_t + J_t dN_t
$$
where $N_t$ is a Poisson process and $J_t$ are jump sizes.

## 7. Summary and Key Takeaways

### Key Concepts

1. **Markov Chains**: Discrete-time stochastic processes with the Markov property, fundamental for sequential decision-making and state estimation.

2. **Poisson Processes**: Counting processes with independent stationary increments, modeling arrival times and event occurrences.

3. **Brownian Motion**: Continuous-time Gaussian process with independent increments, the building block for stochastic calculus.

4. **Stochastic Differential Equations**: Differential equations driven by Brownian motion, modeling systems with random fluctuations.

5. **Itô Calculus**: Calculus for stochastic processes, with Itô's lemma as the chain rule.

### ML/AI Applications

- **Reinforcement Learning**: MDPs and value iteration for optimal decision-making
- **Time Series Analysis**: State space models and Kalman filtering for sequential data
- **Diffusion Models**: Forward and reverse diffusion processes for generative modeling
- **Stochastic Optimization**: SGD convergence analysis using martingale theory
- **Financial Modeling**: Option pricing using Brownian motion and SDEs

### Next Steps

- Study **Bayesian Inference** for probabilistic modeling
- Explore **Advanced Optimization** for understanding SGD dynamics
- Learn **Differential Equations** for neural ODEs and physics-informed ML
- Investigate **Graph Theory** for network-based ML

## References

1. **Norris**, "Markov Chains" - Comprehensive introduction to Markov chains
2. **Karlin, Taylor**, "A First Course in Stochastic Processes" - Classic textbook
3. **Øksendal**, "Stochastic Differential Equations" - SDEs and Itô calculus
4. **Shreve, Karatzas**, "Brownian Motion and Stochastic Calculus" - Advanced treatment
5. **Sutton, Barto**, "Reinforcement Learning: An Introduction" - MDPs and RL

## Related Topics

- [`Advanced Probability`](./adv-advanced-probability.md) - Foundation for stochastic processes
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Probabilistic modeling with sequential data
- [`Differential Equations`](./adv-differential-equations.md) - Related deterministic differential equations
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Stochastic optimization methods
- [`Measure Theory`](./adv-measure-theory.md) - Measure-theoretic foundations
