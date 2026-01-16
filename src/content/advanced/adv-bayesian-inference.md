---
title: Bayesian Inference
description: Advanced Bayesian methods including hierarchical models, MCMC techniques, variational inference, and Bayesian neural networks with applications to probabilistic programming and uncertainty quantification.
readingTime: 7 hours
prerequisites:
  - adv-measure-theory
  - adv-advanced-probability
  - int-statistical-inference
---

# Bayesian Inference

Bayesian inference provides a principled framework for updating beliefs in light of evidence. This topic covers advanced Bayesian methods including hierarchical models, Markov Chain Monte Carlo (MCMC) sampling, variational inference, and Bayesian neural networks—tools essential for probabilistic programming, uncertainty quantification, and robust decision-making in machine learning and AI.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand and implement Bayesian hierarchical models
- Apply MCMC methods including Metropolis-Hastings and Gibbs sampling
- Use variational inference for approximate Bayesian computation
- Implement Bayesian neural networks for uncertainty quantification
- Apply Bayesian methods to real-world ML problems

## 1. Bayesian Hierarchical Models

### 1.1 Foundation of Bayesian Inference

**Bayes' Theorem**: For parameters $\theta$ and data $X$:
$$
p(\theta | X) = \frac{p(X | \theta) p(\theta)}{p(X)} = \frac{p(X | \theta) p(\theta)}{\int p(X | \theta) p(\theta) d\theta}
$$

**Components**:
- **Prior**: $p(\theta)$ - Beliefs before seeing data
- **Likelihood**: $p(X | \theta)$ - Probability of data given parameters
- **Posterior**: $p(\theta | X)$ - Updated beliefs after seeing data
- **Evidence/Marginal Likelihood**: $p(X) = \int p(X | \theta) p(\theta) d\theta$

### 1.2 Hierarchical Models

**Hierarchical Bayesian models** (multi-level models) structure parameters at multiple levels, allowing partial pooling of information across groups.

**Two-level model**:
$$
\begin{aligned}
y_{ij} | \theta_j, \sigma^2 &\sim \mathcal{N}(\theta_j, \sigma^2) \quad \text{(Data level)} \\
\theta_j | \mu, \tau^2 &\sim \mathcal{N}(\mu, \tau^2) \quad \text{(Group level)} \\
\mu, \tau^2 &\sim p(\mu, \tau^2) \quad \text{(Hyperprior level)}
\end{aligned}
$$

**Key advantages**:
- **Partial pooling**: Balances complete pooling (all groups share parameters) and no pooling (each group has independent parameters)
- **Borrowing strength**: Information from all groups improves estimates for each group
- **Natural regularization**: Hierarchical structure acts as automatic regularization

### 1.3 Conjugate Priors

A prior $p(\theta)$ is **conjugate** to likelihood $p(X | \theta)$ if the posterior $p(\theta | X)$ is in the same family as the prior.

**Common conjugate pairs**:

| Likelihood | Conjugate Prior | Posterior |
|------------|----------------|-----------|
| Bernoulli | Beta | Beta |
| Binomial | Beta | Beta |
| Poisson | Gamma | Gamma |
| Normal (known variance) | Normal | Normal |
| Normal (known mean) | Inverse Gamma | Inverse Gamma |

**Example**: Bernoulli-Beta conjugate
$$
\begin{aligned}
X | \theta &\sim \text{Bernoulli}(\theta) \\
\theta &\sim \text{Beta}(\alpha, \beta) \\
\theta | X &\sim \text{Beta}(\alpha + \sum X_i, \beta + n - \sum X_i)
\end{aligned}
$$

```python
import numpy as np
from scipy.stats import beta, binom, norm, invgamma

class ConjugateInference:
    """
    Conjugate Bayesian inference for common models.
    """
    
    @staticmethod
    def bernoulli_beta(data, alpha_prior=1, beta_prior=1):
        """
        Bernoulli-Beta conjugate inference.
        
        Args:
            data: Array of 0/1 observations
            alpha_prior, beta_prior: Prior parameters
        
        Returns:
            Posterior Beta parameters
        """
        n = len(data)
        successes = np.sum(data)
        
        alpha_post = alpha_prior + successes
        beta_post = beta_prior + n - successes
        
        return alpha_post, beta_post
    
    @staticmethod
    def poisson_gamma(data, alpha_prior=1, beta_prior=1):
        """
        Poisson-Gamma conjugate inference.
        
        Args:
            data: Array of count observations
            alpha_prior, beta_prior: Prior parameters
        
        Returns:
            Posterior Gamma parameters
        """
        n = len(data)
        total = np.sum(data)
        
        alpha_post = alpha_prior + total
        beta_post = beta_prior + n
        
        return alpha_post, beta_post
    
    @staticmethod
    def normal_known_variance(data, mu_prior=0, sigma_prior_sq=1, sigma_sq=1):
        """
        Normal-Normal conjugate inference (known variance).
        
        Args:
            data: Array of observations
            mu_prior, sigma_prior_sq: Prior mean and variance
            sigma_sq: Known variance of data
        
        Returns:
            Posterior Normal parameters
        """
        n = len(data)
        sample_mean = np.mean(data)
        
        # Posterior precision
        precision_prior = 1 / sigma_prior_sq
        precision_data = n / sigma_sq
        precision_post = precision_prior + precision_data
        
        # Posterior mean
        mu_post = (precision_prior * mu_prior + precision_data * sample_mean) / precision_post
        sigma_post_sq = 1 / precision_post
        
        return mu_post, sigma_post_sq

# Example: Bernoulli-Beta inference
np.random.seed(42)
true_theta = 0.7
data = np.random.binomial(1, true_theta, size=100)

alpha_prior, beta_prior = 1, 1  # Uniform prior
alpha_post, beta_post = ConjugateInference.bernoulli_beta(data, alpha_prior, beta_prior)

print("Bernoulli-Beta Inference:")
print(f"True θ: {true_theta:.4f}")
print(f"Prior: Beta({alpha_prior}, {beta_prior})")
print(f"Posterior: Beta({alpha_post:.1f}, {beta_post:.1f})")
print(f"Posterior mean: {alpha_post / (alpha_post + beta_post):.4f}")
print(f"95% Credible Interval: [{beta.ppf(0.025, alpha_post, beta_post):.4f}, {beta.ppf(0.975, alpha_post, beta_post):.4f}]")

# Example: Normal-Normal inference
data_normal = np.random.normal(5, 2, size=50)
mu_prior, sigma_prior_sq = 0, 10  # Weakly informative prior
sigma_sq = 4  # Known variance

mu_post, sigma_post_sq = ConjugateInference.normal_known_variance(
    data_normal, mu_prior, sigma_prior_sq, sigma_sq
)

print(f"\nNormal-Normal Inference:")
print(f"Sample mean: {np.mean(data_normal):.4f}")
print(f"Prior: N({mu_prior}, {sigma_prior_sq})")
print(f"Posterior: N({mu_post:.4f}, {sigma_post_sq:.4f})")
print(f"95% Credible Interval: [{mu_post - 1.96*np.sqrt(sigma_post_sq):.4f}, {mu_post + 1.96*np.sqrt(sigma_post_sq):.4f}]")
```

### 1.4 Empirical Bayes

**Empirical Bayes** estimates hyperparameters from the data rather than specifying them a priori.

**Method**: Estimate hyperparameters by maximizing the marginal likelihood:
$$
\hat{\eta} = \arg\max_\eta p(X | \eta) = \arg\max_\eta \int p(X | \theta) p(\theta | \eta) d\theta
$$

**Example**: James-Stein estimator for normal means
$$
\hat{\theta}_i^{JS} = \left(1 - \frac{(k-2)\sigma^2}{\sum_{j=1}^k X_j^2}\right) X_i
$$
where $X_i \sim \mathcal{N}(\theta_i, \sigma^2)$.

## 2. MCMC Methods

### 2.1 Markov Chain Monte Carlo

**MCMC** generates samples from a target distribution $\pi(\theta)$ by constructing a Markov chain with $\pi$ as its stationary distribution.

**Key idea**: If we can simulate from a Markov chain that has $\pi$ as its stationary distribution, then samples from the chain (after burn-in) are approximately distributed according to $\pi$.

**Convergence diagnostics**:
- **Trace plots**: Visual inspection of chain mixing
- **Autocorrelation**: Measure of dependence between samples
- **Gelman-Rubin statistic**: Compare multiple chains
- **Effective sample size**: Number of independent samples equivalent

### 2.2 Metropolis-Hastings Algorithm

**Metropolis-Hastings (MH)** is a general MCMC algorithm for sampling from any target distribution.

**Algorithm**:
1. Initialize $\theta^{(0)}$
2. For $t = 1, 2, \ldots$:
   a. Sample proposal $\theta^* \sim q(\cdot | \theta^{(t-1)})$
   b. Compute acceptance probability:
      $$
      \alpha = \min\left(1, \frac{\pi(\theta^*) q(\theta^{(t-1)} | \theta^*)}{\pi(\theta^{(t-1)}) q(\theta^* | \theta^{(t-1)})}\right)
      $$
   c. Accept $\theta^{(t)} = \theta^*$ with probability $\alpha$, else $\theta^{(t)} = \theta^{(t-1)}$

**Key choices**:
- **Proposal distribution** $q(\theta' | \theta)$: Affects efficiency
- **Random walk MH**: $q(\theta' | \theta) = \mathcal{N}(\theta, \Sigma)$
- **Independence MH**: $q(\theta' | \theta) = q(\theta')$

**Tuning**: Adjust proposal variance to achieve optimal acceptance rate (≈ 0.234 for 1D, ≈ 0.234 for high-dimensional targets).

```python
import numpy as np

class MetropolisHastings:
    """
    Metropolis-Hastings MCMC sampler.
    """
    
    def __init__(self, log_target, proposal_sampler, proposal_density):
        """
        Initialize MH sampler.
        
        Args:
            log_target: Log of target distribution (up to constant)
            proposal_sampler: Function that samples proposal given current state
            proposal_density: Function that returns log proposal density
        """
        self.log_target = log_target
        self.proposal_sampler = proposal_sampler
        self.proposal_density = proposal_density
    
    def sample(self, initial_state, n_samples, burn_in=0):
        """
        Run MH sampler.
        
        Args:
            initial_state: Starting point
            n_samples: Number of samples to generate
            burn_in: Number of burn-in samples to discard
        
        Returns:
            Array of samples
        """
        samples = []
        current_state = initial_state
        current_log_target = self.log_target(current_state)
        
        for i in range(n_samples + burn_in):
            # Generate proposal
            proposal = self.proposal_sampler(current_state)
            proposal_log_target = self.log_target(proposal)
            
            # Compute acceptance probability
            log_alpha = (proposal_log_target + 
                         self.proposal_density(current_state, proposal) - 
                         current_log_target - 
                         self.proposal_density(proposal, current_state))
            
            alpha = min(1.0, np.exp(log_alpha))
            
            # Accept or reject
            if np.random.random() < alpha:
                current_state = proposal
                current_log_target = proposal_log_target
            
            # Store sample after burn-in
            if i >= burn_in:
                samples.append(current_state)
        
        return np.array(samples)

# Example: Sampling from a mixture of Gaussians
def log_mixture_gaussian(x, weights, means, stds):
    """Log density of Gaussian mixture."""
    log_densities = []
    for w, mu, sigma in zip(weights, means, stds):
        log_densities.append(np.log(w) + norm.logpdf(x, mu, sigma))
    return np.logaddexp.reduce(log_densities)

# Target: Mixture of two Gaussians
weights = [0.3, 0.7]
means = [-2, 3]
stds = [1, 0.5]

log_target = lambda x: log_mixture_gaussian(x, weights, means, stds)

# Random walk proposal
proposal_std = 2.0
proposal_sampler = lambda x: x + np.random.normal(0, proposal_std)
proposal_density = lambda x, y: norm.logpdf(x, loc=y, scale=proposal_std)

# Run MH
mh = MetropolisHastings(log_target, proposal_sampler, proposal_density)
samples = mh.sample(initial_state=0.0, n_samples=10000, burn_in=1000)

print("Metropolis-Hastings Sampling:")
print(f"Number of samples: {len(samples)}")
print(f"Sample mean: {np.mean(samples):.4f}")
print(f"Sample std: {np.std(samples):.4f}")
print(f"Acceptance rate: {np.mean(np.diff(samples) != 0):.4f}")

# Effective sample size (simplified)
def effective_sample_size(samples):
    """Compute effective sample size."""
    n = len(samples)
    acf = np.correlate(samples - np.mean(samples), samples - np.mean(samples), mode='full')
    acf = acf[n-1:] / acf[n-1]  # Normalize
    acf = acf[1:]  # Remove lag 0
    
    # Find first negative autocorrelation
    cutoff = np.argmax(acf < 0) if np.any(acf < 0) else len(acf)
    ess = n / (1 + 2 * np.sum(acf[:cutoff]))
    
    return ess

ess = effective_sample_size(samples)
print(f"Effective sample size: {ess:.0f}")
```

### 2.3 Gibbs Sampling

**Gibbs sampling** is a special case of MH where each parameter is sampled from its full conditional distribution.

**Algorithm** (for parameters $\theta = (\theta_1, \ldots, \theta_p)$):
1. Initialize $\theta^{(0)} = (\theta_1^{(0)}, \ldots, \theta_p^{(0)})$
2. For $t = 1, 2, \ldots$:
   - Sample $\theta_1^{(t)} \sim p(\theta_1 | \theta_2^{(t-1)}, \ldots, \theta_p^{(t-1)}, X)$
   - Sample $\theta_2^{(t)} \sim p(\theta_2 | \theta_1^{(t)}, \theta_3^{(t-1)}, \ldots, \theta_p^{(t-1)}, X)$
   - ...
   - Sample $\theta_p^{(t)} \sim p(\theta_p | \theta_1^{(t)}, \ldots, \theta_{p-1}^{(t)}, X)$

**Advantages**:
- No tuning required (no proposal distribution)
- Always accepted (acceptance rate = 1)

**Disadvantages**:
- Requires tractable full conditional distributions
- Can be slow for highly correlated parameters

### 2.4 Hamiltonian Monte Carlo (HMC)

**Hamiltonian Monte Carlo** uses physics-inspired dynamics to propose distant states with high acceptance probability.

**Hamiltonian dynamics**:
$$
\begin{aligned}
\frac{d\theta}{dt} &= \frac{\partial H}{\partial p} = p \\
\frac{dp}{dt} &= -\frac{\partial H}{\partial \theta} = -\nabla \log \pi(\theta)
\end{aligned}
$$
where $H(\theta, p) = -\log \pi(\theta) + \frac{1}{2}p^T M^{-1} p$ is the Hamiltonian.

**Algorithm**:
1. Sample momentum $p \sim \mathcal{N}(0, M)$
2. Simulate Hamiltonian dynamics for $L$ steps with step size $\epsilon$
3. Metropolis accept/reject step

**Advantages**:
- Explores target distribution more efficiently than random walk MH
- Handles high-dimensional distributions well

**Disadvantages**:
- Requires gradient computations
- Sensitive to tuning parameters ($\epsilon$, $L$, $M$)

```python
import numpy as np

class GibbsSampler:
    """
    Gibbs sampler for multivariate distributions.
    """
    
    def __init__(self, conditional_samplers):
        """
        Initialize Gibbs sampler.
        
        Args:
            conditional_samplers: List of functions, each samples one parameter
                                   given all others
        """
        self.conditional_samplers = conditional_samplers
    
    def sample(self, initial_state, n_samples, burn_in=0):
        """
        Run Gibbs sampler.
        
        Args:
            initial_state: Initial parameter vector
            n_samples: Number of samples to generate
            burn_in: Number of burn-in samples to discard
        
        Returns:
            Array of samples (n_samples x n_parameters)
        """
        n_params = len(initial_state)
        samples = []
        current_state = np.array(initial_state, dtype=float)
        
        for i in range(n_samples + burn_in):
            # Update each parameter in turn
            for j in range(n_params):
                current_state[j] = self.conditional_samplers[j](current_state, j)
            
            # Store sample after burn-in
            if i >= burn_in:
                samples.append(current_state.copy())
        
        return np.array(samples)

# Example: Bivariate normal
def bivariate_normal_conditional(state, idx, mu, Sigma):
    """
    Sample from conditional distribution of bivariate normal.
    p(x_i | x_j) ~ N(mu_i + Sigma_ij/Sigma_jj * (x_j - mu_j), 
                    Sigma_ii - Sigma_ij^2/Sigma_jj)
    """
    other_idx = 1 - idx
    mu_i = mu[idx]
    mu_j = mu[other_idx]
    Sigma_ii = Sigma[idx, idx]
    Sigma_ij = Sigma[idx, other_idx]
    Sigma_jj = Sigma[other_idx, other_idx]
    
    # Conditional mean and variance
    cond_mean = mu_i + Sigma_ij / Sigma_jj * (state[other_idx] - mu_j)
    cond_var = Sigma_ii - Sigma_ij**2 / Sigma_jj
    
    return np.random.normal(cond_mean, np.sqrt(cond_var))

# Parameters
mu = np.array([0, 0])
Sigma = np.array([[1, 0.8], [0.8, 1]])

# Conditional samplers
conditional_samplers = [
    lambda state, idx: bivariate_normal_conditional(state, idx, mu, Sigma),
    lambda state, idx: bivariate_normal_conditional(state, idx, mu, Sigma)
]

# Run Gibbs sampler
gibbs = GibbsSampler(conditional_samplers)
samples = gibbs.sample(initial_state=[0, 0], n_samples=10000, burn_in=1000)

print("Gibbs Sampling (Bivariate Normal):")
print(f"Sample mean: {np.mean(samples, axis=0)}")
print(f"True mean: {mu}")
print(f"Sample covariance:\n{np.cov(samples.T)}")
print(f"True covariance:\n{Sigma}")
```

## 3. Variational Inference

### 3.1 Variational Approximation

**Variational inference (VI)** approximates intractable posteriors with a tractable family of distributions.

**Goal**: Find $q \in \mathcal{Q}$ that minimizes divergence from true posterior:
$$
q^* = \arg\min_{q \in \mathcal{Q}} D_{KL}(q(\theta) \| p(\theta | X))
$$

**Evidence Lower Bound (ELBO)**:
$$
\mathcal{L}(q) = \mathbb{E}_q[\log p(X, \theta)] - \mathbb{E}_q[\log q(\theta)]
$$

**Key identity**:
$$
\log p(X) = \mathcal{L}(q) + D_{KL}(q(\theta) \| p(\theta | X))
$$

Since $D_{KL} \geq 0$, maximizing ELBO minimizes KL divergence.

### 3.2 Mean Field Variational Family

**Mean field assumption**: $q(\theta) = \prod_{i=1}^m q_i(\theta_i)$

**Coordinate ascent variational inference (CAVI)**: Iteratively update each factor:
$$
q_i^*(\theta_i) \propto \exp\left(\mathbb{E}_{-i}[\log p(X, \theta)]\right)
$$
where $\mathbb{E}_{-i}$ denotes expectation over all factors except $i$.

### 3.3 Stochastic Variational Inference

**Stochastic variational inference (SVI)** scales VI to large datasets using stochastic optimization.

**Algorithm**:
1. Initialize variational parameters $\lambda$
2. Repeat:
   a. Sample mini-batch of data
   b. Compute stochastic gradient of ELBO
   c. Update $\lambda$ using SGD or Adam

**Reparameterization trick**: For gradients through random variables:
$$
\theta \sim q_\lambda(\theta) \quad \Rightarrow \quad \theta = g_\lambda(\epsilon), \quad \epsilon \sim p(\epsilon)
$$

Then:
$$
\nabla_\lambda \mathbb{E}_{q_\lambda}[f(\theta)] = \mathbb{E}_{p(\epsilon)}[\nabla_\lambda f(g_\lambda(\epsilon))]
$$

### 3.4 Black-Box Variational Inference

**Black-box VI** uses automatic differentiation to compute gradients without deriving updates manually.

**Score function estimator (REINFORCE)**:
$$
\nabla_\lambda \mathcal{L}(\lambda) = \mathbb{E}_{q_\lambda}[\nabla_\lambda \log q_\lambda(\theta) (f(\theta) - \bar{f})]
$$
where $\bar{f}$ is a baseline to reduce variance.

**Pathwise estimator**: Uses reparameterization trick when available.

```python
import numpy as np

class VariationalInference:
    """
    Variational inference for Gaussian mean-field approximation.
    """
    
    def __init__(self, log_joint, n_params):
        """
        Initialize VI.
        
        Args:
            log_joint: Log of joint distribution log p(X, theta)
            n_params: Number of parameters
        """
        self.log_joint = log_joint
        self.n_params = n_params
    
    def elbo(self, mu, log_std):
        """
        Compute ELBO for Gaussian mean-field.
        
        Args:
            mu: Mean vector
            log_std: Log standard deviation vector
        
        Returns:
            ELBO value
        """
        # Sample from variational distribution
        eps = np.random.randn(self.n_params)
        theta = mu + np.exp(log_std) * eps
        
        # Expected log joint
        expected_log_joint = self.log_joint(theta)
        
        # Entropy of Gaussian
        entropy = 0.5 * self.n_params * (1 + np.log(2 * np.pi)) + np.sum(log_std)
        
        return expected_log_joint + entropy
    
    def optimize(self, n_iter=1000, learning_rate=0.01):
        """
        Optimize variational parameters using gradient ascent.
        
        Args:
            n_iter: Number of optimization iterations
            learning_rate: Learning rate for gradient ascent
        
        Returns:
            Optimized mu and log_std
        """
        # Initialize variational parameters
        mu = np.zeros(self.n_params)
        log_std = np.zeros(self.n_params)
        
        for i in range(n_iter):
            # Sample from variational distribution
            eps = np.random.randn(self.n_params)
            theta = mu + np.exp(log_std) * eps
            
            # Compute gradient of log joint (using finite differences)
            grad_log_joint = self._finite_diff_grad(theta)
            
            # Update mu
            mu += learning_rate * grad_log_joint
            
            # Update log_std
            log_std += learning_rate * (eps * grad_log_joint - np.exp(-log_std))
        
        return mu, log_std
    
    def _finite_diff_grad(self, theta, epsilon=1e-6):
        """Compute gradient using finite differences."""
        grad = np.zeros_like(theta)
        base_value = self.log_joint(theta)
        
        for i in range(len(theta)):
            theta_plus = theta.copy()
            theta_plus[i] += epsilon
            grad[i] = (self.log_joint(theta_plus) - base_value) / epsilon
        
        return grad

# Example: Bayesian linear regression
def bayesian_linear_regression_log_joint(theta, X, y, sigma_sq=1.0, tau_sq=1.0):
    """
    Log joint for Bayesian linear regression.
    theta = [w, b] where w is weight, b is bias
    """
    w, b = theta
    
    # Prior: N(0, tau^2) for both parameters
    log_prior = norm.logpdf(w, 0, np.sqrt(tau_sq)) + norm.logpdf(b, 0, np.sqrt(tau_sq))
    
    # Likelihood: Product of N(y_i | w*x_i + b, sigma^2)
    predictions = w * X + b
    log_likelihood = np.sum(norm.logpdf(y, predictions, np.sqrt(sigma_sq)))
    
    return log_prior + log_likelihood

# Generate data
np.random.seed(42)
n_samples = 100
X = np.random.randn(n_samples)
true_w, true_b = 2.0, 1.0
y = true_w * X + true_b + np.random.randn(n_samples) * 0.5

# Set up VI
log_joint = lambda theta: bayesian_linear_regression_log_joint(theta, X, y)
vi = VariationalInference(log_joint, n_params=2)

# Optimize
mu_opt, log_std_opt = vi.optimize(n_iter=5000, learning_rate=0.01)

print("Variational Inference (Bayesian Linear Regression):")
print(f"True parameters: w={true_w:.2f}, b={true_b:.2f}")
print(f"Variational mean: w={mu_opt[0]:.2f}, b={mu_opt[1]:.2f}")
print(f"Variational std: w={np.exp(log_std_opt[0]):.2f}, b={np.exp(log_std_opt[1]):.2f}")
print(f"ELBO: {vi.elbo(mu_opt, log_std_opt):.2f}")
```

## 4. Bayesian Neural Networks

### 4.1 Neural Networks as Probabilistic Models

**Bayesian neural networks (BNNs)** place distributions over network weights rather than point estimates.

**Model**:
$$
\begin{aligned}
y | X, W &\sim \mathcal{N}(f(X; W), \sigma^2 I) \\
W &\sim \mathcal{N}(0, \tau^2 I)
\end{aligned}
$$

where $f(X; W)$ is the neural network output with weights $W$.

**Posterior inference**:
$$
p(W | X, y) = \frac{p(y | X, W) p(W)}{p(y | X)}
$$

The posterior is typically intractable, requiring approximate inference.

### 4.2 Uncertainty Quantification

**Types of uncertainty**:
- **Aleatoric uncertainty**: Inherent noise in the data (irreducible)
- **Epistemic uncertainty**: Uncertainty due to limited data (reducible with more data)

**BNNs capture epistemic uncertainty** through the posterior over weights.

**Predictive distribution**:
$$
p(y^* | x^*, X, y) = \int p(y^* | x^*, W) p(W | X, y) dW
$$

**Monte Carlo dropout**: Approximate BNN using dropout at test time.

### 4.3 Variational Inference for BNNs

**Mean-field approximation**:
$$
q(W) = \prod_{i} \mathcal{N}(W_i; \mu_i, \sigma_i^2)
$$

**ELBO**:
$$
\mathcal{L}(q) = \mathbb{E}_q[\log p(y | X, W)] - D_{KL}(q(W) \| p(W))
$$

**Reparameterization trick**: Sample $W_i = \mu_i + \sigma_i \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$.

### 4.4 Laplace Approximation

**Laplace approximation** approximates the posterior as Gaussian around the MAP estimate.

**Approximation**:
$$
p(W | X, y) \approx \mathcal{N}(W_{MAP}, H^{-1})
$$
where $H = -\nabla_W^2 \log p(W | X, y)|_{W=W_{MAP}}$ is the Hessian.

**Advantages**: Simple to implement, works with standard neural network training.

**Disadvantages**: Poor approximation for multi-modal posteriors.

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class BayesianDense(layers.Layer):
    """
    Bayesian dense layer with variational inference.
    """
    
    def __init__(self, units, kl_weight=1.0):
        super(BayesianDense, self).__init__()
        self.units = units
        self.kl_weight = kl_weight
    
    def build(self, input_shape):
        # Weight mean and log std
        self.w_mu = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_normal',
            trainable=True,
            name='w_mu'
        )
        self.w_log_std = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='zeros',
            trainable=True,
            name='w_log_std'
        )
        
        # Bias mean and log std
        self.b_mu = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True,
            name='b_mu'
        )
        self.b_log_std = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True,
            name='b_log_std'
        )
        
        super(BayesianDense, self).build(input_shape)
    
    def call(self, inputs, training=None):
        # Sample weights
        w_std = tf.exp(self.w_log_std)
        b_std = tf.exp(self.b_log_std)
        
        if training:
            w = self.w_mu + w_std * tf.random.normal(tf.shape(self.w_mu))
            b = self.b_mu + b_std * tf.random.normal(tf.shape(self.b_mu))
        else:
            w = self.w_mu
            b = self.b_mu
        
        # Compute KL divergence
        kl_w = self._kl_divergence(self.w_mu, w_std)
        kl_b = self._kl_divergence(self.b_mu, b_std)
        self.add_loss(self.kl_weight * (kl_w + kl_b))
        
        return tf.matmul(inputs, w) + b
    
    def _kl_divergence(self, mu, std):
        """KL divergence between N(mu, std^2) and N(0, 1)."""
        return tf.reduce_sum(0.5 * (tf.square(mu) + tf.square(std) - 1 - 2 * tf.math.log(std)))

# Example: Bayesian neural network for regression
def build_bnn_model(input_dim, hidden_units=[64, 32], kl_weight=1.0/n_samples):
    """Build Bayesian neural network."""
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    
    for units in hidden_units:
        x = BayesianDense(units, kl_weight=kl_weight)(x)
        x = layers.Activation('relu')(x)
    
    outputs = BayesianDense(1, kl_weight=kl_weight)(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

# Generate synthetic data
np.random.seed(42)
tf.random.set_seed(42)

n_samples = 100
X = np.random.randn(n_samples, 1) * 2
y = np.sin(X[:, 0]) + np.random.randn(n_samples) * 0.1 + X[:, 0] * 0.5

# Build and train model
model = build_bnn_model(input_dim=1, hidden_units=[32, 16])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss='mse')

print("Training Bayesian Neural Network...")
history = model.fit(X, y, epochs=100, batch_size=32, verbose=0)

print(f"Final loss: {history.history['loss'][-1]:.4f}")

# Monte Carlo prediction for uncertainty quantification
def mc_predict(model, X, n_samples=100):
    """Monte Carlo prediction with uncertainty."""
    predictions = []
    for _ in range(n_samples):
        pred = model(X, training=True)
        predictions.append(pred.numpy())
    predictions = np.array(predictions)
    
    mean = np.mean(predictions, axis=0)
    std = np.std(predictions, axis=0)
    
    return mean, std

# Test predictions
X_test = np.linspace(-4, 4, 100).reshape(-1, 1)
mean_pred, std_pred = mc_predict(model, X_test, n_samples=100)

print(f"\nPredictive uncertainty:")
print(f"Mean std: {np.mean(std_pred):.4f}")
print(f"Max std: {np.max(std_pred):.4f}")
print(f"Min std: {np.min(std_pred):.4f}")
```

## 5. ML/AI Applications

### 5.1 Probabilistic Programming

**Probabilistic programming languages** (PPLs) allow specification of probabilistic models and automatic inference.

**Popular PPLs**:
- **PyMC3/PyMC4**: Python-based MCMC and VI
- **Stan**: Hamiltonian Monte Carlo
- **TensorFlow Probability**: Probabilistic layers and inference
- **Pyro**: Deep probabilistic programming

**Example model specification** (PyMC3-style):
```python
import pymc3 as pm

with pm.Model() as model:
    # Priors
    mu = pm.Normal('mu', mu=0, sigma=10)
    sigma = pm.HalfNormal('sigma', sigma=1)
    
    # Likelihood
    y = pm.Normal('y', mu=mu, sigma=sigma, observed=data)
    
    # Inference
    trace = pm.sample(2000, tune=1000)
```

### 5.2 Uncertainty Quantification in Deep Learning

**Applications**:
- **Medical diagnosis**: Quantifying confidence in predictions
- **Autonomous driving**: Safety-critical decision making
- **Financial forecasting**: Risk assessment
- **Active learning**: Selecting informative samples

**Methods**:
- **Bayesian neural networks**: Posterior over weights
- **Deep ensembles**: Multiple models with different initializations
- **Monte Carlo dropout**: Dropout at test time
- **Evidential deep learning**: Learning evidential distributions

### 5.3 Bayesian Optimization

**Bayesian optimization** optimizes expensive black-box functions using a probabilistic surrogate model.

**Components**:
1. **Surrogate model**: Gaussian process over function evaluations
2. **Acquisition function**: Balances exploration and exploitation
3. **Optimization**: Maximize acquisition function

**Acquisition functions**:
- **Expected Improvement (EI)**: $\mathbb{E}[\max(f(x) - f(x^+), 0)]$
- **Probability of Improvement (PI)**: $\mathbb{P}(f(x) > f(x^+) + \xi)$
- **Upper Confidence Bound (UCB)**: $\mu(x) + \beta \sigma(x)$

### 5.4 Bayesian Model Selection

**Model evidence**: $p(X | \mathcal{M}) = \int p(X | \theta, \mathcal{M}) p(\theta | \mathcal{M}) d\theta$

**Bayes factor**: $BF_{12} = \frac{p(X | \mathcal{M}_1)}{p(X | \mathcal{M}_2)}$

**Interpretation**:
- $BF > 10$: Strong evidence for $\mathcal{M}_1$
- $BF > 100$: Very strong evidence for $\mathcal{M}_1$
- $BF < 0.1$: Strong evidence for $\mathcal{M}_2$

## 6. Summary and Key Takeaways

### Key Concepts

1. **Bayesian Framework**: Updates beliefs using Bayes' theorem, combining prior knowledge with observed data.

2. **Hierarchical Models**: Structure parameters at multiple levels, enabling partial pooling and information sharing across groups.

3. **MCMC Methods**: Generate samples from intractable posteriors using Markov chains, with MH and Gibbs as fundamental algorithms.

4. **Variational Inference**: Approximate posteriors with tractable distributions by optimizing the ELBO.

5. **Bayesian Neural Networks**: Place distributions over weights, capturing epistemic uncertainty for robust predictions.

### ML/AI Applications

- **Probabilistic Programming**: Automatic inference for complex probabilistic models
- **Uncertainty Quantification**: Quantifying confidence in predictions for safety-critical applications
- **Bayesian Optimization**: Efficient hyperparameter tuning and architecture search
- **Active Learning**: Selecting informative samples to reduce uncertainty
- **Robust Decision Making**: Incorporating uncertainty into decision processes

### Next Steps

- Study **Advanced Optimization** for understanding VI optimization
- Explore **Stochastic Processes** for time series and sequential data
- Learn **Functional Analysis** for understanding Gaussian processes
- Investigate **Advanced Linear Algebra** for high-dimensional Bayesian methods

## References

1. **Gelman et al.**, "Bayesian Data Analysis" - Comprehensive Bayesian methods
2. **Murphy**, "Machine Learning: A Probabilistic Perspective" - Bayesian ML
3. **Bishop**, "Pattern Recognition and Machine Learning" - Bayesian foundations
4. **Neal**, "Bayesian Learning for Neural Networks" - BNNs
5. **Kruschke**, "Doing Bayesian Data Analysis" - Practical Bayesian methods

## Related Topics

- [`Measure Theory`](./adv-measure-theory.md) - Foundation for Bayesian integration
- [`Advanced Probability`](./adv-advanced-probability.md) - Probability theory for Bayesian methods
- [`Stochastic Processes`](./adv-stochastic-processes.md) - Sequential Bayesian inference
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Optimization for VI
- [`Functional Analysis Basics`](./adv-functional-analysis-basics.md) - Gaussian processes and RKHS
