---
title: "Probability Distributions"
description: "Common probability distributions and their properties, essential for probabilistic ML models."
readingTime: "6 hours"
prerequisites: "Probability Basics, Statistics Basics"
---

# Probability Distributions

## Introduction

Probability distributions describe how values of a random variable are distributed. In machine learning and AI, understanding distributions is crucial for:

- Modeling data and noise
- Building probabilistic models
- Understanding model assumptions
- Performing Bayesian inference
- Designing loss functions
- Analyzing uncertainty

This topic covers common discrete and continuous distributions, their properties, and applications in ML algorithms.

## Discrete Distributions

### Bernoulli Distribution

**Definition**: Models a single binary outcome (success/failure) with probability $p$ of success.

**PMF**: $P(X = x) = p^x(1-p)^{1-x}$ for $x \in \{0, 1\}$

**Mean**: $\mathbb{E}[X] = p$

**Variance**: $\text{Var}(X) = p(1-p)$

**Example**: Coin flip with $p = 0.5$

$$P(X = 1) = 0.5, \quad P(X = 0) = 0.5$$

**ML Application**: Binary classification (spam/not spam, click/no click)

### Binomial Distribution

**Definition**: Number of successes in $n$ independent Bernoulli trials.

**PMF**: $P(X = k) = \binom{n}{k}p^k(1-p)^{n-k}$ for $k = 0, 1, \ldots, n$

**Mean**: $\mathbb{E}[X] = np$

**Variance**: $\text{Var}(X) = np(1-p)$

**Example**: Number of heads in 10 coin flips

$$P(X = 5) = \binom{10}{5}(0.5)^5(0.5)^5 = 252 \times 0.5^{10} \approx 0.246$$

**ML Application**: Modeling count data, A/B testing analysis

### Poisson Distribution

**Definition**: Models number of events in fixed interval, given average rate $\lambda$.

**PMF**: $P(X = k) = \frac{e^{-\lambda}\lambda^k}{k!}$ for $k = 0, 1, 2, \ldots$

**Mean**: $\mathbb{E}[X] = \lambda$

**Variance**: $\text{Var}(X) = \lambda$

**Example**: Number of customers arriving per hour with $\lambda = 5$

$$P(X = 3) = \frac{e^{-5}5^3}{3!} \approx 0.140$$

**ML Application**: Modeling rare events, count data in NLP

## Continuous Distributions

### Uniform Distribution

**Definition**: All values in interval $[a, b]$ equally likely.

**PDF**: $f(x) = \frac{1}{b-a}$ for $a \leq x \leq b$

**Mean**: $\mathbb{E}[X] = \frac{a+b}{2}$

**Variance**: $\text{Var}(X) = \frac{(b-a)^2}{12}$

**Example**: Random number between 0 and 1

$$f(x) = 1 \text{ for } 0 \leq x \leq 1$$

**ML Application**: Random initialization, uniform priors

### Normal (Gaussian) Distribution

**Definition**: Most important distribution in statistics and ML.

**PDF**: $f(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$

**Notation**: $X \sim \mathcal{N}(\mu, \sigma^2)$

**Mean**: $\mathbb{E}[X] = \mu$

**Variance**: $\text{Var}(X) = \sigma^2$

**Properties**:
- Symmetric around $\mu$
- 68% of mass within $[\mu - \sigma, \mu + \sigma]$
- 95% within $[\mu - 2\sigma, \mu + 2\sigma]$
- 99.7% within $[\mu - 3\sigma, \mu + 3\sigma]$

**Example**: Heights with $\mu = 170$ cm, $\sigma = 10$ cm

$$f(175) = \frac{1}{10\sqrt{2\pi}}e^{-\frac{(175-170)^2}{200}} \approx 0.035$$

**ML Applications**:
- Modeling noise in ML algorithms
- Gaussian Naive Bayes
- Initialization of neural network weights
- Understanding prediction errors

### Exponential Distribution

**Definition**: Models time between events in Poisson process with rate $\lambda$.

**PDF**: $f(x) = \lambda e^{-\lambda x}$ for $x \geq 0$

**Mean**: $\mathbb{E}[X] = \frac{1}{\lambda}$

**Variance**: $\text{Var}(X) = \frac{1}{\lambda^2}$

**Memoryless Property**: $P(X > s + t | X > s) = P(X > t)$

**Example**: Time until next customer with $\lambda = 2$ (mean 0.5 hours)

$$P(X > 1) = e^{-2 \times 1} \approx 0.135$$

**ML Application**: Modeling waiting times, survival analysis

### Gamma Distribution

**Definition**: Generalization of exponential with shape $k$ and rate $\theta$.

**PDF**: $f(x) = \frac{\theta^k x^{k-1}e^{-\theta x}}{\Gamma(k)}$ for $x > 0$

**Mean**: $\mathbb{E}[X] = \frac{k}{\theta}$

**Variance**: $\text{Var}(X) = \frac{k}{\theta^2}$

**Special Cases**:
- $k = 1$: Exponential distribution
- $k = n/2, \theta = 1/2$: Chi-squared distribution

**ML Application**: Bayesian priors, modeling positive continuous data

### Beta Distribution

**Definition**: Distribution on interval $[0, 1]$ with parameters $\alpha, \beta$.

**PDF**: $f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}$ for $0 \leq x \leq 1$

**Mean**: $\mathbb{E}[X] = \frac{\alpha}{\alpha + \beta}$

**Variance**: $\text{Var}(X) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$

**Properties**:
- Flexible shape on $[0, 1]$
- Conjugate prior for Bernoulli/Binomial
- $\alpha = \beta = 1$: Uniform distribution

**ML Application**: Bayesian inference for probabilities, A/B testing

## Statistical Distributions

### Chi-Squared Distribution

**Definition**: Sum of squares of $k$ independent standard normal variables.

**PDF**: Complex, involves gamma function

**Notation**: $X \sim \chi^2_k$

**Mean**: $\mathbb{E}[X] = k$

**Variance**: $\text{Var}(X) = 2k$

**Properties**:
- Always non-negative
- Skewed right for small $k$, approaches normal for large $k$

**ML Application**: Goodness-of-fit tests, confidence intervals for variance

### Student's t-Distribution

**Definition**: Similar to normal but with heavier tails, parameterized by degrees of freedom $\nu$.

**PDF**: Complex, involves gamma function

**Properties**:
- Approaches normal as $\nu \to \infty$
- Heavier tails than normal for small $\nu$
- Robust to outliers

**ML Application**: Robust statistics, small sample inference

## Multivariate Distributions

### Multivariate Normal Distribution

**Definition**: Generalization of normal to multiple dimensions.

**PDF**: $f(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}e^{-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})}$

**Notation**: $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$

**Mean**: $\mathbb{E}[\mathbf{X}] = \boldsymbol{\mu}$

**Covariance**: $\text{Cov}(\mathbf{X}) = \boldsymbol{\Sigma}$

**Properties**:
- Elliptical contours
- Marginals are univariate normal
- Linear combinations are normal
- Conditional distributions are normal

**Example**: Bivariate normal with $\boldsymbol{\mu} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$, $\boldsymbol{\Sigma} = \begin{bmatrix} 1 & 0.5 \\ 0.5 & 1 \end{bmatrix}$

**ML Applications**:
- Gaussian processes
- Kalman filters
- Multivariate regression
- Anomaly detection

### Multinomial Distribution

**Definition**: Generalization of binomial to multiple categories.

**PMF**: $P(\mathbf{X} = \mathbf{x}) = \frac{n!}{x_1!x_2!\cdots x_k!}p_1^{x_1}p_2^{x_2}\cdots p_k^{x_k}$

Where $\sum_i x_i = n$ and $\sum_i p_i = 1$.

**Mean**: $\mathbb{E}[X_i] = np_i$

**Covariance**: $\text{Cov}(X_i, X_j) = -np_ip_j$ for $i \neq j$

**ML Application**: Text classification (Naive Bayes), topic modeling

## Moment Generating Functions

### Definition

The **moment generating function** (MGF) of random variable $X$:

$$M_X(t) = \mathbb{E}[e^{tX}]$$

### Computing Moments

$$\mathbb{E}[X^k] = M_X^{(k)}(0) = \left.\frac{d^k}{dt^k}M_X(t)\right|_{t=0}$$

**Example**: Normal distribution $\mathcal{N}(\mu, \sigma^2)$

$$M_X(t) = e^{\mu t + \frac{\sigma^2 t^2}{2}}$$

First moment: $M_X'(0) = \mu$

Second moment: $M_X''(0) = \mu^2 + \sigma^2$

### Properties

1. **Uniqueness**: MGF uniquely determines distribution
2. **Independence**: If $X$ and $Y$ independent, $M_{X+Y}(t) = M_X(t)M_Y(t)$
3. **Linear transformation**: $M_{aX+b}(t) = e^{bt}M_X(at)$

### ML Application

MGFs help derive:
- Distribution of sums of random variables
- Approximations (Central Limit Theorem)
- Properties of complex distributions

## Distribution Relationships

### Normal Approximations

1. **Binomial to Normal**: For large $n$, $X \sim \text{Bin}(n, p) \approx \mathcal{N}(np, np(1-p))$

2. **Poisson to Normal**: For large $\lambda$, $X \sim \text{Pois}(\lambda) \approx \mathcal{N}(\lambda, \lambda)$

### Conjugate Pairs

**Definition**: Prior and posterior are from same family.

**Common Conjugate Pairs**:
- Bernoulli/Binomial + Beta → Beta
- Poisson + Gamma → Gamma
- Normal + Normal → Normal
- Multivariate Normal + Inverse-Wishart → Inverse-Wishart

**ML Application**: Bayesian inference with conjugate priors simplifies computation.

## ML/AI Applications

### Gaussian Naive Bayes

**Assumption**: Features are conditionally independent given class.

$$P(\mathbf{x}|y) = \prod_{i=1}^d P(x_i|y)$$

Each $P(x_i|y)$ is modeled as normal distribution.

### Modeling Noise

**Assumption**: Errors are normally distributed.

$$y = f(\mathbf{x}) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$

This leads to least squares loss.

### Weight Initialization

**Heuristic**: Initialize weights from normal distribution.

$$\mathbf{W} \sim \mathcal{N}(0, \frac{2}{n_{in} + n_{out}})$$

Where $n_{in}$ and $n_{out}$ are input and output dimensions.

### Bayesian Inference

**Posterior Distribution**:

$$P(\theta|\mathcal{D}) = \frac{P(\mathcal{D}|\theta)P(\theta)}{P(\mathcal{D})}$$

Choosing conjugate priors makes posterior computation tractable.

### Variational Autoencoders

**Latent Space**: Modeled as multivariate normal.

$$\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$$

Reparameterization trick enables gradient-based training.

## Code Examples

### Python: Common Distributions

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

print("Common Probability Distributions:")

# Bernoulli
p = 0.7
bernoulli = stats.bernoulli(p)
print(f"\nBernoulli(p={p}):")
print(f"PMF: P(X=0)={bernoulli.pmf(0):.3f}, P(X=1)={bernoulli.pmf(1):.3f}")
print(f"Mean: {bernoulli.mean():.3f}, Variance: {bernoulli.var():.3f}")

# Binomial
n, p = 10, 0.5
binomial = stats.binom(n, p)
print(f"\nBinomial(n={n}, p={p}):")
print(f"PMF: P(X=5)={binomial.pmf(5):.4f}")
print(f"Mean: {binomial.mean():.2f}, Variance: {binomial.var():.2f}")

# Poisson
lam = 5
poisson = stats.poisson(lam)
print(f"\nPoisson(λ={lam}):")
print(f"PMF: P(X=3)={poisson.pmf(3):.4f}")
print(f"Mean: {poisson.mean():.2f}, Variance: {poisson.var():.2f}")

# Normal
mu, sigma = 0, 1
normal = stats.norm(mu, sigma)
print(f"\nNormal(μ={mu}, σ={sigma}):")
print(f"PDF at x=0: {normal.pdf(0):.4f}")
print(f"PDF at x=1: {normal.pdf(1):.4f}")
print(f"P(-1 ≤ X ≤ 1): {normal.cdf(1) - normal.cdf(-1):.4f}")
print(f"Mean: {normal.mean():.2f}, Variance: {normal.var():.2f}")

# Exponential
lam = 2
exponential = stats.expon(scale=1/lam)
print(f"\nExponential(λ={lam}):")
print(f"PDF at x=0.5: {exponential.pdf(0.5):.4f}")
print(f"P(X > 1): {1 - exponential.cdf(1):.4f}")
print(f"Mean: {exponential.mean():.2f}, Variance: {exponential.var():.2f}")
```

### Python: Multivariate Normal Distribution

```python
import numpy as np
from scipy.stats import multivariate_normal

# Define parameters
mu = np.array([0, 0])
Sigma = np.array([[1, 0.5], [0.5, 1]])

print("Multivariate Normal Distribution:")
print(f"μ = {mu}")
print(f"Σ =\n{Sigma}")

# Create distribution
mvn = multivariate_normal(mean=mu, cov=Sigma)

# Compute PDF at different points
points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
print(f"\nPDF values:")
for i, point in enumerate(points):
    pdf_val = mvn.pdf(point)
    print(f"f({point}) = {pdf_val:.6f}")

# Sample from distribution
n_samples = 1000
samples = mvn.rvs(size=n_samples)
print(f"\nGenerated {n_samples} samples")
print(f"Sample mean: {np.mean(samples, axis=0)}")
print(f"Sample covariance:\n{np.cov(samples.T)}")

# Marginal distributions
print(f"\nMarginal distributions:")
print(f"X₁ ~ N(μ₁={mu[0]}, σ₁²={Sigma[0,0]})")
print(f"X₂ ~ N(μ₂={mu[1]}, σ₂²={Sigma[1,1]})")

# Conditional distribution: X₁ | X₂ = x₂
x2 = 0.5
mu_cond = mu[0] + Sigma[0, 1] / Sigma[1, 1] * (x2 - mu[1])
sigma2_cond = Sigma[0, 0] - Sigma[0, 1]**2 / Sigma[1, 1]
print(f"\nConditional distribution X₁ | X₂={x2}:")
print(f"X₁ | X₂={x2} ~ N(μ={mu_cond:.4f}, σ²={sigma2_cond:.4f})")
```

### Python: Moment Generating Functions

```python
import numpy as np
from scipy import stats

def compute_mgf_moment(dist, k):
    """Compute k-th moment using MGF"""
    # Numerical differentiation of MGF at t=0
    t = 1e-6
    mgf_t = lambda x: np.exp(x * t)  # MGF: E[e^(tX)]
    
    # Use finite difference approximation
    if k == 1:
        return np.mean([mgf_t(x) - 1 for x in dist.rvs(10000)]) / t
    elif k == 2:
        return np.mean([mgf_t(x)**2 - 2*mgf_t(x) + 1 for x in dist.rvs(10000)]) / t**2
    else:
        raise ValueError("Only k=1 and k=2 supported")

print("Moment Generating Functions:")

# Normal distribution
mu, sigma = 2, 3
normal = stats.norm(mu, sigma)
print(f"\nNormal(μ={mu}, σ={sigma}):")

# Theoretical moments
theo_mean = mu
theo_var = sigma**2
print(f"Theoretical: Mean={theo_mean:.2f}, Variance={theo_var:.2f}")

# Empirical moments using samples
samples = normal.rvs(10000)
emp_mean = np.mean(samples)
emp_var = np.var(samples)
print(f"Empirical: Mean={emp_mean:.2f}, Variance={emp_var:.2f}")

# Poisson distribution
lam = 5
poisson = stats.poisson(lam)
print(f"\nPoisson(λ={lam}):")

# Theoretical moments
theo_mean = lam
theo_var = lam
print(f"Theoretical: Mean={theo_mean:.2f}, Variance={theo_var:.2f}")

# Empirical moments
samples = poisson.rvs(10000)
emp_mean = np.mean(samples)
emp_var = np.var(samples)
print(f"Empirical: Mean={emp_mean:.2f}, Variance={emp_var:.2f}")
```

### Python: Gaussian Naive Bayes

```python
import numpy as np
from scipy import stats

class GaussianNaiveBayes:
    def __init__(self):
        self.classes = None
        self.priors = None
        self.means = None
        self.vars = None
    
    def fit(self, X, y):
        """Fit Gaussian Naive Bayes classifier"""
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]
        
        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))
        self.vars = np.zeros((n_classes, n_features))
        
        for i, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[i] = len(X_c) / len(X)
            self.means[i] = np.mean(X_c, axis=0)
            self.vars[i] = np.var(X_c, axis=0)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_proba = np.zeros((n_samples, n_classes))
        
        for i in range(n_classes):
            # Log prior
            log_prior = np.log(self.priors[i])
            
            # Log likelihood (product of independent Gaussians)
            log_likelihood = np.sum(stats.norm.logpdf(X, 
                                                     loc=self.means[i], 
                                                     scale=np.sqrt(self.vars[i])), 
                                      axis=1)
            
            log_proba[:, i] = log_prior + log_likelihood
        
        # Normalize
        log_proba -= np.max(log_proba, axis=1, keepdims=True)
        return np.exp(log_proba) / np.sum(np.exp(log_proba), axis=1, keepdims=True)
    
    def predict(self, X):
        """Predict class labels"""
        proba = self.predict_proba(X)
        return self.classes[np.argmax(proba, axis=1)]

# Sample data
np.random.seed(42)
X = np.vstack([
    np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 50),
    np.random.multivariate_normal([3, 3], [[1, -0.5], [-0.5, 1]], 50)
])
y = np.array([0]*50 + [1]*50)

print("Gaussian Naive Bayes:")
print(f"Data shape: {X.shape}")
print(f"Classes: {np.unique(y)}")

# Fit classifier
gnb = GaussianNaiveBayes()
gnb.fit(X, y)

print(f"\nClass priors: {gnb.priors}")
print(f"Class means:\n{gnb.means}")
print(f"Class variances:\n{gnb.vars}")

# Predict
y_pred = gnb.predict(X)
accuracy = np.mean(y_pred == y)
print(f"\nTraining accuracy: {accuracy:.4f}")

# Predict on new point
new_point = np.array([[1, 1]])
proba = gnb.predict_proba(new_point)
print(f"\nPrediction for {new_point[0]}:")
print(f"Class probabilities: {proba}")
print(f"Predicted class: {gnb.predict(new_point)[0]}")
```

### Python: Bayesian Inference with Conjugate Priors

```python
import numpy as np
from scipy import stats

print("Bayesian Inference with Conjugate Priors:")

# Problem: Estimate probability p of coin being heads
# Prior: Beta(α, β)
# Likelihood: Binomial(n, p)
# Posterior: Beta(α + heads, β + tails)

alpha_prior = 1
beta_prior = 1

print(f"Prior: Beta(α={alpha_prior}, β={beta_prior})")
prior_mean = alpha_prior / (alpha_prior + beta_prior)
print(f"Prior mean: {prior_mean:.4f}")

# Data: 7 heads out of 10 flips
heads = 7
tails = 3

# Posterior
alpha_post = alpha_prior + heads
beta_post = beta_prior + tails

print(f"\nData: {heads} heads, {tails} tails")
print(f"Posterior: Beta(α={alpha_post}, β={beta_post})")
posterior_mean = alpha_post / (alpha_post + beta_post)
print(f"Posterior mean: {posterior_mean:.4f}")

# Plot prior and posterior
beta_prior_dist = stats.beta(alpha_prior, beta_prior)
beta_post_dist = stats.beta(alpha_post, beta_post)

print(f"\nPrior 95% credible interval: {beta_prior_dist.interval(0.95)}")
print(f"Posterior 95% credible interval: {beta_post_dist.interval(0.95)}")

# Predictive distribution for next flip
# P(next flip = heads) = posterior mean
p_heads = posterior_mean
print(f"\nPredictive: P(next flip = heads) = {p_heads:.4f}")
```

### Python: Distribution Fitting and Goodness of Fit

```python
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
true_mu, true_sigma = 5, 2
data = np.random.normal(true_mu, true_sigma, 1000)

print("Distribution Fitting and Goodness of Fit:")
print(f"Generated data from N(μ={true_mu}, σ={true_sigma})")
print(f"Sample size: {len(data)}")
print(f"Sample mean: {np.mean(data):.4f}")
print(f"Sample std: {np.std(data):.4f}")

# Fit normal distribution
mu_fit, sigma_fit = stats.norm.fit(data)
print(f"\nFitted parameters: μ={mu_fit:.4f}, σ={sigma_fit:.4f}")

# Goodness of fit: Kolmogorov-Smirnov test
ks_statistic, ks_pvalue = stats.kstest(data, 'norm', args=(mu_fit, sigma_fit))
print(f"\nKolmogorov-Smirnov test:")
print(f"KS statistic: {ks_statistic:.4f}")
print(f"p-value: {ks_pvalue:.4f}")

if ks_pvalue > 0.05:
    print("Cannot reject null hypothesis (data follows normal distribution)")
else:
    print("Reject null hypothesis (data does not follow normal distribution)")

# Goodness of fit: Anderson-Darling test
ad_statistic, ad_critical_values, ad_significance_level = stats.anderson(data, 'norm')
print(f"\nAnderson-Darling test:")
print(f"AD statistic: {ad_statistic:.4f}")
print(f"Critical values: {ad_critical_values}")
print(f"Significance levels: {ad_significance_level}")

# Q-Q plot
print(f"\nGenerating Q-Q plot for visual inspection...")
fig, ax = plt.subplots(figsize=(8, 6))
stats.probplot(data, dist="norm", plot=ax)
ax.set_title("Q-Q Plot")
ax.grid(True)
# plt.savefig('qq_plot.png')
# plt.close()
print("Q-Q plot generated (check for linearity)")
```

## Summary

### Key Takeaways

1. **Discrete Distributions**: Bernoulli, Binomial, Poisson model count data. Important for classification and rare events.

2. **Continuous Distributions**: Normal, Exponential, Gamma, Beta model continuous data. Normal is most important in ML.

3. **Normal Distribution**: $f(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$. Fundamental for noise modeling and many ML algorithms.

4. **Multivariate Normal**: Generalizes normal to multiple dimensions. Essential for multivariate modeling and Gaussian processes.

5. **Moment Generating Functions**: $M_X(t) = \mathbb{E}[e^{tX}]$. Used to compute moments and analyze distributions.

6. **Conjugate Priors**: Prior and posterior from same family. Simplifies Bayesian inference.

7. **Distribution Relationships**: Many distributions are related through limits and transformations. Normal approximations are common.

8. **ML Applications**:
   - Gaussian Naive Bayes uses normal distributions
   - Noise modeling assumes normal errors
   - Bayesian inference uses conjugate priors
   - Distribution fitting for data understanding

### Related Topics

- **Probability Basics**: Foundation for understanding distributions
- **Statistical Inference**: Using distributions for parameter estimation
- **Bayesian Inference**: Advanced probabilistic modeling
- **Information Theory Basics**: Entropy and KL divergence relate to distributions

### Practice Problems

1. Compute $P(X = 3)$ for $X \sim \text{Pois}(5)$.

2. Find the 95% confidence interval for $X \sim \mathcal{N}(10, 4)$.

3. Given $X \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with $\boldsymbol{\mu} = [0, 0]^T$ and $\boldsymbol{\Sigma} = \begin{bmatrix} 1 & 0.8 \\ 0.8 & 1 \end{bmatrix}$, find the conditional distribution $X_1 | X_2 = 1$.

4. Show that if $X \sim \text{Bin}(n, p)$ and $Y \sim \text{Bin}(m, p)$ are independent, then $X + Y \sim \text{Bin}(n+m, p)$.

5. Implement a simple Gaussian Naive Bayes classifier from scratch.

6. Use conjugate priors to perform Bayesian inference for a Poisson rate parameter.

### References

- "Introduction to Probability" by Joseph K. Blitzstein and Jessica Hwang
- "Probability and Statistics" by Morris H. DeGroot
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "Bayesian Data Analysis" by Andrew Gelman et al.
- "Statistical Inference" by George Casella and Roger L. Berger
- Khan Academy: Probability and Statistics
