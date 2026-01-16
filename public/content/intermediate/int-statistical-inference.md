---
title: "Statistical Inference"
description: "Methods for drawing conclusions about populations from samples, fundamental for ML model evaluation."
readingTime: "5 hours"
prerequisites: "Statistics Basics, Probability Distributions"
---

# Statistical Inference

## Introduction

Statistical inference allows us to draw conclusions about populations based on sample data. In machine learning and AI, this is essential for:

- Estimating model parameters from data
- Quantifying uncertainty in predictions
- Evaluating model performance with confidence
- Making data-driven decisions
- Understanding generalization

This topic covers point estimation, confidence intervals, hypothesis testing, and Bayesian inference—fundamental tools for ML practitioners.

## Point Estimation

### Definition

**Point estimation** uses sample data to compute a single value (estimate) of an unknown population parameter.

**Notation**:
- Population parameter: $\theta$ (unknown)
- Estimator: $\hat{\theta}$ (function of data)
- Estimate: $\hat{\theta}_{obs}$ (computed value from observed data)

### Properties of Estimators

#### Unbiasedness

An estimator $\hat{\theta}$ is **unbiased** if:

$$\mathbb{E}[\hat{\theta}] = \theta$$

**Example**: Sample mean is unbiased for population mean:

$$\mathbb{E}[\bar{X}] = \mathbb{E}\left[\frac{1}{n}\sum_{i=1}^n X_i\right] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = \mu$$

**Counterexample**: Sample variance with denominator $n$ is biased:

$$\mathbb{E}\left[\frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2\right] = \frac{n-1}{n}\sigma^2 \neq \sigma^2$$

Using denominator $n-1$ gives unbiased estimator.

#### Consistency

An estimator is **consistent** if it converges to the true parameter as sample size increases:

$$\hat{\theta}_n \xrightarrow{p} \theta \text{ as } n \to \infty$$

#### Efficiency

An estimator is **efficient** if it has the smallest possible variance among all unbiased estimators.

### Method of Moments

**Procedure**:
1. Equate sample moments to population moments
2. Solve for parameters

**Example**: Estimate $\mu$ and $\sigma^2$ for normal distribution

First moment: $\mathbb{E}[X] = \mu$
Second moment: $\mathbb{E}[X^2] = \mu^2 + \sigma^2$

Sample moments:
$$\bar{X} = \frac{1}{n}\sum_{i=1}^n X_i$$
$$\frac{1}{n}\sum_{i=1}^n X_i^2$$

Equate and solve:
$$\hat{\mu} = \bar{X}$$
$$\hat{\sigma}^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2$$

## Maximum Likelihood Estimation (MLE)

### Definition

**Maximum Likelihood Estimation** finds parameters that maximize the likelihood of observed data.

**Likelihood Function**:

$$L(\theta | \mathbf{x}) = \prod_{i=1}^n f(x_i | \theta)$$

**Log-Likelihood** (easier to optimize):

$$\ell(\theta | \mathbf{x}) = \log L(\theta | \mathbf{x}) = \sum_{i=1}^n \log f(x_i | \theta)$$

**MLE**: $\hat{\theta}_{MLE} = \arg\max_{\theta} \ell(\theta | \mathbf{x})$

### Example: Normal Distribution

For i.i.d. data $X_1, \ldots, X_n \sim \mathcal{N}(\mu, \sigma^2)$:

$$L(\mu, \sigma^2) = \prod_{i=1}^n \frac{1}{\sqrt{2\pi\sigma^2}}e^{-\frac{(x_i - \mu)^2}{2\sigma^2}}$$

$$\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2$$

Take derivatives and set to zero:

$$\frac{\partial \ell}{\partial \mu} = \frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0$$
$$\hat{\mu}_{MLE} = \bar{X}$$

$$\frac{\partial \ell}{\partial \sigma^2} = -\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_{i=1}^n (x_i - \mu)^2 = 0$$
$$\hat{\sigma}^2_{MLE} = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{X})^2$$

### Properties of MLE

1. **Consistency**: Under regularity conditions, MLE is consistent
2. **Asymptotic normality**: $\sqrt{n}(\hat{\theta}_{MLE} - \theta) \xrightarrow{d} \mathcal{N}(0, I(\theta)^{-1})$
3. **Efficiency**: Asymptotically achieves Cramér-Rao lower bound
4. **Invariance**: If $\hat{\theta}$ is MLE of $\theta$, then $g(\hat{\theta})$ is MLE of $g(\theta)$

### ML Application: Linear Regression

For model $y = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$:

$$L(\boldsymbol{\beta}, \sigma^2) = \prod_{i=1}^n \frac{1}{\sqrt{2\pi\sigma^2}}e^{-\frac{(y_i - \mathbf{x}_i^T\boldsymbol{\beta})^2}{2\sigma^2}}$$

Maximizing likelihood is equivalent to minimizing sum of squared errors:

$$\hat{\boldsymbol{\beta}}_{MLE} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

## Bias and Variance of Estimators

### Bias-Variance Decomposition

For estimator $\hat{\theta}$ of parameter $\theta$:

$$\mathbb{E}[(\hat{\theta} - \theta)^2] = \text{Bias}(\hat{\theta})^2 + \text{Var}(\hat{\theta})$$

Where:
- **Bias**: $\text{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta$
- **Variance**: $\text{Var}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2]$

### Mean Squared Error

$$\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2]$$

**Tradeoff**: Sometimes accepting bias reduces variance, leading to lower MSE.

**Example**: Ridge regression introduces bias but reduces variance.

### ML Application: Bias-Variance Tradeoff

In ML:
- **Underfitting**: High bias, low variance
- **Overfitting**: Low bias, high variance
- **Good fit**: Balance between bias and variance

Regularization techniques (L1, L2) intentionally introduce bias to reduce variance.

## Confidence Intervals

### Definition

A **confidence interval** $[L, U]$ is a random interval that contains the true parameter with probability $1-\alpha$:

$$P(\theta \in [L, U]) = 1 - \alpha$$

**Interpretation**: If we repeat the sampling process many times, approximately $(1-\alpha) \times 100\%$ of intervals will contain $\theta$.

### Confidence Interval for Mean (Normal, Known Variance)

For $\bar{X} \sim \mathcal{N}(\mu, \sigma^2/n)$ with known $\sigma$:

$$\bar{X} \pm z_{\alpha/2}\frac{\sigma}{\sqrt{n}}$$

Where $z_{\alpha/2}$ is the $(1-\alpha/2)$-quantile of standard normal.

**Example**: 95% CI for mean with $\bar{x} = 10$, $\sigma = 2$, $n = 100$:

$$10 \pm 1.96 \times \frac{2}{\sqrt{100}} = 10 \pm 0.392$$

CI: $[9.608, 10.392]$

### Confidence Interval for Mean (Normal, Unknown Variance)

Use t-distribution with $n-1$ degrees of freedom:

$$\bar{X} \pm t_{\alpha/2, n-1}\frac{S}{\sqrt{n}}$$

Where $S$ is sample standard deviation.

### Confidence Interval for Proportion

For large samples, using normal approximation:

$$\hat{p} \pm z_{\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

### ML Application: Model Performance Confidence

For classification accuracy $\hat{a}$ on $n$ test samples:

$$\hat{a} \pm z_{\alpha/2}\sqrt{\frac{\hat{a}(1-\hat{a})}{n}}$$

This quantifies uncertainty in reported accuracy.

## Hypothesis Testing Framework

### Components

1. **Null Hypothesis** ($H_0$): Default assumption (no effect)
2. **Alternative Hypothesis** ($H_1$): What we want to prove
3. **Test Statistic**: Function of data used to make decision
4. **Rejection Region**: Values of test statistic leading to $H_0$ rejection
5. **Significance Level** ($\alpha$): Probability of Type I error
6. **p-value**: Probability of observing test statistic under $H_0$

### Decision Rule

Reject $H_0$ if:
- Test statistic falls in rejection region, OR
- p-value < $\alpha$

### p-values

**Definition**: Probability of obtaining test statistic at least as extreme as observed, assuming $H_0$ is true.

**Interpretation**: Small p-value $\rightarrow$ evidence against $H_0$.

**Common thresholds**:
- $p < 0.01$: Very strong evidence
- $p < 0.05$: Strong evidence
- $p < 0.10$: Weak evidence

### Type I and Type II Errors

| Decision | $H_0$ True | $H_0$ False |
|----------|-------------|-------------|
| Reject $H_0$ | Type I Error ($\alpha$) | Correct ($1-\beta$) |
| Fail to Reject $H_0$ | Correct ($1-\alpha$) | Type II Error ($\beta$) |

**Power**: $1 - \beta$ = probability of correctly rejecting $H_0$ when false.

### ML Application: Model Comparison

Compare two models $M_1$ and $M_2$:

$H_0$: Models have equal performance
$H_1$: $M_1$ outperforms $M_2$

Use paired t-test on cross-validation scores.

## Bayesian Estimation

### Bayesian Framework

**Prior Distribution**: $P(\theta)$ - beliefs before seeing data

**Likelihood**: $P(\mathcal{D} | \theta)$ - probability of data given parameters

**Posterior Distribution**: $P(\theta | \mathcal{D})$ - beliefs after seeing data

**Bayes' Theorem**:

$$P(\theta | \mathcal{D}) = \frac{P(\mathcal{D} | \theta)P(\theta)}{P(\mathcal{D})}$$

### Point Estimates from Posterior

1. **Posterior Mean**: $\hat{\theta}_{MMSE} = \mathbb{E}[\theta | \mathcal{D}]$ (minimizes MSE)
2. **Posterior Mode**: $\hat{\theta}_{MAP} = \arg\max_{\theta} P(\theta | \mathcal{D})$ (MAP estimate)
3. **Posterior Median**: Minimizes absolute error

### Example: Normal Mean with Known Variance

**Prior**: $\theta \sim \mathcal{N}(\mu_0, \sigma_0^2)$

**Likelihood**: $X_i | \theta \sim \mathcal{N}(\theta, \sigma^2)$

**Posterior**: $\theta | \mathbf{x} \sim \mathcal{N}(\mu_n, \sigma_n^2)$

Where:
$$\frac{1}{\sigma_n^2} = \frac{1}{\sigma_0^2} + \frac{n}{\sigma^2}$$
$$\mu_n = \sigma_n^2\left(\frac{\mu_0}{\sigma_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$$

Posterior mean is weighted average of prior mean and sample mean.

### Conjugate Priors

**Definition**: Prior and posterior are from same family.

**Advantages**:
- Closed-form posterior
- Easy computation
- Interpretability

**Common Conjugate Pairs**:
- Bernoulli/Binomial + Beta → Beta
- Poisson + Gamma → Gamma
- Normal (known variance) + Normal → Normal

### ML Application: Bayesian Neural Networks

**Prior**: Distribution over network weights

**Posterior**: $P(\mathbf{W} | \mathcal{D}) \propto P(\mathcal{D} | \mathbf{W})P(\mathbf{W})$

**Prediction**: Integrate over posterior (captures uncertainty)

$$P(y | \mathbf{x}, \mathcal{D}) = \int P(y | \mathbf{x}, \mathbf{W})P(\mathbf{W} | \mathcal{D})d\mathbf{W}$$

## Cramér-Rao Lower Bound

### Definition

The **Cramér-Rao Lower Bound (CRLB)** gives the minimum possible variance for any unbiased estimator:

$$\text{Var}(\hat{\theta}) \geq \frac{1}{I(\theta)}$$

Where $I(\theta)$ is the **Fisher Information**:

$$I(\theta) = \mathbb{E}\left[\left(\frac{\partial \log L(\theta | \mathbf{X})}{\partial \theta}\right)^2\right]$$

### Example: Normal Mean

For $X_i \sim \mathcal{N}(\mu, \sigma^2)$ with known $\sigma^2$:

$$\log L(\mu) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (X_i - \mu)^2$$

$$\frac{\partial \log L}{\partial \mu} = \frac{1}{\sigma^2}\sum_{i=1}^n (X_i - \mu)$$

$$I(\mu) = \mathbb{E}\left[\left(\frac{1}{\sigma^2}\sum_{i=1}^n (X_i - \mu)\right)^2\right] = \frac{n}{\sigma^2}$$

$$\text{Var}(\hat{\mu}) \geq \frac{\sigma^2}{n}$$

The sample mean achieves this bound, so it's efficient.

## ML/AI Applications

### Parameter Estimation in ML Models

**Linear Regression**:
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

**Logistic Regression**:
$$\hat{\boldsymbol{\beta}} = \arg\max_{\boldsymbol{\beta}} \sum_{i=1}^n [y_i \log p_i + (1-y_i)\log(1-p_i)]$$

Where $p_i = \sigma(\mathbf{x}_i^T\boldsymbol{\beta})$

### Model Evaluation with Confidence Intervals

**Accuracy Confidence Interval**:
$$\hat{a} \pm z_{\alpha/2}\sqrt{\frac{\hat{a}(1-\hat{a})}{n}}$$

**AUC Confidence Interval**: Use bootstrap or DeLong's method.

### A/B Testing

**Setup**:
- Group A: Control (current model)
- Group B: Treatment (new model)

**Hypothesis Test**:
$H_0$: $p_A = p_B$ (no difference)
$H_1$: $p_A \neq p_B$ (difference exists)

**Test Statistic** (z-test for proportions):
$$z = \frac{\hat{p}_A - \hat{p}_B}{\sqrt{\hat{p}(1-\hat{p})(\frac{1}{n_A} + \frac{1}{n_B})}}$$

Where $\hat{p} = \frac{n_A\hat{p}_A + n_B\hat{p}_B}{n_A + n_B}$

### Uncertainty Quantification

**Bayesian Neural Networks**: Provide predictive distributions instead of point predictions.

**Ensemble Methods**: Combine multiple models to estimate prediction uncertainty.

**Bootstrap**: Resample data to estimate confidence intervals for model performance.

## Code Examples

### Python: Maximum Likelihood Estimation

```python
import numpy as np
from scipy import stats
from scipy.optimize import minimize

# Generate sample data
np.random.seed(42)
true_mu, true_sigma = 5, 2
data = np.random.normal(true_mu, true_sigma, 1000)

print("Maximum Likelihood Estimation:")
print(f"True parameters: μ={true_mu}, σ={true_sigma}")
print(f"Sample size: {len(data)}")
print(f"Sample mean: {np.mean(data):.4f}")
print(f"Sample std: {np.std(data, ddof=1):.4f}")

# Method 1: Analytical solution
mu_mle = np.mean(data)
sigma2_mle = np.var(data, ddof=0)  # Use ddof=0 for MLE
print(f"\nAnalytical MLE:")
print(f"μ̂_MLE = {mu_mle:.4f}")
print(f"σ̂²_MLE = {sigma2_mle:.4f}")
print(f"σ̂_MLE = {np.sqrt(sigma2_mle):.4f}")

# Method 2: Numerical optimization
def negative_log_likelihood(params):
    mu, sigma2 = params
    if sigma2 <= 0:
        return np.inf
    n = len(data)
    log_lik = -n/2 * np.log(2 * np.pi * sigma2) - \
               1/(2*sigma2) * np.sum((data - mu)**2)
    return -log_lik

result = minimize(negative_log_likelihood, 
                x0=[np.mean(data), np.var(data)],
                method='Nelder-Mead')
mu_num, sigma2_num = result.x

print(f"\nNumerical MLE:")
print(f"μ̂_MLE = {mu_num:.4f}")
print(f"σ̂²_MLE = {sigma2_num:.4f}")
print(f"σ̂_MLE = {np.sqrt(sigma2_num):.4f}")

# Compare with scipy's fit
mu_scipy, sigma_scipy = stats.norm.fit(data)
print(f"\nScipy MLE:")
print(f"μ̂_MLE = {mu_scipy:.4f}")
print(f"σ̂_MLE = {sigma_scipy:.4f}")
```

### Python: Confidence Intervals

```python
import numpy as np
from scipy import stats

# Generate sample data
np.random.seed(42)
mu, sigma = 10, 2
data = np.random.normal(mu, sigma, 100)

print("Confidence Intervals:")
print(f"True parameters: μ={mu}, σ={sigma}")
print(f"Sample size: {len(data)}")

# Sample statistics
x_bar = np.mean(data)
s = np.std(data, ddof=1)
n = len(data)

print(f"\nSample statistics:")
print(f"x̄ = {x_bar:.4f}")
print(f"s = {s:.4f}")

# 95% CI for mean (known variance)
alpha = 0.05
z_alpha_2 = stats.norm.ppf(1 - alpha/2)
ci_known = [x_bar - z_alpha_2 * sigma / np.sqrt(n),
            x_bar + z_alpha_2 * sigma / np.sqrt(n)]
print(f"\n95% CI for μ (known σ):")
print(f"[{ci_known[0]:.4f}, {ci_known[1]:.4f}]")

# 95% CI for mean (unknown variance)
t_alpha_2 = stats.t.ppf(1 - alpha/2, df=n-1)
ci_unknown = [x_bar - t_alpha_2 * s / np.sqrt(n),
              x_bar + t_alpha_2 * s / np.sqrt(n)]
print(f"\n95% CI for μ (unknown σ):")
print(f"[{ci_unknown[0]:.4f}, {ci_unknown[1]:.4f}]")

# 95% CI for proportion
n_successes = 65
n_trials = 100
p_hat = n_successes / n_trials
ci_prop = [p_hat - z_alpha_2 * np.sqrt(p_hat * (1-p_hat) / n_trials),
            p_hat + z_alpha_2 * np.sqrt(p_hat * (1-p_hat) / n_trials)]
print(f"\n95% CI for proportion (p̂={p_hat:.3f}):")
print(f"[{ci_prop[0]:.4f}, {ci_prop[1]:.4f}]")

# Check if true parameter is in CI
print(f"\nCoverage check:")
print(f"True μ={mu} in known CI? {ci_known[0] <= mu <= ci_known[1]}")
print(f"True μ={mu} in unknown CI? {ci_unknown[0] <= mu <= ci_unknown[1]}")
```

### Python: Hypothesis Testing

```python
import numpy as np
from scipy import stats

# Generate two samples
np.random.seed(42)
sample1 = np.random.normal(100, 15, 50)  # Control group
sample2 = np.random.normal(105, 15, 50)  # Treatment group

print("Hypothesis Testing:")
print(f"Sample 1 (Control): n={len(sample1)}, x̄={np.mean(sample1):.2f}, s={np.std(sample1, ddof=1):.2f}")
print(f"Sample 2 (Treatment): n={len(sample2)}, x̄={np.mean(sample2):.2f}, s={np.std(sample2, ddof=1):.2f}")

# Two-sample t-test (assuming equal variances)
alpha = 0.05
t_stat, p_value = stats.ttest_ind(sample1, sample2)

print(f"\nTwo-sample t-test:")
print(f"H₀: μ₁ = μ₂")
print(f"H₁: μ₁ ≠ μ₂")
print(f"Test statistic: t = {t_stat:.4f}")
print(f"p-value: {p_value:.6f}")

if p_value < alpha:
    print(f"Reject H₀ at α={alpha} (significant difference)")
else:
    print(f"Fail to reject H₀ at α={alpha} (no significant difference)")

# Effect size (Cohen's d)
pooled_std = np.sqrt(((len(sample1)-1)*np.var(sample1, ddof=1) + 
                     (len(sample2)-1)*np.var(sample2, ddof=1)) / 
                    (len(sample1) + len(sample2) - 2))
cohens_d = (np.mean(sample2) - np.mean(sample1)) / pooled_std
print(f"\nEffect size (Cohen's d): {cohens_d:.4f}")

if abs(cohens_d) < 0.2:
    print("Small effect")
elif abs(cohens_d) < 0.5:
    print("Medium effect")
else:
    print("Large effect")
```

### Python: Bayesian Estimation

```python
import numpy as np
from scipy import stats

# Generate sample data
np.random.seed(42)
true_mu = 5
data = np.random.normal(true_mu, 2, 100)

print("Bayesian Estimation:")
print(f"True μ: {true_mu}")
print(f"Data: n={len(data)}, x̄={np.mean(data):.4f}")

# Prior: Normal(μ₀, σ₀²)
mu_0 = 0
sigma_0 = 10

print(f"\nPrior: N(μ₀={mu_0}, σ₀={sigma_0})")

# Known observation variance
sigma = 2

# Posterior parameters
n = len(data)
x_bar = np.mean(data)

sigma_n_2 = 1 / (1/sigma_0**2 + n/sigma**2)
sigma_n = np.sqrt(sigma_n_2)
mu_n = sigma_n_2 * (mu_0/sigma_0**2 + n*x_bar/sigma**2)

print(f"\nPosterior: N(μₙ={mu_n:.4f}, σₙ={sigma_n:.4f})")

# Compare estimates
mle = np.mean(data)
map_estimate = mu_n  # For normal, posterior mean = mode

print(f"\nEstimates:")
print(f"MLE: {mle:.4f}")
print(f"MAP (posterior mean): {map_estimate:.4f}")
print(f"Posterior median: {mu_n:.4f}")

# Posterior predictive distribution
# P(x_new | data) = N(μₙ, σₙ² + σ²)
sigma_pred = np.sqrt(sigma_n**2 + sigma**2)

print(f"\nPredictive distribution for new observation:")
print(f"N(μ={mu_n:.4f}, σ={sigma_pred:.4f})")

# 95% predictive interval
pred_interval = stats.norm.interval(0.95, loc=mu_n, scale=sigma_pred)
print(f"95% predictive interval: [{pred_interval[0]:.4f}, {pred_interval[1]:.4f}]")
```

### Python: Model Performance Confidence

```python
import numpy as np
from scipy import stats

# Simulate model performance
np.random.seed(42)
true_accuracy = 0.85
n_test = 1000
predictions = np.random.binomial(1, true_accuracy, n_test)
labels = np.random.binomial(1, true_accuracy, n_test)

accuracy = np.mean(predictions == labels)

print("Model Performance with Confidence Intervals:")
print(f"True accuracy: {true_accuracy:.4f}")
print(f"Test size: {n_test}")
print(f"Observed accuracy: {accuracy:.4f}")

# 95% confidence interval for accuracy
alpha = 0.05
z_alpha_2 = stats.norm.ppf(1 - alpha/2)
se = np.sqrt(accuracy * (1 - accuracy) / n_test)
ci_lower = accuracy - z_alpha_2 * se
ci_upper = accuracy + z_alpha_2 * se

print(f"\n95% CI for accuracy:")
print(f"[{ci_lower:.4f}, {ci_upper:.4f}]")

# Wilson score interval (better for extreme probabilities)
z = z_alpha_2
denominator = 1 + z**2 / n_test
center = (accuracy + z**2 / (2*n_test)) / denominator
margin = z * np.sqrt(accuracy*(1-accuracy)/n_test + z**2/(4*n_test**2)) / denominator
wilson_ci = [center - margin, center + margin]

print(f"\nWilson score interval:")
print(f"[{wilson_ci[0]:.4f}, {wilson_ci[1]:.4f}]")

# Bootstrap confidence interval
n_bootstrap = 10000
bootstrap_accuracies = []
for i in range(n_bootstrap):
    indices = np.random.choice(n_test, n_test, replace=True)
    bootstrap_acc = np.mean(predictions[indices] == labels[indices])
    bootstrap_accuracies.append(bootstrap_acc)

bootstrap_ci = np.percentile(bootstrap_accuracies, [2.5, 97.5])

print(f"\nBootstrap 95% CI:")
print(f"[{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")

# Compare intervals
print(f"\nComparison:")
print(f"Normal approximation: [{ci_lower:.4f}, {ci_upper:.4f}]")
print(f"Wilson interval: [{wilson_ci[0]:.4f}, {wilson_ci[1]:.4f}]")
print(f"Bootstrap: [{bootstrap_ci[0]:.4f}, {bootstrap_ci[1]:.4f}]")
```

### Python: A/B Testing

```python
import numpy as np
from scipy import stats

# Simulate A/B test
np.random.seed(42)
n_A = 1000
n_B = 1000
p_A = 0.10  # Control conversion rate
p_B = 0.12  # Treatment conversion rate

conversions_A = np.random.binomial(1, p_A, n_A)
conversions_B = np.random.binomial(1, p_B, n_B)

successes_A = np.sum(conversions_A)
successes_B = np.sum(conversions_B)

print("A/B Testing:")
print(f"Group A (Control): n={n_A}, conversions={successes_A}, p̂={successes_A/n_A:.4f}")
print(f"Group B (Treatment): n={n_B}, conversions={successes_B}, p̂={successes_B/n_B:.4f}")

# Two-proportion z-test
p_hat_A = successes_A / n_A
p_hat_B = successes_B / n_B
p_pooled = (successes_A + successes_B) / (n_A + n_B)

se = np.sqrt(p_pooled * (1 - p_pooled) * (1/n_A + 1/n_B))
z_stat = (p_hat_B - p_hat_A) / se
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print(f"\nTwo-proportion z-test:")
print(f"H₀: p_A = p_B")
print(f"H₁: p_A ≠ p_B")
print(f"Test statistic: z = {z_stat:.4f}")
print(f"p-value: {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    print(f"Reject H₀ at α={alpha} (significant difference)")
else:
    print(f"Fail to reject H₀ at α={alpha} (no significant difference)")

# Effect size (risk difference)
rd = p_hat_B - p_hat_A
print(f"\nEffect size:")
print(f"Risk difference: {rd:.4f}")
print(f"Relative risk: {p_hat_B/p_hat_A:.4f}")

# Confidence interval for risk difference
z_alpha_2 = stats.norm.ppf(1 - alpha/2)
se_rd = np.sqrt(p_hat_A*(1-p_hat_A)/n_A + p_hat_B*(1-p_hat_B)/n_B)
ci_rd = [rd - z_alpha_2 * se_rd, rd + z_alpha_2 * se_rd]

print(f"\n95% CI for risk difference:")
print(f"[{ci_rd[0]:.4f}, {ci_rd[1]:.4f}]")
```

## Summary

### Key Takeaways

1. **Point Estimation**: Single value estimate of parameter. MLE is widely used.

2. **MLE**: $\hat{\theta}_{MLE} = \arg\max_{\theta} \ell(\theta | \mathbf{x})$. Consistent, asymptotically normal and efficient.

3. **Bias-Variance Tradeoff**: $\text{MSE} = \text{Bias}^2 + \text{Var}$. Regularization trades bias for reduced variance.

4. **Confidence Intervals**: $P(\theta \in [L, U]) = 1-\alpha$. Quantify uncertainty in estimates.

5. **Hypothesis Testing**: Framework for making decisions based on data. p-values measure evidence against $H_0$.

6. **Type I and Type II Errors**: False positive and false negative. Power is $1-\beta$.

7. **Bayesian Estimation**: Combines prior knowledge with data. Posterior mean minimizes MSE.

8. **Conjugate Priors**: Simplify Bayesian computation. Prior and posterior from same family.

9. **Cramér-Rao Bound**: Lower bound on variance of unbiased estimators. MLE often achieves this bound.

10. **ML Applications**:
    - MLE for model parameter estimation
    - Confidence intervals for performance metrics
    - Hypothesis testing for model comparison
    - Bayesian methods for uncertainty quantification

### Related Topics

- **Probability Distributions**: Foundation for likelihood functions
- **Hypothesis Testing**: Detailed framework for statistical tests
- **Bayesian Inference**: Advanced Bayesian methods
- **Regression Analysis**: MLE for regression models

### Practice Problems

1. Derive the MLE for the Poisson distribution parameter $\lambda$.

2. Compute a 95% confidence interval for the mean of a sample with $\bar{x} = 50$, $s = 10$, $n = 25$.

3. Show that the sample mean is the BLUE (Best Linear Unbiased Estimator) for the population mean.

4. Perform a Bayesian update for a Bernoulli parameter with Beta prior.

5. Implement bootstrap confidence intervals for a classifier's accuracy.

6. Design an A/B test to detect a 5% improvement in conversion rate.

### References

- "Statistical Inference" by George Casella and Roger L. Berger
- "All of Statistics" by Larry Wasserman
- "Mathematical Statistics with Applications" by Dennis Wackerly, William Mendenhall, and Richard L. Scheaffer
- "Bayesian Data Analysis" by Andrew Gelman et al.
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- Khan Academy: Inferential Statistics
