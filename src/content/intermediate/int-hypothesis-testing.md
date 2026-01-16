---
title: "Hypothesis Testing"
description: "Statistical testing methods for making decisions based on data, essential for ML model validation."
readingTime: "4 hours"
prerequisites: "Statistical Inference"
---

# Hypothesis Testing

## Introduction

Hypothesis testing provides a formal framework for making decisions based on data. In machine learning and AI, this is crucial for:

- Comparing model performance
- Feature selection and importance
- A/B testing for ML systems
- Validating experimental results
- Making data-driven decisions

This topic covers the hypothesis testing framework, common statistical tests, and their applications in ML model evaluation and comparison.

## Hypothesis Testing Framework

### Components

1. **Null Hypothesis ($H_0$)**: Default assumption, often "no effect" or "no difference"

2. **Alternative Hypothesis ($H_1$ or $H_a$)**: What we want to prove, often "there is an effect"

3. **Test Statistic**: Function of data used to make decision

4. **Rejection Region**: Values of test statistic leading to $H_0$ rejection

5. **Significance Level ($\alpha$)**: Probability of Type I error (typically 0.05 or 0.01)

6. **p-value**: Probability of obtaining test statistic at least as extreme as observed, assuming $H_0$ is true

### Decision Rule

Reject $H_0$ if:
- Test statistic falls in rejection region, OR
- p-value < $\alpha$

### Types of Hypotheses

**One-tailed (one-sided)**:
- $H_1$: $\mu > \mu_0$ (right-tailed)
- $H_1$: $\mu < \mu_0$ (left-tailed)

**Two-tailed (two-sided)**:
- $H_1$: $\mu \neq \mu_0$

## Type I and Type II Errors

### Error Types

| Decision | $H_0$ True | $H_0$ False |
|----------|-------------|-------------|
| Reject $H_0$ | Type I Error ($\alpha$) | Correct ($1-\beta$) |
| Fail to Reject $H_0$ | Correct ($1-\alpha$) | Type II Error ($\beta$) |

**Type I Error (False Positive)**: Rejecting $H_0$ when it's true
- Probability: $\alpha = P(\text{reject } H_0 | H_0 \text{ true})$
- Also called: Significance level

**Type II Error (False Negative)**: Failing to reject $H_0$ when it's false
- Probability: $\beta = P(\text{fail to reject } H_0 | H_0 \text{ false})$

### Power

**Power**: Probability of correctly rejecting $H_0$ when it's false

$$\text{Power} = 1 - \beta = P(\text{reject } H_0 | H_0 \text{ false})$$

**Factors Affecting Power**:
1. **Sample size**: Larger $n$ increases power
2. **Effect size**: Larger effects are easier to detect
3. **Significance level**: Higher $\alpha$ increases power
4. **Population variance**: Lower variance increases power

### Power Analysis

**Example**: Detecting difference in means

For testing $H_0: \mu_1 = \mu_2$ vs $H_1: \mu_1 \neq \mu_2$:

Effect size (Cohen's d):
$$d = \frac{\mu_1 - \mu_2}{\sigma}$$

Required sample size per group:
$$n \approx \frac{2(z_{\alpha/2} + z_{\beta})^2}{d^2}$$

Where $z_{\alpha/2}$ and $z_{\beta}$ are standard normal quantiles.

## p-values

### Definition

The **p-value** is the probability of obtaining a test statistic at least as extreme as the observed value, assuming $H_0$ is true.

$$\text{p-value} = P(T \geq t_{obs} | H_0)$$

### Interpretation

- **Small p-value** (< 0.05): Strong evidence against $H_0$
- **Large p-value** (≥ 0.05): Insufficient evidence to reject $H_0$

**Common Misinterpretations**:
- ❌ p-value is probability $H_0$ is true
- ❌ p-value is probability $H_1$ is false
- ✓ p-value measures strength of evidence against $H_0$

### Example

Testing $H_0: \mu = 0$ vs $H_1: \mu \neq 0$ with observed $t = 2.5$

p-value = $2 \times P(T \geq 2.5)$ where $T \sim t_{n-1}$

If p-value = 0.015 < 0.05, reject $H_0$

## Significance Levels

### Common Levels

- $\alpha = 0.01$: Very strong evidence required
- $\alpha = 0.05$: Standard level (most common)
- $\alpha = 0.10$: Weak evidence required

### Tradeoff

Lower $\alpha$ → Fewer Type I errors but more Type II errors
Higher $\alpha$ → More Type I errors but fewer Type II errors

**Practical Considerations**:
- Use lower $\alpha$ for critical decisions (e.g., medical treatments)
- Use higher $\alpha$ for exploratory analysis
- Adjust $\alpha$ for multiple comparisons

## t-Tests

### One-Sample t-Test

**Purpose**: Test if population mean equals a specified value

**Hypotheses**:
- $H_0: \mu = \mu_0$
- $H_1: \mu \neq \mu_0$ (two-tailed)

**Test Statistic**:

$$t = \frac{\bar{X} - \mu_0}{S/\sqrt{n}}$$

Where:
- $\bar{X}$ is sample mean
- $S$ is sample standard deviation
- $n$ is sample size

**Distribution**: $t \sim t_{n-1}$ (t-distribution with $n-1$ degrees of freedom)

**Example**: Test if mean height equals 170 cm

Sample: $\bar{x} = 172$, $s = 5$, $n = 25$

$$t = \frac{172 - 170}{5/\sqrt{25}} = \frac{2}{1} = 2$$

Critical value (two-tailed, $\alpha = 0.05$, df = 24): $t_{crit} = \pm 2.064$

Since $2 < 2.064$, fail to reject $H_0$

### Two-Sample t-Test (Independent)

**Purpose**: Compare means of two independent groups

**Hypotheses**:
- $H_0: \mu_1 = \mu_2$
- $H_1: \mu_1 \neq \mu_2$

**Test Statistic** (assuming equal variances):

$$t = \frac{\bar{X}_1 - \bar{X}_2}{S_p\sqrt{\frac{1}{n_1} + \frac{1}{n_2}}}$$

Where pooled standard deviation:
$$S_p = \sqrt{\frac{(n_1-1)S_1^2 + (n_2-1)S_2^2}{n_1 + n_2 - 2}}$$

**Distribution**: $t \sim t_{n_1 + n_2 - 2}$

**Welch's t-test** (unequal variances):
$$t = \frac{\bar{X}_1 - \bar{X}_2}{\sqrt{\frac{S_1^2}{n_1} + \frac{S_2^2}{n_2}}}$$

Degrees of freedom (Welch-Satterthwaite):
$$\nu \approx \frac{\left(\frac{S_1^2}{n_1} + \frac{S_2^2}{n_2}\right)^2}{\frac{(S_1^2/n_1)^2}{n_1-1} + \frac{(S_2^2/n_2)^2}{n_2-1}}$$

### Paired t-Test

**Purpose**: Compare means of paired samples (before/after, matched pairs)

**Hypotheses**:
- $H_0: \mu_d = 0$
- $H_1: \mu_d \neq 0$

Where $\mu_d$ is mean of differences $D_i = X_{1i} - X_{2i}$

**Test Statistic**:

$$t = \frac{\bar{D}}{S_d/\sqrt{n}}$$

Where $\bar{D}$ and $S_d$ are mean and standard deviation of differences.

**Distribution**: $t \sim t_{n-1}$

**ML Application**: Compare two models on same test set (paired samples)

## ANOVA (Analysis of Variance)

### One-Way ANOVA

**Purpose**: Compare means of three or more groups

**Hypotheses**:
- $H_0: \mu_1 = \mu_2 = \ldots = \mu_k$ (all means equal)
- $H_1$: At least one mean differs

**Test Statistic**:

$$F = \frac{\text{MS}_{between}}{\text{MS}_{within}}$$

Where:
- $\text{MS}_{between} = \frac{\text{SS}_{between}}{k-1}$
- $\text{MS}_{within} = \frac{\text{SS}_{within}}{N-k}$

Sum of squares:
$$\text{SS}_{between} = \sum_{j=1}^k n_j(\bar{X}_j - \bar{X})^2$$
$$\text{SS}_{within} = \sum_{j=1}^k \sum_{i=1}^{n_j} (X_{ij} - \bar{X}_j)^2$$

**Distribution**: $F \sim F_{k-1, N-k}$ (F-distribution)

**Post-hoc Tests**: If ANOVA rejects $H_0$, use Tukey's HSD or Bonferroni to find which pairs differ.

### ML Application**: Compare multiple models or algorithms

## Chi-Square Tests

### Chi-Square Goodness of Fit Test

**Purpose**: Test if observed frequencies match expected frequencies

**Hypotheses**:
- $H_0$: Observed frequencies match expected distribution
- $H_1$: Observed frequencies don't match expected distribution

**Test Statistic**:

$$\chi^2 = \sum_{i=1}^k \frac{(O_i - E_i)^2}{E_i}$$

Where:
- $O_i$ is observed frequency
- $E_i$ is expected frequency

**Distribution**: $\chi^2 \sim \chi^2_{k-1}$ (chi-square with $k-1$ degrees of freedom)

**Example**: Test if die is fair

Observed: [15, 18, 16, 17, 14, 20] (100 rolls)
Expected: [16.67, 16.67, 16.67, 16.67, 16.67, 16.67]

$$\chi^2 = \frac{(15-16.67)^2}{16.67} + \ldots + \frac{(20-16.67)^2}{16.67} = 2.2$$

Critical value ($\alpha = 0.05$, df = 5): $\chi^2_{crit} = 11.07$

Since $2.2 < 11.07$, fail to reject $H_0$ (die appears fair)

### Chi-Square Test of Independence

**Purpose**: Test if two categorical variables are independent

**Hypotheses**:
- $H_0$: Variables are independent
- $H_1$: Variables are dependent

**Test Statistic**:

$$\chi^2 = \sum_{i=1}^r \sum_{j=1}^c \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$

Where expected frequency:
$$E_{ij} = \frac{R_i \times C_j}{N}$$

Where $R_i$ is row total, $C_j$ is column total, $N$ is grand total.

**Distribution**: $\chi^2 \sim \chi^2_{(r-1)(c-1)}$

**ML Application**: Feature selection (test independence between feature and target)

## Multiple Testing Corrections

### Problem

When performing multiple tests, the probability of at least one Type I error increases:

$$P(\text{at least one Type I error}) = 1 - (1-\alpha)^m$$

Where $m$ is number of tests.

**Example**: With $\alpha = 0.05$ and $m = 10$ tests:

$$P(\text{at least one Type I error}) = 1 - 0.95^{10} \approx 0.40$$

### Bonferroni Correction

Adjust significance level:

$$\alpha_{adjusted} = \frac{\alpha}{m}$$

Reject $H_0$ if p-value < $\alpha_{adjusted}$

**Example**: With $\alpha = 0.05$ and $m = 10$:

$$\alpha_{adjusted} = \frac{0.05}{10} = 0.005$$

**Conservative**: Reduces Type I errors but increases Type II errors.

### False Discovery Rate (FDR)

**Benjamini-Hochberg Procedure**:

1. Order p-values: $p_{(1)} \leq p_{(2)} \leq \ldots \leq p_{(m)}$
2. Find largest $k$ such that $p_{(k)} \leq \frac{k}{m}\alpha$
3. Reject hypotheses corresponding to $p_{(1)}, \ldots, p_{(k)}$

**Less conservative** than Bonferroni while controlling FDR.

## ML/AI Applications

### Model Comparison

**Scenario**: Compare two models $M_1$ and $M_2$

**Paired t-test**:
1. Evaluate both models on same test set
2. Compute performance metric (accuracy, F1, etc.)
3. Calculate differences: $d_i = \text{perf}_1(M_1) - \text{perf}_1(M_2)$
4. Test if mean difference is zero

**Example**: Compare accuracy of two classifiers

```python
# Pseudocode
acc1 = evaluate(model1, test_set)
acc2 = evaluate(model2, test_set)
differences = acc1 - acc2
t_stat, p_value = ttest_1samp(differences, 0)
```

### Feature Selection

**Chi-Square Test of Independence**:

For each feature:
1. Create contingency table (feature vs target)
2. Compute chi-square statistic
3. If p-value < threshold, keep feature (dependent on target)

**Example**: Select features for classification

```python
# Pseudocode
selected_features = []
for feature in features:
    contingency = create_contingency(data[feature], target)
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    if p_value < 0.05:
        selected_features.append(feature)
```

### A/B Testing for ML Systems

**Setup**:
- Group A: Current model (control)
- Group B: New model (treatment)
- Metric: Conversion rate, click-through rate, etc.

**Two-Proportion z-test**:

$$z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}(1-\hat{p})(\frac{1}{n_A} + \frac{1}{n_B})}}$$

Where $\hat{p} = \frac{n_A\hat{p}_A + n_B\hat{p}_B}{n_A + n_B}$

**Decision**: If p-value < $\alpha$, deploy new model.

### Statistical Significance in Model Improvements

**Bootstrap Confidence Intervals**:

1. Resample test data with replacement
2. Evaluate model on each resample
3. Compute confidence interval from bootstrap distribution

**Example**: Quantify uncertainty in model accuracy

```python
# Pseudocode
n_bootstrap = 10000
accuracies = []
for i in range(n_bootstrap):
    sample = resample(test_data, replace=True)
    acc = evaluate(model, sample)
    accuracies.append(acc)
ci = percentile(accuracies, [2.5, 97.5])
```

## Code Examples

### Python: t-Tests

```python
import numpy as np
from scipy import stats

# Generate sample data
np.random.seed(42)
sample1 = np.random.normal(100, 15, 30)
sample2 = np.random.normal(105, 15, 30)

print("t-Tests:")
print(f"Sample 1: n={len(sample1)}, x̄={np.mean(sample1):.2f}, s={np.std(sample1, ddof=1):.2f}")
print(f"Sample 2: n={len(sample2)}, x̄={np.mean(sample2):.2f}, s={np.std(sample2, ddof=1):.2f}")

# One-sample t-test
mu_0 = 100
t_stat, p_value = stats.ttest_1samp(sample1, mu_0)

print(f"\nOne-sample t-test (H₀: μ={mu_0}):")
print(f"t = {t_stat:.4f}")
print(f"p-value = {p_value:.6f}")

if p_value < 0.05:
    print("Reject H₀ (significant difference)")
else:
    print("Fail to reject H₀")

# Two-sample t-test (independent)
t_stat, p_value = stats.ttest_ind(sample1, sample2)

print(f"\nTwo-sample t-test (H₀: μ₁ = μ₂):")
print(f"t = {t_stat:.4f}")
print(f"p-value = {p_value:.6f}")

if p_value < 0.05:
    print("Reject H₀ (significant difference)")
else:
    print("Fail to reject H₀")

# Paired t-test
before = np.random.normal(70, 10, 20)
after = before + np.random.normal(5, 3, 20)  # Treatment effect

t_stat, p_value = stats.ttest_rel(before, after)

print(f"\nPaired t-test (before vs after):")
print(f"Before: x̄={np.mean(before):.2f}, s={np.std(before, ddof=1):.2f}")
print(f"After: x̄={np.mean(after):.2f}, s={np.std(after, ddof=1):.2f}")
print(f"t = {t_stat:.4f}")
print(f"p-value = {p_value:.6f}")

if p_value < 0.05:
    print("Reject H₀ (significant treatment effect)")
else:
    print("Fail to reject H₀")
```

### Python: ANOVA

```python
import numpy as np
from scipy import stats

# Generate sample data for 3 groups
np.random.seed(42)
group1 = np.random.normal(100, 10, 20)
group2 = np.random.normal(105, 10, 20)
group3 = np.random.normal(110, 10, 20)

print("One-Way ANOVA:")
print(f"Group 1: n={len(group1)}, x̄={np.mean(group1):.2f}, s={np.std(group1, ddof=1):.2f}")
print(f"Group 2: n={len(group2)}, x̄={np.mean(group2):.2f}, s={np.std(group2, ddof=1):.2f}")
print(f"Group 3: n={len(group3)}, x̄={np.mean(group3):.2f}, s={np.std(group3, ddof=1):.2f}")

# One-way ANOVA
f_stat, p_value = stats.f_oneway(group1, group2, group3)

print(f"\nANOVA Results:")
print(f"H₀: μ₁ = μ₂ = μ₃")
print(f"H₁: At least one mean differs")
print(f"F = {f_stat:.4f}")
print(f"p-value = {p_value:.6f}")

if p_value < 0.05:
    print("Reject H₀ (significant difference between groups)")
    
    # Post-hoc: Tukey's HSD
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    
    all_data = np.concatenate([group1, group2, group3])
    groups = ['G1']*len(group1) + ['G2']*len(group2) + ['G3']*len(group3)
    
    tukey = pairwise_tukeyhsd(all_data, groups, alpha=0.05)
    print(f"\nTukey's HSD post-hoc test:")
    print(tukey.summary())
else:
    print("Fail to reject H₀")
```

### Python: Chi-Square Tests

```python
import numpy as np
from scipy import stats

# Chi-square goodness of fit test
print("Chi-Square Tests:")

# Example: Test if die is fair
observed = np.array([15, 18, 16, 17, 14, 20])
expected = np.array([100/6] * 6)  # Expected if fair

print("\nChi-Square Goodness of Fit Test:")
print(f"Observed: {observed}")
print(f"Expected: {expected}")

chi2, p_value = stats.chisquare(f_obs=observed, f_exp=expected)

print(f"\nChi-square statistic: {chi2:.4f}")
print(f"p-value: {p_value:.6f}")

if p_value < 0.05:
    print("Reject H₀ (die is not fair)")
else:
    print("Fail to reject H₀ (die appears fair)")

# Chi-square test of independence
# Example: Test relationship between gender and preference
contingency = np.array([
    [30, 20],  # Male: Prefers A, Prefers B
    [25, 25]   # Female: Prefers A, Prefers B
])

print(f"\nChi-Square Test of Independence:")
print(f"Contingency table:\n{contingency}")

chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

print(f"\nChi-square statistic: {chi2:.4f}")
print(f"p-value: {p_value:.6f}")
print(f"Degrees of freedom: {dof}")
print(f"Expected frequencies:\n{expected}")

if p_value < 0.05:
    print("Reject H₀ (variables are dependent)")
else:
    print("Fail to reject H₀ (variables appear independent)")
```

### Python: Multiple Testing Corrections

```python
import numpy as np
from scipy import stats

# Simulate multiple hypothesis tests
np.random.seed(42)
n_tests = 20
p_values = np.random.uniform(0, 0.1, n_tests)  # Some small p-values

print("Multiple Testing Corrections:")
print(f"Number of tests: {n_tests}")
print(f"Original p-values: {np.round(p_values, 4)}")

# Count significant without correction
alpha = 0.05
significant_uncorrected = np.sum(p_values < alpha)
print(f"\nSignificant without correction (α={alpha}): {significant_uncorrected}/{n_tests}")

# Bonferroni correction
alpha_bonferroni = alpha / n_tests
significant_bonferroni = np.sum(p_values < alpha_bonferroni)
print(f"\nBonferroni correction:")
print(f"Adjusted α: {alpha_bonferroni:.6f}")
print(f"Significant: {significant_bonferroni}/{n_tests}")

# Benjamini-Hochberg FDR correction
from statsmodels.stats.multitest import multipletests

rejected, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')

print(f"\nBenjamini-Hochberg FDR correction:")
print(f"Corrected p-values: {np.round(p_corrected, 4)}")
print(f"Significant: {np.sum(rejected)}/{n_tests}")

# Comparison
print(f"\nComparison:")
print(f"Uncorrected: {significant_uncorrected} significant")
print(f"Bonferroni: {significant_bonferroni} significant")
print(f"FDR (BH): {np.sum(rejected)} significant")
```

### Python: Model Comparison with Paired t-Test

```python
import numpy as np
from scipy import stats

# Simulate model performance
np.random.seed(42)
n_samples = 100

# Model 1: Accuracy 0.85
acc1 = np.random.binomial(1, 0.85, n_samples)

# Model 2: Accuracy 0.87 (slightly better)
acc2 = np.random.binomial(1, 0.87, n_samples)

print("Model Comparison with Paired t-Test:")
print(f"Model 1 accuracy: {np.mean(acc1):.4f}")
print(f"Model 2 accuracy: {np.mean(acc2):.4f}")

# Paired t-test on accuracies
t_stat, p_value = stats.ttest_rel(acc1, acc2)

print(f"\nPaired t-test:")
print(f"H₀: μ₁ = μ₂ (equal performance)")
print(f"H₁: μ₁ ≠ μ₂ (different performance)")
print(f"t = {t_stat:.4f}")
print(f"p-value = {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    print(f"\nReject H₀ at α={alpha}")
    print("Models have significantly different performance")
    
    # Effect size (Cohen's d)
    differences = acc1 - acc2
    cohens_d = np.mean(differences) / np.std(differences, ddof=1)
    print(f"Effect size (Cohen's d): {cohens_d:.4f}")
else:
    print(f"\nFail to reject H₀ at α={alpha}")
    print("No significant difference in performance")

# Confidence interval for difference
mean_diff = np.mean(acc1 - acc2)
se_diff = np.std(acc1 - acc2, ddof=1) / np.sqrt(n_samples)
ci_diff = stats.t.interval(0.95, df=n_samples-1, loc=mean_diff, scale=se_diff)

print(f"\n95% CI for difference in accuracy:")
print(f"[{ci_diff[0]:.4f}, {ci_diff[1]:.4f}]")
```

### Python: Feature Selection with Chi-Square

```python
import numpy as np
from scipy import stats
from sklearn.datasets import load_iris

# Load sample dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Feature Selection with Chi-Square Test:")
print(f"Dataset shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")

# Discretize features for chi-square test
X_discrete = np.zeros_like(X, dtype=int)
for i in range(X.shape[1]):
    X_discrete[:, i] = np.digitize(X[:, i], bins=np.percentile(X[:, i], [33, 66]))

# Chi-square test for each feature
alpha = 0.05
selected_features = []
chi2_values = []
p_values = []

for i in range(X.shape[1]):
    # Create contingency table
    contingency = np.zeros((len(np.unique(X_discrete[:, i])), len(np.unique(y))))
    for feature_val in np.unique(X_discrete[:, i]):
        for class_val in np.unique(y):
            contingency[feature_val, class_val] = np.sum(
                (X_discrete[:, i] == feature_val) & (y == class_val)
            )
    
    # Chi-square test
    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    
    chi2_values.append(chi2)
    p_values.append(p)
    
    if p < alpha:
        selected_features.append(i)

print(f"\nChi-square statistics: {np.round(chi2_values, 2)}")
print(f"p-values: {np.round(p_values, 4)}")
print(f"\nSelected features (p < {alpha}): {selected_features}")
print(f"Number of selected features: {len(selected_features)}/{X.shape[1]}")

# Multiple testing correction
from statsmodels.stats.multitest import multipletests

rejected, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')
selected_corrected = np.where(rejected)[0]

print(f"\nAfter FDR correction:")
print(f"Selected features: {selected_corrected}")
print(f"Number of selected features: {len(selected_corrected)}/{X.shape[1]}")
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
print(f"H₀: p_A = p_B (no difference)")
print(f"H₁: p_A ≠ p_B (difference exists)")
print(f"z = {z_stat:.4f}")
print(f"p-value = {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    print(f"\nReject H₀ at α={alpha}")
    print("Significant difference between groups")
else:
    print(f"\nFail to reject H₀ at α={alpha}")
    print("No significant difference")

# Effect size
risk_difference = p_hat_B - p_hat_A
relative_risk = p_hat_B / p_hat_A

print(f"\nEffect size:")
print(f"Risk difference: {risk_difference:.4f}")
print(f"Relative risk: {relative_risk:.4f}")

# Confidence interval for risk difference
z_alpha_2 = stats.norm.ppf(1 - alpha/2)
se_rd = np.sqrt(p_hat_A*(1-p_hat_A)/n_A + p_hat_B*(1-p_hat_B)/n_B)
ci_rd = [risk_difference - z_alpha_2 * se_rd, risk_difference + z_alpha_2 * se_rd]

print(f"\n95% CI for risk difference:")
print(f"[{ci_rd[0]:.4f}, {ci_rd[1]:.4f}]")
```

## Summary

### Key Takeaways

1. **Hypothesis Testing Framework**: $H_0$ vs $H_1$, test statistic, rejection region, p-value, significance level.

2. **Type I and Type II Errors**: False positive ($\alpha$) and false negative ($\beta$). Power is $1-\beta$.

3. **p-values**: Probability of observing test statistic under $H_0$. Small p-values provide evidence against $H_0$.

4. **t-Tests**: Compare means. One-sample, two-sample (independent), and paired versions.

5. **ANOVA**: Compare means of three or more groups. Uses F-distribution.

6. **Chi-Square Tests**: Test goodness of fit and independence for categorical data.

7. **Multiple Testing Corrections**: Bonferroni and FDR control family-wise error rate when performing multiple tests.

8. **Power Analysis**: Determines sample size needed to detect effect size with given power and significance level.

9. **ML Applications**:
    - Model comparison using paired t-tests
    - Feature selection using chi-square tests
    - A/B testing for ML systems
    - Statistical significance of improvements

### Related Topics

- **Statistical Inference**: Foundation for hypothesis testing
- **Regression Analysis**: Testing significance of regression coefficients
- **Probability Distributions**: Understanding test statistic distributions
- **Bayesian Inference**: Alternative to frequentist hypothesis testing

### Practice Problems

1. Perform a one-sample t-test to test if mean height equals 170 cm given sample data.

2. Compare three teaching methods using one-way ANOVA and perform post-hoc tests.

3. Test if two categorical variables are independent using chi-square test.

4. Apply Bonferroni correction to 10 hypothesis tests with $\alpha = 0.05$.

5. Design an A/B test to detect a 3% improvement in conversion rate with 80% power.

6. Compare two ML models using paired t-test on cross-validation scores.

### References

- "Statistical Inference" by George Casella and Roger L. Berger
- "All of Statistics" by Larry Wasserman
- "Practical Statistics for Medical Research" by Douglas G. Altman
- "Introduction to Statistical Learning" by Gareth James et al.
- "Applied Statistical Methods" by Snedecor and Cochran
- Khan Academy: Hypothesis Testing
