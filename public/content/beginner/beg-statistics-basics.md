---
title: "Statistics Basics"
description: "Descriptive and inferential statistics fundamentals for understanding data and model performance."
readingTime: "5 hours"
prerequisites: "Probability Basics"
---

# Statistics Basics

## Introduction

Statistics is the science of collecting, analyzing, interpreting, and presenting data. While probability deals with theoretical models, statistics deals with real data. In machine learning and artificial intelligence, statistics is essential for:

- Understanding and exploring datasets
- Feature engineering and preprocessing
- Evaluating model performance
- Making inferences from data
- Understanding uncertainty in predictions
- Comparing different models

This topic covers fundamental statistical concepts that form the foundation for data analysis and ML model development.

## Descriptive Statistics

### Measures of Central Tendency

**Measures of central tendency** describe the "center" or "typical" value of a dataset.

#### Mean (Average)

The **arithmetic mean** is the sum of all values divided by the number of values:

$$\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$$

Where:
- $\bar{x}$ is the sample mean
- $n$ is the number of observations
- $x_i$ are the individual values

**Example**: Mean of $[2, 4, 6, 8, 10]$

$$\bar{x} = \frac{2 + 4 + 6 + 8 + 10}{5} = \frac{30}{5} = 6$$

**Properties**:
- Sensitive to outliers
- Unique for any dataset
- Used in many ML algorithms (e.g., normalization)

#### Median

The **median** is the middle value when data is sorted.

**For odd $n$**: Middle value
**For even $n$**: Average of two middle values

**Example**: Median of $[2, 4, 6, 8, 10]$ is $6$ (middle value)

**Example**: Median of $[2, 4, 6, 8]$ is $\frac{4 + 6}{2} = 5$

**Properties**:
- Robust to outliers
- Better measure for skewed distributions
- Used in robust statistics

#### Mode

The **mode** is the most frequently occurring value.

**Example**: Mode of $[1, 2, 2, 3, 4, 4, 4, 5]$ is $4$ (appears 3 times)

**Properties**:
- May not exist (all values unique)
- May have multiple modes (multimodal)
- Useful for categorical data

### Measures of Dispersion

**Measures of dispersion** describe how spread out the data is.

#### Range

$$\text{Range} = x_{\max} - x_{\min}$$

**Example**: Range of $[2, 4, 6, 8, 10]$ is $10 - 2 = 8$

**Properties**:
- Simple but sensitive to outliers
- Doesn't use all data points

#### Variance

**Variance** measures average squared deviation from the mean:

$$\sigma^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \mu)^2$$

For a sample (with Bessel's correction):

$$s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$$

**Example**: Variance of $[2, 4, 6, 8, 10]$

$$\bar{x} = 6$$
$$\sigma^2 = \frac{(2-6)^2 + (4-6)^2 + (6-6)^2 + (8-6)^2 + (10-6)^2}{5}$$
$$= \frac{16 + 4 + 0 + 4 + 16}{5} = \frac{40}{5} = 8$$

**Properties**:
- Uses all data points
- Units are squared (original units²)
- Foundation for many statistical methods

#### Standard Deviation

**Standard deviation** is the square root of variance:

$$\sigma = \sqrt{\sigma^2}$$

**Example**: Standard deviation of $[2, 4, 6, 8, 10]$

$$\sigma = \sqrt{8} \approx 2.83$$

**Properties**:
- Same units as original data
- Interpretable as "typical deviation from mean"
- Used in z-score normalization

#### Interquartile Range (IQR)

**IQR** is the range of the middle 50% of data:

$$\text{IQR} = Q_3 - Q_1$$

Where:
- $Q_1$ is the first quartile (25th percentile)
- $Q_3$ is the third quartile (75th percentile)

**Properties**:
- Robust to outliers
- Used in box plots
- Basis for outlier detection

### Covariance and Correlation

#### Covariance

**Covariance** measures how two variables change together:

$$\text{Cov}(X, Y) = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})$$

**Interpretation**:
- $\text{Cov} > 0$: Variables tend to increase together
- $\text{Cov} < 0$: One tends to increase when other decreases
- $\text{Cov} = 0$: No linear relationship

**Example**: Covariance of $X = [1, 2, 3, 4, 5]$ and $Y = [2, 4, 6, 8, 10]$

$$\bar{x} = 3, \quad \bar{y} = 6$$
$$\text{Cov}(X, Y) = \frac{(1-3)(2-6) + (2-3)(4-6) + \ldots + (5-3)(10-6)}{5}$$
$$= \frac{8 + 2 + 0 + 2 + 8}{5} = \frac{20}{5} = 4$$

#### Correlation Coefficient

**Pearson correlation** normalizes covariance to $[-1, 1]$:

$$\rho = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$

**Interpretation**:
- $\rho = 1$: Perfect positive linear relationship
- $\rho = -1$: Perfect negative linear relationship
- $\rho = 0$: No linear relationship

**Properties**:
- Unitless measure
- Measures only linear relationships
- Sensitive to outliers

## Probability Distributions

### Normal Distribution

The **normal distribution** (Gaussian) is the most important distribution in statistics:

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

Where:
- $\mu$ is the mean
- $\sigma$ is the standard deviation
- Notation: $N(\mu, \sigma^2)$

**Properties**:
- Symmetric around mean
- Bell-shaped curve
- 68-95-99.7 rule:
  - 68% within 1 standard deviation
  - 95% within 2 standard deviations
  - 99.7% within 3 standard deviations

**ML Application**: Many ML algorithms assume normally distributed data or errors.

### Standard Normal Distribution

The **standard normal distribution** has $\mu = 0$ and $\sigma = 1$:

$$Z = \frac{X - \mu}{\sigma}$$

**Z-score**: Number of standard deviations from the mean.

**Example**: If $X \sim N(100, 25)$, find $P(X > 110)$

$$Z = \frac{110 - 100}{5} = 2$$

Using standard normal table: $P(Z > 2) \approx 0.0228$

### Binomial Distribution

The **binomial distribution** models number of successes in $n$ independent trials:

$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$$

Where:
- $n$ is number of trials
- $k$ is number of successes
- $p$ is probability of success
- $\binom{n}{k} = \frac{n!}{k!(n-k)!}$

**Properties**:
- Mean: $E[X] = np$
- Variance: $\text{Var}(X) = np(1-p)$

**Example**: Probability of exactly 3 heads in 5 coin flips

$$P(X = 3) = \binom{5}{3} (0.5)^3 (0.5)^2 = 10 \cdot 0.125 \cdot 0.25 = 0.3125$$

### Poisson Distribution

The **Poisson distribution** models number of events in a fixed interval:

$$P(X = k) = \frac{e^{-\lambda} \lambda^k}{k!}$$

Where $\lambda$ is the average rate of events.

**Properties**:
- Mean: $E[X] = \lambda$
- Variance: $\text{Var}(X) = \lambda$

**ML Application**: Modeling count data in text analysis (word frequencies).

## Sampling and Estimation

### Sampling Methods

**Simple Random Sampling**: Every member of population has equal chance of being selected.

**Stratified Sampling**: Population divided into strata, then random sampling within each stratum.

**Systematic Sampling**: Select every $k$-th member from a list.

### Point Estimation

**Point estimation** uses sample data to estimate population parameters.

#### Sample Mean as Estimator

$$\hat{\mu} = \bar{X} = \frac{1}{n}\sum_{i=1}^n X_i$$

**Properties**:
- Unbiased: $E[\bar{X}] = \mu$
- Consistent: Converges to true value as $n \to \infty$

#### Sample Variance as Estimator

$$\hat{\sigma}^2 = S^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X})^2$$

**Why $n-1$?** Bessel's correction makes it unbiased.

### Confidence Intervals

**Confidence interval** provides a range of plausible values for a parameter.

**For mean (large sample, known $\sigma$)**:

$$\bar{x} \pm z_{\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$$

Where $z_{\alpha/2}$ is the critical value from standard normal.

**95% Confidence Interval**: We're 95% confident the true mean lies in this interval.

**Example**: Sample mean $\bar{x} = 100$, $\sigma = 15$, $n = 100$

$$95\% \text{ CI: } 100 \pm 1.96 \cdot \frac{15}{\sqrt{100}} = 100 \pm 2.94 = [97.06, 102.94]$$

### Central Limit Theorem

The **Central Limit Theorem (CLT)** states that the sampling distribution of the mean approaches a normal distribution as sample size increases, regardless of the population distribution.

**Key Points**:
- Sample means are approximately normally distributed
- Mean of sampling distribution equals population mean
- Standard deviation of sampling distribution: $\sigma_{\bar{X}} = \frac{\sigma}{\sqrt{n}}$ (standard error)

**ML Application**: Enables statistical inference and hypothesis testing for model evaluation.

## ML/AI Applications

### Feature Scaling

**Z-Score Normalization**:

$$z = \frac{x - \mu}{\sigma}$$

Transforms data to have mean 0 and standard deviation 1.

**Min-Max Scaling**:

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

Scales data to $[0, 1]$ range.

### Model Evaluation Metrics

**Accuracy**: $\frac{\text{Correct predictions}}{\text{Total predictions}}$

**Precision**: $\frac{\text{TP}}{\text{TP + FP}}$

**Recall (Sensitivity)**: $\frac{\text{TP}}{\text{TP + FN}}$

**F1-Score**: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

Where:
- TP = True Positives
- FP = False Positives
- FN = False Negatives

### Statistical Significance Testing

**Null Hypothesis ($H_0$)**: No effect or difference
**Alternative Hypothesis ($H_1$)**: There is an effect or difference

**p-value**: Probability of observing results as extreme as those observed, assuming $H_0$ is true.

**Significance level ($\alpha$)**: Threshold for rejecting $H_0$ (typically 0.05).

**ML Application**: Comparing model performance to determine if improvements are statistically significant.

### Bias-Variance Tradeoff

**Bias**: Error from erroneous assumptions in the learning algorithm
- High bias: Underfitting (model too simple)

**Variance**: Error from sensitivity to small fluctuations in training set
- High variance: Overfitting (model too complex)

**Goal**: Find the sweet spot with low bias and low variance.

$$\text{Expected Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}$$

### Cross-Validation

**K-Fold Cross-Validation**:
1. Split data into $K$ folds
2. For each fold:
   - Train on $K-1$ folds
   - Validate on remaining fold
3. Average performance across all folds

**Benefits**:
- Reduces overfitting
- Provides more reliable performance estimate
- Uses all data for both training and validation

## Code Examples

### Python: Descriptive Statistics

```python
import numpy as np
from scipy import stats

# Sample data
data = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])

# Measures of central tendency
mean = np.mean(data)
median = np.median(data)
mode = stats.mode(data, keepdims=True)[0][0]

print("Measures of Central Tendency:")
print(f"Mean: {mean:.2f}")
print(f"Median: {median:.2f}")
print(f"Mode: {mode:.2f}")

# Measures of dispersion
range_val = np.max(data) - np.min(data)
variance = np.var(data, ddof=1)  # ddof=1 for sample variance
std_dev = np.std(data, ddof=1)
q1 = np.percentile(data, 25)
q3 = np.percentile(data, 75)
iqr = q3 - q1

print("\nMeasures of Dispersion:")
print(f"Range: {range_val:.2f}")
print(f"Variance: {variance:.2f}")
print(f"Standard Deviation: {std_dev:.2f}")
print(f"IQR: {iqr:.2f}")
print(f"Q1: {q1:.2f}, Q3: {q3:.2f}")
```

### Python: Covariance and Correlation

```python
import numpy as np

# Two variables
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
Y = np.array([2, 4, 5, 4, 5, 7, 8, 10, 9, 11])

# Covariance
cov_matrix = np.cov(X, Y, ddof=1)
cov_xy = cov_matrix[0, 1]

print("Covariance and Correlation:")
print(f"Covariance Matrix:\n{cov_matrix}")
print(f"Cov(X, Y): {cov_xy:.2f}")

# Correlation
corr_matrix = np.corrcoef(X, Y)
corr_xy = corr_matrix[0, 1]

print(f"\nCorrelation Matrix:\n{corr_matrix}")
print(f"Correlation(X, Y): {corr_xy:.4f}")

# Interpretation
if corr_xy > 0.7:
    print("Strong positive correlation")
elif corr_xy > 0.3:
    print("Moderate positive correlation")
elif corr_xy > -0.3:
    print("Weak or no correlation")
elif corr_xy > -0.7:
    print("Moderate negative correlation")
else:
    print("Strong negative correlation")
```

### Python: Probability Distributions

```python
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Normal distribution
mu, sigma = 0, 1
x = np.linspace(-4, 4, 100)
pdf = stats.norm.pdf(x, mu, sigma)
cdf = stats.norm.cdf(x, mu, sigma)

print("Normal Distribution N(0, 1):")
print(f"P(X < 1.96) = {stats.norm.cdf(1.96, mu, sigma):.4f}")
print(f"P(X > 1.96) = {1 - stats.norm.cdf(1.96, mu, sigma):.4f}")
print(f"P(-1.96 < X < 1.96) = {stats.norm.cdf(1.96, mu, sigma) - stats.norm.cdf(-1.96, mu, sigma):.4f}")

# Binomial distribution
n, p = 10, 0.5
k = np.arange(0, n+1)
binom_pmf = stats.binom.pmf(k, n, p)

print(f"\nBinomial Distribution B(10, 0.5):")
print(f"P(X = 5) = {stats.binom.pmf(5, n, p):.4f}")
print(f"P(X <= 5) = {stats.binom.cdf(5, n, p):.4f}")
print(f"E[X] = {stats.binom.mean(n, p):.2f}")
print(f"Var(X) = {stats.binom.var(n, p):.2f}")

# Poisson distribution
lam = 3
k = np.arange(0, 15)
poisson_pmf = stats.poisson.pmf(k, lam)

print(f"\nPoisson Distribution (λ = 3):")
print(f"P(X = 3) = {stats.poisson.pmf(3, lam):.4f}")
print(f"P(X <= 3) = {stats.poisson.cdf(3, lam):.4f}")
print(f"E[X] = {stats.poisson.mean(lam):.2f}")
print(f"Var(X) = {stats.poisson.var(lam):.2f}")
```

### Python: Feature Scaling

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Sample data
data = np.array([[100, 0.001],
                [200, 0.05],
                [150, 0.03],
                [300, 0.1],
                [250, 0.07]])

print("Original Data:")
print(data)

# Z-score normalization
scaler_standard = StandardScaler()
data_standard = scaler_standard.fit_transform(data)

print("\nZ-Score Normalized:")
print(data_standard)
print(f"Mean: {data_standard.mean(axis=0)}")
print(f"Std: {data_standard.std(axis=0)}")

# Min-max scaling
scaler_minmax = MinMaxScaler()
data_minmax = scaler_minmax.fit_transform(data)

print("\nMin-Max Scaled:")
print(data_minmax)
print(f"Min: {data_minmax.min(axis=0)}")
print(f"Max: {data_minmax.max(axis=0)}")

# Manual implementation
def z_score_manual(data):
    """Manual z-score normalization"""
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    return (data - mean) / std

def minmax_manual(data):
    """Manual min-max scaling"""
    min_val = np.min(data, axis=0)
    max_val = np.max(data, axis=0)
    return (data - min_val) / (max_val - min_val)

print("\nManual Z-Score:")
print(z_score_manual(data))

print("\nManual Min-Max:")
print(minmax_manual(data))
```

### Python: Confidence Intervals

```python
import numpy as np
from scipy import stats

def confidence_interval_mean(data, confidence=0.95):
    """Calculate confidence interval for mean"""
    n = len(data)
    mean = np.mean(data)
    std_err = stats.sem(data)  # Standard error of the mean
    
    # Critical value from t-distribution
    critical_value = stats.t.ppf((1 + confidence) / 2, n - 1)
    
    margin_error = critical_value * std_err
    
    lower_bound = mean - margin_error
    upper_bound = mean + margin_error
    
    return lower_bound, upper_bound, mean

# Sample data (e.g., model accuracies from cross-validation)
accuracies = np.array([0.85, 0.87, 0.84, 0.86, 0.88, 0.85, 0.87, 0.86, 0.85, 0.87])

lower, upper, mean = confidence_interval_mean(accuracies, confidence=0.95)

print("Confidence Interval for Model Accuracy:")
print(f"Mean Accuracy: {mean:.4f}")
print(f"95% CI: [{lower:.4f}, {upper:.4f}]")
print(f"Margin of Error: ±{(upper - lower)/2:.4f}")

# Interpretation
print(f"\nWe are 95% confident that the true accuracy is between {lower:.2%} and {upper:.2%}")
```

### Python: Model Evaluation Metrics

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)

# Sample predictions
y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 0])
y_pred = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 0])
y_scores = np.array([0.9, 0.1, 0.8, 0.4, 0.2, 0.7, 0.3, 0.6, 0.85, 0.15])

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
conf_matrix = confusion_matrix(y_true, y_pred)
auc = roc_auc_score(y_true, y_scores)

print("Model Evaluation Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"AUC-ROC: {auc:.4f}")

print("\nConfusion Matrix:")
print(conf_matrix)
print("       Predicted")
print("        0    1")
print(f"True 0 {conf_matrix[0,0]}  {conf_matrix[0,1]}")
print(f"     1 {conf_matrix[1,0]}  {conf_matrix[1,1]}")

# Calculate TP, FP, TN, FN
tn, fp, fn, tp = conf_matrix.ravel()
print(f"\nTrue Positives: {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives: {tn}")
print(f"False Negatives: {fn}")

# Manual calculation
print("\nManual Calculation:")
print(f"Accuracy: {(tp + tn) / (tp + tn + fp + fn):.4f}")
print(f"Precision: {tp / (tp + fp):.4f}")
print(f"Recall: {tp / (tp + fn):.4f}")
print(f"F1-Score: {2 * (precision * recall) / (precision + recall):.4f}")
```

### Python: Cross-Validation

```python
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# Generate synthetic data
X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)

# Manual K-Fold Cross-Validation
def manual_kfold_cv(X, y, k=5):
    """Manual implementation of K-Fold Cross-Validation"""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scores = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        scores.append(score)
        
        print(f"Fold {fold + 1}: Accuracy = {score:.4f}")
    
    return scores

print("Manual K-Fold Cross-Validation:")
scores = manual_kfold_cv(X, y, k=5)
print(f"\nMean Accuracy: {np.mean(scores):.4f}")
print(f"Std Accuracy: {np.std(scores):.4f}")

# Using sklearn's cross_val_score
print("\nUsing sklearn's cross_val_score:")
model = LogisticRegression(random_state=42)
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i}: Accuracy = {score:.4f}")

print(f"\nMean Accuracy: {np.mean(cv_scores):.4f}")
print(f"Std Accuracy: {np.std(cv_scores):.4f}")
```

## Summary

### Key Takeaways

1. **Measures of Central Tendency**: Mean, median, and mode describe the center of data. Mean is sensitive to outliers; median is robust.

2. **Measures of Dispersion**: Variance and standard deviation measure spread. Standard deviation is in original units and more interpretable.

3. **Covariance and Correlation**: Covariance measures how variables change together; correlation normalizes this to $[-1, 1]$.

4. **Normal Distribution**: Bell-shaped curve defined by mean and standard deviation. Foundation of many statistical methods.

5. **Probability Distributions**: Normal, binomial, and Poisson are common distributions used in ML and statistics.

6. **Sampling and Estimation**: Sample statistics estimate population parameters. Confidence intervals provide ranges of plausible values.

7. **Central Limit Theorem**: Sample means are normally distributed regardless of population distribution (for large samples).

8. **Feature Scaling**: Z-score normalization and min-max scaling prepare data for ML algorithms.

9. **Model Evaluation**: Accuracy, precision, recall, and F1-score measure different aspects of model performance.

10. **ML Applications**:
    - Feature engineering and preprocessing
    - Model evaluation and comparison
    - Statistical significance testing
    - Understanding bias-variance tradeoff
    - Cross-validation for reliable performance estimates

### Related Topics

- **Probability Basics**: Foundation for understanding distributions
- **Probability Distributions**: Working with specific probability models
- **Statistical Inference**: Drawing conclusions from data
- **Hypothesis Testing**: Making decisions based on data

### Practice Problems

1. Calculate the mean, median, mode, variance, and standard deviation of $[5, 8, 12, 15, 18, 22, 25]$.

2. For two variables $X = [1, 2, 3, 4, 5]$ and $Y = [2, 4, 6, 8, 10]$, calculate the correlation coefficient.

3. If $X \sim N(100, 25)$, find $P(90 < X < 110)$.

4. Calculate the 95% confidence interval for the mean of $[85, 87, 84, 86, 88, 85, 87, 86]$.

5. Given the confusion matrix with TP=80, FP=10, FN=5, TN=105, calculate accuracy, precision, recall, and F1-score.

### References

- Khan Academy: Statistics and Probability
- "Statistics" by Freedman, Pisani, and Purves
- "Probability and Statistics" by Degroot and Schervish
- "Introduction to Statistical Learning" by James, Witten, Hastie, and Tibshirani
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
