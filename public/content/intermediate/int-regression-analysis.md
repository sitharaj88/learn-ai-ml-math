---
title: "Regression Analysis"
description: "Linear and non-linear regression methods for modeling relationships between variables."
readingTime: "5 hours"
prerequisites: "Statistics Basics, Basic Optimization"
---

# Regression Analysis

## Introduction

Regression analysis models relationships between variables, fundamental for predictive modeling in machine learning and AI. This topic covers:

- Simple and multiple linear regression
- Logistic regression for classification
- Regularization techniques (L1, L2, Elastic Net)
- Model evaluation and diagnostics
- Practical applications in ML

Regression is the foundation of many ML algorithms and provides interpretable models for understanding relationships in data.

## Simple Linear Regression

### Model

$$y = \beta_0 + \beta_1 x + \epsilon$$

Where:
- $y$ is dependent variable (response)
- $x$ is independent variable (predictor)
- $\beta_0$ is intercept
- $\beta_1$ is slope
- $\epsilon$ is error term, $\epsilon \sim \mathcal{N}(0, \sigma^2)$

### Least Squares Estimation

Minimize sum of squared residuals:

$$S(\beta_0, \beta_1) = \sum_{i=1}^n (y_i - (\beta_0 + \beta_1 x_i))^2$$

**Normal Equations**:

$$\hat{\beta}_1 = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2} = \frac{S_{xy}}{S_{xx}}$$

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1\bar{x}$$

Where:
- $S_{xy} = \sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})$
- $S_{xx} = \sum_{i=1}^n (x_i - \bar{x})^2$

### Interpretation

- **Slope ($\beta_1$)**: Change in $y$ for one-unit change in $x$
- **Intercept ($\beta_0$)**: Expected value of $y$ when $x = 0$

**Example**: If $\hat{\beta}_1 = 2.5$, then $y$ increases by 2.5 units for each 1-unit increase in $x$.

### ML Application**: Predictive Modeling

Simple linear regression serves as baseline model for comparison with more complex algorithms.

## Multiple Linear Regression

### Model

$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p + \epsilon$$

**Matrix Form**:

$$\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$$

Where:
- $\mathbf{y} \in \mathbb{R}^n$ is response vector
- $\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$ is design matrix (with column of 1s)
- $\boldsymbol{\beta} \in \mathbb{R}^{p+1}$ is coefficient vector
- $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$

### Ordinary Least Squares (OLS)

Minimize sum of squared residuals:

$$S(\boldsymbol{\beta}) = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})$$

**Normal Equation**:

$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

### Assumptions

1. **Linearity**: Relationship between $y$ and $\mathbf{X}$ is linear
2. **Independence**: Observations are independent
3. **Homoscedasticity**: Constant variance of errors
4. **Normality**: Errors are normally distributed
5. **No multicollinearity**: Predictors are not perfectly correlated

### Model Evaluation

#### R-squared ($R^2$)

$$R^2 = 1 - \frac{\text{SS}_{res}}{\text{SS}_{tot}} = \frac{\text{SS}_{reg}}{\text{SS}_{tot}}$$

Where:
- $\text{SS}_{res} = \sum_{i=1}^n (y_i - \hat{y}_i)^2$ (residual sum of squares)
- $\text{SS}_{tot} = \sum_{i=1}^n (y_i - \bar{y})^2$ (total sum of squares)
- $\text{SS}_{reg} = \sum_{i=1}^n (\hat{y}_i - \bar{y})^2$ (regression sum of squares)

**Interpretation**: Proportion of variance in $y$ explained by model. $R^2 \in [0, 1]$.

#### Adjusted R-squared

$$R^2_{adj} = 1 - (1-R^2)\frac{n-1}{n-p-1}$$

Adjusts for number of predictors, penalizes adding non-useful variables.

### ML Application**: Feature Importance

Regression coefficients indicate feature importance. Larger absolute values suggest stronger relationships.

## Logistic Regression

### Model

For binary classification ($y \in \{0, 1\}$):

$$P(y=1|\mathbf{x}) = \sigma(\mathbf{x}^T\boldsymbol{\beta}) = \frac{1}{1 + e^{-\mathbf{x}^T\boldsymbol{\beta}}}$$

Where $\sigma(z) = \frac{1}{1+e^{-z}}$ is the logistic sigmoid function.

### Maximum Likelihood Estimation

Likelihood function:

$$L(\boldsymbol{\beta}) = \prod_{i=1}^n P(y_i|\mathbf{x}_i)^{y_i}(1-P(y_i|\mathbf{x}_i))^{1-y_i}$$

Log-likelihood:

$$\ell(\boldsymbol{\beta}) = \sum_{i=1}^n [y_i \log p_i + (1-y_i)\log(1-p_i)]$$

Where $p_i = \sigma(\mathbf{x}_i^T\boldsymbol{\beta})$.

**Optimization**: No closed-form solution, use iterative methods (Newton-Raphson, gradient descent).

### Interpretation

**Odds Ratio**:

$$\text{Odds} = \frac{P(y=1|\mathbf{x})}{P(y=0|\mathbf{x})} = e^{\mathbf{x}^T\boldsymbol{\beta}}$$

For one-unit increase in $x_j$, odds multiply by $e^{\beta_j}$.

**Example**: If $\beta_j = 0.5$, odds increase by factor of $e^{0.5} \approx 1.65$.

### ML Application**: Binary Classification

Logistic regression is fundamental algorithm for:
- Spam detection
- Customer churn prediction
- Medical diagnosis
- Credit scoring

## Regularization

### Motivation

Regularization prevents overfitting by:
1. Shrinking coefficients toward zero
2. Reducing model complexity
3. Improving generalization

### Ridge Regression (L2 Regularization)

**Objective**:

$$\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda \|\boldsymbol{\beta}\|_2^2$$

**Solution**:

$$\hat{\boldsymbol{\beta}}_{ridge} = (\mathbf{X}^T\mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$

**Properties**:
- Shrinks all coefficients toward zero
- Always has unique solution (even with multicollinearity)
- Coefficients never exactly zero

### Lasso Regression (L1 Regularization)

**Objective**:

$$\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda \|\boldsymbol{\beta}\|_1$$

**Properties**:
- Can set some coefficients exactly to zero (feature selection)
- No closed-form solution (requires optimization)
- Handles multicollinearity differently than Ridge

**Geometric Interpretation**: L1 constraint creates diamond-shaped feasible region, encouraging sparsity.

### Elastic Net

**Objective**:

$$\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda_1 \|\boldsymbol{\beta}\|_1 + \lambda_2 \|\boldsymbol{\beta}\|_2^2$$

Combines L1 and L2 regularization:
- $\lambda_1$ controls L1 penalty (sparsity)
- $\lambda_2$ controls L2 penalty (shrinkage)

**Advantages**:
- Feature selection like Lasso
- Handles correlated features better than Lasso alone

### ML Applications

1. **Feature Selection**: Lasso automatically selects important features
2. **High-Dimensional Data**: Regularization essential when $p > n$
3. **Multicollinearity**: Ridge handles correlated predictors
4. **Interpretability**: Regularized models often more interpretable

## Polynomial Regression

### Model

$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \ldots + \beta_p x^p + \epsilon$$

Captures non-linear relationships using polynomial basis functions.

### Feature Engineering

Create polynomial features:

$$\mathbf{X}_{poly} = [\mathbf{1}, \mathbf{x}, \mathbf{x}^2, \ldots, \mathbf{x}^p]$$

Then apply linear regression on $\mathbf{X}_{poly}$.

### Overfitting Risk

High-degree polynomials can overfit. Use:
- Cross-validation to select degree
- Regularization to control complexity

### ML Application**: Non-linear Modeling

Polynomial regression captures non-linear patterns while maintaining interpretability.

## Model Diagnostics

### Residual Analysis

**Residuals**: $e_i = y_i - \hat{y}_i$

**Check assumptions**:
1. **Normality**: Q-Q plot of residuals
2. **Homoscedasticity**: Plot residuals vs fitted values
3. **Independence**: Autocorrelation of residuals

### Multicollinearity

**Variance Inflation Factor (VIF)**:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

Where $R_j^2$ is $R^2$ from regressing $x_j$ on other predictors.

**Rule of thumb**: VIF > 10 indicates problematic multicollinearity.

### Influential Points

**Leverage**: $h_{ii} = \mathbf{x}_i^T(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{x}_i$

High leverage points have extreme predictor values.

**Cook's Distance**: Measures influence of observation on coefficients.

$$D_i = \frac{e_i^2}{p \cdot \text{MSE}} \cdot \frac{h_{ii}}{(1-h_{ii})^2}$$

Large Cook's distance indicates influential observation.

## ML/AI Applications

### Predictive Modeling

**Workflow**:
1. Split data into train/test sets
2. Fit regression model on training data
3. Evaluate on test data
4. Tune hyperparameters (regularization strength)

**Baseline Model**: Linear regression provides simple, interpretable baseline for comparison.

### Feature Importance

**Standardized Coefficients**:

$$\beta_j^{std} = \beta_j \frac{s_{x_j}}{s_y}$$

Where $s_{x_j}$ and $s_y$ are standard deviations.

Larger $|\beta_j^{std}|$ indicates more important feature.

### Regularization for Deep Learning

**Weight Decay**:

$$L(\mathbf{W}) = \text{Loss}(\mathbf{W}) + \lambda \|\mathbf{W}\|_2^2$$

L2 regularization on neural network weights prevents overfitting.

### Ensemble Methods

**Bagging**: Average predictions from multiple regression models
- Reduces variance
- Improves generalization

**Random Forests**: Ensemble of decision trees (non-linear regression)

## Code Examples

### Python: Simple Linear Regression

```python
import numpy as np
from scipy import stats

# Generate sample data
np.random.seed(42)
n = 100
x = np.random.uniform(0, 10, n)
y = 2.5 * x + 3 + np.random.normal(0, 2, n)

print("Simple Linear Regression:")
print(f"Data: n={n}")
print(f"True parameters: β₀=3, β₁=2.5")

# Fit linear regression
slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

print(f"\nEstimated parameters:")
print(f"β̂₀ (intercept) = {intercept:.4f}")
print(f"β̂₁ (slope) = {slope:.4f}")
print(f"R² = {r_value**2:.4f}")
print(f"p-value = {p_value:.6f}")

# Make predictions
y_pred = intercept + slope * x

# Calculate residuals and MSE
residuals = y - y_pred
mse = np.mean(residuals**2)
print(f"\nModel evaluation:")
print(f"MSE = {mse:.4f}")
print(f"RMSE = {np.sqrt(mse):.4f}")

# Plot (optional)
# import matplotlib.pyplot as plt
# plt.scatter(x, y, alpha=0.5, label='Data')
# plt.plot(x, y_pred, 'r-', label='Regression line')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.legend()
# plt.grid(True)
# plt.show()
```

### Python: Multiple Linear Regression

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Generate sample data
np.random.seed(42)
n = 100
X = np.column_stack([
    np.random.uniform(0, 10, n),
    np.random.uniform(0, 10, n),
    np.random.uniform(0, 10, n)
])
true_beta = np.array([3, -1.5, 2])
y = X @ true_beta + 5 + np.random.normal(0, 3, n)

print("Multiple Linear Regression:")
print(f"Data: n={n}, p={X.shape[1]}")
print(f"True parameters: β={true_beta}")

# Add intercept column
X_with_intercept = np.column_stack([np.ones(n), X])

# Fit OLS model
model = LinearRegression(fit_intercept=False)
model.fit(X_with_intercept, y)

beta_hat = model.coef_
y_pred = model.predict(X_with_intercept)

print(f"\nEstimated parameters:")
print(f"β̂ = {beta_hat}")

# Model evaluation
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f"\nModel evaluation:")
print(f"R² = {r2:.4f}")
print(f"MSE = {mse:.4f}")
print(f"RMSE = {rmse:.4f}")

# Coefficient interpretation
print(f"\nCoefficient interpretation:")
for i, beta in enumerate(beta_hat):
    print(f"β̂_{i} = {beta:.4f}")
    if i == 0:
        print(f"  → Intercept: expected y when all x = 0")
    else:
        print(f"  → x_{i}: {beta:.4f} change in y per unit change in x_{i}")
```

### Python: Logistic Regression

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import make_classification

# Generate sample data
np.random.seed(42)
X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0,
                           n_informative=2, random_state=42, n_clusters_per_class=1)

print("Logistic Regression:")
print(f"Data: n={X.shape[0]}, p={X.shape[1]}")
print(f"Classes: {np.unique(y)}")

# Split into train/test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Fit logistic regression
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

print(f"\nModel coefficients:")
print(f"β̂ = {model.coef_}")
print(f"Intercept = {model.intercept_}")

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel evaluation:")
print(f"Accuracy = {accuracy:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

# Classification report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Odds ratio interpretation
print(f"\nOdds ratio interpretation:")
for i, beta in enumerate(model.coef_[0]):
    odds_ratio = np.exp(beta)
    print(f"β̂_{i} = {beta:.4f}")
    print(f"  → Odds ratio: {odds_ratio:.4f}")
    print(f"  → One unit increase in x_{i} multiplies odds by {odds_ratio:.4f}")
```

### Python: Regularization

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_regression

# Generate sample data with many features
np.random.seed(42)
X, y = make_regression(n_samples=100, n_features=20, n_informative=5,
                       noise=10, random_state=42)

print("Regularization:")
print(f"Data: n={X.shape[0]}, p={X.shape[1]}")
print(f"Informative features: 5, Noise features: 15")

# Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Compare different regularization methods
models = {
    'OLS': LinearRegression(),
    'Ridge (λ=0.1)': Ridge(alpha=0.1),
    'Ridge (λ=1.0)': Ridge(alpha=1.0),
    'Ridge (λ=10.0)': Ridge(alpha=10.0),
    'Lasso (λ=0.1)': Lasso(alpha=0.1),
    'Lasso (λ=1.0)': Lasso(alpha=1.0),
    'ElasticNet (α=0.5, λ=0.1)': ElasticNet(alpha=0.5, l1_ratio=0.1)
}

print("\nModel comparison (5-fold CV):")
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                              scoring='neg_mean_squared_error')
    mean_mse = -np.mean(cv_scores)
    std_mse = np.std(cv_scores)
    print(f"{name}: MSE = {mean_mse:.4f} (±{std_mse:.4f})")

# Fit best model on full training set
best_model = Ridge(alpha=1.0)
best_model.fit(X_train, y_train)

# Evaluate on test set
y_pred = best_model.predict(X_test)
test_mse = np.mean((y_test - y_pred)**2)

print(f"\nBest model (Ridge λ=1.0):")
print(f"Test MSE = {test_mse:.4f}")

# Examine coefficients
print(f"\nCoefficient shrinkage:")
print(f"OLS coefficients: {models['OLS'].coef_}")
print(f"Ridge coefficients: {best_model.coef_}")
print(f"Number of zero coefficients (Ridge): {np.sum(best_model.coef_ == 0)}")

# Lasso for feature selection
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)
print(f"\nLasso coefficients: {lasso_model.coef_}")
print(f"Number of zero coefficients (Lasso): {np.sum(lasso_model.coef_ == 0)}")
print(f"Selected features: {np.where(lasso_model.coef_ != 0)[0]}")
```

### Python: Polynomial Regression

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Generate sample data (non-linear relationship)
np.random.seed(42)
x = np.random.uniform(-3, 3, 100)
y = 2 * x**2 + x + np.random.normal(0, 2, 100)

print("Polynomial Regression:")
print(f"Data: n={len(x)}")
print(f"True relationship: y = 2x² + x + ε")

# Reshape for sklearn
X = x.reshape(-1, 1)

# Compare different polynomial degrees
degrees = [1, 2, 3, 5, 10]

print(f"\nComparison of polynomial degrees:")
for degree in degrees:
    # Create polynomial features
    poly_features = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly_features.fit_transform(X)
    
    # Fit linear regression
    model = LinearRegression()
    model.fit(X_poly, y)
    
    # Evaluate
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)
    
    print(f"Degree {degree:2d}: R² = {r2:.4f}, Coefficients = {model.coef_}")

# Select best degree using cross-validation
from sklearn.model_selection import cross_val_score

best_degree = 1
best_score = -np.inf

for degree in degrees:
    poly_features = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly_features.fit_transform(X)
    
    model = LinearRegression()
    cv_scores = cross_val_score(model, X_poly, y, cv=5, 
                              scoring='r2')
    mean_score = np.mean(cv_scores)
    
    if mean_score > best_score:
        best_score = mean_score
        best_degree = degree

print(f"\nBest degree (CV): {best_degree}")
print(f"Best CV R²: {best_score:.4f}")

# Fit final model
poly_features = PolynomialFeatures(degree=best_degree, include_bias=True)
X_poly = poly_features.fit_transform(X)
final_model = LinearRegression()
final_model.fit(X_poly, y)

# Make predictions
x_test = np.linspace(-3, 3, 100).reshape(-1, 1)
X_test_poly = poly_features.fit_transform(x_test)
y_test_pred = final_model.predict(X_test_poly)

print(f"\nFinal model (degree {best_degree}):")
print(f"Coefficients: {final_model.coef_}")
```

### Python: Model Diagnostics

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy import stats

# Generate sample data
np.random.seed(42)
X = np.column_stack([
    np.random.normal(0, 1, 100),
    np.random.normal(0, 1, 100)
])
beta = np.array([2, 3])
y = X @ beta + 5 + np.random.normal(0, 2, 100)

print("Model Diagnostics:")

# Fit model
X_with_intercept = np.column_stack([np.ones(100), X])
model = LinearRegression(fit_intercept=False)
model.fit(X_with_intercept, y)
y_pred = model.predict(X_with_intercept)

# Residuals
residuals = y - y_pred

print(f"\nResidual analysis:")
print(f"Mean of residuals: {np.mean(residuals):.6f} (should be ~0)")
print(f"Std of residuals: {np.std(residuals):.4f}")

# Q-Q plot for normality
print("\nGenerating Q-Q plot...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Q-Q plot
stats.probplot(residuals, dist="norm", plot=ax1)
ax1.set_title('Q-Q Plot of Residuals')
ax1.grid(True)

# Residuals vs fitted values
ax2.scatter(y_pred, residuals, alpha=0.5)
ax2.axhline(y=0, color='r', linestyle='--')
ax2.set_xlabel('Fitted Values')
ax2.set_ylabel('Residuals')
ax2.set_title('Residuals vs Fitted Values')
ax2.grid(True)

plt.tight_layout()
# plt.savefig('diagnostics.png')
# plt.close()

# Homoscedasticity test (Breusch-Pagan)
def breusch_pagan_test(residuals, X):
    """Breusch-Pagan test for heteroscedasticity"""
    n = len(residuals)
    ssr = np.sum(residuals**2)
    
    # Regress squared residuals on X
    model_bp = LinearRegression()
    model_bp.fit(X, residuals**2)
    y_pred_bp = model_bp.predict(X)
    ssr_bp = np.sum((residuals**2 - y_pred_bp)**2)
    
    # Test statistic
    lm_stat = (ssr_bp / 2) / ((ssr / n)**2)
    p_value = 1 - stats.chi2.cdf(lm_stat, df=X.shape[1])
    
    return lm_stat, p_value

lm_stat, bp_p_value = breusch_pagan_test(residuals, X)
print(f"\nBreusch-Pagan test for heteroscedasticity:")
print(f"LM statistic: {lm_stat:.4f}")
print(f"p-value: {bp_p_value:.6f}")

if bp_p_value < 0.05:
    print("Reject homoscedasticity (heteroscedasticity present)")
else:
    print("Fail to reject homoscedasticity (homoscedasticity assumed)")
```

### Python: Feature Importance

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_boston

# Load dataset
boston = load_boston()
X = boston.data
y = boston.target
feature_names = boston.feature_names

print("Feature Importance from Linear Regression:")

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit linear regression
model = LinearRegression()
model.fit(X_scaled, y)

# Standardized coefficients
feature_std = np.std(X_scaled, axis=0)
y_std = np.std(y)
beta_std = model.coef_ * feature_std / y_std

print(f"\nFeature importance (standardized coefficients):")
print(f"{'Feature':<25} | {'Coefficient':<12} | {'Std Coeff':<12}")
print("-" * 60)

# Sort by absolute standardized coefficient
importance_idx = np.argsort(np.abs(beta_std))[::-1]

for idx in importance_idx[:10]:  # Top 10 features
    print(f"{feature_names[idx]:<25} | {model.coef_[idx]:12.4f} | {beta_std[idx]:12.4f}")

# Calculate R-squared contribution for each feature
y_pred = model.predict(X_scaled)
ss_tot = np.sum((y - np.mean(y))**2)
ss_res = np.sum((y - y_pred)**2)
r2 = 1 - ss_res / ss_tot

# Leave-one-out feature importance
feature_importance_loo = []
for i in range(X_scaled.shape[1]):
    X_reduced = np.delete(X_scaled, i, axis=1)
    model_reduced = LinearRegression()
    model_reduced.fit(X_reduced, y)
    y_pred_reduced = model_reduced.predict(X_reduced)
    r2_reduced = 1 - np.sum((y - y_pred_reduced)**2) / ss_tot
    importance = r2 - r2_reduced
    feature_importance_loo.append(importance)

print(f"\nFeature importance (R² contribution):")
for idx in importance_idx[:10]:
    print(f"{feature_names[idx]:<25} | {feature_importance_loo[idx]:.4f}")
```

## Summary

### Key Takeaways

1. **Simple Linear Regression**: $y = \beta_0 + \beta_1 x + \epsilon$. Models linear relationship between two variables.

2. **Multiple Linear Regression**: $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$. Extends to multiple predictors using matrix form.

3. **OLS Solution**: $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$. Closed-form solution for least squares.

4. **Logistic Regression**: $P(y=1|\mathbf{x}) = \sigma(\mathbf{x}^T\boldsymbol{\beta})$. Fundamental for binary classification.

5. **Regularization**: Adds penalty term to loss function. L1 (Lasso) for sparsity, L2 (Ridge) for shrinkage.

6. **R-squared**: $R^2 = 1 - \frac{\text{SS}_{res}}{\text{SS}_{tot}}$. Proportion of variance explained by model.

7. **Model Assumptions**: Linearity, independence, homoscedasticity, normality, no multicollinearity.

8. **Regularization Tradeoff**: Bias-variance tradeoff. Regularization introduces bias but reduces variance.

9. **ML Applications**:
    - Predictive modeling baseline
    - Feature importance from coefficients
    - Regularization for preventing overfitting
    - Logistic regression for classification

### Related Topics

- **Basic Optimization**: Gradient descent for regression
- **Gradient Descent Advanced**: Advanced optimization algorithms
- **Statistical Inference**: Parameter estimation and confidence intervals
- **Hypothesis Testing**: Testing significance of coefficients

### Practice Problems

1. Derive the normal equations for simple linear regression.

2. Show that the OLS estimator is unbiased under Gauss-Markov assumptions.

3. Implement logistic regression using gradient descent from scratch.

4. Compare Ridge and Lasso regularization on a dataset with correlated features.

5. Perform model diagnostics (residual analysis, multicollinearity check) on a regression model.

6. Use cross-validation to select the optimal polynomial degree.

### References

- "Introduction to Linear Regression Analysis" by Douglas C. Montgomery et al.
- "Applied Linear Statistical Models" by Sanford Weisberg
- "The Elements of Statistical Learning" by Trevor Hastie, Robert Tibshirani, and Jerome Friedman
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "An Introduction to Statistical Learning" by Gareth James et al.
- scikit-learn documentation
