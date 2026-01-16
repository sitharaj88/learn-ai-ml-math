---
title: "Integrals"
description: "Introduction to integration as accumulation and area under curves, with applications in probability and ML."
readingTime: "4 hours"
prerequisites: "Derivatives"
---

# Integrals

## Introduction

While derivatives tell us how things change, integrals tell us how things accumulate. Integration is the inverse operation of differentiation and is fundamental to understanding accumulation, area, and total quantities.

In machine learning and artificial intelligence, integrals are essential for:
- Computing probabilities from probability density functions
- Calculating expected values
- Understanding continuous probability distributions
- Evaluating model performance metrics like AUC-ROC
- Working with Bayesian inference

## Definite and Indefinite Integrals

### Indefinite Integrals (Antiderivatives)

An **indefinite integral** (or antiderivative) of a function $f(x)$ is a function $F(x)$ such that:

$$F'(x) = f(x)$$

We write:

$$\int f(x) dx = F(x) + C$$

Where $C$ is the **constant of integration**.

**Why the +C?**: Since the derivative of any constant is zero, there are infinitely many antiderivatives differing by a constant.

### Basic Integration Rules

**Constant rule**:
$$\int k \, dx = kx + C$$

**Power rule** (for $n \neq -1$):
$$\int x^n \, dx = \frac{x^{n+1}}{n+1} + C$$

**Examples**:
- $\int 3 \, dx = 3x + C$
- $\int x^2 \, dx = \frac{x^3}{3} + C$
- $\int x^{-3} \, dx = \frac{x^{-2}}{-2} + C = -\frac{1}{2x^2} + C$

**Special case** ($n = -1$):
$$\int \frac{1}{x} \, dx = \ln|x| + C$$

### Sum and Difference Rules

$$\int [f(x) \pm g(x)] \, dx = \int f(x) \, dx \pm \int g(x) \, dx$$

**Example**:
$$\int (3x^2 + 2x - 5) \, dx = \int 3x^2 \, dx + \int 2x \, dx - \int 5 \, dx$$
$$= x^3 + x^2 - 5x + C$$

### Constant Multiple Rule

$$\int k \cdot f(x) \, dx = k \cdot \int f(x) \, dx$$

**Example**:
$$\int 4x^3 \, dx = 4 \cdot \frac{x^4}{4} + C = x^4 + C$$

### Definite Integrals

A **definite integral** computes the net accumulation over an interval $[a, b]$:

$$\int_a^b f(x) \, dx = F(b) - F(a)$$

Where $F(x)$ is any antiderivative of $f(x)$.

**Notation**: $F(b) - F(a)$ is often written as $[F(x)]_a^b$ or $F(x)\big|_a^b$.

**Example**: Compute $\int_0^2 3x^2 \, dx$

$$\int 3x^2 \, dx = x^3 + C$$
$$\int_0^2 3x^2 \, dx = [x^3]_0^2 = 2^3 - 0^3 = 8 - 0 = 8$$

### Geometric Interpretation: Area Under a Curve

The definite integral $\int_a^b f(x) \, dx$ represents the **net area** between the curve $f(x)$ and the x-axis from $x = a$ to $x = b$.

- Area **above** the x-axis is **positive**
- Area **below** the x-axis is **negative**

**Visualization**: Imagine the region bounded by the curve, the x-axis, and the vertical lines $x = a$ and $x = b$. The integral gives the net area of this region.

## The Fundamental Theorem of Calculus

### Part 1: Derivative of an Integral

If $F(x) = \int_a^x f(t) \, dt$, then:

$$F'(x) = f(x)$$

This means differentiation and integration are inverse operations.

### Part 2: Evaluating Definite Integrals

If $f(x)$ is continuous on $[a, b]$ and $F(x)$ is any antiderivative of $f(x)$, then:

$$\int_a^b f(x) \, dx = F(b) - F(a)$$

This connects antiderivatives with definite integrals.

**Example**: Evaluate $\int_1^3 (2x + 1) \, dx$

Find antiderivative: $F(x) = x^2 + x$

$$\int_1^3 (2x + 1) \, dx = [x^2 + x]_1^3$$
$$= (3^2 + 3) - (1^2 + 1)$$
$$= (9 + 3) - (1 + 1)$$
$$= 12 - 2 = 10$$

### ML Example: Cumulative Distribution Functions

The Cumulative Distribution Function (CDF) $F(x)$ of a random variable is defined as:

$$F(x) = \int_{-\infty}^x f(t) \, dt$$

Where $f(t)$ is the probability density function (PDF).

By the Fundamental Theorem of Calculus:
$$F'(x) = f(x)$$

The derivative of the CDF gives us the PDF.

## Integration Techniques

### U-Substitution

U-substitution is the reverse of the chain rule for differentiation.

**Procedure**:
1. Identify a part of the integrand as $u$
2. Compute $du = \frac{du}{dx} \, dx$
3. Substitute and integrate with respect to $u$
4. Substitute back to $x$

**Example 1**: $\int 2x(x^2 + 1)^3 \, dx$

Let $u = x^2 + 1$, then $du = 2x \, dx$

$$\int 2x(x^2 + 1)^3 \, dx = \int u^3 \, du = \frac{u^4}{4} + C$$
$$= \frac{(x^2 + 1)^4}{4} + C$$

**Example 2**: $\int e^{3x} \, dx$

Let $u = 3x$, then $du = 3 \, dx$, so $dx = \frac{du}{3}$

$$\int e^{3x} \, dx = \int e^u \cdot \frac{du}{3} = \frac{1}{3}e^u + C = \frac{1}{3}e^{3x} + C$$

### Integration by Parts

Integration by parts is the reverse of the product rule:

$$\int u \, dv = uv - \int v \, du$$

**Procedure**:
1. Choose $u$ and $dv$
2. Compute $du$ and $v = \int dv$
3. Apply the formula

**Example**: $\int x e^x \, dx$

Let $u = x$ and $dv = e^x \, dx$

Then $du = dx$ and $v = e^x$

$$\int x e^x \, dx = x e^x - \int e^x \, dx = x e^x - e^x + C = e^x(x - 1) + C$$

### Common Integral Formulas

**Exponential**:
$$\int e^x \, dx = e^x + C$$
$$\int e^{kx} \, dx = \frac{1}{k}e^{kx} + C$$

**Natural Logarithm**:
$$\int \frac{1}{x} \, dx = \ln|x| + C$$

**Trigonometric**:
$$\int \sin(x) \, dx = -\cos(x) + C$$
$$\int \cos(x) \, dx = \sin(x) + C$$
$$\int \sec^2(x) \, dx = \tan(x) + C$$

## Applications in ML/AI

### Probability Density Functions (PDF)

For a continuous random variable $X$ with PDF $f(x)$:

1. **Non-negativity**: $f(x) \geq 0$ for all $x$
2. **Normalization**: $\int_{-\infty}^{\infty} f(x) \, dx = 1$

**Example**: Exponential Distribution

$$f(x) = \lambda e^{-\lambda x} \text{ for } x \geq 0$$

Verify normalization:
$$\int_0^{\infty} \lambda e^{-\lambda x} \, dx = \lambda \left[\frac{-e^{-\lambda x}}{\lambda}\right]_0^{\infty}$$
$$= \left[-e^{-\lambda x}\right]_0^{\infty} = 0 - (-1) = 1$$

### Expected Value

The expected value (mean) of a continuous random variable:

$$E[X] = \int_{-\infty}^{\infty} x \cdot f(x) \, dx$$

**Example**: Expected value of exponential distribution

$$E[X] = \int_0^{\infty} x \cdot \lambda e^{-\lambda x} \, dx = \frac{1}{\lambda}$$

### Variance

$$\text{Var}(X) = E[X^2] - (E[X])^2 = \int_{-\infty}^{\infty} x^2 \cdot f(x) \, dx - \mu^2$$

Where $\mu = E[X]$.

### Normal Distribution

The PDF of a normal distribution $N(\mu, \sigma^2)$:

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

The integral over all real numbers equals 1:

$$\int_{-\infty}^{\infty} \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}} \, dx = 1$$

This is the famous **Gaussian integral**.

### Area Under ROC Curve (AUC)

The Receiver Operating Characteristic (ROC) curve plots the True Positive Rate (TPR) against the False Positive Rate (FPR). The Area Under the Curve (AUC) is computed as:

$$\text{AUC} = \int_0^1 \text{TPR}(\text{FPR}) \, d(\text{FPR})$$

AUC ranges from 0 to 1:
- AUC = 0.5: Random classifier
- AUC = 1.0: Perfect classifier
- AUC < 0.5: Worse than random (can be inverted)

### Cumulative Distribution Functions

The CDF $F(x)$ gives the probability that $X \leq x$:

$$F(x) = P(X \leq x) = \int_{-\infty}^x f(t) \, dt$$

**Example**: For exponential distribution:

$$F(x) = \int_0^x \lambda e^{-\lambda t} \, dt = 1 - e^{-\lambda x} \text{ for } x \geq 0$$

## Code Examples

### Python: Symbolic Integration

```python
import sympy as sp

# Define symbol
x = sp.symbols('x')

# Define functions
f1 = 3*x**2 + 2*x - 5
f2 = sp.exp(2*x)
f3 = x * sp.exp(x)

# Compute indefinite integrals
F1 = sp.integrate(f1, x)
F2 = sp.integrate(f2, x)
F3 = sp.integrate(f3, x)

print("Indefinite Integrals:")
print(f"∫(3x² + 2x - 5)dx = {F1}")
print(f"∫e^(2x)dx = {F2}")
print(f"∫x·e^xdx = {F3}\n")

# Compute definite integrals
definite1 = sp.integrate(f1, (x, 0, 2))
definite2 = sp.integrate(f2, (x, 0, 1))

print("Definite Integrals:")
print(f"∫₀² (3x² + 2x - 5)dx = {definite1}")
print(f"∫₀¹ e^(2x)dx = {definite2}")
```

### Python: Numerical Integration

```python
import numpy as np
from scipy.integrate import quad

# Define functions
def f1(x):
    return x**2

def f2(x):
    return np.exp(-x**2)

# Numerical integration using scipy
result1, error1 = quad(f1, 0, 2)
result2, error2 = quad(f2, -np.inf, np.inf)

print("Numerical Integration:")
print(f"∫₀² x²dx = {result1:.6f} (error: {error1:.2e})")
print(f"∫₋∞^∞ e^(-x²)dx = {result2:.6f} (error: {error2:.2e})")
print(f"√π = {np.sqrt(np.pi):.6f}")
```

### Python: Riemann Sums (Approximating Integrals)

```python
import numpy as np

def riemann_sum(f, a, b, n, method='left'):
    """
    Approximate integral using Riemann sums
    f: function to integrate
    a, b: integration limits
    n: number of subintervals
    method: 'left', 'right', or 'midpoint'
    """
    dx = (b - a) / n
    x = np.linspace(a, b, n + 1)
    
    if method == 'left':
        x_eval = x[:-1]
    elif method == 'right':
        x_eval = x[1:]
    elif method == 'midpoint':
        x_eval = (x[:-1] + x[1:]) / 2
    
    return np.sum(f(x_eval) * dx)

# Define function
def f(x):
    return x**2

# Exact value
exact = 8.0  # ∫₀² x²dx = 8

# Approximate with different methods and n
for n in [10, 100, 1000]:
    left = riemann_sum(f, 0, 2, n, 'left')
    right = riemann_sum(f, 0, 2, n, 'right')
    midpoint = riemann_sum(f, 0, 2, n, 'midpoint')
    
    print(f"n = {n}:")
    print(f"  Left Riemann: {left:.6f} (error: {abs(left - exact):.6f})")
    print(f"  Right Riemann: {right:.6f} (error: {abs(right - exact):.6f})")
    print(f"  Midpoint: {midpoint:.6f} (error: {abs(midpoint - exact):.6f})")
```

### Python: Probability Distributions

```python
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, expon

# Normal distribution
mu, sigma = 0, 1

# PDF of normal distribution
def normal_pdf(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)

# CDF of normal distribution
def normal_cdf(x, mu, sigma):
    return quad(normal_pdf, -np.inf, x, args=(mu, sigma))[0]

# Calculate probabilities
print("Normal Distribution N(0, 1):")
print(f"P(X ≤ 0) = {normal_cdf(0, 0, 1):.6f}")
print(f"P(X ≤ 1) = {normal_cdf(1, 0, 1):.6f}")
print(f"P(-1 ≤ X ≤ 1) = {normal_cdf(1, 0, 1) - normal_cdf(-1, 0, 1):.6f}")

# Expected value of normal distribution
E_X = quad(lambda x: x * normal_pdf(x, 0, 1), -np.inf, np.inf)[0]
print(f"E[X] = {E_X:.6f}\n")

# Exponential distribution
lambda_param = 2

def exp_pdf(x, lambda_param):
    return lambda_param * np.exp(-lambda_param * x) if x >= 0 else 0

# Verify normalization
norm = quad(exp_pdf, 0, np.inf, args=(lambda_param,))[0]
print(f"Exponential Distribution (λ = {lambda_param}):")
print(f"∫₀^∞ f(x)dx = {norm:.6f}")

# Expected value
E_X_exp = quad(lambda x: x * exp_pdf(x, lambda_param), 0, np.inf)[0]
print(f"E[X] = {E_X_exp:.6f} (theoretical: {1/lambda_param:.6f})")
```

### Python: AUC Calculation

```python
import numpy as np
from sklearn.metrics import roc_curve, auc
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Generate synthetic data
X, y = make_classification(n_samples=1000, n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a classifier
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Get predictions
y_scores = model.predict_proba(X_test)[:, 1]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_scores)

# Calculate AUC using trapezoidal rule
roc_auc = auc(fpr, tpr)

print("ROC Analysis:")
print(f"AUC (using sklearn): {roc_auc:.6f}")

# Manual calculation using trapezoidal rule
def trapezoidal_rule(x, y):
    """Calculate area under curve using trapezoidal rule"""
    return np.trapz(y, x)

manual_auc = trapezoidal_rule(fpr, tpr)
print(f"AUC (manual trapezoidal): {manual_auc:.6f}")

# Interpretation
if roc_auc > 0.9:
    print("Excellent classifier!")
elif roc_auc > 0.8:
    print("Good classifier")
elif roc_auc > 0.7:
    print("Fair classifier")
else:
    print("Poor classifier")
```

### Python: Expected Value and Variance

```python
import numpy as np
from scipy.integrate import quad

def expected_value(pdf, lower, upper, *args):
    """Calculate expected value E[X]"""
    integrand = lambda x: x * pdf(x, *args)
    return quad(integrand, lower, upper)[0]

def variance(pdf, lower, upper, *args):
    """Calculate variance Var(X) = E[X²] - (E[X])²"""
    E_X = expected_value(pdf, lower, upper, *args)
    integrand = lambda x: x**2 * pdf(x, *args)
    E_X2 = quad(integrand, lower, upper)[0]
    return E_X2 - E_X**2

# Exponential distribution
def exp_pdf(x, lambda_param):
    return lambda_param * np.exp(-lambda_param * x) if x >= 0 else 0

lambda_param = 2
E_X = expected_value(exp_pdf, 0, np.inf, lambda_param)
Var_X = variance(exp_pdf, 0, np.inf, lambda_param)

print("Exponential Distribution:")
print(f"λ = {lambda_param}")
print(f"E[X] = {E_X:.6f} (theoretical: {1/lambda_param:.6f})")
print(f"Var(X) = {Var_X:.6f} (theoretical: {1/lambda_param**2:.6f})")

# Normal distribution
def normal_pdf(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)

mu, sigma = 5, 2
E_X_norm = expected_value(normal_pdf, -np.inf, np.inf, mu, sigma)
Var_X_norm = variance(normal_pdf, -np.inf, np.inf, mu, sigma)

print("\nNormal Distribution:")
print(f"μ = {mu}, σ = {sigma}")
print(f"E[X] = {E_X_norm:.6f} (theoretical: {mu:.6f})")
print(f"Var(X) = {Var_X_norm:.6f} (theoretical: {sigma**2:.6f})")
```

## Summary

### Key Takeaways

1. **Indefinite Integrals**: Antiderivatives of functions. Always include the constant of integration $+C$.

2. **Definite Integrals**: Compute net accumulation over an interval. $\int_a^b f(x) \, dx = F(b) - F(a)$.

3. **Area Under Curve**: Geometric interpretation of definite integrals. Area above x-axis is positive, below is negative.

4. **Fundamental Theorem of Calculus**: Connects differentiation and integration. They are inverse operations.

5. **Integration Techniques**:
   - U-substitution: Reverse of chain rule
   - Integration by parts: Reverse of product rule

6. **Probability Applications**:
   - PDF normalization: $\int_{-\infty}^{\infty} f(x) \, dx = 1$
   - Expected value: $E[X] = \int_{-\infty}^{\infty} x \cdot f(x) \, dx$
   - CDF: $F(x) = \int_{-\infty}^x f(t) \, dt$

7. **ML Applications**:
   - Computing probabilities from PDFs
   - Calculating AUC-ROC for model evaluation
   - Working with continuous probability distributions
   - Bayesian inference

8. **Gaussian Integral**: $\int_{-\infty}^{\infty} e^{-x^2} \, dx = \sqrt{\pi}$ is fundamental to the normal distribution.

9. **Numerical Integration**: When analytical solutions are difficult, use numerical methods like Riemann sums or quadrature.

10. **Practical Importance**: Understanding integrals is crucial for probabilistic modeling and evaluating ML models.

### Related Topics

- **Derivatives**: The inverse operation of integration
- **Probability Basics**: Foundation for understanding probability distributions
- **Statistics Basics**: Using integrals for expected values and variance
- **Probability Distributions**: Working with various continuous distributions

### Practice Problems

1. Find the indefinite integral: $\int (3x^2 - 4x + 5) \, dx$

2. Evaluate the definite integral: $\int_0^{\pi} \sin(x) \, dx$

3. Use u-substitution to find: $\int 2x e^{x^2} \, dx$

4. For the exponential distribution with $\lambda = 3$, verify that the PDF integrates to 1 over $[0, \infty)$.

5. Calculate the expected value of a uniform distribution on $[a, b]$.

### References

- Khan Academy: Calculus - Integrals
- 3Blue1Brown: Essence of Calculus
- "Calculus" by Michael Spivak
- "Probability and Statistics" by Degroot and Schervish
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
