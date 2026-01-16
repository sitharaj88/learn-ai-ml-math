---
title: "Basic Optimization"
description: "Introduction to finding optimal solutions, focusing on unconstrained optimization and gradient-based methods."
readingTime: "5 hours"
prerequisites: "Derivatives, Linear Algebra"
---

# Basic Optimization

## Introduction

Optimization is the process of finding the best solution from all possible solutions. In machine learning and artificial intelligence, optimization is at the heart of training models—we optimize parameters to minimize loss functions or maximize performance metrics.

Understanding optimization is essential for:
- Training neural networks and other ML models
- Finding optimal hyperparameters
- Understanding how algorithms learn
- Debugging training issues
- Designing better optimization algorithms

This topic covers fundamental optimization concepts and gradient-based methods that power modern ML.

## Optimization Problems

### Objective Functions

An **objective function** (also called cost, loss, or utility function) measures how good a solution is:

- **Minimization problem**: Find $\mathbf{x}$ that minimizes $f(\mathbf{x})$
- **Maximization problem**: Find $\mathbf{x}$ that maximizes $f(\mathbf{x})$

**Notation**:
$$\min_{\mathbf{x}} f(\mathbf{x}) \quad \text{or} \quad \max_{\mathbf{x}} f(\mathbf{x})$$

**Example**: Minimize $f(x) = x^2 - 4x + 5$

This is a quadratic function with a single minimum.

### Decision Variables

**Decision variables** (or parameters) are the values we can adjust to optimize the objective function.

**ML Example**: In neural network training:
- Decision variables: Weights $\mathbf{W}$ and biases $\mathbf{b}$
- Objective function: Loss function $L(\mathbf{W}, \mathbf{b})$
- Goal: Find $\mathbf{W}^*, \mathbf{b}^*$ that minimize loss

### Constraints

**Constraints** restrict the feasible region of solutions:

- **Equality constraints**: $g(\mathbf{x}) = 0$
- **Inequality constraints**: $h(\mathbf{x}) \leq 0$

**Unconstrained optimization**: No constraints on decision variables.

**Constrained optimization**: Decision variables must satisfy constraints.

**ML Example**: L2 regularization can be viewed as constrained optimization:
- Minimize loss subject to $\|\mathbf{w}\|_2^2 \leq C$

## Local and Global Optima

### Local Minima and Maxima

A **local minimum** at $\mathbf{x}^*$ is a point where $f(\mathbf{x}^*) \leq f(\mathbf{x})$ for all $\mathbf{x}$ in a neighborhood of $\mathbf{x}^*$.

A **local maximum** at $\mathbf{x}^*$ is a point where $f(\mathbf{x}^*) \geq f(\mathbf{x})$ for all $\mathbf{x}$ in a neighborhood of $\mathbf{x}^*$.

**Visualization**: Imagine a landscape with multiple valleys and hills. Each valley is a local minimum; each hill is a local maximum.

### Global Minima and Maxima

A **global minimum** at $\mathbf{x}^*$ is a point where $f(\mathbf{x}^*) \leq f(\mathbf{x})$ for **all** $\mathbf{x}$ in the domain.

A **global maximum** at $\mathbf{x}^*$ is a point where $f(\mathbf{x}^*) \geq f(\mathbf{x})$ for **all** $\mathbf{x}$ in the domain.

**Example**: For $f(x) = x^2$, $x = 0$ is both a local and global minimum.

**Example**: For $f(x) = x^4 - 4x^2$, there are:
- Local (and global) maximum at $x = 0$
- Two local (and global) minima at $x = \pm\sqrt{2}$

### Finding Critical Points

For a function $f(x)$, critical points occur where:

$$f'(x) = 0 \quad \text{or} \quad f'(x) \text{ is undefined}$$

**Second derivative test**:
- $f''(x) > 0$: Local minimum
- $f''(x) < 0$: Local maximum
- $f''(x) = 0$: Test is inconclusive (could be inflection point)

**Example**: Find minima of $f(x) = x^2 - 4x + 5$

$$f'(x) = 2x - 4 = 0 \Rightarrow x = 2$$
$$f''(x) = 2 > 0 \Rightarrow \text{Local minimum at } x = 2$$

### ML Example: Loss Landscapes

In deep learning, loss functions often have many local minima due to:
- High dimensionality
- Non-convexity
- Complex interactions between parameters

**Challenge**: Gradient descent might get stuck in poor local minima instead of finding global minimum.

**Solutions**:
- Multiple random initializations
- Momentum-based methods
- Stochastic gradient descent (noise helps escape local minima)

## Convexity

### Convex Functions

A function $f$ is **convex** if for any two points $\mathbf{x}, \mathbf{y}$ and any $\lambda \in [0, 1]$:

$$f(\lambda \mathbf{x} + (1-\lambda)\mathbf{y}) \leq \lambda f(\mathbf{x}) + (1-\lambda) f(\mathbf{y})$$

**Intuition**: Line segment between any two points on the graph lies above or on the graph.

**Examples of convex functions**:
- $f(x) = x^2$ (quadratic)
- $f(x) = e^x$ (exponential)
- $f(x) = -\log(x)$ for $x > 0$ (negative log)
- $f(\mathbf{x}) = \|\mathbf{x}\|_2$ (L2 norm)

**Examples of non-convex functions**:
- $f(x) = x^3$ (cubic)
- $f(x) = \sin(x)$ (sine wave)
- Most neural network loss functions

### Properties of Convex Functions

1. **Single global minimum**: No local minima that aren't global
2. **Any local minimum is global**: If you find a minimum, it's the best
3. **Gradient descent always converges**: To global minimum (with appropriate learning rate)

### Checking Convexity

**For twice-differentiable functions**:
- Convex if $f''(x) \geq 0$ for all $x$ (1D)
- Convex if Hessian $\mathbf{H}(\mathbf{x})$ is positive semidefinite (multidimensional)

**Example**: $f(x) = x^2$ is convex because $f''(x) = 2 > 0$ for all $x$.

**Example**: $f(x) = x^3$ is not convex because $f''(x) = 6x$ changes sign.

### ML Example: Convex vs Non-Convex Loss

**Convex**: Linear regression with MSE loss
$$L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^n (y_i - \mathbf{w}^T\mathbf{x}_i)^2$$

This is convex in $\mathbf{w}$, so gradient descent finds global optimum.

**Non-Convex**: Neural network loss functions
$$L(\mathbf{W}) = \frac{1}{n}\sum_{i=1}^n \|y_i - f(\mathbf{x}_i; \mathbf{W})\|^2$$

This is non-convex in $\mathbf{W}$, so optimization is challenging.

## Gradient Descent

### The Algorithm

**Gradient descent** iteratively moves parameters in direction of steepest descent:

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \nabla f(\mathbf{x}_t)$$

Where:
- $\mathbf{x}_t$ is current parameter value at iteration $t$
- $\alpha$ is the learning rate (step size)
- $\nabla f(\mathbf{x}_t)$ is the gradient at $\mathbf{x}_t$

**Intuition**: Imagine standing on a hill. The gradient points uphill (direction of steepest ascent). To go downhill, we move in the opposite direction.

### Step-by-Step Process

1. **Initialize**: Choose starting point $\mathbf{x}_0$
2. **Compute gradient**: $\nabla f(\mathbf{x}_t)$
3. **Update**: $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \nabla f(\mathbf{x}_t)$
4. **Repeat**: Until convergence or maximum iterations

### Example: Minimizing a Quadratic

Minimize $f(x) = x^2 - 4x + 5$

$$f'(x) = 2x - 4$$

Gradient descent update:
$$x_{t+1} = x_t - \alpha(2x_t - 4)$$

With $\alpha = 0.1$ and $x_0 = 0$:

| Iteration | $x_t$ | $f'(x_t)$ | $x_{t+1}$ |
|-----------|--------|-------------|-------------|
| 0 | 0.00 | -4.00 | 0.40 |
| 1 | 0.40 | -3.20 | 0.72 |
| 2 | 0.72 | -2.56 | 0.98 |
| ... | ... | ... | ... |
| ∞ | 2.00 | 0.00 | 2.00 |

Converges to $x = 2$, which is the minimum.

### Learning Rate Selection

The **learning rate** $\alpha$ controls step size:

- **Too small**: Slow convergence
- **Too large**: May overshoot or diverge
- **Just right**: Fast, stable convergence

**Strategies**:
- **Fixed learning rate**: Same $\alpha$ throughout
- **Learning rate schedules**: Decrease $\alpha$ over time
- **Adaptive learning rates**: Adjust $\alpha$ based on gradients (Adam, RMSprop)

### Convergence Criteria

Stop gradient descent when:
1. **Gradient magnitude is small**: $\|\nabla f(\mathbf{x}_t)\| < \epsilon$
2. **Change in parameters is small**: $\|\mathbf{x}_{t+1} - \mathbf{x}_t\| < \epsilon$
3. **Change in objective is small**: $|f(\mathbf{x}_{t+1}) - f(\mathbf{x}_t)| < \epsilon$
4. **Maximum iterations reached**

## Stochastic Gradient Descent (SGD)

### Motivation

For large datasets, computing gradient over all samples is expensive.

**SGD approximation**: Use gradient from a single (or small batch of) sample(s):

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \nabla \ell(\mathbf{x}_t; \mathbf{x}_i, y_i)$$

Where $\ell$ is the loss for a single sample $(\mathbf{x}_i, y_i)$.

### SGD Algorithm

1. **Shuffle** the dataset
2. **For each sample** $(\mathbf{x}_i, y_i)$:
   - Compute gradient: $\nabla \ell(\mathbf{x}_t; \mathbf{x}_i, y_i)$
   - Update: $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \nabla \ell(\mathbf{x}_t; \mathbf{x}_i, y_i)$
3. **Repeat** for multiple epochs

### Comparison: GD vs SGD

| Aspect | Gradient Descent | Stochastic Gradient Descent |
|---------|----------------|---------------------------|
| **Gradient** | Full dataset | Single sample (or mini-batch) |
| **Computation per iteration** | Expensive | Cheap |
| **Convergence** | Smooth, predictable | Noisy, stochastic |
| **Memory** | Needs full dataset | Can process online |
| **Use case** | Small datasets | Large datasets |

### Mini-Batch Gradient Descent

**Compromise**: Use gradient from small batch of samples:

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \frac{1}{|B|}\sum_{i \in B} \nabla \ell(\mathbf{x}_t; \mathbf{x}_i, y_i)$$

Where $B$ is the mini-batch.

**Benefits**:
- More stable than SGD
- More efficient than full GD
- Can leverage vectorized operations

**Common batch sizes**: 32, 64, 128, 256

## ML/AI Applications

### Training Neural Networks

Neural network training is optimization:

**Objective**: Minimize loss function

$$\min_{\mathbf{W}, \mathbf{b}} L(\mathbf{W}, \mathbf{b}) = \frac{1}{n}\sum_{i=1}^n \ell(f(\mathbf{x}_i; \mathbf{W}, \mathbf{b}), y_i)$$

**Method**: Gradient descent (or variants) with backpropagation for gradients

**Update rule**:

$$\mathbf{W}_{t+1} = \mathbf{W}_t - \alpha \frac{\partial L}{\partial \mathbf{W}}$$
$$\mathbf{b}_{t+1} = \mathbf{b}_t - \alpha \frac{\partial L}{\partial \mathbf{b}}$$

### Linear Regression

**Objective**: Minimize mean squared error

$$\min_{\mathbf{w}} \frac{1}{n}\sum_{i=1}^n (y_i - \mathbf{w}^T\mathbf{x}_i)^2$$

**Gradient**:

$$\nabla L(\mathbf{w}) = -\frac{2}{n}\mathbf{X}^T(\mathbf{y} - \mathbf{X}\mathbf{w})$$

**Update**:

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \frac{2}{n}\mathbf{X}^T(\mathbf{y} - \mathbf{X}\mathbf{w}_t)$$

### Logistic Regression

**Objective**: Minimize cross-entropy loss

$$\min_{\mathbf{w}} -\frac{1}{n}\sum_{i=1}^n [y_i \log(\sigma(\mathbf{w}^T\mathbf{x}_i)) + (1-y_i)\log(1-\sigma(\mathbf{w}^T\mathbf{x}_i))]$$

Where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the sigmoid function.

**Gradient**:

$$\nabla L(\mathbf{w}) = \frac{1}{n}\mathbf{X}^T(\sigma(\mathbf{X}\mathbf{w}) - \mathbf{y})$$

### Hyperparameter Tuning

**Hyperparameters**: Settings not learned from data (e.g., learning rate, regularization strength).

**Optimization**: Often done via:
- **Grid search**: Try all combinations in a grid
- **Random search**: Try random combinations
- **Bayesian optimization**: Model performance as function of hyperparameters

**Example**: Optimize learning rate $\alpha$ and regularization $\lambda$:

$$\min_{\alpha, \lambda} \text{Validation Loss}(\alpha, \lambda)$$

## Common Optimization Challenges

### Vanishing Gradients

**Problem**: Gradients become very small in deep networks, preventing learning.

**Cause**: Repeated multiplication by small derivatives (e.g., sigmoid).

**Solutions**:
- Use ReLU activation instead of sigmoid/tanh
- Use batch normalization
- Use residual connections
- Use gradient clipping

### Exploding Gradients

**Problem**: Gradients become very large, causing unstable updates.

**Cause**: Repeated multiplication by large derivatives.

**Solutions**:
- Gradient clipping: $\nabla \leftarrow \text{clip}(\nabla, -\epsilon, \epsilon)$
- Use careful initialization
- Use batch normalization

### Saddle Points

**Problem**: Points where gradient is zero but not a minimum or maximum.

**Characteristics**:
- Gradient is zero: $\nabla f(\mathbf{x}) = \mathbf{0}$
- Not a minimum or maximum
- Common in high-dimensional spaces

**Solutions**:
- Use momentum-based methods
- Use stochastic gradient descent (noise helps escape)
- Use second-order methods

### Plateaus

**Problem**: Regions where gradient is very small, causing slow progress.

**Solutions**:
- Use momentum
- Use adaptive learning rates
- Use learning rate schedules

## Code Examples

### Python: Gradient Descent

```python
import numpy as np

def gradient_descent(f, df, x0, alpha=0.1, max_iter=1000, tol=1e-6):
    """
    Gradient descent optimization
    f: Objective function
    df: Gradient function
    x0: Initial point
    alpha: Learning rate
    max_iter: Maximum iterations
    tol: Tolerance for convergence
    """
    x = x0
    history = [x]
    
    for i in range(max_iter):
        grad = df(x)
        x_new = x - alpha * grad
        
        # Check convergence
        if np.abs(x_new - x) < tol:
            print(f"Converged after {i} iterations")
            break
        
        x = x_new
        history.append(x)
    
    return x, history

# Example: Minimize f(x) = x² - 4x + 5
def f(x):
    return x**2 - 4*x + 5

def df(x):
    return 2*x - 4

# Run gradient descent
x0 = 0.0
x_opt, history = gradient_descent(f, df, x0, alpha=0.1)

print(f"Initial point: x = {x0}")
print(f"Optimal point: x = {x_opt:.6f}")
print(f"Optimal value: f(x) = {f(x_opt):.6f}")
print(f"True minimum: x = 2.0")
```

### Python: SGD for Linear Regression

```python
import numpy as np

def sgd_linear_regression(X, y, alpha=0.01, epochs=100, batch_size=32):
    """
    Stochastic Gradient Descent for Linear Regression
    X: Feature matrix (n_samples, n_features)
    y: Target vector (n_samples,)
    alpha: Learning rate
    epochs: Number of passes through data
    batch_size: Mini-batch size
    """
    n_samples, n_features = X.shape
    
    # Initialize weights
    w = np.zeros(n_features)
    loss_history = []
    
    for epoch in range(epochs):
        # Shuffle data
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        # Mini-batch SGD
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # Predictions
            y_pred = X_batch @ w
            
            # Gradient: (1/m) * X^T (Xw - y)
            grad = (1/len(X_batch)) * X_batch.T @ (y_pred - y_batch)
            
            # Update
            w = w - alpha * grad
        
        # Compute loss
        y_pred_all = X @ w
        loss = np.mean((y - y_pred_all)**2)
        loss_history.append(loss)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss = {loss:.6f}")
    
    return w, loss_history

# Sample data
np.random.seed(42)
X = np.random.randn(100, 2)
y = 3*X[:, 0] + 2*X[:, 1] + np.random.randn(100) * 0.1

# Train
w, loss_history = sgd_linear_regression(X, y, alpha=0.01, epochs=100, batch_size=32)

print(f"\nLearned weights: {w}")
print(f"True weights: [3.0, 2.0]")
```

### Python: Comparing GD, SGD, and Mini-Batch

```python
import numpy as np
import matplotlib.pyplot as plt

def gradient_descent_full(X, y, alpha=0.01, epochs=100):
    """Full batch gradient descent"""
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    history = []
    
    for epoch in range(epochs):
        y_pred = X @ w
        grad = (2/n_samples) * X.T @ (y_pred - y)
        w = w - alpha * grad
        
        loss = np.mean((y - y_pred)**2)
        history.append(loss)
    
    return w, history

def sgd(X, y, alpha=0.01, epochs=100):
    """Stochastic gradient descent"""
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    history = []
    
    for epoch in range(epochs):
        indices = np.random.permutation(n_samples)
        
        for i in indices:
            y_pred = X[i] @ w
            grad = 2 * (y_pred - y[i]) * X[i]
            w = w - alpha * grad
        
        y_pred_all = X @ w
        loss = np.mean((y - y_pred_all)**2)
        history.append(loss)
    
    return w, history

def mini_batch_sgd(X, y, alpha=0.01, epochs=100, batch_size=32):
    """Mini-batch stochastic gradient descent"""
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    history = []
    
    for epoch in range(epochs):
        indices = np.random.permutation(n_samples)
        
        for i in range(0, n_samples, batch_size):
            X_batch = X[indices[i:i+batch_size]]
            y_batch = y[indices[i:i+batch_size]]
            
            y_pred = X_batch @ w
            grad = (2/len(X_batch)) * X_batch.T @ (y_pred - y_batch)
            w = w - alpha * grad
        
        y_pred_all = X @ w
        loss = np.mean((y - y_pred_all)**2)
        history.append(loss)
    
    return w, history

# Sample data
np.random.seed(42)
X = np.random.randn(1000, 5)
true_w = np.array([2, -1, 0.5, 3, -2])
y = X @ true_w + np.random.randn(1000) * 0.1

# Compare methods
w_gd, hist_gd = gradient_descent_full(X, y, alpha=0.01, epochs=100)
w_sgd, hist_sgd = sgd(X, y, alpha=0.001, epochs=100)
w_mb, hist_mb = mini_batch_sgd(X, y, alpha=0.01, epochs=100, batch_size=32)

print("Comparison of Optimization Methods:")
print(f"True weights: {true_w}")
print(f"Full GD: {w_gd}")
print(f"SGD: {w_sgd}")
print(f"Mini-batch SGD: {w_mb}")

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(hist_gd, label='Full GD', linewidth=2)
plt.plot(hist_sgd, label='SGD', alpha=0.7)
plt.plot(hist_mb, label='Mini-batch SGD', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Convergence Comparison')
plt.legend()
plt.yscale('log')
plt.grid(True)
plt.show()
```

### Python: Learning Rate Schedules

```python
import numpy as np

def learning_rate_schedule(t, schedule='constant', alpha0=0.1, decay_rate=0.1):
    """
    Learning rate schedules
    t: Current iteration
    schedule: Type of schedule
    alpha0: Initial learning rate
    decay_rate: Decay parameter
    """
    if schedule == 'constant':
        return alpha0
    
    elif schedule == 'exponential':
        return alpha0 * np.exp(-decay_rate * t)
    
    elif schedule == 'inverse':
        return alpha0 / (1 + decay_rate * t)
    
    elif schedule == 'step':
        # Drop learning rate every 100 iterations
        drop_every = 100
        factor = 2 ** (t // drop_every)
        return alpha0 / factor

# Compare schedules
iterations = np.arange(0, 500)
lr_constant = [learning_rate_schedule(t, 'constant') for t in iterations]
lr_exp = [learning_rate_schedule(t, 'exponential', decay_rate=0.01) for t in iterations]
lr_inv = [learning_rate_schedule(t, 'inverse', decay_rate=0.01) for t in iterations]
lr_step = [learning_rate_schedule(t, 'step') for t in iterations]

print("Learning Rate Schedules:")
for i in [0, 50, 100, 200, 400]:
    print(f"Iteration {i}:")
    print(f"  Constant: {lr_constant[i]:.6f}")
    print(f"  Exponential: {lr_exp[i]:.6f}")
    print(f"  Inverse: {lr_inv[i]:.6f}")
    print(f"  Step: {lr_step[i]:.6f}")
```

### Python: Convexity Check

```python
import numpy as np

def is_convex_1d(f, x_range):
    """
    Check convexity of 1D function by checking second derivative
    f: Function
    x_range: Range of x values to check
    """
    # Numerical second derivative
    h = 1e-5
    second_derivatives = []
    
    for x in x_range:
        f_double_prime = (f(x + h) - 2*f(x) + f(x - h)) / (h**2)
        second_derivatives.append(f_double_prime)
    
    second_derivatives = np.array(second_derivatives)
    is_convex = np.all(second_derivatives >= -1e-10)  # Allow small numerical errors
    
    return is_convex, second_derivatives

# Test functions
def f_convex(x):
    return x**2 - 4*x + 5

def f_non_convex(x):
    return x**3 - 6*x

x_range = np.linspace(-5, 5, 100)

is_convex_1, second_deriv_1 = is_convex_1d(f_convex, x_range)
is_convex_2, second_deriv_2 = is_convex_1d(f_non_convex, x_range)

print("Convexity Check:")
print(f"\nFunction 1: f(x) = x² - 4x + 5")
print(f"Is convex: {is_convex_1}")
print(f"Second derivative range: [{np.min(second_deriv_1):.6f}, {np.max(second_deriv_1):.6f}]")

print(f"\nFunction 2: f(x) = x³ - 6x")
print(f"Is convex: {is_convex_2}")
print(f"Second derivative range: [{np.min(second_deriv_2):.6f}, {np.max(second_deriv_2):.6f}]")
```

### Python: Finding Optima

```python
import numpy as np
from scipy.optimize import minimize

def find_optima(f, df, x0):
    """
    Find local optima using gradient descent and scipy
    f: Objective function
    df: Gradient function
    x0: Initial guess
    """
    # Gradient descent
    x_gd, history = gradient_descent(f, df, x0, alpha=0.1)
    
    # SciPy minimize (more sophisticated)
    result_scipy = minimize(f, x0, method='BFGS')
    
    print("Optimization Results:")
    print(f"Gradient Descent:")
    print(f"  Optimal x: {x_gd:.6f}")
    print(f"  Optimal f(x): {f(x_gd):.6f}")
    
    print(f"\nSciPy BFGS:")
    print(f"  Optimal x: {result_scipy.x[0]:.6f}")
    print(f"  Optimal f(x): {result_scipy.fun:.6f}")
    print(f"  Success: {result_scipy.success}")
    
    return x_gd, result_scipy.x[0]

# Example: f(x) = x⁴ - 4x²
def f(x):
    return x**4 - 4*x**2

def df(x):
    return 4*x**3 - 8*x

# Find optima from different starting points
print("Finding Optima for f(x) = x⁴ - 4x²")
print("=" * 50)

for x0 in [-3, -1, 0, 1, 3]:
    print(f"\nStarting from x = {x0}:")
    x_opt_gd, x_opt_scipy = find_optima(f, df, x0)

# Analytical solution
print(f"\nAnalytical Solution:")
print(f"Critical points: f'(x) = 0")
print(f"4x³ - 8x = 0")
print(f"4x(x² - 2) = 0")
print(f"x = 0, x = ±√2 ≈ ±1.414")
print(f"\nAt x = 0: f''(0) = -8 < 0 (local maximum)")
print(f"At x = ±√2: f''(±√2) = 24 > 0 (local minima)")
```

## Summary

### Key Takeaways

1. **Optimization Problems**: Find parameters that minimize or maximize an objective function. Decision variables are what we adjust; constraints restrict feasible solutions.

2. **Local vs Global Optima**: Local optima are best in a neighborhood; global optima are best overall. Non-convex functions can have multiple local optima.

3. **Convex Functions**: Functions where line segment between any two points lies above the graph. Convex functions have single global minimum.

4. **Gradient Descent**: Iterative algorithm that moves parameters opposite to gradient direction. $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha \nabla f(\mathbf{x}_t)$.

5. **Learning Rate**: Controls step size in gradient descent. Too small: slow; too large: unstable.

6. **Stochastic Gradient Descent**: Uses gradient from single sample or mini-batch. Faster per iteration but noisier convergence.

7. **Convergence Criteria**: Stop when gradient is small, parameters change little, or maximum iterations reached.

8. **ML Applications**:
    - Training neural networks via gradient descent
    - Optimizing linear and logistic regression
    - Hyperparameter tuning
    - Finding optimal model parameters

9. **Challenges**: Vanishing/exploding gradients, saddle points, and plateaus can hinder optimization.

10. **Practical Importance**: Understanding optimization is crucial for training ML models effectively and debugging training issues.

### Related Topics

- **Derivatives**: Foundation for computing gradients
- **Linear Algebra Fundamentals**: Working with gradients and parameter vectors
- **Gradient Descent Advanced**: Momentum, adaptive learning rates, and second-order methods
- **Multivariate Calculus**: Gradients and Hessians for multi-dimensional optimization

### Practice Problems

1. Find the minimum of $f(x) = 2x^2 - 8x + 10$ using calculus and verify with gradient descent.

2. Is $f(x) = e^x$ convex? Justify your answer.

3. Implement gradient descent to minimize $f(x, y) = x^2 + 2y^2$ starting from $(3, 3)$.

4. Compare convergence of full batch GD and SGD for a simple linear regression problem.

5. What happens to gradient descent if the learning rate is too large? Provide a specific example.

### References

- Khan Academy: Optimization
- 3Blue1Brown: Essence of Calculus (Gradient Descent)
- "Convex Optimization" by Stephen Boyd and Lieven Vandenberghe
- "Numerical Optimization" by Jorge Nocedal and Stephen Wright
- "Deep Learning" by Ian Goodfellow, Yoshua Bengio, and Aaron Courville
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
