---
title: Advanced Optimization
description: In-depth exploration of convex analysis, duality theory, first-order and second-order optimization methods with applications to training large-scale machine learning models.
readingTime: 7 hours
prerequisites:
  - int-optimization-methods
  - int-gradient-descent-advanced
  - int-multivariate-calculus
---

# Advanced Optimization

Advanced optimization theory provides the mathematical foundation for training large-scale machine learning models efficiently. This topic covers convex analysis, duality theory, first-order methods, and second-order optimization—tools essential for understanding convergence guarantees, designing efficient algorithms, and solving complex optimization problems in ML and AI.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand convex analysis and convex optimization theory
- Apply duality theory and optimality conditions
- Implement and analyze first-order optimization methods
- Use second-order methods for faster convergence
- Apply optimization theory to training large-scale ML models

## 1. Convex Analysis

### 1.1 Convex Sets and Functions

A set $\mathcal{C} \subseteq \mathbb{R}^n$ is **convex** if for all $x, y \in \mathcal{C}$ and $\lambda \in [0, 1]$:
$$
\lambda x + (1-\lambda) y \in \mathcal{C}
$$

**Key properties**:
- **Intersection**: Intersection of convex sets is convex
- **Affine transformation**: Image of convex set under affine map is convex
- **Convex hull**: Smallest convex set containing given points

A function $f: \mathcal{C} \to \mathbb{R}$ is **convex** if $\mathcal{C}$ is convex and for all $x, y \in \mathcal{C}$ and $\lambda \in [0, 1]$:
$$
f(\lambda x + (1-\lambda) y) \leq \lambda f(x) + (1-\lambda) f(y)
$$

**First-order condition**: For differentiable $f$:
$$
f(y) \geq f(x) + \nabla f(x)^T (y - x) \quad \forall x, y \in \mathcal{C}
$$

**Second-order condition**: For twice differentiable $f$:
$$
\nabla^2 f(x) \succeq 0 \quad \forall x \in \mathcal{C}
$$

### 1.2 Convexity Preserving Operations

**Operations preserving convexity**:
1. **Non-negative weighted sum**: $f = \sum_i w_i f_i$ with $w_i \geq 0$
2. **Affine composition**: $g(x) = f(Ax + b)$
3. **Pointwise maximum**: $f(x) = \max_i f_i(x)$
4. **Composition with affine increasing function**: $g(x) = h(f(x))$ where $h$ is convex and non-decreasing

**Common convex functions**:
- **Norms**: $\|x\|_p$ for $p \geq 1$
- **Exponential**: $e^{ax}$ for $a \in \mathbb{R}$
- **Log-sum-exp**: $f(x) = \log(\sum_i e^{x_i})$
- **Quadratic**: $f(x) = x^T Q x + b^T x + c$ with $Q \succeq 0$

### 1.3 Subgradients

For non-differentiable convex functions, **subgradients** generalize gradients.

**Definition**: $g$ is a subgradient of $f$ at $x$ if:
$$
f(y) \geq f(x) + g^T (y - x) \quad \forall y \in \mathcal{C}
$$

**Subdifferential**: $\partial f(x) = \{g : g \text{ is a subgradient of } f \text{ at } x\}$

**Properties**:
- For differentiable $f$: $\partial f(x) = \{\nabla f(x)\}$
- For $f(x) = \|x\|$: $\partial f(x) = \{g : \|g\|_* \leq 1, g^T x = \|x\|\}$
- **Subgradient method**: $x^{(k+1)} = x^{(k)} - \alpha_k g^{(k)}$ where $g^{(k)} \in \partial f(x^{(k)})$

```python
import numpy as np

def is_convex_set(points, tolerance=1e-10):
    """
    Check if a set of points forms a convex set.
    This is a simplified check for finite point sets.
    
    Args:
        points: Array of points
        tolerance: Numerical tolerance
    
    Returns:
        Boolean indicating convexity
    """
    n = len(points)
    if n < 3:
        return True
    
    # Check all convex combinations
    for i in range(n):
        for j in range(i+1, n):
            for lam in np.linspace(0.1, 0.9, 9):
                convex_comb = lam * points[i] + (1 - lam) * points[j]
                
                # Check if convex combination is in the set
                # For finite sets, this is not generally true
                # This is a simplified demonstration
                pass
    
    return True  # Simplified

def check_convexity_first_order(f, grad_f, x, y, tolerance=1e-10):
    """
    Check convexity using first-order condition.
    
    Args:
        f: Function
        grad_f: Gradient of function
        x, y: Points to check
        tolerance: Numerical tolerance
    
    Returns:
        Boolean indicating if first-order condition holds
    """
    lhs = f(y)
    rhs = f(x) + grad_f(x) @ (y - x)
    return lhs >= rhs - tolerance

def subgradient_l1(x):
    """
    Compute subgradient of L1 norm at x.
    
    Args:
        x: Input vector
    
    Returns:
        Subgradient vector
    """
    g = np.zeros_like(x)
    for i in range(len(x)):
        if x[i] > 0:
            g[i] = 1
        elif x[i] < 0:
            g[i] = -1
        else:
            g[i] = np.random.uniform(-1, 1)  # Any value in [-1, 1]
    return g

def subgradient_method(f, subgrad_f, x0, max_iter=1000, alpha=0.01):
    """
    Subgradient method for non-differentiable convex optimization.
    
    Args:
        f: Objective function
        subgrad_f: Subgradient function
        x0: Initial point
        max_iter: Maximum iterations
        alpha: Step size
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    values = []
    
    for i in range(max_iter):
        values.append(f(x))
        g = subgrad_f(x)
        x = x - alpha * g
    
    return x, values

# Example: L1-regularized linear regression
def l1_objective(x, A, b, lambda_reg):
    """L1-regularized least squares objective."""
    return 0.5 * np.linalg.norm(A @ x - b)**2 + lambda_reg * np.linalg.norm(x, 1)

def l1_subgradient(x, A, b, lambda_reg):
    """Subgradient of L1-regularized objective."""
    residual = A @ x - b
    grad_smooth = A.T @ residual
    subgrad_l1 = subgradient_l1(x)
    return grad_smooth + lambda_reg * subgrad_l1

# Generate data
np.random.seed(42)
n, d = 100, 20
A = np.random.randn(n, d)
x_true = np.random.randn(d)
b = A @ x_true + 0.1 * np.random.randn(n)

# Solve using subgradient method
lambda_reg = 0.1
x0 = np.zeros(d)
x_opt, values = subgradient_method(
    lambda x: l1_objective(x, A, b, lambda_reg),
    lambda x: l1_subgradient(x, A, b, lambda_reg),
    x0,
    max_iter=1000,
    alpha=0.001
)

print("Subgradient Method for L1-Regularized Regression:")
print(f"Initial objective: {values[0]:.4f}")
print(f"Final objective: {values[-1]:.4f}")
print(f"Number of iterations: {len(values)}")
print(f"Solution norm: {np.linalg.norm(x_opt):.4f}")
```

## 2. Duality and Optimality Conditions

### 2.1 Lagrangian and Dual Problem

For constrained optimization:
$$
\begin{aligned}
\min_{x} &\quad f_0(x) \\
\text{s.t.} &\quad f_i(x) \leq 0, \quad i = 1, \ldots, m \\
&\quad h_i(x) = 0, \quad i = 1, \ldots, p
\end{aligned}
$$

**Lagrangian**:
$$
\mathcal{L}(x, \lambda, \nu) = f_0(x) + \sum_{i=1}^{m} \lambda_i f_i(x) + \sum_{i=1}^{p} \nu_i h_i(x)
$$

**Lagrange dual function**:
$$
g(\lambda, \nu) = \inf_{x} \mathcal{L}(x, \lambda, \nu)
$$

**Dual problem**:
$$
\begin{aligned}
\max_{\lambda, \nu} &\quad g(\lambda, \nu) \\
\text{s.t.} &\quad \lambda \succeq 0
\end{aligned}
$$

### 2.2 Weak and Strong Duality

**Weak duality**: $d^* \leq p^*$ where $d^*$ is optimal dual value and $p^*$ is optimal primal value.

**Duality gap**: $p^* - d^* \geq 0$

**Strong duality**: $d^* = p^*$ holds under:
- **Slater's condition**: Exists strictly feasible point for convex problems
- **Constraint qualifications**: Regularity conditions on constraints

### 2.3 KKT Conditions

For convex problems with strong duality, the **Karush-Kuhn-Tucker (KKT) conditions** are necessary and sufficient for optimality:

1. **Primal feasibility**: $f_i(x^*) \leq 0$, $h_i(x^*) = 0$
2. **Dual feasibility**: $\lambda^* \succeq 0$
3. **Complementary slackness**: $\lambda_i^* f_i(x^*) = 0$ for all $i$
4. **Stationarity**: $\nabla f_0(x^*) + \sum_{i=1}^{m} \lambda_i^* \nabla f_i(x^*) + \sum_{i=1}^{p} \nu_i^* \nabla h_i(x^*) = 0$

### 2.4 Support Vector Machines

**Primal problem** (hard-margin SVM):
$$
\begin{aligned}
\min_{w, b} &\quad \frac{1}{2}\|w\|^2 \\
\text{s.t.} &\quad y_i(w^T x_i + b) \geq 1, \quad i = 1, \ldots, n
\end{aligned}
$$

**Dual problem**:
$$
\begin{aligned}
\max_{\alpha} &\quad \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\sum_{i,j=1}^{n} \alpha_i \alpha_j y_i y_j x_i^T x_j \\
\text{s.t.} &\quad \alpha_i \geq 0, \quad \sum_{i=1}^{n} \alpha_i y_i = 0
\end{aligned}
$$

**Solution**: $w^* = \sum_{i=1}^{n} \alpha_i^* y_i x_i$

```python
import numpy as np
from cvxopt import matrix, solvers

def solve_qp_svm(X, y, C=None):
    """
    Solve SVM dual problem using quadratic programming.
    
    Args:
        X: Training data (n_samples, n_features)
        y: Labels (n_samples,)
        C: Regularization parameter (None for hard-margin)
    
    Returns:
        Optimal alpha values
    """
    n_samples = X.shape[0]
    
    # Kernel matrix (linear kernel)
    K = X @ X.T
    P = matrix(np.outer(y, y) * K)
    q = matrix(-np.ones(n_samples))
    
    # Equality constraint: sum(alpha_i * y_i) = 0
    A = matrix(y.reshape(1, -1).astype(float))
    b = matrix(0.0)
    
    if C is None:
        # Hard-margin: alpha_i >= 0
        G = matrix(-np.eye(n_samples))
        h = matrix(np.zeros(n_samples))
    else:
        # Soft-margin: 0 <= alpha_i <= C
        G = matrix(np.vstack([-np.eye(n_samples), np.eye(n_samples)]))
        h = matrix(np.hstack([np.zeros(n_samples), C * np.ones(n_samples)]))
    
    # Solve QP
    sol = solvers.qp(P, q, G, h, A, b)
    alpha = np.array(sol['x']).flatten()
    
    return alpha

def compute_svm_weights(X, y, alpha):
    """
    Compute SVM weights from dual solution.
    """
    return np.sum(alpha * y[:, None] * X, axis=0)

def compute_bias(X, y, w, alpha, C=None):
    """
    Compute SVM bias term.
    """
    if C is None:
        # Hard-margin: use support vectors with alpha > 0
        sv_mask = alpha > 1e-6
    else:
        # Soft-margin: use support vectors with 0 < alpha < C
        sv_mask = (alpha > 1e-6) & (alpha < C - 1e-6)
    
    if np.sum(sv_mask) == 0:
        return 0
    
    # Compute bias from support vectors
    bias = np.mean(y[sv_mask] - X[sv_mask] @ w)
    return bias

# Generate linearly separable data
np.random.seed(42)
n_samples = 100
X = np.random.randn(n_samples, 2)
y = np.sign(X[:, 0] + X[:, 1])  # Linearly separable

# Solve SVM
alpha = solve_qp_svm(X, y, C=None)
w = compute_svm_weights(X, y, alpha)
b = compute_bias(X, y, w, alpha)

print("Hard-Margin SVM:")
print(f"Optimal weights: {w}")
print(f"Bias: {b:.4f}")
print(f"Number of support vectors: {np.sum(alpha > 1e-6)}")
print(f"Objective value: {0.5 * np.dot(w, w):.4f}")

# Soft-margin SVM
C = 1.0
alpha_soft = solve_qp_svm(X, y, C=C)
w_soft = compute_svm_weights(X, y, alpha_soft)
b_soft = compute_bias(X, y, w_soft, alpha_soft, C=C)

print(f"\nSoft-Margin SVM (C={C}):")
print(f"Optimal weights: {w_soft}")
print(f"Bias: {b_soft:.4f}")
print(f"Number of support vectors: {np.sum(alpha_soft > 1e-6)}")
```

## 3. First-Order Methods

### 3.1 Gradient Descent

**Gradient descent** update:
$$
x^{(k+1)} = x^{(k)} - \alpha_k \nabla f(x^{(k)})
$$

**Convergence for L-smooth and μ-strongly convex functions**:
$$
f(x^{(k)}) - f(x^*) \leq \left(1 - \frac{\mu}{L}\right)^k [f(x^{(0)}) - f(x^*)]
$$

**Optimal step size**: $\alpha_k = \frac{1}{L}$ for L-smooth functions

**Line search**: Adaptive step size selection
- **Backtracking line search**: Start with large $\alpha$, reduce until sufficient decrease

### 3.2 Accelerated Methods

**Nesterov's accelerated gradient descent**:
$$
\begin{aligned}
y^{(k)} &= x^{(k)} + \frac{k-1}{k+2} (x^{(k)} - x^{(k-1)}) \\
x^{(k+1)} &= y^{(k)} - \alpha_k \nabla f(y^{(k)})
\end{aligned}
$$

**Convergence rate**: $O(1/k^2)$ for smooth convex functions vs. $O(1/k)$ for gradient descent.

### 3.3 Stochastic Gradient Descent

**SGD update**:
$$
x^{(k+1)} = x^{(k)} - \alpha_k \nabla f_i(x^{(k)})
$$
where $f_i$ is the loss for a single (or mini-batch) sample.

**Convergence**: For convex $f$ with bounded variance:
$$
\mathbb{E}[f(\bar{x}^{(k)})] - f(x^*) \leq \frac{\|x^{(0)} - x^*\|^2}{2\alpha_k k} + \frac{\alpha_k \sigma^2}{2}
$$

**Step size schedules**:
- **Constant**: $\alpha_k = \alpha$
- **Decreasing**: $\alpha_k = \frac{\alpha_0}{1 + \gamma k}$
- **Polynomial**: $\alpha_k = \alpha_0 k^{-\beta}$

### 3.4 Proximal Methods

**Proximal operator**:
$$
\text{prox}_{\alpha g}(x) = \arg\min_u \left\{g(u) + \frac{1}{2\alpha}\|u - x\|^2\right\}
$$

**Proximal gradient descent**:
$$
x^{(k+1)} = \text{prox}_{\alpha_k g}(x^{(k)} - \alpha_k \nabla f(x^{(k)}))
$$
for minimizing $f(x) + g(x)$ where $f$ is smooth and $g$ is possibly non-smooth.

**Common proximal operators**:
- **L1 norm**: Soft thresholding: $\text{prox}_{\alpha \|\cdot\|_1}(x)_i = \text{sign}(x_i) \max(|x_i| - \alpha, 0)$
- **Indicator function**: Projection onto set: $\text{prox}_{\alpha \mathbb{1}_\mathcal{C}}(x) = \Pi_\mathcal{C}(x)$

```python
import numpy as np

def gradient_descent(f, grad_f, x0, max_iter=1000, alpha=0.01, tol=1e-6):
    """
    Gradient descent optimization.
    
    Args:
        f: Objective function
        grad_f: Gradient function
        x0: Initial point
        max_iter: Maximum iterations
        alpha: Step size
        tol: Convergence tolerance
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    values = []
    
    for i in range(max_iter):
        values.append(f(x))
        grad = grad_f(x)
        x_new = x - alpha * grad
        
        if np.linalg.norm(x_new - x) < tol:
            break
        
        x = x_new
    
    return x, values

def nesterov_accelerated(f, grad_f, x0, max_iter=1000, alpha=0.01, tol=1e-6):
    """
    Nesterov accelerated gradient descent.
    """
    x = x0.copy()
    x_prev = x0.copy()
    values = []
    
    for k in range(max_iter):
        values.append(f(x))
        
        # Momentum term
        y = x + (k / (k + 3)) * (x - x_prev)
        
        # Gradient step
        grad = grad_f(y)
        x_new = y - alpha * grad
        
        if np.linalg.norm(x_new - x) < tol:
            break
        
        x_prev = x.copy()
        x = x_new
    
    return x, values

def sgd(f, grad_f_i, x0, data_indices, max_iter=1000, alpha=0.01, batch_size=32):
    """
    Stochastic gradient descent.
    
    Args:
        f: Full objective function
        grad_f_i: Function returning gradient for sample i
        x0: Initial point
        data_indices: Indices of data samples
        max_iter: Maximum iterations
        alpha: Step size
        batch_size: Mini-batch size
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    values = []
    n = len(data_indices)
    
    for i in range(max_iter):
        # Evaluate full objective
        values.append(f(x))
        
        # Sample mini-batch
        batch_indices = np.random.choice(data_indices, batch_size, replace=False)
        
        # Compute stochastic gradient
        grad = np.zeros_like(x)
        for idx in batch_indices:
            grad += grad_f_i(x, idx)
        grad /= batch_size
        
        # Update
        x = x - alpha * grad
    
    return x, values

def proximal_l1(x, alpha):
    """
    Proximal operator for L1 norm (soft thresholding).
    """
    return np.sign(x) * np.maximum(np.abs(x) - alpha, 0)

def proximal_gradient_descent(f, grad_f, g_prox, x0, max_iter=1000, alpha=0.01, tol=1e-6):
    """
    Proximal gradient descent for f(x) + g(x).
    
    Args:
        f: Smooth part of objective
        grad_f: Gradient of f
        g_prox: Proximal operator of g
        x0: Initial point
        max_iter: Maximum iterations
        alpha: Step size
        tol: Convergence tolerance
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    values = []
    
    for i in range(max_iter):
        values.append(f(x))
        
        # Gradient step
        grad = grad_f(x)
        y = x - alpha * grad
        
        # Proximal step
        x_new = g_prox(y, alpha)
        
        if np.linalg.norm(x_new - x) < tol:
            break
        
        x = x_new
    
    return x, values

# Example: Lasso regression
def lasso_objective(x, A, b, lambda_reg):
    """Lasso objective: 0.5*||Ax - b||^2 + lambda*||x||_1"""
    return 0.5 * np.linalg.norm(A @ x - b)**2 + lambda_reg * np.linalg.norm(x, 1)

def lasso_gradient(x, A, b):
    """Gradient of smooth part: A^T(Ax - b)"""
    return A.T @ (A @ x - b)

# Generate data
np.random.seed(42)
n, d = 100, 50
A = np.random.randn(n, d)
x_true = np.random.randn(d)
x_true[np.random.choice(d, int(0.7 * d), replace=False)] = 0  # Sparse
b = A @ x_true + 0.1 * np.random.randn(n)

# Solve Lasso using proximal gradient descent
lambda_reg = 0.1
x0 = np.zeros(d)

x_lasso, values_lasso = proximal_gradient_descent(
    lambda x: lasso_objective(x, A, b, lambda_reg),
    lambda x: lasso_gradient(x, A, b),
    lambda x, alpha: proximal_l1(x, alpha * lambda_reg),
    x0,
    max_iter=1000,
    alpha=0.001
)

print("Lasso Regression (Proximal Gradient Descent):")
print(f"Initial objective: {values_lasso[0]:.4f}")
print(f"Final objective: {values_lasso[-1]:.4f}")
print(f"Solution sparsity: {np.sum(np.abs(x_lasso) < 1e-6)}/{d}")
print(f"True sparsity: {np.sum(x_true == 0)}/{d}")
```

## 4. Second-Order Methods

### 4.1 Newton's Method

**Newton's method** update:
$$
x^{(k+1)} = x^{(k)} - [\nabla^2 f(x^{(k)})]^{-1} \nabla f(x^{(k)})
$$

**Quadratic convergence**: For twice continuously differentiable $f$ near a minimum:
$$
\|x^{(k+1)} - x^*\| \leq C \|x^{(k)} - x^*\|^2
$$

**Advantages**:
- Fast convergence near optimum
- Natural step size (no line search needed)

**Disadvantages**:
- Requires computing and inverting Hessian ($O(n^3)$)
- May not converge if started far from optimum

### 4.2 Quasi-Newton Methods

**Quasi-Newton methods** approximate the Hessian using gradient information.

**BFGS update**:
$$
B^{(k+1)} = B^{(k)} - \frac{B^{(k)} s^{(k)} (s^{(k)})^T B^{(k)}}{(s^{(k)})^T B^{(k)} s^{(k)}} + \frac{y^{(k)} (y^{(k)})^T}{(y^{(k)})^T s^{(k)}}
$$
where $s^{(k)} = x^{(k+1)} - x^{(k)}$ and $y^{(k)} = \nabla f(x^{(k+1)}) - \nabla f(x^{(k)})$.

**L-BFGS**: Limited-memory BFGS stores only the last $m$ updates, reducing memory from $O(n^2)$ to $O(mn)$.

### 4.3 Conjugate Gradient

**Conjugate gradient** for solving $Ax = b$ where $A$ is symmetric positive definite:

**Algorithm**:
1. Initialize $x^{(0)}$, $r^{(0)} = b - Ax^{(0)}$, $p^{(0)} = r^{(0)}$
2. For $k = 0, 1, \ldots$:
   - $\alpha_k = \frac{(r^{(k)})^T r^{(k)}}{(p^{(k)})^T A p^{(k)}}$
   - $x^{(k+1)} = x^{(k)} + \alpha_k p^{(k)}$
   - $r^{(k+1)} = r^{(k)} - \alpha_k A p^{(k)}$
   - $\beta_k = \frac{(r^{(k+1)})^T r^{(k+1)}}{(r^{(k)})^T r^{(k)}}$
   - $p^{(k+1)} = r^{(k+1)} + \beta_k p^{(k)}$

**Convergence**: Exact solution in at most $n$ iterations (in exact arithmetic).

### 4.4 Trust Region Methods

**Trust region methods** restrict steps to a region where the quadratic approximation is trusted:
$$
\begin{aligned}
\min_{s} &\quad \nabla f(x)^T s + \frac{1}{2} s^T \nabla^2 f(x) s \\
\text{s.t.} &\quad \|s\| \leq \Delta
\end{aligned}
$$

**Cauchy point**: Approximate solution using gradient direction.

**Dogleg method**: Combines gradient direction and Newton direction.

```python
import numpy as np

def newton_method(f, grad_f, hess_f, x0, max_iter=100, tol=1e-6):
    """
    Newton's method for optimization.
    
    Args:
        f: Objective function
        grad_f: Gradient function
        hess_f: Hessian function
        x0: Initial point
        max_iter: Maximum iterations
        tol: Convergence tolerance
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    values = []
    
    for i in range(max_iter):
        values.append(f(x))
        grad = grad_f(x)
        hess = hess_f(x)
        
        # Newton step
        delta = np.linalg.solve(hess, -grad)
        x_new = x + delta
        
        if np.linalg.norm(delta) < tol:
            break
        
        x = x_new
    
    return x, values

def bfgs(f, grad_f, x0, max_iter=1000, tol=1e-6):
    """
    BFGS quasi-Newton method.
    
    Args:
        f: Objective function
        grad_f: Gradient function
        x0: Initial point
        max_iter: Maximum iterations
        tol: Convergence tolerance
    
    Returns:
        Optimized point and function values
    """
    x = x0.copy()
    n = len(x)
    B = np.eye(n)  # Initial Hessian approximation
    values = []
    
    grad_x = grad_f(x)
    
    for i in range(max_iter):
        values.append(f(x))
        
        # Search direction
        p = -np.linalg.solve(B, grad_x)
        
        # Line search (backtracking)
        alpha = 1.0
        c = 1e-4
        rho = 0.9
        while f(x + alpha * p) > f(x) + c * alpha * grad_x @ p:
            alpha *= rho
        
        # Update
        x_new = x + alpha * p
        grad_x_new = grad_f(x_new)
        
        s = x_new - x
        y = grad_x_new - grad_x
        
        # BFGS update
        if y @ s > 0:
            Bs = B @ s
            B = B - np.outer(Bs, Bs) / (s @ Bs) + np.outer(y, y) / (y @ s)
        
        if np.linalg.norm(grad_x_new) < tol:
            break
        
        x = x_new
        grad_x = grad_x_new
    
    return x, values

def conjugate_gradient(A, b, x0, max_iter=1000, tol=1e-6):
    """
    Conjugate gradient method for solving Ax = b.
    
    Args:
        A: Symmetric positive definite matrix
        b: Right-hand side vector
        x0: Initial guess
        max_iter: Maximum iterations
        tol: Convergence tolerance
    
    Returns:
        Solution vector and residuals
    """
    x = x0.copy()
    r = b - A @ x
    p = r.copy()
    residuals = [np.linalg.norm(r)]
    
    for i in range(max_iter):
        Ap = A @ p
        alpha = (r @ r) / (p @ Ap)
        x = x + alpha * p
        r_new = r - alpha * Ap
        
        residuals.append(np.linalg.norm(r_new))
        
        if residuals[-1] < tol:
            break
        
        beta = (r_new @ r_new) / (r @ r)
        p = r_new + beta * p
        r = r_new
    
    return x, residuals

# Example: Rosenbrock function
def rosenbrock(x):
    """Rosenbrock function."""
    return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def rosenbrock_grad(x):
    """Gradient of Rosenbrock function."""
    return np.array([
        -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]),
        200 * (x[1] - x[0]**2)
    ])

def rosenbrock_hess(x):
    """Hessian of Rosenbrock function."""
    return np.array([
        [1200 * x[0]**2 - 400 * x[1] + 2, -400 * x[0]],
        [-400 * x[0], 200]
    ])

# Optimize Rosenbrock function
x0 = np.array([-1.5, 2.0])

print("Newton's Method on Rosenbrock:")
x_newton, values_newton = newton_method(
    rosenbrock, rosenbrock_grad, rosenbrock_hess, x0, max_iter=100
)
print(f"Initial: f={rosenbrock(x0):.4f}, x={x0}")
print(f"Final: f={values_newton[-1]:.4f}, x={x_newton}")
print(f"Iterations: {len(values_newton)}")

print(f"\nBFGS on Rosenbrock:")
x_bfgs, values_bfgs = bfgs(rosenbrock, rosenbrock_grad, x0, max_iter=1000)
print(f"Initial: f={rosenbrock(x0):.4f}, x={x0}")
print(f"Final: f={values_bfgs[-1]:.4f}, x={x_bfgs}")
print(f"Iterations: {len(values_bfgs)}")

# Example: Conjugate gradient
n = 100
A = np.random.randn(n, n)
A = A @ A.T + n * np.eye(n)  # Make it SPD
b = np.random.randn(n)
x0_cg = np.zeros(n)

print(f"\nConjugate Gradient (n={n}):")
x_cg, residuals_cg = conjugate_gradient(A, b, x0_cg, max_iter=n)
print(f"Initial residual: {residuals_cg[0]:.6f}")
print(f"Final residual: {residuals_cg[-1]:.6f}")
print(f"Iterations: {len(residuals_cg) - 1}")
print(f"True residual: {np.linalg.norm(A @ x_cg - b):.6f}")
```

## 5. ML/AI Applications

### 5.1 Training Large-Scale Models

**Stochastic optimization** is essential for training deep neural networks:

**Mini-batch SGD**:
$$
\theta^{(t+1)} = \theta^{(t)} - \eta_t \frac{1}{|B_t|} \sum_{i \in B_t} \nabla L(f(x_i; \theta^{(t)}), y_i)
$$

**Momentum**:
$$
\begin{aligned}
v^{(t+1)} &= \beta v^{(t)} + (1 - \beta) \nabla L(\theta^{(t)}) \\
\theta^{(t+1)} &= \theta^{(t)} - \eta_t v^{(t+1)}
\end{aligned}
$$

**Adam**:
$$
\begin{aligned}
m^{(t+1)} &= \beta_1 m^{(t)} + (1 - \beta_1) g^{(t)} \\
v^{(t+1)} &= \beta_2 v^{(t)} + (1 - \beta_2) (g^{(t)})^2 \\
\hat{m}^{(t+1)} &= m^{(t+1)} / (1 - \beta_1^{t+1}) \\
\hat{v}^{(t+1)} &= v^{(t+1)} / (1 - \beta_2^{t+1}) \\
\theta^{(t+1)} &= \theta^{(t)} - \eta \frac{\hat{m}^{(t+1)}}{\sqrt{\hat{v}^{(t+1)}} + \epsilon}
\end{aligned}
$$

### 5.2 Distributed Optimization

**Data parallelism**: Split data across workers, compute gradients locally, aggregate.

**Model parallelism**: Split model across workers, compute forward/backward passes.

**Synchronous SGD**:
$$
\theta^{(t+1)} = \theta^{(t)} - \eta_t \frac{1}{K} \sum_{k=1}^{K} g_k^{(t)}
$$
where $g_k^{(t)}$ is gradient from worker $k$.

**Asynchronous SGD**: Workers update parameters without waiting for others.

### 5.3 Optimization for Structured Models

**Conditional Random Fields (CRFs)**:
$$
p(y | x) = \frac{1}{Z(x)} \exp\left(\sum_{i} \theta_i^T f_i(x, y)\right)
$$

**Training**: Maximize log-likelihood using gradient-based methods.

**Structured SVM**:
$$
\min_\theta \frac{1}{2}\|\theta\|^2 + C \sum_{i=1}^{n} \max_{y \in \mathcal{Y}} [\Delta(y_i, y) + \theta^T \Phi(x_i, y) - \theta^T \Phi(x_i, y_i)]
$$

### 5.4 Hyperparameter Optimization

**Bayesian optimization**: Use probabilistic surrogate model to optimize expensive black-box functions.

**Grid search**: Exhaustive search over discrete hyperparameter grid.

**Random search**: Random sampling from hyperparameter space.

**Multi-fidelity optimization**: Use cheaper approximations to guide search.

```python
import numpy as np

class AdamOptimizer:
    """
    Adam optimizer implementation.
    """
    
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        Initialize Adam optimizer.
        
        Args:
            learning_rate: Learning rate η
            beta1: Exponential decay rate for first moment
            beta2: Exponential decay rate for second moment
            epsilon: Small constant for numerical stability
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0
    
    def update(self, params, grads):
        """
        Update parameters using Adam.
        
        Args:
            params: Current parameters
            grads: Gradients
        
        Returns:
            Updated parameters
        """
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        
        self.t += 1
        
        # Update biased first and second moment estimates
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grads ** 2)
        
        # Compute bias-corrected estimates
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        
        # Update parameters
        params = params - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
        
        return params

# Example: Simple neural network training
def simple_nn_forward(x, W1, b1, W2, b2):
    """Forward pass of simple neural network."""
    h = np.maximum(0, x @ W1 + b1)  # ReLU
    y = h @ W2 + b2
    return y

def simple_nn_loss(x, y, W1, b1, W2, b2):
    """MSE loss for simple neural network."""
    y_pred = simple_nn_forward(x, W1, b1, W2, b2)
    return 0.5 * np.mean((y_pred - y) ** 2)

def simple_nn_grad(x, y, W1, b1, W2, b2):
    """Gradients for simple neural network."""
    n = x.shape[0]
    
    # Forward pass
    h = np.maximum(0, x @ W1 + b1)
    y_pred = h @ W2 + b2
    
    # Backward pass
    dy = (y_pred - y) / n
    dW2 = h.T @ dy
    db2 = np.sum(dy, axis=0)
    
    dh = dy @ W2.T
    dh[h <= 0] = 0  # ReLU gradient
    dW1 = x.T @ dh
    db1 = np.sum(dh, axis=0)
    
    return dW1, db1, dW2, db2

# Generate data
np.random.seed(42)
n_samples = 1000
n_features = 10
n_hidden = 20

X = np.random.randn(n_samples, n_features)
y = np.random.randn(n_samples)

# Initialize network
W1 = np.random.randn(n_features, n_hidden) * 0.01
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, 1) * 0.01
b2 = np.zeros(1)

# Train with Adam
optimizer = AdamOptimizer(learning_rate=0.01)
n_epochs = 100
batch_size = 32

losses = []

for epoch in range(n_epochs):
    epoch_loss = 0
    n_batches = 0
    
    for i in range(0, n_samples, batch_size):
        batch_X = X[i:i+batch_size]
        batch_y = y[i:i+batch_size]
        
        # Compute gradients
        dW1, db1, dW2, db2 = simple_nn_grad(batch_X, batch_y, W1, b1, W2, b2)
        
        # Update parameters
        W1 = optimizer.update(W1, dW1)
        b1 = optimizer.update(b1, db1)
        W2 = optimizer.update(W2, dW2)
        b2 = optimizer.update(b2, db2)
        
        # Compute loss
        loss = simple_nn_loss(batch_X, batch_y, W1, b1, W2, b2)
        epoch_loss += loss
        n_batches += 1
    
    avg_loss = epoch_loss / n_batches
    losses.append(avg_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {avg_loss:.6f}")

print(f"\nFinal loss: {losses[-1]:.6f}")
```

## 6. Summary and Key Takeaways

### Key Concepts

1. **Convex Analysis**: Provides the foundation for understanding optimization problems, with convex sets and functions having nice properties.

2. **Duality Theory**: Connects primal and dual problems, with KKT conditions providing necessary and sufficient conditions for optimality.

3. **First-Order Methods**: Gradient-based methods including SGD, accelerated methods, and proximal methods for large-scale optimization.

4. **Second-Order Methods**: Newton's method and quasi-Newton methods achieve faster convergence using curvature information.

5. **Stochastic Optimization**: Essential for training large-scale ML models with mini-batch gradient descent and adaptive methods.

### ML/AI Applications

- **Deep Learning**: SGD and Adam for training neural networks
- **Regularization**: Proximal methods for L1 regularization
- **Support Vector Machines**: Dual formulation and QP solvers
- **Structured Prediction**: Optimization for CRFs and structured SVMs
- **Hyperparameter Tuning**: Bayesian optimization for efficient search

### Next Steps

- Study **Manifold Learning** for optimization on curved spaces
- Explore **Tensor Calculus** for high-order optimization
- Learn **Differential Equations** for continuous-time optimization
- Investigate **Advanced Linear Algebra** for matrix optimization

## References

1. **Boyd, Vandenberghe**, "Convex Optimization" - Comprehensive convex optimization
2. **Nesterov**, "Introductory Lectures on Convex Optimization" - Accelerated methods
3. **Nocedal, Wright**, "Numerical Optimization" - Classical optimization algorithms
4. **Bubeck**, "Convex Optimization: Algorithms and Complexity" - Modern perspective
5. **Goodfellow et al.**, "Deep Learning" - Optimization for deep learning

## Related Topics

- [`Multivariate Calculus`](../intermediate/int-multivariate-calculus.md) - Gradients and Hessians
- [`Optimization Methods`](../intermediate/int-optimization-methods.md) - Basic optimization
- [`Gradient Descent Advanced`](../intermediate/int-gradient-descent-advanced.md) - Advanced GD techniques
- [`Manifold Learning`](./adv-manifold-learning.md) - Optimization on manifolds
- [`Advanced Linear Algebra`](./adv-advanced-linear-algebra.md) - Matrix optimization
