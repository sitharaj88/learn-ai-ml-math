---
title: "Optimization Methods"
description: "Comprehensive overview of optimization techniques beyond gradient descent, including constrained optimization."
readingTime: "6 hours"
prerequisites: "Basic Optimization, Multivariate Calculus"
---

# Optimization Methods

## Introduction

Optimization methods extend beyond basic gradient descent to handle constrained problems, non-convex landscapes, and specialized ML scenarios. These techniques are essential for:

- Training support vector machines (SVMs)
- Solving constrained optimization problems
- Understanding dual formulations
- Regularization as constrained optimization
- Advanced ML algorithms

This topic covers convex optimization, constrained optimization, duality theory, and their applications in ML.

## Convex Sets and Functions

### Convex Sets

**Definition**: A set $C$ is convex if for any $\mathbf{x}, \mathbf{y} \in C$ and $\lambda \in [0, 1]$:

$$\lambda \mathbf{x} + (1-\lambda)\mathbf{y} \in C$$

**Geometric Interpretation**: Line segment between any two points in set stays within set.

**Examples**:
- **Convex**: Balls, halfspaces, affine sets
- **Non-convex**: Star-shaped regions, disconnected sets

### Convex Functions

**Definition**: Function $f: \mathbb{R}^n \to \mathbb{R}$ is convex if domain is convex and for any $\mathbf{x}, \mathbf{y}$ and $\lambda \in [0, 1]$:

$$f(\lambda \mathbf{x} + (1-\lambda)\mathbf{y}) \leq \lambda f(\mathbf{x}) + (1-\lambda)f(\mathbf{y})$$

**First-Order Condition**: If $f$ is differentiable:

$$f(\mathbf{y}) \geq f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x})$$

**Second-Order Condition**: If $f$ is twice differentiable:

$$\nabla^2 f(\mathbf{x}) \succeq 0$$

Hessian is positive semidefinite everywhere.

**Examples**:
- **Convex**: Linear functions, quadratic with PSD Hessian, norm functions, exponential
- **Non-convex**: $f(x) = x^3$, $f(x) = \sin(x)$

### ML Application**: Loss Functions

**Convex Loss Functions**:
- Mean squared error: $f(\boldsymbol{\theta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2$
- Logistic loss: $f(\boldsymbol{\theta}) = \sum \log(1 + e^{-y_i \mathbf{x}_i^T \boldsymbol{\theta}})$

Convexity guarantees global minimum exists and gradient descent converges to it.

## Convex Optimization Problems

### Standard Form

**Minimization**:

$$\min_{\mathbf{x}} f_0(\mathbf{x})$$

**Subject to**:

$$f_i(\mathbf{x}) \leq 0, \quad i = 1, \ldots, m$$
$$\mathbf{A}\mathbf{x} = \mathbf{b}$$

Where:
- $f_0$ is objective function
- $f_i$ are inequality constraints
- $\mathbf{A}\mathbf{x} = \mathbf{b}$ are equality constraints

### Properties

1. **Global Optimum**: Any local minimum is global minimum
2. **Optimality Conditions**: KKT conditions provide necessary and sufficient conditions
3. **Duality**: Strong duality often holds for convex problems

### ML Application**: Support Vector Machines

SVM solves convex optimization problem:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^n \xi_i$$

**Subject to**:

$$y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 - \xi_i, \quad i = 1, \ldots, n$$
$$\xi_i \geq 0, \quad i = 1, \ldots, n$$

## Constrained Optimization

### Lagrange Multipliers

**Problem**: Minimize $f(\mathbf{x})$ subject to $g(\mathbf{x}) = 0$

**Lagrangian**:

$$\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda g(\mathbf{x})$$

**Optimality Conditions**:

$$\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^*, \lambda^*) = \mathbf{0}$$
$$\nabla_{\lambda} \mathcal{L}(\mathbf{x}^*, \lambda^*) = 0$$

**Example**: Minimize $f(x, y) = x^2 + y^2$ subject to $x + y = 1$

$$\mathcal{L}(x, y, \lambda) = x^2 + y^2 + \lambda(x + y - 1)$$

$$\frac{\partial \mathcal{L}}{\partial x} = 2x + \lambda = 0 \implies x = -\lambda/2$$
$$\frac{\partial \mathcal{L}}{\partial y} = 2y + \lambda = 0 \implies y = -\lambda/2$$
$$\frac{\partial \mathcal{L}}{\partial \lambda} = x + y - 1 = 0$$

From constraint: $x + y = 1$
From first two equations: $x = y$
Solution: $x^* = y^* = 0.5$, $\lambda^* = -1$

### KKT Conditions

**Problem**: Minimize $f(\mathbf{x})$ subject to $g_i(\mathbf{x}) \leq 0$ and $h_j(\mathbf{x}) = 0$

**Lagrangian**:

$$\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x})$$

**KKT Conditions**:

1. **Primal Feasibility**: $g_i(\mathbf{x}^*) \leq 0$, $h_j(\mathbf{x}^*) = 0$

2. **Dual Feasibility**: $\lambda_i^* \geq 0$

3. **Stationarity**: $\nabla f(\mathbf{x}^*) + \sum_{i=1}^m \lambda_i^* \nabla g_i(\mathbf{x}^*) + \sum_{j=1}^p \nu_j^* \nabla h_j(\mathbf{x}^*) = \mathbf{0}$

4. **Complementary Slackness**: $\lambda_i^* g_i(\mathbf{x}^*) = 0$

**Interpretation**: Either constraint is active ($g_i(\mathbf{x}^*) = 0$) or multiplier is zero ($\lambda_i^* = 0$).

### ML Application**: L1 Regularization as Constraint

**Problem**: Minimize $\|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2$ subject to $\|\boldsymbol{\theta}\|_1 \leq C$

**Lagrangian**:

$$\mathcal{L}(\boldsymbol{\theta}, \lambda) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 + \lambda(\|\boldsymbol{\theta}\|_1 - C)$$

KKT conditions lead to soft-thresholding operator (proximal operator for L1 norm).

## Duality Theory

### Primal Problem

$$\min_{\mathbf{x}} f_0(\mathbf{x})$$

**Subject to**:

$$f_i(\mathbf{x}) \leq 0, \quad i = 1, \ldots, m$$

### Dual Problem

$$\max_{\boldsymbol{\lambda} \geq \mathbf{0}} g(\boldsymbol{\lambda})$$

Where $g(\boldsymbol{\lambda}) = \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda})$

### Weak Duality

$$p^* \geq d^*$$

Where $p^*$ is optimal primal value and $d^*$ is optimal dual value.

### Strong Duality

$$p^* = d^*$$

Holds for convex problems under constraint qualifications (Slater's condition).

### Slater's Condition

**Existence of strictly feasible point**: $\exists \mathbf{x}$ such that $f_i(\mathbf{x}) < 0$ for all inequality constraints.

**Implication**: Strong duality holds.

### ML Application**: SVM Dual Formulation

**Primal**:

$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2$$

**Subject to**:

$$y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1, \quad i = 1, \ldots, n$$

**Dual**:

$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j \mathbf{x}_i^T \mathbf{x}_j$$

**Subject to**:

$$\sum_{i=1}^n \alpha_i y_i = 0$$
$$0 \leq \alpha_i \leq C, \quad i = 1, \ldots, n$$

Dual formulation allows kernel trick for non-linear SVMs.

## Quadratic Programming

### Standard Form

$$\min_{\mathbf{x}} \frac{1}{2}\mathbf{x}^T\mathbf{Q}\mathbf{x} + \mathbf{c}^T\mathbf{x}$$

**Subject to**:

$$\mathbf{A}\mathbf{x} \leq \mathbf{b}$$
$$\mathbf{x} \geq \mathbf{0}$$

Where $\mathbf{Q} \succeq 0$ (positive semidefinite).

### ML Application**: SVM Training

SVM training is a quadratic programming problem with $\mathbf{Q}_{ij} = y_i y_j \mathbf{x}_i^T \mathbf{x}_j$.

### Solution Methods

1. **Interior Point Methods**: Polynomial time complexity
2. **Active Set Methods**: Efficient for sparse problems
3. **Coordinate Descent**: Update one variable at a time

## Interior Point Methods

### Barrier Functions

**Idea**: Replace inequality constraints with barrier term in objective.

**Logarithmic Barrier**:

$$\min_{\mathbf{x}} f(\mathbf{x}) - \mu \sum_{i=1}^m \log(-g_i(\mathbf{x}))$$

Where $\mu > 0$ is barrier parameter.

**Properties**:
- As $\mathbf{x}$ approaches constraint boundary, barrier term $\to -\infty$
- As $\mu \to 0$, solution approaches constrained optimum

### Central Path

Sequence of unconstrained problems as $\mu \to 0$:

$$\mathbf{x}^*(\mu) = \arg\min_{\mathbf{x}} f(\mathbf{x}) - \mu \sum_{i=1}^m \log(-g_i(\mathbf{x}))$$

**Path**: $\{\mathbf{x}^*(\mu) : \mu > 0\}$

### ML Application**: Training with Constraints

Interior point methods used in:
- SVM solvers (LIBSVM, SVMlight)
- Portfolio optimization
- Resource allocation problems

## Subgradient Methods

### Subgradients

**Definition**: $\mathbf{g}$ is a subgradient of $f$ at $\mathbf{x}$ if:

$$f(\mathbf{y}) \geq f(\mathbf{x}) + \mathbf{g}^T(\mathbf{y} - \mathbf{x}), \quad \forall \mathbf{y}$$

**Example**: $f(x) = |x|$ has subgradient $g \in [-1, 1]$ at $x = 0$.

### Subgradient Descent

**Update Rule**:

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha_t \mathbf{g}_t$$

Where $\mathbf{g}_t \in \partial f(\mathbf{x}_t)$ is any subgradient.

**Learning Rate**: $\alpha_t = \frac{\alpha_0}{\sqrt{t}}$ (diminishing)

### ML Application**: L1 Regularization

Lasso objective has non-differentiable absolute value term. Subgradient methods handle this efficiently.

## Proximal Algorithms

### Proximal Operator

**Definition**: For function $f$, proximal operator at $\mathbf{v}$ with step size $\alpha$:

$$\text{prox}_{\alpha f}(\mathbf{v}) = \arg\min_{\mathbf{x}} \left(f(\mathbf{x}) + \frac{1}{2\alpha}\|\mathbf{x} - \mathbf{v}\|^2\right)$$

**Proximal Gradient Descent**:

$$\mathbf{x}_{t+1} = \text{prox}_{\alpha f}(\mathbf{x}_t - \alpha \nabla g(\mathbf{x}_t))$$

Where $f$ is non-smooth part and $g$ is smooth part.

### Proximal Operator for L1 Norm

$$\text{prox}_{\alpha \|\cdot\|_1}(\mathbf{v}) = \text{soft\_threshold}(\mathbf{v}, \alpha)$$

**Soft Thresholding**:

$$[\text{soft\_threshold}(\mathbf{v}, \alpha)]_i = \text{sign}(v_i) \max(|v_i| - \alpha, 0)$$

### ML Application**: Proximal Gradient for Lasso

$$\min_{\boldsymbol{\theta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 + \lambda \|\boldsymbol{\theta}\|_1$$

Proximal gradient descent efficiently handles L1 regularization.

## ML/AI Applications

### Support Vector Machines

**Primal Problem**:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^n \xi_i$$

**Dual Problem**:

$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j \mathbf{x}_i^T \mathbf{x}_j$$

**Kernel Trick**: Replace $\mathbf{x}_i^T \mathbf{x}_j$ with $K(\mathbf{x}_i, \mathbf{x}_j)$ for non-linear SVMs.

### Regularization as Constrained Optimization

**L2 Regularization**:

$$\min_{\boldsymbol{\theta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 \quad \text{s.t.} \quad \|\boldsymbol{\theta}\|_2^2 \leq C$$

**L1 Regularization**:

$$\min_{\boldsymbol{\theta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 \quad \text{s.t.} \quad \|\boldsymbol{\theta}\|_1 \leq C$$

### Constrained Model Training

**Example**: Neural Network with Weight Constraints

$$\min_{\mathbf{W}} \mathcal{L}(\mathbf{W}) \quad \text{s.t.} \quad \|\mathbf{W}\|_F \leq C$$

Applications:
- Preventing overfitting
- Controlling model complexity
- Hardware constraints

### Optimization in Probabilistic Models

**Expectation-Maximization (EM)**:

E-step: Compute expected sufficient statistics
M-step: Maximize expected log-likelihood

**Example**: Gaussian Mixture Models

E-step: Compute responsibilities $\gamma_{ik} = P(z_i = k | \mathbf{x}_i, \boldsymbol{\theta})$
M-step: Update parameters $\boldsymbol{\theta}$ to maximize expected log-likelihood

## Code Examples

### Python: Convex Optimization

```python
import numpy as np
from scipy.optimize import minimize

# Example: Minimize convex function
def convex_function(x):
    """Convex quadratic function: f(x) = x^T Q x + c^T x"""
    Q = np.array([[2, 1], [1, 2]])
    c = np.array([-1, -2])
    return x.T @ Q @ x + c.T @ x

def gradient(x):
    """Gradient of convex function"""
    Q = np.array([[2, 1], [1, 2]])
    c = np.array([-1, -2])
    return 2 * Q @ x + c

# Initial guess
x0 = np.array([0, 0])

print("Convex Optimization:")
print("Minimizing convex function f(x) = x^T Q x + c^T x")

# Unconstrained optimization
result_unconstrained = minimize(convex_function, x0, method='BFGS', 
                              jac=gradient)

print(f"\nUnconstrained optimization:")
print(f"Optimal x: {result_unconstrained.x}")
print(f"Optimal value: {result_unconstrained.fun:.4f}")
print(f"Success: {result_unconstrained.success}")

# Constrained optimization (box constraints)
bounds = [(-5, 5), (-5, 5)]  # x1, x2 in [-5, 5]
result_constrained = minimize(convex_function, x0, method='L-BFGS-B',
                                jac=gradient, bounds=bounds)

print(f"\nConstrained optimization (box constraints):")
print(f"Optimal x: {result_constrained.x}")
print(f"Optimal value: {result_constrained.fun:.4f}")
print(f"Success: {result_constrained.success}")

# Verify convexity
Q = np.array([[2, 1], [1, 2]])
eigenvalues = np.linalg.eigvals(Q)
print(f"\nConvexity check:")
print(f"Eigenvalues of Q: {eigenvalues}")
print(f"All eigenvalues > 0: {np.all(eigenvalues > 0)}")
```

### Python: Lagrange Multipliers

```python
import numpy as np
from scipy.optimize import minimize

# Example: Minimize f(x,y) = x^2 + y^2 subject to x + y = 1
def objective(x):
    """Objective function: f(x,y) = x^2 + y^2"""
    return x[0]**2 + x[1]**2

def constraint(x):
    """Equality constraint: x + y = 1"""
    return x[0] + x[1] - 1

print("Lagrange Multipliers:")
print("Minimize f(x,y) = x^2 + y^2 subject to x + y = 1")

# Method 1: Analytical solution
# From Lagrangian: L = x^2 + y^2 + lambda(x + y - 1)
# dL/dx = 2x + lambda = 0, dL/dy = 2y + lambda = 0, dL/dlambda = x + y - 1 = 0
# Solution: x* = y* = 0.5, lambda* = -1
x_analytical = np.array([0.5, 0.5])
lambda_analytical = -1

print(f"\nAnalytical solution:")
print(f"Optimal (x,y): {x_analytical}")
print(f"Lagrange multiplier: {lambda_analytical}")
print(f"Optimal value: {objective(x_analytical):.4f}")

# Method 2: Numerical optimization with constraint
constraints = {'type': 'eq', 'fun': constraint}
result = minimize(objective, [0, 0], method='SLSQP',
                constraints=constraints)

print(f"\nNumerical solution:")
print(f"Optimal (x,y): {result.x}")
print(f"Optimal value: {result.fun:.4f}")
print(f"Success: {result.success}")

# Verify constraint satisfaction
constraint_value = constraint(result.x)
print(f"\nConstraint verification:")
print(f"x + y - 1 = {constraint_value:.6f} (should be ~0)")
```

### Python: SVM Dual Formulation

```python
import numpy as np
from cvxopt import matrix, solvers

# Simple SVM dual formulation
def svm_dual(X, y, C=1.0):
    """
    Solve SVM dual problem:
    max sum(alpha) - 0.5 * sum(sum(alpha_i * alpha_j * y_i * y_j * X_i^T X_j))
    s.t. sum(alpha_i * y_i) = 0, 0 <= alpha_i <= C
    """
    n = X.shape[0]
    
    # Compute kernel matrix (linear kernel)
    K = X @ X.T
    Y = np.outer(y, y)
    Q = Y * K
    
    # Objective: maximize -0.5 * alpha^T Q alpha + sum(alpha)
    # CVXOPT minimizes, so we minimize the negative
    P = matrix(Q)
    q = matrix(-np.ones(n))
    
    # Constraints
    # sum(alpha_i * y_i) = 0
    A = matrix(y.reshape(1, -1).astype(float))
    b = matrix(0.0)
    
    # 0 <= alpha_i <= C
    G = matrix(np.vstack([-np.eye(n), np.eye(n)]).astype(float))
    h = matrix(np.hstack([np.zeros(n), C * np.ones(n)]))
    
    # Solve
    solution = solvers.qp(P, q, G, h, A, b)
    alpha = np.array(solution['x']).flatten()
    
    return alpha

# Generate sample data
np.random.seed(42)
n_samples = 50
X = np.vstack([
    np.random.randn(n_samples//2, 2) + np.array([2, 2]),
    np.random.randn(n_samples//2, 2) - np.array([2, 2])
])
y = np.array([1] * (n_samples//2) + [-1] * (n_samples//2))

print("SVM Dual Formulation:")
print(f"Data: n={n_samples}, features={X.shape[1]}")

# Solve dual problem
alpha = svm_dual(X, y, C=1.0)

print(f"\nDual variables (alpha):")
print(f"Non-zero alphas: {np.sum(alpha > 1e-6)}")
print(f"Max alpha: {np.max(alpha):.4f}")

# Compute support vectors
support_vectors = alpha > 1e-6
print(f"\nSupport vectors: {np.sum(support_vectors)}")

# Compute weights (for linear kernel)
w = np.sum(alpha[:, None] * y[:, None] * X, axis=0)
b = np.mean(y[support_vectors] - X[support_vectors] @ w)

print(f"\nComputed parameters:")
print(f"w = {w}")
print(f"b = {b:.4f}")
```

### Python: Proximal Gradient for Lasso

```python
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.datasets import make_regression

# Generate sample data
np.random.seed(42)
X, y = make_regression(n_samples=100, n_features=20, n_informative=5,
                       noise=10, random_state=42)

print("Proximal Gradient Descent for Lasso:")
print(f"Data: n={X.shape[0]}, p={X.shape[1]}")
print(f"Informative features: 5, Noise features: 15")

# Lasso objective
def lasso_objective(theta, X, y, lambda_reg):
    """Lasso objective: ||y - X theta||^2 + lambda * ||theta||_1"""
    residual = y - X @ theta
    return np.mean(residual**2) + lambda_reg * np.sum(np.abs(theta))

def soft_threshold(v, alpha):
    """Soft thresholding operator for L1 norm"""
    return np.sign(v) * np.maximum(np.abs(v) - alpha, 0)

def proximal_gradient_lasso(X, y, lambda_reg, alpha=0.01, max_iter=1000):
    """Proximal gradient descent for Lasso"""
    n, p = X.shape[0], X.shape[1]
    theta = np.zeros(p)
    
    for t in range(max_iter):
        # Compute gradient of smooth part (least squares)
        residual = y - X @ theta
        grad_smooth = -X.T @ residual / n
        
        # Gradient descent step
        theta_temp = theta - alpha * grad_smooth
        
        # Proximal operator (soft thresholding)
        theta = soft_threshold(theta_temp, alpha * lambda_reg)
    
    return theta

# Proximal gradient descent
lambda_reg = 0.1
theta_proximal = proximal_gradient_lasso(X, y, lambda_reg, alpha=0.01, max_iter=1000)

print(f"\nProximal gradient descent:")
print(f"Lambda: {lambda_reg}")
print(f"Non-zero coefficients: {np.sum(theta_proximal != 0)}")
print(f"Selected features: {np.where(theta_proximal != 0)[0]}")

# Compare with sklearn Lasso
lasso_sklearn = Lasso(alpha=lambda_reg, max_iter=1000)
lasso_sklearn.fit(X, y)
theta_sklearn = lasso_sklearn.coef_

print(f"\nSklearn Lasso:")
print(f"Non-zero coefficients: {np.sum(theta_sklearn != 0)}")
print(f"Selected features: {np.where(theta_sklearn != 0)[0]}")

# Compare results
print(f"\nComparison:")
print(f"Proximal GD non-zero: {np.sum(theta_proximal != 0)}")
print(f"Sklearn non-zero: {np.sum(theta_sklearn != 0)}")
```

### Python: EM Algorithm for GMM

```python
import numpy as np
from sklearn.datasets import make_blobs

class GMM:
    """Gaussian Mixture Model with EM algorithm"""
    
    def __init__(self, n_components=2, max_iter=100, tol=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.means = None
        self.covariances = None
    
    def fit(self, X):
        """Fit GMM using EM algorithm"""
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.ones(self.n_components) / self.n_components
        self.means = X[np.random.choice(n_samples, self.n_components, replace=False)]
        self.covariances = np.array([np.cov(X.T) for _ in range(self.n_components)])
        
        log_likelihood_old = -np.inf
        
        for iteration in range(self.max_iter):
            # E-step: Compute responsibilities
            responsibilities = np.zeros((n_samples, self.n_components))
            for k in range(self.n_components):
                # Multivariate normal PDF
                diff = X - self.means[k]
                inv_cov = np.linalg.inv(self.covariances[k])
                exp_term = np.exp(-0.5 * np.sum(diff @ inv_cov * diff, axis=1))
                responsibilities[:, k] = self.weights[k] * exp_term / \
                    (np.sqrt(np.linalg.det(self.covariances[k])) * (2 * np.pi)**(n_features/2))
            
            # Normalize responsibilities
            responsibilities = responsibilities / np.sum(responsibilities, axis=1, keepdims=True)
            
            # M-step: Update parameters
            Nk = np.sum(responsibilities, axis=0)
            
            self.weights = Nk / n_samples
            self.means = responsibilities.T @ X / Nk[:, None]
            
            for k in range(self.n_components):
                diff = X - self.means[k]
                self.covariances[k] = (responsibilities[:, k][:, None] * diff).T @ diff / Nk[k]
            
            # Compute log-likelihood
            log_likelihood = 0
            for k in range(self.n_components):
                diff = X - self.means[k]
                inv_cov = np.linalg.inv(self.covariances[k])
                log_det = np.log(np.linalg.det(self.covariances[k]))
                log_likelihood += np.sum(responsibilities[:, k] * 
                    (-0.5 * np.sum(diff @ inv_cov * diff, axis=1) - 
                     0.5 * n_features * np.log(2 * np.pi) - 0.5 * log_det))
            
            # Check convergence
            if np.abs(log_likelihood - log_likelihood_old) < self.tol:
                print(f"Converged at iteration {iteration}")
                break
            
            log_likelihood_old = log_likelihood

# Generate sample data
np.random.seed(42)
X, y_true = make_blobs(n_samples=300, centers=2, n_features=2, 
                        cluster_std=1.5, random_state=42)

print("EM Algorithm for GMM:")
print(f"Data: n={X.shape[0]}, features={X.shape[1]}")
print(f"True clusters: 2")

# Fit GMM
gmm = GMM(n_components=2, max_iter=100)
gmm.fit(X)

print(f"\nFitted parameters:")
print(f"Weights: {gmm.weights}")
print(f"Means: {gmm.means}")
print(f"Covariances:\n{gmm.covariances}")

# Predict cluster assignments
responsibilities = np.zeros((X.shape[0], gmm.n_components))
for k in range(gmm.n_components):
    diff = X - gmm.means[k]
    inv_cov = np.linalg.inv(gmm.covariances[k])
    exp_term = np.exp(-0.5 * np.sum(diff @ inv_cov * diff, axis=1))
    responsibilities[:, k] = gmm.weights[k] * exp_term / \
        (np.sqrt(np.linalg.det(gmm.covariances[k])) * (2 * np.pi))

cluster_assignments = np.argmax(responsibilities, axis=1)

print(f"\nCluster assignments:")
print(f"Cluster 0: {np.sum(cluster_assignments == 0)}")
print(f"Cluster 1: {np.sum(cluster_assignments == 1)}")
```

## Summary

### Key Takeaways

1. **Convex Sets**: Line segment between any two points stays within set. Important for feasible regions.

2. **Convex Functions**: $f(\lambda \mathbf{x} + (1-\lambda)\mathbf{y}) \leq \lambda f(\mathbf{x}) + (1-\lambda)f(\mathbf{y})$. Guarantees global minimum.

3. **Convex Optimization**: Minimize convex function over convex set. Any local minimum is global minimum.

4. **Lagrange Multipliers**: $\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda g(\mathbf{x})$. Handle equality constraints.

5. **KKT Conditions**: Necessary and sufficient conditions for optimality with inequality constraints. Include complementary slackness.

6. **Duality**: Primal and dual problems. Strong duality ($p^* = d^*$) holds under Slater's condition.

7. **Quadratic Programming**: Minimize quadratic objective with linear constraints. Used in SVM training.

8. **Interior Point Methods**: Use barrier functions to handle constraints. Polynomial time complexity.

9. **Subgradient Methods**: Handle non-differentiable functions. Used for L1 regularization.

10. **Proximal Algorithms**: Combine gradient descent with proximal operators. Efficient for composite objectives.

11. **ML Applications**:
    - SVM training uses quadratic programming
    - Regularization viewed as constrained optimization
    - EM algorithm for probabilistic models
    - Proximal methods for sparse learning

### Related Topics

- **Basic Optimization**: Foundation for optimization methods
- **Gradient Descent Advanced**: First-order optimization methods
- **Multivariate Calculus**: Gradients and Hessians
- **Regression Analysis**: Optimization for linear models

### Practice Problems

1. Show that $f(x) = x^2$ is convex using the definition.

2. Solve constrained optimization problem: minimize $x^2 + y^2$ subject to $x + y = 2$.

3. Derive KKT conditions for simple constrained problem.

4. Implement proximal gradient descent for Lasso regression.

5. Compare primal and dual formulations of SVM.

6. Implement EM algorithm for a simple mixture model.

### References

- "Convex Optimization" by Stephen Boyd and Lieven Vandenberghe
- "Numerical Optimization" by Jorge Nocedal and Stephen J. Wright
- "Convex Analysis" by R. Tyrrell Rockafellar
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "Learning with Kernels" by Bernhard Schölkopf and Alexander J. Smola
- CVXOPT documentation
