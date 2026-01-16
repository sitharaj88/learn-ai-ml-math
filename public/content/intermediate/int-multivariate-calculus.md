---
title: "Multivariate Calculus"
description: "Calculus of functions with multiple variables, essential for understanding high-dimensional optimization in ML."
readingTime: "6 hours"
prerequisites: "Derivatives, Integrals"
---

# Multivariate Calculus

## Introduction

Multivariate calculus extends single-variable calculus to functions of multiple variables. In machine learning and AI, we constantly work with high-dimensional parameter spaces, loss functions, and data representations. Understanding multivariate calculus is crucial for:

- Computing gradients for neural network training
- Understanding backpropagation in multi-layer networks
- Optimizing high-dimensional parameter spaces
- Analyzing curvature of loss surfaces
- Implementing advanced optimization algorithms

This topic builds upon single-variable derivatives and integrals, introducing concepts like partial derivatives, gradients, Hessians, and Jacobians that are fundamental to modern ML algorithms.

## Partial Derivatives

### Definition

For a function $f(x_1, x_2, \ldots, x_n)$ of $n$ variables, the **partial derivative** with respect to $x_i$ measures how $f$ changes as $x_i$ changes while keeping all other variables constant:

$$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}$$

### Computing Partial Derivatives

To compute $\frac{\partial f}{\partial x_i}$:
1. Treat all variables except $x_i$ as constants
2. Apply standard differentiation rules to $x_i$

**Example 1**: For $f(x, y) = x^2 + 3xy + y^3$

$$\frac{\partial f}{\partial x} = 2x + 3y$$
$$\frac{\partial f}{\partial y} = 3x + 3y^2$$

**Example 2**: For $f(x, y, z) = e^{xy} \sin(z)$

$$\frac{\partial f}{\partial x} = y e^{xy} \sin(z)$$
$$\frac{\partial f}{\partial y} = x e^{xy} \sin(z)$$
$$\frac{\partial f}{\partial z} = e^{xy} \cos(z)$$

### Higher-Order Partial Derivatives

We can take partial derivatives multiple times:

**Second-order partial derivatives**:

$$\frac{\partial^2 f}{\partial x^2} = \frac{\partial}{\partial x}\left(\frac{\partial f}{\partial x}\right)$$
$$\frac{\partial^2 f}{\partial x \partial y} = \frac{\partial}{\partial x}\left(\frac{\partial f}{\partial y}\right)$$

**Clairaut's Theorem**: Under mild conditions, mixed partial derivatives are equal:

$$\frac{\partial^2 f}{\partial x \partial y} = \frac{\partial^2 f}{\partial y \partial x}$$

**Example**: For $f(x, y) = x^3y^2 + 2xy$

$$\frac{\partial f}{\partial x} = 3x^2y^2 + 2y$$
$$\frac{\partial f}{\partial y} = 2x^3y + 2x$$
$$\frac{\partial^2 f}{\partial x \partial y} = 6x^2y + 2$$
$$\frac{\partial^2 f}{\partial y \partial x} = 6x^2y + 2$$

### ML Example: Partial Derivatives in Loss Functions

For Mean Squared Error with multiple parameters:

$$L(w_1, w_2) = \frac{1}{n}\sum_{i=1}^n (y_i - (w_1x_{i1} + w_2x_{i2}))^2$$

$$\frac{\partial L}{\partial w_1} = -\frac{2}{n}\sum_{i=1}^n x_{i1}(y_i - (w_1x_{i1} + w_2x_{i2}))$$
$$\frac{\partial L}{\partial w_2} = -\frac{2}{n}\sum_{i=1}^n x_{i2}(y_i - (w_1x_{i1} + w_2x_{i2}))$$

## Gradient Vector

### Definition

The **gradient** of a scalar function $f: \mathbb{R}^n \to \mathbb{R}$ is a vector of its partial derivatives:

$$\nabla f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

The gradient points in the direction of steepest ascent, and its magnitude gives the rate of increase.

### Properties

1. **Direction of steepest ascent**: $\nabla f$ points in the direction of maximum increase
2. **Orthogonal to level sets**: $\nabla f$ is perpendicular to level curves/surfaces
3. **Zero at extrema**: $\nabla f = \mathbf{0}$ at local maxima, minima, or saddle points

**Example**: For $f(x, y) = x^2 + y^2$

$$\nabla f = \begin{bmatrix} 2x \\ 2y \end{bmatrix}$$

At point $(1, 2)$: $\nabla f = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$

### Gradient in ML: Parameter Updates

In gradient descent, we use the negative gradient to minimize loss:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla L(\boldsymbol{\theta}_t)$$

Where:
- $\boldsymbol{\theta}$ is the parameter vector
- $\alpha$ is the learning rate
- $L$ is the loss function

**Example**: Linear Regression

$$L(\mathbf{w}) = \frac{1}{n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$$

$$\nabla_{\mathbf{w}} L = \frac{2}{n}\mathbf{X}^T(\mathbf{X}\mathbf{w} - \mathbf{y})$$

## Directional Derivatives

### Definition

The **directional derivative** of $f$ at point $\mathbf{x}$ in direction of unit vector $\mathbf{u}$ measures the rate of change of $f$ in that direction:

$$D_{\mathbf{u}}f(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{u}) - f(\mathbf{x})}{h}$$

### Computing Directional Derivatives

Using the gradient:

$$D_{\mathbf{u}}f(\mathbf{x}) = \nabla f(\mathbf{x}) \cdot \mathbf{u}$$

Where $\mathbf{u}$ must be a unit vector ($\|\mathbf{u}\| = 1$).

**Example**: For $f(x, y) = x^2 + y^2$ at $(1, 1)$ in direction $\mathbf{u} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 \\ 1 \end{bmatrix}$

$$\nabla f(1, 1) = \begin{bmatrix} 2 \\ 2 \end{bmatrix}$$
$$D_{\mathbf{u}}f(1, 1) = \begin{bmatrix} 2 \\ 2 \end{bmatrix} \cdot \frac{1}{\sqrt{2}}\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \frac{2 + 2}{\sqrt{2}} = 2\sqrt{2}$$

### Maximum Directional Derivative

The maximum directional derivative occurs in the direction of the gradient:

$$\max_{\|\mathbf{u}\|=1} D_{\mathbf{u}}f(\mathbf{x}) = \|\nabla f(\mathbf{x})\|$$

This is why gradient descent is effective: it always moves in the direction of steepest descent.

## Hessian Matrix

### Definition

The **Hessian matrix** is a square matrix of second-order partial derivatives:

$$
\mathbf{H} = \begin{bmatrix}
\frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\
\frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots & \frac{\partial^2 f}{\partial x_2 \partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial^2 f}{\partial x_n \partial x_1} & \frac{\partial^2 f}{\partial x_n \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_n^2}
\end{bmatrix}
$$

The Hessian is symmetric under mild conditions ($\mathbf{H} = \mathbf{H}^T$).

### Example

For $f(x, y) = x^2 + 3xy + y^2$:

$$
\mathbf{H} = \begin{bmatrix}
\frac{\partial^2 f}{\partial x^2} & \frac{\partial^2 f}{\partial x \partial y} \\
\frac{\partial^2 f}{\partial y \partial x} & \frac{\partial^2 f}{\partial y^2}
\end{bmatrix} = \begin{bmatrix}
2 & 3 \\
3 & 2
\end{bmatrix}
$$

### Critical Point Classification

Using the Hessian to classify critical points ($\nabla f = \mathbf{0}$):

1. **Positive definite** (all eigenvalues > 0): Local minimum
2. **Negative definite** (all eigenvalues < 0): Local maximum
3. **Indefinite** (mixed eigenvalues): Saddle point
4. **Positive semidefinite**: Could be minimum or flat region

**Example**: For $f(x, y) = x^2 + y^2$ at $(0, 0)$:

$$\mathbf{H} = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}$$

Eigenvalues: $\lambda_1 = 2$, $\lambda_2 = 2$ (both positive) → Local minimum

### ML Application: Newton's Method

Newton's method uses the Hessian for second-order optimization:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{H}^{-1}(\boldsymbol{\theta}_t)\nabla L(\boldsymbol{\theta}_t)$$

This converges faster than gradient descent but requires computing and inverting the Hessian.

## Jacobian Matrix

### Definition

For a vector-valued function $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$, the **Jacobian matrix** contains all first-order partial derivatives:

$$
\mathbf{J} = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{bmatrix}
$$

### Example

For $\mathbf{f}(x, y) = \begin{bmatrix} x^2 + y \\ xy \end{bmatrix}$:

$$
\mathbf{J} = \begin{bmatrix}
\frac{\partial f_1}{\partial x} & \frac{\partial f_1}{\partial y} \\
\frac{\partial f_2}{\partial x} & \frac{\partial f_2}{\partial y}
\end{bmatrix} = \begin{bmatrix}
2x & 1 \\
y & x
\end{bmatrix}
$$

### ML Application: Neural Network Layers

For a neural network layer $\mathbf{a} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$, the Jacobian of the output with respect to input is:

$$
\frac{\partial \mathbf{a}}{\partial \mathbf{x}} = \text{diag}(\sigma'(\mathbf{z})) \mathbf{W}
$$

This is crucial for backpropagation.

## Chain Rule in Multiple Dimensions

### Scalar Composition

For $z = f(g_1(x, y), g_2(x, y))$:

$$\frac{\partial z}{\partial x} = \frac{\partial z}{\partial g_1}\frac{\partial g_1}{\partial x} + \frac{\partial z}{\partial g_2}\frac{\partial g_2}{\partial x}$$
$$\frac{\partial z}{\partial y} = \frac{\partial z}{\partial g_1}\frac{\partial g_1}{\partial y} + \frac{\partial z}{\partial g_2}\frac{\partial g_2}{\partial y}$$

### Vector Chain Rule

For $\mathbf{y} = \mathbf{f}(\mathbf{x})$ and $\mathbf{z} = \mathbf{g}(\mathbf{y})$:

$$\frac{\partial \mathbf{z}}{\partial \mathbf{x}} = \frac{\partial \mathbf{z}}{\partial \mathbf{y}} \cdot \frac{\partial \mathbf{y}}{\partial \mathbf{x}}$$

This is matrix multiplication of Jacobians!

### ML Application: Backpropagation

Backpropagation is essentially the chain rule applied through neural network layers:

$$\frac{\partial L}{\partial \mathbf{W}^{(l)}} = \frac{\partial L}{\partial \mathbf{a}^{(l)}} \cdot \frac{\partial \mathbf{a}^{(l)}}{\partial \mathbf{z}^{(l)}} \cdot \frac{\partial \mathbf{z}^{(l)}}{\partial \mathbf{W}^{(l)}}$$

This efficient computation is what makes training deep neural networks possible.

## Multiple Integrals

### Double Integrals

For a function $f(x, y)$ over region $R$:

$$\iint_R f(x, y) \, dA = \int_{y_1}^{y_2} \int_{x_1(y)}^{x_2(y)} f(x, y) \, dx \, dy$$

**Example**: $\int_0^1 \int_0^1 (x + y) \, dx \, dy$

$$= \int_0^1 \left[\frac{x^2}{2} + xy\right]_0^1 \, dy = \int_0^1 \left(\frac{1}{2} + y\right) \, dy$$
$$= \left[\frac{y}{2} + \frac{y^2}{2}\right]_0^1 = 1$$

### Triple Integrals

For $f(x, y, z)$ over region $V$:

$$\iiint_V f(x, y, z) \, dV = \int \int \int f(x, y, z) \, dx \, dy \, dz$$

### ML Application: Expected Values

For continuous random variables with joint density $f(x, y)$:

$$\mathbb{E}[g(X, Y)] = \iint g(x, y) f(x, y) \, dx \, dy$$

## Constrained Optimization: Lagrange Multipliers

### Method of Lagrange Multipliers

To optimize $f(\mathbf{x})$ subject to constraint $g(\mathbf{x}) = 0$:

$$\nabla f(\mathbf{x}) = \lambda \nabla g(\mathbf{x})$$

Where $\lambda$ is the Lagrange multiplier.

### Multiple Constraints

For constraints $g_1(\mathbf{x}) = 0, \ldots, g_k(\mathbf{x}) = 0$:

$$\nabla f(\mathbf{x}) = \sum_{i=1}^k \lambda_i \nabla g_i(\mathbf{x})$$

### Example

Maximize $f(x, y) = xy$ subject to $x + y = 10$.

Constraint: $g(x, y) = x + y - 10 = 0$

$$\nabla f = \begin{bmatrix} y \\ x \end{bmatrix}, \quad \nabla g = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

$$\begin{bmatrix} y \\ x \end{bmatrix} = \lambda \begin{bmatrix} 1 \\ 1 \end{bmatrix} \implies y = \lambda, x = \lambda$$

From constraint: $2\lambda = 10 \implies \lambda = 5$

Solution: $x = 5, y = 5$, maximum value: $f(5, 5) = 25$

### ML Application: Regularization as Constraint

L2 regularization can be viewed as constrained optimization:

Minimize $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ subject to $\|\mathbf{w}\|^2 \leq C$

This is equivalent to minimizing $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 + \lambda\|\mathbf{w}\|^2$

## ML/AI Applications

### Neural Network Backpropagation

Backpropagation computes gradients efficiently using the chain rule:

$$\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} (\mathbf{a}^{(l-1)})^T$$

Where $\delta^{(l)}$ is the error at layer $l$.

### Gradient Descent in High Dimensions

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla L(\boldsymbol{\theta}_t)$$

The gradient $\nabla L$ can have millions of dimensions in deep learning.

### Loss Surface Analysis

The Hessian matrix reveals:
- **Curvature**: How quickly the loss changes
- **Saddle points**: Regions where gradient is zero but not optimal
- **Conditioning**: How well-behaved the optimization landscape is

### Batch Normalization

Batch normalization uses gradients and statistics:

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$

Gradients flow through this transformation during backpropagation.

## Code Examples

### Python: Partial Derivatives and Gradients

```python
import numpy as np

def f(x, y):
    """Example function: f(x, y) = x^2 + 3xy + y^2"""
    return x**2 + 3*x*y + y**2

def partial_derivative_x(x, y, h=1e-6):
    """Numerical partial derivative with respect to x"""
    return (f(x + h, y) - f(x, y)) / h

def partial_derivative_y(x, y, h=1e-6):
    """Numerical partial derivative with respect to y"""
    return (f(x, y + h) - f(x, y)) / h

def gradient(x, y):
    """Gradient vector of f"""
    df_dx = partial_derivative_x(x, y)
    df_dy = partial_derivative_y(x, y)
    return np.array([df_dx, df_dy])

# Compute gradient at point (1, 2)
x, y = 1, 2
grad = gradient(x, y)

print("Partial Derivatives and Gradients:")
print(f"f(x, y) = x² + 3xy + y²")
print(f"Point: ({x}, {y})")
print(f"∂f/∂x = {partial_derivative_x(x, y):.4f}")
print(f"∂f/∂y = {partial_derivative_y(x, y):.4f}")
print(f"∇f = {grad}")

# Verify with analytical solution
analytical_grad = np.array([2*x + 3*y, 3*x + 2*y])
print(f"Analytical gradient: {analytical_grad}")
print(f"Error: {np.linalg.norm(grad - analytical_grad):.6f}")
```

### Python: Hessian Matrix

```python
import numpy as np

def hessian(f, x, y, h=1e-6):
    """Compute Hessian matrix numerically"""
    # Second derivatives
    d2f_dx2 = (f(x + h, y) - 2*f(x, y) + f(x - h, y)) / h**2
    d2f_dy2 = (f(x, y + h) - 2*f(x, y) + f(x, y - h)) / h**2
    d2f_dxdy = (f(x + h, y + h) - f(x + h, y - h) - 
                f(x - h, y + h) + f(x - h, y - h)) / (4 * h**2)
    
    return np.array([[d2f_dx2, d2f_dxdy],
                   [d2f_dxdy, d2f_dy2]])

# Example function
def f(x, y):
    return x**2 + 3*x*y + y**2

# Compute Hessian at (1, 1)
x, y = 1, 1
H = hessian(f, x, y)

print("Hessian Matrix:")
print(f"f(x, y) = x² + 3xy + y²")
print(f"Point: ({x}, {y})")
print(f"H =\n{H}")

# Compute eigenvalues for classification
eigenvalues = np.linalg.eigvals(H)
print(f"\nEigenvalues: {eigenvalues}")

if np.all(eigenvalues > 0):
    print("Classification: Positive definite (local minimum)")
elif np.all(eigenvalues < 0):
    print("Classification: Negative definite (local maximum)")
else:
    print("Classification: Indefinite (saddle point)")
```

### Python: Directional Derivatives

```python
import numpy as np

def directional_derivative(f, x, y, u, h=1e-6):
    """Compute directional derivative in direction of unit vector u"""
    u = np.array(u) / np.linalg.norm(u)  # Normalize
    return (f(x + h*u[0], y + h*u[1]) - f(x, y)) / h

def gradient_directional(f, x, y, u):
    """Compute directional derivative using gradient"""
    grad = np.array([partial_derivative_x(f, x, y), 
                    partial_derivative_y(f, x, y)])
    u = np.array(u) / np.linalg.norm(u)
    return np.dot(grad, u)

def partial_derivative_x(f, x, y, h=1e-6):
    return (f(x + h, y) - f(x, y)) / h

def partial_derivative_y(f, x, y, h=1e-6):
    return (f(x, y + h) - f(x, y)) / h

# Example function
def f(x, y):
    return x**2 + y**2

# Point and direction
x, y = 1, 1
u = [1, 1]  # Direction

print("Directional Derivatives:")
print(f"f(x, y) = x² + y²")
print(f"Point: ({x}, {y})")
print(f"Direction: {u}")

dd = directional_derivative(f, x, y, u)
dd_grad = gradient_directional(f, x, y, u)

print(f"\nDirectional derivative (numerical): {dd:.4f}")
print(f"Directional derivative (using gradient): {dd_grad:.4f}")

# Maximum directional derivative
grad = np.array([partial_derivative_x(f, x, y), 
                 partial_derivative_y(f, x, y)])
max_dd = np.linalg.norm(grad)
print(f"\nMaximum directional derivative: {max_dd:.4f}")
print(f"(occurs in direction of gradient: {grad / np.linalg.norm(grad)})")
```

### Python: Jacobian Matrix

```python
import numpy as np

def jacobian(f, x, h=1e-6):
    """Compute Jacobian matrix numerically"""
    x = np.array(x, dtype=float)
    n = len(x)
    m = len(f(x))
    J = np.zeros((m, n))
    
    for i in range(n):
        x_plus = x.copy()
        x_plus[i] += h
        x_minus = x.copy()
        x_minus[i] -= h
        J[:, i] = (f(x_plus) - f(x_minus)) / (2 * h)
    
    return J

# Example: f(x, y) = [x² + y, xy]
def f(x):
    return np.array([x[0]**2 + x[1], x[0] * x[1]])

# Compute Jacobian at (1, 2)
x = [1, 2]
J = jacobian(f, x)

print("Jacobian Matrix:")
print(f"f(x, y) = [x² + y, xy]")
print(f"Point: ({x[0]}, {x[1]})")
print(f"J =\n{J}")

# Analytical solution
J_analytical = np.array([[2*x[0], 1],
                        [x[1], x[0]]])
print(f"\nAnalytical Jacobian:\n{J_analytical}")
print(f"Error: {np.linalg.norm(J - J_analytical):.6f}")
```

### Python: Gradient Descent for Multivariate Function

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    """Objective function: f(x, y) = x² + 2y² + 2xy"""
    return x**2 + 2*y**2 + 2*x*y

def gradient(x, y):
    """Gradient of f"""
    df_dx = 2*x + 2*y
    df_dy = 4*y + 2*x
    return np.array([df_dx, df_dy])

def gradient_descent(start_x, start_y, learning_rate=0.1, max_iter=100, tol=1e-6):
    """Gradient descent optimization"""
    x, y = start_x, start_y
    path = [(x, y)]
    
    for i in range(max_iter):
        grad = gradient(x, y)
        grad_norm = np.linalg.norm(grad)
        
        if grad_norm < tol:
            print(f"Converged after {i} iterations")
            break
        
        # Update parameters
        x = x - learning_rate * grad[0]
        y = y - learning_rate * grad[1]
        path.append((x, y))
    
    return np.array(path), x, y

# Run gradient descent
start_x, start_y = 3, 3
path, final_x, final_y = gradient_descent(start_x, start_y, 
                                         learning_rate=0.1, 
                                         max_iter=100)

print("Gradient Descent:")
print(f"Starting point: ({start_x}, {start_y})")
print(f"Final point: ({final_x:.6f}, {final_y:.6f})")
print(f"Final value: {f(final_x, final_y):.6f}")
print(f"Number of iterations: {len(path) - 1}")

# Verify with analytical solution
# ∇f = [2x + 2y, 4y + 2x] = 0
# 2x + 2y = 0 → x = -y
# 4y + 2x = 0 → 4y - 2y = 0 → y = 0, x = 0
print(f"\nAnalytical solution: (0, 0)")
print(f"Analytical value: {f(0, 0):.6f}")
```

### Python: Neural Network Gradient Computation

```python
import numpy as np

def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of sigmoid"""
    s = sigmoid(x)
    return s * (1 - s)

def forward_pass(X, W1, b1, W2, b2):
    """Forward pass through 2-layer network"""
    z1 = W1 @ X + b1
    a1 = sigmoid(z1)
    z2 = W2 @ a1 + b2
    a2 = sigmoid(z2)
    return z1, a1, z2, a2

def backward_pass(X, y, W1, b1, W2, b2, z1, a1, z2, a2):
    """Backward pass (compute gradients)"""
    # Output layer gradients
    dL_da2 = a2 - y
    da2_dz2 = sigmoid_derivative(z2)
    dL_dz2 = dL_da2 * da2_dz2
    
    # Hidden layer gradients
    dL_dW2 = np.outer(dL_dz2, a1)
    dL_db2 = dL_dz2
    
    dL_da1 = W2.T @ dL_dz2
    da1_dz1 = sigmoid_derivative(z1)
    dL_dz1 = dL_da1 * da1_dz1
    
    dL_dW1 = np.outer(dL_dz1, X)
    dL_db1 = dL_dz1
    
    return dL_dW1, dL_db1, dL_dW2, dL_db2

# Network architecture
input_size = 2
hidden_size = 3
output_size = 1

# Initialize parameters
np.random.seed(42)
W1 = np.random.randn(hidden_size, input_size) * 0.1
b1 = np.zeros(hidden_size)
W2 = np.random.randn(output_size, hidden_size) * 0.1
b2 = np.zeros(output_size)

# Sample data
X = np.array([0.5, 0.3])
y = np.array([1.0])

print("Neural Network Gradient Computation:")
print(f"Input: {X}")
print(f"Target: {y}")
print(f"\nNetwork architecture:")
print(f"Input size: {input_size}")
print(f"Hidden size: {hidden_size}")
print(f"Output size: {output_size}")

# Forward pass
z1, a1, z2, a2 = forward_pass(X, W1, b1, W2, b2)
print(f"\nForward pass:")
print(f"z1 = {z1}")
print(f"a1 = {a1}")
print(f"z2 = {z2}")
print(f"a2 (prediction) = {a2}")

# Backward pass
dL_dW1, dL_db1, dL_dW2, dL_db2 = backward_pass(X, y, W1, b1, W2, b2, z1, a1, z2, a2)

print(f"\nBackward pass (gradients):")
print(f"∂L/∂W1 =\n{dL_dW1}")
print(f"∂L/∂b1 = {dL_db1}")
print(f"∂L/∂W2 =\n{dL_dW2}")
print(f"∂L/∂b2 = {dL_db2}")

# Compute loss
loss = 0.5 * (a2[0] - y[0])**2
print(f"\nLoss (MSE): {loss:.6f}")
```

### Python: Lagrange Multipliers

```python
import numpy as np
from scipy.optimize import minimize

def objective(vars):
    """Objective function to maximize: f(x, y) = xy"""
    x, y = vars
    return -x * y  # Negative because we want to maximize

def constraint(vars):
    """Constraint: x + y = 10"""
    x, y = vars
    return x + y - 10

# Initial guess
x0 = [1, 1]

# Define constraint
cons = {'type': 'eq', 'fun': constraint}

# Solve using scipy
result = minimize(objective, x0, constraints=cons, method='SLSQP')

print("Lagrange Multipliers Example:")
print("Maximize f(x, y) = xy subject to x + y = 10")

x_opt, y_opt = result.x
print(f"\nOptimal solution:")
print(f"x = {x_opt:.6f}")
print(f"y = {y_opt:.6f}")
print(f"Maximum value: {x_opt * y_opt:.6f}")

# Verify with analytical solution
# ∇f = λ∇g → [y, x] = λ[1, 1] → y = x
# x + y = 10 → 2x = 10 → x = 5, y = 5
print(f"\nAnalytical solution:")
print(f"x = 5, y = 5")
print(f"Maximum value: 25")
```

## Summary

### Key Takeaways

1. **Partial Derivatives**: Measure change in one variable while holding others constant. Fundamental for computing gradients.

2. **Gradient Vector**: $\nabla f$ points in direction of steepest ascent. Used in gradient descent for optimization.

3. **Directional Derivatives**: $D_{\mathbf{u}}f = \nabla f \cdot \mathbf{u}$ measures rate of change in any direction.

4. **Hessian Matrix**: Matrix of second partial derivatives. Used to classify critical points and understand curvature.

5. **Jacobian Matrix**: Generalization of gradient for vector-valued functions. Essential for backpropagation.

6. **Chain Rule**: $\frac{\partial z}{\partial \mathbf{x}} = \frac{\partial z}{\partial \mathbf{y}} \cdot \frac{\partial \mathbf{y}}{\partial \mathbf{x}}$. Foundation of backpropagation.

7. **Multiple Integrals**: Extend integration to multiple dimensions. Used in probability and expected value calculations.

8. **Lagrange Multipliers**: Method for constrained optimization. $\nabla f = \lambda \nabla g$.

9. **ML Applications**:
   - Backpropagation uses chain rule through Jacobians
   - Gradient descent uses gradients for parameter updates
   - Hessian analysis reveals optimization landscape properties
   - Constrained optimization appears in regularization

### Related Topics

- **Gradient Descent Advanced**: Advanced optimization algorithms using gradients
- **Optimization Methods**: Constrained optimization and convex optimization
- **Derivatives**: Foundation for multivariate calculus
- **Tensor Calculus**: Higher-order tensor derivatives for advanced ML

### Practice Problems

1. Compute $\nabla f$ for $f(x, y, z) = x^2y + y^2z + z^2x$.

2. Find the Hessian matrix of $f(x, y) = x^3 + y^3 - 3xy$ and classify critical points.

3. Compute the directional derivative of $f(x, y) = x^2 + y^2$ at $(1, 2)$ in direction $\mathbf{u} = [1, 1]$.

4. Find the Jacobian of $\mathbf{f}(x, y) = [e^x \cos(y), e^x \sin(y)]$.

5. Use Lagrange multipliers to maximize $f(x, y, z) = xyz$ subject to $x + y + z = 6$.

6. Implement gradient descent for $f(x, y) = (x-1)^2 + (y-2)^2$ starting from $(3, 3)$.

### References

- "Multivariate Calculus" by James Stewart
- "Calculus" by Michael Spivak
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
- Khan Academy: Multivariable Calculus
- 3Blue1Brown: Essence of Calculus
- CS231n: Convolutional Neural Networks (gradient computation section)
