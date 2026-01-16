---
title: "Derivatives"
description: "Calculus fundamentals focusing on rates of change, essential for understanding optimization algorithms in ML."
readingTime: "5 hours"
prerequisites: "Functions and Graphs"
---

# Derivatives

## Introduction

Derivatives are one of the most powerful tools in mathematics and are absolutely fundamental to machine learning and artificial intelligence. They measure how fast a function is changing at any given point—the instantaneous rate of change.

In ML, derivatives are the backbone of optimization algorithms like gradient descent, which is how neural networks learn. Understanding derivatives is essential for:
- Training neural networks via backpropagation
- Optimizing model parameters
- Understanding how small changes in inputs affect outputs
- Computing gradients for loss functions

## Limits and Continuity

### Understanding Limits

A **limit** describes what value a function approaches as the input approaches a certain value:

$$\lim_{x \to a} f(x) = L$$

This means: as $x$ gets closer and closer to $a$, $f(x)$ gets closer and closer to $L$.

**Example**: $\lim_{x \to 2} (3x + 1) = 7$

As $x$ approaches 2, $3x + 1$ approaches $3(2) + 1 = 7$.

### One-Sided Limits

- **Left-hand limit**: $\lim_{x \to a^-} f(x)$ (approaching from the left)
- **Right-hand limit**: $\lim_{x \to a^+} f(x)$ (approaching from the right)

A limit exists only if both one-sided limits are equal.

### Continuity

A function $f(x)$ is **continuous** at $x = a$ if:

1. $f(a)$ is defined
2. $\lim_{x \to a} f(x)$ exists
3. $\lim_{x \to a} f(x) = f(a)$

**Example**: $f(x) = x^2$ is continuous everywhere.

**Example**: $f(x) = \frac{1}{x}$ is discontinuous at $x = 0$ (vertical asymptote).

### ML Example: Smooth Loss Functions

For gradient-based optimization, we need continuous, differentiable loss functions. The Mean Squared Error (MSE) is smooth and continuous everywhere:

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$$

This ensures gradients exist at all points, allowing gradient descent to work properly.

## Definition of the Derivative

### The Derivative as a Limit

The derivative of $f(x)$ at point $a$ is:

$$f'(a) = \lim_{h \to 0} \frac{f(a + h) - f(a)}{h}$$

This represents the instantaneous rate of change of $f$ at $x = a$.

### Geometric Interpretation

The derivative is the **slope of the tangent line** to the curve at a point.

**Visualization**: Imagine a curve. The tangent line at any point "just touches" the curve at that point and has the same direction as the curve. The derivative is the slope of this tangent line.

### Physical Interpretation

- **Position** → **Velocity** → **Acceleration**
- If $s(t)$ is position, then $s'(t)$ is velocity
- If $v(t)$ is velocity, then $v'(t)$ is acceleration

### Computing a Derivative from the Definition

**Example**: Find $f'(x)$ for $f(x) = x^2$

$$f'(x) = \lim_{h \to 0} \frac{(x + h)^2 - x^2}{h}$$
$$= \lim_{h \to 0} \frac{x^2 + 2xh + h^2 - x^2}{h}$$
$$= \lim_{h \to 0} \frac{2xh + h^2}{h}$$
$$= \lim_{h \to 0} (2x + h)$$
$$= 2x$$

So, $\frac{d}{dx}(x^2) = 2x$

### ML Example: Sensitivity Analysis

The derivative tells us how sensitive a model's output is to small changes in its parameters. If $\frac{\partial L}{\partial w}$ is large, a small change in weight $w$ causes a large change in loss $L$.

## Rules of Differentiation

### Power Rule

For $f(x) = x^n$:

$$f'(x) = n \cdot x^{n-1}$$

**Examples**:
- $\frac{d}{dx}(x^3) = 3x^2$
- $\frac{d}{dx}(x^{-2}) = -2x^{-3} = -\frac{2}{x^3}$
- $\frac{d}{dx}(\sqrt{x}) = \frac{d}{dx}(x^{1/2}) = \frac{1}{2}x^{-1/2} = \frac{1}{2\sqrt{x}}$

### Constant Multiple Rule

For $f(x) = c \cdot g(x)$:

$$f'(x) = c \cdot g'(x)$$

**Example**: $\frac{d}{dx}(5x^3) = 5 \cdot 3x^2 = 15x^2$

### Sum and Difference Rules

For $f(x) = g(x) \pm h(x)$:

$$f'(x) = g'(x) \pm h'(x)$$

**Example**: $\frac{d}{dx}(x^3 + 2x - 5) = 3x^2 + 2$

### Product Rule

For $f(x) = g(x) \cdot h(x)$:

$$f'(x) = g'(x) \cdot h(x) + g(x) \cdot h'(x)$$

**Mnemonic**: "First D-Second plus Second D-First"

**Example**: $\frac{d}{dx}(x^2 \cdot e^x) = 2x \cdot e^x + x^2 \cdot e^x = e^x(2x + x^2)$

### Quotient Rule

For $f(x) = \frac{g(x)}{h(x)}$:

$$f'(x) = \frac{g'(x) \cdot h(x) - g(x) \cdot h'(x)}{[h(x)]^2}$$

**Mnemonic**: "Low D-High minus High D-Low, over the square of what's below"

**Example**: $\frac{d}{dx}\left(\frac{x}{x+1}\right) = \frac{1 \cdot (x+1) - x \cdot 1}{(x+1)^2} = \frac{1}{(x+1)^2}$

### Derivatives of Common Functions

**Polynomials**: Use the power rule

**Exponential**: $\frac{d}{dx}(e^x) = e^x$

**Natural Logarithm**: $\frac{d}{dx}(\ln x) = \frac{1}{x}$

**Trigonometric**:
- $\frac{d}{dx}(\sin x) = \cos x$
- $\frac{d}{dx}(\cos x) = -\sin x$

## The Chain Rule

### Definition

For composite functions $f(x) = g(h(x))$:

$$f'(x) = g'(h(x)) \cdot h'(x)$$

This means: differentiate the outer function, then multiply by the derivative of the inner function.

### Step-by-Step Application

1. Identify the outer and inner functions
2. Differentiate the outer function (keeping inner function unchanged)
3. Multiply by the derivative of the inner function

**Example 1**: $\frac{d}{dx}((3x + 1)^5)$

- Outer: $g(u) = u^5$, Inner: $h(x) = 3x + 1$
- $g'(u) = 5u^4$, $h'(x) = 3$
- $f'(x) = 5(3x + 1)^4 \cdot 3 = 15(3x + 1)^4$

**Example 2**: $\frac{d}{dx}(e^{x^2})$

- Outer: $g(u) = e^u$, Inner: $h(x) = x^2$
- $g'(u) = e^u$, $h'(x) = 2x$
- $f'(x) = e^{x^2} \cdot 2x = 2xe^{x^2}$

**Example 3**: $\frac{d}{dx}(\ln(3x^2 + 1))$

- Outer: $g(u) = \ln u$, Inner: $h(x) = 3x^2 + 1$
- $g'(u) = \frac{1}{u}$, $h'(x) = 6x$
- $f'(x) = \frac{1}{3x^2 + 1} \cdot 6x = \frac{6x}{3x^2 + 1}$

### ML Example: Backpropagation

Backpropagation is essentially the chain rule applied through neural network layers:

$$\frac{\partial L}{\partial w^{(l)}} = \frac{\partial L}{\partial a^{(l)}} \cdot \frac{\partial a^{(l)}}{\partial z^{(l)}} \cdot \frac{\partial z^{(l)}}{\partial w^{(l)}}$$

Where:
- $L$ is the loss
- $a^{(l)}$ is the activation of layer $l$
- $z^{(l)}$ is the pre-activation of layer $l$
- $w^{(l)}$ is the weight of layer $l$

## Higher-Order Derivatives

### Second Derivative

The second derivative is the derivative of the first derivative:

$$f''(x) = \frac{d}{dx}\left(\frac{d}{dx}f(x)\right)$$

**Notation**: $f''(x)$ or $\frac{d^2f}{dx^2}$

### Interpretation

- **First derivative**: Rate of change (slope)
- **Second derivative**: Rate of change of the rate of change (curvature)

**Example**: For $f(x) = x^3$

- $f'(x) = 3x^2$ (velocity)
- $f''(x) = 6x$ (acceleration)

### Concavity

- $f''(x) > 0$: Function is **concave up** (shaped like a cup)
- $f''(x) < 0$: Function is **concave down** (shaped like a frown)

### ML Example: Optimization Landscapes

The second derivative (Hessian matrix in multiple dimensions) tells us about the curvature of the loss surface:
- Positive curvature: Local minimum
- Negative curvature: Local maximum
- Mixed curvature: Saddle point

## Partial Derivatives

### Definition

For a function of multiple variables $f(x, y, z, \ldots)$, a **partial derivative** measures the rate of change with respect to one variable while holding others constant.

$$\frac{\partial f}{\partial x} = \lim_{h \to 0} \frac{f(x + h, y, z, \ldots) - f(x, y, z, \ldots)}{h}$$

### Computing Partial Derivatives

Treat all variables except the one you're differentiating with respect to as constants.

**Example**: For $f(x, y) = x^2y + 3xy^2$

$$\frac{\partial f}{\partial x} = 2xy + 3y^2$$
$$\frac{\partial f}{\partial y} = x^2 + 6xy$$

### The Gradient

The **gradient** is a vector of all partial derivatives:

$$\nabla f = \left[\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z}, \ldots\right]$$

**Example**: For $f(x, y) = x^2 + y^2$

$$\nabla f = \left[\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right] = [2x, 2y]$$

### ML Example: Gradient of Loss Function

For Mean Squared Error with a single weight:

$$L(w) = \frac{1}{n}\sum_{i=1}^n(y_i - wx_i)^2$$

$$\frac{dL}{dw} = \frac{1}{n}\sum_{i=1}^n 2(y_i - wx_i)(-x_i) = -\frac{2}{n}\sum_{i=1}^n x_i(y_i - wx_i)$$

This gradient tells us how to update the weight to reduce loss.

## Applications in ML/AI

### Gradient Descent

Gradient descent uses derivatives to find minimum of a function:

$$w_{t+1} = w_t - \alpha \cdot \frac{\partial L}{\partial w}$$

Where:
- $w_t$ is the current weight
- $\alpha$ is the learning rate
- $\frac{\partial L}{\partial w}$ is the gradient

The gradient points in the direction of steepest ascent, so we move in the opposite direction.

### Backpropagation

Backpropagation computes gradients for all parameters in a neural network:

1. **Forward pass**: Compute predictions
2. **Compute loss**: Measure error
3. **Backward pass**: Use chain rule to compute gradients
4. **Update parameters**: Apply gradient descent

### Activation Function Derivatives

**ReLU**: $\text{ReLU}(x) = \max(0, x)$

$$\text{ReLU}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x < 0 \\ \text{undefined} & \text{if } x = 0 \end{cases}$$

**Sigmoid**: $\sigma(x) = \frac{1}{1 + e^{-x}}$

$$\sigma'(x) = \sigma(x)(1 - \sigma(x))$$

**Tanh**: $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$

$$\tanh'(x) = 1 - \tanh^2(x)$$

### Loss Function Gradients

**MSE**: $L = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$

$$\frac{\partial L}{\partial \hat{y}_i} = -\frac{2}{n}(y_i - \hat{y}_i)$$

**Binary Cross-Entropy**: $L = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$

$$\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}$$

## Code Examples

### Python: Computing Derivatives Symbolically

```python
import sympy as sp

# Define symbol
x = sp.symbols('x')

# Define functions
f1 = x**3 + 2*x - 5
f2 = sp.exp(x**2)
f3 = sp.log(3*x + 1)

# Compute derivatives
df1 = sp.diff(f1, x)
df2 = sp.diff(f2, x)
df3 = sp.diff(f3, x)

print("f(x) = x³ + 2x - 5")
print(f"f'(x) = {df1}\n")

print("f(x) = e^(x²)")
print(f"f'(x) = {df2}\n")

print("f(x) = ln(3x + 1)")
print(f"f'(x) = {df3}")
```

### Python: Numerical Derivatives

```python
import numpy as np

def numerical_derivative(f, x, h=1e-5):
    """Compute numerical derivative using finite difference"""
    return (f(x + h) - f(x - h)) / (2 * h)

# Define functions
def f1(x):
    return x**2

def f2(x):
    return np.exp(x)

# Compute derivatives at x = 2
x_val = 2

print(f"Numerical derivative of x² at x={x_val}: {numerical_derivative(f1, x_val):.6f}")
print(f"Exact derivative: {2*x_val:.6f}\n")

print(f"Numerical derivative of eˣ at x={x_val}: {numerical_derivative(f2, x_val):.6f}")
print(f"Exact derivative: {np.exp(x_val):.6f}")
```

### Python: Gradient Descent

```python
import numpy as np

def loss_function(w, x, y):
    """Mean squared error loss"""
    predictions = w * x
    return np.mean((y - predictions) ** 2)

def gradient(w, x, y):
    """Gradient of MSE with respect to w"""
    predictions = w * x
    return -2 * np.mean(x * (y - predictions))

# Sample data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

# Gradient descent
w = 0.0  # Initial weight
learning_rate = 0.01
n_iterations = 100

print("Gradient Descent:")
print(f"Initial weight: {w:.4f}, Loss: {loss_function(w, x, y):.4f}")

for i in range(n_iterations):
    grad = gradient(w, x, y)
    w = w - learning_rate * grad
    if i % 20 == 0:
        print(f"Iteration {i}: w = {w:.4f}, Loss = {loss_function(w, x, y):.4f}")

print(f"Final weight: {w:.4f}, Loss: {loss_function(w, x, y):.4f}")
```

### Python: Activation Functions and Their Derivatives

```python
import numpy as np

def relu(x):
    """ReLU activation"""
    return np.maximum(0, x)

def relu_derivative(x):
    """ReLU derivative"""
    return (x > 0).astype(float)

def sigmoid(x):
    """Sigmoid activation"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Sigmoid derivative: σ'(x) = σ(x)(1 - σ(x))"""
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    """Tanh activation"""
    return np.tanh(x)

def tanh_derivative(x):
    """Tanh derivative: tanh'(x) = 1 - tanh²(x)"""
    t = tanh(x)
    return 1 - t**2

# Test
x = np.array([-2, -1, 0, 1, 2])

print("ReLU:")
print(f"Values: {relu(x)}")
print(f"Derivatives: {relu_derivative(x)}\n")

print("Sigmoid:")
print(f"Values: {sigmoid(x)}")
print(f"Derivatives: {sigmoid_derivative(x)}\n")

print("Tanh:")
print(f"Values: {tanh(x)}")
print(f"Derivatives: {tanh_derivative(x)}")
```

### Python: Partial Derivatives and Gradients

```python
import numpy as np

def f(x, y):
    """Function: f(x, y) = x² + y²"""
    return x**2 + y**2

def gradient_f(x, y):
    """Gradient of f(x, y) = x² + y²"""
    df_dx = 2 * x
    df_dy = 2 * y
    return np.array([df_dx, df_dy])

# Compute gradient at point (3, 4)
x, y = 3, 4
grad = gradient_f(x, y)

print(f"Function: f(x, y) = x² + y²")
print(f"Point: ({x}, {y})")
print(f"Gradient: ∇f = [{grad[0]}, {grad[1]}]")
print(f"Function value: f({x}, {y}) = {f(x, y)}")

# Gradient descent to find minimum
point = np.array([3.0, 4.0])
learning_rate = 0.1
iterations = 10

print("\nGradient Descent:")
for i in range(iterations):
    grad = gradient_f(point[0], point[1])
    point = point - learning_rate * grad
    print(f"Iteration {i}: point = ({point[0]:.4f}, {point[1]:.4f}), f = {f(point[0], point[1]):.6f}")
```

## Summary

### Key Takeaways

1. **Limits**: Describe what value a function approaches as input approaches a certain value. Foundation for derivatives.

2. **Continuity**: A function is continuous if it has no breaks or jumps. Essential for gradient-based optimization.

3. **Derivative Definition**: $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$. Measures instantaneous rate of change.

4. **Differentiation Rules**:
   - Power rule: $\frac{d}{dx}(x^n) = nx^{n-1}$
   - Product rule: $(fg)' = f'g + fg'$
   - Quotient rule: $(\frac{f}{g})' = \frac{f'g - fg'}{g^2}$
   - Chain rule: $(f(g(x)))' = f'(g(x)) \cdot g'(x)$

5. **Chain Rule**: Critical for composite functions and backpropagation in neural networks.

6. **Partial Derivatives**: Derivatives with respect to one variable while holding others constant. Used in multivariable optimization.

7. **Gradient**: Vector of all partial derivatives. Points in direction of steepest ascent.

8. **ML Applications**:
   - Gradient descent uses gradients to optimize model parameters
   - Backpropagation uses chain rule to compute gradients through networks
   - Activation function derivatives are needed for training neural networks

9. **Higher-Order Derivatives**: Second derivatives tell us about curvature and concavity of functions.

10. **Practical Importance**: Understanding derivatives is essential for implementing and debugging ML algorithms.

### Related Topics

- **Integrals**: The inverse operation of differentiation
- **Basic Optimization**: Using derivatives to find minima and maxima
- **Multivariate Calculus**: Extending derivatives to multiple dimensions
- **Linear Algebra Fundamentals**: Working with gradients as vectors

### Practice Problems

1. Find the derivative of $f(x) = 3x^4 - 2x^2 + 5x - 1$.

2. Use the chain rule to find $\frac{d}{dx}(e^{3x^2 + 1})$.

3. Find the partial derivatives of $f(x, y) = x^2y + 3xy^2$ with respect to $x$ and $y$.

4. For the sigmoid function $\sigma(x) = \frac{1}{1 + e^{-x}}$, verify that $\sigma'(x) = \sigma(x)(1 - \sigma(x))$.

5. Implement gradient descent to minimize $f(w) = (w - 3)^2$ starting from $w = 0$ with learning rate $\alpha = 0.1$. What is $w$ after 5 iterations?

### References

- Khan Academy: Calculus - Derivatives
- 3Blue1Brown: Essence of Calculus
- "Calculus" by Michael Spivak
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
- "Neural Networks and Deep Learning" by Michael Nielsen
