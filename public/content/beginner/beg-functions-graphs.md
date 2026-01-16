---
title: "Functions and Graphs"
description: "Understanding functions as mappings between inputs and outputs, with emphasis on visualization and interpretation."
readingTime: "4 hours"
prerequisites: "Basic Algebra"
---

# Functions and Graphs

## Introduction

Functions are the fundamental building blocks of mathematical modeling in machine learning and artificial intelligence. They describe relationships between inputs and outputs, allowing us to model complex phenomena, make predictions, and understand how changes in one quantity affect another.

In ML, functions are everywhere—from activation functions in neural networks to loss functions that measure model performance. Understanding how functions behave and how to visualize them is essential for designing and interpreting ML models.

## Definition and Types of Functions

### What is a Function?

A **function** is a rule that assigns exactly one output to each input. We write:

$$y = f(x)$$

Where:
- $x$ is the input (independent variable)
- $y$ is the output (dependent variable)
- $f$ is the function name

**Key Property**: For every valid input $x$, there is exactly one output $y$.

### Function Notation

- **Function evaluation**: $f(2)$ means "evaluate the function at $x = 2$"
- **Function definition**: $f(x) = 3x + 1$ defines the rule
- **Composition**: $(f \circ g)(x) = f(g(x))$

**Example**: Given $f(x) = 2x + 3$, find $f(5)$:

$$f(5) = 2(5) + 3 = 10 + 3 = 13$$

### Types of Functions

1. **One-to-one functions**: Each output comes from exactly one input
2. **Many-to-one functions**: Multiple inputs can produce the same output
3. **Onto functions**: Every possible output value is achieved
4. **Bijective functions**: Both one-to-one and onto

## Domain and Range

### Domain

The **domain** of a function is the set of all valid input values.

**Examples**:
- $f(x) = x^2$: Domain is all real numbers $\mathbb{R}$
- $f(x) = \sqrt{x}$: Domain is $x \geq 0$ (non-negative)
- $f(x) = \frac{1}{x}$: Domain is $x \neq 0$ (all real except 0)

### Range

The **range** of a function is the set of all possible output values.

**Examples**:
- $f(x) = x^2$: Range is $y \geq 0$ (non-negative)
- $f(x) = \sin(x)$: Range is $[-1, 1]$
- $f(x) = e^x$: Range is $y > 0$ (positive)

### ML Example: Activation Function Domains and Ranges

**ReLU (Rectified Linear Unit)**:
$$\text{ReLU}(x) = \max(0, x)$$
- Domain: $\mathbb{R}$ (all real numbers)
- Range: $[0, \infty)$ (non-negative)

**Sigmoid**:
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$
- Domain: $\mathbb{R}$ (all real numbers)
- Range: $(0, 1)$ (between 0 and 1)

**Tanh (Hyperbolic Tangent)**:
$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$
- Domain: $\mathbb{R}$ (all real numbers)
- Range: $(-1, 1)$ (between -1 and 1)

## Linear Functions

### Definition and Equation

A linear function has the form:

$$f(x) = mx + b$$

Where:
- $m$ is the slope (rate of change)
- $b$ is the y-intercept (value when $x = 0$)

### Slope

The slope $m$ measures how steep the line is:

$$m = \frac{\Delta y}{\Delta x} = \frac{y_2 - y_1}{x_2 - x_1}$$

**Interpretation**:
- $m > 0$: Line increases (goes up from left to right)
- $m < 0$: Line decreases (goes down from left to right)
- $m = 0$: Horizontal line (constant function)
- $m$ undefined: Vertical line (not a function)

### Graph Characteristics

- **Shape**: Straight line
- **One x-intercept** (where $y = 0$)
- **One y-intercept** (where $x = 0$)
- **Continuous and smooth**

### ML Example: Linear Regression

A simple linear regression model:

$$\hat{y} = wx + b$$

Where:
- $w$ is the weight (slope)
- $b$ is the bias (y-intercept)
- $\hat{y}$ is the predicted value

This is a linear function mapping input features to predictions.

## Quadratic Functions

### Definition and Equation

A quadratic function has the form:

$$f(x) = ax^2 + bx + c$$

Where $a \neq 0$.

### Graph Characteristics

- **Shape**: Parabola (U-shaped or inverted U)
- **Vertex**: The turning point at $x = -\frac{b}{2a}$
- **Axis of symmetry**: Vertical line through the vertex
- **Direction**:
  - $a > 0$: Opens upward (minimum at vertex)
  - $a < 0$: Opens downward (maximum at vertex)
- **Y-intercept**: At $(0, c)$
- **X-intercepts**: Solutions to $ax^2 + bx + c = 0$

### Finding the Vertex

For $f(x) = ax^2 + bx + c$:

**Vertex x-coordinate**: $x_v = -\frac{b}{2a}$

**Vertex y-coordinate**: $y_v = f(x_v)$

**Example**: Find the vertex of $f(x) = x^2 - 4x + 3$

$$x_v = -\frac{-4}{2(1)} = 2$$
$$y_v = f(2) = 2^2 - 4(2) + 3 = 4 - 8 + 3 = -1$$

Vertex: $(2, -1)$

### ML Example: Quadratic Loss Functions

The Mean Squared Error (MSE) is quadratic in the predictions:

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$$

This creates a parabolic loss surface with a single global minimum at the optimal parameters.

## Exponential Functions

### Definition and Equation

An exponential function has the form:

$$f(x) = a \cdot b^x$$

Where:
- $a$ is the initial value (y-intercept)
- $b$ is the base (growth/decay factor)
- $b > 0$ and $b \neq 1$

### Natural Exponential Function

$$f(x) = e^x$$

Where $e \approx 2.71828$ is Euler's number.

### Graph Characteristics

- **Shape**: Rapid growth or decay
- **Y-intercept**: At $(0, a)$
- **No x-intercept** (never crosses x-axis)
- **Horizontal asymptote**: $y = 0$ (if $0 < b < 1$)
- **Behavior**:
  - $b > 1$: Exponential growth
  - $0 < b < 1$: Exponential decay

### ML Example: Learning Rate Decay

Exponential learning rate decay:

$$\alpha_t = \alpha_0 \cdot e^{-kt}$$

Where:
- $\alpha_0$ is the initial learning rate
- $k$ is the decay rate
- $t$ is the time/epoch

This creates a smoothly decreasing learning rate over time.

## Logarithmic Functions

### Definition and Equation

A logarithmic function is the inverse of an exponential function:

$$f(x) = \log_b(x)$$

Where $b > 0$, $b \neq 1$, and $x > 0$.

### Natural Logarithm

$$f(x) = \ln(x) = \log_e(x)$$

### Graph Characteristics

- **Shape**: Slowly increasing curve
- **Domain**: $x > 0$ (positive numbers only)
- **Range**: All real numbers $\mathbb{R}$
- **X-intercept**: At $(1, 0)$
- **Vertical asymptote**: $x = 0$ (y-axis)
- **Passes through**: $(b, 1)$

### Key Properties

- $\log_b(1) = 0$
- $\log_b(b) = 1$
- $\log_b(b^x) = x$
- $b^{\log_b(x)} = x$

### ML Example: Log Loss

Binary cross-entropy loss uses logarithms:

$$\text{Loss} = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$$

This heavily penalizes confident wrong predictions.

## Function Composition

### Definition

Function composition combines two functions:

$$(f \circ g)(x) = f(g(x))$$

This means: first apply $g$ to $x$, then apply $f$ to the result.

### Example

Given $f(x) = 2x + 1$ and $g(x) = x^2$:

$$(f \circ g)(x) = f(g(x)) = f(x^2) = 2(x^2) + 1 = 2x^2 + 1$$

$$(g \circ f)(x) = g(f(x)) = g(2x + 1) = (2x + 1)^2 = 4x^2 + 4x + 1$$

**Note**: $(f \circ g)(x) \neq (g \circ f)(x)$ in general!

### ML Example: Neural Network Layers

A neural network layer is function composition:

$$\text{output} = \sigma(W \cdot \text{input} + b)$$

Where:
- $W \cdot \text{input} + b$ is a linear transformation
- $\sigma$ is an activation function

Multiple layers create deep composition:
$$\text{output} = f_3(f_2(f_1(\text{input})))$$

## Inverse Functions

### Definition

The inverse function $f^{-1}$ "undoes" the original function $f$:

$$f^{-1}(f(x)) = x$$
$$f(f^{-1}(x)) = x$$

### Finding Inverse Functions

1. Write $y = f(x)$
2. Swap $x$ and $y$
3. Solve for $y$

**Example**: Find the inverse of $f(x) = 2x + 3$

$$y = 2x + 3$$
$$x = 2y + 3$$
$$x - 3 = 2y$$
$$y = \frac{x - 3}{2}$$

$$f^{-1}(x) = \frac{x - 3}{2}$$

### ML Example: Reversible Transformations

Some data transformations have inverses:

**Log transform**: $y = \log(x + 1)$
**Inverse**: $x = e^y - 1$

This is useful for data preprocessing when we need to reverse the transformation.

## Function Transformations

### Vertical Transformations

Given $f(x)$:

- **Vertical shift up**: $f(x) + k$
- **Vertical shift down**: $f(x) - k$
- **Vertical stretch**: $a \cdot f(x)$ where $|a| > 1$
- **Vertical compression**: $a \cdot f(x)$ where $0 < |a| < 1$
- **Vertical reflection**: $-f(x)$

### Horizontal Transformations

Given $f(x)$:

- **Horizontal shift right**: $f(x - h)$
- **Horizontal shift left**: $f(x + h)$
- **Horizontal stretch**: $f(x/a)$ where $|a| > 1$
- **Horizontal compression**: $f(x/a)$ where $0 < |a| < 1$
- **Horizontal reflection**: $f(-x)$

### ML Example: Activation Function Variants

**Leaky ReLU**: Modified ReLU with a small slope for negative inputs

$$\text{LeakyReLU}(x) = \max(\alpha x, x)$$

Where $\alpha$ is a small positive constant (e.g., 0.01).

**Swish**: Smooth activation function

$$\text{Swish}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

## Piecewise Functions

### Definition

A piecewise function has different rules for different parts of its domain.

**Example**: Absolute value function

$$|x| = \begin{cases} x & \text{if } x \geq 0 \\ -x & \text{if } x < 0 \end{cases}$$

### ML Example: ReLU

ReLU is a piecewise function:

$$\text{ReLU}(x) = \begin{cases} x & \text{if } x \geq 0 \\ 0 & \text{if } x < 0 \end{cases}$$

This simple piecewise function is the most widely used activation function in deep learning.

## ML/AI Applications

### Activation Functions

Activation functions introduce non-linearity into neural networks:

**ReLU**: $\text{ReLU}(x) = \max(0, x)$
- Simple, computationally efficient
- Helps with the vanishing gradient problem

**Sigmoid**: $\sigma(x) = \frac{1}{1 + e^{-x}}$
- Outputs in $(0, 1)$ range
- Useful for binary classification

**Tanh**: $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$
- Outputs in $(-1, 1)$ range
- Zero-centered, helps with optimization

**Softmax**: For multi-class classification

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^n e^{x_j}}$$

### Loss Functions

Loss functions measure how well a model performs:

**MSE**: $\text{MSE} = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$
- Quadratic function
- Differentiable everywhere

**MAE**: $\text{MAE} = \frac{1}{n}\sum_{i=1}^n|y_i - \hat{y}_i|$
- Piecewise linear function
- Less sensitive to outliers

### Decision Boundaries

In classification, decision boundaries are where the model's output changes:

For a binary classifier with threshold $0.5$:
$$\text{Decision boundary: } \sigma(w \cdot x + b) = 0.5$$

This simplifies to $w \cdot x + b = 0$, which is a linear boundary.

## Code Examples

### Python: Plotting Functions

```python
import numpy as np
import matplotlib.pyplot as plt

# Create x values
x = np.linspace(-5, 5, 100)

# Define functions
def linear(x):
    return 2*x + 1

def quadratic(x):
    return x**2 - 2*x + 1

def exponential(x):
    return np.exp(x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Plot functions
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].plot(x, linear(x))
axes[0, 0].set_title('Linear: f(x) = 2x + 1')
axes[0, 0].grid(True)

axes[0, 1].plot(x, quadratic(x))
axes[0, 1].set_title('Quadratic: f(x) = x² - 2x + 1')
axes[0, 1].grid(True)

axes[1, 0].plot(x, exponential(x))
axes[1, 0].set_title('Exponential: f(x) = eˣ')
axes[1, 0].grid(True)

axes[1, 1].plot(x, sigmoid(x))
axes[1, 1].set_title('Sigmoid: σ(x) = 1/(1+e⁻ˣ)')
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()
```

### Python: Activation Functions

```python
import numpy as np

def relu(x):
    """ReLU activation function"""
    return np.maximum(0, x)

def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def tanh(x):
    """Tanh activation function"""
    return np.tanh(x)

def softmax(x):
    """Softmax activation function"""
    exp_x = np.exp(x - np.max(x))  # For numerical stability
    return exp_x / np.sum(exp_x)

# Test activation functions
x = np.array([-2, -1, 0, 1, 2])

print("Input:", x)
print("ReLU:", relu(x))
print("Sigmoid:", sigmoid(x))
print("Tanh:", tanh(x))
print("Softmax:", softmax(x))
```

### Python: Function Composition

```python
def linear_transform(x, weight, bias):
    """Linear transformation: wx + b"""
    return weight * x + bias

def activation(x, func='relu'):
    """Apply activation function"""
    if func == 'relu':
        return max(0, x)
    elif func == 'sigmoid':
        return 1 / (1 + np.exp(-x))
    elif func == 'tanh':
        return np.tanh(x)

def neural_layer(x, weight, bias, activation_func='relu'):
    """Neural network layer as function composition"""
    linear_output = linear_transform(x, weight, bias)
    activated_output = activation(linear_output, activation_func)
    return activated_output

# Example: Single neuron
input_value = 2.5
weight = 0.5
bias = -0.3

output = neural_layer(input_value, weight, bias, 'sigmoid')
print(f"Input: {input_value}, Output: {output:.4f}")
```

### Python: Loss Functions

```python
import numpy as np

def mse_loss(y_true, y_pred):
    """Mean Squared Error"""
    return np.mean((y_true - y_pred) ** 2)

def mae_loss(y_true, y_pred):
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))

def binary_cross_entropy(y_true, y_pred):
    """Binary Cross-Entropy Loss"""
    # Add small epsilon to avoid log(0)
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# Example
y_true = np.array([1, 0, 1, 0, 1])
y_pred_good = np.array([0.9, 0.1, 0.8, 0.2, 0.95])
y_pred_bad = np.array([0.1, 0.9, 0.2, 0.8, 0.05])

print("Good predictions:")
print(f"MSE: {mse_loss(y_true, y_pred_good):.4f}")
print(f"MAE: {mae_loss(y_true, y_pred_good):.4f}")
print(f"Cross-Entropy: {binary_cross_entropy(y_true, y_pred_good):.4f}")

print("\nBad predictions:")
print(f"MSE: {mse_loss(y_true, y_pred_bad):.4f}")
print(f"MAE: {mae_loss(y_true, y_pred_bad):.4f}")
print(f"Cross-Entropy: {binary_cross_entropy(y_true, y_pred_bad):.4f}")
```

## Summary

### Key Takeaways

1. **Functions**: Rules that map inputs to outputs, with exactly one output per input.

2. **Domain and Range**: Domain is all valid inputs; range is all possible outputs. Understanding these is crucial for ML model design.

3. **Linear Functions**: Straight lines with constant slope. Used in linear regression and as building blocks for more complex models.

4. **Quadratic Functions**: Parabolic curves with a single vertex. Used in loss functions like MSE.

5. **Exponential Functions**: Rapid growth or decay. Used in learning rate schedules and probabilistic models.

6. **Logarithmic Functions**: Inverse of exponentials. Used in log loss and information theory.

7. **Function Composition**: Combining functions by applying one after another. This is how neural networks work.

8. **Inverse Functions**: Functions that "undo" each other. Important for reversible transformations.

9. **Transformations**: Shifting, stretching, and reflecting functions. Used to create variant activation functions.

10. **ML Applications**: Functions are everywhere in ML—from activation functions to loss functions to model architectures.

### Related Topics

- **Derivatives**: Understanding how functions change (rates of change)
- **Basic Algebra**: The foundation for working with functions
- **Linear Algebra Fundamentals**: Extending functions to multiple dimensions
- **Basic Optimization**: Finding the best function parameters

### Practice Problems

1. Given $f(x) = 3x - 2$ and $g(x) = x^2 + 1$, find $(f \circ g)(2)$ and $(g \circ f)(2)$.

2. Find the domain and range of $f(x) = \sqrt{x - 4}$.

3. Find the vertex of the parabola $f(x) = -2x^2 + 8x - 5$.

4. Find the inverse function of $f(x) = \frac{x + 1}{x - 2}$.

5. A neural network layer has weight $w = 0.3$, bias $b = -0.5$, and uses ReLU activation. What is the output for input $x = 2$?

### References

- Khan Academy: Functions
- 3Blue1Brown: Essence of Calculus
- "Deep Learning" by Goodfellow, Bengio, and Courville
- "Neural Networks and Deep Learning" by Michael Nielsen
