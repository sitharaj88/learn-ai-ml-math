---
title: "Basic Algebra"
description: "Fundamental algebraic concepts essential for understanding ML algorithms, including equations, inequalities, and algebraic manipulation."
readingTime: "4 hours"
prerequisites: "None"
---

# Basic Algebra

## Introduction

Algebra is the foundation of mathematical reasoning in machine learning and artificial intelligence. It provides the language and tools to express relationships between variables, solve equations, and manipulate mathematical expressions. Understanding algebra is crucial for working with loss functions, optimization algorithms, and model parameters.

In this topic, we'll cover the fundamental algebraic concepts that form the building blocks for more advanced ML mathematics.

## Variables, Constants, and Expressions

### Variables and Constants

**Variables** are symbols (usually letters) that represent unknown or changing quantities. In ML, variables often represent:
- Model parameters (weights $w$, biases $b$)
- Input features ($x_1, x_2, \ldots, x_n$)
- Learning rates ($\alpha$)

**Constants** are fixed values that don't change. Examples include:
- Mathematical constants like $\pi$ or $e$
- Hyperparameters during training
- Fixed thresholds in algorithms

### Algebraic Expressions

An algebraic expression is a combination of variables, constants, and operations:

$$3x + 2y - 5$$
$$\frac{x^2 + 1}{x - 1}$$
$$\sqrt{a^2 + b^2}$$

### Order of Operations (PEMDAS)

When evaluating expressions, follow PEMDAS:

1. **P**arentheses: $(3 + 2) \times 4 = 20$
2. **E**xponents: $2^3 + 1 = 9$
3. **M**ultiplication and **D**ivision (left to right): $6 \div 2 \times 3 = 9$
4. **A**ddition and **S**ubtraction (left to right): $10 - 3 + 2 = 9$

### ML Example: Feature Expression

Consider a simple linear model prediction:

$$\hat{y} = w_1 x_1 + w_2 x_2 + b$$

Where:
- $\hat{y}$ is the predicted output (variable)
- $w_1, w_2$ are weights (variables during training)
- $x_1, x_2$ are input features (variables)
- $b$ is the bias (variable during training)

## Equations and Inequalities

### Linear Equations

A linear equation has the form:

$$ax + b = 0$$

To solve for $x$:
$$x = -\frac{b}{a}$$

**Example**: Solve $3x + 7 = 19$

$$3x = 19 - 7$$
$$3x = 12$$
$$x = 4$$

### Quadratic Equations

A quadratic equation has the form:

$$ax^2 + bx + c = 0$$

**Solving Methods**:

1. **Factoring**: $x^2 - 5x + 6 = 0$
   $$(x - 2)(x - 3) = 0$$
   $$x = 2 \text{ or } x = 3$$

2. **Quadratic Formula**:
   $$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$$

**Example**: Solve $2x^2 - 5x - 3 = 0$

$$x = \frac{5 \pm \sqrt{(-5)^2 - 4(2)(-3)}}{2(2)}$$
$$x = \frac{5 \pm \sqrt{25 + 24}}{4}$$
$$x = \frac{5 \pm 7}{4}$$
$$x = 3 \text{ or } x = -\frac{1}{2}$$

### Inequalities

Inequalities compare expressions using $<$, $>$, $\leq$, or $\geq$.

**Key Rules**:
- Adding/subtracting the same value preserves inequality
- Multiplying/dividing by a **positive** number preserves inequality
- Multiplying/dividing by a **negative** number **reverses** the inequality

**Example**: Solve $2x - 5 > 3$

$$2x > 3 + 5$$
$$2x > 8$$
$$x > 4$$

### ML Example: Loss Function Threshold

In ML, we might set a threshold for acceptable loss:

$$\text{Loss} < 0.01$$

If the loss function is $\text{MSE} = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$, we solve:

$$\frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2 < 0.01$$

## Systems of Linear Equations

### Two-Variable Systems

A system of two linear equations:

$$\begin{cases} a_1x + b_1y = c_1 \\ a_2x + b_2y = c_2 \end{cases}$$

**Solving Methods**:

1. **Substitution Method**:
   - Solve one equation for one variable
   - Substitute into the other equation

2. **Elimination Method**:
   - Multiply equations to eliminate one variable
   - Solve for the remaining variable

**Example**: Solve the system:
$$\begin{cases} 2x + y = 7 \\ x - y = 2 \end{cases}$$

Using elimination (add the equations):
$$3x = 9$$
$$x = 3$$

Substitute back: $2(3) + y = 7$
$$y = 1$$

### Matrix Form

Systems can be written in matrix form:

$$A\mathbf{x} = \mathbf{b}$$

Where:
$$A = \begin{bmatrix} a_1 & b_1 \\ a_2 & b_2 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} x \\ y \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} c_1 \\ c_2 \end{bmatrix}$$

### ML Example: Finding Optimal Weights

For simple linear regression with two features, we solve:

$$\begin{cases} \sum x_1^2 \cdot w_1 + \sum x_1 x_2 \cdot w_2 = \sum x_1 y \\ \sum x_1 x_2 \cdot w_1 + \sum x_2^2 \cdot w_2 = \sum x_2 y \end{cases}$$

This system gives us the optimal weights $w_1$ and $w_2$.

## Exponents and Logarithms

### Exponents

**Basic Rules**:

1. Product rule: $x^a \cdot x^b = x^{a+b}$
2. Quotient rule: $\frac{x^a}{x^b} = x^{a-b}$
3. Power rule: $(x^a)^b = x^{ab}$
4. Zero exponent: $x^0 = 1$ (for $x \neq 0$)
5. Negative exponent: $x^{-a} = \frac{1}{x^a}$

**Example**: Simplify $\frac{x^5 \cdot x^3}{x^2}$

$$\frac{x^{5+3}}{x^2} = \frac{x^8}{x^2} = x^{8-2} = x^6$$

### Logarithms

A logarithm answers: "To what power must we raise the base to get this number?"

$$\log_b(x) = y \iff b^y = x$$

**Common Logarithms**:
- Natural log: $\ln(x) = \log_e(x)$ where $e \approx 2.718$
- Base 10: $\log_{10}(x)$
- Base 2: $\log_2(x)$

**Logarithm Rules**:

1. Product rule: $\log_b(xy) = \log_b(x) + \log_b(y)$
2. Quotient rule: $\log_b\left(\frac{x}{y}\right) = \log_b(x) - \log_b(y)$
3. Power rule: $\log_b(x^a) = a \cdot \log_b(x)$
4. Change of base: $\log_b(x) = \frac{\log_a(x)}{\log_a(b)}$

**Example**: Simplify $\log_2(8) + \log_2(4)$

$$\log_2(8 \cdot 4) = \log_2(32) = 5$$

### ML Example: Log Loss

The binary cross-entropy loss uses logarithms:

$$\text{Loss} = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$$

This penalizes confident wrong predictions heavily.

## Polynomials and Factoring

### Polynomial Basics

A polynomial is an expression with variables and coefficients:

$$P(x) = a_nx^n + a_{n-1}x^{n-1} + \ldots + a_1x + a_0$$

**Types**:
- **Linear**: $ax + b$ (degree 1)
- **Quadratic**: $ax^2 + bx + c$ (degree 2)
- **Cubic**: $ax^3 + bx^2 + cx + d$ (degree 3)

### Factoring

Factoring breaks down polynomials into products:

1. **Common factor**: $3x + 6 = 3(x + 2)$
2. **Difference of squares**: $x^2 - 9 = (x-3)(x+3)$
3. **Perfect square trinomial**: $x^2 + 6x + 9 = (x+3)^2$
4. **General trinomial**: $x^2 + 5x + 6 = (x+2)(x+3)$

**Example**: Factor $2x^2 - 8$

$$2x^2 - 8 = 2(x^2 - 4) = 2(x-2)(x+2)$$

### ML Example: Regularization Terms

L2 regularization adds a polynomial penalty:

$$\text{Loss}_{\text{total}} = \text{Loss}_{\text{data}} + \lambda \sum_{i=1}^n w_i^2$$

The term $\sum w_i^2$ is a polynomial in the weights.

## ML/AI Applications

### Cost Functions

Cost functions are algebraic expressions measuring model error:

**Mean Squared Error (MSE)**:
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$$

**Mean Absolute Error (MAE)**:
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^n|y_i - \hat{y}_i|$$

### Feature Scaling

**Min-Max Scaling**:
$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

**Z-Score Normalization**:
$$z = \frac{x - \mu}{\sigma}$$

Where $\mu$ is the mean and $\sigma$ is the standard deviation.

### Learning Rate Schedules

**Exponential Decay**:
$$\alpha_t = \alpha_0 \cdot e^{-kt}$$

Where $\alpha_0$ is the initial learning rate and $k$ is the decay rate.

## Code Examples

### Python: Solving Equations

```python
import sympy as sp

# Define variables
x, y = sp.symbols('x y')

# Solve linear equation
eq1 = 3*x + 7 - 19
solution = sp.solve(eq1, x)
print(f"Solution to 3x + 7 = 19: x = {solution[0]}")

# Solve system of equations
eq1 = 2*x + y - 7
eq2 = x - y - 2
solutions = sp.solve([eq1, eq2], (x, y))
print(f"System solution: x = {solutions[x]}, y = {solutions[y]}")

# Solve quadratic equation
eq3 = 2*x**2 - 5*x - 3
solutions = sp.solve(eq3, x)
print(f"Quadratic solutions: {solutions}")
```

### Python: Feature Scaling

```python
import numpy as np

# Sample data
data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# Min-Max scaling
x_min = data.min()
x_max = data.max()
scaled = (data - x_min) / (x_max - x_min)
print("Min-Max scaled:", scaled)

# Z-score normalization
mu = data.mean()
sigma = data.std()
normalized = (data - mu) / sigma
print("Z-score normalized:", normalized)
```

### Python: Exponential Learning Rate Decay

```python
import math

def learning_rate_decay(alpha_0, k, t):
    """Calculate learning rate with exponential decay"""
    return alpha_0 * math.exp(-k * t)

# Initial learning rate
alpha_0 = 0.1
decay_rate = 0.1

# Learning rates over epochs
for epoch in range(10):
    lr = learning_rate_decay(alpha_0, decay_rate, epoch)
    print(f"Epoch {epoch}: learning_rate = {lr:.4f}")
```

## Summary

### Key Takeaways

1. **Variables and Expressions**: Variables represent unknown quantities, and expressions combine them with operations using PEMDAS.

2. **Equations**: Linear equations ($ax + b = 0$) and quadratic equations ($ax^2 + bx + c = 0$) are fundamental for solving problems.

3. **Inequalities**: Similar to equations but with comparison operators; remember to reverse the inequality when multiplying/dividing by negative numbers.

4. **Systems of Equations**: Multiple equations can be solved simultaneously using substitution, elimination, or matrix methods.

5. **Exponents and Logarithms**: Essential for understanding exponential growth/decay and logarithmic transformations in ML.

6. **Polynomials and Factoring**: Breaking down complex expressions helps in simplification and solving equations.

7. **ML Applications**: Algebra is everywhere in ML—from cost functions to feature scaling and learning rate schedules.

### Related Topics

- **Functions and Graphs**: Visualizing algebraic relationships
- **Derivatives**: Finding rates of change in algebraic functions
- **Linear Algebra Fundamentals**: Extending algebraic concepts to vectors and matrices
- **Basic Optimization**: Using algebraic expressions to find optimal solutions

### Practice Problems

1. Solve for $x$: $4x - 7 = 2x + 9$
2. Factor completely: $x^3 - 4x$
3. Simplify: $\frac{x^4 \cdot x^{-2}}{x^3}$
4. Solve the system: $\begin{cases} x + 2y = 8 \\ 3x - y = 7 \end{cases}$
5. Apply min-max scaling to the values $[2, 4, 6, 8, 10]$ where $x_{\min} = 0$ and $x_{\max} = 10$

### References

- Khan Academy: Algebra Basics
- 3Blue1Brown: Essence of Algebra
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
