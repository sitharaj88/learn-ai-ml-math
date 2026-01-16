---
title: "Linear Algebra Fundamentals"
description: "Vectors, matrices, and operations essential for representing and manipulating data in ML."
readingTime: "5 hours"
prerequisites: "Basic Algebra"
---

# Linear Algebra Fundamentals

## Introduction

Linear algebra is the mathematics of vectors, matrices, and linear transformations. It is absolutely fundamental to machine learning and artificial intelligence, providing the language and tools to:

- Represent datasets as matrices
- Perform efficient computations on large datasets
- Understand neural network operations
- Solve systems of linear equations
- Compute similarities and distances between data points
- Apply dimensionality reduction techniques

Almost every ML algorithm—from linear regression to deep neural networks—relies heavily on linear algebra. Understanding these fundamentals is essential for implementing, optimizing, and debugging ML models.

## Vectors

### Definition and Notation

A **vector** is an ordered list of numbers. We can think of it as:
- A point in space
- An arrow from the origin to that point
- A list of features for a single data point

**Notation**:
- Bold lowercase letters: $\mathbf{v}$, $\mathbf{x}$, $\mathbf{w}$
- Column vectors (default): $\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix}$
- Row vectors: $\mathbf{v}^T = [v_1, v_2, \ldots, v_n]$

**Example**: A 3-dimensional vector

$$\mathbf{v} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}$$

### Vector Operations

#### Vector Addition

$$\mathbf{v} + \mathbf{w} = \begin{bmatrix} v_1 + w_1 \\ v_2 + w_2 \\ \vdots \\ v_n + w_n \end{bmatrix}$$

**Example**:

$$\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} + \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix} = \begin{bmatrix} 5 \\ 7 \\ 9 \end{bmatrix}$$

**Geometric Interpretation**: Head-to-tail addition of arrows.

#### Scalar Multiplication

$$c \cdot \mathbf{v} = \begin{bmatrix} c \cdot v_1 \\ c \cdot v_2 \\ \vdots \\ c \cdot v_n \end{bmatrix}$$

**Example**:

$$2 \cdot \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \\ 6 \end{bmatrix}$$

**Geometric Interpretation**: Stretches or shrinks the vector; if $c < 0$, also reverses direction.

#### Vector Subtraction

$$\mathbf{v} - \mathbf{w} = \mathbf{v} + (-1) \cdot \mathbf{w}$$

**Geometric Interpretation**: Arrow from tip of $\mathbf{w}$ to tip of $\mathbf{v}$.

### Dot Product

The **dot product** (or scalar product) of two vectors:

$$\mathbf{v} \cdot \mathbf{w} = \sum_{i=1}^n v_i w_i = v_1 w_1 + v_2 w_2 + \ldots + v_n w_n$$

**Example**:

$$\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} \cdot \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix} = 1 \cdot 4 + 2 \cdot 5 + 3 \cdot 6 = 4 + 10 + 18 = 32$$

**Geometric Interpretation**:

$$\mathbf{v} \cdot \mathbf{w} = \|\mathbf{v}\| \|\mathbf{w}\| \cos(\theta)$$

Where $\theta$ is the angle between vectors.

**Properties**:
- $\mathbf{v} \cdot \mathbf{w} = 0$ if vectors are orthogonal (perpendicular)
- $\mathbf{v} \cdot \mathbf{w} > 0$ if angle $< 90°$
- $\mathbf{v} \cdot \mathbf{w} < 0$ if angle $> 90°$

### Vector Norms

**Norms** measure the "length" or "magnitude" of a vector.

#### L2 Norm (Euclidean Norm)

$$\|\mathbf{v}\|_2 = \sqrt{\sum_{i=1}^n v_i^2} = \sqrt{v_1^2 + v_2^2 + \ldots + v_n^2}$$

**Example**:

$$\left\| \begin{bmatrix} 3 \\ 4 \end{bmatrix} \right\|_2 = \sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5$$

This is the standard Euclidean distance.

#### L1 Norm (Manhattan Norm)

$$\|\mathbf{v}\|_1 = \sum_{i=1}^n |v_i| = |v_1| + |v_2| + \ldots + |v_n|$$

**Example**:

$$\left\| \begin{bmatrix} 3 \\ -4 \end{bmatrix} \right\|_1 = |3| + |-4| = 3 + 4 = 7$$

Used in Lasso regularization (L1 regularization).

#### L∞ Norm (Maximum Norm)

$$\|\mathbf{v}\|_\infty = \max_i |v_i|$$

**Example**:

$$\left\| \begin{bmatrix} 3 \\ -4 \\ 2 \end{bmatrix} \right\|_\infty = \max(|3|, |-4|, |2|) = 4$$

### ML Example: Feature Vectors

In ML, each data point is represented as a feature vector:

$$\mathbf{x} = \begin{bmatrix} \text{age} \\ \text{income} \\ \text{education\_years} \\ \text{experience} \end{bmatrix} = \begin{bmatrix} 35 \\ 75000 \\ 16 \\ 10 \end{bmatrix}$$

A dataset with $n$ samples and $d$ features is an $n \times d$ matrix.

## Matrices

### Definition and Notation

A **matrix** is a rectangular array of numbers.

**Notation**:
- Bold uppercase letters: $\mathbf{A}$, $\mathbf{X}$, $\mathbf{W}$
- Dimensions: $m \times n$ (rows $\times$ columns)
- Elements: $A_{ij}$ is element in row $i$, column $j$

**Example**: A $2 \times 3$ matrix

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$$

### Matrix Operations

#### Matrix Addition

$$\mathbf{A} + \mathbf{B} = \begin{bmatrix} A_{11} + B_{11} & A_{12} + B_{12} \\ A_{21} + B_{21} & A_{22} + B_{22} \end{bmatrix}$$

**Requirement**: Matrices must have the same dimensions.

**Example**:

$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} + \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 10 & 12 \end{bmatrix}$$

#### Scalar Multiplication

$$c \cdot \mathbf{A} = \begin{bmatrix} c \cdot A_{11} & c \cdot A_{12} \\ c \cdot A_{21} & c \cdot A_{22} \end{bmatrix}$$

**Example**:

$$2 \cdot \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = \begin{bmatrix} 2 & 4 \\ 6 & 8 \end{bmatrix}$$

#### Matrix Multiplication

For $\mathbf{A}$ ($m \times n$) and $\mathbf{B}$ ($n \times p$):

$$\mathbf{C} = \mathbf{A} \mathbf{B}$$

Where $C_{ij} = \sum_{k=1}^n A_{ik} B_{kj}$

**Requirement**: Number of columns in $\mathbf{A}$ must equal number of rows in $\mathbf{B}$.

**Result**: $\mathbf{C}$ has dimensions $m \times p$.

**Example**:

$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 1\cdot5 + 2\cdot7 & 1\cdot6 + 2\cdot8 \\ 3\cdot5 + 4\cdot7 & 3\cdot6 + 4\cdot8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$$

**Properties**:
- **Not commutative**: $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ in general
- **Associative**: $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$
- **Distributive**: $\mathbf{A}(\mathbf{B} + \mathbf{C}) = \mathbf{A}\mathbf{B} + \mathbf{A}\mathbf{C}$

### Matrix Transpose

The **transpose** of a matrix $\mathbf{A}$, denoted $\mathbf{A}^T$, swaps rows and columns:

$$(\mathbf{A}^T)_{ij} = A_{ji}$$

**Example**:

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}, \quad \mathbf{A}^T = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$$

**Properties**:
- $(\mathbf{A}^T)^T = \mathbf{A}$
- $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$

### Identity Matrix

The **identity matrix** $\mathbf{I}$ has 1s on the diagonal and 0s elsewhere:

$$\mathbf{I} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

**Property**: $\mathbf{A}\mathbf{I} = \mathbf{I}\mathbf{A} = \mathbf{A}$

### Matrix Inverse

The **inverse** of a square matrix $\mathbf{A}$, denoted $\mathbf{A}^{-1}$, satisfies:

$$\mathbf{A}\mathbf{A}^{-1} = \mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$$

**Requirements**:
- Matrix must be square ($n \times n$)
- Matrix must be invertible (non-singular, determinant $\neq 0$)

**Example** (2×2):

If $\mathbf{A} = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$, then:

$$\mathbf{A}^{-1} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$$

**Properties**:
- $(\mathbf{A}^{-1})^{-1} = \mathbf{A}$
- $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$

### ML Example: Dataset Representation

A dataset with $n$ samples and $d$ features:

$$\mathbf{X} = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d} \\ x_{21} & x_{22} & \cdots & x_{2d} \\ \vdots & \vdots & \ddots & \vdots \\ x_{n1} & x_{n2} & \cdots & x_{nd} \end{bmatrix}$$

Each row is a sample, each column is a feature.

## Systems of Linear Equations

### Matrix Form

A system of linear equations can be written as:

$$\mathbf{A}\mathbf{x} = \mathbf{b}$$

Where:
- $\mathbf{A}$ is the coefficient matrix
- $\mathbf{x}$ is the vector of unknowns
- $\mathbf{b}$ is the constant vector

**Example**:

$$\begin{cases} 2x + y = 5 \\ x - y = 1 \end{cases}$$

In matrix form:

$$\begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 5 \\ 1 \end{bmatrix}$$

### Solving Systems

#### Using Matrix Inverse (if $\mathbf{A}$ is invertible):

$$\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$$

**Example**:

$$\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix}, \quad \mathbf{A}^{-1} = \frac{1}{-3} \begin{bmatrix} -1 & -1 \\ -1 & 2 \end{bmatrix} = \begin{bmatrix} 1/3 & 1/3 \\ 1/3 & -2/3 \end{bmatrix}$$

$$\mathbf{x} = \begin{bmatrix} 1/3 & 1/3 \\ 1/3 & -2/3 \end{bmatrix} \begin{bmatrix} 5 \\ 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$$

Solution: $x = 2$, $y = 1$.

#### Gaussian Elimination

Systematically eliminate variables to solve the system.

### ML Example: Linear Regression

For simple linear regression $\hat{y} = wx + b$, we can solve for optimal $w$ and $b$ using linear algebra.

With data $(x_1, y_1), (x_2, y_2), \ldots, (x_n, y_n)$:

$$\mathbf{X} = \begin{bmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \\ 1 & x_n \end{bmatrix}, \quad \mathbf{y} = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}$$

Optimal solution:

$$\boldsymbol{\beta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

Where $\boldsymbol{\beta} = \begin{bmatrix} b \\ w \end{bmatrix}$.

## Vector Spaces and Linear Transformations

### Vector Spaces

A **vector space** is a set of vectors that is closed under addition and scalar multiplication.

**Examples**:
- $\mathbb{R}^2$: All 2D vectors
- $\mathbb{R}^3$: All 3D vectors
- $\mathbb{R}^n$: All n-dimensional vectors

### Linear Independence

Vectors $\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k$ are **linearly independent** if:

$$c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \ldots + c_k\mathbf{v}_k = \mathbf{0}$$

implies $c_1 = c_2 = \ldots = c_k = 0$.

**Intuition**: No vector can be expressed as a linear combination of the others.

**Example**: $\begin{bmatrix} 1 \\ 0 \end{bmatrix}$ and $\begin{bmatrix} 0 \\ 1 \end{bmatrix}$ are linearly independent.

### Basis

A **basis** for a vector space is a set of linearly independent vectors that span the space.

**Standard basis for $\mathbb{R}^3$**:

$$\mathbf{e}_1 = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}, \quad \mathbf{e}_2 = \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix}, \quad \mathbf{e}_3 = \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix}$$

Any vector in $\mathbb{R}^3$ can be written as $a\mathbf{e}_1 + b\mathbf{e}_2 + c\mathbf{e}_3$.

### Linear Transformations

A **linear transformation** $T$ satisfies:

1. $T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v})$
2. $T(c\mathbf{v}) = c T(\mathbf{v})$

**Matrix Representation**: Every linear transformation can be represented by a matrix.

**Example**: Rotation by angle $\theta$ in 2D:

$$\mathbf{R} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$$

## ML/AI Applications

### Data Representation

**Dataset as Matrix**:

$$\mathbf{X} \in \mathbb{R}^{n \times d}$$

Where:
- $n$ is the number of samples
- $d$ is the number of features

**Labels as Vector**:

$$\mathbf{y} \in \mathbb{R}^n$$

### Linear Regression Prediction

$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$$

Where:
- $\mathbf{X}$ is the feature matrix
- $\mathbf{w}$ is the weight vector
- $\hat{\mathbf{y}}$ is the prediction vector

### Neural Network Layer

A single layer in a neural network:

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$$
$$\mathbf{a} = \sigma(\mathbf{z})$$

Where:
- $\mathbf{W}$ is the weight matrix
- $\mathbf{x}$ is the input vector
- $\mathbf{b}$ is the bias vector
- $\sigma$ is the activation function
- $\mathbf{a}$ is the output (activation)

### Similarity Measures

**Cosine Similarity**:

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$$

Measures the angle between vectors, ignoring magnitude.

**Euclidean Distance**:

$$d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_2$$

Measures the straight-line distance between points.

### Principal Component Analysis (PCA) Basics

PCA finds directions of maximum variance in data:

1. Center the data: $\mathbf{X}_{centered} = \mathbf{X} - \boldsymbol{\mu}$
2. Compute covariance matrix: $\mathbf{C} = \frac{1}{n}\mathbf{X}_{centered}^T\mathbf{X}_{centered}$
3. Find eigenvectors and eigenvalues of $\mathbf{C}$
4. Project data onto top eigenvectors

## Code Examples

### Python: Vector Operations

```python
import numpy as np

# Create vectors
v = np.array([1, 2, 3])
w = np.array([4, 5, 6])

print("Vectors:")
print(f"v = {v}")
print(f"w = {w}")

# Vector addition
v_plus_w = v + w
print(f"\nv + w = {v_plus_w}")

# Scalar multiplication
scalar = 2
v_scaled = scalar * v
print(f"\n{scalar} * v = {v_scaled}")

# Dot product
dot_product = np.dot(v, w)
print(f"\nv · w = {dot_product}")

# L2 norm
l2_norm = np.linalg.norm(v, 2)
print(f"\n||v||₂ = {l2_norm:.4f}")

# L1 norm
l1_norm = np.linalg.norm(v, 1)
print(f"||v||₁ = {l1_norm:.4f}")

# L∞ norm
linf_norm = np.linalg.norm(v, np.inf)
print(f"||v||∞ = {linf_norm:.4f}")

# Cosine similarity
cosine_sim = dot_product / (np.linalg.norm(v) * np.linalg.norm(w))
print(f"\nCosine similarity(v, w) = {cosine_sim:.4f}")

# Euclidean distance
euclidean_dist = np.linalg.norm(v - w)
print(f"Euclidean distance(v, w) = {euclidean_dist:.4f}")
```

### Python: Matrix Operations

```python
import numpy as np

# Create matrices
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("Matrices:")
print(f"A =\n{A}")
print(f"B =\n{B}")

# Matrix addition
A_plus_B = A + B
print(f"\nA + B =\n{A_plus_B}")

# Scalar multiplication
scalar = 2
A_scaled = scalar * A
print(f"\n{scalar} * A =\n{A_scaled}")

# Matrix multiplication
A_times_B = np.dot(A, B)
print(f"\nA · B =\n{A_times_B}")

# Element-wise multiplication (Hadamard product)
A_element_B = A * B
print(f"\nA ⊙ B (element-wise) =\n{A_element_B}")

# Transpose
A_T = A.T
print(f"\nAᵀ =\n{A_T}")

# Identity matrix
I = np.eye(3)
print(f"\nI₃ =\n{I}")

# Matrix inverse (if invertible)
A_inv = np.linalg.inv(A)
print(f"\nA⁻¹ =\n{A_inv}")

# Verify A * A⁻¹ = I
verification = np.dot(A, A_inv)
print(f"\nA · A⁻¹ =\n{verification}")
print(f"(Should be close to identity matrix)")
```

### Python: Solving Linear Systems

```python
import numpy as np

# System: 2x + y = 5, x - y = 1
A = np.array([[2, 1], [1, -1]])
b = np.array([5, 1])

print("Linear System:")
print("2x + y = 5")
print("x - y = 1")
print(f"\nMatrix form: A · x = b")
print(f"A =\n{A}")
print(f"b = {b}")

# Solve using matrix inverse
x_inv = np.linalg.inv(A) @ b
print(f"\nSolution using inverse: x = {x_inv}")

# Solve using numpy's solver (more efficient)
x_solver = np.linalg.solve(A, b)
print(f"Solution using solver: x = {x_solver}")

# Verify solution
verification = A @ x_solver
print(f"\nVerification: A · x = {verification}")
print(f"Should equal b = {b}")
```

### Python: Linear Regression

```python
import numpy as np

# Sample data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

# Create design matrix (add column of 1s for intercept)
X = np.column_stack([np.ones(len(x)), x])

print("Linear Regression:")
print(f"X =\n{X}")
print(f"y = {y}")

# Solve using normal equation: β = (XᵀX)⁻¹Xᵀy
X_T_X = X.T @ X
X_T_X_inv = np.linalg.inv(X_T_X)
X_T_y = X.T @ y
beta = X_T_X_inv @ X_T_y

print(f"\nOptimal parameters: β = {beta}")
print(f"Intercept (b) = {beta[0]:.4f}")
print(f"Slope (w) = {beta[1]:.4f}")

# Make predictions
y_pred = X @ beta
print(f"\nPredictions: ŷ = {y_pred}")
print(f"Actual: y = {y}")

# Calculate MSE
mse = np.mean((y - y_pred) ** 2)
print(f"\nMean Squared Error: {mse:.4f}")
```

### Python: Neural Network Layer

```python
import numpy as np

def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def relu(x):
    """ReLU activation function"""
    return np.maximum(0, x)

# Neural network parameters
input_size = 3
hidden_size = 4
output_size = 2

# Weight matrices and bias vectors
W1 = np.random.randn(hidden_size, input_size) * 0.1
b1 = np.zeros(hidden_size)
W2 = np.random.randn(output_size, hidden_size) * 0.1
b2 = np.zeros(output_size)

print("Neural Network Layer:")
print(f"Input size: {input_size}")
print(f"Hidden size: {hidden_size}")
print(f"Output size: {output_size}")
print(f"\nW1 shape: {W1.shape}")
print(f"W2 shape: {W2.shape}")

# Forward pass
x = np.array([0.5, 0.3, 0.8])

print(f"\nInput: x = {x}")

# Layer 1
z1 = W1 @ x + b1
a1 = sigmoid(z1)
print(f"\nLayer 1:")
print(f"z1 = W1 · x + b1 = {z1}")
print(f"a1 = σ(z1) = {a1}")

# Layer 2
z2 = W2 @ a1 + b2
a2 = sigmoid(z2)
print(f"\nLayer 2:")
print(f"z2 = W2 · a1 + b2 = {z2}")
print(f"a2 = σ(z2) = {a2}")

print(f"\nFinal output: {a2}")
```

### Python: Similarity and Distance

```python
import numpy as np

# Sample vectors
doc1 = np.array([1, 2, 0, 1, 0])  # Document 1 word counts
doc2 = np.array([0, 1, 1, 0, 1])  # Document 2 word counts
doc3 = np.array([2, 4, 0, 2, 0])  # Document 3 (similar to doc1)

print("Document Similarity:")
print(f"Document 1: {doc1}")
print(f"Document 2: {doc2}")
print(f"Document 3: {doc3}")

# Cosine similarity
def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot_product / (norm_a * norm_b)

sim_12 = cosine_similarity(doc1, doc2)
sim_13 = cosine_similarity(doc1, doc3)
sim_23 = cosine_similarity(doc2, doc3)

print(f"\nCosine Similarity:")
print(f"sim(doc1, doc2) = {sim_12:.4f}")
print(f"sim(doc1, doc3) = {sim_13:.4f}")
print(f"sim(doc2, doc3) = {sim_23:.4f}")

# Euclidean distance
def euclidean_distance(a, b):
    """Calculate Euclidean distance between two vectors"""
    return np.linalg.norm(a - b)

dist_12 = euclidean_distance(doc1, doc2)
dist_13 = euclidean_distance(doc1, doc3)
dist_23 = euclidean_distance(doc2, doc3)

print(f"\nEuclidean Distance:")
print(f"dist(doc1, doc2) = {dist_12:.4f}")
print(f"dist(doc1, doc3) = {dist_13:.4f}")
print(f"dist(doc2, doc3) = {dist_23:.4f}")
```

### Python: PCA Basics

```python
import numpy as np

# Sample data (3 features, 4 samples)
X = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12]
], dtype=float)

print("Principal Component Analysis (Basics):")
print(f"Original data X:\n{X}")

# Step 1: Center the data
mean = np.mean(X, axis=0)
X_centered = X - mean

print(f"\nMean: {mean}")
print(f"Centered data:\n{X_centered}")

# Step 2: Compute covariance matrix
n = X.shape[0]
cov_matrix = (X_centered.T @ X_centered) / (n - 1)

print(f"\nCovariance matrix:\n{cov_matrix}")

# Step 3: Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# Step 4: Sort by eigenvalues (descending)
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print(f"\nSorted eigenvalues: {eigenvalues}")
print(f"Sorted eigenvectors:\n{eigenvectors}")

# Step 5: Project onto top k components
k = 2
W = eigenvectors[:, :k]
X_pca = X_centered @ W

print(f"\nProjection onto top {k} components:\n{X_pca}")
print(f"Shape: {X_pca.shape} (reduced from {X.shape})")
```

## Summary

### Key Takeaways

1. **Vectors**: Ordered lists of numbers representing points or features. Support addition, scalar multiplication, and dot products.

2. **Vector Operations**: Addition, scalar multiplication, and dot product are fundamental operations for manipulating data.

3. **Vector Norms**: L1, L2, and L∞ norms measure vector length. Used in regularization and distance calculations.

4. **Dot Product**: Measures similarity and projection. Geometric interpretation involves angle between vectors.

5. **Matrices**: Rectangular arrays of numbers. Support addition, scalar multiplication, and matrix multiplication.

6. **Matrix Multiplication**: Not commutative but associative and distributive. Fundamental to neural network computations.

7. **Matrix Transpose**: Swaps rows and columns. $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$.

8. **Matrix Inverse**: $\mathbf{A}^{-1}$ satisfies $\mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$. Used to solve linear systems.

9. **Systems of Linear Equations**: Can be solved as $\mathbf{A}\mathbf{x} = \mathbf{b}$ using matrix inverse or other methods.

10. **ML Applications**:
    - Data representation as matrices
    - Linear regression: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$
    - Neural network layers: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$
    - Similarity measures: dot product and cosine similarity
    - Dimensionality reduction: PCA

### Related Topics

- **Advanced Linear Algebra**: Eigenvalues, eigenvectors, and matrix decompositions
- **Basic Optimization**: Using linear algebra for optimization problems
- **Multivariate Calculus**: Gradients and Hessians for optimization
- **Derivatives**: Understanding how changes in parameters affect outputs

### Practice Problems

1. Given $\mathbf{v} = [1, 2, 3]$ and $\mathbf{w} = [4, 5, 6]$, calculate $\mathbf{v} + \mathbf{w}$, $\mathbf{v} \cdot \mathbf{w}$, and $\|\mathbf{v}\|_2$.

2. Multiply $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$.

3. Solve the system: $\begin{cases} x + 2y = 5 \\ 3x - y = 5 \end{cases}$

4. Find the inverse of $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$.

5. Implement a simple linear regression using the normal equation $\boldsymbol{\beta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$.

### References

- Khan Academy: Linear Algebra
- 3Blue1Brown: Essence of Linear Algebra
- "Introduction to Linear Algebra" by Gilbert Strang
- "Linear Algebra and Its Applications" by David C. Lay
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
