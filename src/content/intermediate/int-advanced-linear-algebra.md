---
title: "Advanced Linear Algebra"
description: "Eigenvalues, eigenvectors, matrix decompositions, and their applications in ML algorithms."
readingTime: "7 hours"
prerequisites: "Linear Algebra Fundamentals"
---

# Advanced Linear Algebra

## Introduction

Advanced linear algebra extends the fundamentals to powerful concepts and techniques that are ubiquitous in machine learning and AI. These tools enable us to:

- Understand and analyze the structure of data
- Perform dimensionality reduction (PCA, SVD)
- Solve complex optimization problems
- Analyze neural network behavior
- Build recommendation systems
- Implement efficient algorithms

This topic covers eigenvalues, eigenvectors, matrix decompositions, and their practical applications in ML algorithms.

## Eigenvalues and Eigenvectors

### Definition

For a square matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$, a non-zero vector $\mathbf{v}$ is an **eigenvector** if:

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$

Where $\lambda$ is the corresponding **eigenvalue**.

### Geometric Interpretation

An eigenvector is a direction that doesn't change when transformed by $\mathbf{A}$—it only gets scaled by $\lambda$.

**Visualization**: Imagine a transformation matrix $\mathbf{A}$. Most vectors get rotated and stretched, but eigenvectors only get stretched (or compressed) along their original direction.

### Finding Eigenvalues and Eigenvectors

To find eigenvalues, solve the **characteristic equation**:

$$\det(\mathbf{A} - \lambda \mathbf{I}) = 0$$

**Example**: For $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$

$$\det\begin{bmatrix} 4-\lambda & 1 \\ 2 & 3-\lambda \end{bmatrix} = 0$$
$$(4-\lambda)(3-\lambda) - 2 = 0$$
$$\lambda^2 - 7\lambda + 10 = 0$$
$$(\lambda - 5)(\lambda - 2) = 0$$

Eigenvalues: $\lambda_1 = 5$, $\lambda_2 = 2$

For each eigenvalue, find eigenvectors by solving $(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf{0}$.

For $\lambda_1 = 5$:

$$\begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix}\begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

Eigenvector: $\mathbf{v}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$

For $\lambda_2 = 2$:

$$\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}\begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

Eigenvector: $\mathbf{v}_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$

### Properties

1. **Trace**: $\text{tr}(\mathbf{A}) = \sum_i \lambda_i$ (sum of eigenvalues)
2. **Determinant**: $\det(\mathbf{A}) = \prod_i \lambda_i$ (product of eigenvalues)
3. **Symmetric matrices**: Have real eigenvalues and orthogonal eigenvectors
4. **Positive definite**: All eigenvalues > 0
5. **Orthogonal matrices**: $|\lambda| = 1$ for all eigenvalues

### ML Application: Covariance Matrix

The covariance matrix $\mathbf{C}$ is symmetric and positive semidefinite:

$$\mathbf{C} = \frac{1}{n}\mathbf{X}^T\mathbf{X}$$

Its eigenvectors are the principal components (directions of maximum variance), and eigenvalues represent the variance in those directions.

## Diagonalization

### Definition

A matrix $\mathbf{A}$ is **diagonalizable** if it can be written as:

$$\mathbf{A} = \mathbf{P}\mathbf{D}\mathbf{P}^{-1}$$

Where:
- $\mathbf{D}$ is a diagonal matrix of eigenvalues
- $\mathbf{P}$ is a matrix whose columns are eigenvectors

### Conditions for Diagonalization

A matrix is diagonalizable if:
1. It has $n$ linearly independent eigenvectors
2. The geometric multiplicity equals algebraic multiplicity for each eigenvalue

**Example**: Diagonalize $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$

From previous example:
- $\lambda_1 = 5$, $\mathbf{v}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$
- $\lambda_2 = 2$, $\mathbf{v}_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$

$$\mathbf{P} = \begin{bmatrix} 1 & 1 \\ 1 & -2 \end{bmatrix}, \quad \mathbf{D} = \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix}$$

$$\mathbf{A} = \mathbf{P}\mathbf{D}\mathbf{P}^{-1} = \begin{bmatrix} 1 & 1 \\ 1 & -2 \end{bmatrix}\begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 2/3 & 1/3 \\ 1/3 & -1/3 \end{bmatrix}$$

### ML Application: Matrix Powers

Diagonalization makes computing matrix powers efficient:

$$\mathbf{A}^k = \mathbf{P}\mathbf{D}^k\mathbf{P}^{-1}$$

This is useful in Markov chains and PageRank.

## Singular Value Decomposition (SVD)

### Definition

Any matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ can be decomposed as:

$$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$$

Where:
- $\mathbf{U} \in \mathbb{R}^{m \times m}$ is orthogonal (left singular vectors)
- $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ is diagonal with non-negative singular values
- $\mathbf{V} \in \mathbb{R}^{n \times n}$ is orthogonal (right singular vectors)

### Computing SVD

1. Compute $\mathbf{A}^T\mathbf{A}$ and $\mathbf{A}\mathbf{A}^T$
2. Find eigenvectors of $\mathbf{A}^T\mathbf{A}$ (columns of $\mathbf{V}$)
3. Find eigenvectors of $\mathbf{A}\mathbf{A}^T$ (columns of $\mathbf{U}$)
4. Singular values: $\sigma_i = \sqrt{\lambda_i}$ where $\lambda_i$ are eigenvalues of $\mathbf{A}^T\mathbf{A}$

### Example

For $\mathbf{A} = \begin{bmatrix} 3 & 2 \\ 2 & 3 \\ 2 & -2 \end{bmatrix}$:

$$\mathbf{A}^T\mathbf{A} = \begin{bmatrix} 17 & 10 \\ 10 & 17 \end{bmatrix}$$

Eigenvalues: $\lambda_1 = 27$, $\lambda_2 = 7$

Singular values: $\sigma_1 = \sqrt{27} \approx 5.20$, $\sigma_2 = \sqrt{7} \approx 2.65$

$$\boldsymbol{\Sigma} = \begin{bmatrix} 5.20 & 0 \\ 0 & 2.65 \\ 0 & 0 \end{bmatrix}$$

### Truncated SVD

For dimensionality reduction, keep only top $k$ singular values:

$$\mathbf{A}_k = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^T$$

This gives the best rank-$k$ approximation to $\mathbf{A}$.

### ML Applications

1. **Principal Component Analysis (PCA)**: SVD of centered data matrix
2. **Recommendation Systems**: Matrix completion using SVD
3. **Image Compression**: Truncated SVD for low-rank approximation
4. **Latent Semantic Analysis**: SVD for document-term matrices

## QR Decomposition

### Definition

Any matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ can be decomposed as:

$$\mathbf{A} = \mathbf{Q}\mathbf{R}$$

Where:
- $\mathbf{Q} \in \mathbb{R}^{m \times n}$ has orthonormal columns ($\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$)
- $\mathbf{R} \in \mathbb{R}^{n \times n}$ is upper triangular

### Computing QR Decomposition

Using Gram-Schmidt orthogonalization:
1. Start with columns of $\mathbf{A}$
2. Orthogonalize each column
3. Normalize to get orthonormal columns of $\mathbf{Q}$
4. Compute $\mathbf{R}$ from the projections

### Example

For $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \\ 1 & 1 \end{bmatrix}$:

$$\mathbf{Q} = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{2} \\ 1/\sqrt{3} & 0 \\ 1/\sqrt{3} & -1/\sqrt{2} \end{bmatrix}, \quad \mathbf{R} = \begin{bmatrix} \sqrt{3} & 2/\sqrt{3} \\ 0 & \sqrt{2} \end{bmatrix}$$

### ML Applications

1. **Least Squares**: Solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ via $\mathbf{R}\mathbf{x} = \mathbf{Q}^T\mathbf{b}$
2. **Eigenvalue Algorithms**: QR iteration for computing eigenvalues
3. **Orthogonalization**: Creating orthonormal bases

## Cholesky Decomposition

### Definition

For a symmetric positive definite matrix $\mathbf{A}$:

$$\mathbf{A} = \mathbf{L}\mathbf{L}^T$$

Where $\mathbf{L}$ is lower triangular with positive diagonal entries.

### Computing Cholesky Decomposition

For $\mathbf{A} = \begin{bmatrix} a_{11} & a_{12} \\ a_{12} & a_{22} \end{bmatrix}$:

$$l_{11} = \sqrt{a_{11}}$$
$$l_{21} = a_{12} / l_{11}$$
$$l_{22} = \sqrt{a_{22} - l_{21}^2}$$

$$\mathbf{L} = \begin{bmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{bmatrix}$$

### Example

For $\mathbf{A} = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$:

$$l_{11} = \sqrt{4} = 2$$
$$l_{21} = 2/2 = 1$$
$$l_{22} = \sqrt{5 - 1^2} = \sqrt{4} = 2$$

$$\mathbf{L} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$$

Verify: $\mathbf{L}\mathbf{L}^T = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix} = \mathbf{A}$

### ML Applications

1. **Solving Linear Systems**: $\mathbf{A}\mathbf{x} = \mathbf{b}$ becomes $\mathbf{L}\mathbf{y} = \mathbf{b}$, then $\mathbf{L}^T\mathbf{x} = \mathbf{y}$
2. **Sampling from Multivariate Normal**: Generate samples using Cholesky factor
3. **Kalman Filters**: Efficient covariance updates

## Positive Definite and Positive Semidefinite Matrices

### Definition

A symmetric matrix $\mathbf{A}$ is:

- **Positive definite**: $\mathbf{x}^T\mathbf{A}\mathbf{x} > 0$ for all $\mathbf{x} \neq \mathbf{0}$
- **Positive semidefinite**: $\mathbf{x}^T\mathbf{A}\mathbf{x} \geq 0$ for all $\mathbf{x}$

### Equivalent Conditions

A symmetric matrix $\mathbf{A}$ is positive definite iff:
1. All eigenvalues are positive
2. All leading principal minors are positive
3. Cholesky decomposition exists

**Example**: $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$

Eigenvalues: $\lambda_1 = 3$, $\lambda_2 = 1$ (both positive) → Positive definite

### ML Applications

1. **Covariance Matrices**: Always positive semidefinite
2. **Kernel Matrices**: Must be positive semidefinite
3. **Hessian of Convex Functions**: Positive semidefinite
4. **Regularization**: Adding $\lambda\mathbf{I}$ ensures positive definiteness

## Matrix Norms

### Frobenius Norm

$$\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} |a_{ij}|^2} = \sqrt{\text{tr}(\mathbf{A}^T\mathbf{A})}$$

**Example**: $\|\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}\|_F = \sqrt{1 + 4 + 9 + 16} = \sqrt{30} \approx 5.48$

### Operator Norm (Spectral Norm)

$$\|\mathbf{A}\|_2 = \sigma_{\max}(\mathbf{A})$$

The largest singular value of $\mathbf{A}$.

### Nuclear Norm

$$\|\mathbf{A}\|_* = \sum_i \sigma_i$$

Sum of all singular values.

### ML Applications

1. **Regularization**: Nuclear norm for matrix completion
2. **Matrix Completion**: Low-rank matrix recovery
3. **Stability Analysis**: Bounding perturbation effects

## Condition Number

### Definition

The **condition number** of a matrix $\mathbf{A}$:

$$\kappa(\mathbf{A}) = \|\mathbf{A}\| \cdot \|\mathbf{A}^{-1}\| = \frac{\sigma_{\max}}{\sigma_{\min}}$$

### Interpretation

- $\kappa(\mathbf{A}) \approx 1$: Well-conditioned (stable computations)
- $\kappa(\mathbf{A}) \gg 1$: Ill-conditioned (sensitive to perturbations)

**Example**: $\mathbf{A} = \begin{bmatrix} 1 & 1000 \\ 0 & 1 \end{bmatrix}$

Singular values: $\sigma_1 \approx 1000$, $\sigma_2 \approx 1$

$\kappa(\mathbf{A}) \approx 1000$ (ill-conditioned)

### ML Applications

1. **Numerical Stability**: Understanding when algorithms might fail
2. **Gradient Descent**: Condition number affects convergence rate
3. **Preconditioning**: Transforming ill-conditioned problems

## Pseudoinverse

### Definition

The **Moore-Penrose pseudoinverse** of $\mathbf{A} \in \mathbb{R}^{m \times n}$:

$$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^T$$

Where $\boldsymbol{\Sigma}^+$ is obtained by taking reciprocal of non-zero singular values and transposing.

### Properties

1. $\mathbf{A}\mathbf{A}^+\mathbf{A} = \mathbf{A}$
2. $\mathbf{A}^+\mathbf{A}\mathbf{A}^+ = \mathbf{A}^+$
3. $(\mathbf{A}\mathbf{A}^+)^T = \mathbf{A}\mathbf{A}^+$
4. $(\mathbf{A}^+\mathbf{A})^T = \mathbf{A}^+\mathbf{A}$

### ML Application: Linear Regression

For overdetermined system $\mathbf{X}\mathbf{w} = \mathbf{y}$:

$$\mathbf{w} = \mathbf{X}^+\mathbf{y}$$

This gives the least squares solution even when $\mathbf{X}^T\mathbf{X}$ is not invertible.

## ML/AI Applications

### Principal Component Analysis (PCA)

PCA uses eigendecomposition of covariance matrix:

1. Center data: $\mathbf{X}_{centered} = \mathbf{X} - \boldsymbol{\mu}$
2. Compute covariance: $\mathbf{C} = \frac{1}{n}\mathbf{X}_{centered}^T\mathbf{X}_{centered}$
3. Find eigenvectors and eigenvalues of $\mathbf{C}$
4. Project onto top $k$ eigenvectors: $\mathbf{X}_{reduced} = \mathbf{X}_{centered}\mathbf{V}_k$

### Recommendation Systems

Matrix factorization using SVD:

$$\mathbf{R} \approx \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^T$$

Where:
- $\mathbf{R}$ is user-item rating matrix
- $\mathbf{U}_k$ represents user preferences
- $\mathbf{V}_k$ represents item characteristics

### Neural Network Weight Analysis

Eigenvalues of weight matrices reveal:
- **Exploding/vanishing gradients**: Large/small eigenvalues
- **Network capacity**: Rank of weight matrices
- **Training dynamics**: How information flows through network

### Covariance Matrices in Gaussian Processes

Covariance matrix $\mathbf{K}$ must be positive semidefinite:

$$K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$$

Where $k$ is a kernel function.

## Code Examples

### Python: Eigenvalues and Eigenvectors

```python
import numpy as np

# Define matrix
A = np.array([[4, 1], [2, 3]])

print("Eigenvalues and Eigenvectors:")
print(f"A =\n{A}")

# Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)

print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# Verify: A * v = lambda * v
for i, (lambda_val, v) in enumerate(zip(eigenvalues, eigenvectors.T)):
    Av = A @ v
    lambda_v = lambda_val * v
    print(f"\nEigenvalue {i+1}: {lambda_val:.4f}")
    print(f"Eigenvector: {v}")
    print(f"A @ v = {Av}")
    print(f"λ * v = {lambda_v}")
    print(f"Error: {np.linalg.norm(Av - lambda_v):.6f}")

# Check trace and determinant properties
trace_A = np.trace(A)
det_A = np.linalg.det(A)
sum_eigenvalues = np.sum(eigenvalues)
product_eigenvalues = np.prod(eigenvalues)

print(f"\nProperties:")
print(f"Trace(A) = {trace_A}, Sum of eigenvalues = {sum_eigenvalues:.4f}")
print(f"Det(A) = {det_A:.4f}, Product of eigenvalues = {product_eigenvalues:.4f}")
```

### Python: SVD

```python
import numpy as np

# Define matrix
A = np.array([[3, 2], [2, 3], [2, -2]])

print("Singular Value Decomposition:")
print(f"A =\n{A}")

# Compute SVD
U, Sigma, Vt = np.linalg.svd(A)

print(f"\nU (left singular vectors):\n{U}")
print(f"\nΣ (singular values): {Sigma}")
print(f"\nVᵀ (right singular vectors):\n{Vt}")

# Reconstruct matrix
Sigma_matrix = np.zeros(A.shape)
Sigma_matrix[:len(Sigma), :len(Sigma)] = np.diag(Sigma)
A_reconstructed = U @ Sigma_matrix @ Vt

print(f"\nReconstructed A:\n{A_reconstructed}")
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.6f}")

# Truncated SVD
k = 1
U_k = U[:, :k]
Sigma_k = Sigma[:k]
Vt_k = Vt[:k, :]

A_truncated = U_k @ np.diag(Sigma_k) @ Vt_k
print(f"\nTruncated SVD (k={k}):\n{A_truncated}")
print(f"Approximation error: {np.linalg.norm(A - A_truncated):.4f}")
```

### Python: PCA using SVD

```python
import numpy as np

# Sample data
X = np.array([
    [2.5, 2.4],
    [0.5, 0.7],
    [2.2, 2.9],
    [1.9, 2.2],
    [3.1, 3.0],
    [2.3, 2.7],
    [2.0, 1.6],
    [1.0, 1.1],
    [1.5, 1.6],
    [1.1, 0.9]
])

print("Principal Component Analysis:")
print(f"Original data:\n{X}")

# Center the data
mean = np.mean(X, axis=0)
X_centered = X - mean

print(f"\nMean: {mean}")
print(f"Centered data:\n{X_centered}")

# Compute SVD
U, Sigma, Vt = np.linalg.svd(X_centered)

print(f"\nSingular values: {Sigma}")
print(f"Right singular vectors (principal components):\n{Vt}")

# Project onto first k components
k = 1
W = Vt[:k, :].T  # First k principal components
X_pca = X_centered @ W

print(f"\nProjection onto first {k} component(s):\n{X_pca}")
print(f"Shape: {X_pca.shape} (reduced from {X.shape})")

# Variance explained
variance_explained = Sigma**2 / np.sum(Sigma**2)
print(f"\nVariance explained by each component: {variance_explained}")
print(f"Total variance explained (k={k}): {np.sum(variance_explained[:k]):.4f}")
```

### Python: QR Decomposition

```python
import numpy as np

# Define matrix
A = np.array([[1, 1], [1, 0], [1, 1]], dtype=float)

print("QR Decomposition:")
print(f"A =\n{A}")

# Compute QR decomposition
Q, R = np.linalg.qr(A)

print(f"\nQ (orthonormal columns):\n{Q}")
print(f"\nR (upper triangular):\n{R}")

# Verify decomposition
A_reconstructed = Q @ R
print(f"\nReconstructed A:\n{A_reconstructed}")
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.6f}")

# Verify Q is orthonormal
QtQ = Q.T @ Q
print(f"\nQᵀQ (should be identity):\n{QtQ}")

# Solve least squares problem using QR
b = np.array([1, 2, 3])
print(f"\nSolve Ax = b where b = {b}")

# QR method: Rx = Qᵀb
Qtb = Q.T @ b
x_qr = np.linalg.solve(R, Qtb)

print(f"Solution using QR: x = {x_qr}")

# Compare with normal equation
x_normal = np.linalg.inv(A.T @ A) @ A.T @ b
print(f"Solution using normal equation: x = {x_normal}")
```

### Python: Cholesky Decomposition

```python
import numpy as np

# Define positive definite matrix
A = np.array([[4, 2], [2, 5]], dtype=float)

print("Cholesky Decomposition:")
print(f"A =\n{A}")

# Compute Cholesky decomposition
L = np.linalg.cholesky(A)

print(f"\nL (lower triangular):\n{L}")

# Verify: A = L * Lᵀ
A_reconstructed = L @ L.T
print(f"\nReconstructed A = L * Lᵀ:\n{A_reconstructed}")
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.6f}")

# Solve linear system Ax = b using Cholesky
b = np.array([6, 7])
print(f"\nSolve Ax = b where b = {b}")

# Forward substitution: Ly = b
y = np.linalg.solve(L, b)
print(f"Forward substitution: y = {y}")

# Backward substitution: Lᵀx = y
x = np.linalg.solve(L.T, y)
print(f"Backward substitution: x = {x}")

# Verify solution
Ax = A @ x
print(f"Verify: Ax = {Ax} (should equal b = {b})")
```

### Python: Matrix Norms and Condition Number

```python
import numpy as np

# Define matrices
A = np.array([[1, 1000], [0, 1]], dtype=float)
B = np.array([[2, 1], [1, 2]], dtype=float)

print("Matrix Norms and Condition Numbers:")
print(f"A =\n{A}")
print(f"B =\n{B}")

# Frobenius norm
frobenius_A = np.linalg.norm(A, 'fro')
frobenius_B = np.linalg.norm(B, 'fro')
print(f"\nFrobenius norm:")
print(f"||A||_F = {frobenius_A:.4f}")
print(f"||B||_F = {frobenius_B:.4f}")

# Spectral norm (operator norm)
spectral_A = np.linalg.norm(A, 2)
spectral_B = np.linalg.norm(B, 2)
print(f"\nSpectral norm:")
print(f"||A||_2 = {spectral_A:.4f}")
print(f"||B||_2 = {spectral_B:.4f}")

# Condition number
cond_A = np.linalg.cond(A)
cond_B = np.linalg.cond(B)
print(f"\nCondition number:")
print(f"κ(A) = {cond_A:.4f}")
print(f"κ(B) = {cond_B:.4f}")

if cond_A < 100:
    print("A is well-conditioned")
else:
    print("A is ill-conditioned")

if cond_B < 100:
    print("B is well-conditioned")
else:
    print("B is ill-conditioned")

# Demonstrate sensitivity for ill-conditioned matrix
b = np.array([1, 1])
x = np.linalg.solve(A, b)
b_perturbed = b + np.array([0.001, 0])
x_perturbed = np.linalg.solve(A, b_perturbed)

print(f"\nSensitivity demonstration for A:")
print(f"Original b: {b}, Solution x: {x}")
print(f"Perturbed b: {b_perturbed}, Solution x: {x_perturbed}")
print(f"Relative change in b: {np.linalg.norm(b_perturbed - b) / np.linalg.norm(b):.6f}")
print(f"Relative change in x: {np.linalg.norm(x_perturbed - x) / np.linalg.norm(x):.6f}")
```

### Python: Pseudoinverse for Linear Regression

```python
import numpy as np

# Sample data
X = np.array([
    [1, 1],
    [1, 2],
    [1, 3],
    [1, 4],
    [1, 5]
])
y = np.array([2.1, 3.9, 6.2, 7.9, 10.1])

print("Linear Regression using Pseudoinverse:")
print(f"Design matrix X:\n{X}")
print(f"Target y: {y}")

# Method 1: Normal equation
try:
    w_normal = np.linalg.inv(X.T @ X) @ X.T @ y
    print(f"\nMethod 1 - Normal equation:")
    print(f"w = {w_normal}")
except np.linalg.LinAlgError:
    print("\nMethod 1 - Normal equation failed (singular matrix)")

# Method 2: Pseudoinverse
w_pinv = np.linalg.pinv(X) @ y
print(f"\nMethod 2 - Pseudoinverse:")
print(f"w = {w_pinv}")

# Method 3: SVD-based pseudoinverse
U, Sigma, Vt = np.linalg.svd(X, full_matrices=False)
Sigma_pinv = np.diag(1 / Sigma)
w_svd = Vt.T @ Sigma_pinv @ U.T @ y
print(f"\nMethod 3 - SVD-based pseudoinverse:")
print(f"w = {w_svd}")

# Make predictions
y_pred = X @ w_pinv
print(f"\nPredictions: {y_pred}")
print(f"Actual: {y}")

# Calculate MSE
mse = np.mean((y - y_pred) ** 2)
print(f"Mean Squared Error: {mse:.6f}")
```

### Python: Recommendation System using SVD

```python
import numpy as np

# User-item rating matrix (5 users, 4 items)
# 0 indicates missing rating
R = np.array([
    [5, 3, 0, 1],
    [4, 0, 0, 1],
    [1, 1, 0, 5],
    [1, 0, 0, 4],
    [0, 1, 5, 4]
])

print("Recommendation System using SVD:")
print(f"Original rating matrix R:\n{R}")

# Replace zeros with mean for SVD computation
R_filled = R.copy()
mean_rating = np.mean(R[R > 0])
R_filled[R == 0] = mean_rating

print(f"\nFilled matrix (zeros replaced with mean {mean_rating:.2f}):\n{R_filled}")

# Compute SVD
k = 2  # Number of latent factors
U, Sigma, Vt = np.linalg.svd(R_filled)

# Truncate to k components
U_k = U[:, :k]
Sigma_k = Sigma[:k]
Vt_k = Vt[:k, :]

# Reconstruct
R_pred = U_k @ np.diag(Sigma_k) @ Vt_k

print(f"\nPredicted ratings (k={k}):\n{R_pred}")

# Round predictions
R_pred_rounded = np.round(R_pred, 1)
print(f"\nRounded predictions:\n{R_pred_rounded}")

# Show recommendations for users (highest predicted unrated items)
print("\nTop recommendations for each user:")
for user_idx in range(R.shape[0]):
    unrated_items = np.where(R[user_idx] == 0)[0]
    if len(unrated_items) > 0:
        predictions = R_pred[user_idx, unrated_items]
        top_item = unrated_items[np.argmax(predictions)]
        print(f"User {user_idx}: Item {top_item} (predicted rating: {R_pred[user_idx, top_item]:.2f})")
```

## Summary

### Key Takeaways

1. **Eigenvalues and Eigenvectors**: Fundamental for understanding matrix structure. $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$.

2. **Diagonalization**: $\mathbf{A} = \mathbf{P}\mathbf{D}\mathbf{P}^{-1}$. Simplifies matrix operations and powers.

3. **SVD**: $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$. Universal decomposition for any matrix. Foundation of PCA and recommendation systems.

4. **QR Decomposition**: $\mathbf{A} = \mathbf{Q}\mathbf{R}$. Used for least squares and eigenvalue algorithms.

5. **Cholesky Decomposition**: $\mathbf{A} = \mathbf{L}\mathbf{L}^T$ for positive definite matrices. Efficient for solving linear systems.

6. **Positive Definite Matrices**: All eigenvalues positive. Important for covariance matrices and convex optimization.

7. **Matrix Norms**: Measure matrix size. Frobenius, spectral, and nuclear norms have different applications.

8. **Condition Number**: $\kappa(\mathbf{A}) = \sigma_{\max}/\sigma_{\min}$. Measures numerical stability.

9. **Pseudoinverse**: $\mathbf{A}^+$ generalizes inverse to non-square matrices. Used in linear regression.

10. **ML Applications**:
    - PCA uses eigendecomposition of covariance matrix
    - SVD powers recommendation systems and dimensionality reduction
    - Matrix decompositions enable efficient algorithms
    - Understanding matrix structure helps analyze neural networks

### Related Topics

- **Linear Algebra Fundamentals**: Foundation for advanced concepts
- **Multivariate Calculus**: Gradients and Hessians relate to eigenvalues
- **Manifold Learning**: Advanced dimensionality reduction techniques
- **Graph Theory**: Spectral graph theory uses eigendecomposition

### Practice Problems

1. Find eigenvalues and eigenvectors of $\mathbf{A} = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$.

2. Compute the SVD of $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 0 & 0 \end{bmatrix}$.

3. Perform QR decomposition on $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}$.

4. Find the Cholesky decomposition of $\mathbf{A} = \begin{bmatrix} 9 & 3 \\ 3 & 5 \end{bmatrix}$.

5. Compute the condition number of $\mathbf{A} = \begin{bmatrix} 1 & 10^6 \\ 0 & 1 \end{bmatrix}$ and explain its implications.

6. Implement PCA on a dataset of your choice using SVD.

### References

- "Linear Algebra and Its Applications" by Gilbert Strang
- "Matrix Analysis" by Roger A. Horn and Charles R. Johnson
- "Numerical Linear Algebra" by Lloyd N. Trefethen and David Bau
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- 3Blue1Brown: Essence of Linear Algebra
