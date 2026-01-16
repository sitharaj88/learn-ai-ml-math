---
title: Manifold Learning
description: Comprehensive coverage of differential geometry, manifolds, tangent spaces, dimensionality reduction on manifolds, and Riemannian optimization with applications to geometric deep learning.
readingTime: 6 hours
prerequisites:
  - int-multivariate-calculus
  - int-advanced-linear-algebra
  - adv-advanced-optimization
---

# Manifold Learning

Manifold learning studies the geometry of curved spaces and provides powerful tools for understanding high-dimensional data. This topic covers differential geometry basics, manifolds and tangent spaces, dimensionality reduction on manifolds, and Riemannian optimization—essential for nonlinear dimensionality reduction, geometric deep learning, and understanding the intrinsic structure of complex data.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand differential geometry fundamentals and manifold theory
- Work with tangent spaces and differential operators on manifolds
- Apply manifold learning algorithms for nonlinear dimensionality reduction
- Perform optimization on Riemannian manifolds
- Apply geometric methods to deep learning and data analysis

## 1. Differential Geometry Basics

### 1.1 Manifolds: Definition and Examples

A **manifold** $\mathcal{M}$ of dimension $d$ is a topological space that locally resembles Euclidean space $\mathbb{R}^d$.

**Formal definition**: A $d$-dimensional manifold is a Hausdorff, second-countable topological space where each point has a neighborhood homeomorphic to an open subset of $\mathbb{R}^d$.

**Chart**: A pair $(U, \phi)$ where $U \subseteq \mathcal{M}$ is open and $\phi: U \to \mathbb{R}^d$ is a homeomorphism.

**Atlas**: A collection of charts $\{(U_\alpha, \phi_\alpha)\}$ such that $\bigcup_\alpha U_\alpha = \mathcal{M}$.

**Examples**:
- **Sphere** $S^d = \{x \in \mathbb{R}^{d+1} : \|x\| = 1\}$
- **Torus** $T^2 = S^1 \times S^1$
- **Grassmannian** $\text{Gr}(k, n)$: Set of $k$-dimensional subspaces of $\mathbb{R}^n$
- **Stiefel manifold** $\text{St}(k, n)$: Set of orthonormal $k$-frames in $\mathbb{R}^n$

### 1.2 Smooth Manifolds

A **smooth manifold** is a manifold with a smooth structure: transition maps $\phi_\beta \circ \phi_\alpha^{-1}$ are smooth ($C^\infty$).

**Smooth function**: $f: \mathcal{M} \to \mathbb{R}$ is smooth if $\phi \circ f$ is smooth for every chart $(U, \phi)$.

**Tangent vector**: Derivation at a point $p \in \mathcal{M}$, i.e., linear map $X: C^\infty(\mathcal{M}) \to \mathbb{R}$ satisfying:
1. **Linearity**: $X(af + bg) = aX(f) + bX(g)$
2. **Leibniz rule**: $X(fg) = f(p)X(g) + g(p)X(f)$

### 1.3 Tangent Space and Cotangent Space

**Tangent space** $T_p\mathcal{M}$: Vector space of all tangent vectors at $p$.

**Dimension**: $\dim T_p\mathcal{M} = \dim \mathcal{M} = d$

**Basis**: Given local coordinates $(x^1, \ldots, x^d)$, the tangent space has basis $\{\frac{\partial}{\partial x^1}, \ldots, \frac{\partial}{\partial x^d}\}$.

**Cotangent space** $T_p^*\mathcal{M}$: Dual space of $T_p\mathcal{M}$, consisting of linear functionals on tangent vectors.

**Differential** $df_p$: Linear map $T_p\mathcal{M} \to \mathbb{R}$ defined by $df_p(X) = X(f)$.

### 1.4 Vector Fields and Flows

**Vector field**: Smooth map $X: \mathcal{M} \to T\mathcal{M}$ assigning a tangent vector $X_p \in T_p\mathcal{M}$ to each point $p$.

**Integral curve**: Curve $\gamma: I \to \mathcal{M}$ such that $\gamma'(t) = X_{\gamma(t)}$.

**Flow**: Map $\Phi_t: \mathcal{M} \to \mathcal{M}$ where $\Phi_t(p)$ is the point reached by flowing along $X$ for time $t$ starting from $p$.

```python
import numpy as np

class SphereManifold:
    """
    Sphere manifold S^d = {x in R^{d+1} : ||x|| = 1}.
    """
    
    def __init__(self, d):
        """
        Initialize d-dimensional sphere (embedded in R^{d+1}).
        
        Args:
            d: Dimension of the sphere
        """
        self.d = d
        self.emb_dim = d + 1
    
    def random_point(self):
        """Generate random point on sphere."""
        x = np.random.randn(self.emb_dim)
        return x / np.linalg.norm(x)
    
    def tangent_space(self, p):
        """
        Compute basis for tangent space at point p.
        Tangent space = {v in R^{d+1} : p^T v = 0}.
        
        Args:
            p: Point on sphere
        
        Returns:
            Basis matrix for tangent space (emb_dim x d)
        """
        # Use QR decomposition to find orthonormal basis
        # for subspace orthogonal to p
        Q, _ = np.linalg.qr(np.column_stack([p, np.eye(self.emb_dim)]))
        return Q[:, 1:]
    
    def project_to_tangent(self, p, v):
        """
        Project vector v to tangent space at p.
        
        Args:
            p: Point on sphere
            v: Vector in ambient space
        
        Returns:
            Projected vector in tangent space
        """
        return v - (p @ v) * p
    
    def exponential_map(self, p, v):
        """
        Exponential map: maps tangent vector v at p to point on sphere.
        For sphere: Exp_p(v) = cos(||v||) * p + sin(||v||) * (v/||v||).
        
        Args:
            p: Point on sphere
            v: Tangent vector at p
        
        Returns:
            Point on sphere
        """
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-10:
            return p
        return np.cos(v_norm) * p + np.sin(v_norm) * (v / v_norm)
    
    def logarithmic_map(self, p, q):
        """
        Logarithmic map: inverse of exponential map.
        For sphere: Log_p(q) = (theta / sin(theta)) * (q - cos(theta) * p)
        where theta = arccos(p^T q).
        
        Args:
            p: Point on sphere
            q: Point on sphere
        
        Returns:
            Tangent vector at p
        """
        dot = np.clip(p @ q, -1, 1)
        theta = np.arccos(dot)
        
        if theta < 1e-10:
            return np.zeros_like(p)
        
        return (theta / np.sin(theta)) * (q - np.dot(dot, p))

# Example: Sphere manifold operations
sphere = SphereManifold(d=2)  # 2-sphere in R^3

print("Sphere Manifold (S^2):")

# Random points
p1 = sphere.random_point()
p2 = sphere.random_point()
print(f"\nRandom point p1: {p1}")
print(f"Random point p2: {p2}")

# Tangent space
tangent_basis = sphere.tangent_space(p1)
print(f"\nTangent space basis at p1:")
print(tangent_basis)

# Project to tangent space
v = np.random.randn(3)
v_tangent = sphere.project_to_tangent(p1, v)
print(f"\nOriginal vector: {v}")
print(f"Projected to tangent: {v_tangent}")
print(f"Orthogonality check (p1 @ v_tangent): {p1 @ v_tangent:.6f}")

# Exponential map
v_tangent = sphere.project_to_tangent(p1, np.random.randn(3))
q = sphere.exponential_map(p1, v_tangent)
print(f"\nExponential map:")
print(f"Starting point: {p1}")
print(f"Tangent vector: {v_tangent}")
print(f"Resulting point: {q}")
print(f"Norm check: {np.linalg.norm(q):.6f}")

# Logarithmic map
v_recovered = sphere.logarithmic_map(p1, q)
print(f"\nLogarithmic map (should recover tangent vector):")
print(f"Recovered vector: {v_recovered}")
print(f"Difference: {np.linalg.norm(v_tangent - v_recovered):.6f}")
```

## 2. Riemannian Manifolds

### 2.1 Riemannian Metric

A **Riemannian metric** $g$ on a manifold $\mathcal{M}$ is a smoothly varying inner product on tangent spaces:
$$
g_p: T_p\mathcal{M} \times T_p\mathcal{M} \to \mathbb{R}
$$

**Properties**:
1. **Bilinearity**: $g_p(aX + bY, Z) = a g_p(X, Z) + b g_p(Y, Z)$
2. **Symmetry**: $g_p(X, Y) = g_p(Y, X)$
3. **Positive definiteness**: $g_p(X, X) \geq 0$ with equality iff $X = 0$

**Length of curve**: For curve $\gamma: [a, b] \to \mathcal{M}$:
$$
L(\gamma) = \int_a^b \sqrt{g_{\gamma(t)}(\gamma'(t), \gamma'(t))} dt
$$

**Distance**: $d(p, q) = \inf\{L(\gamma) : \gamma \text{ connects } p \text{ and } q\}$

### 2.2 Geodesics

**Geodesic**: Curve that locally minimizes distance, satisfying the geodesic equation:
$$
\frac{d^2 x^k}{dt^2} + \sum_{i,j} \Gamma^k_{ij} \frac{dx^i}{dt} \frac{dx^j}{dt} = 0
$$
where $\Gamma^k_{ij}$ are Christoffel symbols.

**Christoffel symbols**:
$$
\Gamma^k_{ij} = \frac{1}{2} \sum_{l} g^{kl} \left(\frac{\partial g_{il}}{\partial x^j} + \frac{\partial g_{jl}}{\partial x^i} - \frac{\partial g_{ij}}{\partial x^l}\right)
$$

**Exponential map**: $\exp_p: T_p\mathcal{M} \to \mathcal{M}$ maps tangent vector $v$ to point reached by following geodesic starting at $p$ with initial velocity $v$.

### 2.3 Curvature

**Riemann curvature tensor**:
$$
R(X, Y)Z = \nabla_X \nabla_Y Z - \nabla_Y \nabla_X Z - \nabla_{[X, Y]} Z
$$

**Sectional curvature**: For linearly independent $X, Y \in T_p\mathcal{M}$:
$$
K(X, Y) = \frac{g(R(X, Y)Y, X)}{g(X, X)g(Y, Y) - g(X, Y)^2}
$$

**Ricci curvature**: Contraction of Riemann tensor:
$$
\text{Ric}(X, Y) = \text{trace}(Z \mapsto R(Z, X)Y)
$$

**Scalar curvature**: Trace of Ricci tensor.

### 2.4 Special Manifolds

**Sphere $S^d$**: Positive curvature, compact, simply connected.

**Hyperbolic space $\mathbb{H}^d$**: Constant negative curvature, non-compact.

**Grassmannian $\text{Gr}(k, n)$**: Manifold of $k$-dimensional subspaces of $\mathbb{R}^n$.

**Stiefel manifold $\text{St}(k, n)$**: Manifold of orthonormal $k$-frames in $\mathbb{R}^n$.

**Special orthogonal group $SO(n)$**: Manifold of rotation matrices.

```python
import numpy as np

class Grassmannian:
    """
    Grassmannian manifold Gr(k, n): set of k-dimensional subspaces of R^n.
    """
    
    def __init__(self, k, n):
        """
        Initialize Grassmannian.
        
        Args:
            k: Dimension of subspaces
            n: Ambient dimension
        """
        self.k = k
        self.n = n
    
    def random_point(self):
        """
        Generate random point (subspace) on Grassmannian.
        Represented as orthonormal basis matrix Q (n x k).
        """
        Q = np.random.randn(self.n, self.k)
        Q, _ = np.linalg.qr(Q)
        return Q
    
    def tangent_space(self, Q):
        """
        Compute basis for tangent space at Q.
        Tangent space = {Delta in R^{n x k} : Q^T Delta + Delta^T Q = 0}.
        
        Args:
            Q: Point on Grassmannian (n x k orthonormal matrix)
        
        Returns:
            Basis for tangent space
        """
        # Tangent space consists of matrices Delta = Q_perp * M
        # where Q_perp is orthonormal basis for orthogonal complement
        Q, _ = np.linalg.qr(Q)
        Q_perp, _ = np.linalg.qr(np.eye(self.n) - Q @ Q.T)
        
        # Any tangent vector can be written as Q_perp @ M for some M
        # Dimension of tangent space is k * (n - k)
        return Q_perp
    
    def project_to_tangent(self, Q, Delta):
        """
        Project matrix Delta to tangent space at Q.
        
        Args:
            Q: Point on Grassmannian
            Delta: Matrix in ambient space
        
        Returns:
            Projected matrix in tangent space
        """
        Q, _ = np.linalg.qr(Q)
        return (np.eye(self.n) - Q @ Q.T) @ Delta
    
    def exponential_map(self, Q, Delta):
        """
        Exponential map: Exp_Q(Delta) = Q * expm(Q^T Delta) + (I - Q Q^T) Delta
        where expm is matrix exponential.
        
        Args:
            Q: Point on Grassmannian
            Delta: Tangent vector at Q
        
        Returns:
            Point on Grassmannian
        """
        Q, _ = np.linalg.qr(Q)
        U = Q.T @ Delta
        V = Delta - Q @ U
        
        # Matrix exponential of skew-symmetric part
        U_skew = (U - U.T) / 2
        from scipy.linalg import expm
        exp_U = expm(U_skew)
        
        Y = Q @ exp_U + V
        Q_new, _ = np.linalg.qr(Y)
        
        return Q_new
    
    def distance(self, Q1, Q2):
        """
        Compute geodesic distance between two points.
        Distance = sqrt(sum(arccos(sigma_i)^2)) where sigma_i are singular values of Q1^T Q2.
        
        Args:
            Q1, Q2: Points on Grassmannian
        
        Returns:
            Geodesic distance
        """
        Q1, _ = np.linalg.qr(Q1)
        Q2, _ = np.linalg.qr(Q2)
        
        M = Q1.T @ Q2
        sigma = np.linalg.svd(M, compute_uv=False)
        sigma = np.clip(sigma, -1, 1)
        
        return np.sqrt(np.sum(np.arccos(sigma)**2))

# Example: Grassmannian manifold operations
grassmannian = Grassmannian(k=2, n=4)

print("Grassmannian Manifold Gr(2, 4):")

# Random points
Q1 = grassmannian.random_point()
Q2 = grassmannian.random_point()
print(f"\nRandom point Q1 shape: {Q1.shape}")
print(f"Random point Q2 shape: {Q2.shape}")

# Check orthonormality
print(f"\nQ1 orthonormality check:")
print(f"Q1^T @ Q1:\n{Q1.T @ Q1}")

# Tangent space
Q_perp = grassmannian.tangent_space(Q1)
print(f"\nTangent space basis shape: {Q_perp.shape}")

# Project to tangent space
Delta = np.random.randn(4, 2)
Delta_tangent = grassmannian.project_to_tangent(Q1, Delta)
print(f"\nOriginal Delta shape: {Delta.shape}")
print(f"Projected Delta shape: {Delta_tangent.shape}")

# Distance
dist = grassmannian.distance(Q1, Q2)
print(f"\nGeodesic distance between Q1 and Q2: {dist:.6f}")
```

## 3. Dimensionality Reduction on Manifolds

### 3.1 Manifold Hypothesis

**Manifold hypothesis**: Real-world high-dimensional data often lies on or near a low-dimensional manifold embedded in the ambient space.

**Implications**:
- Dimensionality reduction can recover intrinsic structure
- Linear methods (PCA) may fail for nonlinear manifolds
- Geometric methods can capture nonlinear relationships

### 3.2 Isomap

**Isomap** (Isometric Mapping) extends MDS to nonlinear manifolds using geodesic distances.

**Algorithm**:
1. Construct $k$-nearest neighbor graph
2. Compute shortest path distances (geodesic approximation)
3. Apply MDS to geodesic distance matrix

**Advantages**: Captures nonlinear structure, preserves global geometry.

**Disadvantages**: Sensitive to neighborhood size, computationally expensive.

### 3.3 Locally Linear Embedding (LLE)

**LLE** assumes local linearity: each point can be reconstructed from its neighbors.

**Algorithm**:
1. Find $k$ nearest neighbors for each point
2. Compute reconstruction weights minimizing local reconstruction error
3. Compute low-dimensional embedding preserving weights

**Optimization**:
$$
\min_Y \sum_i \|y_i - \sum_j W_{ij} y_j\|^2 \quad \text{s.t.} \quad \sum_i y_i = 0, \frac{1}{N}\sum_i y_i y_i^T = I
$$

### 3.4 Laplacian Eigenmaps

**Laplacian Eigenmaps** use graph Laplacian to preserve local neighborhood structure.

**Algorithm**:
1. Construct weighted adjacency graph
2. Compute graph Laplacian $L = D - W$
3. Solve generalized eigenvalue problem $Ly = \lambda Dy$

**Objective**: Minimize $\sum_{i,j} W_{ij} \|y_i - y_j\|^2$

### 3.5 t-SNE

**t-SNE** (t-Distributed Stochastic Neighbor Embedding) converts distances to probabilities.

**Algorithm**:
1. Compute pairwise similarities in high dimension using Gaussian kernel
2. Compute pairwise similarities in low dimension using Student-t kernel
3. Minimize KL divergence between distributions

**Cost function**:
$$
C = KL(P \| Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}
$$

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path

def isomap(X, n_components=2, n_neighbors=10):
    """
    Isomap algorithm for nonlinear dimensionality reduction.
    
    Args:
        X: Input data (n_samples, n_features)
        n_components: Number of output dimensions
        n_neighbors: Number of neighbors for graph construction
    
    Returns:
        Low-dimensional embedding
    """
    n_samples = X.shape[0]
    
    # Step 1: Construct k-nearest neighbor graph
    distances = squareform(pdist(X))
    
    # Keep only k nearest neighbors
    knn_graph = np.zeros_like(distances)
    for i in range(n_samples):
        indices = np.argsort(distances[i])[:n_neighbors+1]
        knn_graph[i, indices] = distances[i, indices]
    
    # Step 2: Compute geodesic distances (shortest paths)
    geodesic_distances = shortest_path(knn_graph, directed=False, method='D')
    
    # Step 3: Apply MDS to geodesic distance matrix
    # Double centering
    n = n_samples
    D = geodesic_distances ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D @ J
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    
    # Take top eigenvectors
    indices = np.argsort(eigenvalues)[::-1][:n_components]
    embedding = eigenvectors[:, indices] * np.sqrt(eigenvalues[indices])
    
    return embedding

def lle(X, n_components=2, n_neighbors=10):
    """
    Locally Linear Embedding algorithm.
    
    Args:
        X: Input data (n_samples, n_features)
        n_components: Number of output dimensions
        n_neighbors: Number of neighbors for reconstruction
    
    Returns:
        Low-dimensional embedding
    """
    n_samples = X.shape[0]
    
    # Step 1: Find k-nearest neighbors
    distances = squareform(pdist(X))
    neighbors = np.argsort(distances)[:, 1:n_neighbors+1]
    
    # Step 2: Compute reconstruction weights
    W = np.zeros((n_samples, n_samples))
    
    for i in range(n_samples):
        # Get neighbors
        nbrs_indices = neighbors[i]
        nbrs = X[nbrs_indices]
        
        # Center neighbors
        z = nbrs - X[i]
        
        # Compute local covariance
        C = z @ z.T
        
        # Regularize if needed
        if np.linalg.matrix_rank(C) < C.shape[0]:
            C += 1e-3 * np.trace(C) * np.eye(C.shape[0])
        
        # Solve for weights
        w = np.linalg.solve(C, np.ones(n_neighbors))
        w = w / np.sum(w)
        
        W[i, nbrs_indices] = w
    
    # Step 3: Compute embedding
    # Compute sparse matrix M = (I - W)^T (I - W)
    I = np.eye(n_samples)
    M = (I - W).T @ (I - W)
    
    # Compute bottom eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    
    # Skip smallest eigenvector (constant)
    indices = np.argsort(eigenvalues)[1:n_components+1]
    embedding = eigenvectors[:, indices]
    
    return embedding

# Generate data on Swiss roll manifold
def swiss_roll(n_samples=1000, noise=0.1):
    """
    Generate Swiss roll dataset.
    """
    t = 1.5 * np.pi * (1 + 2 * np.random.rand(n_samples))
    x = t * np.cos(t)
    y = 21 * np.random.rand(n_samples)
    z = t * np.sin(t)
    
    X = np.column_stack([x, y, z])
    X += noise * np.random.randn(*X.shape)
    
    return X, t

# Generate data
np.random.seed(42)
X, t = swiss_roll(n_samples=500, noise=0.1)

print("Manifold Learning on Swiss Roll:")
print(f"Data shape: {X.shape}")
print(f"Parameter range: [{t.min():.2f}, {t.max():.2f}]")

# Apply Isomap
embedding_isomap = isomap(X, n_components=2, n_neighbors=10)
print(f"\nIsomap embedding shape: {embedding_isomap.shape}")

# Apply LLE
embedding_lle = lle(X, n_components=2, n_neighbors=12)
print(f"LLE embedding shape: {embedding_lle.shape}")

# Visualize (conceptual - in practice, use matplotlib)
print(f"\nIsomap first component range: [{embedding_isomap[:, 0].min():.2f}, {embedding_isomap[:, 0].max():.2f}]")
print(f"Isomap second component range: [{embedding_isomap[:, 1].min():.2f}, {embedding_isomap[:, 1].max():.2f}]")
print(f"LLE first component range: [{embedding_lle[:, 0].min():.2f}, {embedding_lle[:, 0].max():.2f}]")
print(f"LLE second component range: [{embedding_lle[:, 1].min():.2f}, {embedding_lle[:, 1].max():.2f}]")
```

## 4. Riemannian Optimization

### 4.1 Optimization on Manifolds

**Riemannian optimization**: Optimize functions defined on manifolds using geometric structure.

**Problem**: $\min_{x \in \mathcal{M}} f(x)$ where $\mathcal{M}$ is a Riemannian manifold.

**Key ingredients**:
- **Riemannian gradient**: $\text{grad} f(x)$ is the tangent vector representing steepest ascent
- **Retraction**: Map $R_x: T_x\mathcal{M} \to \mathcal{M}$ approximating exponential map
- **Vector transport**: Map tangent vectors between different tangent spaces

### 4.2 Riemannian Gradient Descent

**Algorithm**:
1. Compute Riemannian gradient: $g_k = \text{grad} f(x_k)$
2. Update: $x_{k+1} = R_{x_k}(-\alpha_k g_k)$

**Convergence**: For L-smooth and μ-strongly convex functions on manifolds:
$$
f(x_k) - f(x^*) \leq \left(1 - \frac{\mu}{L}\right)^k [f(x_0) - f(x^*)]
$$

### 4.3 Riemannian Trust-Region Methods

**Trust-region subproblem**:
$$
\min_{v \in T_{x_k}\mathcal{M}} m_k(v) = f(x_k) + \langle \text{grad} f(x_k), v \rangle + \frac{1}{2}\langle \text{Hess} f(x_k)[v], v \rangle
$$
subject to $\|v\|_{x_k} \leq \Delta_k$

**Cauchy point**: Approximate solution using gradient direction.

### 4.4 Conjugate Gradient on Manifolds

**Riemannian CG**: Extends conjugate gradient to manifolds using vector transport.

**Update**:
$$
\begin{aligned}
p_k &= -\text{grad} f(x_k) + \beta_k \mathcal{T}_{x_{k-1} \to x_k}(p_{k-1}) \\
x_{k+1} &= R_{x_k}(\alpha_k p_k)
\end{aligned}
$$

where $\mathcal{T}$ is vector transport and $\beta_k$ is computed using Fletcher-Reeves or Polak-Ribière formula.

```python
import numpy as np

class RiemannianGradientDescent:
    """
    Riemannian gradient descent on manifolds.
    """
    
    def __init__(self, manifold, learning_rate=0.1, max_iter=1000, tol=1e-6):
        """
        Initialize optimizer.
        
        Args:
            manifold: Manifold object with methods:
                     - grad(x): Riemannian gradient
                     - retraction(x, v): Retraction
            learning_rate: Step size
            max_iter: Maximum iterations
            tol: Convergence tolerance
        """
        self.manifold = manifold
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
    
    def optimize(self, x0):
        """
        Run optimization.
        
        Args:
            x0: Initial point on manifold
        
        Returns:
            Optimized point and function values
        """
        x = x0.copy()
        values = []
        
        for i in range(self.max_iter):
            # Compute function value
            f_val = self.manifold.f(x)
            values.append(f_val)
            
            # Compute Riemannian gradient
            grad = self.manifold.grad(x)
            
            # Check convergence
            if np.linalg.norm(grad) < self.tol:
                break
            
            # Update using retraction
            x = self.manifold.retraction(x, -self.learning_rate * grad)
        
        return x, values

class SphereOptimization:
    """
    Optimization on sphere manifold.
    """
    
    def __init__(self, d):
        """
        Initialize sphere optimization problem.
        
        Args:
            d: Dimension of sphere (S^d in R^{d+1})
        """
        self.d = d
        self.emb_dim = d + 1
    
    def f(self, x):
        """Objective function: minimize -a^T x (maximize a^T x)."""
        a = np.random.randn(self.emb_dim)
        a = a / np.linalg.norm(a)
        return -a @ x
    
    def grad(self, x):
        """
        Riemannian gradient: grad f(x) = projection of Euclidean gradient.
        Euclidean gradient: -a
        """
        a = np.random.randn(self.emb_dim)
        a = a / np.linalg.norm(a)
        euclidean_grad = -a
        return euclidean_grad - (x @ euclidean_grad) * x
    
    def retraction(self, x, v):
        """
        Retraction: normalize x + v to stay on sphere.
        """
        y = x + v
        return y / np.linalg.norm(y)

# Example: Optimization on sphere
sphere_opt = SphereOptimization(d=2)
optimizer = RiemannianGradientDescent(
    sphere_opt,
    learning_rate=0.1,
    max_iter=1000,
    tol=1e-6
)

# Random initial point
x0 = np.random.randn(3)
x0 = x0 / np.linalg.norm(x0)

print("Riemannian Gradient Descent on Sphere:")
print(f"Initial point: {x0}")
print(f"Initial objective: {sphere_opt.f(x0):.6f}")

# Optimize
x_opt, values = optimizer.optimize(x0)

print(f"\nOptimized point: {x_opt}")
print(f"Final objective: {values[-1]:.6f}")
print(f"Iterations: {len(values)}")
print(f"Norm check: {np.linalg.norm(x_opt):.6f}")
```

## 5. ML/AI Applications

### 5.1 Geometric Deep Learning

**Geometric deep learning** extends deep learning to non-Euclidean domains (graphs, manifolds).

**Key principles**:
- **Locality**: Operations should be local on the manifold
- **Orientation invariance**: Should not depend on coordinate choices
- **Scale separation**: Multi-scale processing

**Manifold CNNs**: Replace Euclidean convolutions with manifold convolutions using geodesic neighborhoods.

### 5.2 Hyperbolic Neural Networks

**Hyperbolic space**: Constant negative curvature, suitable for hierarchical data.

**Poincaré ball model**: $\mathbb{D}^n = \{x \in \mathbb{R}^n : \|x\| < 1\}$ with metric:
$$
g_x = \lambda_x^2 I, \quad \lambda_x = \frac{2}{1 - \|x\|^2}
$$

**Operations**:
- **Möbius addition**: $x \oplus y = \frac{(1 + 2\langle x, y\rangle + \|y\|^2)x + (1 - \|x\|^2)y}{1 + 2\langle x, y\rangle + \|x\|^2\|y\|^2}$
- **Exponential map**: $\exp_x^c(v) = x \oplus \tanh\left(\frac{c\|v\|}{2}\right)\frac{v}{c\|v\|}$

### 5.3 Manifold Regularization

**Laplacian regularization**: Encourage smoothness along manifold structure.

**Objective**:
$$
\min_f \sum_i L(y_i, f(x_i)) + \lambda \sum_{i,j} W_{ij} \|f(x_i) - f(x_j)\|^2
$$

**Graph Laplacian**: $L = D - W$ where $W_{ij}$ encodes similarity between $x_i$ and $x_j$.

### 5.4 Principal Geodesic Analysis

**PGA**: Generalizes PCA to Riemannian manifolds.

**Algorithm**:
1. Compute mean on manifold (Karcher mean)
2. Compute tangent space at mean
3. Perform PCA in tangent space
4. Map back to manifold using exponential map

**Applications**: Shape analysis, medical imaging, computer vision.

```python
import numpy as np

class HyperbolicSpace:
    """
    Hyperbolic space in Poincaré ball model.
    """
    
    def __init__(self, dim, curvature=-1.0):
        """
        Initialize hyperbolic space.
        
        Args:
            dim: Dimension of hyperbolic space
            curvature: Curvature (negative for hyperbolic)
        """
        self.dim = dim
        self.c = curvature
    
    def mobius_add(self, x, y):
        """
        Möbius addition in Poincaré ball.
        """
        x2 = np.sum(x**2)
        y2 = np.sum(y**2)
        xy = np.sum(x * y)
        
        numerator = (1 + 2 * xy + y2) * x + (1 - x2) * y
        denominator = 1 + 2 * xy + x2 * y2
        
        return numerator / denominator
    
    def mobius_scalar_mul(self, r, x):
        """
        Möbius scalar multiplication.
        """
        norm_x = np.linalg.norm(x)
        if norm_x < 1e-10:
            return np.zeros_like(x)
        
        return np.tanh(r * np.arctanh(norm_x)) * x / norm_x
    
    def exponential_map(self, x, v):
        """
        Exponential map from tangent space to manifold.
        """
        norm_v = np.linalg.norm(v)
        if norm_v < 1e-10:
            return x
        
        lambda_x = 2 / (1 - np.sum(x**2))
        sqrt_c = np.sqrt(abs(self.c))
        
        return self.mobius_add(
            x,
            np.tanh(sqrt_c * norm_v / (2 * lambda_x)) * v / (sqrt_c * norm_v)
        )
    
    def logarithmic_map(self, x, y):
        """
        Logarithmic map from manifold to tangent space.
        """
        diff = self.mobius_add(-x, y)
        norm_diff = np.linalg.norm(diff)
        
        if norm_diff < 1e-10:
            return np.zeros_like(x)
        
        lambda_x = 2 / (1 - np.sum(x**2))
        sqrt_c = np.sqrt(abs(self.c))
        
        return (2 / (sqrt_c * lambda_x)) * np.arctanh(sqrt_c * norm_diff) * diff / norm_diff

# Example: Hyperbolic space operations
hyperbolic = HyperbolicSpace(dim=2, curvature=-1.0)

print("Hyperbolic Space (Poincaré Ball):")

# Random points in Poincaré ball
x = np.random.randn(2) * 0.3
y = np.random.randn(2) * 0.3

print(f"\nPoint x: {x}")
print(f"Point y: {y}")
print(f"Norm of x: {np.linalg.norm(x):.4f}")
print(f"Norm of y: {np.linalg.norm(y):.4f}")

# Möbius addition
z = hyperbolic.mobius_add(x, y)
print(f"\nMöbius addition x ⊕ y: {z}")
print(f"Norm of result: {np.linalg.norm(z):.4f}")

# Exponential map
v = np.random.randn(2) * 0.1
exp_result = hyperbolic.exponential_map(x, v)
print(f"\nExponential map Exp_x(v): {exp_result}")
print(f"Norm of result: {np.linalg.norm(exp_result):.4f}")

# Logarithmic map
log_result = hyperbolic.logarithmic_map(x, exp_result)
print(f"\nLogarithmic map Log_x(Exp_x(v)) (should recover v): {log_result}")
print(f"Difference: {np.linalg.norm(v - log_result):.6f}")
```

## 6. Summary and Key Takeaways

### Key Concepts

1. **Manifolds**: Curved spaces that locally resemble Euclidean space, providing framework for understanding intrinsic data structure.

2. **Tangent Spaces**: Vector spaces attached to each point, enabling calculus on manifolds through local linearization.

3. **Riemannian Geometry**: Equips manifolds with metric structure, defining distances, angles, and curvature.

4. **Manifold Learning**: Nonlinear dimensionality reduction algorithms that recover intrinsic structure from high-dimensional data.

5. **Riemannian Optimization**: Extends optimization to manifolds using geometric structure, essential for constrained optimization problems.

### ML/AI Applications

- **Nonlinear Dimensionality Reduction**: Isomap, LLE, t-SNE for visualizing high-dimensional data
- **Geometric Deep Learning**: Neural networks on non-Euclidean domains
- **Hyperbolic Neural Networks**: Hierarchical representation learning
- **Manifold Regularization**: Semi-supervised learning using manifold structure
- **Principal Geodesic Analysis**: Shape analysis and medical imaging

### Next Steps

- Study **Tensor Calculus** for higher-order geometric structures
- Explore **Graph Theory** for discrete geometric structures
- Learn **Differential Equations** for continuous-time dynamics on manifolds
- Investigate **Advanced Linear Algebra** for matrix manifolds

## References

1. **Lee**, "Introduction to Smooth Manifolds" - Comprehensive manifold theory
2. **do Carmo**, "Riemannian Geometry" - Riemannian geometry fundamentals
3. **Absil, Mahony, Sepulchre**, "Optimization Algorithms on Matrix Manifolds" - Riemannian optimization
4. **Bronstein et al.**, "Geometric Deep Learning" - Geometric methods in deep learning
5. **Burago, Burago, Ivanov**, "A Course in Metric Geometry" - Metric geometry

## Related Topics

- [`Multivariate Calculus`](../intermediate/int-multivariate-calculus.md) - Gradients and Hessians
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Optimization theory
- [`Tensor Calculus`](./adv-tensor-calculus.md) - Higher-order tensors
- [`Graph Theory`](./adv-graph-theory.md) - Discrete geometric structures
- [`Advanced Linear Algebra`](./adv-advanced-linear-algebra.md) - Matrix manifolds
