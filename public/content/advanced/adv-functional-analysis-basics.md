---
title: Functional Analysis Basics
description: Comprehensive guide to normed spaces, Banach spaces, inner product spaces, Hilbert spaces, linear operators, and spectral theory with applications to kernel methods and reproducing kernel Hilbert spaces.
readingTime: 6 hours
prerequisites:
  - adv-measure-theory
  - adv-advanced-linear-algebra
  - int-advanced-linear-algebra
---

# Functional Analysis Basics

Functional analysis extends linear algebra to infinite-dimensional spaces, providing the mathematical foundation for kernel methods, reproducing kernel Hilbert spaces (RKHS), and many advanced machine learning techniques. This topic covers normed spaces, Banach spaces, Hilbert spaces, linear operators, and spectral theory—essential tools for understanding kernel methods, Gaussian processes, and advanced ML algorithms.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand normed spaces and Banach spaces
- Work with inner product spaces and Hilbert spaces
- Analyze linear operators and their properties
- Apply spectral theory to operators
- Use functional analysis in kernel methods and RKHS

## 1. Normed Spaces and Banach Spaces

### 1.1 Normed Vector Spaces

A **normed vector space** is a vector space $V$ over $\mathbb{R}$ (or $\mathbb{C}$) equipped with a norm $\|\cdot\|: V \to [0, \infty)$ satisfying:

1. **Positive definiteness**: $\|x\| \geq 0$ and $\|x\| = 0 \iff x = 0$
2. **Homogeneity**: $\|\alpha x\| = |\alpha| \|x\|$ for all $\alpha \in \mathbb{R}$
3. **Triangle inequality**: $\|x + y\| \leq \|x\| + \|y\|$ for all $x, y \in V$

**Common norms**:
- **Euclidean norm**: $\|x\|_2 = \sqrt{\sum_i |x_i|^2}$
- **$\ell^p$ norm**: $\|x\|_p = (\sum_i |x_i|^p)^{1/p}$ for $p \geq 1$
- **$\ell^\infty$ norm**: $\|x\|_\infty = \max_i |x_i|$
- **Frobenius norm** (matrices): $\|A\|_F = \sqrt{\sum_{i,j} |a_{ij}|^2}$

### 1.2 Banach Spaces

A **Banach space** is a complete normed vector space.

**Completeness**: Every Cauchy sequence converges to a limit in the space.

**Cauchy sequence**: $\{x_n\}$ such that $\|x_n - x_m\| \to 0$ as $n, m \to \infty$.

**Examples**:
- $\ell^p = \{x = (x_i) : \sum_i |x_i|^p < \infty\}$ for $1 \leq p < \infty$
- $L^p([a, b]) = \{f: [a, b] \to \mathbb{R} : \int_a^b |f(x)|^p dx < \infty\}$ for $1 \leq p < \infty$
- $C([a, b])$: Continuous functions on $[a, b]$ with supremum norm

### 1.3 Dual Spaces

The **dual space** $V^*$ of a normed space $V$ is the space of all continuous linear functionals $f: V \to \mathbb{R}$.

**Dual norm**: For $f \in V^*$:
$$
\|f\|_{V^*} = \sup_{\|x\|_V \leq 1} |f(x)|
$$

**Hahn-Banach theorem**: Every bounded linear functional on a subspace can be extended to the whole space with preserved norm.

**Riesz representation theorem** (for Hilbert spaces): Every continuous linear functional $f$ on a Hilbert space $\mathcal{H}$ can be represented as $f(x) = \langle x, y \rangle$ for some $y \in \mathcal{H}$.

```python
import numpy as np

class NormedSpace:
    """
    Abstract normed space implementation.
    """
    
    def __init__(self, norm_func):
        """
        Initialize normed space.
        
        Args:
            norm_func: Function computing norm
        """
        self.norm = norm_func
    
    def is_cauchy(self, sequence, tolerance=1e-6):
        """
        Check if sequence is Cauchy.
        
        Args:
            sequence: List of vectors
            tolerance: Tolerance for Cauchy condition
        
        Returns:
            Boolean indicating if sequence is Cauchy
        """
        n = len(sequence)
        for i in range(n):
            for j in range(i+1, n):
                if self.norm(np.array(sequence[i]) - np.array(sequence[j])) > tolerance:
                    return False
        return True
    
    def is_complete(self, cauchy_sequences, tolerance=1e-6):
        """
        Check if space is complete (all Cauchy sequences converge).
        
        Args:
            cauchy_sequences: List of Cauchy sequences
            tolerance: Tolerance for convergence
        
        Returns:
            Boolean indicating if space is complete
        """
        for seq in cauchy_sequences:
            # Check if sequence converges
            if not self._converges(seq, tolerance):
                return False
        return True
    
    def _converges(self, sequence, tolerance):
        """Check if sequence converges."""
        n = len(sequence)
        for i in range(n-1):
            if self.norm(np.array(sequence[i+1]) - np.array(sequence[i])) > tolerance:
                return False
        return True

# Example: L^p spaces
def lp_norm(x, p):
    """
    Compute l^p norm.
    
    Args:
        x: Vector
        p: p value (>= 1)
    
    Returns:
        l^p norm
    """
    return np.sum(np.abs(x)**p)**(1/p)

def linfty_norm(x):
    """Compute l^infinity norm."""
    return np.max(np.abs(x))

# Create normed spaces
l2_space = NormedSpace(lambda x: lp_norm(x, 2))
linfty_space = NormedSpace(linfty_norm)

print("Normed Spaces:")

# Test Cauchy sequences
seq_cauchy = [np.array([1/n, 1/n**2]) for n in range(1, 11)]
seq_not_cauchy = [np.array([(-1)**n, 1/n]) for n in range(1, 11)]

print(f"\nCauchy sequence test:")
print(f"Sequence 1 is Cauchy (l^2): {l2_space.is_cauchy(seq_cauchy)}")
print(f"Sequence 2 is Cauchy (l^2): {l2_space.is_cauchy(seq_not_cauchy)}")

# Norm comparison
x = np.array([1, 2, 3, 4])
print(f"\nNorm comparison for x = {x}:")
print(f"  l^1 norm: {lp_norm(x, 1):.4f}")
print(f"  l^2 norm: {lp_norm(x, 2):.4f}")
print(f"  l^3 norm: {lp_norm(x, 3):.4f}")
print(f"  l^∞ norm: {linfty_norm(x):.4f}")
```

## 2. Inner Product Spaces and Hilbert Spaces

### 2.1 Inner Product Spaces

An **inner product space** is a vector space $V$ over $\mathbb{C}$ with an inner product $\langle \cdot, \cdot \rangle: V \times V \to \mathbb{C}$ satisfying:

1. **Conjugate symmetry**: $\langle x, y \rangle = \overline{\langle y, x \rangle}$
2. **Linearity in first argument**: $\langle \alpha x + \beta y, z \rangle = \alpha \langle x, z \rangle + \beta \langle y, z \rangle$
3. **Positive definiteness**: $\langle x, x \rangle \geq 0$ and $\langle x, x \rangle = 0 \iff x = 0$

**Induced norm**: $\|x\| = \sqrt{\langle x, x \rangle}$

**Examples**:
- $\mathbb{R}^n$ with $\langle x, y \rangle = x^T y$
- $\mathbb{C}^n$ with $\langle x, y \rangle = x^\dagger y$
- $L^2([a, b])$ with $\langle f, g \rangle = \int_a^b f(x) \overline{g(x)} dx$

### 2.2 Hilbert Spaces

A **Hilbert space** is a complete inner product space.

**Key properties**:
- Complete normed space
- Inner product structure
- Parallelogram law: $\|x + y\|^2 + \|x - y\|^2 = 2\|x\|^2 + 2\|y\|^2$
- Pythagorean theorem: If $\langle x, y \rangle = 0$, then $\|x + y\|^2 = \|x\|^2 + \|y\|^2$

**Examples**:
- $\ell^2$: Square-summable sequences
- $L^2(\Omega)$: Square-integrable functions
- Sobolev spaces $H^s$: Functions with square-integrable derivatives

### 2.3 Orthogonality and Projections

**Orthogonal vectors**: $x \perp y$ if $\langle x, y \rangle = 0$.

**Orthogonal complement**: For subset $S \subseteq \mathcal{H}$:
$$
S^\perp = \{x \in \mathcal{H} : \langle x, y \rangle = 0 \text{ for all } y \in S\}
$$

**Projection theorem**: For closed convex set $C \subseteq \mathcal{H}$ and $x \in \mathcal{H}$, there exists unique $P_C(x) \in C$ minimizing $\|x - y\|$ for $y \in C$.

**Orthogonal projection**: For closed subspace $M \subseteq \mathcal{H}$:
$$
x = P_M x + P_{M^\perp} x
$$
where $P_M x \in M$ and $P_{M^\perp} x \in M^\perp$.

### 2.4 Orthonormal Bases

**Orthonormal set**: $\{e_i\}$ such that $\langle e_i, e_j \rangle = \delta_{ij}$.

**Orthonormal basis**: Complete orthonormal set.

**Fourier expansion**: For $x \in \mathcal{H}$:
$$
x = \sum_{i=1}^\infty \langle x, e_i \rangle e_i
$$

**Parseval's identity**: $\|x\|^2 = \sum_{i=1}^\infty |\langle x, e_i \rangle|^2$

**Gram-Schmidt process**: Construct orthonormal basis from linearly independent set.

```python
import numpy as np

class HilbertSpace:
    """
    Hilbert space implementation.
    """
    
    def __init__(self, inner_product):
        """
        Initialize Hilbert space.
        
        Args:
            inner_product: Function computing inner product
        """
        self.inner_product = inner_product
    
    def norm(self, x):
        """Compute norm from inner product."""
        return np.sqrt(self.inner_product(x, x).real)
    
    def distance(self, x, y):
        """Compute distance between vectors."""
        return self.norm(x - y)
    
    def is_orthogonal(self, x, y, tolerance=1e-10):
        """Check if vectors are orthogonal."""
        return abs(self.inner_product(x, y)) < tolerance
    
    def gram_schmidt(self, vectors):
        """
        Gram-Schmidt orthonormalization.
        
        Args:
            vectors: List of linearly independent vectors
        
        Returns:
            Orthonormal basis
        """
        orthonormal = []
        
        for v in vectors:
            v = np.array(v, dtype=complex)
            
            # Subtract projections onto previous orthonormal vectors
            for u in orthonormal:
                proj = self.inner_product(v, u) * u
                v = v - proj
            
            # Normalize
            norm_v = self.norm(v)
            if norm_v > 1e-10:
                v = v / norm_v
                orthonormal.append(v)
        
        return orthonormal
    
    def project_orthogonal(self, x, subspace):
        """
        Orthogonal projection onto subspace.
        
        Args:
            x: Vector to project
            subspace: List of basis vectors for subspace
        
        Returns:
            Projection of x onto subspace
        """
        # Orthonormalize basis
        orthonormal = self.gram_schmidt(subspace)
        
        # Project onto each basis vector
        projection = np.zeros_like(x, dtype=complex)
        for u in orthonormal:
            projection += self.inner_product(x, u) * u
        
        return projection.real if np.isrealobj(projection) else projection

# Example: Euclidean Hilbert space
def euclidean_inner_product(x, y):
    """Standard inner product in R^n."""
    return np.dot(x, y)

# Create Hilbert space
H = HilbertSpace(euclidean_inner_product)

print("Hilbert Spaces:")

# Test vectors
x = np.array([1, 2, 3])
y = np.array([4, 5, 6])

print(f"\nVector x: {x}")
print(f"Vector y: {y}")
print(f"Inner product: {H.inner_product(x, y):.4f}")
print(f"Norm of x: {H.norm(x):.4f}")
print(f"Distance between x and y: {H.distance(x, y):.4f}")

# Orthogonality test
z = np.array([1, -0.5, 0])
print(f"\nOrthogonality test:")
print(f"Is x orthogonal to z? {H.is_orthogonal(x, z)}")
print(f"Inner product <x, z>: {H.inner_product(x, z):.6f}")

# Gram-Schmidt
vectors = [
    np.array([1, 1, 1]),
    np.array([1, 0, 1]),
    np.array([0, 1, 1])
]

orthonormal = H.gram_schmidt(vectors)
print(f"\nGram-Schmidt orthonormalization:")
for i, u in enumerate(orthonormal):
    print(f"  u_{i+1}: {u}")

# Verify orthonormality
print(f"\nOrthonormality check:")
for i in range(len(orthonormal)):
    for j in range(len(orthonormal)):
        if i == j:
            norm_u = H.norm(orthonormal[i])
            print(f"  ||u_{i+1}|| = {norm_u:.6f}")
        else:
            inner = H.inner_product(orthonormal[i], orthonormal[j])
            print(f"  <u_{i+1}, u_{j+1}> = {inner:.6f}")

# Orthogonal projection
subspace = [np.array([1, 0, 0]), np.array([0, 1, 0])]
projection = H.project_orthogonal(x, subspace)
print(f"\nOrthogonal projection of x onto xy-plane:")
print(f"  Original: {x}")
print(f"  Projection: {projection}")
print(f"  Difference: {x - projection}")
```

## 3. Linear Operators

### 3.1 Bounded Linear Operators

A **linear operator** $T: \mathcal{H}_1 \to \mathcal{H}_2$ between Hilbert spaces is **bounded** if there exists $C > 0$ such that:
$$
\|Tx\|_{\mathcal{H}_2} \leq C \|x\|_{\mathcal{H}_1} \quad \forall x \in \mathcal{H}_1
$$

**Operator norm**:
$$
\|T\| = \sup_{\|x\| \leq 1} \|Tx\| = \sup_{x \neq 0} \frac{\|Tx\|}{\|x\|}
$$

**Space of bounded operators**: $\mathcal{B}(\mathcal{H}_1, \mathcal{H}_2)$ is a Banach space with operator norm.

### 3.2 Adjoint Operators

For $T \in \mathcal{B}(\mathcal{H}_1, \mathcal{H}_2)$, the **adjoint** $T^* \in \mathcal{B}(\mathcal{H}_2, \mathcal{H}_1)$ satisfies:
$$
\langle Tx, y \rangle_{\mathcal{H}_2} = \langle x, T^* y \rangle_{\mathcal{H}_1} \quad \forall x \in \mathcal{H}_1, y \in \mathcal{H}_2
$$

**Properties**:
- $(T + S)^* = T^* + S^*$
- $(\alpha T)^* = \overline{\alpha} T^*$
- $(TS)^* = S^* T^*$
- $(T^*)^* = T$

**Self-adjoint**: $T = T^*$

### 3.3 Compact Operators

An operator $T$ is **compact** if it maps bounded sets to relatively compact sets.

**Finite-rank operators**: Always compact.

**Hilbert-Schmidt operators**: Compact with $\sum_{i,j} |t_{ij}|^2 < \infty$.

**Approximation**: Compact operators can be approximated by finite-rank operators.

### 3.4 Unitary Operators

An operator $U$ is **unitary** if $U^* U = U U^* = I$.

**Properties**:
- $\|Ux\| = \|x\|$ for all $x$
- $U^{-1} = U^*$
- Spectrum lies on unit circle

**Examples**: Rotation matrices, Fourier transform.

```python
import numpy as np

class LinearOperator:
    """
    Linear operator implementation.
    """
    
    def __init__(self, matrix):
        """
        Initialize linear operator from matrix.
        
        Args:
            matrix: Matrix representation of operator
        """
        self.matrix = np.array(matrix, dtype=complex)
        self.shape = self.matrix.shape
    
    def apply(self, x):
        """Apply operator to vector x."""
        return self.matrix @ x
    
    def adjoint(self):
        """Compute adjoint operator."""
        return LinearOperator(self.matrix.conj().T)
    
    def norm(self):
        """Compute operator norm (spectral norm)."""
        eigenvalues = np.linalg.eigvals(self.matrix.conj().T @ self.matrix)
        return np.sqrt(np.max(np.abs(eigenvalues)))
    
    def is_self_adjoint(self, tolerance=1e-10):
        """Check if operator is self-adjoint."""
        adjoint = self.adjoint()
        return np.allclose(self.matrix, adjoint.matrix, atol=tolerance)
    
    def is_unitary(self, tolerance=1e-10):
        """Check if operator is unitary."""
        UU_dagger = self.matrix @ self.matrix.conj().T
        I = np.eye(self.matrix.shape[0])
        return np.allclose(UU_dagger, I, atol=tolerance)
    
    def is_positive_definite(self, tolerance=1e-10):
        """Check if operator is positive definite."""
        eigenvalues = np.linalg.eigvals(self.matrix)
        return np.all(eigenvalues > tolerance)

# Example: Linear operators
print("Linear Operators:")

# Self-adjoint operator
A = np.array([[2, 1], [1, 2]])
T = LinearOperator(A)

print(f"\nSelf-adjoint operator:")
print(f"Matrix A:\n{A}")
print(f"Is self-adjoint: {T.is_self_adjoint()}")
print(f"Operator norm: {T.norm():.4f}")

# Unitary operator (rotation)
theta = np.pi / 4
U = np.array([[np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)]])
T_unitary = LinearOperator(U)

print(f"\nUnitary operator (rotation):")
print(f"Matrix U:\n{U}")
print(f"Is unitary: {T_unitary.is_unitary()}")
print(f"Operator norm: {T_unitary.norm():.4f}")

# Test norm preservation
x = np.array([1, 0])
Ux = T_unitary.apply(x)
print(f"\nNorm preservation:")
print(f"  ||x|| = {np.linalg.norm(x):.4f}")
print(f"  ||Ux|| = {np.linalg.norm(Ux):.4f}")

# Adjoint operator
T_adjoint = T.adjoint()
print(f"\nAdjoint operator:")
print(f"T matrix:\n{T.matrix}")
print(f"T* matrix:\n{T_adjoint.matrix}")
print(f"<Tx, y> = <x, T*y> (test):")
x_test = np.array([1, 2])
y_test = np.array([3, 4])
lhs = np.dot(T.apply(x_test), y_test)
rhs = np.dot(x_test, T_adjoint.apply(y_test))
print(f"  <Tx, y> = {lhs:.4f}")
print(f"  <x, T*y> = {rhs:.4f}")
```

## 4. Spectral Theory

### 4.1 Spectrum of an Operator

The **spectrum** $\sigma(T)$ of operator $T$ is the set of $\lambda \in \mathbb{C}$ such that $T - \lambda I$ is not invertible.

**Types of spectrum**:
- **Point spectrum**: Eigenvalues where $T - \lambda I$ is not injective
- **Continuous spectrum**: $T - \lambda I$ is injective with dense range, but not surjective
- **Residual spectrum**: $T - \lambda I$ is injective with non-dense range

**Spectral radius**: $r(T) = \sup\{|\lambda| : \lambda \in \sigma(T)\}$

### 4.2 Spectral Theorem for Self-Adjoint Operators

For compact self-adjoint operator $T$ on Hilbert space $\mathcal{H}$:

**Spectral decomposition**:
$$
T = \sum_{n=1}^\infty \lambda_n \langle \cdot, e_n \rangle e_n
$$
where $\{\lambda_n\}$ are eigenvalues and $\{e_n\}$ are orthonormal eigenvectors.

**Properties**:
- Eigenvalues are real
- Eigenvectors corresponding to distinct eigenvalues are orthogonal
- Spectrum is countable with 0 as only possible accumulation point

### 4.3 Functional Calculus

For operator $T$ and function $f: \sigma(T) \to \mathbb{C}$, define:
$$
f(T) = \sum_{n=1}^\infty f(\lambda_n) \langle \cdot, e_n \rangle e_n
$$

**Examples**:
- $T^2 = \sum \lambda_n^2 \langle \cdot, e_n \rangle e_n$
- $e^{iT} = \sum e^{i\lambda_n} \langle \cdot, e_n \rangle e_n$
- $\sqrt{T} = \sum \sqrt{\lambda_n} \langle \cdot, e_n \rangle e_n$ (for positive $T$)

### 4.4 Compact Self-Adjoint Operators

**Hilbert-Schmidt theorem**: For compact self-adjoint $T$:
$$
T = \sum_{n=1}^\infty \lambda_n \langle \cdot, e_n \rangle e_n
$$
where $\lambda_n \to 0$.

**Trace class**: $\sum |\lambda_n| < \infty$

**Hilbert-Schmidt**: $\sum |\lambda_n|^2 < \infty$

```python
import numpy as np

class SpectralAnalysis:
    """
    Spectral analysis for operators.
    """
    
    def __init__(self, operator):
        """
        Initialize with linear operator.
        
        Args:
            operator: LinearOperator object
        """
        self.operator = operator
    
    def eigen_decomposition(self):
        """
        Compute eigenvalue decomposition.
        
        Returns:
            eigenvalues, eigenvectors
        """
        eigenvalues, eigenvectors = np.linalg.eigh(self.operator.matrix)
        return eigenvalues, eigenvectors
    
    def spectrum(self):
        """
        Get spectrum (eigenvalues).
        
        Returns:
            Array of eigenvalues
        """
        eigenvalues, _ = self.eigen_decomposition()
        return eigenvalues
    
    def spectral_radius(self):
        """
        Compute spectral radius.
        
        Returns:
            Maximum absolute eigenvalue
        """
        eigenvalues = self.spectrum()
        return np.max(np.abs(eigenvalues))
    
    def functional_calculus(self, func):
        """
        Apply functional calculus.
        
        Args:
            func: Function to apply to eigenvalues
        
        Returns:
            Operator f(T)
        """
        eigenvalues, eigenvectors = self.eigen_decomposition()
        f_eigenvalues = func(eigenvalues)
        
        # f(T) = V diag(f(λ)) V^T
        f_matrix = eigenvectors @ np.diag(f_eigenvalues) @ eigenvectors.T
        
        return LinearOperator(f_matrix)
    
    def is_positive_semidefinite(self):
        """Check if operator is positive semidefinite."""
        eigenvalues, _ = self.eigen_decomposition()
        return np.all(eigenvalues >= -1e-10)

# Example: Spectral analysis
print("Spectral Theory:")

# Self-adjoint operator
A = np.array([[3, 1], [1, 3]])
T = LinearOperator(A)
spectral = SpectralAnalysis(T)

print(f"Operator T:\n{A}")

# Eigenvalue decomposition
eigenvalues, eigenvectors = spectral.eigen_decomposition()
print(f"\nEigenvalue decomposition:")
for i, (ev, vec) in enumerate(zip(eigenvalues, eigenvectors.T)):
    print(f"  λ_{i+1} = {ev:.4f}, e_{i+1} = {vec}")

# Spectrum and spectral radius
spectrum = spectral.spectrum()
spectral_radius = spectral.spectral_radius()
print(f"\nSpectrum: {spectrum}")
print(f"Spectral radius: {spectral_radius:.4f}")

# Functional calculus
T_squared = spectral.functional_calculus(lambda x: x**2)
print(f"\nFunctional calculus:")
print(f"T^2 matrix:\n{T_squared.matrix}")
print(f"Direct T^2:\n{A @ A}")

T_sqrt = spectral.functional_calculus(lambda x: np.sqrt(np.maximum(x, 0)))
print(f"\n√T matrix:\n{T_sqrt.matrix}")
print(f"Verification (√T)^2:\n{T_sqrt.matrix @ T_sqrt.matrix}")

# Positive semidefiniteness
print(f"\nIs positive semidefinite: {spectral.is_positive_semidefinite()}")
```

## 5. ML/AI Applications

### 5.1 Kernel Methods

**Kernel function**: $k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ satisfying:
- **Symmetry**: $k(x, y) = k(y, x)$
- **Positive definiteness**: For any $\{x_1, \ldots, x_n\}$, matrix $K_{ij} = k(x_i, x_j)$ is positive semidefinite

**Mercer's theorem**: $k$ is a valid kernel iff it can be written as:
$$
k(x, y) = \langle \phi(x), \phi(y) \rangle_{\mathcal{H}}
$$
for some feature map $\phi: \mathcal{X} \to \mathcal{H}$ into Hilbert space $\mathcal{H}$.

### 5.2 Reproducing Kernel Hilbert Spaces (RKHS)

**RKHS**: Hilbert space $\mathcal{H}_k$ of functions where kernel $k$ reproduces evaluations:
$$
f(x) = \langle f, k(\cdot, x) \rangle_{\mathcal{H}_k} \quad \forall f \in \mathcal{H}_k
$$

**Reproducing property**: Evaluation functional $L_x(f) = f(x)$ is continuous with Riesz representer $k(\cdot, x)$.

**Moore-Aronszajn theorem**: Unique RKHS for each positive definite kernel.

### 5.3 Support Vector Machines

**Dual problem**: Maximize:
$$
\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\sum_{i,j=1}^{n} \alpha_i \alpha_j y_i y_j k(x_i, x_j)
$$
subject to $\sum_i \alpha_i y_i = 0$ and $0 \leq \alpha_i \leq C$.

**Decision function**:
$$
f(x) = \sum_{i=1}^{n} \alpha_i y_i k(x_i, x) + b
$$

### 5.4 Gaussian Processes

**Gaussian process**: Collection of random variables $\{f(x) : x \in \mathcal{X}\}$ such that any finite subset has joint Gaussian distribution.

**Mean function**: $m(x) = \mathbb{E}[f(x)]$

**Covariance function**: $k(x, x') = \text{Cov}(f(x), f(x'))$

**Prediction**: For training data $\{(x_i, y_i)\}_{i=1}^{n}$ and test point $x_*$:
$$
f(x_*) | X, y \sim \mathcal{N}(\mu_*, \sigma_*^2)
$$
where:
$$
\mu_* = k_*^T (K + \sigma_n^2 I)^{-1} y
$$
$$
\sigma_*^2 = k(x_*, x_*) - k_*^T (K + \sigma_n^2 I)^{-1} k_*
$$

```python
import numpy as np

class RKHS:
    """
    Reproducing Kernel Hilbert Space implementation.
    """
    
    def __init__(self, kernel_func):
        """
        Initialize RKHS.
        
        Args:
            kernel_func: Kernel function k(x, y)
        """
        self.kernel = kernel_func
    
    def kernel_matrix(self, X1, X2=None):
        """
        Compute kernel matrix.
        
        Args:
            X1: First set of points (n_samples1, n_features)
            X2: Second set of points (n_samples2, n_features)
        
        Returns:
            Kernel matrix K
        """
        if X2 is None:
            X2 = X1
        
        n1, n2 = X1.shape[0], X2.shape[0]
        K = np.zeros((n1, n2))
        
        for i in range(n1):
            for j in range(n2):
                K[i, j] = self.kernel(X1[i], X2[j])
        
        return K
    
    def is_positive_definite(self, X, tolerance=1e-10):
        """
        Check if kernel matrix is positive definite.
        
        Args:
            X: Set of points
            tolerance: Tolerance for positive definiteness
        
        Returns:
            Boolean indicating positive definiteness
        """
        K = self.kernel_matrix(X, X)
        eigenvalues = np.linalg.eigvals(K)
        return np.all(eigenvalues > tolerance)

class GaussianProcess:
    """
    Gaussian Process regression.
    """
    
    def __init__(self, kernel_func, noise_var=0.1):
        """
        Initialize GP.
        
        Args:
            kernel_func: Kernel function
            noise_var: Observation noise variance
        """
        self.kernel = kernel_func
        self.noise_var = noise_var
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        """
        Fit GP to training data.
        
        Args:
            X: Training inputs (n_samples, n_features)
            y: Training outputs (n_samples,)
        """
        self.X_train = X
        self.y_train = y
        
        # Compute kernel matrix
        n = X.shape[0]
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = self.kernel(X[i], X[j])
        
        # Add noise
        self.K = K + self.noise_var * np.eye(n)
        self.K_inv = np.linalg.inv(self.K)
    
    def predict(self, X_test):
        """
        Make predictions.
        
        Args:
            X_test: Test inputs (n_test, n_features)
        
        Returns:
            Mean and variance predictions
        """
        if self.X_train is None:
            raise ValueError("Model not fitted")
        
        n_test = X_test.shape[0]
        n_train = self.X_train.shape[0]
        
        # Compute kernel matrices
        K_test = np.zeros((n_test, n_train))
        for i in range(n_test):
            for j in range(n_train):
                K_test[i, j] = self.kernel(X_test[i], self.X_train[j])
        
        K_test_test = np.zeros((n_test, n_test))
        for i in range(n_test):
            for j in range(n_test):
                K_test_test[i, j] = self.kernel(X_test[i], X_test[j])
        
        # Compute mean and variance
        alpha = self.K_inv @ self.y_train
        mean = K_test @ alpha
        
        variance = np.diag(K_test_test - K_test @ self.K_inv @ K_test.T)
        
        return mean, variance

# Example: Kernel methods
print("Kernel Methods and RKHS:")

# RBF kernel
def rbf_kernel(x, y, sigma=1.0):
    """Radial basis function kernel."""
    return np.exp(-np.linalg.norm(x - y)**2 / (2 * sigma**2))

# Create RKHS
rkhs = RKHS(rbf_kernel)

# Test positive definiteness
X = np.random.randn(10, 2)
print(f"\nRKHS with RBF kernel:")
print(f"Is positive definite: {rkhs.is_positive_definite(X)}")

# Gaussian Process regression
gp = GaussianProcess(rbf_kernel, noise_var=0.1)

# Generate data
np.random.seed(42)
X_train = np.random.randn(20, 1)
y_train = np.sin(X_train[:, 0]) + 0.1 * np.random.randn(20)

# Fit GP
gp.fit(X_train, y_train)

# Predict
X_test = np.linspace(-3, 3, 100).reshape(-1, 1)
mean, variance = gp.predict(X_test)

print(f"\nGaussian Process Regression:")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Prediction mean range: [{mean.min():.4f}, {mean.max():.4f}]")
print(f"Prediction variance range: [{variance.min():.6f}, {variance.max():.6f}]")

# SVM kernel trick
def svm_dual_objective(alpha, K, y):
    """SVM dual objective."""
    return np.sum(alpha) - 0.5 * np.sum(alpha[:, None] * alpha[None, :] * y[:, None] * y[None, :] * K)

# Simplified SVM dual (no constraints)
n_samples = 10
X_svm = np.random.randn(n_samples, 2)
y_svm = np.sign(X_svm[:, 0] + X_svm[:, 1])
K_svm = rkhs.kernel_matrix(X_svm)

alpha_init = np.random.rand(n_samples)
print(f"\nSVM Dual Problem:")
print(f"Initial objective: {svm_dual_objective(alpha_init, K_svm, y_svm):.4f}")
```

## 6. Summary and Key Takeaways

### Key Concepts

1. **Normed Spaces**: Vector spaces with norm structure, generalizing Euclidean geometry.

2. **Banach Spaces**: Complete normed spaces, essential for analysis and optimization.

3. **Hilbert Spaces**: Complete inner product spaces, providing geometric structure for infinite-dimensional spaces.

4. **Linear Operators**: Bounded linear transformations between normed spaces, with adjoint and spectral properties.

5. **Spectral Theory**: Analysis of operator spectra, generalizing eigenvalue theory to infinite dimensions.

### ML/AI Applications

- **Kernel Methods**: Mercer's theorem and kernel tricks for nonlinear learning
- **RKHS**: Reproducing kernel Hilbert spaces for function learning
- **Gaussian Processes**: Bayesian nonparametric regression using kernel functions
- **SVMs**: Dual formulation using kernel matrices
- **Operator Learning**: Learning linear operators in infinite-dimensional spaces

### Next Steps

- Study **Advanced Optimization** for functional optimization
- Explore **Bayesian Inference** for Gaussian processes
- Learn **Differential Equations** for operator equations
- Investigate **Tensor Calculus** for multi-linear operators

## References

1. **Kreyszig**, "Introductory Functional Analysis with Applications" - Comprehensive introduction
2. **Lax**, "Functional Analysis" - Advanced treatment
3. **Reed, Simon**, "Methods of Modern Mathematical Physics" - Functional analysis for physics
4. **Schölkopf, Smola**, "Learning with Kernels" - Kernel methods
5. **Rasmussen, Williams**, "Gaussian Processes for Machine Learning" - GP theory

## Related Topics

- [`Measure Theory`](./adv-measure-theory.md) - Foundation for L^p spaces
- [`Advanced Linear Algebra`](./adv-advanced-linear-algebra.md) - Finite-dimensional linear algebra
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Optimization in function spaces
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Gaussian processes
- [`Differential Equations`](./adv-differential-equations.md) - Operator differential equations
