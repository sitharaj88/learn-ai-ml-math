---
title: Tensor Calculus
description: Comprehensive guide to tensors, tensor operations, tensor decompositions (CP, Tucker), tensor contractions, and their applications to tensor networks and multi-linear models in machine learning.
readingTime: 6 hours
prerequisites:
  - int-advanced-linear-algebra
  - int-multivariate-calculus
  - adv-advanced-optimization
---

# Tensor Calculus

Tensor calculus extends linear algebra to higher-order tensors, providing powerful tools for representing and manipulating multi-dimensional data. This topic covers tensors and tensor operations, tensor decompositions (CP and Tucker), tensor contractions, and their applications to tensor networks and multi-linear models—essential for modern deep learning, quantum machine learning, and analyzing complex multi-relational data.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand tensors and tensor operations
- Perform tensor decompositions (CP and Tucker)
- Apply tensor contractions efficiently
- Work with tensor networks for ML applications
- Implement multi-linear models for complex data

## 1. Tensors and Tensor Operations

### 1.1 Definition and Notation

A **tensor** is a multi-dimensional array generalizing vectors (order-1) and matrices (order-2).

**Order (rank)**: Number of indices needed to specify an element
- **Scalar**: Order 0, $a$
- **Vector**: Order 1, $v_i$
- **Matrix**: Order 2, $M_{ij}$
- **3rd-order tensor**: $T_{ijk}$
- **Nth-order tensor**: $T_{i_1 i_2 \ldots i_N}$

**Dimensions**: Size of each mode (dimension of each index)
- Vector of size $n$: $v \in \mathbb{R}^n$
- Matrix of size $m \times n$: $M \in \mathbb{R}^{m \times n}$
- 3rd-order tensor of size $I \times J \times K$: $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$

### 1.2 Tensor Operations

**Tensor addition**: Element-wise addition of same-size tensors
$$
\mathcal{C} = \mathcal{A} + \mathcal{B}, \quad c_{i_1 \ldots i_N} = a_{i_1 \ldots i_N} + b_{i_1 \ldots i_N}
$$

**Scalar multiplication**:
$$
\mathcal{B} = \alpha \mathcal{A}, \quad b_{i_1 \ldots i_N} = \alpha a_{i_1 \ldots i_N}
$$

**Tensor product**: Generalization of outer product
$$
\mathcal{C} = \mathcal{A} \otimes \mathcal{B}, \quad c_{i_1 \ldots i_N j_1 \ldots j_M} = a_{i_1 \ldots i_N} b_{j_1 \ldots j_M}
$$

**Inner product**: For same-size tensors
$$
\langle \mathcal{A}, \mathcal{B} \rangle = \sum_{i_1, \ldots, i_N} a_{i_1 \ldots i_N} b_{i_1 \ldots i_N}
$$

**Frobenius norm**:
$$
\|\mathcal{A}\|_F = \sqrt{\langle \mathcal{A}, \mathcal{A} \rangle} = \sqrt{\sum_{i_1, \ldots, i_N} a_{i_1 \ldots i_N}^2}
$$

### 1.3 Unfolding (Matricization)

**Mode-n unfolding** (matricization): Reshape tensor into matrix by keeping mode-n fibers as columns.

For 3rd-order tensor $\mathcal{A} \in \mathbb{R}^{I \times J \times K}$:
- **Mode-1 unfolding**: $A_{(1)} \in \mathbb{R}^{I \times (JK)}$
- **Mode-2 unfolding**: $A_{(2)} \in \mathbb{R}^{J \times (IK)}$
- **Mode-3 unfolding**: $A_{(3)} \in \mathbb{R}^{K \times (IJ)}$

**Fiber**: Vector obtained by fixing all indices except one
- **Mode-1 fiber**: $\mathcal{A}_{:jk}$
- **Mode-2 fiber**: $\mathcal{A}_{i:k}$
- **Mode-3 fiber**: $\mathcal{A}_{ij:}$

**Slice**: 2D section obtained by fixing one index
- **Horizontal slice**: $\mathcal{A}_{i::}$
- **Lateral slice**: $\mathcal{A}_{:j:}$
- **Frontal slice**: $\mathcal{A}_{::k}$

```python
import numpy as np

class Tensor:
    """
    Basic tensor operations.
    """
    
    def __init__(self, array):
        """
        Initialize tensor from numpy array.
        
        Args:
            array: Numpy array representing tensor
        """
        self.array = np.array(array)
        self.shape = self.array.shape
        self.order = len(self.shape)
    
    def __add__(self, other):
        """Tensor addition."""
        return Tensor(self.array + other.array)
    
    def __mul__(self, scalar):
        """Scalar multiplication."""
        return Tensor(scalar * self.array)
    
    def inner_product(self, other):
        """Inner product."""
        return np.sum(self.array * other.array)
    
    def frobenius_norm(self):
        """Frobenius norm."""
        return np.sqrt(self.inner_product(self))
    
    def mode_n_unfolding(self, n):
        """
        Mode-n unfolding (matricization).
        
        Args:
            n: Mode to unfold (0-indexed)
        
        Returns:
            Matrix (numpy array)
        """
        # Permute axes to bring mode n to front
        axes_order = [n] + [i for i in range(self.order) if i != n]
        permuted = np.transpose(self.array, axes_order)
        
        # Reshape to matrix
        new_shape = (self.shape[n], -1)
        return permuted.reshape(new_shape)
    
    def mode_n_fiber(self, n, indices):
        """
        Extract mode-n fiber.
        
        Args:
            n: Mode of fiber
            indices: Tuple of indices for all other modes
        
        Returns:
            Fiber as vector
        """
        # Construct full index with slice for mode n
        full_index = list(indices[:n]) + [slice(None)] + list(indices[n:])
        return self.array[tuple(full_index)]
    
    def n_mode_product(self, matrix, n):
        """
        n-mode product: tensor ×_n matrix.
        
        Args:
            matrix: Matrix to multiply
            n: Mode to multiply along
        
        Returns:
            Resulting tensor
        """
        # Unfold along mode n
        unfolded = self.mode_n_unfolding(n)
        
        # Matrix multiplication
        result = matrix @ unfolded
        
        # Fold back
        new_shape = list(self.shape)
        new_shape[n] = matrix.shape[0]
        
        # Reshape and permute back
        result_reshaped = result.reshape(new_shape)
        
        # Permute axes back to original order
        axes_order = [i for i in range(self.order) if i != n]
        axes_order.insert(n, self.order)  # Put mode n back in place
        result = np.transpose(result_reshaped, axes_order)
        
        return Tensor(result)

# Example: Tensor operations
print("Tensor Operations:")

# Create a 3rd-order tensor
tensor_array = np.random.randn(3, 4, 5)
A = Tensor(tensor_array)

print(f"\nTensor shape: {A.shape}")
print(f"Tensor order: {A.order}")

# Frobenius norm
fro_norm = A.frobenius_norm()
print(f"Frobenius norm: {fro_norm:.6f}")

# Mode-n unfolding
for n in range(A.order):
    unfolded = A.mode_n_unfolding(n)
    print(f"Mode-{n+1} unfolding shape: {unfolded.shape}")

# Mode-n product
matrix = np.random.randn(2, 3)  # 2x3 matrix
result = A.n_mode_product(matrix, n=0)  # Multiply along mode 1
print(f"\nOriginal tensor shape: {A.shape}")
print(f"Matrix shape: {matrix.shape}")
print(f"Result after mode-1 product: {result.shape}")

# Extract fibers
fiber_1 = A.mode_n_fiber(0, (1, 2))  # Mode-1 fiber at (i=1, j=2)
print(f"\nMode-1 fiber at (i=1, j=2): shape = {fiber_1.shape}")
```

## 2. Tensor Decompositions

### 2.1 CP Decomposition

**CANDECOMP/PARAFAC (CP) decomposition** expresses a tensor as sum of rank-1 tensors.

For 3rd-order tensor $\mathcal{X} \in \mathbb{R}^{I \times J \times K}$:
$$
\mathcal{X} \approx \sum_{r=1}^{R} \lambda_r a_r \circ b_r \circ c_r
$$
where:
- $R$ is the CP rank
- $a_r \in \mathbb{R}^I$, $b_r \in \mathbb{R}^J$, $c_r \in \mathbb{R}^K$ are factor vectors
- $\circ$ denotes outer product
- $\lambda_r$ are weights

**Matrix form**:
$$
\mathcal{X} \approx [\![\lambda; A, B, C]\!]
$$
where $A \in \mathbb{R}^{I \times R}$, $B \in \mathbb{R}^{J \times R}$, $C \in \mathbb{R}^{K \times R}$

**ALS algorithm** (Alternating Least Squares):
1. Initialize factor matrices $A, B, C$
2. Repeat until convergence:
   - Update $A$ while fixing $B, C$
   - Update $B$ while fixing $A, C$
   - Update $C$ while fixing $A, B$

### 2.2 Tucker Decomposition

**Tucker decomposition** expresses a tensor as core tensor multiplied by factor matrices along each mode.

For 3rd-order tensor $\mathcal{X} \in \mathbb{R}^{I \times J \times K}$:
$$
\mathcal{X} \approx \mathcal{G} \times_1 A \times_2 B \times_3 C
$$
where:
- $\mathcal{G} \in \mathbb{R}^{P \times Q \times R}$ is the core tensor
- $A \in \mathbb{R}^{I \times P}$, $B \in \mathbb{R}^{J \times Q}$, $C \in \mathbb{R}^{K \times R}$ are factor matrices
- $\times_n$ denotes n-mode product

**n-mode product**:
$$
(\mathcal{X} \times_n M)_{i_1 \ldots i_{n-1} j i_{n+1} \ldots i_N} = \sum_{i_n} x_{i_1 \ldots i_N} m_{j i_n}
$$

**Higher-Order SVD (HOSVD)**:
1. Compute SVD of each mode-n unfolding
2. Form factor matrices from leading singular vectors
3. Compute core tensor: $\mathcal{G} = \mathcal{X} \times_1 A^T \times_2 B^T \times_3 C^T$

### 2.3 Tensor Train Decomposition

**Tensor Train (TT) decomposition** represents a tensor as a chain of 3rd-order tensors.

For $d$-dimensional tensor $\mathcal{X} \in \mathbb{R}^{n_1 \times \cdots \times n_d}$:
$$
\mathcal{X}(i_1, \ldots, i_d) = G_1(i_1) G_2(i_2) \cdots G_d(i_d)
$$
where $G_k(i_k) \in \mathbb{R}^{r_{k-1} \times r_k}$ are core tensors with $r_0 = r_d = 1$.

**TT-ranks**: $(r_0, r_1, \ldots, r_d)$ control the compression.

```python
import numpy as np

class CPDecomposition:
    """
    CP (CANDECOMP/PARAFAC) decomposition using ALS.
    """
    
    def __init__(self, rank, max_iter=100, tol=1e-6):
        """
        Initialize CP decomposition.
        
        Args:
            rank: CP rank R
            max_iter: Maximum ALS iterations
            tol: Convergence tolerance
        """
        self.rank = rank
        self.max_iter = max_iter
        self.tol = tol
    
    def decompose(self, tensor):
        """
        Perform CP decomposition.
        
        Args:
            tensor: Input tensor (numpy array)
        
        Returns:
            List of factor matrices [A, B, C, ...]
        """
        shape = tensor.shape
        order = len(shape)
        
        # Initialize factor matrices randomly
        factors = [np.random.randn(s, self.rank) for s in shape]
        
        # Normalize columns
        for i in range(order):
            norms = np.linalg.norm(factors[i], axis=0)
            factors[i] = factors[i] / norms
        
        # ALS iterations
        prev_loss = np.inf
        
        for iteration in range(self.max_iter):
            # Update each factor matrix
            for n in range(order):
                # Compute Khatri-Rao product of other factors
                kr_product = self._khatri_rao_product(factors, skip=n)
                
                # Unfold tensor along mode n
                unfolded = self._mode_n_unfold(tensor, n)
                
                # Solve least squares
                gram = kr_product.T @ kr_product
                rhs = unfolded @ kr_product
                
                # Regularize if needed
                if np.linalg.cond(gram) > 1e10:
                    gram += 1e-6 * np.eye(self.rank)
                
                factors[n] = np.linalg.solve(gram, rhs.T).T
            
            # Normalize
            for i in range(order):
                norms = np.linalg.norm(factors[i], axis=0)
                factors[i] = factors[i] / norms
            
            # Check convergence
            reconstructed = self._reconstruct(factors)
            loss = np.linalg.norm(tensor - reconstructed)
            
            if abs(prev_loss - loss) < self.tol:
                break
            
            prev_loss = loss
        
        return factors
    
    def _khatri_rao_product(self, factors, skip):
        """
        Compute Khatri-Rao product of factors (excluding one).
        
        Args:
            factors: List of factor matrices
            skip: Index of factor to skip
        
        Returns:
            Khatri-Rao product matrix
        """
        active_factors = [factors[i] for i in range(len(factors)) if i != skip]
        
        if len(active_factors) == 1:
            return active_factors[0]
        
        result = active_factors[0]
        for factor in active_factors[1:]:
            result = self._columnwise_kronecker(result, factor)
        
        return result
    
    def _columnwise_kronecker(self, A, B):
        """Column-wise Kronecker product."""
        n_cols = A.shape[1]
        result = np.zeros((A.shape[0] * B.shape[0], n_cols))
        
        for i in range(n_cols):
            result[:, i] = np.kron(A[:, i], B[:, i])
        
        return result
    
    def _mode_n_unfold(self, tensor, n):
        """Mode-n unfolding."""
        axes_order = [n] + [i for i in range(len(tensor.shape)) if i != n]
        permuted = np.transpose(tensor, axes_order)
        return permuted.reshape((tensor.shape[n], -1))
    
    def _reconstruct(self, factors):
        """Reconstruct tensor from CP factors."""
        shape = [f.shape[0] for f in factors]
        order = len(shape)
        rank = self.rank
        
        # Initialize reconstructed tensor
        reconstructed = np.zeros(shape)
        
        # Sum rank-1 components
        for r in range(rank):
            component = np.ones((1,))
            for factor in factors:
                component = np.kron(component, factor[:, r])
            reconstructed += component.reshape(shape)
        
        return reconstructed

class TuckerDecomposition:
    """
    Tucker decomposition using HOSVD.
    """
    
    def __init__(self, ranks):
        """
        Initialize Tucker decomposition.
        
        Args:
            ranks: List of ranks for each mode [P, Q, R, ...]
        """
        self.ranks = ranks
    
    def decompose(self, tensor):
        """
        Perform Tucker decomposition using HOSVD.
        
        Args:
            tensor: Input tensor (numpy array)
        
        Returns:
            core_tensor: Core tensor
            factors: List of factor matrices
        """
        shape = tensor.shape
        order = len(shape)
        factors = []
        
        # Compute factor matrices using SVD of unfoldings
        for n in range(order):
            # Unfold along mode n
            unfolded = self._mode_n_unfold(tensor, n)
            
            # Compute SVD
            U, S, _ = np.linalg.svd(unfolded, full_matrices=False)
            
            # Keep leading singular vectors
            rank = min(self.ranks[n], unfolded.shape[1])
            factors.append(U[:, :rank])
        
        # Compute core tensor
        core_tensor = tensor.copy()
        for n in range(order):
            core_tensor = self._n_mode_product(core_tensor, factors[n].T, n)
        
        return core_tensor, factors
    
    def _mode_n_unfold(self, tensor, n):
        """Mode-n unfolding."""
        axes_order = [n] + [i for i in range(len(tensor.shape)) if i != n]
        permuted = np.transpose(tensor, axes_order)
        return permuted.reshape((tensor.shape[n], -1))
    
    def _n_mode_product(self, tensor, matrix, n):
        """n-mode product."""
        # Unfold along mode n
        unfolded = self._mode_n_unfold(tensor, n)
        
        # Matrix multiplication
        result = matrix @ unfolded
        
        # Fold back
        new_shape = list(tensor.shape)
        new_shape[n] = matrix.shape[0]
        result_reshaped = result.reshape(new_shape)
        
        # Permute axes back
        axes_order = [i for i in range(len(tensor.shape)) if i != n]
        axes_order.insert(n, len(tensor.shape))
        result = np.transpose(result_reshaped, axes_order)
        
        return result

# Example: CP decomposition
np.random.seed(42)
tensor = np.random.randn(10, 8, 6)

print("Tensor Decompositions:")
print(f"Input tensor shape: {tensor.shape}")

# CP decomposition
cp = CPDecomposition(rank=3, max_iter=100)
factors_cp = cp.decompose(tensor)

print(f"\nCP Decomposition (rank=3):")
for i, factor in enumerate(factors_cp):
    print(f"  Factor {i+1} shape: {factor.shape}")

# Tucker decomposition
ranks_tucker = [5, 4, 3]
tucker = TuckerDecomposition(ranks_tucker)
core_tensor, factors_tucker = tucker.decompose(tensor)

print(f"\nTucker Decomposition (ranks={ranks_tucker}):")
print(f"  Core tensor shape: {core_tensor.shape}")
for i, factor in enumerate(factors_tucker):
    print(f"  Factor {i+1} shape: {factor.shape}")

# Reconstruction
reconstructed_cp = cp._reconstruct(factors_cp)
reconstructed_tucker = core_tensor.copy()
for i, factor in enumerate(factors_tucker):
    reconstructed_tucker = tucker._n_mode_product(reconstructed_tucker, factor, i)

print(f"\nReconstruction errors:")
print(f"  CP: {np.linalg.norm(tensor - reconstructed_cp):.6f}")
print(f"  Tucker: {np.linalg.norm(tensor - reconstructed_tucker):.6f}")
```

## 3. Tensor Contractions

### 3.1 Einstein Summation Convention

**Einstein notation**: Implicit summation over repeated indices.

**Rules**:
1. Repeated indices are summed over
2. Free indices appear in the result
3. Each index appears at most twice

**Examples**:
- Vector inner product: $c_i = a_i b_i$ → $c = \sum_i a_i b_i$
- Matrix multiplication: $C_{ij} = A_{ik} B_{kj}$ → $C = AB$
- Tensor contraction: $C_{ij} = A_{ikl} B_{klj}$ → $C_{ij} = \sum_{k,l} A_{ikl} B_{klj}$

### 3.2 Tensor Contraction

**General tensor contraction**: Sum over one or more pairs of indices.

For tensors $\mathcal{A}$ and $\mathcal{B}$ with contraction over indices $i, j$:
$$
\mathcal{C} = \mathcal{A} \times^{i,j} \mathcal{B}
$$

**Properties**:
- **Associativity**: $(\mathcal{A} \times \mathcal{B}) \times \mathcal{C} = \mathcal{A} \times (\mathcal{B} \times \mathcal{C})$
- **Distributivity**: $\mathcal{A} \times (\mathcal{B} + \mathcal{C}) = \mathcal{A} \times \mathcal{B} + \mathcal{A} \times \mathcal{C}$

### 3.3 Efficient Contraction

**Contraction order**: Different orders have different computational costs.

**Example**: Contraction of 4 tensors:
$$
\mathcal{D}_{ijkl} = \sum_{m,n} \mathcal{A}_{imn} \mathcal{B}_{jmn} \mathcal{C}_{kn} \mathcal{D}_{ln}
$$

**Optimal order**: Minimize intermediate tensor sizes using dynamic programming.

**Contraction complexity**: $O(\prod \text{dimensions of intermediate tensors})$

### 3.4 Tensor Network Contractions

**Tensor networks**: Graphical representation of tensor contractions.

**Common networks**:
- **Matrix Product State (MPS)**: 1D chain of tensors
- **Tree Tensor Network (TTN)**: Tree structure
- **Projected Entangled Pair States (PEPS)**: 2D grid

**Contraction algorithms**:
- **Boundary contraction**: Contract from boundary inward
- **Singular value decomposition (SVD) truncation**: Compress intermediate tensors

```python
import numpy as np

def einsum(equation, *operands):
    """
    Simplified Einstein summation implementation.
    
    Args:
        equation: String representing contraction (e.g., 'ij,jk->ik')
        *operands: Tensors to contract
    
    Returns:
        Resulting tensor
    """
    # Parse equation
    input_str, output_str = equation.split('->')
    input_indices = input_str.split(',')
    
    # Build index mapping
    all_indices = set(''.join(input_indices + [output_str]))
    index_sizes = {}
    
    # Determine sizes from operands
    for indices, operand in zip(input_indices, operands):
        for idx, size in zip(indices, operand.shape):
            if idx in index_sizes:
                if index_sizes[idx] != size:
                    raise ValueError(f"Inconsistent size for index {idx}")
            else:
                index_sizes[idx] = size
    
    # Perform contraction
    result = operands[0]
    current_indices = input_indices[0]
    
    for i in range(1, len(operands)):
        next_operand = operands[i]
        next_indices = input_indices[i]
        
        # Find common indices to contract
        common = set(current_indices) & set(next_indices)
        
        if common:
            # Perform contraction over common indices
            for idx in common:
                # Reshape for contraction
                result_idx_pos = current_indices.index(idx)
                next_idx_pos = next_indices.index(idx)
                
                # Sum over common index
                result = np.sum(result, axis=result_idx_pos, keepdims=True)
                next_operand = np.sum(next_operand, axis=next_idx_pos, keepdims=True)
                
                # Remove contracted index
                current_indices = current_indices.replace(idx, '')
                next_indices = next_indices.replace(idx, '')
            
            # Remove singleton dimensions
            result = np.squeeze(result)
            next_operand = np.squeeze(next_operand)
        
        # Outer product
        result = np.multiply.outer(result, next_operand)
        current_indices = current_indices + next_indices
    
    # Reorder to output indices
    if output_str != '':
        # Compute permutation
        perm = [current_indices.index(idx) for idx in output_str]
        result = np.transpose(result, perm)
    
    return result

def tensor_contraction(tensor1, tensor2, axes):
    """
    General tensor contraction.
    
    Args:
        tensor1: First tensor
        tensor2: Second tensor
        axes: Tuple of axes to contract (axes1, axes2)
    
    Returns:
        Contracted tensor
    """
    axes1, axes2 = axes
    
    # Normalize axes to positive indices
    axes1 = [a if a >= 0 else len(tensor1.shape) + a for a in axes1]
    axes2 = [a if a >= 0 else len(tensor2.shape) + a for a in axes2]
    
    # Use tensordot
    return np.tensordot(tensor1, tensor2, axes=(axes1, axes2))

# Example: Tensor contractions
print("Tensor Contractions:")

# Matrix multiplication using einsum
A = np.random.randn(3, 4)
B = np.random.randn(4, 5)

C_matrix = A @ B
C_einsum = einsum('ij,jk->ik', A, B)

print(f"\nMatrix multiplication:")
print(f"  Using @: shape = {C_matrix.shape}")
print(f"  Using einsum: shape = {C_einsum.shape}")
print(f"  Equal: {np.allclose(C_matrix, C_einsum)}")

# Tensor contraction
T1 = np.random.randn(2, 3, 4)
T2 = np.random.randn(3, 4, 5)

# Contract over indices 1,2 of T1 with 0,1 of T2
C_contracted = tensor_contraction(T1, T2, axes=([1, 2], [0, 1]))

print(f"\nTensor contraction:")
print(f"  T1 shape: {T1.shape}")
print(f"  T2 shape: {T2.shape}")
print(f"  Result shape: {C_contracted.shape}")

# Verify with einsum
C_einsum_verify = einsum('ijk,kjl->il', T1, T2)
print(f"  Using einsum: shape = {C_einsum_verify.shape}")
print(f"  Equal: {np.allclose(C_contracted, C_einsum_verify)}")

# Complex contraction: trace of matrix product
M = np.random.randn(4, 4)
trace_result = einsum('ii->', M)
print(f"\nTrace of matrix: {trace_result:.6f}")
print(f"Using np.trace: {np.trace(M):.6f}")
print(f"Equal: {np.isclose(trace_result, np.trace(M))}")
```

## 4. ML/AI Applications

### 4.1 Tensor Networks for Deep Learning

**Tensor Train (TT) decomposition** for weight compression:
$$
W(i_1, \ldots, i_d) = G_1(i_1) G_2(i_2) \cdots G_d(i_d)
$$

**Advantages**:
- **Compression**: Exponential reduction in parameters
- **Efficient inference**: Linear in TT-ranks
- **Regularization**: Implicit low-rank structure

**Tensor Ring (TR) decomposition**: Cyclic version of TT with better compression.

### 4.2 Multi-linear Models

**Tensor regression**:
$$
y = \mathcal{W} \times_1 x_1 \times_2 x_2 \times_3 x_3 + \epsilon
$$

**Tensor completion**: Fill missing entries using low-rank tensor decomposition.

**Applications**:
- **Recommendation systems**: User-item-context tensors
- **Neuroimaging**: Multi-modal brain data
- **Computer vision**: Video and multi-spectral images

### 4.3 Quantum Machine Learning

**Tensor networks** naturally represent quantum states.

**Matrix Product State (MPS)**: Representation of quantum many-body states.

**Tensor Network States**: General framework for quantum machine learning.

**Quantum-inspired ML**: Use tensor network techniques for classical ML.

### 4.4 Graph Neural Networks with Tensors

**Higher-order GNNs**: Process multi-relational graphs using tensors.

**Tensor factorization for link prediction**:
$$
\mathcal{X}_{ijk} \approx \sum_{r=1}^{R} a_{ir} b_{jr} c_{kr}
$$

**Applications**: Knowledge graph completion, multi-relational data mining.

```python
import numpy as np

class TensorTrainLayer:
    """
    Tensor Train layer for neural networks.
    """
    
    def __init__(self, input_shape, output_shape, tt_ranks):
        """
        Initialize TT layer.
        
        Args:
            input_shape: Tuple of input dimensions
            output_shape: Tuple of output dimensions
            tt_ranks: TT ranks (r_0, r_1, ..., r_d)
        """
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.tt_ranks = tt_ranks
        
        # Initialize TT cores
        self.cores = []
        d = len(input_shape)
        
        for i in range(d):
            # Core shape: (r_{i-1}, n_i, m_i, r_i)
            r_prev = tt_ranks[i]
            r_next = tt_ranks[i+1]
            n_i = input_shape[i]
            m_i = output_shape[i]
            
            core = np.random.randn(r_prev, n_i, m_i, r_next) * 0.01
            self.cores.append(core)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape input_shape
        
        Returns:
            Output tensor of shape output_shape
        """
        d = len(self.input_shape)
        result = np.ones((1, 1))
        
        for i in range(d):
            # Contract core with input
            core = self.cores[i]
            x_i = x[..., i] if x.ndim > 1 else x[i]
            
            # Reshape x_i for contraction
            if x_i.ndim == 0:
                x_i = np.array([x_i])
            
            # Contract: result (r_{i-1}, r_i) × core (r_{i-1}, n_i, m_i, r_i) × x_i (n_i)
            temp = np.einsum('ab,bnrd->nrd', result, core)
            result = np.einsum('nrd,n->rd', temp, x_i)
        
        # Final contraction to get output
        output = np.einsum('ab->', result)
        
        return output
    
    def get_num_params(self):
        """Get total number of parameters."""
        total = 0
        for core in self.cores:
            total += core.size
        return total

# Example: TT layer for compression
input_shape = (10, 10, 10)
output_shape = (5, 5, 5)
tt_ranks = [1, 2, 2, 1]  # r_0, r_1, r_2, r_3

tt_layer = TensorTrainLayer(input_shape, output_shape, tt_ranks)

print("Tensor Train Layer:")
print(f"Input shape: {input_shape}")
print(f"Output shape: {output_shape}")
print(f"TT ranks: {tt_ranks}")
print(f"Number of parameters: {tt_layer.get_num_params()}")

# Compare with dense layer
dense_params = np.prod(input_shape) * np.prod(output_shape)
print(f"Dense layer parameters: {dense_params}")
print(f"Compression ratio: {dense_params / tt_layer.get_num_params():.2f}x")

# Forward pass
x = np.random.randn(*input_shape)
output = tt_layer.forward(x)
print(f"\nInput shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Output value: {output:.6f}")

# Tensor regression model
class TensorRegression:
    """
    Tensor regression using CP decomposition.
    """
    
    def __init__(self, shape, rank):
        """
        Initialize tensor regression.
        
        Args:
            shape: Shape of coefficient tensor
            rank: CP rank
        """
        self.shape = shape
        self.rank = rank
        self.order = len(shape)
        
        # Initialize factor matrices
        self.factors = [np.random.randn(s, rank) for s in shape]
    
    def predict(self, x_list):
        """
        Make prediction.
        
        Args:
            x_list: List of input vectors for each mode
        
        Returns:
            Prediction
        """
        # Compute prediction as sum of rank-1 components
        prediction = 0
        for r in range(self.rank):
            component = 1
            for i in range(self.order):
                component *= np.dot(x_list[i], self.factors[i][:, r])
            prediction += component
        
        return prediction
    
    def fit(self, X, y, learning_rate=0.01, max_iter=1000):
        """
        Fit using gradient descent.
        
        Args:
            X: List of input matrices for each mode
            y: Target values
            learning_rate: Learning rate
            max_iter: Maximum iterations
        """
        n_samples = y.shape[0]
        
        for iteration in range(max_iter):
            total_loss = 0
            
            for n in range(n_samples):
                # Get sample
                x_sample = [X[i][n] for i in range(self.order)]
                y_true = y[n]
                
                # Predict
                y_pred = self.predict(x_sample)
                
                # Compute loss
                loss = 0.5 * (y_pred - y_true)**2
                total_loss += loss
                
                # Update factors
                for r in range(self.rank):
                    for i in range(self.order):
                        # Gradient for factor i, column r
                        grad = (y_pred - y_true)
                        
                        # Product of other factors
                        for j in range(self.order):
                            if j != i:
                                grad *= np.dot(x_sample[j], self.factors[j][:, r])
                        
                        # Update
                        self.factors[i][:, r] -= learning_rate * grad * x_sample[i]
            
            if iteration % 100 == 0:
                print(f"Iteration {iteration}, Loss: {total_loss / n_samples:.6f}")

# Example: Tensor regression
shape = (5, 5, 5)
rank = 3
n_samples = 100

# Generate data
true_factors = [np.random.randn(s, rank) for s in shape]
X = [np.random.randn(n_samples, s) for s in shape]
y = np.zeros(n_samples)

for n in range(n_samples):
    prediction = 0
    for r in range(rank):
        component = 1
        for i in range(3):
            component *= np.dot(X[i][n], true_factors[i][:, r])
        prediction += component
    y[n] = prediction + 0.1 * np.random.randn()

# Fit model
model = TensorRegression(shape, rank)
print(f"\nTensor Regression:")
print(f"Shape: {shape}, Rank: {rank}")
print(f"Samples: {n_samples}")

model.fit(X, y, learning_rate=0.001, max_iter=500)

# Test prediction
test_x = [np.random.randn(s) for s in shape]
test_pred = model.predict(test_x)
print(f"\nTest prediction: {test_pred:.6f}")
```

## 5. Summary and Key Takeaways

### Key Concepts

1. **Tensors**: Multi-dimensional arrays generalizing vectors and matrices, with operations extending linear algebra.

2. **Tensor Decompositions**: CP and Tucker decompositions provide low-rank approximations, enabling compression and analysis.

3. **Tensor Contractions**: Einstein notation and efficient contraction algorithms for computing with tensors.

4. **Tensor Networks**: Graphical representations and efficient contraction schemes for high-dimensional tensors.

5. **Multi-linear Models**: Tensor-based models for complex multi-relational data.

### ML/AI Applications

- **Deep Learning Compression**: TT and TR decompositions for efficient neural networks
- **Recommendation Systems**: Tensor factorization for user-item-context interactions
- **Quantum ML**: Tensor networks for quantum-inspired machine learning
- **Multi-modal Learning**: Tensor models for fusing different data types
- **Graph Learning**: Higher-order GNNs using tensor operations

### Next Steps

- Study **Advanced Linear Algebra** for matrix manifolds and optimization
- Explore **Graph Theory** for tensor-based graph learning
- Learn **Differential Equations** for continuous-time tensor dynamics
- Investigate **Bayesian Inference** for probabilistic tensor models

## References

1. **Kolda, Bader**, "Tensor Decompositions and Applications" - Comprehensive tensor decomposition
2. **Cichocki et al.**, "Tensor Decompositions for Signal Processing and Machine Learning" - Tensor methods
3. **Orús**, "A Practical Introduction to Tensor Networks" - Tensor networks
4. **Novikov et al.**, "Tensorizing Neural Networks" - TT for deep learning
5. **Bengio et al.**, "Tensor Networks for Machine Learning" - ML applications

## Related Topics

- [`Advanced Linear Algebra`](./adv-advanced-linear-algebra.md) - Matrix operations and decompositions
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Optimization on manifolds
- [`Graph Theory`](./adv-graph-theory.md) - Graph-based tensor methods
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Probabilistic tensor models
- [`Manifold Learning`](./adv-manifold-learning.md) - Geometry of tensor spaces
