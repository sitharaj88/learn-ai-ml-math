---
title: Graph Theory
description: Comprehensive coverage of graph representations, graph algorithms, spectral graph theory, and graph neural networks with applications to social network analysis and knowledge graphs.
readingTime: 6 hours
prerequisites:
  - int-advanced-linear-algebra
  - adv-advanced-optimization
  - adv-tensor-calculus
---

# Graph Theory

Graph theory provides the mathematical foundation for modeling relationships and interactions in complex systems. This topic covers graph representations, graph algorithms, spectral graph theory, and graph neural networks—essential tools for social network analysis, knowledge graphs, recommendation systems, and understanding relational data in machine learning and AI.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand different graph representations and their properties
- Implement fundamental graph algorithms
- Apply spectral graph theory for analysis
- Work with graph neural networks for learning on graphs
- Apply graph methods to real-world ML problems

## 1. Graph Representations

### 1.1 Basic Definitions

A **graph** $G = (V, E)$ consists of:
- **Vertices** (nodes): $V = \{v_1, v_2, \ldots, v_n\}$
- **Edges**: $E \subseteq V \times V$

**Types of graphs**:
- **Undirected**: $(u, v) \in E \iff (v, u) \in E$
- **Directed**: $(u, v) \in E$ does not imply $(v, u) \in E$
- **Weighted**: Each edge has weight $w: E \to \mathbb{R}$
- **Bipartite**: $V = V_1 \cup V_2$ with edges only between $V_1$ and $V_2$

### 1.2 Graph Representations

**Adjacency matrix** $A \in \{0, 1\}^{n \times n}$:
$$
A_{ij} = \begin{cases}
1 & \text{if } (i, j) \in E \\
0 & \text{otherwise}
\end{cases}
$$

For weighted graphs: $A_{ij} = w(i, j)$

**Degree matrix** $D$: Diagonal matrix with $D_{ii} = \sum_j A_{ij}$

**Laplacian matrix** $L = D - A$

**Normalized Laplacian** $\mathcal{L} = I - D^{-1/2} A D^{-1/2}$

**Incidence matrix** $B \in \{0, \pm 1\}^{|V| \times |E|}$: For undirected graphs, each column represents an edge.

### 1.3 Graph Properties

**Degree**: $d(v) = |\{u : (v, u) \in E\}|$

**Average degree**: $\bar{d} = \frac{2|E|}{|V|}$

**Path**: Sequence of vertices where consecutive vertices are connected by edges.

**Cycle**: Path where first and last vertices are the same.

**Connected**: There exists a path between any two vertices.

**Component**: Maximal connected subgraph.

**Diameter**: Maximum shortest path length between any two vertices.

```python
import numpy as np
from collections import deque, defaultdict

class Graph:
    """
    Graph implementation with multiple representations.
    """
    
    def __init__(self, n_vertices, directed=False):
        """
        Initialize graph.
        
        Args:
            n_vertices: Number of vertices
            directed: Whether graph is directed
        """
        self.n = n_vertices
        self.directed = directed
        self.adjacency = np.zeros((n_vertices, n_vertices))
        self.adjacency_list = defaultdict(list)
        self.weights = {}
    
    def add_edge(self, u, v, weight=1.0):
        """
        Add edge to graph.
        
        Args:
            u, v: Vertices (0-indexed)
            weight: Edge weight
        """
        self.adjacency[u, v] = weight
        self.adjacency_list[u].append(v)
        self.weights[(u, v)] = weight
        
        if not self.directed:
            self.adjacency[v, u] = weight
            self.adjacency_list[v].append(u)
            self.weights[(v, u)] = weight
    
    def degree(self, v):
        """Compute degree of vertex v."""
        if self.directed:
            out_degree = len(self.adjacency_list[v])
            in_degree = sum(1 for u in range(self.n) if self.adjacency[u, v] > 0)
            return in_degree, out_degree
        else:
            return len(self.adjacency_list[v])
    
    def adjacency_matrix(self):
        """Get adjacency matrix."""
        return self.adjacency
    
    def degree_matrix(self):
        """Get degree matrix."""
        D = np.zeros((self.n, self.n))
        for v in range(self.n):
            if self.directed:
                D[v, v] = sum(1 for u in range(self.n) if self.adjacency[u, v] > 0)
            else:
                D[v, v] = len(self.adjacency_list[v])
        return D
    
    def laplacian_matrix(self):
        """Get Laplacian matrix."""
        D = self.degree_matrix()
        return D - self.adjacency
    
    def normalized_laplacian(self):
        """Get normalized Laplacian matrix."""
        D = self.degree_matrix()
        D_sqrt_inv = np.linalg.inv(np.sqrt(D + 1e-10 * np.eye(self.n)))
        return np.eye(self.n) - D_sqrt_inv @ self.adjacency @ D_sqrt_inv

# Example: Graph operations
print("Graph Representations:")

# Create a graph
G = Graph(n_vertices=5, directed=False)

# Add edges
edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
for u, v in edges:
    G.add_edge(u, v)

print(f"Number of vertices: {G.n}")
print(f"Edges: {edges}")

# Degrees
print(f"\nDegrees:")
for v in range(G.n):
    print(f"  Vertex {v}: {G.degree(v)}")

# Matrices
A = G.adjacency_matrix()
D = G.degree_matrix()
L = G.laplacian_matrix()
L_norm = G.normalized_laplacian()

print(f"\nAdjacency matrix:")
print(A)
print(f"\nDegree matrix:")
print(D)
print(f"\nLaplacian matrix:")
print(L)
print(f"\nNormalized Laplacian:")
print(L_norm)
```

## 2. Graph Algorithms

### 2.1 Graph Traversal

**Breadth-First Search (BFS)**: Explores graph level by level.

**Algorithm**:
1. Start from source vertex $s$
2. Use queue to explore neighbors
3. Mark visited vertices
4. Compute shortest path distances

**Time complexity**: $O(|V| + |E|)$

**Depth-First Search (DFS)**: Explores graph by going as deep as possible.

**Algorithm**:
1. Start from source vertex
2. Use stack (recursion) to explore
3. Backtrack when no unvisited neighbors

**Time complexity**: $O(|V| + |E|)$

### 2.2 Shortest Path Algorithms

**Dijkstra's algorithm**: Finds shortest paths from source to all vertices (non-negative weights).

**Algorithm**:
1. Initialize distances: $d(s) = 0$, $d(v) = \infty$ for $v \neq s$
2. Use priority queue to select vertex with minimum distance
3. Relax edges: $d(v) = \min(d(v), d(u) + w(u, v))$
4. Repeat until all vertices processed

**Time complexity**: $O((|V| + |E|) \log |V|)$ with binary heap

**Bellman-Ford**: Handles negative weights, detects negative cycles.

**Time complexity**: $O(|V| \cdot |E|)$

### 2.3 Minimum Spanning Tree

**Kruskal's algorithm**:
1. Sort edges by weight
2. Add edges that don't create cycles
3. Use Union-Find data structure

**Time complexity**: $O(|E| \log |E|)$

**Prim's algorithm**:
1. Start with arbitrary vertex
2. Add minimum weight edge connecting tree to non-tree vertices
3. Use priority queue

**Time complexity**: $O(|E| \log |V|)$

### 2.4 Centrality Measures

**Degree centrality**: $C_D(v) = \frac{d(v)}{|V| - 1}$

**Betweenness centrality**:
$$
C_B(v) = \sum_{s \neq v \neq t} \frac{\sigma_{st}(v)}{\sigma_{st}}
$$
where $\sigma_{st}$ is number of shortest paths from $s$ to $t$, and $\sigma_{st}(v)$ is number passing through $v$.

**Closeness centrality**:
$$
C_C(v) = \frac{|V| - 1}{\sum_{u \neq v} d(v, u)}
$$

**Eigenvector centrality**: Proportional to sum of neighbors' centralities.
$$
C_E(v) = \frac{1}{\lambda} \sum_{u \in N(v)} C_E(u)
$$
where $\lambda$ is largest eigenvalue of adjacency matrix.

```python
import numpy as np
from collections import deque
import heapq

class GraphAlgorithms:
    """
    Graph algorithms implementation.
    """
    
    def __init__(self, graph):
        """
        Initialize with graph object.
        
        Args:
            graph: Graph object
        """
        self.graph = graph
    
    def bfs(self, start):
        """
        Breadth-First Search.
        
        Args:
            start: Starting vertex
        
        Returns:
            distances, predecessors
        """
        n = self.graph.n
        distances = {v: float('inf') for v in range(n)}
        predecessors = {v: None for v in range(n)}
        
        distances[start] = 0
        queue = deque([start])
        
        while queue:
            u = queue.popleft()
            
            for v in self.graph.adjacency_list[u]:
                if distances[v] == float('inf'):
                    distances[v] = distances[u] + 1
                    predecessors[v] = u
                    queue.append(v)
        
        return distances, predecessors
    
    def dfs(self, start, visited=None):
        """
        Depth-First Search.
        
        Args:
            start: Starting vertex
            visited: Set of visited vertices
        
        Returns:
            List of visited vertices in order
        """
        if visited is None:
            visited = set()
        
        visited.add(start)
        order = [start]
        
        for v in self.graph.adjacency_list[start]:
            if v not in visited:
                order.extend(self.dfs(v, visited))
        
        return order
    
    def dijkstra(self, start):
        """
        Dijkstra's shortest path algorithm.
        
        Args:
            start: Starting vertex
        
        Returns:
            distances, predecessors
        """
        n = self.graph.n
        distances = {v: float('inf') for v in range(n)}
        predecessors = {v: None for v in range(n)}
        
        distances[start] = 0
        pq = [(0, start)]
        
        while pq:
            dist_u, u = heapq.heappop(pq)
            
            if dist_u > distances[u]:
                continue
            
            for v in self.graph.adjacency_list[u]:
                weight = self.graph.weights.get((u, v), 1.0)
                new_dist = distances[u] + weight
                
                if new_dist < distances[v]:
                    distances[v] = new_dist
                    predecessors[v] = u
                    heapq.heappush(pq, (new_dist, v))
        
        return distances, predecessors
    
    def betweenness_centrality(self):
        """
        Compute betweenness centrality for all vertices.
        
        Returns:
            Dictionary of centrality values
        """
        n = self.graph.n
        betweenness = {v: 0.0 for v in range(n)}
        
        for s in range(n):
            # BFS from s
            stack = []
            predecessors = {v: [] for v in range(n)}
            sigma = {v: 0 for v in range(n)}
            distance = {v: -1 for v in range(n)}
            
            sigma[s] = 1
            distance[s] = 0
            queue = deque([s])
            
            while queue:
                v = queue.popleft()
                stack.append(v)
                
                for w in self.graph.adjacency_list[v]:
                    if distance[w] < 0:
                        queue.append(w)
                        distance[w] = distance[v] + 1
                    
                    if distance[w] == distance[v] + 1:
                        sigma[w] += sigma[v]
                        predecessors[w].append(v)
            
            # Accumulation
            delta = {v: 0.0 for v in range(n)}
            
            while stack:
                w = stack.pop()
                for v in predecessors[w]:
                    delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
                
                if w != s:
                    betweenness[w] += delta[w]
        
        # Normalize
        for v in range(n):
            if n > 2:
                betweenness[v] *= 2 / ((n - 1) * (n - 2))
        
        return betweenness
    
    def eigenvector_centrality(self, max_iter=100, tol=1e-6):
        """
        Compute eigenvector centrality using power iteration.
        
        Args:
            max_iter: Maximum iterations
            tol: Convergence tolerance
        
        Returns:
            Dictionary of centrality values
        """
        A = self.graph.adjacency_matrix()
        n = self.graph.n
        
        # Initialize with all ones
        x = np.ones(n) / n
        
        for _ in range(max_iter):
            x_new = A @ x
            x_new = x_new / np.linalg.norm(x_new)
            
            if np.linalg.norm(x_new - x) < tol:
                break
            
            x = x_new
        
        # Normalize to [0, 1]
        x = (x - x.min()) / (x.max() - x.min() + 1e-10)
        
        return {v: x[v] for v in range(n)}

# Example: Graph algorithms
print("\nGraph Algorithms:")

# Create a weighted graph
G = Graph(n_vertices=6, directed=False)
edges = [(0, 1, 4), (0, 2, 2), (1, 2, 1), (1, 3, 5),
          (2, 3, 8), (2, 4, 10), (3, 4, 2), (3, 5, 6), (4, 5, 3)]
for u, v, w in edges:
    G.add_edge(u, v, w)

algorithms = GraphAlgorithms(G)

# BFS
distances_bfs, _ = algorithms.bfs(0)
print(f"\nBFS distances from vertex 0:")
for v in range(G.n):
    print(f"  Vertex {v}: {distances_bfs[v]}")

# Dijkstra
distances_dijkstra, _ = algorithms.dijkstra(0)
print(f"\nDijkstra distances from vertex 0:")
for v in range(G.n):
    print(f"  Vertex {v}: {distances_dijkstra[v]:.1f}")

# Centrality measures
betweenness = algorithms.betweenness_centrality()
print(f"\nBetweenness centrality:")
for v in range(G.n):
    print(f"  Vertex {v}: {betweenness[v]:.4f}")

eigenvector = algorithms.eigenvector_centrality()
print(f"\nEigenvector centrality:")
for v in range(G.n):
    print(f"  Vertex {v}: {eigenvector[v]:.4f}")
```

## 3. Spectral Graph Theory

### 3.1 Graph Laplacian Eigenvalues

**Laplacian matrix**: $L = D - A$

**Properties**:
1. **Symmetric positive semidefinite**: $L = L^T \succeq 0$
2. **Zero eigenvalue**: $\lambda_1 = 0$ with eigenvector $\mathbf{1}$
3. **Multiplicity of zero**: Equals number of connected components
4. **Eigenvalue bounds**: $0 = \lambda_1 \leq \lambda_2 \leq \cdots \leq \lambda_n \leq 2d_{\max}$

**Fiedler value**: $\lambda_2$ (second smallest eigenvalue)

**Algebraic connectivity**: Larger $\lambda_2$ means more connected graph.

### 3.2 Spectral Clustering

**Spectral clustering** uses eigenvectors of Laplacian for clustering.

**Algorithm**:
1. Compute Laplacian matrix $L$
2. Find $k$ smallest eigenvectors $u_2, \ldots, u_{k+1}$
3. Form matrix $U = [u_2, \ldots, u_{k+1}]$
4. Cluster rows of $U$ using k-means

**Normalized spectral clustering**: Use normalized Laplacian $\mathcal{L}$.

### 3.3 Graph Fourier Transform

**Graph Fourier transform**:
$$
\hat{f}(l) = \langle f, u_l \rangle = \sum_{i=1}^{n} f(i) u_l(i)
$$
where $u_l$ is eigenvector $l$ of Laplacian.

**Inverse graph Fourier transform**:
$$
f(i) = \sum_{l=1}^{n} \hat{f}(l) u_l(i)
$$

**Graph convolution**:
$$
(g * f)(i) = \sum_{l=1}^{n} \hat{g}(l) \hat{f}(l) u_l(i)
$$

### 3.4 Graph Signal Processing

**Graph signals**: Functions $f: V \to \mathbb{R}$

**Smoothness**: Measured by quadratic form:
$$
S(f) = f^T L f = \sum_{(i,j) \in E} w_{ij}(f(i) - f(j))^2
$$

**Low-pass filtering**: Attenuate high-frequency components (large eigenvalues).

**High-pass filtering**: Attenuate low-frequency components (small eigenvalues).

```python
import numpy as np
from sklearn.cluster import KMeans

class SpectralGraph:
    """
    Spectral graph theory operations.
    """
    
    def __init__(self, graph):
        """
        Initialize with graph object.
        
        Args:
            graph: Graph object
        """
        self.graph = graph
        self.L = graph.laplacian_matrix()
        self.L_norm = graph.normalized_laplacian()
    
    def eigen_decomposition(self, k=None, normalized=False):
        """
        Compute eigendecomposition of Laplacian.
        
        Args:
            k: Number of smallest eigenvalues to compute
            normalized: Use normalized Laplacian
        
        Returns:
            eigenvalues, eigenvectors
        """
        L = self.L_norm if normalized else self.L
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        
        # Sort by eigenvalue
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        if k is not None:
            eigenvalues = eigenvalues[:k]
            eigenvectors = eigenvectors[:, :k]
        
        return eigenvalues, eigenvectors
    
    def spectral_clustering(self, n_clusters, normalized=True):
        """
        Perform spectral clustering.
        
        Args:
            n_clusters: Number of clusters
            normalized: Use normalized Laplacian
        
        Returns:
            Cluster labels
        """
        # Get eigenvectors
        eigenvalues, eigenvectors = self.eigen_decomposition(
            k=n_clusters, normalized=normalized
        )
        
        # Use eigenvectors (skip first eigenvector)
        U = eigenvectors[:, 1:]
        
        # Normalize rows
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(U)
        
        return labels
    
    def graph_fourier_transform(self, signal):
        """
        Compute Graph Fourier Transform.
        
        Args:
            signal: Graph signal (n_vertices,)
        
        Returns:
            GFT coefficients
        """
        eigenvalues, eigenvectors = self.eigen_decomposition()
        return eigenvectors.T @ signal
    
    def inverse_graph_fourier_transform(self, coefficients):
        """
        Compute inverse Graph Fourier Transform.
        
        Args:
            coefficients: GFT coefficients
        
        Returns:
            Reconstructed signal
        """
        eigenvalues, eigenvectors = self.eigen_decomposition()
        return eigenvectors @ coefficients
    
    def graph_filter(self, signal, filter_func):
        """
        Apply graph filter to signal.
        
        Args:
            signal: Input signal
            filter_func: Function h(lambda) defining filter
        
        Returns:
            Filtered signal
        """
        eigenvalues, eigenvectors = self.eigen_decomposition()
        
        # Compute GFT
        signal_hat = eigenvectors.T @ signal
        
        # Apply filter
        filtered_hat = filter_func(eigenvalues) * signal_hat
        
        # Inverse GFT
        return eigenvectors @ filtered_hat
    
    def smoothness(self, signal):
        """
        Compute smoothness of signal.
        
        Args:
            signal: Graph signal
        
        Returns:
            Smoothness value
        """
        return signal @ self.L @ signal

# Example: Spectral graph operations
print("\nSpectral Graph Theory:")

# Create a graph
G = Graph(n_vertices=10, directed=False)
np.random.seed(42)
for i in range(10):
    for j in range(i+1, 10):
        if np.random.random() < 0.3:
            G.add_edge(i, j)

spectral = SpectralGraph(G)

# Eigendecomposition
eigenvalues, eigenvectors = spectral.eigen_decomposition(k=5)
print(f"5 smallest eigenvalues:")
for i, (ev, vec) in enumerate(zip(eigenvalues, eigenvectors.T)):
    print(f"  λ_{i+1} = {ev:.4f}")

# Spectral clustering
labels = spectral.spectral_clustering(n_clusters=3, normalized=True)
print(f"\nSpectral clustering labels:")
for v in range(G.n):
    print(f"  Vertex {v}: Cluster {labels[v]}")

# Graph signal processing
signal = np.random.randn(G.n)
gft = spectral.graph_fourier_transform(signal)
reconstructed = spectral.inverse_graph_fourier_transform(gft)

print(f"\nGraph Fourier Transform:")
print(f"  Original signal norm: {np.linalg.norm(signal):.4f}")
print(f"  GFT norm: {np.linalg.norm(gft):.4f}")
print(f"  Reconstruction error: {np.linalg.norm(signal - reconstructed):.6f}")

# Low-pass filter
def low_pass_filter(lambdas, cutoff=0.5):
    """Low-pass filter."""
    return (lambdas <= cutoff).astype(float)

filtered_signal = spectral.graph_filter(signal, low_pass_filter)
print(f"\nFiltering:")
print(f"  Original smoothness: {spectral.smoothness(signal):.4f}")
print(f"  Filtered smoothness: {spectral.smoothness(filtered_signal):.4f}")
```

## 4. Graph Neural Networks

### 4.1 Message Passing

**Message passing framework**: Update node representations by aggregating information from neighbors.

**General form**:
$$
h_v^{(k)} = \text{UPDATE}^{(k)}\left(h_v^{(k-1)}, \text{AGGREGATE}^{(k)}\left(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\right)\right)
$$

**Common aggregation functions**:
- **Mean**: $\frac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} h_u$
- **Sum**: $\sum_{u \in \mathcal{N}(v)} h_u$
- **Max**: $\max_{u \in \mathcal{N}(v)} h_u$

### 4.2 Graph Convolutional Networks (GCN)

**GCN layer**:
$$
H^{(l+1)} = \sigma\left(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)
$$
where $\tilde{A} = A + I$ includes self-loops.

**Spectral interpretation**: Approximates spectral graph convolution.

### 4.3 Graph Attention Networks (GAT)

**Attention mechanism**:
$$
\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(a^T [Wh_i \| Wh_j]))}{\sum_{k \in \mathcal{N}(i) \cup \{i\}} \exp(\text{LeakyReLU}(a^T [Wh_i \| Wh_k]))}
$$

**Node update**:
$$
h_i' = \sigma\left(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij} Wh_j\right)
$$

**Multi-head attention**: Compute multiple attention heads and concatenate.

### 4.4 GraphSAGE

**GraphSAGE** (Graph SAmple and aggreGatE):
$$
h_v^{(k)} = \sigma\left(W^{(k)} \cdot \text{CONCAT}\left(h_v^{(k-1)}, \text{AGGREGATE}\left(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\right)\right)\right)
$$

**Aggregators**:
- **Mean**: $\frac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} h_u$
- **LSTM**: Apply LSTM to shuffled neighbors
- **Pooling**: Max/mean pooling

```python
import numpy as np

class GCNLayer:
    """
    Graph Convolutional Network layer.
    """
    
    def __init__(self, input_dim, output_dim):
        """
        Initialize GCN layer.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Initialize weights
        self.W = np.random.randn(input_dim, output_dim) * 0.01
    
    def forward(self, X, A):
        """
        Forward pass.
        
        Args:
            X: Node features (n_nodes, input_dim)
            A: Adjacency matrix (n_nodes, n_nodes)
        
        Returns:
            Updated node features
        """
        # Add self-loops
        A_tilde = A + np.eye(A.shape[0])
        
        # Compute degree matrix
        D_tilde = np.diag(np.sum(A_tilde, axis=1))
        D_tilde_inv_sqrt = np.linalg.inv(np.sqrt(D_tilde + 1e-10 * np.eye(A.shape[0])))
        
        # Normalize adjacency matrix
        A_norm = D_tilde_inv_sqrt @ A_tilde @ D_tilde_inv_sqrt
        
        # GCN operation
        H = A_norm @ X @ self.W
        
        # ReLU activation
        H = np.maximum(0, H)
        
        return H

class GraphAttentionLayer:
    """
    Graph Attention Network layer.
    """
    
    def __init__(self, input_dim, output_dim, n_heads=4):
        """
        Initialize GAT layer.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension per head
            n_heads: Number of attention heads
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_heads = n_heads
        
        # Initialize weights
        self.W = np.random.randn(n_heads, input_dim, output_dim) * 0.01
        self.a = np.random.randn(2 * output_dim, 1) * 0.01
    
    def forward(self, X, A):
        """
        Forward pass.
        
        Args:
            X: Node features (n_nodes, input_dim)
            A: Adjacency matrix (n_nodes, n_nodes)
        
        Returns:
            Updated node features
        """
        n_nodes = X.shape[0]
        
        # Transform features for each head
        H = np.zeros((self.n_heads, n_nodes, self.output_dim))
        for head in range(self.n_heads):
            H[head] = X @ self.W[head]
        
        # Compute attention coefficients
        attention = np.zeros((self.n_heads, n_nodes, n_nodes))
        
        for head in range(self.n_heads):
            for i in range(n_nodes):
                for j in range(n_nodes):
                    if A[i, j] > 0 or i == j:
                        # Concatenate features
                        h_concat = np.concatenate([H[head, i], H[head, j]])
                        # Compute attention
                        e_ij = h_concat @ self.a
                        attention[head, i, j] = e_ij[0]
            
            # Softmax over neighbors
            for i in range(n_nodes):
                neighbors = np.where(A[i] > 0)[0]
                attention[head, i, neighbors] = self._softmax(attention[head, i, neighbors])
        
        # Aggregate features
        H_new = np.zeros((self.n_heads, n_nodes, self.output_dim))
        for head in range(self.n_heads):
            for i in range(n_nodes):
                neighbors = np.concatenate([[i], np.where(A[i] > 0)[0]])
                H_new[head, i] = np.sum(
                    attention[head, i, neighbors, np.newaxis] * H[head, neighbors],
                    axis=0
                )
        
        # Concatenate heads
        H_concat = H_new.reshape(n_nodes, -1)
        
        # ReLU activation
        H_concat = np.maximum(0, H_concat)
        
        return H_concat
    
    def _softmax(self, x):
        """Softmax function."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)

# Example: GNN on graph
print("\nGraph Neural Networks:")

# Create a graph
G = Graph(n_vertices=6, directed=False)
edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]
for u, v in edges:
    G.add_edge(u, v)

# Node features
X = np.random.randn(G.n, 4)  # 6 nodes, 4 features
A = G.adjacency_matrix()

print(f"Graph: {G.n} nodes, {len(edges)} edges")
print(f"Node features shape: {X.shape}")

# GCN layer
gcn_layer = GCNLayer(input_dim=4, output_dim=8)
H_gcn = gcn_layer.forward(X, A)
print(f"\nGCN output shape: {H_gcn.shape}")

# GAT layer
gat_layer = GraphAttentionLayer(input_dim=4, output_dim=4, n_heads=2)
H_gat = gat_layer.forward(X, A)
print(f"GAT output shape: {H_gat.shape}")

# Two-layer GCN
gcn_layer2 = GCNLayer(input_dim=8, output_dim=4)
H_gcn2 = gcn_layer2.forward(H_gcn, A)
print(f"Two-layer GCN output shape: {H_gcn2.shape}")
```

## 5. ML/AI Applications

### 5.1 Social Network Analysis

**Community detection**: Spectral clustering, modularity optimization.

**Influence maximization**: Find nodes that maximize spread of information.

**Link prediction**: Predict missing edges using graph embeddings.

### 5.2 Knowledge Graphs

**Knowledge graph completion**: Predict missing relations using tensor factorization.

**Embedding methods**: TransE, DistMult, ComplEx.

**Applications**: Question answering, recommendation, semantic search.

### 5.3 Recommendation Systems

**Collaborative filtering**: User-item interaction graphs.

**Graph-based recommendation**: Random walks, node2vec.

**Session-based recommendation**: Sequential graph models.

### 5.4 Molecular Graphs

**Molecular property prediction**: GNNs on molecular graphs.

**Drug discovery**: Graph-based models for molecule generation.

**Protein-protein interaction**: Graph neural networks for biological networks.

```python
import numpy as np

class Node2Vec:
    """
    Node2Vec: Scalable feature learning for networks.
    """
    
    def __init__(self, graph, embed_dim=128, walk_length=80, 
                 num_walks=10, p=1, q=1):
        """
        Initialize Node2Vec.
        
        Args:
            graph: Graph object
            embed_dim: Embedding dimension
            walk_length: Length of random walk
            num_walks: Number of walks per node
            p: Return parameter
            q: In-out parameter
        """
        self.graph = graph
        self.embed_dim = embed_dim
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p
        self.q = q
    
    def random_walk(self, start_node):
        """
        Perform biased random walk.
        
        Args:
            start_node: Starting node
        
        Returns:
            List of visited nodes
        """
        walk = [start_node]
        prev_node = None
        
        for _ in range(self.walk_length - 1):
            curr_node = walk[-1]
            neighbors = self.graph.adjacency_list[curr_node]
            
            if not neighbors:
                break
            
            # Compute transition probabilities
            probs = []
            for next_node in neighbors:
                if prev_node is None:
                    prob = 1.0 / self.p
                elif next_node == prev_node:
                    prob = 1.0
                elif self.graph.adjacency[prev_node, next_node] > 0:
                    prob = 1.0 / self.q
                else:
                    prob = 1.0
                probs.append(prob)
            
            # Normalize
            probs = np.array(probs)
            probs = probs / np.sum(probs)
            
            # Sample next node
            next_node = np.random.choice(neighbors, p=probs)
            walk.append(next_node)
            prev_node = curr_node
        
        return walk
    
    def generate_walks(self):
        """Generate all random walks."""
        walks = []
        for node in range(self.graph.n):
            for _ in range(self.num_walks):
                walk = self.random_walk(node)
                walks.append(walk)
        return walks
    
    def train(self, walks, window_size=5, learning_rate=0.025, epochs=5):
        """
        Train embeddings using Skip-gram.
        
        Args:
            walks: List of random walks
            window_size: Context window size
            learning_rate: Learning rate
            epochs: Number of training epochs
        
        Returns:
            Node embeddings
        """
        # Initialize embeddings
        embeddings = np.random.randn(self.graph.n, self.embed_dim) * 0.01
        
        for epoch in range(epochs):
            for walk in walks:
                for i, center in enumerate(walk):
                    # Get context
                    start = max(0, i - window_size)
                    end = min(len(walk), i + window_size + 1)
                    context = walk[start:i] + walk[i+1:end]
                    
                    # Update embeddings
                    for context_node in context:
                        # Positive example
                        pos_grad = embeddings[context_node] - embeddings[center]
                        embeddings[center] += learning_rate * pos_grad
                        
                        # Negative sampling (simplified)
                        neg_node = np.random.randint(0, self.graph.n)
                        neg_grad = embeddings[neg_node] - embeddings[center]
                        embeddings[center] -= learning_rate * neg_grad
            
            learning_rate *= 0.9  # Decay learning rate
        
        return embeddings

# Example: Node2Vec
print("\nNode2Vec for Graph Embeddings:")

# Create a graph
G = Graph(n_vertices=8, directed=False)
edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), 
          (4, 5), (5, 6), (6, 7), (5, 7)]
for u, v in edges:
    G.add_edge(u, v)

# Train Node2Vec
node2vec = Node2Vec(G, embed_dim=16, walk_length=20, num_walks=5)
walks = node2vec.generate_walks()
embeddings = node2vec.train(walks, window_size=3, epochs=10)

print(f"Graph: {G.n} nodes, {len(edges)} edges")
print(f"Number of walks: {len(walks)}")
print(f"Embedding shape: {embeddings.shape}")

# Compute similarity between nodes
def cosine_similarity(a, b):
    """Compute cosine similarity."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

print(f"\nNode similarities:")
for i in range(min(4, G.n)):
    for j in range(i+1, min(4, G.n)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        print(f"  Nodes {i} and {j}: {sim:.4f}")
```

## 6. Summary and Key Takeaways

### Key Concepts

1. **Graph Representations**: Multiple ways to represent graphs (adjacency matrix, adjacency list) with different trade-offs.

2. **Graph Algorithms**: Fundamental algorithms for traversal, shortest paths, and centrality measures.

3. **Spectral Graph Theory**: Uses eigenvalues and eigenvectors of graph Laplacian for analysis and clustering.

4. **Graph Neural Networks**: Message passing frameworks for learning on graph-structured data.

5. **Graph Embeddings**: Low-dimensional representations preserving graph structure.

### ML/AI Applications

- **Social Network Analysis**: Community detection, influence maximization, link prediction
- **Knowledge Graphs**: Relation prediction, entity embeddings, question answering
- **Recommendation Systems**: Collaborative filtering, session-based recommendations
- **Molecular Property Prediction**: GNNs for drug discovery and chemistry
- **Traffic Prediction**: Spatio-temporal graph networks for transportation

### Next Steps

- Study **Tensor Calculus** for higher-order graph representations
- Explore **Advanced Linear Algebra** for spectral methods
- Learn **Bayesian Inference** for probabilistic graph models
- Investigate **Advanced Optimization** for graph-based optimization

## References

1. **Diestel**, "Graph Theory" - Classic graph theory textbook
2. **Chung**, "Spectral Graph Theory" - Spectral methods
3. **Kipf, Welling**, "Semi-Supervised Classification with Graph Convolutional Networks" - GCNs
4. **Veličković et al.**, "Graph Attention Networks" - GAT
5. **Grover, Leskovec**, "node2vec: Scalable Feature Learning for Networks" - Graph embeddings

## Related Topics

- [`Advanced Linear Algebra`](./adv-advanced-linear-algebra.md) - Spectral methods
- [`Tensor Calculus`](./adv-tensor-calculus.md) - Higher-order graph structures
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Graph optimization
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Probabilistic graph models
- [`Manifold Learning`](./adv-manifold-learning.md) - Graph-based manifold learning
