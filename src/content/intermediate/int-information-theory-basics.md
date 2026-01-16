---
title: "Information Theory Basics"
description: "Fundamental concepts of information theory applied to ML, including entropy and mutual information."
readingTime: "4 hours"
prerequisites: "Probability Distributions"
---

# Information Theory Basics

## Introduction

Information theory quantifies information, uncertainty, and complexity. In machine learning and AI, these concepts are crucial for:

- Designing loss functions (cross-entropy)
- Feature selection using mutual information
- Understanding model capacity
- Building decision trees and random forests
- Variational autoencoders and generative models
- Measuring similarity between distributions

This topic covers entropy, mutual information, KL divergence, and their applications in ML algorithms.

## Entropy

### Shannon Entropy

**Definition**: Measure of uncertainty or information content of random variable.

$$H(X) = -\sum_{x \in \mathcal{X}} P(X = x) \log P(X = x)$$

**Units**: Bits (if using $\log_2$), nats (if using $\ln$).

**Properties**:
1. $H(X) \geq 0$ (non-negative)
2. $H(X) = 0$ iff $X$ is deterministic
3. $H(X) \leq \log |\mathcal{X}|$ (maximum for uniform distribution)

**Example**: Fair coin flip

$$H(X) = -[0.5 \log 0.5 + 0.5 \log 0.5] = 1 \text{ bit}$$

**Example**: Biased coin (P(heads) = 0.9)

$$H(X) = -[0.9 \log 0.9 + 0.1 \log 0.1] \approx 0.47 \text{ bits}$$

Less entropy = less uncertainty.

### Joint Entropy

**Definition**: Entropy of multiple random variables.

$$H(X, Y) = -\sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} P(X = x, Y = y) \log P(X = x, Y = y)$$

**Interpretation**: Total uncertainty in joint distribution.

### Conditional Entropy

**Definition**: Uncertainty in $X$ given knowledge of $Y$.

$$H(X | Y) = -\sum_{y \in \mathcal{Y}} P(Y = y) \sum_{x \in \mathcal{X}} P(X = x | Y = y) \log P(X = x | Y = y)$$

**Properties**:
- $H(X | Y) \leq H(X)$ (conditioning reduces uncertainty)
- $H(X | Y) = 0$ if $X$ is deterministic function of $Y$

**Chain Rule**:

$$H(X, Y) = H(Y) + H(X | Y) = H(X) + H(Y | X)$$

### ML Application**: Decision Trees

**Information Gain**: Reduction in entropy after splitting.

$$IG(D, A) = H(D) - \sum_{v \in \text{values}(A)} \frac{|D_v|}{|D|} H(D_v)$$

Where:
- $D$ is dataset
- $A$ is attribute
- $D_v$ is subset where $A = v$

Decision trees split on attribute with maximum information gain.

## Mutual Information

### Definition

**Mutual Information**: Information shared between $X$ and $Y$.

$$I(X; Y) = H(X) - H(X | Y) = H(Y) - H(Y | X)$$

**Alternative Form**:

$$I(X; Y) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} P(X = x, Y = y) \log \frac{P(X = x, Y = y)}{P(X = x)P(Y = y)}$$

**Properties**:
1. $I(X; Y) \geq 0$ (non-negative)
2. $I(X; Y) = 0$ iff $X$ and $Y$ are independent
3. $I(X; Y) = I(Y; X)$ (symmetric)
4. $I(X; Y) \leq \min(H(X), H(Y))$

**Example**: Two correlated coins

If $P(X=1, Y=1) = P(X=0, Y=0) = 0.4$ and $P(X=1, Y=0) = P(X=0, Y=1) = 0.1$:

$$I(X; Y) \approx 0.12 \text{ bits}$$

### ML Application**: Feature Selection

**Mutual Information Filter**: Select features with highest mutual information with target.

```python
# Pseudocode
for feature in features:
    mi = mutual_information(feature, target)
    if mi > threshold:
        selected_features.append(feature)
```

Advantages:
- Captures non-linear relationships
- Model-agnostic
- Handles categorical and continuous features

## Kullback-Leibler (KL) Divergence

### Definition

**KL Divergence**: Measure of difference between two probability distributions.

$$D_{KL}(P || Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}$$

**Properties**:
1. $D_{KL}(P || Q) \geq 0$ (non-negative)
2. $D_{KL}(P || Q) = 0$ iff $P(x) = Q(x)$ for all $x$
3. $D_{KL}(P || Q) \neq D_{KL}(Q || P)$ (not symmetric)

**Interpretation**: Information lost when $Q$ is used to approximate $P$.

**Example**: Approximating fair coin with biased coin

$$P = [0.5, 0.5], \quad Q = [0.9, 0.1]$$

$$D_{KL}(P || Q) = 0.5 \log \frac{0.5}{0.9} + 0.5 \log \frac{0.5}{0.1} \approx 0.74 \text{ bits}$$

### ML Application**: Variational Inference

**Variational Approximation**: Approximate complex posterior $P(\theta | \mathcal{D})$ with simpler distribution $Q(\theta)$.

**Objective**: Minimize KL divergence.

$$Q^* = \arg\min_{Q} D_{KL}(Q || P)$$

Used in:
- Variational Autoencoders (VAEs)
- Variational Bayes
- Mean field approximations

## Cross-Entropy

### Definition

**Cross-Entropy**: Expected number of bits needed to encode data from distribution $P$ using code optimized for $Q$.

$$H(P, Q) = -\sum_{x} P(x) \log Q(x)$$

**Properties**:
- $H(P, Q) \geq H(P)$ (cross-entropy $\geq$ entropy)
- $H(P, Q) = H(P) + D_{KL}(P || Q)$

**Example**: True distribution $P = [0.5, 0.5]$, predicted $Q = [0.9, 0.1]$

$$H(P, Q) = -[0.5 \log 0.9 + 0.5 \log 0.1] \approx 0.97 \text{ bits}$$

### ML Application**: Cross-Entropy Loss

**Classification Loss**:

$$L(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{i=1}^n y_i \log \hat{y}_i + (1-y_i) \log(1-\hat{y}_i)$$

Where:
- $y_i \in \{0, 1\}$ is true label
- $\hat{y}_i = P(y_i = 1 | \mathbf{x}_i)$ is predicted probability

**Binary Cross-Entropy**:

$$L = -[y \log \hat{y} + (1-y) \log(1-\hat{y})]$$

**Categorical Cross-Entropy**:

$$L = -\sum_{i=1}^n \sum_{c=1}^C y_{ic} \log \hat{y}_{ic}$$

Where $C$ is number of classes.

**Advantages**:
- Penalizes confident wrong predictions heavily
- Works well with gradient descent
- Standard loss for classification

## Relative Entropy

### Definition

**Relative Entropy**: Cross-entropy between distribution and itself.

$$H(P, P) = -\sum_{x} P(x) \log P(x) = H(P)$$

**Relationship**:

$$H(P, Q) = H(P) + D_{KL}(P || Q)$$

This shows cross-entropy = entropy + KL divergence.

## Information Gain

### Definition

**Information Gain**: Reduction in entropy after observing variable.

$$IG(X; Y) = H(Y) - H(Y | X)$$

**Alternative Form**:

$$IG(X; Y) = H(Y) + H(X) - H(X, Y)$$

**Properties**:
- $IG(X; Y) \geq 0$
- $IG(X; Y) = 0$ iff $X$ and $Y$ are independent
- $IG(X; Y) = I(X; Y)$ (equals mutual information)

### ML Application**: Decision Trees

**Splitting Criterion**: Choose attribute with maximum information gain.

**Process**:
1. Compute entropy of target $H(Y)$
2. For each attribute, compute conditional entropy $H(Y | X)$
3. Compute information gain $IG(X; Y) = H(Y) - H(Y | X)$
4. Split on attribute with maximum $IG(X; Y)$

**Example**: ID3 algorithm uses information gain for building decision trees.

## Channel Capacity

### Definition

**Channel Capacity**: Maximum rate information can be transmitted reliably.

$$C = \max_{P(X)} I(X; Y)$$

Where $X$ is input, $Y$ is output of noisy channel.

**Binary Symmetric Channel**:

Input $X \in \{0, 1\}$, output $Y \in \{0, 1\}$

$$P(Y = X | X) = 1 - p, \quad P(Y \neq X | X) = p$$

$$C = 1 - H_b(p)$$

Where $H_b(p)$ is binary entropy function.

### ML Application**: Bottleneck Methods

**Information Bottleneck**: Compress information while preserving relevant information.

$$\min_{q(Y|X), \hat{X}} I(X; \hat{X}) + \beta I(Y; \hat{X})$$

Where $\beta$ controls tradeoff between compression and preservation.

## ML/AI Applications

### Cross-Entropy Loss in Classification

**Neural Network Training**:

```python
# Pseudocode
def cross_entropy_loss(y_true, y_pred):
    return -np.mean(y_true * np.log(y_pred) + 
                   (1 - y_true) * np.log(1 - y_pred))

# Training loop
for epoch in range(epochs):
    y_pred = model.forward(X_train)
    loss = cross_entropy_loss(y_train, y_pred)
    gradients = model.backward(y_train, y_pred)
    model.update(gradients, learning_rate)
```

**Advantages**:
- Well-suited for probability outputs
- Gradient-friendly
- Penalizes overconfident wrong predictions

### Mutual Information for Feature Selection

**Filter Method**: Rank features by mutual information with target.

```python
# Pseudocode
def mutual_information(X, y, n_bins=10):
    """Compute mutual information between feature X and target y"""
    # Discretize continuous variables
    X_binned = pd.cut(X, bins=n_bins, labels=False)
    y_binned = pd.cut(y, bins=n_bins, labels=False)
    
    # Compute joint and marginal distributions
    joint_dist = pd.crosstab(X_binned, y_binned, normalize=True)
    marginal_X = joint_dist.sum(axis=1)
    marginal_y = joint_dist.sum(axis=0)
    
    # Compute mutual information
    mi = 0
    for i in range(joint_dist.shape[0]):
        for j in range(joint_dist.shape[1]):
            if joint_dist.iloc[i, j] > 0:
                mi += joint_dist.iloc[i, j] * np.log(
                    joint_dist.iloc[i, j] / (marginal_X[i] * marginal_y[j]))
    
    return mi

# Feature selection
selected_features = []
for feature in features:
    mi = mutual_information(X[:, feature_idx], y)
    if mi > threshold:
        selected_features.append(feature)
```

### KL Divergence in VAEs

**Variational Autoencoder**: Approximate posterior with Gaussian.

**Loss Function**:

$$L = \text{Reconstruction Loss} + \beta \cdot D_{KL}(N(\boldsymbol{\mu}, \boldsymbol{\Sigma}) || N(\mathbf{0}, \mathbf{I}))$$

Where:
- Reconstruction loss: Measures how well decoder reconstructs input
- KL term: Regularizes latent space to be close to standard normal

**Implementation**:

```python
# Pseudocode
def vae_loss(x_recon, x, z_mu, z_logvar, beta=1.0):
    # Reconstruction loss (binary cross-entropy)
    recon_loss = binary_cross_entropy(x_recon, x)
    
    # KL divergence between encoder and prior
    kl_loss = -0.5 * torch.sum(1 + z_logvar - z_mu.pow(2) - z_logvar.exp())
    
    return recon_loss + beta * kl_loss
```

### Decision Trees with Information Gain

**ID3 Algorithm**: Build tree using information gain.

```python
# Pseudocode
class DecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
    
    def entropy(self, y):
        """Compute entropy of target"""
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return -np.sum(probabilities * np.log2(probabilities))
    
    def information_gain(self, X, y, feature_idx):
        """Compute information gain for feature"""
        # Parent entropy
        parent_entropy = self.entropy(y)
        
        # Child entropies after split
        values = np.unique(X[:, feature_idx])
        child_entropies = []
        child_weights = []
        
        for value in values:
            mask = X[:, feature_idx] == value
            child_y = y[mask]
            child_entropies.append(self.entropy(child_y))
            child_weights.append(len(child_y) / len(y))
        
        # Weighted average of child entropies
        child_entropy = np.sum(np.array(child_entropies) * np.array(child_weights))
        
        # Information gain
        return parent_entropy - child_entropy
    
    def find_best_split(self, X, y):
        """Find best feature to split on"""
        best_gain = -np.inf
        best_feature = None
        
        for feature_idx in range(X.shape[1]):
            gain = self.information_gain(X, y, feature_idx)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
        
        return best_feature
    
    def build_tree(self, X, y, depth=0):
        """Recursively build decision tree"""
        # Stopping criteria
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return {'class': np.bincount(y).argmax()}
        
        # Find best split
        best_feature = self.find_best_split(X, y)
        
        if best_feature is None:
            return {'class': np.bincount(y).argmax()}
        
        # Create node
        tree = {'feature': best_feature, 'children': []}
        
        # Split data and build children
        for value in np.unique(X[:, best_feature]):
            mask = X[:, best_feature] == value
            tree['children'].append(
                self.build_tree(X[mask], y[mask], depth + 1)
            )
        
        return tree
```

### Information Bottleneck

**Dimensionality Reduction**: Compress while preserving information.

**Objective**:

$$\min_{q(Y|X), \hat{X}} I(X; \hat{X}) + \beta I(Y; \hat{X})$$

Where:
- $I(X; \hat{X})$: Information loss due to compression
- $I(Y; \hat{X})$: Information preserved about target $Y$

**Applications**:
- Feature selection
- Dimensionality reduction
- Understanding neural network representations

## Code Examples

### Python: Entropy and Information Gain

```python
import numpy as np
from collections import Counter

def entropy(y):
    """Compute Shannon entropy of target variable"""
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return -np.sum(probabilities * np.log2(probabilities))

def joint_entropy(X, y):
    """Compute joint entropy of X and y"""
    # Create joint distribution
    joint = list(zip(X, y))
    _, joint_counts = np.unique(joint, return_counts=True, axis=0)
    joint_probs = joint_counts / len(joint)
    
    return -np.sum(joint_probs * np.log2(joint_probs))

def conditional_entropy(X, y):
    """Compute conditional entropy H(Y|X)"""
    # H(Y|X) = H(X,Y) - H(X)
    return joint_entropy(X, y) - entropy(X)

def mutual_information(X, y):
    """Compute mutual information I(X;Y)"""
    return entropy(y) - conditional_entropy(X, y)

def information_gain(X, y, feature_idx):
    """Compute information gain for feature"""
    # IG(Y, X) = H(Y) - H(Y|X)
    return entropy(y) - conditional_entropy(X[:, feature_idx], y)

print("Entropy and Information Gain:")

# Example: Binary classification
y = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
X = np.array([
    [0, 1, 1, 0, 1, 0, 0, 1, 1, 0],  # Feature 1
    [1, 0, 0, 1, 0, 1, 1, 0, 0, 1]   # Feature 2
]).T

print(f"Target y: {y}")
print(f"Features X:\n{X}")

# Compute entropy
H_y = entropy(y)
print(f"\nEntropy H(Y): {H_y:.4f} bits")

# Compute mutual information for each feature
for i in range(X.shape[0]):
    mi = mutual_information(X[i, :], y)
    ig = information_gain(X[i, :], y, i)
    print(f"Feature {i+1}: MI = {mi:.4f}, IG = {ig:.4f}")

# Best feature for split
best_feature = np.argmax([mutual_information(X[i, :], y) for i in range(X.shape[0])])
print(f"\nBest feature to split on: Feature {best_feature+1}")
```

### Python: KL Divergence

```python
import numpy as np

def kl_divergence(p, q, epsilon=1e-10):
    """Compute KL divergence D(P||Q)"""
    # Ensure no zeros in q to avoid log(0)
    q = np.maximum(q, epsilon)
    return np.sum(p * np.log(p / q))

def entropy(p):
    """Compute Shannon entropy"""
    p = np.maximum(p, 1e-10)
    return -np.sum(p * np.log(p))

def cross_entropy(p, q):
    """Compute cross-entropy H(P,Q)"""
    q = np.maximum(q, 1e-10)
    return -np.sum(p * np.log(q))

print("KL Divergence and Cross-Entropy:")

# Example: Approximating fair coin with biased coin
p = np.array([0.5, 0.5])  # True distribution (fair coin)
q = np.array([0.9, 0.1])  # Approximation (biased coin)

print(f"Distribution P (fair coin): {p}")
print(f"Distribution Q (biased coin): {q}")

# Compute KL divergence
kl = kl_divergence(p, q)
print(f"\nKL Divergence D(P||Q): {kl:.4f} bits")

# Verify relationship: H(P,Q) = H(P) + D_KL(P||Q)
H_p = entropy(p)
H_pq = cross_entropy(p, q)
print(f"H(P): {H_p:.4f} bits")
print(f"H(P,Q): {H_pq:.4f} bits")
print(f"H(P) + D_KL(P||Q): {H_p + kl:.4f} bits")
print(f"Verification: {np.isclose(H_pq, H_p + kl, atol=1e-6)}")

# Symmetric KL divergence
kl_qp = kl_divergence(q, p)
print(f"\nKL Divergence D(Q||P): {kl_qp:.4f} bits")
print(f"Symmetric? {np.isclose(kl, kl_qp, atol=1e-6)}")

# Example: Multiple distributions
distributions = [
    np.array([0.5, 0.5]),  # Uniform
    np.array([0.7, 0.3]),  # Skewed
    np.array([0.9, 0.1]),  # Very skewed
]

print(f"\nKL Divergence Matrix:")
print(f"{'':>10} {'Uniform':>10} {'Skewed':>10} {'Very Skewed':>10}")
print("-" * 50)

for i, dist in enumerate(distributions):
    row = []
    for j, other_dist in enumerate(distributions):
        if i != j:
            kl = kl_divergence(dist, other_dist)
            row.append(f"{kl:.4f}")
        else:
            row.append("0.0000")
    print(f"Dist {i+1:8d} | {' | '.join(row)}")
```

### Python: Cross-Entropy Loss

```python
import numpy as np

def binary_cross_entropy(y_true, y_pred, epsilon=1e-10):
    """Binary cross-entropy loss"""
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + 
                   (1 - y_true) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true, y_pred, epsilon=1e-10):
    """Categorical cross-entropy loss"""
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

print("Cross-Entropy Loss:")

# Example: Binary classification
np.random.seed(42)
n_samples = 100
y_true = np.random.randint(0, 2, n_samples)
y_pred_good = np.random.uniform(0.1, 0.9, n_samples)  # Good predictions
y_pred_bad = np.random.uniform(0.1, 0.9, n_samples)   # Random predictions

print(f"True labels: {y_true}")
print(f"Good predictions: {np.round(y_pred_good, 2)}")
print(f"Bad predictions: {np.round(y_pred_bad, 2)}")

# Compute losses
loss_good = binary_cross_entropy(y_true, y_pred_good)
loss_bad = binary_cross_entropy(y_true, y_pred_bad)

print(f"\nBinary Cross-Entropy:")
print(f"Good predictions loss: {loss_good:.4f}")
print(f"Bad predictions loss: {loss_bad:.4f}")

# Example: Multi-class classification
n_classes = 3
y_true_onehot = np.eye(n_classes)[np.random.randint(0, n_classes, n_samples)]
y_pred_good = np.random.dirichlet(np.ones(n_classes), n_samples)
y_pred_bad = np.random.dirichlet(np.ones(n_classes), n_samples)

print(f"\nMulti-class:")
print(f"True labels (one-hot):\n{y_true_onehot[:5]}")
print(f"Good predictions:\n{np.round(y_pred_good[:5], 3)}")
print(f"Bad predictions:\n{np.round(y_pred_bad[:5], 3)}")

loss_good = categorical_cross_entropy(y_true_onehot, y_pred_good)
loss_bad = categorical_cross_entropy(y_true_onehot, y_pred_bad)

print(f"\nCategorical Cross-Entropy:")
print(f"Good predictions loss: {loss_good:.4f}")
print(f"Bad predictions loss: {loss_bad:.4f}")

# Gradient computation
def binary_cross_entropy_grad(y_true, y_pred, epsilon=1e-10):
    """Gradient of binary cross-entropy"""
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / len(y_true)

grad = binary_cross_entropy_grad(y_true[:5], y_pred_good[:5])
print(f"\nGradient (first 5 samples): {grad}")
```

### Python: Feature Selection with Mutual Information

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names

print("Feature Selection with Mutual Information:")

# Compute mutual information for each feature
mi_scores = mutual_info_classif(X, y, random_state=42)

print(f"\nMutual Information Scores:")
for i, (name, score) in enumerate(zip(feature_names, mi_scores)):
    print(f"{name:<20} | {score:.4f}")

# Select top k features
k = 2
top_k_indices = np.argsort(mi_scores)[-k:]
selected_features = X[:, top_k_indices]
selected_feature_names = [feature_names[i] for i in top_k_indices]

print(f"\nTop {k} features:")
for i, name in enumerate(selected_feature_names):
    print(f"{i+1}. {name}")

# Compare performance with all features vs selected features
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# All features
model_all = GaussianNB()
model_all.fit(X_train, y_train)
y_pred_all = model_all.predict(X_test)
accuracy_all = accuracy_score(y_test, y_pred_all)

# Selected features
X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(
    selected_features, y, test_size=0.3, random_state=42
)

model_sel = GaussianNB()
model_sel.fit(X_train_sel, y_train_sel)
y_pred_sel = model_sel.predict(X_test_sel)
accuracy_sel = accuracy_score(y_test_sel, y_pred_sel)

print(f"\nPerformance Comparison:")
print(f"All features ({X.shape[1]}): Accuracy = {accuracy_all:.4f}")
print(f"Selected features ({k}): Accuracy = {accuracy_sel:.4f}")
print(f"Accuracy drop: {(accuracy_all - accuracy_sel):.4f}")
```

### Python: Information Bottleneck

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def mutual_information(X, Y, n_bins=10):
    """Compute mutual information between X and Y"""
    # Discretize continuous variables
    X_binned = np.digitize(X, bins=n_bins)
    Y_binned = np.digitize(Y, bins=n_bins)
    
    # Compute joint distribution
    joint = np.zeros((n_bins, n_bins))
    for i in range(len(X)):
        joint[X_binned[i], Y_binned[i]] += 1
    
    joint = joint / len(X)
    
    # Compute marginal distributions
    p_X = np.sum(joint, axis=1)
    p_Y = np.sum(joint, axis=0)
    
    # Compute mutual information
    mi = 0
    for i in range(n_bins):
        for j in range(n_bins):
            if joint[i, j] > 0:
                mi += joint[i, j] * np.log2(joint[i, j] / (p_X[i] * p_Y[j]))
    
    return mi

print("Information Bottleneck:")

# Generate sample data
np.random.seed(42)
X, y = make_classification(n_samples=500, n_features=10, n_informative=3,
                       n_redundant=0, n_clusters_per_class=1,
                       random_state=42)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Data: n={X.shape[0]}, features={X.shape[1]}")
print(f"Informative features: 3, Redundant features: 7")

# Compute mutual information for each feature
mi_scores = [mutual_information(X_scaled[:, i], y) for i in range(X_scaled.shape[1])]

print(f"\nMutual Information Scores:")
for i, score in enumerate(mi_scores):
    print(f"Feature {i+1:2d}: {score:.4f}")

# Information bottleneck: compress while preserving information
# Select features with highest mutual information
k = 3
top_indices = np.argsort(mi_scores)[-k:]
X_compressed = X_scaled[:, top_indices]

print(f"\nCompressed representation:")
print(f"Selected features: {top_indices + 1}")
print(f"Original dimensionality: {X_scaled.shape[1]}")
print(f"Compressed dimensionality: {k}")

# Train classifier on original and compressed data
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

model_orig = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=42)
model_orig.fit(X_train, y_train)
y_pred_orig = model_orig.predict(X_test)
accuracy_orig = accuracy_score(y_test, y_pred_orig)

X_train_comp, X_test_comp, y_train_comp, y_test_comp = train_test_split(
    X_compressed, y, test_size=0.3, random_state=42
)

model_comp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=42)
model_comp.fit(X_train_comp, y_train_comp)
y_pred_comp = model_comp.predict(X_test_comp)
accuracy_comp = accuracy_score(y_test_comp, y_pred_comp)

print(f"\nPerformance Comparison:")
print(f"Original ({X_scaled.shape[1]} features): Accuracy = {accuracy_orig:.4f}")
print(f"Compressed ({k} features): Accuracy = {accuracy_comp:.4f}")
print(f"Information preserved: {accuracy_comp / accuracy_orig:.4f}")
```

### Python: Decision Tree with Information Gain

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class InformationGainDecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    def entropy(self, y):
        """Compute entropy"""
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return -np.sum(probabilities * np.log2(probabilities))
    
    def information_gain(self, X, y, feature_idx):
        """Compute information gain for feature"""
        parent_entropy = self.entropy(y)
        
        values = np.unique(X[:, feature_idx])
        child_entropies = []
        child_weights = []
        
        for value in values:
            mask = X[:, feature_idx] == value
            child_y = y[mask]
            child_entropies.append(self.entropy(child_y))
            child_weights.append(len(child_y) / len(y))
        
        child_entropy = np.sum(np.array(child_entropies) * np.array(child_weights))
        
        return parent_entropy - child_entropy
    
    def find_best_split(self, X, y):
        """Find best feature to split on"""
        best_gain = -np.inf
        best_feature = None
        
        for feature_idx in range(X.shape[1]):
            gain = self.information_gain(X, y, feature_idx)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
        
        return best_feature, best_gain
    
    def build_tree(self, X, y, depth=0):
        """Recursively build tree"""
        # Stopping criteria
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return {'class': np.bincount(y).argmax()}
        
        # Find best split
        best_feature, best_gain = self.find_best_split(X, y)
        
        if best_feature is None:
            return {'class': np.bincount(y).argmax()}
        
        # Create node
        tree = {'feature': best_feature, 'gain': best_gain, 'children': []}
        
        # Split data and build children
        for value in np.unique(X[:, best_feature]):
            mask = X[:, best_feature] == value
            tree['children'].append(
                self.build_tree(X[mask], y[mask], depth + 1)
            )
        
        return tree
    
    def fit(self, X, y):
        """Fit decision tree"""
        self.tree = self.build_tree(X, y)
        return self
    
    def predict(self, X):
        """Make predictions"""
        predictions = []
        for sample in X:
            node = self.tree
            while 'feature' in node:
                feature_val = sample[node['feature']]
                found = False
                for child in node['children']:
                    if 'class' in child:
                        found = True
                        break
                if not found:
                    # Find matching child
                    for child in node['children']:
                        if 'class' in child:
                            node = child
                            break
                else:
                    node = child
            predictions.append(node['class'])
        return np.array(predictions)

print("Decision Tree with Information Gain:")

# Generate sample data
np.random.seed(42)
X, y = make_classification(n_samples=200, n_features=4, n_informative=2,
                       n_redundant=0, n_clusters_per_class=2,
                       random_state=42)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"Data: n={X.shape[0]}, features={X.shape[1]}")

# Train decision tree
tree = InformationGainDecisionTree(max_depth=3, min_samples_split=10)
tree.fit(X_train, y_train)

# Make predictions
y_pred = tree.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.4f}")

# Visualize tree structure (simplified)
def print_tree(node, depth=0):
    """Print tree structure"""
    if 'class' in node:
        print("  " * depth + f"Class: {node['class']}")
    else:
        print("  " * depth + f"Feature {node['feature']} (Gain: {node['gain']:.4f})")
        for child in node['children']:
            print_tree(child, depth + 1)

print(f"\nTree Structure:")
print_tree(tree.tree)
```

## Summary

### Key Takeaways

1. **Entropy**: $H(X) = -\sum P(X=x) \log P(X=x)$. Measures uncertainty. Higher = more uncertain.

2. **Joint Entropy**: $H(X,Y)$. Total uncertainty in joint distribution.

3. **Conditional Entropy**: $H(X|Y) = H(X,Y) - H(Y)$. Uncertainty in $X$ given $Y$.

4. **Mutual Information**: $I(X;Y) = H(X) - H(X|Y)$. Information shared between variables. Zero if independent.

5. **KL Divergence**: $D_{KL}(P||Q) = \sum P(x) \log \frac{P(x)}{Q(x)}$. Measures difference between distributions.

6. **Cross-Entropy**: $H(P,Q) = -\sum P(x) \log Q(x)$. Expected encoding length using $Q$ for $P$.

7. **Information Gain**: $IG(X;Y) = H(Y) - H(Y|X)$. Reduction in entropy. Used in decision trees.

8. **Relationship**: $H(P,Q) = H(P) + D_{KL}(P||Q)$. Cross-entropy = entropy + KL divergence.

9. **ML Applications**:
    - Cross-entropy loss for classification
    - Mutual information for feature selection
    - KL divergence in variational inference
    - Information gain in decision trees
    - Information bottleneck for dimensionality reduction

### Related Topics

- **Probability Distributions**: Foundation for information theory
- **Statistical Inference**: Estimating distributions from data
- **Bayesian Inference**: KL divergence in variational methods
- **Regression Analysis**: Loss functions and model evaluation

### Practice Problems

1. Compute entropy of fair coin and biased coin with $P(\text{heads}) = 0.9$.

2. Show that mutual information $I(X;Y) = 0$ iff $X$ and $Y$ are independent.

3. Compute KL divergence between uniform distribution $U[0,1]$ and normal distribution $N(0.5, 0.1)$.

4. Derive relationship $H(P,Q) = H(P) + D_{KL}(P||Q)$.

5. Implement information gain-based feature selection from scratch.

6. Design a simple decision tree using information gain splitting criterion.

### References

- "Elements of Information Theory" by Thomas M. Cover and Joy A. Thomas
- "Information Theory, Inference, and Learning Algorithms" by David J.C. MacKay
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "Deep Learning" by Ian Goodfellow, Yoshua Bengio, and Aaron Courville
- "Information Theory and its Applications to Machine Learning" by Christopher M. Bishop
