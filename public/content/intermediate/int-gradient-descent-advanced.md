---
title: "Gradient Descent Advanced"
description: "Advanced optimization techniques and variations of gradient descent for training ML models."
readingTime: "5 hours"
prerequisites: "Basic Optimization, Multivariate Calculus"
---

# Gradient Descent Advanced

## Introduction

Advanced gradient descent techniques improve upon basic gradient descent by addressing its limitations: slow convergence, sensitivity to learning rate, and getting stuck in local minima or saddle points. These methods are essential for:

- Training deep neural networks efficiently
- Handling sparse gradients
- Accelerating convergence
- Stabilizing training in complex loss landscapes
- Adapting learning rates automatically

This topic covers momentum-based methods, adaptive learning rates, and advanced optimization algorithms widely used in deep learning.

## Batch, Stochastic, and Mini-Batch Gradient Descent

### Batch Gradient Descent

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla L(\boldsymbol{\theta}_t)$$

Uses entire dataset to compute gradient.

**Advantages**:
- Stable convergence
- Guaranteed to converge to (local) minimum for convex functions

**Disadvantages**:
- Computationally expensive for large datasets
- Can get stuck in sharp local minima
- Memory intensive

### Stochastic Gradient Descent (SGD)

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla L(\boldsymbol{\theta}_t; \mathbf{x}^{(i)})$$

Uses single random sample to compute gradient.

**Advantages**:
- Very fast per iteration
- Can escape shallow local minima due to noise
- Low memory requirement

**Disadvantages**:
- High variance in updates
- May never converge exactly
- Requires learning rate decay

### Mini-Batch Gradient Descent

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \frac{1}{m}\sum_{i=1}^m \nabla L(\boldsymbol{\theta}_t; \mathbf{x}^{(i)})$$

Uses small batch of $m$ samples to compute gradient.

**Advantages**:
- Balance between stability and speed
- Vectorized operations for efficiency
- Standard choice for deep learning

**Hyperparameters**:
- Batch size: Typically 32, 64, 128, 256
- Learning rate: Typically 0.001, 0.0001

## Momentum

### Basic Momentum

**Intuition**: Accumulate past gradients to maintain direction and speed through flat regions.

**Update Rule**:

$$\mathbf{v}_{t+1} = \beta \mathbf{v}_t - \alpha \nabla L(\boldsymbol{\theta}_t)$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \mathbf{v}_{t+1}$$

Where:
- $\mathbf{v}_t$ is velocity at iteration $t$
- $\beta \in [0, 1)$ is momentum coefficient (typically 0.9)
- $\alpha$ is learning rate

**Effect**:
- Accelerates convergence in directions of persistent gradient
- Dampens oscillations
- Helps escape shallow local minima

### Nesterov Accelerated Gradient (NAG)

**Intuition**: Look ahead to where momentum will take us, compute gradient there.

**Update Rule**:

$$\mathbf{v}_{t+1} = \beta \mathbf{v}_t - \alpha \nabla L(\boldsymbol{\theta}_t + \beta \mathbf{v}_t)$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \mathbf{v}_{t+1}$$

**Advantages**:
- Corrects overshooting
- Faster convergence than basic momentum
- Better handling of ravines

## Adaptive Learning Rate Methods

### AdaGrad (Adaptive Gradient Algorithm)

**Intuition**: Adapt learning rate for each parameter based on historical gradients.

**Accumulated Squared Gradients**:

$$\mathbf{G}_{t+1} = \mathbf{G}_t + \nabla L(\boldsymbol{\theta}_t) \odot \nabla L(\boldsymbol{\theta}_t)$$

Where $\odot$ is element-wise (Hadamard) product.

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{\mathbf{G}_{t+1} + \epsilon}} \odot \nabla L(\boldsymbol{\theta}_t)$$

Where $\epsilon \approx 10^{-8}$ prevents division by zero.

**Advantages**:
- Larger learning rates for infrequent parameters
- Smaller learning rates for frequent parameters
- Good for sparse data

**Disadvantages**:
- Learning rate monotonically decreases (can become too small)
- Accumulated sum grows indefinitely

### RMSprop (Root Mean Square Propagation)

**Intuition**: Use moving average of squared gradients instead of cumulative sum.

**Moving Average**:

$$\mathbf{E}_{t+1} = \gamma \mathbf{E}_t + (1-\gamma)\nabla L(\boldsymbol{\theta}_t) \odot \nabla L(\boldsymbol{\theta}_t)$$

Where $\gamma \in [0.9, 0.99, 0.999)$ is decay rate.

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{\mathbf{E}_{t+1} + \epsilon}} \odot \nabla L(\boldsymbol{\theta}_t)$$

**Advantages**:
- Non-monotonic learning rate
- Handles non-stationary objectives
- Works well in online settings

### Adam (Adaptive Moment Estimation)

**Intuition**: Combines momentum with RMSprop-like adaptive learning rates.

**First Moment (Mean)**:

$$\mathbf{m}_{t+1} = \beta_1 \mathbf{m}_t + (1-\beta_1)\nabla L(\boldsymbol{\theta}_t)$$

**Second Moment (Uncentered Variance)**:

$$\mathbf{v}_{t+1} = \beta_2 \mathbf{v}_t + (1-\beta_2)\nabla L(\boldsymbol{\theta}_t) \odot \nabla L(\boldsymbol{\theta}_t)$$

**Bias-Corrected Estimates**:

$$\hat{\mathbf{m}}_{t+1} = \frac{\mathbf{m}_{t+1}}{1-\beta_1^{t+1}}$$
$$\hat{\mathbf{v}}_{t+1} = \frac{\mathbf{v}_{t+1}}{1-\beta_2^{t+1}}$$

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{\hat{\mathbf{v}}_{t+1} + \epsilon}} \odot \hat{\mathbf{m}}_{t+1}$$

**Typical Hyperparameters**:
- $\alpha = 0.001$ (learning rate)
- $\beta_1 = 0.9$ (first moment decay)
- $\beta_2 = 0.999$ (second moment decay)
- $\epsilon = 10^{-8}$ (numerical stability)

**Advantages**:
- Combines benefits of momentum and adaptive learning rates
- Works well across wide range of problems
- Default choice for many deep learning applications

### AdamW (Adam with Weight Decay)

**Modification**: Decouple weight decay from gradient update.

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{\hat{\mathbf{v}}_{t+1} + \epsilon}} \odot (\hat{\mathbf{m}}_{t+1} + \lambda \boldsymbol{\theta}_t)$$

Where $\lambda$ is weight decay coefficient.

**Advantages**:
- Better theoretical justification for L2 regularization
- Improved performance in practice

## Learning Rate Scheduling

### Step Decay

$$\alpha_t = \frac{\alpha_0}{1 + \gamma t}$$

Where $\gamma$ controls decay rate.

### Exponential Decay

$$\alpha_t = \alpha_0 \gamma^t$$

Where $\gamma \in (0, 1)$ is decay factor.

### Cosine Annealing

$$\alpha_t = \alpha_{min} + \frac{1}{2}(\alpha_{max} - \alpha_{min})\left(1 + \cos\left(\frac{\pi \min(t, T_{max})}{T_{max}}\right)\right)$$

Where $T_{max}$ is total number of iterations.

### Warmup

Gradually increase learning rate at start of training:

$$\alpha_t = \alpha_{max} \min\left(1, \frac{t}{T_{warmup}}\right)$$

Where $T_{warmup}$ is warmup period.

**ML Application**: Transformers use warmup to stabilize early training.

## Vanishing and Exploding Gradients

### Vanishing Gradients

**Problem**: Gradients become extremely small in deep networks.

**Causes**:
- Sigmoid/tanh activation functions
- Deep networks
- Small initial weights

**Solutions**:
- Use ReLU activation
- Proper weight initialization (He, Xavier)
- Batch normalization
- Residual connections

### Exploding Gradients

**Problem**: Gradients become extremely large.

**Causes**:
- Large initial weights
- Long sequences in RNNs
- No gradient clipping

**Solutions**:
- Gradient clipping
- Proper weight initialization
- Batch normalization
- LSTM/GRU for RNNs

### Gradient Clipping

**Clip by Value**:

$$\nabla L_{clipped} = \text{clip}(\nabla L, -\text{threshold}, \text{threshold})$$

**Clip by Norm**:

$$\nabla L_{clipped} = \frac{\text{threshold}}{\max(\|\nabla L\|, \text{threshold})}\nabla L$$

**ML Application**: Essential for training RNNs and preventing instability.

## Second-Order Methods

### Newton's Method

**Intuition**: Use second-order information (Hessian) for quadratic approximation.

**Update Rule**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{H}^{-1}(\boldsymbol{\theta}_t)\nabla L(\boldsymbol{\theta}_t)$$

Where $\mathbf{H}(\boldsymbol{\theta})$ is Hessian matrix.

**Advantages**:
- Quadratic convergence (very fast)
- Automatic step size selection

**Disadvantages**:
- Computing and inverting Hessian is expensive
- May converge to saddle points in non-convex problems
- Not suitable for large-scale problems

### BFGS (Broyden-Fletcher-Goldfarb-Shanno)

**Intuition**: Approximate Hessian using gradient information.

**Update Rule**:

$$\mathbf{B}_{t+1} = \mathbf{B}_t + \frac{\Delta \boldsymbol{\theta}_t \Delta \boldsymbol{\theta}_t^T - \mathbf{B}_t \Delta \mathbf{g}_t \Delta \boldsymbol{\theta}_t^T \mathbf{B}_t}{\Delta \boldsymbol{\theta}_t^T \Delta \boldsymbol{\theta}_t}$$

Where $\Delta \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t$ and $\Delta \boldsymbol{g}_t = \nabla L(\boldsymbol{\theta}_{t+1}) - \nabla L(\boldsymbol{\theta}_t)$.

**Update**:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{B}_{t+1}^{-1}\nabla L(\boldsymbol{\theta}_t)$$

**Advantages**:
- Superlinear convergence
- Doesn't require computing Hessian
- Memory efficient (O(n²))

## ML/AI Applications

### Training Deep Neural Networks

**Optimizer Choice**:
- **SGD with Momentum**: Good baseline, stable
- **Adam**: Default choice, works well across problems
- **AdamW**: Better with weight decay
- **RMSprop**: Good for RNNs

**Batch Size Selection**:
- Larger batches: More stable gradients, slower iterations
- Smaller batches: More noise, faster iterations
- Tradeoff: Computational efficiency vs. convergence stability

### Batch Normalization Effects

**Problem**: Internal covariate shift in deep networks.

**Solution**: Normalize layer inputs:

$$\hat{\mathbf{x}} = \frac{\mathbf{x} - \boldsymbol{\mu}_B}{\sqrt{\boldsymbol{\sigma}_B^2 + \epsilon}}$$

**Effect on Optimization**:
- Smoother loss landscape
- Allows higher learning rates
- Reduces sensitivity to initialization

### Handling Sparse Gradients

**Problem**: Some parameters update rarely (e.g., word embeddings).

**Solution**: AdaGrad and Adam adapt learning rates per parameter.

$$\alpha_{i,t} = \frac{\alpha}{\sqrt{v_{i,t} + \epsilon}}$$

Where $v_{i,t}$ is accumulated squared gradient for parameter $i$.

### Convergence Analysis

**Convergence Criteria**:
1. **Gradient norm**: $\|\nabla L(\boldsymbol{\theta}_t)\| < \text{tolerance}$
2. **Parameter change**: $\|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t\| < \text{tolerance}$
3. **Loss change**: $|L(\boldsymbol{\theta}_{t+1}) - L(\boldsymbol{\theta}_t)| < \text{tolerance}$
4. **Validation loss**: Early stopping when validation loss increases

## Code Examples

### Python: Batch vs SGD vs Mini-Batch

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
n = 1000
X = np.random.randn(n, 10)
true_beta = np.random.randn(10)
y = X @ true_beta + np.random.randn(n) * 0.1

print("Batch vs SGD vs Mini-Batch Gradient Descent:")

# Loss function
def loss(theta, X, y):
    return np.mean((X @ theta - y)**2) / 2

def gradient(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

# Initialize
theta_init = np.zeros(10)

# Batch gradient descent
theta_batch = theta_init.copy()
alpha = 0.01
n_iter = 100
loss_history_batch = []

for t in range(n_iter):
    grad = gradient(theta_batch, X, y)
    theta_batch = theta_batch - alpha * grad
    loss_history_batch.append(loss(theta_batch, X, y))

# Stochastic gradient descent
theta_sgd = theta_init.copy()
alpha = 0.01
loss_history_sgd = []

for t in range(n_iter):
    # Random sample
    idx = np.random.randint(n)
    x_i = X[idx:idx+1]
    y_i = y[idx:idx+1]
    
    grad = gradient(theta_sgd, x_i, y_i)
    theta_sgd = theta_sgd - alpha * grad
    loss_history_sgd.append(loss(theta_sgd, X, y))

# Mini-batch gradient descent
theta_minibatch = theta_init.copy()
alpha = 0.01
batch_size = 32
loss_history_minibatch = []

for t in range(n_iter):
    # Random mini-batch
    indices = np.random.choice(n, batch_size, replace=False)
    X_batch = X[indices]
    y_batch = y[indices]
    
    grad = gradient(theta_minibatch, X_batch, y_batch)
    theta_minibatch = theta_minibatch - alpha * grad
    loss_history_minibatch.append(loss(theta_minibatch, X, y))

print(f"\nFinal loss values:")
print(f"Batch GD: {loss_history_batch[-1]:.6f}")
print(f"SGD: {loss_history_sgd[-1]:.6f}")
print(f"Mini-batch GD: {loss_history_minibatch[-1]:.6f}")

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(loss_history_batch, label='Batch GD', alpha=0.7)
plt.plot(loss_history_sgd, label='SGD', alpha=0.7)
plt.plot(loss_history_minibatch, label='Mini-batch GD', alpha=0.7)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Convergence Comparison')
plt.legend()
plt.grid(True)
# plt.savefig('convergence_comparison.png')
# plt.close()
```

### Python: Momentum and Nesterov

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
n = 1000
X = np.random.randn(n, 10)
true_beta = np.random.randn(10)
y = X @ true_beta + np.random.randn(n) * 0.1

print("Momentum and Nesterov Accelerated Gradient:")

# Loss and gradient
def loss(theta, X, y):
    return np.mean((X @ theta - y)**2) / 2

def gradient(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

# Initialize
theta_init = np.zeros(10)
alpha = 0.01
beta_momentum = 0.9
n_iter = 100

# Standard gradient descent
theta_gd = theta_init.copy()
loss_history_gd = []

for t in range(n_iter):
    grad = gradient(theta_gd, X, y)
    theta_gd = theta_gd - alpha * grad
    loss_history_gd.append(loss(theta_gd, X, y))

# Momentum
theta_momentum = theta_init.copy()
v = np.zeros_like(theta_momentum)
loss_history_momentum = []

for t in range(n_iter):
    grad = gradient(theta_momentum, X, y)
    v = beta_momentum * v - alpha * grad
    theta_momentum = theta_momentum + v
    loss_history_momentum.append(loss(theta_momentum, X, y))

# Nesterov accelerated gradient
theta_nag = theta_init.copy()
v = np.zeros_like(theta_nag)
loss_history_nag = []

for t in range(n_iter):
    grad_lookahead = gradient(theta_nag + v, X, y)
    v = beta_momentum * v - alpha * grad_lookahead
    theta_nag = theta_nag + v
    loss_history_nag.append(loss(theta_nag, X, y))

print(f"\nFinal loss values:")
print(f"Standard GD: {loss_history_gd[-1]:.6f}")
print(f"Momentum: {loss_history_momentum[-1]:.6f}")
print(f"Nesterov: {loss_history_nag[-1]:.6f}")

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(loss_history_gd, label='Standard GD', alpha=0.7)
plt.plot(loss_history_momentum, label='Momentum', alpha=0.7)
plt.plot(loss_history_nag, label='Nesterov', alpha=0.7)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Momentum Methods Comparison')
plt.legend()
plt.grid(True)
# plt.savefig('momentum_comparison.png')
# plt.close()
```

### Python: Adaptive Learning Rate Methods

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
n = 1000
X = np.random.randn(n, 10)
true_beta = np.random.randn(10)
y = X @ true_beta + np.random.randn(n) * 0.1

print("Adaptive Learning Rate Methods:")

# Loss and gradient
def loss(theta, X, y):
    return np.mean((X @ theta - y)**2) / 2

def gradient(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

# Initialize
theta_init = np.zeros(10)
alpha = 0.01
n_iter = 200
epsilon = 1e-8

# AdaGrad
theta_adagrad = theta_init.copy()
G = np.zeros_like(theta_adagrad)
loss_history_adagrad = []

for t in range(n_iter):
    grad = gradient(theta_adagrad, X, y)
    G += grad ** 2
    theta_adagrad = theta_adagrad - alpha * grad / np.sqrt(G + epsilon)
    loss_history_adagrad.append(loss(theta_adagrad, X, y))

# RMSprop
theta_rmsprop = theta_init.copy()
E = np.zeros_like(theta_rmsprop)
gamma = 0.9
loss_history_rmsprop = []

for t in range(n_iter):
    grad = gradient(theta_rmsprop, X, y)
    E = gamma * E + (1 - gamma) * grad ** 2
    theta_rmsprop = theta_rmsprop - alpha * grad / np.sqrt(E + epsilon)
    loss_history_rmsprop.append(loss(theta_rmsprop, X, y))

# Adam
theta_adam = theta_init.copy()
m = np.zeros_like(theta_adam)
v = np.zeros_like(theta_adam)
beta1 = 0.9
beta2 = 0.999
loss_history_adam = []

for t in range(n_iter):
    grad = gradient(theta_adam, X, y)
    
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * (grad ** 2)
    
    m_hat = m / (1 - beta1**(t + 1))
    v_hat = v / (1 - beta2**(t + 1))
    
    theta_adam = theta_adam - alpha * m_hat / (np.sqrt(v_hat) + epsilon)
    loss_history_adam.append(loss(theta_adam, X, y))

print(f"\nFinal loss values:")
print(f"AdaGrad: {loss_history_adagrad[-1]:.6f}")
print(f"RMSprop: {loss_history_rmsprop[-1]:.6f}")
print(f"Adam: {loss_history_adam[-1]:.6f}")

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(loss_history_adagrad, label='AdaGrad', alpha=0.7)
plt.plot(loss_history_rmsprop, label='RMSprop', alpha=0.7)
plt.plot(loss_history_adam, label='Adam', alpha=0.7)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Adaptive Methods Comparison')
plt.legend()
plt.grid(True)
# plt.savefig('adaptive_comparison.png')
# plt.close()
```

### Python: Learning Rate Scheduling

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(42)
n = 1000
X = np.random.randn(n, 10)
true_beta = np.random.randn(10)
y = X @ true_beta + np.random.randn(n) * 0.1

print("Learning Rate Scheduling:")

# Loss and gradient
def loss(theta, X, y):
    return np.mean((X @ theta - y)**2) / 2

def gradient(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

# Initialize
theta_init = np.zeros(10)
alpha_0 = 0.1
n_iter = 200

# Constant learning rate
theta_constant = theta_init.copy()
loss_history_constant = []

for t in range(n_iter):
    grad = gradient(theta_constant, X, y)
    theta_constant = theta_constant - alpha_0 * grad
    loss_history_constant.append(loss(theta_constant, X, y))

# Step decay
theta_step = theta_init.copy()
gamma = 0.001
loss_history_step = []

for t in range(n_iter):
    alpha_t = alpha_0 / (1 + gamma * t)
    grad = gradient(theta_step, X, y)
    theta_step = theta_step - alpha_t * grad
    loss_history_step.append(loss(theta_step, X, y))

# Exponential decay
theta_exp = theta_init.copy()
gamma = 0.995
loss_history_exp = []

for t in range(n_iter):
    alpha_t = alpha_0 * (gamma ** t)
    grad = gradient(theta_exp, X, y)
    theta_exp = theta_exp - alpha_t * grad
    loss_history_exp.append(loss(theta_exp, X, y))

# Cosine annealing
theta_cosine = theta_init.copy()
T_max = n_iter
alpha_min = 0.0001
loss_history_cosine = []

for t in range(n_iter):
    alpha_t = alpha_min + 0.5 * (alpha_0 - alpha_min) * \
              (1 + np.cos(np.pi * min(t, T_max) / T_max))
    grad = gradient(theta_cosine, X, y)
    theta_cosine = theta_cosine - alpha_t * grad
    loss_history_cosine.append(loss(theta_cosine, X, y))

print(f"\nFinal loss values:")
print(f"Constant LR: {loss_history_constant[-1]:.6f}")
print(f"Step decay: {loss_history_step[-1]:.6f}")
print(f"Exponential decay: {loss_history_exp[-1]:.6f}")
print(f"Cosine annealing: {loss_history_cosine[-1]:.6f}")

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(loss_history_constant, label='Constant LR', alpha=0.7)
plt.plot(loss_history_step, label='Step Decay', alpha=0.7)
plt.plot(loss_history_exp, label='Exponential Decay', alpha=0.7)
plt.plot(loss_history_cosine, label='Cosine Annealing', alpha=0.7)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Learning Rate Scheduling Comparison')
plt.legend()
plt.grid(True)
# plt.savefig('lr_schedule_comparison.png')
# plt.close()
```

### Python: Gradient Clipping

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data with exploding gradients
np.random.seed(42)
n = 100
X = np.random.randn(n, 10)
true_beta = np.random.randn(10) * 10  # Large weights
y = X @ true_beta + np.random.randn(n) * 0.1

print("Gradient Clipping:")

# Loss and gradient
def loss(theta, X, y):
    return np.mean((X @ theta - y)**2) / 2

def gradient(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

# Initialize
theta_init = np.zeros(10)
alpha = 0.001
n_iter = 100

# Without gradient clipping
theta_no_clip = theta_init.copy()
loss_history_no_clip = []
grad_history_no_clip = []

for t in range(n_iter):
    grad = gradient(theta_no_clip, X, y)
    theta_no_clip = theta_no_clip - alpha * grad
    loss_history_no_clip.append(loss(theta_no_clip, X, y))
    grad_history_no_clip.append(np.linalg.norm(grad))

# With gradient clipping (by value)
theta_clip_value = theta_init.copy()
clip_threshold = 1.0
loss_history_clip_value = []
grad_history_clip_value = []

for t in range(n_iter):
    grad = gradient(theta_clip_value, X, y)
    grad_clipped = np.clip(grad, -clip_threshold, clip_threshold)
    theta_clip_value = theta_clip_value - alpha * grad_clipped
    loss_history_clip_value.append(loss(theta_clip_value, X, y))
    grad_history_clip_value.append(np.linalg.norm(grad_clipped))

# With gradient clipping (by norm)
theta_clip_norm = theta_init.copy()
clip_threshold = 1.0
loss_history_clip_norm = []
grad_history_clip_norm = []

for t in range(n_iter):
    grad = gradient(theta_clip_norm, X, y)
    grad_norm = np.linalg.norm(grad)
    if grad_norm > clip_threshold:
        grad = grad / grad_norm * clip_threshold
    theta_clip_norm = theta_clip_norm - alpha * grad
    loss_history_clip_norm.append(loss(theta_clip_norm, X, y))
    grad_history_clip_norm.append(np.linalg.norm(grad))

print(f"\nFinal loss values:")
print(f"No clipping: {loss_history_no_clip[-1]:.6f}")
print(f"Clip by value: {loss_history_clip_value[-1]:.6f}")
print(f"Clip by norm: {loss_history_clip_norm[-1]:.6f}")

# Plot gradient norms
plt.figure(figsize=(10, 6))
plt.plot(grad_history_no_clip, label='No Clipping', alpha=0.7)
plt.plot(grad_history_clip_value, label='Clip by Value', alpha=0.7)
plt.plot(grad_history_clip_norm, label='Clip by Norm', alpha=0.7)
plt.axhline(y=clip_threshold, color='r', linestyle='--', label='Threshold')
plt.xlabel('Iteration')
plt.ylabel('Gradient Norm')
plt.title('Gradient Clipping Effect')
plt.legend()
plt.grid(True)
# plt.savefig('gradient_clipping.png')
# plt.close()
```

### Python: Neural Network Training with Adam

```python
import numpy as np

# Simple neural network
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize parameters
        self.W1 = np.random.randn(hidden_size, input_size) * 0.01
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(output_size, hidden_size) * 0.01
        self.b2 = np.zeros(output_size)
        
        # Adam optimizer parameters
        self.m_W1 = np.zeros_like(self.W1)
        self.v_W1 = np.zeros_like(self.W1)
        self.m_b1 = np.zeros_like(self.b1)
        self.v_b1 = np.zeros_like(self.b1)
        self.m_W2 = np.zeros_like(self.W2)
        self.v_W2 = np.zeros_like(self.W2)
        self.m_b2 = np.zeros_like(self.b2)
        self.v_b2 = np.zeros_like(self.b2)
        
        # Adam hyperparameters
        self.alpha = 0.001
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def forward(self, X):
        self.z1 = self.W1 @ X + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, a2):
        m = len(y)
        
        # Output layer gradients
        dz2 = a2 - y
        dW2 = dz2 @ self.a1.T / m
        db2 = np.sum(dz2, axis=1, keepdims=True)
        
        # Hidden layer gradients
        da1 = self.W2.T @ dz2
        dz1 = da1 * self.a1 * (1 - self.a1)
        dW1 = dz1 @ X.T / m
        db1 = np.sum(dz1, axis=1, keepdims=True)
        
        return dW1, db1, dW2, db2
    
    def update_adam(self, param, grad, m, v, t):
        m = self.beta1 * m + (1 - self.beta1) * grad
        v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
        m_hat = m / (1 - self.beta1**(t + 1))
        v_hat = v / (1 - self.beta2**(t + 1))
        param -= self.alpha * m_hat / (np.sqrt(v_hat) + self.epsilon)
        return param, m, v
    
    def train(self, X, y, epochs=100, batch_size=32):
        n_samples = X.shape[0]
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X[i:i+batch_size].T
                y_batch = y[i:i+batch_size]
                
                # Forward pass
                a2 = self.forward(X_batch)
                
                # Backward pass
                dW1, db1, dW2, db2 = self.backward(X_batch, y_batch, a2)
                
                # Adam updates
                t = epoch * (n_samples // batch_size) + (i // batch_size)
                self.W1, self.m_W1, self.v_W1 = self.update_adam(
                    self.W1, dW1, self.m_W1, self.v_W1, t)
                self.b1, self.m_b1, self.v_b1 = self.update_adam(
                    self.b1, db1, self.m_b1, self.v_b1, t)
                self.W2, self.m_W2, self.v_W2 = self.update_adam(
                    self.W2, dW2, self.m_W2, self.v_W2, t)
                self.b2, self.m_b2, self.v_b2 = self.update_adam(
                    self.b2, db2, self.m_b2, self.v_b2, t)
                
                # Compute loss
                batch_loss = np.mean((a2 - y_batch)**2) / 2
                epoch_loss += batch_loss
            
            losses.append(epoch_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {epoch_loss:.6f}")
        
        return losses

# Generate sample data
np.random.seed(42)
n_samples = 500
input_size = 2
hidden_size = 4
output_size = 1

X = np.random.randn(n_samples, input_size)
true_W1 = np.random.randn(hidden_size, input_size)
true_b1 = np.random.randn(hidden_size)
true_W2 = np.random.randn(output_size, hidden_size)
true_b2 = np.random.randn(output_size)

# Forward pass through true network
z1 = true_W1 @ X.T + true_b1.reshape(-1, 1)
a1 = 1 / (1 + np.exp(-z1))
z2 = true_W2 @ a1 + true_b2
y = 1 / (1 + np.exp(-z2))

print("Neural Network Training with Adam:")
print(f"Data: n={n_samples}, input_size={input_size}")
print(f"Network: hidden_size={hidden_size}, output_size={output_size}")

# Train network
nn = NeuralNetwork(input_size, hidden_size, output_size)
losses = nn.train(X, y, epochs=100, batch_size=32)

print(f"\nFinal loss: {losses[-1]:.6f}")
```

## Summary

### Key Takeaways

1. **Batch vs SGD vs Mini-Batch**: Tradeoff between stability and speed. Mini-batch is standard choice.

2. **Momentum**: Accumulates past gradients. Accelerates convergence and helps escape local minima.

3. **Nesterov Acceleration**: Looks ahead to correct overshooting. Faster than basic momentum.

4. **AdaGrad**: Adapts learning rate per parameter. Good for sparse data but learning rate decreases monotonically.

5. **RMSprop**: Uses moving average of gradients. Non-monotonic learning rate, handles non-stationary objectives.

6. **Adam**: Combines momentum and RMSprop. Default choice for deep learning, works well across problems.

7. **Learning Rate Scheduling**: Adjusts learning rate during training. Improves convergence and final performance.

8. **Gradient Clipping**: Prevents exploding gradients. Essential for RNNs and stability.

9. **Vanishing/Exploding Gradients**: Common problems in deep networks. Solved with proper initialization, activation functions, and normalization.

10. **ML Applications**:
    - Adam is default optimizer for deep learning
    - Mini-batch training balances speed and stability
    - Gradient clipping essential for RNNs
    - Learning rate schedules improve final performance

### Related Topics

- **Basic Optimization**: Foundation for gradient descent
- **Multivariate Calculus**: Gradients and Hessians
- **Optimization Methods**: Constrained optimization and second-order methods
- **Regression Analysis**: Gradient descent for linear models

### Practice Problems

1. Implement SGD with momentum from scratch and compare with standard SGD.

2. Implement Adam optimizer and apply it to train a simple neural network.

3. Compare AdaGrad, RMSprop, and Adam on a non-convex optimization problem.

4. Implement gradient clipping and demonstrate its effect on training stability.

5. Design a learning rate schedule (exponential, cosine) and compare convergence.

6. Analyze the effect of batch size on convergence speed and stability.

### References

- "Optimization for Machine Learning" by Sutskever et al.
- "Deep Learning" by Ian Goodfellow, Yoshua Bengio, and Aaron Courville
- "Neural Networks: Tricks of the Trade" by Yoshua Bengio
- "Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow" by Aurélien Géron
- PyTorch and TensorFlow documentation
