---
title: Differential Equations
description: Comprehensive coverage of ordinary differential equations, partial differential equations, numerical methods, and their applications to neural ODEs and physics-informed neural networks.
readingTime: 6 hours
prerequisites:
  - int-multivariate-calculus
  - adv-advanced-optimization
  - adv-stochastic-processes
---

# Differential Equations

Differential equations describe how quantities change continuously over time or space, providing mathematical foundation for modeling dynamic systems. This topic covers ordinary differential equations, partial differential equations, numerical methods, and their applications to neural ODEs and physics-informed neural networks—essential tools for understanding continuous-time dynamics in machine learning and AI.

## Learning Objectives

By the end of this topic, you will be able to:

- Understand and solve ordinary differential equations
- Work with partial differential equations
- Apply numerical methods for solving differential equations
- Implement neural ODEs for continuous-depth networks
- Use physics-informed neural networks for incorporating domain knowledge

## 1. Ordinary Differential Equations

### 1.1 First-Order ODEs

A **first-order ODE** has the form:
$$
\frac{dy}{dt} = f(t, y), \quad y(t_0) = y_0
$$

**Types**:
- **Separable**: $\frac{dy}{dt} = g(t)h(y)$
- **Linear**: $\frac{dy}{dt} + p(t)y = q(t)$
- **Exact**: $M(t, y)dt + N(t, y)dy = 0$ with $\frac{\partial M}{\partial y} = \frac{\partial N}{\partial t}$

**Separable equations**: $\frac{dy}{dt} = g(t)h(y)$

**Solution**:
$$
\int \frac{dy}{h(y)} = \int g(t) dt
$$

**Linear equations**: $\frac{dy}{dt} + p(t)y = q(t)$

**Integrating factor**: $\mu(t) = \exp\left(\int p(t) dt\right)$

**Solution**:
$$
y(t) = \frac{1}{\mu(t)}\left[\int \mu(t)q(t) dt + C\right]
$$

### 1.2 Second-Order Linear ODEs

**Homogeneous equation**: $a\frac{d^2y}{dt^2} + b\frac{dy}{dt} + cy = 0$

**Characteristic equation**: $ar^2 + br + c = 0$

**Solutions**:
- **Distinct real roots** $r_1, r_2$: $y(t) = C_1 e^{r_1 t} + C_2 e^{r_2 t}$
- **Repeated real root** $r$: $y(t) = (C_1 + C_2 t)e^{rt}$
- **Complex roots** $\alpha \pm i\beta$: $y(t) = e^{\alpha t}(C_1 \cos(\beta t) + C_2 \sin(\beta t))$

**Non-homogeneous equation**: $a\frac{d^2y}{dt^2} + b\frac{dy}{dt} + cy = f(t)$

**General solution**: $y(t) = y_h(t) + y_p(t)$ where $y_h$ is homogeneous solution and $y_p$ is particular solution.

### 1.3 Systems of ODEs

**Linear system**: $\frac{d\mathbf{y}}{dt} = A\mathbf{y}$ where $A$ is constant matrix.

**Solution**: $\mathbf{y}(t) = e^{At}\mathbf{y}_0$

**Matrix exponential**: $e^{At} = \sum_{k=0}^\infty \frac{A^k t^k}{k!}$

**Eigenvalue method**: If $A$ is diagonalizable, $e^{At} = P e^{Dt} P^{-1}$ where $A = P D P^{-1}$.

### 1.4 Stability Analysis

**Equilibrium point**: $\mathbf{y}^*$ where $\frac{d\mathbf{y}}{dt} = \mathbf{0}$.

**Linearization**: $\frac{d\mathbf{y}}{dt} \approx J(\mathbf{y}^*)(\mathbf{y} - \mathbf{y}^*)$ where $J$ is Jacobian.

**Stability criteria**:
- **Asymptotically stable**: All eigenvalues of $J(\mathbf{y}^*)$ have negative real parts
- **Unstable**: Any eigenvalue has positive real part
- **Marginally stable**: Eigenvalues have non-positive real parts with at least one on imaginary axis

```python
import numpy as np
from scipy.integrate import odeint

def solve_separable_ode(g_func, h_func, y0, t_span):
    """
    Solve separable ODE dy/dt = g(t)h(y).
    
    Args:
        g_func: Function g(t)
        h_func: Function h(y)
        y0: Initial condition
        t_span: Time points
    
    Returns:
        Solution y(t)
    """
    # Integral of 1/h(y) dy = integral of g(t) dt
    # This is a simplified demonstration
    # In practice, use numerical integration
    
    y = np.zeros_like(t_span, dtype=float)
    y[0] = y0
    
    # Euler method (simplified)
    for i in range(1, len(t_span)):
        dt = t_span[i] - t_span[i-1]
        dydt = g_func(t_span[i-1]) * h_func(y[i-1])
        y[i] = y[i-1] + dydt * dt
    
    return y

def solve_linear_ode(p_func, q_func, y0, t_span):
    """
    Solve linear ODE dy/dt + p(t)y = q(t).
    
    Args:
        p_func: Function p(t)
        q_func: Function q(t)
        y0: Initial condition
        t_span: Time points
    
    Returns:
        Solution y(t)
    """
    y = np.zeros_like(t_span, dtype=float)
    y[0] = y0
    
    for i in range(1, len(t_span)):
        dt = t_span[i] - t_span[i-1]
        # dy/dt = q(t) - p(t)y
        dydt = q_func(t_span[i-1]) - p_func(t_span[i-1]) * y[i-1]
        y[i] = y[i-1] + dydt * dt
    
    return y

def solve_system_ode(A, y0, t_span):
    """
    Solve linear system dy/dt = Ay.
    
    Args:
        A: Coefficient matrix
        y0: Initial condition vector
        t_span: Time points
    
    Returns:
        Solution y(t)
    """
    def system_ode(y, t):
        return A @ y
    
    solution = odeint(system_ode, y0, t_span)
    return solution

def stability_analysis(jacobian):
    """
    Analyze stability of equilibrium point.
    
    Args:
        jacobian: Jacobian matrix at equilibrium
    
    Returns:
        Stability classification and eigenvalues
    """
    eigenvalues = np.linalg.eigvals(jacobian)
    real_parts = np.real(eigenvalues)
    
    if np.all(real_parts < 0):
        stability = "Asymptotically stable"
    elif np.any(real_parts > 0):
        stability = "Unstable"
    else:
        stability = "Marginally stable"
    
    return stability, eigenvalues

# Example: ODE solutions
print("Ordinary Differential Equations:")

# Separable ODE: dy/dt = t * y
def g_func(t):
    return t

def h_func(y):
    return y

t_span = np.linspace(0, 2, 100)
y0 = 1.0

solution_separable = solve_separable_ode(g_func, h_func, y0, t_span)
print(f"\nSeparable ODE dy/dt = t*y:")
print(f"Initial condition: y(0) = {y0}")
print(f"Final value: y(2) = {solution_separable[-1]:.4f}")

# Linear ODE: dy/dt + 2y = e^(-t)
def p_func(t):
    return 2.0

def q_func(t):
    return np.exp(-t)

solution_linear = solve_linear_ode(p_func, q_func, y0, t_span)
print(f"\nLinear ODE dy/dt + 2y = e^(-t):")
print(f"Initial condition: y(0) = {y0}")
print(f"Final value: y(2) = {solution_linear[-1]:.4f}")

# System of ODEs
A = np.array([[-1, 0.5], [0.5, -1]])
y0_system = np.array([1.0, 0.5])

solution_system = solve_system_ode(A, y0_system, t_span)
print(f"\nSystem of ODEs dy/dt = Ay:")
print(f"Coefficient matrix A:\n{A}")
print(f"Initial condition: {y0_system}")
print(f"Final values: {solution_system[-1]}")

# Stability analysis
J = np.array([[-2, 1], [0, -1]])
stability, eigenvalues = stability_analysis(J)
print(f"\nStability Analysis:")
print(f"Jacobian matrix:\n{J}")
print(f"Eigenvalues: {eigenvalues}")
print(f"Stability: {stability}")
```

## 2. Partial Differential Equations

### 2.1 Classification of PDEs

**Second-order PDE**: $A\frac{\partial^2 u}{\partial x^2} + B\frac{\partial^2 u}{\partial x \partial y} + C\frac{\partial^2 u}{\partial y^2} + D\frac{\partial u}{\partial x} + E\frac{\partial u}{\partial y} + Fu = G$

**Discriminant**: $\Delta = B^2 - 4AC$

**Types**:
- **Elliptic**: $\Delta < 0$ (e.g., Laplace equation $\nabla^2 u = 0$)
- **Parabolic**: $\Delta = 0$ (e.g., heat equation $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$)
- **Hyperbolic**: $\Delta > 0$ (e.g., wave equation $\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u$)

### 2.2 Heat Equation

**Heat equation**: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$

**Initial condition**: $u(x, 0) = f(x)$

**Boundary conditions**:
- **Dirichlet**: $u(x, t) = g(x)$ on boundary
- **Neumann**: $\frac{\partial u}{\partial n} = h(x)$ on boundary
- **Robin**: $\frac{\partial u}{\partial n} + \beta u = r(x)$ on boundary

**Fundamental solution** (1D): $u(x, t) = \frac{1}{\sqrt{4\pi \alpha t}} \exp\left(-\frac{x^2}{4\alpha t}\right)$

### 2.3 Wave Equation

**Wave equation**: $\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u$

**D'Alembert's solution** (1D): $u(x, t) = f(x - ct) + g(x + ct)$

**Initial conditions**: $u(x, 0) = f(x)$, $\frac{\partial u}{\partial t}(x, 0) = g(x)$

**Boundary conditions**: Various types (fixed, free, periodic).

### 2.4 Laplace Equation

**Laplace equation**: $\nabla^2 u = 0$

**Applications**: Steady-state heat distribution, electrostatics, fluid flow.

**Boundary conditions**: Dirichlet, Neumann, or mixed.

**Maximum principle**: Maximum and minimum occur on boundary.

### 2.5 Schrödinger Equation

**Time-dependent Schrödinger equation**: $i\hbar \frac{\partial \psi}{\partial t} = -\frac{\hbar^2}{2m}\nabla^2 \psi + V\psi$

**Stationary Schrödinger equation**: $-\frac{\hbar^2}{2m}\nabla^2 \psi + V\psi = E\psi$

**Applications**: Quantum mechanics, quantum machine learning.

```python
import numpy as np

class PDESolver:
    """
    Simple PDE solver using finite difference method.
    """
    
    def __init__(self, nx, nt, dx, dt):
        """
        Initialize PDE solver.
        
        Args:
            nx: Number of spatial points
            nt: Number of time steps
            dx: Spatial step size
            dt: Time step size
        """
        self.nx = nx
        self.nt = nt
        self.dx = dx
        self.dt = dt
    
    def solve_heat_equation(self, alpha, u0, boundary_type='dirichlet', boundary_value=0.0):
        """
        Solve heat equation using explicit finite difference.
        
        Args:
            alpha: Thermal diffusivity
            u0: Initial condition
            boundary_type: Type of boundary condition
            boundary_value: Boundary value
        
        Returns:
            Solution u(x, t)
        """
        u = np.zeros((self.nt, self.nx))
        u[0, :] = u0
        
        # Stability condition
        r = alpha * self.dt / self.dx**2
        if r > 0.5:
            print(f"Warning: r = {r:.4f} > 0.5, scheme may be unstable")
        
        for n in range(1, self.nt):
            # Interior points
            u[n, 1:-1] = u[n-1, 1:-1] + r * (
                u[n-1, 2:] - 2 * u[n-1, 1:-1] + u[n-1, :-2]
            )
            
            # Boundary conditions
            if boundary_type == 'dirichlet':
                u[n, 0] = boundary_value
                u[n, -1] = boundary_value
            elif boundary_type == 'neumann':
                u[n, 0] = u[n, 1]
                u[n, -1] = u[n, -2]
        
        return u
    
    def solve_wave_equation(self, c, u0, v0, boundary_type='dirichlet', boundary_value=0.0):
        """
        Solve wave equation using explicit finite difference.
        
        Args:
            c: Wave speed
            u0: Initial displacement
            v0: Initial velocity
            boundary_type: Type of boundary condition
            boundary_value: Boundary value
        
        Returns:
            Solution u(x, t)
        """
        u = np.zeros((self.nt, self.nx))
        u[0, :] = u0
        
        # Courant number
        C = c * self.dt / self.dx
        if C > 1.0:
            print(f"Warning: Courant number C = {C:.4f} > 1.0, scheme may be unstable")
        
        # First time step (need u at t = -dt)
        u[1, 1:-1] = u[0, 1:-1] + self.dt * v0[1:-1] + 0.5 * C**2 * (
            u[0, 2:] - 2 * u[0, 1:-1] + u[0, :-2]
        )
        
        # Boundary conditions for first step
        if boundary_type == 'dirichlet':
            u[1, 0] = boundary_value
            u[1, -1] = boundary_value
        
        for n in range(2, self.nt):
            # Interior points
            u[n, 1:-1] = 2 * u[n-1, 1:-1] - u[n-2, 1:-1] + C**2 * (
                u[n-1, 2:] - 2 * u[n-1, 1:-1] + u[n-1, :-2]
            )
            
            # Boundary conditions
            if boundary_type == 'dirichlet':
                u[n, 0] = boundary_value
                u[n, -1] = boundary_value
            elif boundary_type == 'neumann':
                u[n, 0] = u[n, 1]
                u[n, -1] = u[n, -2]
        
        return u

# Example: PDE solutions
print("Partial Differential Equations:")

# Heat equation
nx, nt = 50, 100
L, T = 10.0, 1.0
dx, dt = L / nx, T / nt
alpha = 1.0

solver = PDESolver(nx, nt, dx, dt)

# Initial condition: Gaussian pulse
x = np.linspace(0, L, nx)
u0 = np.exp(-((x - L/2)**2) / 2.0)

solution_heat = solver.solve_heat_equation(alpha, u0, boundary_type='dirichlet', boundary_value=0.0)

print(f"\nHeat Equation:")
print(f"Parameters: α = {alpha}, L = {L}, T = {T}")
print(f"Grid: nx = {nx}, nt = {nt}")
print(f"Initial max: {np.max(u0):.4f}")
print(f"Final max: {np.max(solution_heat[-1]):.4f}")

# Wave equation
c = 2.0
v0 = np.zeros_like(u0)  # Zero initial velocity

solution_wave = solver.solve_wave_equation(c, u0, v0, boundary_type='dirichlet', boundary_value=0.0)

print(f"\nWave Equation:")
print(f"Parameters: c = {c}, L = {L}, T = {T}")
print(f"Initial max displacement: {np.max(u0):.4f}")
print(f"Final max displacement: {np.max(solution_wave[-1]):.4f}")
```

## 3. Numerical Methods

### 3.1 Finite Difference Methods

**Forward difference**: $\frac{\partial u}{\partial x} \approx \frac{u_{i+1} - u_i}{\Delta x}$

**Backward difference**: $\frac{\partial u}{\partial x} \approx \frac{u_i - u_{i-1}}{\Delta x}$

**Central difference**: $\frac{\partial u}{\partial x} \approx \frac{u_{i+1} - u_{i-1}}{2\Delta x}$

**Second derivative**: $\frac{\partial^2 u}{\partial x^2} \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2}$

### 3.2 Runge-Kutta Methods

**RK4 method** for $\frac{dy}{dt} = f(t, y)$:
$$
\begin{aligned}
k_1 &= f(t_n, y_n) \\
k_2 &= f(t_n + \frac{h}{2}, y_n + \frac{h}{2}k_1) \\
k_3 &= f(t_n + \frac{h}{2}, y_n + \frac{h}{2}k_2) \\
k_4 &= f(t_n + h, y_n + hk_3) \\
y_{n+1} &= y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)
\end{aligned}
$$

**Order**: Fourth-order accurate.

### 3.3 Stability and Convergence

**Consistency**: Truncation error $\to 0$ as $\Delta x, \Delta t \to 0$.

**Stability**: Bounded numerical solution.

**Convergence**: Consistent + stable $\implies$ convergent.

**CFL condition**: For hyperbolic PDEs, $\frac{c \Delta t}{\Delta x} \leq 1$.

### 3.4 Adaptive Methods

**Adaptive step size**: Adjust $\Delta t$ based on error estimates.

**Embedded methods**: Use two methods of different orders to estimate error.

**Error control**: Maintain error below specified tolerance.

```python
import numpy as np

def runge_kutta_4(f, y0, t_span):
    """
    Fourth-order Runge-Kutta method.
    
    Args:
        f: Function dy/dt = f(t, y)
        y0: Initial condition
        t_span: Time points
    
    Returns:
        Solution y(t)
    """
    y = np.zeros((len(t_span), len(y0)))
    y[0] = y0
    
    for i in range(1, len(t_span)):
        h = t_span[i] - t_span[i-1]
        t = t_span[i-1]
        
        k1 = f(t, y[i-1])
        k2 = f(t + h/2, y[i-1] + h*k1/2)
        k3 = f(t + h/2, y[i-1] + h*k2/2)
        k4 = f(t + h, y[i-1] + h*k3)
        
        y[i] = y[i-1] + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    return y

def adaptive_rk45(f, y0, t_span, atol=1e-6, rtol=1e-6):
    """
    Adaptive Runge-Kutta 4(5) method.
    
    Args:
        f: Function dy/dt = f(t, y)
        y0: Initial condition
        t_span: Time span [t_start, t_end]
        atol: Absolute tolerance
        rtol: Relative tolerance
    
    Returns:
        Solution y(t) and time points
    """
    t_start, t_end = t_span
    t = [t_start]
    y = [y0]
    
    current_t = t_start
    current_y = np.array(y0)
    
    while current_t < t_end:
        # Estimate optimal step size
        h = min(0.1, t_end - current_t)
        
        # RK4 step
        k1 = f(current_t, current_y)
        k2 = f(current_t + h/2, current_y + h*k1/2)
        k3 = f(current_t + h/2, current_y + h*k2/2)
        k4 = f(current_t + h, current_y + h*k3)
        
        y4 = current_y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
        
        # RK5 step (for error estimation)
        k1_5 = f(current_t, current_y)
        k2_5 = f(current_t + h/2, current_y + h*k1_5/2)
        k3_5 = f(current_t + h/2, current_y + h*k2_5/2)
        k4_5 = f(current_t + h, current_y + h*k3_5)
        k5 = f(current_t + h/2, current_y + h*k4_5)
        
        y5 = current_y + h * (1/90 * (7*k1_5 + 32*k2_5 + 12*k3_5 + 32*k4_5 + 7*k5))
        
        # Error estimate
        error = np.abs(y4 - y5)
        
        # Adjust step size based on error
        scale = 0.9 * (atol / (np.mean(error) + atol))**(1/5)
        h = h * scale
        
        # Take step
        current_t += h
        current_y = y4
        
        t.append(current_t)
        y.append(current_y)
        
        if current_t >= t_end:
            break
    
    return np.array(y), np.array(t)

# Example: Numerical methods
print("Numerical Methods for ODEs:")

# Test ODE: dy/dt = -y + sin(t)
def test_ode(t, y):
    return -y + np.sin(t)

y0 = np.array([1.0])
t_span = np.linspace(0, 10, 100)

# RK4
solution_rk4 = runge_kutta_4(test_ode, y0, t_span)

# Adaptive RK45
solution_adaptive, t_adaptive = adaptive_rk45(test_ode, y0, [0, 10])

print(f"\nRK4 Method:")
print(f"Time points: {len(t_span)}")
print(f"Final value: {solution_rk4[-1]:.6f}")

print(f"\nAdaptive RK45 Method:")
print(f"Time points: {len(t_adaptive)}")
print(f"Final value: {solution_adaptive[-1]:.6f}")

# Compare with exact solution
def exact_solution(t):
    """Exact solution for dy/dt = -y + sin(t)."""
    return 0.5 * (np.sin(t) - np.cos(t)) + 1.5 * np.exp(-t)

exact_values = exact_solution(t_span)

print(f"\nComparison with exact solution:")
print(f"RK4 error: {np.linalg.norm(solution_rk4[:, 0] - exact_values):.6f}")
print(f"Adaptive RK45 error: {np.linalg.norm(solution_adaptive[:, 0] - exact_solution(t_adaptive)):.6f}")
```

## 4. ML/AI Applications

### 4.1 Neural ODEs

**Neural ODE**: Continuous-depth neural network defined by ODE:
$$
\frac{d\mathbf{h}(t)}{dt} = f(\mathbf{h}(t), t, \theta), \quad \mathbf{h}(t_0) = \mathbf{x}
$$

**Output**: $\mathbf{y} = \mathbf{h}(t_1)$

**Training**: Minimize loss using gradient through ODE solver.

**Advantages**:
- Memory-efficient: O(1) memory regardless of depth
- Adaptive computation: Solver adjusts step size
- Continuous-time models: Natural for irregularly sampled data

**Backpropagation through ODE**: Use adjoint sensitivity method for efficient gradient computation.

### 4.2 Physics-Informed Neural Networks

**PINNs**: Incorporate physical laws as soft constraints.

**Loss function**:
$$
\mathcal{L} = \mathcal{L}_{data} + \lambda \mathcal{L}_{physics}
$$

**Data loss**: $\mathcal{L}_{data} = \frac{1}{N}\sum_{i=1}^{N} |u_{NN}(x_i) - u_i|^2$

**Physics loss**: $\mathcal{L}_{physics} = \frac{1}{M}\sum_{j=1}^{M} |\mathcal{F}[u_{NN}](x_j)|^2$ where $\mathcal{F}$ is PDE operator.

**Advantages**:
- Data-efficient: Physical laws constrain solution space
- No need for labeled data: Can use PDE residual as loss
- Interpretable: Network respects known physics

### 4.3 Continuous Normalizing Flows

**Normalizing flow**: Transform simple distribution to complex one using invertible transformations.

**Continuous flow**: $\frac{d\mathbf{z}(t)}{dt} = f(\mathbf{z}(t), t)$

**Change of variables**: $p_x(x) = p_z(z) \left|\det \frac{\partial z}{\partial x}\right|$

**Training**: Maximize log-likelihood using ODE solver.

### 4.4 Neural Controlled Differential Equations

**Neural CDE**: Model paths driven by controls.

**CDE**: $y_t = y_0 + \int_0^t f(y_s, x_s) d\mathbf{x}_s$

**Neural CDE**: Use neural network to approximate $f$.

**Applications**: Time series with irregular sampling, neural controlled differential equations.

```python
import numpy as np
import torch
import torch.nn as nn

class ODEFunc(nn.Module):
    """
    Neural network for ODE dynamics.
    """
    
    def __init__(self, input_dim, hidden_dim):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, t, y):
        return self.net(y)

class NeuralODE(nn.Module):
    """
    Neural ODE model.
    """
    
    def __init__(self, input_dim, hidden_dim, t0=0.0, t1=1.0):
        super(NeuralODE, self).__init__()
        self.ode_func = ODEFunc(input_dim, hidden_dim)
        self.t0 = t0
        self.t1 = t1
    
    def forward(self, x):
        """
        Forward pass through Neural ODE.
        
        Args:
            x: Input tensor (batch_size, input_dim)
        
        Returns:
            Output tensor (batch_size, input_dim)
        """
        # Simple Euler integration (in practice, use adaptive solver)
        h = (self.t1 - self.t0) / 100
        y = x
        
        for _ in range(100):
            t = self.t0 + _ * h
            dydt = self.ode_func(t, y)
            y = y + h * dydt
        
        return y

class PhysicsInformedNN(nn.Module):
    """
    Physics-Informed Neural Network.
    """
    
    def __init__(self, input_dim, hidden_dim):
        super(PhysicsInformedNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        """Forward pass."""
        return self.net(x)
    
    def physics_loss(self, x, lambda_pde):
        """
        Compute physics-informed loss.
        
        Args:
            x: Input points
            lambda_pde: Function computing PDE residual
        
        Returns:
            Physics loss
        """
        u = self.forward(x)
        residual = lambda_pde(x, u)
        return torch.mean(residual**2)

# Example: Neural ODE
print("Neural ODE and Physics-Informed NN:")

# Create Neural ODE
input_dim = 2
hidden_dim = 32

neural_ode = NeuralODE(input_dim, hidden_dim)
x = torch.randn(10, input_dim)

print(f"\nNeural ODE:")
print(f"Input shape: {x.shape}")
output = neural_ode(x)
print(f"Output shape: {output.shape}")

# Physics-Informed NN for simple ODE: dy/dt = -y
pinn = PhysicsInformedNN(input_dim=1, hidden_dim=32)

def pde_residual(x, u):
    """PDE residual for dy/dt = -y."""
    # This is a simplified example
    # In practice, compute actual PDE residual
    return u  # Should be du/dt + u = 0

x_pinn = torch.randn(100, 1)
u_pred = pinn(x_pinn)
physics_loss = pinn.physics_loss(x_pinn, pde_residual)

print(f"\nPhysics-Informed NN:")
print(f"Input shape: {x_pinn.shape}")
print(f"Output shape: {u_pred.shape}")
print(f"Physics loss: {physics_loss.item():.6f}")

# Training loop (simplified)
def train_pinn(model, x_data, y_data, epochs=100, lr=0.01):
    """
    Train PINN.
    
    Args:
        model: PINN model
        x_data: Training inputs
        y_data: Training targets
        epochs: Number of training epochs
        lr: Learning rate
    
    Returns:
        Training losses
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = model(x_data)
        
        # Data loss
        data_loss = torch.mean((y_pred - y_data)**2)
        
        # Physics loss
        physics_loss = model.physics_loss(x_data, pde_residual)
        
        # Total loss
        loss = data_loss + 0.1 * physics_loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    return losses

# Generate synthetic data
x_train = torch.linspace(0, 5, 50).reshape(-1, 1)
y_train = torch.exp(-x_train)  # Solution to dy/dt = -y with y(0) = 1

# Train PINN
print(f"\nTraining PINN:")
losses = train_pinn(pinn, x_train, y_train, epochs=50, lr=0.01)

print(f"\nFinal loss: {losses[-1]:.6f}")
```

## 5. Summary and Key Takeaways

### Key Concepts

1. **Ordinary Differential Equations**: Describe continuous-time dynamics of single variables or systems.

2. **Partial Differential Equations**: Model phenomena varying in multiple dimensions (time and space).

3. **Numerical Methods**: Finite difference, Runge-Kutta, and adaptive methods for solving differential equations computationally.

4. **Stability Analysis**: Understanding behavior of solutions near equilibrium points.

5. **Neural ODEs**: Continuous-depth neural networks using differential equations for memory-efficient modeling.

### ML/AI Applications

- **Neural ODEs**: Memory-efficient continuous-depth networks
- **Physics-Informed NNs**: Incorporating domain knowledge as soft constraints
- **Continuous Normalizing Flows**: Generative models using differential equations
- **Time Series Modeling**: Neural CDEs for irregularly sampled data
- **Scientific ML**: Solving inverse problems using neural networks

### Next Steps

- Study **Stochastic Processes** for stochastic differential equations
- Explore **Advanced Optimization** for training neural ODEs
- Learn **Bayesian Inference** for uncertainty quantification in ODE models
- Investigate **Manifold Learning** for geometric deep learning

## References

1. **Boyce, DiPrima**, "Elementary Differential Equations and Boundary Value Problems" - Classic ODE textbook
2. **Evans**, "Partial Differential Equations" - Comprehensive PDE treatment
3. **Hairer et al.**, "Solving Ordinary Differential Equations I" - Numerical methods
4. **Raissi, Perdikaris, Karniadakis**, "Physics-Informed Neural Networks" - PINNs
5. **Chen et al.**, "Neural Ordinary Differential Equations" - Neural ODEs

## Related Topics

- [`Multivariate Calculus`](../intermediate/int-multivariate-calculus.md) - Derivatives and gradients
- [`Advanced Optimization`](./adv-advanced-optimization.md) - Optimization for neural ODEs
- [`Stochastic Processes`](./adv-stochastic-processes.md) - Stochastic differential equations
- [`Bayesian Inference`](./adv-bayesian-inference.md) - Uncertainty quantification
- [`Manifold Learning`](./adv-manifold-learning.md) - Geometric deep learning
