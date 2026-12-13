# AeroTwin — Week 1 Mathematical Modeling Specification

**Phase:** Week 1 — Mathematical Modeling & 3D Scaffolding  
**Governing Physics:** 2D / 3D Transient Heat Conduction Partial Differential Equation (PDE)

---

## 1. Domain & Coordinate Parameterization

Let $\Omega \subset [-1, 1]^3$ denote the normalized spatial domain of a 3D turbine blade mesh, and let $t \in [0, T_{\max}]$ denote physical time (default $T_{\max} = 10.0\text{ s}$).

Every query point is represented as a 4D space-time coordinate vector:
$$\mathbf{x} = (x, y, z, t) \in \Omega \times [0, T_{\max}]$$

For 2D planar blade cross-section modeling, $z$ is held fixed (or ignored in spatial Laplacian derivatives) so $\Omega_{2\text{D}} \subset [-1, 1]^2$.

---

## 2. Governing Partial Differential Equations

### 2.1 2D Transient Heat Equation
$$\frac{\partial T}{\partial t} - \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) = 0, \quad (x, y) \in \Omega_{2\text{D}}, \; t \in (0, T_{\max}]$$

### 2.2 3D Transient Heat Equation
$$\frac{\partial T}{\partial t} - \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right) = 0, \quad (x, y, z) \in \Omega, \; t \in (0, T_{\max}]$$

where thermal diffusivity $\alpha$ is related to material thermal conductivity $k$, density $\rho$, and specific heat capacity $c_p$ by:
$$\alpha = \frac{k}{\rho c_p}$$

### 2.3 Initial and Boundary Conditions
- **Initial Condition ($t = 0$):**
  $$T(x, y, z, 0) = T_0 = 300.0\text{ K}$$
- **Dirichlet Thermal Boundary Condition ($\partial \Omega_{\text{hot}}$):**
  $$T(x, y, z, t) = T_{\text{bc}}(z, t), \quad (x, y, z) \in \partial \Omega$$
  modeling elevated combustion gas temperatures along the leading edge and blade tip ($T_{\max,\text{bc}} = 1150.0\text{ K}$) relative to the cooled blade root.

---

## 3. Physics-Informed Neural Network Mapping

The Week 1 PyTorch surrogate network (`ThermalPINNNet` in `backend/aerotwin/sciml/networks.py`) defines a smooth infinitely differentiable ($C^\infty$ via $\tanh$ activations) mapping:
$$T_\theta : \mathbb{R}^4 \to \mathbb{R}, \quad (x, y, z, t) \mapsto T_0 + \Delta T \cdot \mathcal{N}_\theta(x, y, z, t)$$

where $\Delta T = T_{\text{bc}} - T_0$ scales the raw network output into physical Kelvin units for well-conditioned automatic differentiation (`torch.autograd.grad`) of:
- $\frac{\partial T_\theta}{\partial t}$ (first-order temporal derivative)
- $\nabla^2 T_\theta = \sum_{i} \frac{\partial^2 T_\theta}{\partial x_i^2}$ (second-order spatial Laplacian)

The point-wise PDE residual evaluated by `TransientHeat2DLoss` and `TransientHeat3DLoss` (`backend/aerotwin/physics/losses.py`) is:
$$\mathcal{R}_{\text{PDE}}(\mathbf{x}; \theta) = \frac{\partial T_\theta}{\partial t} - \alpha \nabla^2 T_\theta$$
