# AeroTwin – Physics-Informed Neural Networks (PINNs) for Turbine Blade Thermal Prediction (Role A: Physics Core)

## 1. Project Introduction

**AeroTwin** is a modular scientific machine learning framework designed to predict transient temperature distributions across a gas-turbine blade 2D cross-section using sparse sensor observations and governing heat-transfer physics.

This repository implements **Role A – Physics Core (PINN)**, providing:
- A baseline PyTorch Multilayer Perceptron (`ThermalMLP`) trained purely on sparse sensor data.
- A custom Physics-Informed Neural Network (`ThermalPINN`) enforcing the 2D transient heat conduction PDE via PyTorch Autograd.
- An independent **DeepXDE** PINN implementation (`DeepXDEThermalPINN`) using the PyTorch backend.
- An **Inverse PINN** (`InverseThermalPINN`) that jointly learns the temperature field $T(x, y, t)$ and estimates unknown thermal diffusivity $\alpha > 0$ from noisy sensor measurements.
- Automated hyperparameter/loss-weighting studies, rigorous error/residual evaluation, 10 scientific visualizations, and CSV/JSON integration interfaces for collaborating roles.

---

## 2. Problem Statement & Objectives

Gas-turbine blades operate under extreme thermal gradients, yet physical thermocouples can only be placed at sparse locations. Purely data-driven neural networks overfit sparse sensor data and violate energy conservation across unobserved regions and future time steps.

**Role A Objectives:**
1. Implement a configurable PyTorch MLP baseline (`ThermalMLP`).
2. Extend it into a custom PINN (`ThermalPINN`) computing exact spatial and temporal derivatives via `torch.autograd.grad`.
3. Formulate composite losses combining sensor data, PDE residuals, initial conditions, and boundary conditions.
4. Build an independent DeepXDE implementation and benchmark it against the custom PINN.
5. Solve the inverse problem by recovering unknown thermal diffusivity $\alpha$ under varying noise levels and random seeds.
6. Export predictions, PDE residuals, trained weights, and metrics in clean CSV/JSON formats for downstream AeroTwin modules.

---

## 3. Mathematical Background

### Governing Equation
The 2D transient heat conduction equation with constant thermal diffusivity $\alpha > 0$ and configurable volumetric heat source $Q$:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + Q$$

Where:
- $(x, y) \in [0, 1] \times [0, 1]\ \text{m}$: Normalized blade chord and thickness/span coordinates.
- $t \in [0, 1]\ \text{s}$: Normalized transient thermal window.
- $T(x, y, t)\ [\text{K}]$: Predicted blade temperature.
- $\alpha\ [\text{m}^2/\text{s}]$: Thermal diffusivity (default ground truth $\alpha_{\text{true}} = 0.05$).
- $Q$: Configurable heat-source term (default $Q = 0.0$).

### PDE Residual
Using automatic differentiation on $T_\theta(x, y, t)$:

$$r_\theta(x, y, t) = \frac{\partial T_\theta}{\partial t} - \alpha \left(\frac{\partial^2 T_\theta}{\partial x^2} + \frac{\partial^2 T_\theta}{\partial y^2}\right) - Q$$

### Initial & Boundary Conditions
- **Initial Condition ($t = 0$)**: Smooth hot-gas impingement profile peaking near the leading/mid-chord region (`T_peak = 950 K`, `T_ambient = 300 K`).
- **Dirichlet Boundary Conditions**: Cooled trailing/suction/pressure walls at `300 K`, with a decaying film-cooling thermal elevation along the leading edge ($x = 0$).

---

## 4. PINN Architecture & Physics-Based Loss Formulation

- **Architecture**: `3 -> [64, 64, 64, 64] -> 1` with `Tanh` activations and Xavier uniform initialization.
- **Input Normalization**: Maps $(x, y, t)$ from physical bounds to $[-1, 1]$.
- **Output Scaling**: Maps normalized network output into Kelvin units via $T = T_{\min} + (T_{\max} - T_{\min}) \cdot \hat{y}$.
- **Composite Loss** (each term scaled by $\Delta T = T_{\max} - T_{\min}$ for numerical conditioning):

$$\mathcal{L}_{\text{total}} = \lambda_{\text{data}} \mathcal{L}_{\text{data}} + \lambda_{\text{physics}} \mathcal{L}_{\text{physics}} + \lambda_{\text{initial}} \mathcal{L}_{\text{initial}} + \lambda_{\text{boundary}} \mathcal{L}_{\text{boundary}}$$

---

## 5. DeepXDE Implementation (`models/deepxde_model.py`)

Uses `DDE_BACKEND=pytorch` with:
- `dde.geometry.Rectangle` + `dde.geometry.TimeDomain` -> `dde.geometry.GeometryXTime`
- `dde.grad.jacobian` for $\partial \theta / \partial t$ and `dde.grad.hessian` for $\partial^2 \theta / \partial x^2, \partial^2 \theta / \partial y^2$
- `dde.icbc.DirichletBC`, `dde.icbc.IC`, and `dde.icbc.PointSetBC` for sparse sensor measurements
- `dde.data.TimePDE` + `dde.nn.FNN([3, 64, 64, 64, 64, 1], "tanh", "Glorot uniform")`

---

## 6. Inverse Problem & $\alpha$ Estimation (`models/inverse_pinn.py`)

To guarantee physical positivity ($\alpha > 0$) across arbitrary optimizer updates and noisy observations, $\alpha$ is parameterized in log-space:

$$\alpha = \exp(\log \alpha), \quad \log \alpha \in \mathbb{R}\ (\text{torch.nn.Parameter})$$

During training (`training/train_inverse.py`):
- Both network weights and `log_alpha` are optimized simultaneously using Adam.
- $\alpha$ is logged every epoch (`inverse_pinn_history.csv`).
- Multi-noise (`0%, 1%, 3%, 5%`) and multi-seed (`42, 123, 777`) sweeps compute honest mean and standard deviation statistics (`alpha_estimation_results.csv`, `alpha_estimation_summary.csv`).

---

## 7. Dataset Generation & Validation (`utils/data_loader.py`)

When real turbine sensor data is not supplied, `solve_heat_equation_fd_2d()` runs an explicit 2D finite-difference (FTCS) solver with automatic Courant-Friedrichs-Lewy (CFL) sub-stepping to generate a **clearly labeled synthetic reference solution** (`data/raw/fd_reference_solution.npz`).

- `data/sensors.csv` columns: `x, y, t, temperature, temperature_clean, sensor_id, noise_level, data_source`
- `data/collocation_points.csv` columns: `x, y, t` (strictly disjoint from observed sensor coordinates)
- External CSV uploads are validated for missing values, non-finite numbers, out-of-domain coordinates, and duplicates.

---

## 8. Installation & Windows VS Code / PowerShell Execution

### Setup (Windows PowerShell)
```powershell
cd AeroTwin
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run Unit Tests
```powershell
pytest -v tests/
```

### CLI Execution Commands
```powershell
# 1. Generate synthetic FD dataset + collocation points
python main.py --mode data

# 2. Train Week 1 baseline PyTorch MLP
python main.py --mode mlp

# 3. Train custom PyTorch PINN
python main.py --mode pinn

# 4. Train independent DeepXDE PINN
python main.py --mode deepxde

# 5. Train inverse PINN (with multi-noise & multi-seed sweep)
python main.py --mode inverse --inverse-sweep

# 6. Run hyperparameter & loss-weighting experiments
python main.py --mode optimize

# 7. Evaluate and compare all trained models
python main.py --mode evaluate

# 8. Generate all 10 scientific visualizations
python main.py --mode visualize

# 9. Run complete end-to-end Role A pipeline
python main.py --mode all
```

### Supplying External Sensor / Collocation CSVs
```powershell
python main.py --mode pinn --sensors-csv path\to\external_sensors.csv --collocation-csv path\to\external_collocation.csv
```

---

## 9. Role A Integration Interface & Data Contracts

External AeroTwin roles integrate cleanly via `RoleAPhysicsInterface` (`main.py`) or standard CSV/JSON files:

- **Expected Inputs**:
  - `sensors.csv`: `x, y, t, temperature, sensor_id, noise_level`
  - `collocation_points.csv`: `x, y, t`
- **Exported Outputs**:
  - `outputs/models/*.pth` (PyTorch checkpoints) and `outputs/models/deepxde_pinn*`
  - `outputs/predictions/*_predictions.csv`: `x, y, t, T_true, T_pred, abs_error`
  - `outputs/predictions/*_residuals.csv`: `x, y, t, pde_residual, dT_dt, laplacian`
  - `outputs/metrics/evaluation_metrics.json` & `model_comparison.csv`
  - `outputs/metrics/alpha_estimation_results.csv` & `alpha_estimation_summary.csv`
  - `outputs/figures/*.png` (10 publication-grade plots)

---

## 10. Technical Report Summary (Role A – Physics Core)

1. **Methodology**: Physics-informed learning embeds the 2D transient heat equation directly into the neural network training objective via higher-order PyTorch automatic differentiation, bridging sparse thermocouple observations with physical conservation laws.
2. **Evaluation Metrics**: Models are benchmarked on identical reference grid coordinates using MAE, RMSE, Relative $L_2$ error, PDE residual RMSE/MAE, Initial Condition RMSE, Boundary Condition RMSE, and wall-clock training time.
3. **Limitations**:
   - Current geometry uses a normalized rectangular 2D blade proxy; complex airfoil curvature requires coordinate mapping or SDF geometry (planned via Role B integration).
   - Constant scalar thermal diffusivity $\alpha$ assumes homogeneous blade alloy properties rather than temperature-dependent $k(T)$.
   - Synthetic datasets rely on explicit finite differences rather than physical rig measurements until experimental data is connected.
4. **Future Enhancements**:
   - Temperature-dependent thermal conductivity $\alpha(T)$ and Robin convective boundary conditions ($-k \nabla T \cdot \mathbf{n} = h(T - T_\infty)$).
   - Transfer learning across blade geometries using parametric Fourier feature encodings.
   - Real-time surrogate inference streaming into the AeroTwin digital twin dashboard.
