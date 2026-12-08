# Heat equation for AeroTwin

## 1. The 3D equation

```
dT/dt = alpha * ( d2T/dx2 + d2T/dy2 + d2T/dz2 )
```

| Symbol | Meaning | Unit |
|---|---|---|
| T(x, y, z, t) | temperature at position (x, y, z) and time t | K or degrees C |
| t | time | s |
| x, y, z | position inside the blade | m |
| alpha | thermal diffusivity of the material | m^2/s |
| dT/dt | how fast the temperature changes at a point | K/s |
| d2T/dx2 etc. | how curved the temperature profile is along each axis | K/m^2 |

**In words:** a point heats up when it is colder than the average of its neighbours, and cools down when it is hotter. Material with a larger alpha spreads heat faster.

Thermal diffusivity comes from material properties: `alpha = k / (rho * c_p)`, where k is thermal conductivity, rho is density and c_p is specific heat. Week 3 (the inverse problem) is about recovering k or alpha from sensor data.

## 2. The 1D version (what we have built)

Reduce to a rod along x, so T depends only on x and t:

```
dT/dt = alpha * d2T/dx2
```

This is what `solver/heat1d.py` solves.

## 3. A PDE needs more than the equation

| Item | Meaning | Our 1D rod |
|---|---|---|
| Domain | where the equation holds | 0 <= x <= 1 |
| Initial condition | T at t = 0 | T(x, 0) = sin(pi x) |
| Boundary conditions | T at the edges, for all t | T(0, t) = T(1, t) = 0 (ends held fixed) |

Fixed-temperature edges are called **Dirichlet** boundary conditions. The code keeps `u[0]` and `u[-1]` unchanged for this reason.

For the 3D blade these still have to be chosen with Role D, who owns the geometry (for example hot gas at the surface, cooling at the root).

## 4. The exact answer we test against

For the 1D rod above:

```
T(x, t) = exp(-alpha * pi^2 * t) * sin(pi * x)
```

Check: dT/dt = -alpha pi^2 T, and d2T/dx2 = -pi^2 T. So dT/dt = alpha d2T/dx2. It also gives 0 at x = 0 and x = 1, and sin(pi x) at t = 0.

The hump keeps its shape and shrinks over time. This is the `exact` value in `heat1d.py` and in the tests.

## 5. How the solver turns it into code

Replace derivatives with differences on a grid (spacing dx, time step dt):

```
d2T/dx2  ~  (T[i+1] - 2 T[i] + T[i-1]) / dx^2
dT/dt    ~  (T_new[i] - T[i]) / dt
```

Substituting gives the update rule used in the code:

```
T_new[i] = T[i] + r * (T[i+1] - 2 T[i] + T[i-1]),   r = alpha * dt / dx^2
```

The scheme is stable only if `r <= 0.5`, which `_stability_ratio` checks.

## 6. Link to the PINN (weeks 2 to 3)

The neural network is a function T_net(x, y, z, t). Automatic differentiation gives its derivatives, so the **physics residual** is:

```
f = dT_net/dt - alpha * ( d2T_net/dx2 + d2T_net/dy2 + d2T_net/dz2 )
```

Training reduces `mean(f^2)` at many random "collocation points", plus the error against sensor readings, the initial condition and the boundary conditions. If f is close to zero everywhere, the network obeys the heat equation.

The project brief also mentions Navier-Stokes. That is the fluid-flow equation set. The heat equation above is the part we model first.
