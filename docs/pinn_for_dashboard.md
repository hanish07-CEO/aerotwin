# PINN data for the dashboard

`dashboard/src/data/pinn.json` holds the trained PINN's results in a size the browser can load.
It is made from `AeroTwin/outputs/` by `python -m evaluation.export_dashboard`.

| key | what it is | where it can go |
|---|---|---|
| `times` | 51 times from 0 to 1 s | `TimeSlider` range |
| `x`, `y` | 26 positions each, from 0 to 1 | blade position |
| `pinn[time][x][y]` | PINN temperature in kelvin | `BladeViewer` colours |
| `solver[time][x][y]` | finite-difference solver temperature in kelvin | comparison view |
| `series` | `{time, pinn, solver}` at the centre point | `TemperatureChart` data |
| `metrics` | error and training time for each model | Model Performance section |

```jsx
import pinn from "../data/pinn.json";

<LineChart data={pinn.series}>   // then <Line dataKey="pinn" /> and <Line dataKey="solver" />
```

Two things to know:

- The slider runs from 0 to 10 s today, but the PINN was trained from 0 to 1 s.
- The PINN was trained on a unit square, not on the airfoil shape. To colour the 3D blade, map
  `x` to the chord (0 to 2 in the viewer) and `y` to the span (0 to 5). Say in the demo that this
  is a mapping onto the blade and not a solution on the real blade shape.
