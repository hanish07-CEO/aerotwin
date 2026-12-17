# AeroTwin: Physics-Informed Digital Twin of a Turbine Blade

Predicts temperature spread through a turbine blade with a Physics-Informed Neural Network (PINN),
checked against a finite-difference solver, with a 3D dashboard.

## Team
| Role | Member | Branch |
|---|---|---|
| A: Physics Core (PINN) | Aslina Anjum I|Aslina |
| B: Data & Evaluation | Hanish Musini | hanish |
| C: 3D Dashboard | Atthuluri Gaganya | Gaganya |


Team Lead: Aslina (only the Team Lead merges into `main`)

## Layout
- `solver/` finite-difference heat solver (ground truth + benchmark)
- `data/` raw and processed sensor data (large files are not committed)
- `pinn/` models and losses
- `evaluation/` metrics, baselines, physics audit, benchmarks
- `notebooks/` exploration only
- `dashboard/` React + Three.js app
- `docs/` report, slides, work distribution document

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Mock sensor data
python -m data.generate_sensors   # writes data/raw/sensors.csv
python -m data.plot_sensors       # writes docs/sensor_readings.png

## Benchmarks
python -m evaluation.benchmark    # solver speed and error at several grid sizes (see docs/benchmarks.md)

## Workflow
Work on your own branch, commit every day, open a PR to `main` for the Team Lead to merge.
