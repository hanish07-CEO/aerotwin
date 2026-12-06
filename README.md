# AeroTwin — Role A: Complete Physics Core Project (Weeks 1–4)

**Project 1:** AeroTwin — Physics-Informed Neural Networks (PINNs)
**Role:** Role A — Physics Core (PINN)
**Milestones Covered:** 0, 5 (Week 1), 6 (Week 2), 7 (Mid Review), 8 (Week 3), 9 (Week 4) + Final Report Model Section

## Complete Repository Structure
```text
.
├── README.md
├── requirements.txt
├── configs/
│   └── aerotwin_config.yaml
├── docs/
│   └── role_a_model_report.md         # Final Deliverable Lead (Model Section)
├── notebooks/
│   └── aerotwin_role_a_complete.ipynb # Interactive Weeks 1–4 walkthrough
├── src/
│   ├── __init__.py
│   ├── heat_pde.py                    # Week 1: 2D/3D Heat PDE & standalone FD solver
│   ├── dataset.py                     # Week 1 & 2: Sensor dataset + collocation sampler
│   ├── model.py                       # Weeks 1–3: HeatMLP & InverseHeatPINN
│   ├── physics_loss.py                # Week 2: torch.autograd.grad heat PDE residual loss
│   ├── train_week1_mlp.py             # Week 1 (M5): Plain MLP baseline trainer
│   ├── train_week2_pinn.py            # Week 2 (M6): Scratch PyTorch PINN trainer
│   ├── deepxde_pinn.py                # Mid Review (M7): DeepXDE rebuild + Physics Audit
│   ├── train_week3_inverse.py         # Week 3 (M8): Trainable alpha inverse discovery
│   └── tune_week4_gpu.py              # Week 4 (M9): Loss tuning, GPU benchmark & JSON export
└── tests/
    └── test_role_a_pipeline.py        # pytest verification suite
```

## Quick Start in VS Code
Open this extracted folder directly in VS Code (**File → Open Folder…**), open a terminal (`Ctrl+``), and run:

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Each Week's Assigned Deliverable
```bash
# Run automated unit tests first
pytest tests/test_role_a_pipeline.py

# Week 1 (Milestone 5): Basic PyTorch MLP — T from (x, y, t)
python src/train_week1_mlp.py

# Week 2 (Milestone 6): PINN from scratch — Autograd Physics Loss
python src/train_week2_pinn.py

# Mid Review (Milestone 7): DeepXDE Rebuild + Uninstrumented Region Physics Audit
python src/deepxde_pinn.py

# Week 3 (Milestone 8): Inverse Problem — Recover trainable alpha across noise & seeds
python src/train_week3_inverse.py --noise-levels 0,5,10,20 --num-seeds 3

# Week 4 (Milestone 9): Loss Weighting Sweep, GPU 3D Benchmark & Role C/D JSON Export
python src/tune_week4_gpu.py --dimension 2d
```

All checkpoints, audit JSONs, inverse discovery reports, and Role C dashboard exports are saved automatically into `artifacts/`.
