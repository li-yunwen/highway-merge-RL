# Report figures

Run these commands from the Highway project root.

```sh
python3 -B report/05_final_report/scripts/task.py
.venv/bin/python -B report/05_final_report/scripts/control.py
.venv/bin/python -B report/05_final_report/scripts/network.py
.venv/bin/python -B report/05_final_report/scripts/plots.py
.venv/bin/python -B report/05_final_report/scripts/cross.py
```

The task diagram uses the system Python with PyGObject, pycairo and librsvg.
`task.py` draws both roads, labels and trajectories, using the vector cars
from `assets/merge_task.svg` and the positions in `road1782.json`.
Pass `--from-slides` to read the same cars directly from the project's
`04_final_ppt/assets/On_Ramp_Gap_Cubic_Path.svg`.
The control and network diagrams are drawn in Python and exported as PDF and SVG.
The plots use `plotdata.npz` and `road1782.json` and export PDF and PNG files. Figure 5 also exports an SVG.
Outputs go to `report/05_final_report/build/figures/`. Use `--out-dir PATH` to
select another directory. To update the manuscript, copy the desired PDFs to
`report/05_final_report/assets/` and run `make -C report/05_final_report`.

| Figure | Script | Contents |
|---|---|---|
| 1 | `task.py` | `Fig1_tasks.pdf` and `Fig1_tasks.svg` show the two success tests and the paired trajectories on road 1782. |
| 2 | `control.py` | `Fig2_control.pdf` and `Fig2_control.svg` show the three single-ramp control architectures. |
| 3 | `network.py` | `Fig3_network.pdf` and `Fig3_network.svg` show the actor and critic layers and outputs. |
| 4 | `plots.py` | `training.pdf` shows success over 50-update windows across seeds 0–2. |
| 5 | `cross.py` | `trajectories.pdf` and `trajectories.svg` compare all three policies on road 1724, seed 2, with synchronized Hybrid and End-to-End frames. |
| 6 | `goal_paired_1925.py` | `goal_paired_1925.pdf` shows both target lanes from one start on road 1925. |
| 7 | `plots.py` | `goal_training.pdf` plots goal-conditioned training success and collision rates in windows of 500,000 decisions. |
| 8 | `plots.py` | `paired.pdf` shows the recorded position and speed for both goals on road 1782. |
| 9 | `plots.py` | `masking.pdf` summarizes 16 masks across the same 76,752 states. |

Figures 2–5 and 7–9 use NumPy and Matplotlib 3.8.2. The figures use Times
New Roman at 8 pt after LaTeX scaling. If you change the width of a figure
in LaTeX, update the placement width in `figure_style.py` or its caller.
Figure 1 sets its column width in `task.py`.

## Optional data refresh

```sh
.venv/bin/python -B report/05_final_report/scripts/data.py
```

This replaces the local `plotdata.npz` using the project's training logs,
frozen checkpoints, recorded trials and masking outputs. It replays the three
policies on the CPU and prints checks of the reported results. The input
files are listed in the [report README](../README.md).
