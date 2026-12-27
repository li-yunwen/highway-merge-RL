# From Single-Ramp Merging to Goal-Conditioned Highway Driving

Yunwen Li · Deep Reinforcement Learning · Tsinghua University · Fall 2026

The seven-page IEEE conference paper is in `final_report.pdf`. It compares
Slot, Hybrid, and End-to-End A2C on a single entrance ramp, then tests whether
one goal-conditioned policy can reach either target lane from four starting
lanes across empty, sparse, and dense traffic.

## Build the paper

Run this command from the repository root.

```sh
make -C report/05_final_report
```

The Makefile runs `latexmk` with pdfLaTeX and BibTeX, writes intermediate
files to `build/`, and copies `build/main.pdf` to `final_report.pdf`.
Use a TeX installation with IEEEtran, its bibliography style, and the
packages listed in `main.tex`. The supplied figure PDFs embed their fonts.
Building the paper requires no Python environment, training outputs, or
local installation of Times New Roman.

## Edit the manuscript

| File | Contents |
|---|---|
| `main.tex` | Title, author, packages, section order, and reference layout |
| `sections/abstract.tex` | Abstract, included from `introduction.tex` |
| `sections/introduction.tex` | Keywords, Introduction, Related Work, and Fig. 1 |
| `sections/method.tex` | Method, Figs. 2–3, and Eqs. (1)–(6) |
| `sections/experiments.tex` | Experiments and Analysis, Figs. 4–8, Tables I–V, and Eq. (7) |
| `sections/conclusion.tex` | Discussion and Limitations, and Conclusion |
| `bibliography/references.bib` | Bibliography entries |

## Figures in the paper

LaTeX reads the PDFs in `assets/`. The scripts below live in `scripts/`.

| Fig. | PDF | Script | What it shows |
|---|---|---|---|
| 1 | `Fig1_tasks.pdf` | `task.py` | Single-ramp and goal-conditioned tasks. Panel (b) uses the upper-ramp trajectories from road 1782 in `road1782.json`. |
| 2 | `Fig2_control.pdf` | `control.py` | How the three policies divide acceleration and steering control with the conventional trackers |
| 3 | `Fig3_network.pdf` | `network.py` | Separate actor and critic networks with 21 or 39 inputs |
| 4 | `training.pdf` | `plots.py` | Single-ramp success over 50-update windows, with the range across three training seeds |
| 5 | `trajectories.pdf` | `cross.py` | Road 1724, training seed 2. The three policies merge ahead of or behind the same vehicle. |
| 6 | `goal_paired_1925.pdf` | `goal_paired_1925.py` | Two target lanes from the same left-lane start on dense road 1925. Both trials finish in 8.5 s. |
| 7 | `Fig8_speed.pdf` | `fig8_speed.py` | Ego speed on road 1624 with no traffic, one car 50 m ahead, or one car 50 m behind |
| 8 | `goal_training.pdf` | `plots.py` | Goal-conditioned training success and collisions. The dashed line marks the matched 60M comparison. |

Figure 7 retains its earlier filename, `Fig8_speed.pdf`. Figure numbers
follow the order of the figures in the manuscript.

## Redraw the figures

Run the commands from the repository root. They write previews to
`report/05_final_report/build/figures/` and leave the paper's assets intact.
To update the paper, copy the desired PDFs into `assets/` and rebuild.
If you change the vehicle artwork, also update `assets/Fig1_tasks.svg`,
which Figures 5 and 6 read through `replay_art.py`.

The scripts use Times New Roman. The project virtual environment supplies
NumPy, Matplotlib, and PyTorch. The system Python needs PyGObject, pycairo,
and librsvg. Figures 5 and 6 also use MuPDF's `mutool`.

```sh
s=report/05_final_report/scripts
/usr/bin/python3 -B "$s/task.py"
.venv/bin/python -B "$s/control.py"
.venv/bin/python -B "$s/network.py"
.venv/bin/python -B "$s/plots.py"
.venv/bin/python -B "$s/cross.py"
```

These commands use the saved artwork, `road1782.json`, and `plotdata.npz`.
The extra `paired` and `masking` plots produced by `plots.py` are outside
the paper. To refresh `plotdata.npz` from the original logs, checkpoints,
and diagnostics, run `.venv/bin/python -B report/05_final_report/scripts/data.py`.
This overwrites the saved array file.

Figures 6 and 7 replay frozen policies on the CPU using the 94M mixed and
60M dense checkpoints, respectively, under `outputs/goal_conditioned/`.

```sh
/usr/bin/python3 -B report/05_final_report/scripts/goal_paired_1925.py
.venv/bin/python -B report/05_final_report/scripts/fig8_speed.py
```

Figure 6 calls `goal_sequences.py` to check the replay against the dense rows
of `outputs/goal_conditioned/mixed/heldout_94m/mixed.csv` and the corresponding
trajectories in `dense.npz`. A standalone dense evaluation uses `dense.csv`
when the full table is absent.
Figure 7 writes the three speed traces to `build/figures/road1624.csv`.
The reference copy is `scripts/road1624.csv`.

## Experiment records

All `outputs/` paths are relative to the repository root. The validation
roads use seeds 0–999 and the held-out roads use seeds 1000–1999.

### Training (Table I)

Run the training modules from the repository root with CUDA available.
Both trainers resume from the latest checkpoint in each run's output
directory and skip completed runs.

For single-ramp merging, `highway_rl/rl/merging/train.py` trains Slot,
Hybrid, and End-to-End for each specified seed. `setup.py` defines the
networks and rollouts, and `config.py` sets the training parameters.

```sh
for seed in 0 1 2; do
    .venv/bin/python -m highway_rl.rl.merging.train "$seed"
done
```

Goal-conditioned training uses seed 0 and runs to 60M decisions per
distribution. Dense traffic is the default. The last command requires
the 60M mixed checkpoint and extends that run to 100M decisions.

```sh
.venv/bin/python -m highway_rl.rl.goal_conditioned.train --traffic dense
.venv/bin/python -m highway_rl.rl.goal_conditioned.train --traffic mixed
.venv/bin/python -m highway_rl.rl.goal_conditioned.train --traffic mixed --extend
```

### Single-ramp merging

- **Section IV-B and Fig. 4** use
  `outputs/merging_a2c/seed_{0,1,2}/{slot,hybrid,direct}/training.csv`.
  The first row records episodes completed before the first gradient update.
  Figure 4 starts with the first 50 updates. For each window, divide successes
  by completed episodes within each seed, then average the three rates.
- **Table II** uses the held-out rows of `outputs/merging_a2c/episodes.csv`.
  A2C entries report the mean and sample standard deviation across training
  seeds. Merge times include successful trials only.

### Goal-conditioned driving

Run the following commands from the repository root with the trained
checkpoints in `outputs/`. `--policy` selects the training distribution and
`--traffic` selects the traffic at evaluation. Each road supplies eight trips.

```sh
e=highway_rl.rl.goal_conditioned.evaluate
# Tables III and IV
.venv/bin/python -m "$e" --policy mixed --million 94 --split heldout --traffic all
# Fig. 6
.venv/bin/python -m "$e" --policy mixed --million 94 --split heldout --traffic dense --save-trajectories
# Table V
.venv/bin/python -m "$e" --policy both --million 60 --split validation --traffic all
```

- **Tables III–IV and Fig. 6** use the mixed-traffic policy selected at
  **94M decisions**. It reached 91.80% success on dense validation roads.
  The checkpoint is `outputs/goal_conditioned/mixed/state_94000000.pt`.
  In `outputs/goal_conditioned/mixed/heldout_94m/mixed.csv`, group trials by
  `road`, `density`, and `origin`. Each pair shares a start and goal distance.
  Both target lanes must succeed for the pair to count. The policy completed
  23,139 of 24,000 trips (96.41%) and 11,309 of 12,000 pairs (94.24%).
- **Table V** compares dense-only and mixed training at **60M decisions**
  using `outputs/goal_conditioned/mixed/matched.csv`. Each CSV row records
  one trial. Each table row summarizes 8,000 validation trials for one
  combination of training distribution and evaluation density.
  In the CSV, `Original` in the `policy` column means
  dense-only training, and `Original` in the `density` column means dense traffic.
- **Figure 7 and Section IV-D** use the dense-only checkpoint
  `outputs/goal_conditioned/dense/state_60000000.pt`. The speed plot shows one held-out
  road. The validation diagnostics in `outputs/goal_conditioned/dense/` include
  `audit_60m.npz`, `empty_drives.npz`, and `without_lateral_velocity.npy`.
  The archived observation counts in Section V come from `empty_probes.npz`.
- **Figure 8** uses `outputs/goal_conditioned/dense/training.csv` and
  `outputs/goal_conditioned/mixed/training.csv` for training seed 0. Each rollout
  goes into the 500,000-decision window containing its last decision. Rates
  use all completed trips in the window, including missed goals. The mixed
  training curve continues to **100M decisions**.
