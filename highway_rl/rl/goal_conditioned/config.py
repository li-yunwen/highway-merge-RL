"""Goal-conditioned experiments, archived names and matched evaluation protocol."""

from pathlib import Path

from highway_rl.rl.checkpoint import MILLION

ROOT = Path("outputs/goal_conditioned")
DENSE = ROOT / "dense"
MIXED = ROOT / "mixed"
COLLISION_OUT = ROOT / "ablations" / "collision_penalty"
LOW = ROOT / "ablations" / "learning_rate"
GRADIENTS = MIXED / "gradients"

TRAIN_SEED = 0
OBSERVATIONS = 39
N = 32
STEPS = 128
CHECKPOINT_DECISIONS = MILLION
RESUME_M = 30
TOTAL_M = 60
EXTENDED_M = 100
SELECTED_M = 94
LR_START_M = 90
REDUCED_LR = 3e-5
ABLATION_PENALTY = -30.0
GRADIENT_STAGES = (60, 80, 90, 95, 100)

# The labels in the second column are part of the archived CSV format.
VARIANTS = {
    "collision-penalty": (COLLISION_OUT, "Mixed -30"),
    "learning-rate": (LOW, "Mixed lr01"),
}
POLICIES = {"dense": (DENSE, "Original"), "mixed": (MIXED, "Mixed"), **VARIANTS}

VALIDATION = range(0, 1000)
HELDOUT = range(1000, 2000)
CHUNK = 10  # The original goal and overlap draws depend on this batch size.
GOAL_SEED = 80_000
OVERLAP_SEED = 90_000
GOAL_RANGE = (80, 150)
WORKERS = 8
SPARSE_FACTOR = 3
TRAFFIC = ("empty", "sparse", "dense")
DENSITIES = ("Empty", "Sparse", "Original")
STARTS = ("Lower ramp", "Upper ramp", "Right lane", "Left lane")
START_Y = (-3.5, 7., 0., 3.5)
TARGETS = ("Right", "Left")
TASKS_PER_ROAD = len(STARTS) * len(TARGETS)
STATUS = ("running", "collision", "departure", "success", "miss", "timeout")


def checkpoint(policy, million):
    return POLICIES[policy][0] / f"state_{million * MILLION}.pt"


def is_crossing(policies, split, traffic):
    # Only the original dense validation table includes terminal y and steering slew.
    return policies == ("dense",) and split == "validation" and traffic == "dense"


def destination(policies, million, split, traffic):
    """Retain the filenames read by the paper, diagnostic scripts and galleries."""
    folder = POLICIES[policies[-1]][0]
    if is_crossing(policies, split, traffic):
        return folder / f"crossing_{million}m.csv"
    if policies == ("mixed",) and split == "validation" and traffic == "dense":
        return folder / "validation_dense" / f"{million}m.csv"
    if len(policies) == 2 and (million, split, traffic) == (TOTAL_M, "validation", "all"):
        return folder / "matched.csv"
    if policies == ("mixed",) and split == "heldout" and traffic == "all":
        return folder / f"heldout_{million}m" / "mixed.csv"
    prefix = "matched_" if len(policies) == 2 else ""
    return folder / f"{split}_{million}m" / f"{prefix}{traffic}.csv"


def mixed_dense_table(million, split):
    """Use the dense rows of the full held-out table when available."""
    if split == "heldout":
        combined = destination(("mixed",), million, split, "all")
        if combined.is_file():
            return combined
    return destination(("mixed",), million, split, "dense")
