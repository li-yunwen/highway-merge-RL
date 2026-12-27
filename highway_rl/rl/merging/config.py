"""Single-ramp training runs and deterministic evaluation protocol."""

from pathlib import Path

ROOT = Path("outputs/merging_a2c")
WEB = ROOT / "reports"
MODELS = ("slot", "hybrid", "direct")
TITLES = ("Slot A2C", "Hybrid A2C", "End-to-End A2C", "Rule")
TRAIN_SEEDS = (0, 1, 2)
OBSERVATIONS = 21
N = 32
STEPS = {"slot": 25, "hybrid": 25, "direct": 125}
UPDATES = 2500
CHECKPOINT_UPDATES = 250

VALIDATION = range(0, 1000)
HELDOUT = range(1000, 2000)
CHUNK = 50
WORKERS = 8
STATUS = ("running", "collision", "departure", "success", "unused", "timeout")


def folder(seed, kind):
    return ROOT / f"seed_{seed}" / kind
