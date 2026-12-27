"""Compare the two mixed policies on matched validation roads at 60M decisions."""

from ...analysis.performance.traffic_density import compare
from ...config import COLLISION_OUT, MIXED


def report():
    compare(MIXED, COLLISION_OUT, names=("−10", "−30"),
            title="Collision penalty   /   −10 vs. −30", subject="The −30 penalty")


if __name__ == "__main__":
    report()
