"""Matched evaluations of the two mixed-traffic ablations."""
from ..config import EXTENDED_M, TOTAL_M


def comparison(variant, million, traffic):
    """Compare the same checkpoint and road draws under both training settings."""
    if variant == "learning-rate":
        default_million, default_traffic = EXTENDED_M, "dense"
    else:
        default_million, default_traffic = TOTAL_M, "all"
    return ("mixed", variant), default_million if million is None else million, traffic or default_traffic
