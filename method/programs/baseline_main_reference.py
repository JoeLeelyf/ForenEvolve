"""Frozen raw probe; evaluation support includes the half-scale crop cohort."""
from programs.baseline_linear_probe import PROGRAM as LinearProbe


class MainReference(LinearProbe):
    tier = "T0"
    views = ("raw", "scale_half")


PROGRAM = MainReference
