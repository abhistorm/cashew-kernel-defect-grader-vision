"""Cashew kernel defect grader — synthetic vision pipeline from scratch.

Procedural tray renderer, background-distance segmentation with
union-find connected components, hand-crafted shape/colour/texture
features, and a NumPy MLP grader, benchmarked against a colour-threshold
rule baseline on tray-disjoint and lighting-shift test sets.
"""
from .renderer import GRADES, Tray, render_dataset, render_tray
from .segmentation import segment_kernels
from .mlp import MLPGrader

__all__ = ["GRADES", "Tray", "render_tray", "render_dataset",
           "segment_kernels", "MLPGrader"]
__version__ = "1.0.0"
