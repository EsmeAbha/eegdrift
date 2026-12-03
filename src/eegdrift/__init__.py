"""eegdrift: label-free test-time adaptation for EEG decoders on the SPD manifold.

Companion code for Chowdhury Abha et al., "Adaptive tangent-space features for
cross-session EEG movement-intent decoding under temporally structured test
streams" (Journal of Neural Engineering, provisionally accepted).
"""

from . import spd
from .baselines import EuclideanAlignment, FixedTangentSpace, StaticRecentering
from .covariance import ShrinkageCovariances, shrinkage_covariance
from .diagnostics import (
    BlockStructureReport,
    BlockStructureWarning,
    block_durations,
    block_structure_report,
    contiguous_blocks,
    median_block_duration,
    recommend_memory,
)
from .reference import ExponentialReference, WindowedReference, alpha_from_memory
from .streams import block_labels, reorder_into_blocks, simulate_session
from .tangent import AdaptiveTangentSpace, tangent_features

__version__ = "0.1.0"

__all__ = [
    "spd",
    "AdaptiveTangentSpace",
    "tangent_features",
    "ShrinkageCovariances",
    "shrinkage_covariance",
    "ExponentialReference",
    "WindowedReference",
    "alpha_from_memory",
    "FixedTangentSpace",
    "StaticRecentering",
    "EuclideanAlignment",
    "block_structure_report",
    "recommend_memory",
    "median_block_duration",
    "block_durations",
    "contiguous_blocks",
    "BlockStructureReport",
    "BlockStructureWarning",
    "reorder_into_blocks",
    "block_labels",
    "simulate_session",
]
