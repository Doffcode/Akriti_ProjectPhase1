"""Module 4: Multi-modal Threat Fusion, Evidence Store, Visualization, and Integrated Pipeline."""

from .engine import ThreatFusionEngine
from .evidence import EvidenceStore
from .pipeline import SurveillancePipeline
from .visualizer import annotate_frame

__all__ = ["EvidenceStore", "SurveillancePipeline", "ThreatFusionEngine", "annotate_frame"]
