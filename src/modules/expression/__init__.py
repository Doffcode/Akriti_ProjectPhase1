"""Module 2: Facial Expression & Aggression Detector (Reddy et al., 2019 NLPCA + SVM)."""

from .detector import ExpressionDetectorModule
from .pipeline import Paper1EmotionPipeline

__all__ = ["ExpressionDetectorModule", "Paper1EmotionPipeline"]
