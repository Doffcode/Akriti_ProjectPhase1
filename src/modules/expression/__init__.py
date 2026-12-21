"""Module 2: Facial Expression & Context Emotion Detector (HSEmotion + EMOTIC fallback)."""

from .detector import ExpressionDetectorModule
from .emotic_fallback import EmoticContextFallback, EmoticDualStreamNet
from .hsemotion_backend import HSEmotionBackend
from .pipeline import Paper1EmotionPipeline

__all__ = [
    "EmoticContextFallback",
    "EmoticDualStreamNet",
    "ExpressionDetectorModule",
    "HSEmotionBackend",
    "Paper1EmotionPipeline",
]
