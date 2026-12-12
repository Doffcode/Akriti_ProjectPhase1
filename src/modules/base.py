"""Base interface shared by all Akriti detection modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.core.schemas import FrameContext


class BaseModule(ABC):
    name: str = "base"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    @abstractmethod
    def process(self, ctx: FrameContext) -> Any:
        """Process one FrameContext and return module-specific output."""

    def reset(self) -> None:
        """Reset any temporal state (e.g. on new video stream)."""
