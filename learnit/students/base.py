"""Common student interface.

A student predicts a choice index and learns from teacher corrections:
(question, correct index) pairs for questions it previously got wrong.
Profiles keep the original idea (style / tone / strategy) but every field
now maps to a real knob: feature view, learning rate, or epochs.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..tasks import Question


@dataclass
class StudentProfile:
    name: str
    style: str = "concise"
    tone: str = "formal"
    strategy: str = "direct answer"
    learning_rate: float = 0.3
    epochs: int = 30
    feature_view: str = "full"  # full | relations | coarse


class Student:
    profile: StudentProfile

    @property
    def name(self) -> str:
        return self.profile.name

    def predict(self, question: Question) -> int:
        raise NotImplementedError

    def learn(self, corrections: list[tuple[Question, int]]) -> float:
        """Train on corrections; return mean loss before the update."""
        raise NotImplementedError

    def save_checkpoint(self, path: str) -> None:
        """Optional; only called when checkpointing is explicitly enabled."""
