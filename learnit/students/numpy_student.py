"""NumPy students: the runnable proof that the loop teaches.

Each choice is scored from engineered relation features between the
choice value and the question operands (closeness to x+y, x-y, x*y,
x+3y, parity, magnitude, ...), interacted with the task kind. The model
must learn *which relation each kind of question asks for*; it starts
near chance and is trained on teacher-corrected fit-split failures plus
replayed examples it already answers correctly. Held-out questions are
never trained on; a validation split selects the checkpoint to keep.

Honest scope: the features encode candidate relations, so this proves
the teaching loop (disjoint splits, teacher-corrected training with
replay, validation checkpoint selection, held-out measurement), not
language-model ability. For real LLM self-teaching use the Hugging
Face student in hf_student.py.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from ..tasks import KINDS, Question
from .base import Student, StudentProfile

_KIND_INDEX = {kind: i for i, kind in enumerate(KINDS)}
_N_REL = 14
_N_HASH = 32
FEATURE_DIM = len(KINDS) * _N_REL + _N_HASH


def _close(value: float, target: float) -> float:
    return 1.0 / (1.0 + abs(value - target))


def _relations(question: Question, choice_text: str,
               choice_values: list[float] | None = None) -> np.ndarray:
    try:
        c = float(str(choice_text).strip())
    except ValueError:
        c = 0.0
    x = float(question.meta.get("x", 0) or 0)
    y = float(question.meta.get("y", 0) or 0)
    return np.array([
        1.0,                                        # bias
        max(-2.0, min(2.0, c / 25.0)),              # magnitude
        _close(c, x + y),
        _close(c, x - y),
        _close(c, x * y),
        _close(c, x + 3 * y),                       # sequence next term
        _close(c, x + 2 * y),                       # sequence last shown
        _close(c, x),
        1.0 if int(c) % 2 == 0 else -1.0,           # even
        1.0 if int(c) % 3 == 0 else -1.0,           # multiple of 3
        float(np.tanh((c - x) / 10.0)),             # greater than x
        1.0 if c > 0 else -1.0,                     # positive
        _relative(c, choice_values),                # vs other choices
        _relative_rank(c, choice_values),           # position in range
    ], dtype=np.float64)


def _relative(c: float, values: list[float] | None) -> float:
    if not values:
        return 0.0
    return float(np.tanh((c - float(np.mean(values))) / 25.0))


def _relative_rank(c: float, values: list[float] | None) -> float:
    if not values or max(values) == min(values):
        return 0.0
    return 2.0 * (c - min(values)) / (max(values) - min(values)) - 1.0


def _hash_features(question: Question, choice_text: str) -> np.ndarray:
    """Hashed bag-of-words for custom (non-numeric) questions."""
    vec = np.zeros(_N_HASH, dtype=np.float64)
    tokens = re.findall(r"[a-z0-9]+", (question.text + " " + choice_text).lower())
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        vec[digest[0] % _N_HASH] += 1.0 if digest[1] % 2 else -1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def featurize(question: Question, feature_view: str = "full") -> np.ndarray:
    """Return a (4, FEATURE_DIM) matrix, one row per choice."""
    kind_idx = _KIND_INDEX.get(question.kind)
    rows = []
    for choice in question.choices:
        values = []
        for other in question.choices:
            try:
                values.append(float(str(other).strip()))
            except ValueError:
                values.append(0.0)
        rel = _relations(question, choice, values)
        if feature_view == "coarse":
            rel = np.where(np.abs(rel) > 0.9, np.sign(rel), rel * 0.25)
        interactions = np.zeros(len(KINDS) * _N_REL, dtype=np.float64)
        if kind_idx is not None:
            start = kind_idx * _N_REL
            interactions[start:start + _N_REL] = rel
        # Hash features are for custom questions; on procedural kinds they
        # only add cross-kind interference, so they stay off there.
        hashed = (_hash_features(question, choice)
                  if feature_view == "full" and kind_idx is None
                  else np.zeros(_N_HASH))
        rows.append(np.concatenate([interactions, hashed]))
    return np.vstack(rows)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


class NumpyStudent(Student):
    """Linear or small-MLP choice scorer trained with cross-entropy."""

    def __init__(self, profile: StudentProfile, seed: int,
                 architecture: str = "linear", hidden: int = 24):
        self.profile = profile
        self.architecture = architecture
        self.rng = np.random.default_rng(seed)
        scale = 0.05
        if architecture == "mlp":
            self.w1 = self.rng.normal(0, scale, (FEATURE_DIM, hidden))
            self.b1 = np.zeros(hidden)
            self.w2 = self.rng.normal(0, scale, hidden)
            self.b2 = 0.0
        elif architecture == "linear":
            self.w = self.rng.normal(0, scale, FEATURE_DIM)
        else:
            raise ValueError(f"unknown architecture: {architecture}")

    def _scores(self, features: np.ndarray) -> np.ndarray:
        if self.architecture == "linear":
            return features @ self.w
        hidden = np.tanh(features @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def predict(self, question: Question) -> int:
        features = featurize(question, self.profile.feature_view)
        return int(np.argmax(self._scores(features)))

    def learn(self, corrections: list[tuple[Question, int]]) -> float:
        if not corrections:
            return 0.0
        batch = [(featurize(q, self.profile.feature_view), target)
                 for q, target in corrections]
        lr = self.profile.learning_rate
        first_loss = None
        for _ in range(self.profile.epochs):
            order = self.rng.permutation(len(batch))
            epoch_loss = 0.0
            for idx in order:
                features, target = batch[idx]
                if self.architecture == "linear":
                    probs = _softmax(features @ self.w)
                    epoch_loss += -np.log(max(probs[target], 1e-12))
                    grad_scores = probs.copy()
                    grad_scores[target] -= 1.0
                    self.w -= lr * (features.T @ grad_scores) / len(batch) * 4
                else:
                    hidden = np.tanh(features @ self.w1 + self.b1)
                    probs = _softmax(hidden @ self.w2 + self.b2)
                    epoch_loss += -np.log(max(probs[target], 1e-12))
                    grad_scores = probs.copy()
                    grad_scores[target] -= 1.0
                    grad_w2 = hidden.T @ grad_scores
                    grad_hidden = np.outer(grad_scores, self.w2) * (1 - hidden ** 2)
                    self.w2 -= lr * grad_w2 / len(batch) * 4
                    self.b2 -= lr * grad_scores.sum() / len(batch) * 4
                    self.w1 -= lr * (features.T @ grad_hidden) / len(batch) * 4
                    self.b1 -= lr * grad_hidden.sum(axis=0) / len(batch) * 4
            if first_loss is None:
                first_loss = epoch_loss / len(batch)
        return float(first_loss or 0.0)

    def snapshot(self) -> dict:
        """Deep copy of the weights (and RNG state) for checkpoint selection."""
        if self.architecture == "linear":
            weights = {"w": self.w.copy()}
        else:
            weights = {"w1": self.w1.copy(), "b1": self.b1.copy(),
                       "w2": self.w2.copy(), "b2": float(self.b2)}
        return {"architecture": self.architecture, "weights": weights,
                "rng_state": self.rng.bit_generator.state}

    def restore(self, snapshot: dict) -> None:
        if snapshot["architecture"] != self.architecture:
            raise ValueError("snapshot architecture does not match student")
        weights = snapshot["weights"]
        if self.architecture == "linear":
            self.w = weights["w"].copy()
        else:
            self.w1 = weights["w1"].copy()
            self.b1 = weights["b1"].copy()
            self.w2 = weights["w2"].copy()
            self.b2 = float(weights["b2"])
        self.rng.bit_generator.state = snapshot["rng_state"]

    def save_checkpoint(self, path: str) -> None:
        if self.architecture == "linear":
            np.savez(path, w=self.w)
        else:
            np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)


def default_students(seed: int) -> list[NumpyStudent]:
    profiles = [
        StudentProfile("ada-linear", style="concise", tone="formal",
                       strategy="direct answer", learning_rate=0.5,
                       epochs=40, feature_view="full"),
        StudentProfile("babbage-mlp", style="elaborate", tone="casual",
                       strategy="explain first", learning_rate=0.3,
                       epochs=60, feature_view="full"),
        StudentProfile("curie-coarse", style="concise", tone="casual",
                       strategy="relations only", learning_rate=0.5,
                       epochs=40, feature_view="relations"),
    ]
    architectures = ["linear", "mlp", "linear"]
    return [NumpyStudent(profile, seed + 101 * (i + 1), arch)
            for i, (profile, arch) in enumerate(zip(profiles, architectures))]
