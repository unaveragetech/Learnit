"""Teachers: a verifier/oracle and an optional OpenAI-compatible LLM.

Teachers answer with a choice *index* (answers are normalised to a letter
before voting), never with free text, so voting is over comparable values.
The LLM teacher is configured purely through environment variables and is
called once per question; nothing is reloaded per question. If its env
vars are unset it is simply absent and the oracle teaches alone.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass

from .tasks import LETTERS, Question

ENV_BASE_URL = "LEARNIT_TEACHER_BASE_URL"
ENV_API_KEY = "LEARNIT_TEACHER_API_KEY"
ENV_MODEL = "LEARNIT_TEACHER_MODEL"


@dataclass
class TeacherAnswer:
    teacher: str
    answer: int | None  # None = abstained / error
    explanation: str = ""


def parse_letter(text: str | None) -> int | None:
    """Extract a choice index from an LLM reply, or None if unparseable."""
    if not text:
        return None
    cleaned = text.strip().upper()
    if cleaned in LETTERS:
        return LETTERS.index(cleaned)
    match = re.search(r"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-D])\b", cleaned)
    if match:
        return LETTERS.index(match.group(1))
    match = re.match(r"\(?([A-D])[\).:\s]", cleaned)
    if match:
        return LETTERS.index(match.group(1))
    return None


class OracleTeacher:
    """Ground-truth teacher: verified answer plus the worked solution."""

    name = "oracle"

    def answer(self, question: Question) -> TeacherAnswer:
        return TeacherAnswer(self.name, question.answer, question.explanation)


class LLMTeacher:
    """OpenAI-compatible chat teacher (works with TokenBroker or any
    compatible endpoint). One HTTP call per question."""

    name = "llm"

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "LLMTeacher | None":
        base_url = os.environ.get(ENV_BASE_URL, "").strip()
        api_key = os.environ.get(ENV_API_KEY, "").strip()
        model = os.environ.get(ENV_MODEL, "").strip()
        if not (base_url and api_key and model):
            return None
        return cls(base_url, api_key, model)

    def answer(self, question: Question) -> TeacherAnswer:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system",
                 "content": "You are a teacher. Answer the multiple-choice "
                            "question with a single letter: A, B, C, or D."},
                {"role": "user", "content": question.prompt()},
            ],
            "temperature": 0,
            "max_tokens": 8,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
        except (urllib.error.URLError, KeyError, IndexError, TypeError,
                json.JSONDecodeError, TimeoutError) as exc:
            return TeacherAnswer(self.name, None, f"teacher error: {exc}")
        return TeacherAnswer(self.name, parse_letter(content),
                             f"LLM teacher replied: {content!r}")


def vote(answers: list[TeacherAnswer]) -> tuple[int | None, bool]:
    """Majority vote over normalised answers.

    Returns (winning index or None, disagreement flag). Ties are broken
    deterministically in favour of the earliest teacher in the list
    (the oracle is always listed first), and any split vote is flagged
    so the engine can log the disagreement.
    """
    cast = [a for a in answers if a.answer is not None]
    if not cast:
        return None, False
    counts = Counter(a.answer for a in cast)
    disagreement = len(counts) > 1
    best = max(counts.values())
    for answer in cast:  # earliest teacher wins a tie
        if counts[answer.answer] == best:
            return answer.answer, disagreement
    return None, disagreement  # unreachable


def build_teachers(use_llm: bool = True) -> list:
    teachers: list = [OracleTeacher()]
    if use_llm:
        llm = LLMTeacher.from_env()
        if llm is not None:
            teachers.append(llm)
    return teachers
