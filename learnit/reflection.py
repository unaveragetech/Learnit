"""Structured reflection: categorise *why* a student answer was wrong.

Uses the verified answer and the worked solution's operands, not the
length of the reply. The category and rationale are stored in the
memory DB for every attempt.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tasks import LETTERS, Question


@dataclass
class Reflection:
    category: str
    rationale: str


def _as_int(text: str) -> int | None:
    try:
        return int(str(text).strip())
    except ValueError:
        return None


def reflect(question: Question, given: int) -> Reflection:
    correct_text = question.choices[question.answer]
    given_text = question.choices[given]
    if given == question.answer:
        return Reflection(
            "correct",
            f"Chose {LETTERS[given]} ({given_text}), which matches the "
            f"verified answer. {question.explanation}")

    correct = _as_int(correct_text)
    chosen = _as_int(given_text)
    x = question.meta.get("x")
    y = question.meta.get("y")
    prefix = (f"Chose {LETTERS[given]} ({given_text}); verified answer is "
              f"{LETTERS[question.answer]} ({correct_text}). ")

    if correct is not None and chosen is not None:
        if chosen == -correct and correct != 0:
            return Reflection("sign_error",
                              prefix + "Right magnitude, wrong sign. "
                              + question.explanation)
        if question.kind in ("add", "subtract", "multiply") and x is not None \
                and y is not None:
            other_ops = {"add": x - y, "subtract": x + y, "multiply": x + y}
            if chosen == other_ops.get(question.kind):
                return Reflection("wrong_operation",
                                  prefix + "This is the result of the wrong "
                                  "operation on the operands. "
                                  + question.explanation)
        if question.kind == "sequence" and x is not None and y is not None:
            if chosen == x + 2 * y:
                return Reflection("sequence_repeat",
                                  prefix + "Repeated the last shown term "
                                  "instead of adding the step. "
                                  + question.explanation)
            if abs(chosen - correct) == abs(y):
                return Reflection("sequence_step_error",
                                  prefix + "Off by exactly one step. "
                                  + question.explanation)
        if question.kind == "even":
            return Reflection("parity_error",
                              prefix + "Chose an odd number. "
                              + question.explanation)
        if question.kind == "multiple_of_3":
            return Reflection("multiple_error",
                              prefix + "Chosen number is not divisible by 3. "
                              + question.explanation)
        if question.kind in ("greater_than", "largest", "smallest"):
            return Reflection("magnitude_error",
                              prefix + "Comparison went the wrong way. "
                              + question.explanation)
        if abs(chosen - correct) == 1:
            return Reflection("off_by_one",
                              prefix + "Off by one. " + question.explanation)
        if abs(chosen - correct) <= 5:
            return Reflection("near_miss",
                              prefix + f"Close: off by {abs(chosen - correct)}. "
                              + question.explanation)
    return Reflection("other", prefix + question.explanation)
