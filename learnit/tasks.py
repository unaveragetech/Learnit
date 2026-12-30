"""Procedurally generated, verifiable multiple-choice tasks.

Every generated question has exactly one correct choice and a worked
solution, so a teacher correction is checkable ground truth rather than
another model's opinion. Train and held-out splits are disjoint by
construction: questions are deduplicated on (text, choices) before the
split, and the engine only ever trains on the fit part of the train
split (failures plus replay); validation is for checkpoint selection.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

LETTERS = "ABCD"

KINDS = (
    "add",
    "subtract",
    "multiply",
    "sequence",
    "even",
    "multiple_of_3",
    "greater_than",
    "largest",
    "smallest",
)


@dataclass
class Question:
    text: str
    choices: list[str]
    answer: int  # index into choices
    explanation: str
    kind: str = "custom"
    meta: dict = field(default_factory=dict)
    qid: str = ""

    @property
    def answer_letter(self) -> str:
        return LETTERS[self.answer]

    def prompt(self) -> str:
        lines = [self.text]
        for i, choice in enumerate(self.choices):
            lines.append(f"{LETTERS[i]}. {choice}")
        lines.append("Answer with a single letter (A, B, C, or D).")
        return "\n".join(lines)

    def key(self) -> tuple:
        return (self.text.strip().lower(), tuple(c.strip().lower() for c in self.choices))


def _shuffle_choices(rng: random.Random, correct: int, distractors: list[int]):
    """Return (choices, answer_index) with unique values, or None if not unique."""
    values = [correct] + list(distractors)
    if len(set(values)) != len(values) or len(values) != 4:
        return None
    order = list(range(4))
    rng.shuffle(order)
    choices = [str(values[i]) for i in order]
    return choices, order.index(0)


def _near_misses(rng: random.Random, correct: int, extra: list[int]) -> list[int]:
    pool = [correct + d for d in (1, -1, 2, -2, 10, -10, 5, -5)] + list(extra)
    rng.shuffle(pool)
    picked: list[int] = []
    for value in pool:
        if value != correct and value not in picked:
            picked.append(value)
        if len(picked) == 3:
            break
    return picked


def _make(rng: random.Random, kind: str) -> Question | None:
    if kind == "add":
        x, y = rng.randint(3, 89), rng.randint(3, 89)
        correct = x + y
        got = _shuffle_choices(rng, correct, _near_misses(rng, correct, [x - y, x * y]))
        if not got:
            return None
        choices, ans = got
        return Question(f"What is {x} + {y}?", choices, ans,
                        f"{x} + {y} = {correct}.", kind, {"x": x, "y": y})
    if kind == "subtract":
        x, y = rng.randint(10, 99), rng.randint(3, 60)
        correct = x - y
        got = _shuffle_choices(rng, correct, _near_misses(rng, correct, [y - x, x + y]))
        if not got:
            return None
        choices, ans = got
        return Question(f"What is {x} - {y}?", choices, ans,
                        f"{x} - {y} = {correct}.", kind, {"x": x, "y": y})
    if kind == "multiply":
        x, y = rng.randint(3, 19), rng.randint(3, 15)
        correct = x * y
        got = _shuffle_choices(rng, correct, _near_misses(rng, correct, [x + y, x * (y + 1)]))
        if not got:
            return None
        choices, ans = got
        return Question(f"What is {x} x {y}?", choices, ans,
                        f"{x} x {y} = {correct}.", kind, {"x": x, "y": y})
    if kind == "sequence":
        x, y = rng.randint(2, 40), rng.randint(2, 12)  # start, step
        terms = [x, x + y, x + 2 * y]
        correct = x + 3 * y
        got = _shuffle_choices(rng, correct,
                               _near_misses(rng, correct, [x + 2 * y, correct + y]))
        if not got:
            return None
        choices, ans = got
        text = f"What comes next in the sequence {terms[0]}, {terms[1]}, {terms[2]}, ?"
        return Question(text, choices, ans,
                        f"Each term increases by {y}, so the next term is "
                        f"{terms[2]} + {y} = {correct}.", kind, {"x": x, "y": y})
    if kind == "even":
        correct = rng.randrange(4, 200, 2)
        distractors = []
        while len(distractors) < 3:
            value = rng.randrange(3, 200, 2)
            if value not in distractors:
                distractors.append(value)
        got = _shuffle_choices(rng, correct, distractors)
        if not got:
            return None
        choices, ans = got
        return Question("Which of these numbers is even?", choices, ans,
                        f"{correct} is divisible by 2; the other choices are odd.",
                        kind, {"x": 0, "y": 0})
    if kind == "multiple_of_3":
        correct = 3 * rng.randint(2, 60)
        distractors = []
        while len(distractors) < 3:
            value = rng.randint(4, 180)
            if value % 3 != 0 and value not in distractors:
                distractors.append(value)
        got = _shuffle_choices(rng, correct, distractors)
        if not got:
            return None
        choices, ans = got
        return Question("Which of these numbers is a multiple of 3?", choices, ans,
                        f"{correct} = 3 x {correct // 3}; the other choices are not "
                        f"divisible by 3.", kind, {"x": 0, "y": 0})
    if kind == "greater_than":
        x = rng.randint(20, 90)
        correct = x + rng.randint(1, 30)
        distractors = []
        while len(distractors) < 3:
            value = x - rng.randint(1, 19)
            if value not in distractors:
                distractors.append(value)
        got = _shuffle_choices(rng, correct, distractors)
        if not got:
            return None
        choices, ans = got
        return Question(f"Which of these numbers is greater than {x}?", choices, ans,
                        f"{correct} > {x}; the other choices are all below {x}.",
                        kind, {"x": x, "y": 0})
    if kind in ("largest", "smallest"):
        values = rng.sample(range(3, 200), 4)
        correct = max(values) if kind == "largest" else min(values)
        distractors = [v for v in values if v != correct]
        got = _shuffle_choices(rng, correct, distractors)
        if not got:
            return None
        choices, ans = got
        word = "largest" if kind == "largest" else "smallest"
        return Question(f"Which of these numbers is the {word}?", choices, ans,
                        f"Comparing {', '.join(str(v) for v in values)}, the {word} "
                        f"is {correct}.", kind, {"x": 0, "y": 0})
    raise ValueError(f"unknown task kind: {kind}")


def generate_pool(n: int, seed: int) -> list[Question]:
    """Generate n unique questions, kinds balanced round-robin."""
    rng = random.Random(seed)
    pool: list[Question] = []
    seen: set[tuple] = set()
    attempts = 0
    while len(pool) < n:
        attempts += 1
        if attempts > n * 100:
            raise RuntimeError("could not generate enough unique questions")
        question = _make(rng, KINDS[len(pool) % len(KINDS)])
        if question is None or question.key() in seen:
            continue
        seen.add(question.key())
        question.qid = f"gen-{len(pool)}"
        pool.append(question)
    return pool


def split_pool(pool: list[Question], train_size: int, heldout_size: int,
               seed: int) -> tuple[list[Question], list[Question]]:
    """Shuffle and split; asserts the splits share no question."""
    if train_size + heldout_size > len(pool):
        raise ValueError("split sizes exceed pool size")
    rng = random.Random(seed + 7919)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    train = shuffled[:train_size]
    heldout = shuffled[train_size:train_size + heldout_size]
    overlap = {q.key() for q in train} & {q.key() for q in heldout}
    if overlap:
        raise AssertionError(f"train/held-out overlap: {len(overlap)} questions")
    return train, heldout


def make_splits(train_size: int, heldout_size: int,
                seed: int) -> tuple[list[Question], list[Question]]:
    return split_pool(generate_pool(train_size + heldout_size, seed),
                      train_size, heldout_size, seed)


def val_size_for(train_size: int, val_fraction: float) -> int:
    """Validation size carved from a train pool of ``train_size``."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if val_fraction == 0.0 or train_size == 0:
        return 0
    # Keep at least one fit and one validation question when possible.
    return max(1, min(train_size - 1, round(train_size * val_fraction)))


def split_train_val(train: list[Question], val_fraction: float = 0.2,
                    seed: int = 42) -> tuple[list[Question], list[Question]]:
    """Carve a validation split out of the train pool only.

    The held-out set is never involved: corrections come from fit-split
    failures and the validation split is used only to select which
    generation's checkpoint to keep. Deterministic given ``seed``; the
    two splits are disjoint by construction.
    """
    val_size = val_size_for(len(train), val_fraction)
    if val_size == 0:
        return list(train), []
    rng = random.Random(seed + 104729)
    shuffled = list(train)
    rng.shuffle(shuffled)
    val = shuffled[:val_size]
    fit = shuffled[val_size:]
    overlap = {q.key() for q in fit} & {q.key() for q in val}
    if overlap:
        raise AssertionError(f"fit/val overlap: {len(overlap)} questions")
    return fit, val


def load_jsonl(path: str | Path) -> list[Question]:
    """Load custom MC questions from JSONL.

    One object per line:
      {"question": "...", "choices": ["...", "...", "...", "..."],
       "answer": "B" | 1 | "<exact choice text>", "explanation": "..."}
    Exact duplicate questions are dropped so they cannot leak across splits.
    """
    questions: list[Question] = []
    seen: set[tuple] = set()
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                text = str(row.get("question") or row.get("text") or "").strip()
                choices = [str(c) for c in row["choices"]]
                raw_answer = row["answer"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: bad record ({exc})") from exc
            if not text or len(choices) != 4:
                raise ValueError(f"{path}:{lineno}: need question text and 4 choices")
            if isinstance(raw_answer, int):
                answer = raw_answer
            elif isinstance(raw_answer, str) and raw_answer.strip().upper() in LETTERS \
                    and len(raw_answer.strip()) == 1:
                answer = LETTERS.index(raw_answer.strip().upper())
            elif raw_answer in choices:
                answer = choices.index(raw_answer)
            else:
                raise ValueError(f"{path}:{lineno}: unrecognised answer {raw_answer!r}")
            if not 0 <= answer < 4:
                raise ValueError(f"{path}:{lineno}: answer index out of range")
            question = Question(text, choices, answer,
                                str(row.get("explanation") or "Verified answer: "
                                    f"{LETTERS[answer]}. {choices[answer]}"),
                                str(row.get("kind") or "custom"), {}, f"jsonl-{lineno}")
            if question.key() in seen:
                continue
            seen.add(question.key())
            questions.append(question)
    if not questions:
        raise ValueError(f"{path}: no questions found")
    return questions
