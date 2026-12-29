"""The teaching loop.

Per student, per generation:
  1. Evaluate on the train split; collect failures.
  2. Teachers vote on each failure (answers normalised to a letter,
     ties to the earliest teacher, disagreements logged).
  3. Reflect on each error (category + rationale) and log everything
     to the SQLite memory.
  4. Train ONLY on those teacher-corrected train failures.
  5. Evaluate on the held-out split, which is never trained on and is
     the headline metric.

Generation 0 is the untrained baseline. Early stopping uses train
accuracy, so the held-out set is not used for model selection either.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .memory import Memory
from .reflection import reflect
from .students.base import Student
from .tasks import LETTERS, Question
from .teachers import vote


@dataclass
class GenerationResult:
    generation: int
    train_accuracy: float
    heldout_accuracy: float
    corrections: int
    loss: float
    disagreements: int


@dataclass
class StudentResult:
    name: str
    profile: dict
    generations: list[GenerationResult] = field(default_factory=list)
    heldout_predictions: list[int] = field(default_factory=list)

    @property
    def baseline_heldout(self) -> float:
        return self.generations[0].heldout_accuracy

    @property
    def final_heldout(self) -> float:
        return self.generations[-1].heldout_accuracy

    @property
    def best_heldout(self) -> float:
        return max(g.heldout_accuracy for g in self.generations)


def _evaluate(student: Student, questions: list[Question], split: str,
              generation: int, memory: Memory) -> tuple[float, list[int], list[Question]]:
    predictions: list[int] = []
    failures: list[Question] = []
    correct = 0
    for question in questions:
        given = student.predict(question)
        predictions.append(given)
        reflection = reflect(question, given)
        memory.log_attempt(student.name, generation, split, question, given,
                           reflection.category, reflection.rationale)
        if given == question.answer:
            correct += 1
        else:
            failures.append(question)
    accuracy = correct / len(questions) if questions else 0.0
    return accuracy, predictions, failures


def run_student(student: Student, train: list[Question],
                heldout: list[Question], teachers: list, generations: int,
                threshold: float, memory: Memory) -> StudentResult:
    profile = student.profile
    result = StudentResult(
        name=student.name,
        profile={"style": profile.style, "tone": profile.tone,
                 "strategy": profile.strategy,
                 "learning_rate": profile.learning_rate,
                 "epochs": profile.epochs,
                 "feature_view": profile.feature_view})

    train_acc, _, failures = _evaluate(student, train, "train", 0, memory)
    heldout_acc, predictions, _ = _evaluate(student, heldout, "heldout", 0, memory)
    result.generations.append(GenerationResult(0, train_acc, heldout_acc, 0, 0.0, 0))
    result.heldout_predictions = predictions
    memory.commit()

    for generation in range(1, generations + 1):
        if train_acc >= threshold or not failures:
            break
        corrections: list[tuple[Question, int]] = []
        disagreements = 0
        for question in failures:
            answers = [teacher.answer(question) for teacher in teachers]
            winner, disagreement = vote(answers)
            disagreements += int(disagreement)
            votes_text = ", ".join(
                f"{a.teacher}={LETTERS[a.answer] if a.answer is not None else 'abstain'}"
                for a in answers)
            memory.log_vote(student.name, generation, question, votes_text,
                            winner, disagreement)
            if winner is not None:
                corrections.append((question, winner))
        loss = student.learn(corrections)
        train_acc, _, failures = _evaluate(
            student, train, "train", generation, memory)
        heldout_acc, predictions, _ = _evaluate(
            student, heldout, "heldout", generation, memory)
        result.generations.append(GenerationResult(
            generation, train_acc, heldout_acc, len(corrections), loss,
            disagreements))
        result.heldout_predictions = predictions
        memory.commit()
    return result


def compete(results: list[StudentResult],
            heldout: list[Question]) -> list[dict]:
    """Pairwise head-to-head on the held-out set (final predictions)."""
    matches = []
    for i, a in enumerate(results):
        for b in results[i + 1:]:
            a_wins = b_wins = both = neither = 0
            for idx, question in enumerate(heldout):
                a_right = a.heldout_predictions[idx] == question.answer
                b_right = b.heldout_predictions[idx] == question.answer
                if a_right and b_right:
                    both += 1
                elif a_right:
                    a_wins += 1
                elif b_right:
                    b_wins += 1
                else:
                    neither += 1
            matches.append({"a": a.name, "b": b.name, "a_wins": a_wins,
                            "b_wins": b_wins, "both_correct": both,
                            "neither_correct": neither})
    return matches


def run(students: list[Student], train: list[Question],
        heldout: list[Question], teachers: list, generations: int = 5,
        threshold: float = 0.98, output_dir: str | Path = "outputs",
        save_checkpoints: bool = False) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    memory = Memory(output / "student_memory.db")
    started = time.time()
    try:
        results = [run_student(student, train, heldout, teachers,
                               generations, threshold, memory)
                   for student in students]
    finally:
        memory.close()
    runtime = time.time() - started

    if save_checkpoints:
        for student in students:
            student.save_checkpoint(str(output / f"{student.name}-final"))

    matches = compete(results, heldout)
    leaderboard = {
        r.name: {"best_heldout": r.best_heldout,
                 "final_heldout": r.final_heldout,
                 "baseline_heldout": r.baseline_heldout}
        for r in sorted(results, key=lambda r: -r.best_heldout)
    }
    summary = {
        "train_size": len(train),
        "heldout_size": len(heldout),
        "teachers": [t.name for t in teachers],
        "runtime_seconds": round(runtime, 3),
        "students": [
            {"name": r.name, "profile": r.profile,
             "generations": [vars(g) for g in r.generations]}
            for r in results
        ],
        "leaderboard": leaderboard,
        "competition": matches,
    }
    (output / "leaderboard.json").write_text(
        json.dumps(leaderboard, indent=2), encoding="utf-8")
    (output / "results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (output / "student_profiles.json").write_text(
        json.dumps({r.name: r.profile for r in results}, indent=2),
        encoding="utf-8")
    with open(output / "accuracy_history.csv", "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["student", "generation", "train_accuracy",
                         "heldout_accuracy", "corrections", "loss"])
        for r in results:
            for g in r.generations:
                writer.writerow([r.name, g.generation, f"{g.train_accuracy:.4f}",
                                 f"{g.heldout_accuracy:.4f}", g.corrections,
                                 f"{g.loss:.4f}"])
    _maybe_plot(results, output / "accuracy_plot.png")
    return summary


def _maybe_plot(results: list[StudentResult], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return  # CSV history is always written; the plot is a bonus.
    for r in results:
        plt.plot([g.generation for g in r.generations],
                 [g.heldout_accuracy for g in r.generations],
                 marker="o", label=r.name)
    plt.xlabel("Generation")
    plt.ylabel("Held-out accuracy")
    plt.title("Learnit: held-out accuracy by generation")
    plt.grid(True)
    plt.legend()
    plt.savefig(path)
    plt.close()
