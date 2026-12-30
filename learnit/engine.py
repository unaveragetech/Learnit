"""The teaching loop.

The train pool is carved into a fit split and a validation split
(``--val-fraction``, default 20% of train). Held-out questions are
never trained on and never used for selection.

Per student, per generation:
  1. Evaluate on the fit split; collect failures and correct answers.
  2. Teachers vote on each fit failure (answers normalised to a letter,
     ties to the earliest teacher, disagreements logged).
  3. Reflect on each error (category + rationale) and log everything
     to the SQLite memory.
  4. Train on the teacher-corrected failures PLUS a replay sample of
     fit examples the student already answers correctly
     (``--replay-ratio``, default 1.0), shuffled together. Failure-only
     training oscillated in measured runs: fixing one error class
     disturbed another. Replay anchors what the student already knows.
  5. Evaluate on fit, validation, and held-out splits.

Generation 0 is the untrained baseline. Checkpoint selection keeps an
in-memory snapshot of the generation with the best *validation*
accuracy (baseline included) and restores it at the end, before the
final held-out evaluation and competition — so a later oscillating
generation cannot give back an earlier peak. Early stopping uses fit
accuracy. Neither uses the held-out set.
"""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .memory import Memory
from .reflection import reflect
from .students.base import Student
from .tasks import LETTERS, Question, split_train_val
from .teachers import vote


@dataclass
class GenerationResult:
    generation: int
    train_accuracy: float  # fit-split accuracy (the trained-on part)
    heldout_accuracy: float
    corrections: int
    loss: float
    disagreements: int
    val_accuracy: float | None = None
    replay: int = 0


@dataclass
class StudentResult:
    name: str
    profile: dict
    generations: list[GenerationResult] = field(default_factory=list)
    heldout_predictions: list[int] = field(default_factory=list)
    selected_generation: int | None = None
    best_val: float | None = None
    restored_heldout: float | None = None

    @property
    def baseline_heldout(self) -> float:
        return self.generations[0].heldout_accuracy

    @property
    def final_heldout(self) -> float:
        """Held-out accuracy of the model the run ends with.

        With checkpoint selection that is the restored best-validation
        checkpoint; otherwise the last generation.
        """
        if self.restored_heldout is not None:
            return self.restored_heldout
        return self.generations[-1].heldout_accuracy

    @property
    def best_heldout(self) -> float:
        """Best per-generation held-out accuracy observed (reported for
        transparency only; selection never uses it)."""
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


def build_training_set(corrections: list[tuple[Question, int]],
                       correct: list[Question], replay_ratio: float,
                       rng: random.Random) -> tuple[list[tuple[Question, int]], int]:
    """Corrections plus a replay sample of already-correct examples.

    Replay count is ``min(len(correct), round(replay_ratio *
    len(corrections)))``, sampled without replacement from ``correct``
    with their verified answers, then shuffled together with the
    corrections. Returns (training set, replay count).
    """
    if replay_ratio < 0:
        raise ValueError("replay_ratio must be >= 0")
    replay_count = min(len(correct), round(replay_ratio * len(corrections)))
    replay = [(q, q.answer) for q in rng.sample(correct, replay_count)] \
        if replay_count else []
    training = list(corrections) + replay
    rng.shuffle(training)
    return training, replay_count


def run_student(student: Student, train: list[Question],
                heldout: list[Question], teachers: list, generations: int,
                threshold: float, memory: Memory,
                val: list[Question] | None = None,
                replay_ratio: float = 1.0,
                checkpoint_selection: bool = True,
                seed: int = 42) -> StudentResult:
    """Run one student. ``train`` is the fit split (corrections and
    replay come from it); ``val`` is used only for checkpoint selection.
    """
    val = val or []
    rng = random.Random(seed)
    profile = student.profile
    result = StudentResult(
        name=student.name,
        profile={"style": profile.style, "tone": profile.tone,
                 "strategy": profile.strategy,
                 "learning_rate": profile.learning_rate,
                 "epochs": profile.epochs,
                 "feature_view": profile.feature_view})

    selecting = checkpoint_selection and bool(val)
    best_snapshot = None
    best_val: float | None = None
    selected_generation: int | None = None

    def consider(generation: int, val_acc: float | None) -> None:
        """Snapshot this generation if it is the best on validation."""
        nonlocal best_snapshot, best_val, selected_generation
        if val_acc is None:
            return
        if best_val is None or val_acc > best_val:
            best_val = val_acc
            if selecting:
                snapshot = student.snapshot()
                if snapshot is not None:
                    best_snapshot = snapshot
                    selected_generation = generation

    train_acc, predictions, failures = _evaluate(
        student, train, "train", 0, memory)
    correct = [q for q, given in zip(train, predictions)
               if given == q.answer]
    val_acc = _evaluate(student, val, "val", 0, memory)[0] if val else None
    heldout_acc, heldout_predictions, _ = _evaluate(
        student, heldout, "heldout", 0, memory)
    result.generations.append(GenerationResult(
        0, train_acc, heldout_acc, 0, 0.0, 0, val_accuracy=val_acc))
    result.heldout_predictions = heldout_predictions
    consider(0, val_acc)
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
        training, replay_count = build_training_set(
            corrections, correct, replay_ratio, rng)
        loss = student.learn(training)
        train_acc, predictions, failures = _evaluate(
            student, train, "train", generation, memory)
        correct = [q for q, given in zip(train, predictions)
                   if given == q.answer]
        val_acc = _evaluate(student, val, "val", generation, memory)[0] \
            if val else None
        heldout_acc, heldout_predictions, _ = _evaluate(
            student, heldout, "heldout", generation, memory)
        result.generations.append(GenerationResult(
            generation, train_acc, heldout_acc, len(corrections), loss,
            disagreements, val_accuracy=val_acc, replay=replay_count))
        result.heldout_predictions = heldout_predictions
        consider(generation, val_acc)
        memory.commit()

    result.best_val = best_val
    if selecting and best_snapshot is not None:
        # Restore the best-validation checkpoint (which may be the
        # untrained baseline) before final measurement.
        student.restore(best_snapshot)
        result.selected_generation = selected_generation
        final_acc, final_predictions, _ = _evaluate(
            student, heldout, "heldout_final",
            result.generations[-1].generation, memory)
        result.restored_heldout = final_acc
        result.heldout_predictions = final_predictions
        memory.commit()
    else:
        # Selection disabled, no validation split, or the student
        # cannot snapshot: the run ends with the last generation.
        result.selected_generation = result.generations[-1].generation
    return result


def compete(results: list[StudentResult],
            heldout: list[Question]) -> list[dict]:
    """Pairwise head-to-head on the held-out set (final predictions,
    i.e. the restored best-validation checkpoint when selection is on)."""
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
        save_checkpoints: bool = False, val_fraction: float = 0.2,
        replay_ratio: float = 1.0, checkpoint_selection: bool = True,
        seed: int = 42) -> dict:
    if replay_ratio < 0:
        raise ValueError("replay_ratio must be >= 0")
    fit, val = split_train_val(train, val_fraction, seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    memory = Memory(output / "student_memory.db")
    started = time.time()
    try:
        results = [run_student(student, fit, heldout, teachers,
                               generations, threshold, memory, val=val,
                               replay_ratio=replay_ratio,
                               checkpoint_selection=checkpoint_selection,
                               seed=seed + 100003 * (i + 1))
                   for i, student in enumerate(students)]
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
                 "baseline_heldout": r.baseline_heldout,
                 "selected_generation": r.selected_generation,
                 "best_val": r.best_val}
        for r in sorted(results, key=lambda r: -r.final_heldout)
    }
    summary = {
        "train_size": len(train),
        "fit_size": len(fit),
        "val_size": len(val),
        "heldout_size": len(heldout),
        "val_fraction": val_fraction,
        "replay_ratio": replay_ratio,
        "checkpoint_selection": checkpoint_selection,
        "seed": seed,
        "teachers": [t.name for t in teachers],
        "runtime_seconds": round(runtime, 3),
        "students": [
            {"name": r.name, "profile": r.profile,
             "selected_generation": r.selected_generation,
             "best_val": r.best_val,
             "baseline_heldout": r.baseline_heldout,
             "final_heldout": r.final_heldout,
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
        # Original columns first, in original order; new columns appended.
        writer.writerow(["student", "generation", "train_accuracy",
                         "heldout_accuracy", "corrections", "loss",
                         "val_accuracy", "replay"])
        for r in results:
            for g in r.generations:
                writer.writerow([r.name, g.generation, f"{g.train_accuracy:.4f}",
                                 f"{g.heldout_accuracy:.4f}", g.corrections,
                                 f"{g.loss:.4f}",
                                 "" if g.val_accuracy is None
                                 else f"{g.val_accuracy:.4f}",
                                 g.replay])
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
