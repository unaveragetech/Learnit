"""Command-line interface: python -m learnit [flags]"""

from __future__ import annotations

import argparse
import sys

from . import engine
from .students import default_students
from .students.base import StudentProfile
from .students.hf_student import HFStudent
from .tasks import load_jsonl, make_splits, split_pool
from .teachers import build_teachers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="learnit",
        description="Self-taught students: teacher-corrected failures, "
                    "held-out measurement, no train/test leakage.")
    parser.add_argument("--students", type=int, default=3,
                        help="number of NumPy students (1-3, default 3)")
    parser.add_argument("--generations", type=int, default=5,
                        help="max teaching generations (default 5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="fixed seed for data and students (default 42)")
    parser.add_argument("--train-size", type=int, default=270)
    parser.add_argument("--heldout-size", type=int, default=135)
    parser.add_argument("--dataset", metavar="PATH",
                        help="custom JSONL of MC questions instead of "
                             "procedural tasks")
    parser.add_argument("--threshold", type=float, default=0.98,
                        help="early-stop train accuracy (default 0.98)")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--no-llm-teacher", action="store_true",
                        help="ignore LEARNIT_TEACHER_* env vars")
    parser.add_argument("--hf-model", metavar="MODEL_ID",
                        help="add a Hugging Face causal-LM student "
                             "(needs requirements-hf.txt)")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="save final student checkpoints "
                             "(off by default; no per-generation dumps)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset:
        pool = load_jsonl(args.dataset)
        if args.train_size + args.heldout_size > len(pool):
            print(f"dataset has {len(pool)} unique questions; "
                  f"--train-size + --heldout-size must not exceed that",
                  file=sys.stderr)
            return 2
        train, heldout = split_pool(pool, args.train_size,
                                    args.heldout_size, args.seed)
    else:
        train, heldout = make_splits(args.train_size, args.heldout_size,
                                     args.seed)

    students = default_students(args.seed)[:max(1, min(3, args.students))]
    if args.hf_model:
        students.append(HFStudent(
            StudentProfile("hf-student", strategy="letter-logit scoring",
                           learning_rate=1.0, epochs=30),
            args.hf_model))

    teachers = build_teachers(use_llm=not args.no_llm_teacher)
    print(f"train={len(train)} heldout={len(heldout)} seed={args.seed} "
          f"teachers={[t.name for t in teachers]} "
          f"students={[s.name for s in students]}")

    summary = engine.run(students, train, heldout, teachers,
                         generations=args.generations,
                         threshold=args.threshold,
                         output_dir=args.output_dir,
                         save_checkpoints=args.save_checkpoints)

    for student in summary["students"]:
        print(f"\n{student['name']}:")
        for gen in student["generations"]:
            print(f"  gen {gen['generation']}: "
                  f"train={gen['train_accuracy']:.3f} "
                  f"heldout={gen['heldout_accuracy']:.3f} "
                  f"corrections={gen['corrections']}")
    print("\nLeaderboard (held-out):")
    for name, scores in summary["leaderboard"].items():
        print(f"  {name}: baseline={scores['baseline_heldout']:.3f} "
              f"final={scores['final_heldout']:.3f} "
              f"best={scores['best_heldout']:.3f}")
    print("\nCompetition (held-out head-to-head):")
    for match in summary["competition"]:
        print(f"  {match['a']} vs {match['b']}: "
              f"{match['a_wins']}-{match['b_wins']} "
              f"(both {match['both_correct']}, "
              f"neither {match['neither_correct']})")
    print(f"\nRuntime {summary['runtime_seconds']}s. "
          f"Outputs in {args.output_dir}/ "
          f"(results.json, leaderboard.json, accuracy_history.csv, "
          f"student_memory.db)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
