"""Command-line interface: python -m learnit [flags]"""

from __future__ import annotations

import argparse
import sys

from . import engine
from .students import default_students
from .students.base import StudentProfile
from .students.hf_student import HFStudent
from .tasks import load_jsonl, make_splits, split_pool, val_size_for
from .teachers import build_teachers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="learnit",
        description="Self-taught students: teacher-corrected failures "
                    "plus replay of correct answers, validation "
                    "checkpoint selection, held-out measurement, "
                    "no train/test leakage.")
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
                        help="early-stop fit-split accuracy (default 0.98)")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="fraction of the train pool carved out as a "
                             "validation split for checkpoint selection "
                             "(default 0.2; 0 disables the split). "
                             "Corrections come only from the remaining "
                             "fit split; held-out is never used.")
    parser.add_argument("--replay-ratio", type=float, default=1.0,
                        help="replay already-correct fit examples alongside "
                             "corrections, up to this ratio of the "
                             "correction count (default 1.0; 0 = "
                             "failure-only training)")
    parser.add_argument("--no-checkpoint-selection", action="store_true",
                        help="do not restore the best-validation "
                             "checkpoint at the end; keep the last "
                             "generation (old behaviour)")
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
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.val_fraction < 1.0:
        parser.error("--val-fraction must be in [0, 1)")
    if args.replay_ratio < 0:
        parser.error("--replay-ratio must be >= 0")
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
    val_size = val_size_for(len(train), args.val_fraction)
    print(f"train={len(train)} fit={len(train) - val_size} val={val_size} "
          f"heldout={len(heldout)} seed={args.seed} "
          f"replay_ratio={args.replay_ratio} "
          f"checkpoint_selection={not args.no_checkpoint_selection} "
          f"teachers={[t.name for t in teachers]} "
          f"students={[s.name for s in students]}")

    summary = engine.run(students, train, heldout, teachers,
                         generations=args.generations,
                         threshold=args.threshold,
                         output_dir=args.output_dir,
                         save_checkpoints=args.save_checkpoints,
                         val_fraction=args.val_fraction,
                         replay_ratio=args.replay_ratio,
                         checkpoint_selection=not args.no_checkpoint_selection,
                         seed=args.seed)

    for student in summary["students"]:
        print(f"\n{student['name']}:")
        for gen in student["generations"]:
            val_text = ("val=n/a" if gen["val_accuracy"] is None
                        else f"val={gen['val_accuracy']:.3f}")
            print(f"  gen {gen['generation']}: "
                  f"fit={gen['train_accuracy']:.3f} "
                  f"{val_text} "
                  f"heldout={gen['heldout_accuracy']:.3f} "
                  f"corrections={gen['corrections']} "
                  f"replay={gen['replay']}")
        best_val = student["best_val"]
        print(f"  selected generation {student['selected_generation']} "
              f"(best val={'n/a' if best_val is None else f'{best_val:.3f}'}) "
              f"final heldout={student['final_heldout']:.3f}")
    print("\nLeaderboard (held-out):")
    for name, scores in summary["leaderboard"].items():
        best_val = scores["best_val"]
        print(f"  {name}: baseline={scores['baseline_heldout']:.3f} "
              f"final={scores['final_heldout']:.3f} "
              f"best={scores['best_heldout']:.3f} "
              f"selected_gen={scores['selected_generation']} "
              f"best_val={'n/a' if best_val is None else f'{best_val:.3f}'}")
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
