"""Unit tests: stdlib unittest, no torch required.

Run: python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learnit import engine
from learnit.memory import Memory
from learnit.reflection import reflect
from learnit.students import default_students
from learnit.students.base import StudentProfile
from learnit.students.hf_student import (
    build_labels,
    choose_from_logits,
    format_prompt,
    format_training_text,
)
from learnit.students.numpy_student import NumpyStudent
from learnit.tasks import Question, generate_pool, load_jsonl, make_splits
from learnit.teachers import (
    LLMTeacher,
    OracleTeacher,
    TeacherAnswer,
    parse_letter,
    vote,
)


def accuracy(student, questions):
    return sum(student.predict(q) == q.answer for q in questions) / len(questions)


class TestTasks(unittest.TestCase):
    def test_generated_questions_are_valid(self):
        pool = generate_pool(90, seed=7)
        self.assertEqual(len(pool), 90)
        for q in pool:
            self.assertEqual(len(q.choices), 4)
            self.assertEqual(len(set(q.choices)), 4)
            self.assertTrue(0 <= q.answer < 4)
            self.assertTrue(q.explanation)

    def test_splits_are_disjoint(self):
        train, heldout = make_splits(90, 45, seed=42)
        self.assertFalse({q.key() for q in train} & {q.key() for q in heldout})

    def test_deterministic_given_seed(self):
        a, _ = make_splits(18, 9, seed=123)
        b, _ = make_splits(18, 9, seed=123)
        self.assertEqual([q.key() for q in a], [q.key() for q in b])

    def test_jsonl_loader_and_dedupe(self):
        rows = [
            {"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": "B"},
            {"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": "B"},
            {"question": "Sky colour?", "choices": ["green", "blue", "red", "pink"],
             "answer": "blue"},
            {"question": "First letter?", "choices": ["a", "b", "c", "d"],
             "answer": 0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            questions = load_jsonl(path)
        self.assertEqual(len(questions), 3)  # duplicate dropped
        self.assertEqual([q.answer for q in questions], [1, 1, 0])

    def test_jsonl_rejects_bad_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps(
                {"question": "?", "choices": ["a", "b"], "answer": "A"}))
            with self.assertRaises(ValueError):
                load_jsonl(path)


class TestTeachers(unittest.TestCase):
    def test_parse_letter(self):
        self.assertEqual(parse_letter("B"), 1)
        self.assertEqual(parse_letter("The answer is C."), 2)
        self.assertEqual(parse_letter("d) because..."), 3)
        self.assertIsNone(parse_letter("I do not know"))
        self.assertIsNone(parse_letter(""))

    def test_oracle_uses_ground_truth(self):
        q = Question("2+2?", ["3", "4", "5", "6"], 1, "2+2=4")
        self.assertEqual(OracleTeacher().answer(q).answer, 1)

    def test_vote_majority_and_disagreement(self):
        answers = [TeacherAnswer("oracle", 1), TeacherAnswer("llm", 2),
                   TeacherAnswer("other", 1)]
        winner, disagreement = vote(answers)
        self.assertEqual(winner, 1)
        self.assertTrue(disagreement)

    def test_vote_tie_goes_to_earliest_teacher(self):
        winner, disagreement = vote(
            [TeacherAnswer("oracle", 0), TeacherAnswer("llm", 3)])
        self.assertEqual(winner, 0)
        self.assertTrue(disagreement)

    def test_vote_all_abstain(self):
        winner, disagreement = vote([TeacherAnswer("llm", None)])
        self.assertIsNone(winner)
        self.assertFalse(disagreement)

    def test_llm_teacher_absent_without_env(self):
        saved = {k: os.environ.pop(k, None) for k in
                 ("LEARNIT_TEACHER_BASE_URL", "LEARNIT_TEACHER_API_KEY",
                  "LEARNIT_TEACHER_MODEL")}
        try:
            self.assertIsNone(LLMTeacher.from_env())
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value


class TestReflection(unittest.TestCase):
    def test_categories(self):
        add = Question("What is 10 + 5?", ["5", "15", "16", "-15"], 1,
                       "10 + 5 = 15.", "add", {"x": 10, "y": 5})
        self.assertEqual(reflect(add, 1).category, "correct")
        self.assertEqual(reflect(add, 0).category, "wrong_operation")
        self.assertEqual(reflect(add, 2).category, "off_by_one")
        self.assertEqual(reflect(add, 3).category, "sign_error")

        even = Question("Which is even?", ["3", "4", "5", "7"], 1,
                        "4 is even.", "even", {"x": 0, "y": 0})
        self.assertEqual(reflect(even, 0).category, "parity_error")

        seq = Question("Next: 2, 5, 8, ?", ["8", "11", "14", "10"], 1,
                       "Step is 3.", "sequence", {"x": 2, "y": 3})
        self.assertEqual(reflect(seq, 0).category, "sequence_repeat")
        self.assertEqual(reflect(seq, 2).category, "sequence_step_error")


class TestNumpyStudent(unittest.TestCase):
    def test_learning_step_improves_heldout(self):
        train, heldout = make_splits(270, 135, seed=42)
        student = default_students(42)[0]
        before = accuracy(student, heldout)
        failures = [(q, q.answer) for q in train
                    if student.predict(q) != q.answer]
        self.assertTrue(failures)
        loss = student.learn(failures)
        self.assertGreater(loss, 0)
        after = accuracy(student, heldout)
        self.assertGreater(after, before)
        self.assertGreater(after, 0.8)

    def test_mlp_learns(self):
        train, heldout = make_splits(270, 135, seed=42)
        student = NumpyStudent(
            StudentProfile("test-mlp", learning_rate=0.3, epochs=60),
            seed=5, architecture="mlp")
        before = accuracy(student, heldout)
        student.learn([(q, q.answer) for q in train
                       if student.predict(q) != q.answer])
        self.assertGreater(accuracy(student, heldout), before)


class TestHFHelpers(unittest.TestCase):
    def test_prompt_and_training_text(self):
        q = Question("2+2?", ["3", "4", "5", "6"], 1, "2+2=4")
        prompt = format_prompt(q)
        self.assertIn("A. 3", prompt)
        self.assertTrue(prompt.endswith("Answer:"))
        self.assertTrue(format_training_text(q, 1).endswith("Answer: B"))

    def test_label_masking(self):
        labels = build_labels([10, 11, 12], [10, 11, 12, 42])
        self.assertEqual(labels, [-100, -100, -100, 42])
        labels = build_labels([10], [10, 42, 0], pad_id=0)
        self.assertEqual(labels, [-100, 42, -100])
        with self.assertRaises(ValueError):
            build_labels([10, 11], [10, 11])

    def test_choose_from_logits(self):
        logits = [0.1, 0.2, 5.0, 0.3, 0.4]
        self.assertEqual(choose_from_logits(logits, [0, 1, 2, 3]), 2)
        self.assertEqual(choose_from_logits(logits, [4, 3, 1, 0]), 0)


class TestEngine(unittest.TestCase):
    def test_full_loop_no_leakage_and_outputs(self):
        train, heldout = make_splits(90, 45, seed=42)
        students = default_students(42)[:2]
        with tempfile.TemporaryDirectory() as tmp:
            summary = engine.run(students, train, heldout, [OracleTeacher()],
                                 generations=3, output_dir=tmp)
            for name in ("results.json", "leaderboard.json",
                         "accuracy_history.csv", "student_memory.db",
                         "student_profiles.json"):
                self.assertTrue((Path(tmp) / name).exists(), name)
            memory = Memory(Path(tmp) / "student_memory.db")
            heldout_rows = memory.conn.execute(
                "SELECT COUNT(*) FROM attempts WHERE split='heldout'"
            ).fetchone()[0]
            memory.close()
        self.assertGreater(heldout_rows, 0)
        for student in summary["students"]:
            gens = student["generations"]
            self.assertGreater(gens[-1]["heldout_accuracy"],
                               gens[0]["heldout_accuracy"])
        self.assertEqual(len(summary["competition"]), 1)


if __name__ == "__main__":
    unittest.main()
