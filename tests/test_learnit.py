"""Unit tests: stdlib unittest, no torch required.

Run: python -m unittest discover -s tests -v
"""

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learnit import engine
from learnit.cli import build_parser
from learnit.memory import Memory
from learnit.reflection import reflect
from learnit.students import default_students
from learnit.students.base import Student, StudentProfile
from learnit.students.hf_student import (
    HFStudent,
    build_labels,
    choose_from_logits,
    clone_state_dict,
    format_prompt,
    format_training_text,
    restore_state_dict,
)
from learnit.students.numpy_student import NumpyStudent
from learnit.tasks import (
    Question,
    generate_pool,
    load_jsonl,
    make_splits,
    split_train_val,
    val_size_for,
)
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


class TestValSplitAndReplay(unittest.TestCase):
    def test_val_carved_from_train_only_and_disjoint(self):
        train, heldout = make_splits(270, 135, seed=42)
        fit, val = split_train_val(train, 0.2, seed=42)
        self.assertEqual((len(fit), len(val)), (216, 54))
        fit_keys = {q.key() for q in fit}
        val_keys = {q.key() for q in val}
        heldout_keys = {q.key() for q in heldout}
        self.assertFalse(fit_keys & val_keys)
        self.assertFalse(val_keys & heldout_keys)
        self.assertFalse(fit_keys & heldout_keys)
        self.assertEqual(fit_keys | val_keys, {q.key() for q in train})

    def test_val_split_deterministic_and_zero_fraction(self):
        train, _ = make_splits(90, 45, seed=42)
        fit_a, val_a = split_train_val(train, 0.2, seed=7)
        fit_b, val_b = split_train_val(train, 0.2, seed=7)
        self.assertEqual([q.key() for q in val_a], [q.key() for q in val_b])
        self.assertEqual([q.key() for q in fit_a], [q.key() for q in fit_b])
        fit, val = split_train_val(train, 0.0, seed=7)
        self.assertEqual((len(fit), len(val)), (90, 0))
        self.assertEqual(val_size_for(270, 0.2), 54)
        with self.assertRaises(ValueError):
            split_train_val(train, 1.0, seed=7)

    def _questions(self, prefix, n, answer=0):
        return [Question(f"{prefix} {i}?", ["a", "b", "c", "d"], answer,
                         "because", "custom", {}, f"{prefix}-{i}")
                for i in range(n)]

    def test_replay_counts_ratio_and_cap(self):
        corrections = [(q, q.answer) for q in self._questions("fail", 10)]
        correct = self._questions("ok", 6)
        training, replay = engine.build_training_set(
            corrections, correct, 1.0, random.Random(1))
        self.assertEqual(replay, 6)  # capped by available correct examples
        self.assertEqual(len(training), 16)
        training, replay = engine.build_training_set(
            corrections, correct, 0.5, random.Random(1))
        self.assertEqual(replay, 5)
        training, replay = engine.build_training_set(
            corrections, correct, 0.0, random.Random(1))
        self.assertEqual((replay, len(training)), (0, 10))
        with self.assertRaises(ValueError):
            engine.build_training_set(corrections, correct, -1.0,
                                      random.Random(1))

    def test_replay_only_correct_examples_with_verified_answers(self):
        corrections = [(q, 2) for q in self._questions("fail", 4)]
        correct = self._questions("ok", 4, answer=3)
        training, replay = engine.build_training_set(
            corrections, correct, 1.0, random.Random(3))
        self.assertEqual(replay, 4)
        replayed = [(q, a) for q, a in training if q.qid.startswith("ok-")]
        self.assertEqual(len(replayed), 4)
        for question, answer in replayed:
            self.assertEqual(answer, question.answer)
        # Deterministic given the same seed.
        again, _ = engine.build_training_set(
            corrections, correct, 1.0, random.Random(3))
        self.assertEqual([q.qid for q, _ in training],
                         [q.qid for q, _ in again])


class ScriptedStudent(Student):
    """State machine: gen 0 all wrong, gen 1 right on val/held-out but
    still wrong on fit, gen 2+ all wrong again (oscillation)."""

    def __init__(self):
        self.profile = StudentProfile("scripted")
        self.state = 0

    def predict(self, question):
        if self.state == 1 and question.kind in ("val", "held"):
            return question.answer
        return (question.answer + 1) % 4

    def learn(self, corrections):
        self.state += 1
        return 0.5

    def snapshot(self):
        return self.state

    def restore(self, snapshot):
        self.state = snapshot


class TestCheckpointSelection(unittest.TestCase):
    def _split(self, kind, n=4):
        return [Question(f"{kind} {i}?", ["a", "b", "c", "d"], 0,
                         "because", kind, {}, f"{kind}-{i}")
                for i in range(n)]

    def test_selection_restores_best_val_generation(self):
        student = ScriptedStudent()
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.db")
            result = engine.run_student(
                student, self._split("fit"), self._split("held"),
                [OracleTeacher()], generations=2, threshold=0.98,
                memory=memory, val=self._split("val"))
            memory.close()
        self.assertEqual([g.val_accuracy for g in result.generations],
                         [0.0, 1.0, 0.0])
        self.assertEqual(result.selected_generation, 1)
        self.assertEqual(result.best_val, 1.0)
        # Final held-out is the restored gen-1 model, not gen 2's 0.0.
        self.assertEqual(result.final_heldout, 1.0)
        self.assertEqual(result.generations[-1].heldout_accuracy, 0.0)
        self.assertEqual(student.state, 1)

    def test_selection_disabled_keeps_last_generation(self):
        student = ScriptedStudent()
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.db")
            result = engine.run_student(
                student, self._split("fit"), self._split("held"),
                [OracleTeacher()], generations=2, threshold=0.98,
                memory=memory, val=self._split("val"),
                checkpoint_selection=False)
            memory.close()
        self.assertEqual(result.selected_generation, 2)
        self.assertEqual(result.final_heldout, 0.0)
        self.assertEqual(student.state, 2)


class TestSnapshots(unittest.TestCase):
    def test_numpy_snapshot_restore_round_trip(self):
        train, heldout = make_splits(270, 135, seed=42)
        for architecture in ("linear", "mlp"):
            student = NumpyStudent(
                StudentProfile(f"test-{architecture}", learning_rate=0.5,
                               epochs=10),
                seed=11, architecture=architecture)
            student.learn([(q, q.answer) for q in train[:50]])
            snapshot = student.snapshot()
            expected = [student.predict(q) for q in heldout]
            # Mutate weights after snapshotting; snapshot must not move.
            student.learn([(q, (q.answer + 1) % 4) for q in train[:50]])
            student.restore(snapshot)
            self.assertEqual([student.predict(q) for q in heldout], expected)
            # Restoring twice works (snapshot not consumed/mutated).
            student.learn([(q, (q.answer + 1) % 4) for q in train[:50]])
            student.restore(snapshot)
            self.assertEqual([student.predict(q) for q in heldout], expected)

    def test_base_student_snapshot_is_none(self):
        class Bare(Student):
            profile = StudentProfile("bare")

            def predict(self, question):
                return 0

            def learn(self, corrections):
                return 0.0

        bare = Bare()
        self.assertIsNone(bare.snapshot())
        bare.restore(None)  # no-op, must not raise

    def test_hf_snapshot_restore_with_fake_model(self):
        class FakeTensor:
            def __init__(self, values):
                self.values = list(values)

            def detach(self):
                return self

            def clone(self):
                return FakeTensor(self.values)

            def cpu(self):
                return self

        class FakeModel:
            def __init__(self):
                self.state = {"w": FakeTensor([1.0, 2.0]), "meta": [1, 2]}

            def state_dict(self):
                return self.state

            def load_state_dict(self, state):
                self.state = state

            def eval(self):
                return self

        student = HFStudent(StudentProfile("hf-fake"), "fake/model")
        student._model = FakeModel()
        student._tokenizer = object()
        snapshot = student.snapshot()
        # Training mutates the live weights; the snapshot must not move.
        student._model.state["w"].values[0] = 99.0
        student._model.state["meta"].append(3)
        self.assertEqual(snapshot["w"].values, [1.0, 2.0])
        self.assertEqual(snapshot["meta"], [1, 2])
        student.restore(snapshot)
        self.assertEqual(student._model.state["w"].values, [1.0, 2.0])
        # Snapshot still pristine after a restore (cloned on the way in).
        student._model.state["w"].values[0] = 7.0
        self.assertEqual(snapshot["w"].values, [1.0, 2.0])

    def test_clone_and_restore_state_dict_helpers(self):
        state = {"a": [1, [2]], "b": 3}
        cloned = clone_state_dict(state)
        state["a"][1].append(99)
        self.assertEqual(cloned, {"a": [1, [2]], "b": 3})

        class FakeModel:
            def load_state_dict(self, state):
                self.loaded = state

        model = FakeModel()
        restore_state_dict(model, cloned)
        self.assertEqual(model.loaded, {"a": [1, [2]], "b": 3})
        model.loaded["a"][1].append(5)
        self.assertEqual(cloned["a"], [1, [2]])


class TestCliFlags(unittest.TestCase):
    def test_recipe_flag_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.val_fraction, 0.2)
        self.assertEqual(args.replay_ratio, 1.0)
        self.assertFalse(args.no_checkpoint_selection)

    def test_recipe_flags_parse(self):
        args = build_parser().parse_args(
            ["--val-fraction", "0.25", "--replay-ratio", "0.5",
             "--no-checkpoint-selection"])
        self.assertEqual(args.val_fraction, 0.25)
        self.assertEqual(args.replay_ratio, 0.5)
        self.assertTrue(args.no_checkpoint_selection)


if __name__ == "__main__":
    unittest.main()
