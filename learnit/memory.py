"""SQLite memory: every attempt and every teacher vote is logged."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .tasks import LETTERS, Question


class Memory:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY,
                student_id TEXT,
                generation INTEGER,
                split TEXT,
                question TEXT,
                kind TEXT,
                expected TEXT,
                given TEXT,
                correct INTEGER,
                category TEXT,
                rationale TEXT,
                timestamp TEXT
            );
            CREATE TABLE IF NOT EXISTS teacher_votes (
                id INTEGER PRIMARY KEY,
                student_id TEXT,
                generation INTEGER,
                question TEXT,
                votes TEXT,
                winner TEXT,
                disagreement INTEGER,
                timestamp TEXT
            );
            """
        )
        self.conn.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def log_attempt(self, student_id: str, generation: int, split: str,
                    question: Question, given: int, category: str,
                    rationale: str) -> None:
        self.conn.execute(
            "INSERT INTO attempts (student_id, generation, split, question,"
            " kind, expected, given, correct, category, rationale, timestamp)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (student_id, generation, split, question.text, question.kind,
             LETTERS[question.answer], LETTERS[given],
             int(given == question.answer), category, rationale, self._now()))

    def log_vote(self, student_id: str, generation: int, question: Question,
                 votes: str, winner: int | None, disagreement: bool) -> None:
        self.conn.execute(
            "INSERT INTO teacher_votes (student_id, generation, question,"
            " votes, winner, disagreement, timestamp)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (student_id, generation, question.text, votes,
             LETTERS[winner] if winner is not None else None,
             int(disagreement), self._now()))

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
