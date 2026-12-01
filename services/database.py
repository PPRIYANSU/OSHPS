"""DatabaseService: all SQLite access. Every query is parameterised (no string-built SQL)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    module            TEXT    NOT NULL CHECK (module IN ('diabetes', 'heart')),
    input_json        TEXT    NOT NULL,
    prediction_label  INTEGER NOT NULL CHECK (prediction_label IN (0, 1)),
    risk_category     TEXT    NOT NULL,
    model_score       REAL,
    model_name        TEXT    NOT NULL,
    notes_json        TEXT    NOT NULL DEFAULT '[]',
    created_at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assessments_created ON assessments (created_at);

CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    username       TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash  TEXT    NOT NULL,
    created_at     TEXT    NOT NULL
);
"""


class DatabaseError(Exception):
    """Wraps sqlite3 errors so callers do not depend on the driver."""


class DuplicateUserError(DatabaseError):
    """The username is already registered."""


class DatabaseService:
    def __init__(self, db_path):
        self.db_path = Path(db_path)

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self):
        """Create the database file and tables automatically on first start."""
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn, conn:
                conn.executescript(SCHEMA)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not initialise the database: {exc}") from exc

    @staticmethod
    def _row_to_dict(row):
        d = dict(row)
        d["input"] = json.loads(d.pop("input_json"))
        d["notes"] = json.loads(d.pop("notes_json"))
        return d

    def insert_assessment(self, module, inputs, result):
        try:
            with closing(self._connect()) as conn, conn:
                cur = conn.execute(
                    "INSERT INTO assessments (module, input_json, prediction_label, risk_category, "
                    "model_score, model_name, notes_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (module, json.dumps(inputs), result["prediction_label"], result["risk_category"],
                     result["model_score"], result["model_name"], json.dumps(result["warnings"]),
                     datetime.now().isoformat(sep=" ", timespec="seconds")))
                return cur.lastrowid
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not save the assessment: {exc}") from exc

    def get_assessment(self, assessment_id):
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
            return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not read the assessment: {exc}") from exc

    def list_assessments(self, module=None, limit=200):
        sql, args = "SELECT * FROM assessments", []
        if module:
            sql += " WHERE module = ?"
            args.append(module)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        try:
            with closing(self._connect()) as conn:
                return [self._row_to_dict(r) for r in conn.execute(sql, args).fetchall()]
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not list assessments: {exc}") from exc

    def delete_assessment(self, assessment_id):
        """Return True if a row was deleted."""
        try:
            with closing(self._connect()) as conn, conn:
                return conn.execute("DELETE FROM assessments WHERE id = ?", (assessment_id,)).rowcount > 0
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not delete the assessment: {exc}") from exc

    def clear_all(self):
        try:
            with closing(self._connect()) as conn, conn:
                return conn.execute("DELETE FROM assessments").rowcount
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not clear history: {exc}") from exc

    def aggregate(self):
        """Raw counts used by DashboardService."""
        try:
            with closing(self._connect()) as conn:
                by_module = conn.execute("SELECT module, COUNT(*) n FROM assessments GROUP BY module").fetchall()
                by_risk = conn.execute(
                    "SELECT module, risk_category, COUNT(*) n FROM assessments GROUP BY module, risk_category").fetchall()
                by_day = conn.execute(
                    "SELECT substr(created_at, 1, 10) day, COUNT(*) n FROM assessments GROUP BY day ORDER BY day").fetchall()
                latest = conn.execute("SELECT MAX(created_at) FROM assessments").fetchone()[0]
            return {"by_module": [dict(r) for r in by_module], "by_risk": [dict(r) for r in by_risk],
                    "by_day": [dict(r) for r in by_day], "latest": latest}
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not compute statistics: {exc}") from exc

    # ------------------------------------------------------------ users (optional accounts)
    def create_user(self, username, password_hash):
        try:
            with closing(self._connect()) as conn, conn:
                cur = conn.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)",
                                   (username, password_hash, datetime.now().isoformat(sep=" ", timespec="seconds")))
                return cur.lastrowid
        except sqlite3.IntegrityError as exc:
            raise DuplicateUserError("That username is already taken.") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not create the account: {exc}") from exc

    def get_user_by_username(self, username):
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not read the account: {exc}") from exc

    def get_user(self, user_id):
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not read the account: {exc}") from exc
