"""SQLite store: Evidence Registry, Record -> Report -> Study, protocol versions, audit log.

One file per review project. Everything that changes a conclusion is appended to
`audit_log`, so a formal review can be reconstructed and audited later.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS project (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'exploration',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS protocol_version (
  id INTEGER PRIMARY KEY, version INTEGER NOT NULL UNIQUE, content TEXT NOT NULL,
  frozen INTEGER NOT NULL DEFAULT 0, frozen_at TEXT, created_at TEXT NOT NULL, note TEXT
);

CREATE TABLE IF NOT EXISTS deviation (
  id INTEGER PRIMARY KEY, protocol_version INTEGER NOT NULL, description TEXT NOT NULL,
  reason TEXT NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_run (
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, query_sent TEXT NOT NULL, request_url TEXT,
  params TEXT, protocol_version INTEGER, executed_at TEXT NOT NULL, n_results INTEGER,
  status TEXT NOT NULL, error TEXT, kind TEXT NOT NULL DEFAULT 'database'
);

CREATE TABLE IF NOT EXISTS study (
  id INTEGER PRIMARY KEY, label TEXT NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS report (
  id INTEGER PRIMARY KEY, study_id INTEGER REFERENCES study(id), title TEXT NOT NULL,
  doi TEXT, arxiv_id TEXT, year INTEGER, venue TEXT, pub_type TEXT, authors TEXT,
  abstract TEXT, url TEXT, pdf_url TEXT, citation_count INTEGER, version_label TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS record (
  id INTEGER PRIMARY KEY, search_run_id INTEGER REFERENCES search_run(id),
  report_id INTEGER REFERENCES report(id), source TEXT NOT NULL, source_id TEXT,
  title TEXT NOT NULL, abstract TEXT, authors TEXT, year INTEGER, venue TEXT, doi TEXT,
  arxiv_id TEXT, url TEXT, pdf_url TEXT, pub_type TEXT, citation_count INTEGER,
  discovery_path TEXT, raw TEXT, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_record_doi ON record(doi);
CREATE INDEX IF NOT EXISTS ix_record_arxiv ON record(arxiv_id);

CREATE TABLE IF NOT EXISTS merge_candidate (
  id INTEGER PRIMARY KEY, report_a INTEGER NOT NULL, report_b INTEGER NOT NULL,
  score REAL NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
  created_at TEXT NOT NULL, UNIQUE(report_a, report_b)
);

CREATE TABLE IF NOT EXISTS screening (
  id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES report(id), stage TEXT NOT NULL,
  reviewer TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT, is_suggestion INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rank_score (
  report_id INTEGER NOT NULL, rq_index INTEGER NOT NULL, dimension TEXT NOT NULL,
  score REAL NOT NULL, reasons TEXT, computed_at TEXT NOT NULL,
  PRIMARY KEY(report_id, rq_index, dimension)
);

CREATE TABLE IF NOT EXISTS document (
  id INTEGER PRIMARY KEY, report_id INTEGER REFERENCES report(id), sha256 TEXT NOT NULL,
  path TEXT NOT NULL, n_pages INTEGER NOT NULL, parse_report TEXT, created_at TEXT NOT NULL,
  UNIQUE(report_id, sha256)
);

CREATE TABLE IF NOT EXISTS page (
  document_id INTEGER NOT NULL REFERENCES document(id), page_no INTEGER NOT NULL,
  text TEXT NOT NULL, section TEXT, needs_ocr INTEGER NOT NULL DEFAULT 0, flags TEXT,
  PRIMARY KEY(document_id, page_no)
);

CREATE TABLE IF NOT EXISTS section (
  id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES document(id),
  name TEXT NOT NULL, heading TEXT NOT NULL, page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
  text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pdf_table (
  id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES document(id),
  page_no INTEGER NOT NULL, idx INTEGER NOT NULL, caption TEXT, header TEXT NOT NULL,
  rows TEXT NOT NULL, bbox TEXT
);

CREATE TABLE IF NOT EXISTS evidence (
  id INTEGER PRIMARY KEY, study_id INTEGER REFERENCES study(id), report_id INTEGER REFERENCES report(id),
  document_id INTEGER REFERENCES document(id), sha256 TEXT, kind TEXT NOT NULL, field TEXT NOT NULL,
  value TEXT, unit TEXT, page INTEGER, table_id INTEGER, row_idx INTEGER, col_idx INTEGER,
  row_header TEXT, col_header TEXT, snippet TEXT, conditions TEXT,
  status TEXT NOT NULL DEFAULT 'unverified', verified_by TEXT, verify_note TEXT,
  extractor TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_evidence_study ON evidence(study_id);

CREATE TABLE IF NOT EXISTS appraisal (
  id INTEGER PRIMARY KEY, study_id INTEGER NOT NULL REFERENCES study(id), aspect TEXT NOT NULL,
  rating TEXT NOT NULL, rationale TEXT, evidence_ids TEXT, reviewer TEXT NOT NULL,
  created_at TEXT NOT NULL, UNIQUE(study_id, aspect, reviewer)
);

CREATE TABLE IF NOT EXISTS reviewer_question (
  id INTEGER PRIMARY KEY, study_id INTEGER NOT NULL, aspect TEXT NOT NULL, question TEXT NOT NULL,
  evidence_ids TEXT, answered INTEGER NOT NULL DEFAULT 0, answer TEXT, created_at TEXT NOT NULL,
  UNIQUE(study_id, aspect, question)
);

CREATE TABLE IF NOT EXISTS gap_card (
  id INTEGER PRIMARY KEY, rq_index INTEGER NOT NULL, claim TEXT NOT NULL,
  nearest_study_ids TEXT, counter_evidence TEXT, search_coverage TEXT,
  min_experiment TEXT, closure_condition TEXT, status TEXT NOT NULL,
  strength REAL, feasibility REAL, impact REAL, conflicts TEXT, notes TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, needs_review INTEGER NOT NULL DEFAULT 0,
  title TEXT, detail TEXT
);

CREATE TABLE IF NOT EXISTS dependency (
  evidence_id INTEGER NOT NULL REFERENCES evidence(id), artifact TEXT NOT NULL, artifact_id TEXT NOT NULL,
  PRIMARY KEY(evidence_id, artifact, artifact_id)
);

CREATE TABLE IF NOT EXISTS claim (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, evidence_ids TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0,
  section TEXT, needs_review INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_use (
  id INTEGER PRIMARY KEY, stage TEXT NOT NULL, tool TEXT NOT NULL, model TEXT, purpose TEXT NOT NULL,
  human_oversight TEXT NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS term_run (
  id INTEGER PRIMARY KEY, protocol_version INTEGER NOT NULL, settings TEXT, stats TEXT,
  applied_version INTEGER, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS term_candidate (
  id INTEGER PRIMARY KEY, term_run_id INTEGER NOT NULL REFERENCES term_run(id), block INTEGER NOT NULL,
  term TEXT NOT NULL, relation TEXT NOT NULL, origins TEXT NOT NULL, score REAL, checks TEXT,
  status TEXT NOT NULL DEFAULT 'proposed', reason TEXT, decided_by TEXT, created_at TEXT NOT NULL,
  UNIQUE(term_run_id, block, term)
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY, at TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
  entity TEXT, entity_id TEXT, details TEXT
);
"""

JSON_COLUMNS = {
    "content", "params", "authors", "raw", "parse_report", "flags", "header", "rows", "bbox",
    "conditions", "evidence_ids", "nearest_study_ids", "counter_evidence", "search_coverage",
    "conflicts", "details", "detail", "reasons", "claim", "settings", "stats", "origins", "checks",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _encode(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    if hasattr(v, "value") and not isinstance(v, (str, int, float)):  # Enum
        return v.value
    if hasattr(v, "model_dump"):
        return json.dumps(v.model_dump(), ensure_ascii=False, sort_keys=True)
    return v


def _decode_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    out: dict[str, Any] = {}
    for k in row.keys():  # noqa: SIM118 (sqlite3.Row)
        v = row[k]
        if k in JSON_COLUMNS and isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
        out[k] = v
    return out


class Store:
    """Thin, explicit data-access layer. No ORM: every query is visible and testable."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL") if self.path != ":memory:" else None
        self.conn.executescript(SCHEMA)
        cur = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'")
        r = cur.fetchone()
        if r is None:
            self.conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        elif int(r[0]) > SCHEMA_VERSION:
            raise RuntimeError(f"database schema v{r[0]} is newer than this software (v{SCHEMA_VERSION})")
        elif int(r[0]) < SCHEMA_VERSION:
            if int(r[0]) < 2:
                self._migrate_aspects_v2()
            self._migrate_gap_cards_v3()
            self.conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(SCHEMA_VERSION),))
        self.conn.commit()

    def _migrate_gap_cards_v3(self) -> None:
        """v3 gave gap cards a title and a detail record (gap, quotes, research question, solution direction)."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(gap_card)")}
        for c in ("title", "detail"):
            if c not in cols:
                self.conn.execute(f"ALTER TABLE gap_card ADD COLUMN {c} TEXT")

    def _migrate_aspects_v2(self) -> None:
        """v2 renamed the appraisal aspects to the review team's 12-item list. Machine ratings are dropped (they are
        regenerated by `slr appraise`); human ratings and reviewer questions move to the new key. A human rating whose
        new key is already taken stays under its old key: it is kept in the database but no longer shown."""
        from .models import LEGACY_ASPECTS

        self.conn.execute(f"DELETE FROM appraisal WHERE reviewer='auto' AND aspect IN ({','.join('?' * len(LEGACY_ASPECTS))})",
                          list(LEGACY_ASPECTS))
        for old, new in LEGACY_ASPECTS.items():
            self.conn.execute("UPDATE OR IGNORE appraisal SET aspect=? WHERE aspect=?", (new, old))
            self.conn.execute("UPDATE OR IGNORE reviewer_question SET aspect=? WHERE aspect=?", (new, old))
        self.conn.execute("INSERT INTO audit_log(at, actor, action, details) VALUES (datetime('now'), 'system', "
                          "'migrate.aspects_v2', '{}')")

    # ------------------------------------------------------------------ basics
    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[Store]:
        try:
            yield self
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def insert(self, table: str, **cols: Any) -> int:
        if "created_at" in self._columns(table) and "created_at" not in cols:
            cols["created_at"] = now()
        if "updated_at" in self._columns(table) and "updated_at" not in cols:
            cols["updated_at"] = cols.get("created_at", now())
        keys = list(cols)
        sql = f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})"
        cur = self.conn.execute(sql, [_encode(cols[k]) for k in keys])
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def update(self, table: str, row_id: int, **cols: Any) -> None:
        if not cols:
            return
        if "updated_at" in self._columns(table) and "updated_at" not in cols:
            cols["updated_at"] = now()
        sets = ",".join(f"{k}=?" for k in cols)
        self.conn.execute(f"UPDATE {table} SET {sets} WHERE id=?", [*(_encode(v) for v in cols.values()), row_id])
        self.conn.commit()

    def get(self, table: str, row_id: int) -> dict[str, Any] | None:
        return _decode_row(self.conn.execute(f"SELECT * FROM {table} WHERE id=?", (row_id,)).fetchone())

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        return [_decode_row(r) for r in self.conn.execute(sql, [_encode(p) for p in params]).fetchall()]  # type: ignore[misc]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        return _decode_row(self.conn.execute(sql, [_encode(p) for p in params]).fetchone())

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        r = self.conn.execute(sql, [_encode(p) for p in params]).fetchone()
        return None if r is None else r[0]

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        self.conn.execute(sql, [_encode(p) for p in params])
        self.conn.commit()

    _col_cache: dict[str, set[str]] = {}

    def _columns(self, table: str) -> set[str]:
        key = f"{self.path}:{table}"
        if key not in self._col_cache:
            self._col_cache[key] = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
        return self._col_cache[key]

    # ------------------------------------------------------------------ audit
    def audit(self, action: str, entity: str | None = None, entity_id: Any = None,
              actor: str = "system", **details: Any) -> None:
        self.insert("audit_log", at=now(), actor=actor, action=action, entity=entity,
                    entity_id=None if entity_id is None else str(entity_id), details=details or None)

    # ------------------------------------------------------------------ project
    def project(self) -> dict[str, Any] | None:
        return self.one("SELECT * FROM project ORDER BY id LIMIT 1")

    def init_project(self, name: str, mode: str = "exploration") -> int:
        if self.project():
            raise RuntimeError("project already initialised in this database")
        pid = self.insert("project", name=name, mode=mode)
        self.audit("project.init", "project", pid, name=name, mode=mode)
        return pid

    def set_mode(self, mode: str) -> None:
        p = self.project()
        if not p:
            raise RuntimeError("no project")
        self.update("project", p["id"], mode=mode)
        self.audit("project.mode", "project", p["id"], mode=mode)
