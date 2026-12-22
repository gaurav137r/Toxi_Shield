from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

from .report import create_pdf


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class ReportStore:
    def __init__(self, database_path: str):
        self.database_path = database_path
        if database_path != ":memory:":
            database_file = Path(database_path)
            database_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            database_file.touch(mode=0o600, exist_ok=True)
            os.chmod(database_file, 0o600)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    report_json BLOB NOT NULL,
                    report_sha256 TEXT NOT NULL,
                    pdf_blob BLOB NOT NULL,
                    pdf_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    data BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save(
        self,
        report: dict[str, Any],
        evidence_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        report_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        report["incident"]["id"] = report_id
        report["incident"]["created_at"] = created_at
        report["report_sha256"] = hashlib.sha256(canonical_json(report)).hexdigest()
        report_json = canonical_json(report)
        pdf_blob = create_pdf(report, evidence_items)
        pdf_sha256 = hashlib.sha256(pdf_blob).hexdigest()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO reports (id, created_at, report_json, report_sha256, pdf_blob, pdf_sha256)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (report_id, created_at, report_json, report["report_sha256"], pdf_blob, pdf_sha256),
            )
            connection.executemany(
                """
                INSERT INTO evidence (report_id, role, filename, mime_type, sha256, data)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (report_id, item["role"], item["filename"], item["mime_type"], item["sha256"], item["data"])
                    for item in evidence_items
                ],
            )
            connection.execute(
                "INSERT INTO audit_log (report_id, action, created_at) VALUES (?, ?, ?)",
                (report_id, "created", created_at),
            )
        return {
            "id": report_id,
            "created_at": created_at,
            "report": report,
            "pdf": pdf_blob,
            "pdf_sha256": pdf_sha256,
            "evidence": [
                {key: item[key] for key in ("role", "filename", "mime_type", "sha256", "data")}
                for item in evidence_items
            ],
        }

    def get(self, report_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            if row is None:
                return None
            report = json.loads(row["report_json"])
            evidence = connection.execute(
                "SELECT role, filename, mime_type, sha256, data FROM evidence WHERE report_id = ? ORDER BY id",
                (report_id,),
            ).fetchall()
            connection.execute(
                "INSERT INTO audit_log (report_id, action, created_at) VALUES (?, ?, ?)",
                (report_id, "retrieved", datetime.now(timezone.utc).isoformat()),
            )
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "report": report,
            "pdf": row["pdf_blob"],
            "pdf_sha256": row["pdf_sha256"],
            "evidence": [dict(item) for item in evidence],
        }

    def list_reports(self) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, created_at, report_sha256 FROM reports ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def delete(self, report_id: str) -> bool:
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM reports WHERE id = ?", (report_id,)
            ).fetchone()
            if exists is None:
                return False
            connection.execute(
                "INSERT INTO audit_log (report_id, action, created_at) VALUES (?, ?, ?)",
                (report_id, "deleted", datetime.now(timezone.utc).isoformat()),
            )
            connection.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        return True

    def verify(self, report_id: str) -> dict[str, Any]:
        record = self.get(report_id)
        if record is None:
            return {"exists": False, "valid": False, "message": "Report not found."}
        report_payload = dict(record["report"])
        report_payload.pop("report_sha256", None)
        report_hash = hashlib.sha256(canonical_json(report_payload)).hexdigest()
        pdf_hash = hashlib.sha256(record["pdf"]).hexdigest()
        report_evidence = record["report"].get("evidence", [])
        evidence_valid = (
            isinstance(report_evidence, list)
            and len(report_evidence) == len(record["evidence"])
            and all(
                isinstance(report_item, dict)
                and hashlib.sha256(stored["data"]).hexdigest() == stored["sha256"]
                and report_item.get("role") == stored["role"]
                and report_item.get("filename") == stored["filename"]
                and report_item.get("mime_type") == stored["mime_type"]
                and report_item.get("sha256") == stored["sha256"]
                for report_item, stored in zip(report_evidence, record["evidence"])
            )
        )
        report_hash_matches = report_hash == record["report"].get("report_sha256")
        pdf_hash_matches = pdf_hash == record["pdf_sha256"]
        return {
            "exists": True,
            "valid": report_hash_matches and pdf_hash_matches and evidence_valid,
            "report_hash_valid": report_hash_matches,
            "pdf_hash_valid": pdf_hash_matches,
            "evidence_hashes_valid": evidence_valid,
            "pdf_sha256": pdf_hash,
        }
