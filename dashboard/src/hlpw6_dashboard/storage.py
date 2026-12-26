from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from hlpw6_aiml.compute import compute_summary
from hlpw6_aiml.jsonio import canonical_json_bytes, read_json_bytes
from hlpw6_aiml.packaging import VerifiedPackage
from hlpw6_aiml.scores import displayed_score


class StorageError(ValueError):
    """Raised when an imported package cannot be persisted or located."""


class DuplicatePackageError(StorageError):
    """Raised when the exact package has already been imported."""


class DashboardStore:
    @staticmethod
    def _identity(row: sqlite3.Row) -> tuple[str, ...]:
        result = json.loads(row["result_json"])
        split = result["split"]
        return (
            row["submission_id"],
            row["split_id"],
            result["prediction_scope"],
            split["case_set_sha256"],
            split["training_case_set_sha256"],
            split["validation_case_set_sha256"],
        )

    def __init__(self, runtime: Path | str):
        self.root = Path(runtime).expanduser().resolve()
        self.database = self.root / "dashboard.sqlite3"
        self.submissions = self.root / "submissions"
        self.trash = self.root / "trash"
        self.uploads = self.root / ".uploads"
        self._upload_prefix = f"upload-{uuid4().hex}-"
        for directory in (self.root, self.submissions, self.trash, self.uploads):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    import_id TEXT PRIMARY KEY,
                    package_sha256 TEXT NOT NULL UNIQUE,
                    submission_id TEXT NOT NULL,
                    method_name TEXT NOT NULL,
                    contact_email TEXT NOT NULL,
                    split_id TEXT NOT NULL,
                    split_official INTEGER NOT NULL,
                    train_case_count INTEGER,
                    validation_case_count INTEGER,
                    test_case_count INTEGER NOT NULL,
                    evaluator_version TEXT NOT NULL,
                    imported_at TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    entry_count INTEGER NOT NULL,
                    zip_filename TEXT NOT NULL UNIQUE,
                    result_json TEXT NOT NULL,
                    profile_index_json TEXT NOT NULL
                )
                """
            )
            columns = connection.execute("PRAGMA table_info(submissions)").fetchall()
            if "compute_json" not in {column["name"] for column in columns}:
                connection.execute("ALTER TABLE submissions ADD COLUMN compute_json TEXT")
            connection.execute("CREATE INDEX IF NOT EXISTS submissions_split ON submissions(split_id)")
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS submissions_identity
                ON submissions(submission_id, split_id, imported_at DESC)
                """
            )

    def temporary_upload_path(self) -> Path:
        return self.uploads / f"{self._upload_prefix}{uuid4().hex}.zip"

    def import_package(self, verified: VerifiedPackage, source_filename: str) -> dict[str, Any]:
        import_id = verified.package_sha256
        destination = self.submissions / f"{verified.package_sha256}.zip"
        source_name = Path(source_filename).name[:255] or "submission.zip"
        result = verified.result
        submission = result["submission"]
        split = result["split"]
        imported_at = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        with self._connect() as connection:
            # Reserve the writer before checking the digest or moving the upload.
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT import_id FROM submissions WHERE package_sha256 = ?",
                (verified.package_sha256,),
            ).fetchone()
            if existing:
                raise DuplicatePackageError(
                    "this exact evaluator package is already imported "
                    f"({existing['import_id'][:12]})"
                )
            if destination.exists():
                raise StorageError("a package file exists without a matching database record")
            shutil.move(str(verified.path), destination)
            try:
                connection.execute(
                    """
                    INSERT INTO submissions (
                        import_id, package_sha256, submission_id, method_name, contact_email,
                        split_id, split_official, train_case_count, validation_case_count,
                        test_case_count, evaluator_version, imported_at, source_filename,
                        size_bytes, entry_count, zip_filename, result_json, profile_index_json,
                        compute_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        import_id,
                        verified.package_sha256,
                        submission["submission_id"],
                        submission["method_name"].strip(),
                        submission["contact_email"].strip(),
                        split["split_id"],
                        1 if split["official"] else 0,
                        split["train_case_count"],
                        split["validation_case_count"],
                        split["test_case_count"],
                        result["evaluator"]["version"],
                        imported_at,
                        source_name,
                        verified.size_bytes,
                        verified.entry_count,
                        destination.name,
                        canonical_json_bytes(result).decode("utf-8"),
                        canonical_json_bytes(verified.profile_index).decode("utf-8"),
                        canonical_json_bytes(verified.compute).decode("utf-8") if verified.compute else None,
                    ),
                )
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
        return self.get(import_id)

    @staticmethod
    def _row(row: sqlite3.Row, *, latest_keys: set[tuple[str, ...]]) -> dict[str, Any]:
        result = json.loads(row["result_json"])
        submission = result["submission"]
        compute = json.loads(row["compute_json"]) if row["compute_json"] else None
        return {
            "compute": compute,
            "compute_summary": compute_summary(compute) if compute else None,
            "import_id": row["import_id"],
            "package_sha256": row["package_sha256"],
            "submission_id": row["submission_id"],
            "method_name": row["method_name"],
            "contact_email": row["contact_email"],
            "split_id": row["split_id"],
            "split_official": bool(row["split_official"]),
            "train_case_count": row["train_case_count"],
            "validation_case_count": row["validation_case_count"],
            "test_case_count": row["test_case_count"],
            "test_case_ids": result["split"]["test_case_ids"],
            "case_set_sha256": result["split"]["case_set_sha256"],
            "training_case_set_sha256": result["split"]["training_case_set_sha256"],
            "validation_case_set_sha256": result["split"]["validation_case_set_sha256"],
            "evaluation_kind": result["evaluation_kind"],
            "evaluator_version": row["evaluator_version"],
            "imported_at": row["imported_at"],
            "source_filename": row["source_filename"],
            "size_bytes": row["size_bytes"],
            "entry_count": row["entry_count"],
            "metric_values": result["metric_values"],
            "displayed_score": displayed_score(result["metric_values"]["overall_score"]),
            "prediction_scope": result.get("prediction_scope", "surface_and_volume"),
            "force_prediction_source": result.get("force_prediction_source", "field_integrated"),
            "training_regime": submission.get("training_regime", "not_declared_legacy"),
            "target_data_used": submission.get("target_data_used"),
            "external_pretraining": submission.get("external_pretraining"),
            "pretraining_data": submission.get("pretraining_data", []),
            "component_scores": result.get("component_scores", {}),
            "component_availability": result.get("component_availability", {}),
            "scoring": result.get("scoring", {}),
            "prediction_artifact": submission.get("prediction_artifact"),
            "has_regional_diagnostics": result.get("has_regional_diagnostics", False),
            "is_latest": DashboardStore._identity(row) in latest_keys,
        }

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM submissions ORDER BY imported_at DESC"
            ).fetchall()
        latest_keys: set[tuple[str, ...]] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            key = self._identity(row)
            is_latest = key not in latest_keys
            if is_latest:
                latest_keys.add(key)
            item = self._row(row, latest_keys={key} if is_latest else set())
            result.append(item)
        return result

    def _database_row(self, import_id: str) -> sqlite3.Row:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM submissions WHERE import_id = ?", (import_id,)
            ).fetchone()
        if row is None:
            raise StorageError("submission import was not found")
        return row

    def get(self, import_id: str) -> dict[str, Any]:
        row = self._database_row(import_id)
        key = self._identity(row)
        with self._connect() as connection:
            latest = connection.execute(
                """
                SELECT import_id FROM submissions
                WHERE submission_id = ? AND split_id = ?
                  AND json_extract(result_json, '$.prediction_scope') = ?
                  AND json_extract(result_json, '$.split.case_set_sha256') = ?
                  AND json_extract(result_json, '$.split.training_case_set_sha256') = ?
                  AND json_extract(result_json, '$.split.validation_case_set_sha256') = ?
                ORDER BY imported_at DESC LIMIT 1
                """,
                key,
            ).fetchone()
        return self._row(row, latest_keys={key} if latest["import_id"] == import_id else set())

    def package_path(self, import_id: str) -> Path:
        row = self._database_row(import_id)
        path = (self.submissions / row["zip_filename"]).resolve()
        if path.parent != self.submissions or not path.is_file() or path.is_symlink():
            raise StorageError("stored evaluator package is unavailable")
        return path

    def profile_payload(self, import_id: str, case_id: str) -> tuple[bytes, dict[str, Any], str]:
        row = self._database_row(import_id)
        result = json.loads(row["result_json"])
        if result["evaluation_kind"] == "demonstration":
            raise StorageError("demonstrations cannot overlay native CFD")
        if case_id not in result["split"]["test_case_ids"]:
            raise StorageError("case is not part of this submission's test split")
        index = json.loads(row["profile_index_json"])
        matches = [item for item in index["cases"] if case_id == item["case_id"]]
        if len(matches) != 1:
            raise StorageError("profile case has no unique package location")
        with zipfile.ZipFile(self.package_path(import_id), "r") as archive:
            payload = archive.read(matches[0]["path"])
        return payload, matches[0], result["prediction_scope"]

    def regional_diagnostics(self, import_id: str) -> dict[str, Any]:
        row = self._database_row(import_id)
        result = json.loads(row["result_json"])
        if not result.get("has_regional_diagnostics"):
            raise StorageError("regional field diagnostics are unavailable for this package")
        try:
            with zipfile.ZipFile(self.package_path(import_id), "r") as archive:
                document = read_json_bytes(archive.read("regional-diagnostics.json"))
        except (KeyError, zipfile.BadZipFile, ValueError) as error:
            raise StorageError("stored regional field diagnostics are unavailable") from error
        if (
            not isinstance(document, dict)
            or document.get("schema") not in {
                "hlpw6-aiml-regional-aggregate-v1", "hlpw6-aiml-regional-aggregate-v2"
            }
        ):
            raise StorageError("stored regional field diagnostics have an unexpected schema")
        return document

    def remove(self, import_id: str) -> dict[str, Any]:
        row = self._database_row(import_id)
        source = self.package_path(import_id)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        destination = self.trash / f"{stamp}-{source.name}"
        counter = 1
        while destination.exists():
            destination = self.trash / f"{stamp}-{counter}-{source.name}"
            counter += 1
        shutil.move(source, destination)
        try:
            with self._connect() as connection:
                connection.execute("DELETE FROM submissions WHERE import_id = ?", (import_id,))
        except BaseException:
            shutil.move(destination, source)
            raise
        return {
            "import_id": import_id,
            "submission_id": row["submission_id"],
            "recoverable_path": str(destination),
        }

    def close(self) -> None:
        for path in self.uploads.glob(f"{self._upload_prefix}*.zip"):
            try:
                if path.is_file() and not path.is_symlink():
                    path.unlink()
            except OSError:
                continue
