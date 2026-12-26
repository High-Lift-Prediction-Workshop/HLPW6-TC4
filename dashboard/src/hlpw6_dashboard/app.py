from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from hlpw6_aiml.packaging import PackageError, verify_package
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .ground_truth import GroundTruthError, GroundTruthStore
from .metrics import METRICS, public_configuration
from .storage import DashboardStore, DuplicatePackageError, StorageError


def csv_value(value: Any) -> Any:
    # Participant method names and contact details are untrusted spreadsheet text.
    return (
        "'" + value
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r"))
        else value
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_environment()
    rebuilt = resolved.open_profiles()
    truth = GroundTruthStore(rebuilt=rebuilt)
    store = DashboardStore(resolved.runtime)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        store.close()

    application = FastAPI(
        title="HLPW6 AI/ML Local Dashboard",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    application.state.settings = resolved
    application.state.store = store
    application.state.ground_truth = truth
    application.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]
    )

    @application.middleware("http")
    async def security_headers(request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and origin
            and origin != str(request.base_url).rstrip("/")
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Use the dashboard on this computer to modify local results."},
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "dataset_id": "hiliftaeroml",
            "submissions": len(await run_in_threadpool(store.list)),
            "ground_truth_cases": truth.index["case_count"],
        }

    @application.get("/api/config")
    async def configuration() -> dict[str, Any]:
        configuration = public_configuration()
        return {
            **configuration,
            "ground_truth": truth.summary(),
            "allow_demonstration": resolved.allow_demonstration,
        }

    @application.get("/api/submissions")
    async def submissions() -> dict[str, Any]:
        rows = await run_in_threadpool(store.list)
        return {"count": len(rows), "submissions": rows}

    @application.post("/api/submissions/import", status_code=201)
    async def import_submission(
        package: Annotated[UploadFile, File(description="Submission ZIP")],
    ) -> dict[str, Any]:
        filename = package.filename or ""
        if Path(filename).suffix.lower() != ".zip":
            raise HTTPException(status_code=400, detail="Choose a submission ZIP file.")
        temporary = store.temporary_upload_path()
        received = 0
        try:
            with temporary.open("xb") as stream:
                while chunk := await package.read(1024 * 1024):
                    received += len(chunk)
                    if received > resolved.maximum_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                "The ZIP is larger than this dashboard's configured upload limit."
                            ),
                        )
                    stream.write(chunk)
            verified = await run_in_threadpool(
                verify_package, temporary, allow_demonstration=resolved.allow_demonstration,
                rebuilt=rebuilt,
            )
            row = await run_in_threadpool(store.import_package, verified, filename)
            return {
                "message": "Submission ZIP verified and imported.",
                "submission": row,
            }
        except HTTPException:
            raise
        except DuplicatePackageError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except (PackageError, StorageError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        finally:
            await package.close()
            temporary.unlink(missing_ok=True)

    @application.get("/api/submissions/{import_id}")
    async def submission(import_id: str) -> dict[str, Any]:
        try:
            return await run_in_threadpool(store.get, import_id)
        except StorageError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @application.get("/api/submissions/{import_id}/package")
    async def download_package(import_id: str) -> FileResponse:
        try:
            row = await run_in_threadpool(store.get, import_id)
            path = await run_in_threadpool(store.package_path, import_id)
        except StorageError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return FileResponse(
            path,
            media_type="application/zip",
            filename=row["source_filename"],
        )

    @application.get("/api/submissions/{import_id}/profiles/{case_id}")
    async def profile_case(import_id: str, case_id: str) -> dict[str, Any]:
        try:
            payload, metadata, scope = await run_in_threadpool(
                store.profile_payload, import_id, case_id
            )
            return await run_in_threadpool(
                truth.case, case_id, prediction_payload=payload, metadata=metadata, scope=scope
            )
        except (StorageError, GroundTruthError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @application.get("/api/submissions/{import_id}/regional-diagnostics")
    async def regional_diagnostics(import_id: str) -> dict[str, Any]:
        try:
            return await run_in_threadpool(store.regional_diagnostics, import_id)
        except StorageError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @application.delete("/api/submissions/{import_id}")
    async def remove_submission(import_id: str) -> dict[str, Any]:
        try:
            result = await run_in_threadpool(store.remove, import_id)
        except StorageError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return {
            "message": "Submission removed from the dashboard; its ZIP was moved to local trash.",
            **result,
        }

    @application.get("/api/ground-truth/{case_id}")
    async def ground_truth_case(case_id: str) -> dict[str, Any]:
        try:
            return await run_in_threadpool(truth.case, case_id)
        except GroundTruthError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @application.get("/api/exports/submissions.json")
    async def export_json() -> JSONResponse:
        rows = await run_in_threadpool(store.list)
        return JSONResponse(
            {
                "schema": "hlpw6-aiml-organiser-export-v1",
                "schema_version": 1,
                "dataset_id": "hiliftaeroml",
                "submissions": rows,
            },
            headers={"Content-Disposition": "attachment; filename=hlpw6-submissions.json"},
        )

    @application.get("/api/exports/submissions.csv")
    async def export_csv() -> Response:
        rows = await run_in_threadpool(store.list)
        metric_ids = [metric["id"] for metric in METRICS]
        columns = [
            "submission_id",
            "method_name",
            "contact_email",
            "prediction_scope",
            "force_prediction_source",
            "training_regime",
            "target_data_used",
            "external_pretraining",
            "split_id",
            "split_official",
            "train_case_count",
            "validation_case_count",
            "test_case_count",
            "evaluator_version",
            "imported_at",
            "package_sha256",
            *metric_ids,
            "inference_hardware", "inference_devices_per_job", "inference_max_devices",
            "inference_precision", "inference_wall_seconds", "inference_device_seconds",
            "includes_preprocessing", "includes_mapping", "cases_per_second",
            "seconds_per_case", "device_seconds_per_case", "peak_device_memory_bytes",
            "total_parameter_count", "training_hardware", "training_device_hours",
            "training_basis", "training_scope",
        ]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            values = {**row, **row["metric_values"], **(row["compute_summary"] or {})}
            writer.writerow({key: csv_value(values.get(key)) for key in columns})
        return Response(
            output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=hlpw6-submissions.csv"},
        )

    @application.exception_handler(json.JSONDecodeError)
    async def invalid_stored_json(_, error: json.JSONDecodeError):
        return JSONResponse(status_code=500, content={"detail": f"stored JSON is invalid: {error}"})

    if not resolved.web.is_dir():
        raise RuntimeError("dashboard web assets are missing")
    application.mount("/", StaticFiles(directory=resolved.web, html=True), name="dashboard")
    return application
