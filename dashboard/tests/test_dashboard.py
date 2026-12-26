from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hlpw6_aiml.archive import npz_arrays
from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.evaluation import evaluate_entry
from hlpw6_aiml.jsonio import read_json, write_json
from hlpw6_aiml.packaging import package_result
from hlpw6_aiml.profiles import encode_cp
from hlpw6_aiml.reference.compact_profiles import deterministic_npz_bytes, encode_velocity_storage

from hlpw6_dashboard import ground_truth
from hlpw6_dashboard.app import create_app
from hlpw6_dashboard.config import Settings
from hlpw6_dashboard.ground_truth import GroundTruthStore

ROOT = Path(__file__).resolve().parents[1]


def local_client(app):
    return TestClient(app, base_url="http://127.0.0.1")


def settings(tmp_path, **kwargs):
    return Settings(runtime=tmp_path / "runtime", web=ROOT / "web", **kwargs)


@pytest.fixture
def packages(tmp_path):
    files = []
    for scope in ("surface_only", "surface_and_volume"):
        root = tmp_path / scope
        create_demo(root, scope)
        entry = read_json(root / "entry/entry.json")
        entry["method_name"] = "=Untrusted method <script>"
        write_json(root / "entry/entry.json", entry)
        evaluate_entry(root / "entry", root / "support", root / "output", demonstration=True)
        path = tmp_path / f"{scope}.zip"
        package_result(root / "output", path, allow_demonstration=True)
        files.append(path)
    return files


def upload(client, path):
    with path.open("rb") as stream:
        return client.post(
            "/api/submissions/import", files={"package": (path.name, stream, "application/zip")}
        )


def test_local_static_api_and_demo_rejection(tmp_path, packages):
    with local_client(create_app(settings(tmp_path))) as client:
        assert client.get("/api/health").json()["ground_truth_cases"] == 1355
        config = client.get("/api/config").json()
        assert len(config["splits"]) == 14
        assert config["allow_demonstration"] is False
        assert isinstance(config["native_import_enabled"], bool)
        response = client.get("/")
        assert response.status_code == 200
        assert "HLPW6" in response.text and "AutoCFD" not in response.text
        for path in ("/app.js", "/styles.css", "/vendor/chart.umd.min.js"):
            assert client.get(path).status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert client.get("/", headers={"Host": "external.example"}).status_code == 400
        assert (
            client.post(
                "/api/submissions/import", headers={"Origin": "https://external.example"}
            ).status_code
            == 403
        )
        rejected = upload(client, packages[0])
        assert rejected.status_code == 400 and "not workshop submissions" in rejected.text
        assert client.get("/api/submissions").json()["count"] == 0


def test_import_both_scopes_persistence_exports_and_recoverable_delete(tmp_path, packages):
    configuration = settings(tmp_path, allow_demonstration=True)
    app = create_app(configuration)
    ids = []
    with local_client(app) as client:
        for path in packages:
            response = upload(client, path)
            assert response.status_code == 201, response.text
            row = response.json()["submission"]
            ids.append(row["import_id"])
            assert row["is_latest"] and row["has_regional_diagnostics"]
            assert client.get(f"/api/submissions/{ids[-1]}/package").content == path.read_bytes()
            report = client.get(f"/api/submissions/{ids[-1]}/regional-diagnostics").json()
            assert report["schema"] == "hlpw6-aiml-regional-aggregate-v1"
            assert report["schema"] in client.get("/api/config").json()["regional_reports"]
            assert len(report["fields"]) == (2 if row["prediction_scope"] == "surface_only" else 4)
        assert upload(client, packages[0]).status_code == 409
        rows = client.get("/api/submissions").json()["submissions"]
        assert len(rows) == 2 and all(row["is_latest"] for row in rows)
        assert len(client.get("/api/exports/submissions.json").json()["submissions"]) == 2
        assert "'=Untrusted method" in client.get("/api/exports/submissions.csv").text
    with local_client(create_app(configuration)) as client:
        assert client.get("/api/submissions").json()["count"] == 2
        response = client.delete(f"/api/submissions/{ids[0]}")
        assert response.status_code == 200
        assert Path(response.json()["recoverable_path"]).is_file()
        assert client.get(f"/api/submissions/{ids[0]}").status_code == 404
        assert client.get("/api/submissions").json()["count"] == 1


def test_upload_limits_and_missing_case(tmp_path, packages):
    with local_client(create_app(settings(tmp_path, maximum_upload_bytes=20))) as client:
        assert upload(client, packages[0]).status_code == 413
        assert client.get("/api/ground-truth/nonexistent").status_code == 404
        assert not list((tmp_path / "runtime/.uploads").iterdir())


def test_invalid_installed_support_fails_before_runtime_creation(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    write_json(profiles / "manifest.json", {"release_id": "wrong"})
    configuration = settings(tmp_path, profile_support=profiles)
    with pytest.raises(ContractError, match="manifest"):
        create_app(configuration)
    assert not configuration.runtime.exists()


@pytest.fixture
def v3_case():
    # Two disconnected branches at A, then one branch per remaining station.
    x = np.tile([2.0, 1.0], 11)
    z = np.arange(15, dtype=float)
    return {
        "cp_xyz_in": np.column_stack((x, x * 0, x * 0)),
        "cp_truth": np.arange(x.size, dtype=float) / 32 - 0.5,
        "cp_branch_point_offsets": np.arange(0, x.size + 1, 2, dtype=np.int32),
        "cp_branch_row_code": np.array([0, *range(10)], dtype=np.uint8),
        "velocity_requested_xyz_in": np.column_stack((z * 0, z * 0, z)),
        "velocity_valid_mask": z % 3 != 1,
        "velocity_station_row_offsets": np.arange(0, z.size + 1, 3, dtype=np.int32),
        "velocity_truth_speed_over_uinf": (z / 16).astype(np.float32),
    }


def test_on_demand_coverage_and_case_api(tmp_path, monkeypatch, v3_case):
    load_case = Mock(return_value=(v3_case, {}))
    provider = Mock(spec=ground_truth.RebuiltProfiles, case=load_case)
    monkeypatch.setattr(Settings, "open_profiles", lambda self: provider)
    app = create_app(settings(tmp_path, offline=True))
    store = app.state.ground_truth
    with local_client(app) as client:
        summary = store.summary()
        assert summary["case_count"] == len(set(summary["case_ids"])) == 1355
        assert client.get("/api/health").json()["ground_truth_cases"] == summary["case_count"]
        assert client.get("/api/ground-truth/nonexistent").status_code == 404
        load_case.assert_not_called()
        case_id = summary["case_ids"][0]
        response = client.get(f"/api/ground-truth/{case_id}")
        assert response.status_code == 200, response.text
        load_case.assert_called_once_with(case_id)
        series = response.json()["series"]
        assert len(series) == 15
        assert all(row["prediction"] is None for row in series)
        assert series[0]["coordinate"] == [2, 1, None, 2, 1, None]
        assert series[10]["coordinate"] == [0, 1, 2]
        assert series[10]["truth"] == [0, None, 0.125]


def test_provider_failure_is_not_replaced_with_display_data():
    provider = Mock(spec=ground_truth.RebuiltProfiles)
    provider.case.side_effect = ContractError("profile unavailable offline")
    store = GroundTruthStore(rebuilt=provider)
    case_id = next(iter(store.locations))
    provider.case.assert_not_called()
    with pytest.raises(ContractError, match="profile unavailable offline"):
        store.case(case_id)


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_v3_prediction_alignment(monkeypatch, v3_case, scope):
    provider = Mock(spec=ground_truth.RebuiltProfiles)
    provider.case.return_value = v3_case, {}
    store = GroundTruthStore(rebuilt=provider)
    case_id = next(iter(store.locations))
    expected = {
        "surface_cp": {"support_identity_sha256": "b" * 64},
        "volume_velocity": {"support_identity_sha256": "c" * 64},
    }
    metadata = dict(expected)
    arrays = {"cp_q_delta": encode_cp(v3_case["cp_truth"], v3_case["cp_branch_point_offsets"])}
    if scope == "surface_and_volume":
        arrays["velocity_speed_over_u_inf"] = encode_velocity_storage(
            v3_case["velocity_truth_speed_over_uinf"][v3_case["velocity_valid_mask"]]
        )
    else:
        metadata["volume_velocity"] = {"submitted": False}
    payload = deterministic_npz_bytes(arrays, order=tuple(arrays))
    # The tiny fixture is not an official support. Keep the real NPZ and profile codecs.
    monkeypatch.setattr(ground_truth, "compact_case_metadata", lambda truth: expected)
    validate = Mock(return_value=npz_arrays(payload, set(arrays)))
    monkeypatch.setattr(ground_truth, "validate_profile_payload", validate)
    data = store.case(case_id, prediction_payload=payload, metadata=metadata, scope=scope)
    validate.assert_called_once_with(payload, metadata, scope)
    assert len(data["series"]) == 15
    for series in data["series"]:
        assert len(series["coordinate"]) == len(series["truth"])
        if series["panel"] == "velocity" and scope == "surface_only":
            assert series["prediction"] is None
        else:
            for predicted, reference in zip(series["prediction"], series["truth"], strict=True):
                if reference is None:
                    assert predicted is None
                else:
                    assert predicted == pytest.approx(reference, abs=1 / 2048)
    for field in ("surface_cp", "volume_velocity"):
        if field == "volume_velocity" and scope == "surface_only":
            continue
        mismatch = {**metadata, field: {"support_identity_sha256": "a" * 64}}
        with pytest.raises(ContractError, match="support identities differ"):
            store.case(case_id, prediction_payload=payload, metadata=mismatch, scope=scope)


def test_private_runtime_and_offline_cache(tmp_path):
    web = ROOT / "web"
    with pytest.raises(ValueError, match="separate"):
        Settings(runtime=web / "results", web=web)
    configuration = settings(tmp_path, offline=True)
    with local_client(create_app(configuration)) as client:
        cid = client.get("/api/config").json()["ground_truth"]["case_ids"][0]
        response = client.get(f"/api/ground-truth/{cid}")
        assert response.status_code == 404 and "offline" in response.text
        assert not (configuration.runtime / "cache").exists()
    reader = configuration.open_profiles()
    reader.root.mkdir(parents=True)
    (reader.root / "distribution.json").write_text("{}")
    with pytest.raises(ContractError, match="pinned SHA-256"):
        reader.case(cid)
    with pytest.raises(ContractError, match="unknown reference case"):
        reader.case("../not-a-case")


def test_compute_is_verified_persisted_and_exported(tmp_path):
    import csv
    import io

    from hlpw6_aiml.compute import init_compute

    root = tmp_path / "test"
    create_demo(root, "surface_and_volume")
    scored = root / "scored"
    evaluate_entry(root / "entry", root / "support", scored, demonstration=True)
    init_compute(scored)
    path = scored / "compute.json"
    record = read_json(path)
    record.update(read_json(ROOT.parent / "examples" / "compute.example.json"))
    record["inference_compute"]["case_count"] = 2
    write_json(path, record)
    package = root / "example.zip"
    package_result(scored, package, allow_demonstration=True)
    config = settings(tmp_path, allow_demonstration=True)
    with local_client(create_app(config)) as client:
        result = upload(client, package)
        assert result.status_code == 201
        assert result.json()["submission"]["compute"] == record
    with local_client(create_app(config)) as client:
        row = client.get("/api/exports/submissions.json").json()["submissions"][0]
        assert row["compute"] == record
        assert row["compute_summary"]["seconds_per_case"] == 90
        assert row["compute_summary"]["training_basis"] == "estimated"
        exported = client.get("/api/exports/submissions.csv")
        csv_row = next(csv.DictReader(io.StringIO(exported.text)))
        assert csv_row["training_device_hours"] == "48"
        assert csv_row["inference_precision"] == "fp32"
        assert csv_row["device_seconds_per_case"] == "162.0"
        assert csv_row["peak_device_memory_bytes"] == ""
