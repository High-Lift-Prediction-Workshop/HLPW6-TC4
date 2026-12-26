"""Compute declarations are checked independently of scientific scores."""

import copy
import json
import zipfile
from pathlib import Path

import pytest

from hlpw6_aiml.archive import deterministic_zip
from hlpw6_aiml.cli import main
from hlpw6_aiml.compute import compute_summary, init_compute, read_compute, validate_compute
from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.entry import init_entry
from hlpw6_aiml.evaluation import evaluate_entry
from hlpw6_aiml.jsonio import read_json, write_json
from hlpw6_aiml.packaging import package_result, verify_package
from hlpw6_aiml.report import write_report

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "compute.example.json"


def _fill(root):
    init_compute(root)
    path = root / "compute.json"
    form = read_json(path)
    count = form["inference_compute"]["case_count"]
    form.update(read_json(EXAMPLE))
    form["inference_compute"]["case_count"] = count
    write_json(path, form)
    return form


@pytest.fixture
def record(tmp_path):
    entry = init_entry(
        tmp_path,
        split_id="single_aoa_4",
        scope="surface_only",
        submission_id="compute-test",
        method_name="test",
        contact_email="a@example.invalid",
    )
    write_json(tmp_path / "result.json", {"submission": entry})
    return entry, _fill(tmp_path)


def test_complete_split_summary_and_cli(record, tmp_path, capsys):
    entry, form = record
    assert read_compute(tmp_path, entry) == form
    assert main(["check-compute", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)["compute"]
    assert summary["training_device_hours"] == 48
    assert summary["training_basis"] == "estimated"
    assert summary["cases_per_second"] == 0.2
    assert summary["seconds_per_case"] == 5
    assert summary["device_seconds_per_case"] == 9
    assert summary["peak_device_memory_bytes"] is None
    with pytest.raises(FileExistsError):
        init_compute(tmp_path)
    assert read_json(tmp_path / "compute.json") == form


@pytest.mark.parametrize(
    "key,value",
    [
        ("case_count", 1),
        ("case_count", 36.0),
        ("status", "estimated"),
        ("campaign_wall_time_seconds", 0),
        ("campaign_wall_time_seconds", True),
        ("campaign_wall_time_seconds", float("inf")),
        ("campaign_wall_time_seconds", float("nan")),
        ("aggregate_device_time_seconds", 361),
        ("aggregate_device_time_seconds", -1),
        ("devices_per_job", 3),
        ("max_concurrent_device_count", False),
        ("includes_mapping", 1),
        ("includes_preprocessing", None),
        ("execution", {"precision": "bogus"}),
        ("peak_device_memory_bytes", -12),
        ("measurement_notes", " "),
        ("accelerator", {"type": "gpu"}),
        ("predictions", [1, 2]),
    ],
)
def test_bad_inference(record, key, value):
    entry, form = record
    form["inference_compute"][key] = value
    with pytest.raises(ContractError):
        validate_compute(form, entry)


@pytest.mark.parametrize(
    "field", ["schema", "entry_sha256", "split_id", "prediction_scope", "submission_id"]
)
def test_binding(record, field):
    entry, form = record
    form[field] = "wrong"
    with pytest.raises(ContractError, match=field):
        validate_compute(form, entry)


def test_training_stages(record):
    entry, form = record
    stages = form["training"]["stages"]
    stages.append(copy.deepcopy(stages[0]))
    with pytest.raises(ContractError, match="unique"):
        validate_compute(form, entry)
    stages[1]["id"] = "other-stage"
    stages[1]["compute"]["measurement_basis"] = "measured"
    summary = compute_summary(validate_compute(form, entry))
    assert summary["training_basis"] == "estimated + measured"
    assert summary["training_device_hours"] == 96
    stages[0]["compute"]["aggregate_device_hours"] = 50
    with pytest.raises(ContractError, match="aggregate_device_hours"):
        validate_compute(form, entry)
    stages.clear()
    with pytest.raises(ContractError, match="stages"):
        validate_compute(form, entry)


@pytest.mark.parametrize("regime", ["pretrained_zero_shot", "pretrained_official_train"])
def test_upstream_costs_excluded(record, tmp_path, regime):
    entry, form = record
    entry.update(
        training_regime=regime,
        external_pretraining=True,
        pretraining_data=["External"],
        target_data_used="none" if regime == "pretrained_zero_shot" else "official_train",
    )
    root = tmp_path / regime
    write_json(root / "result.json", {"submission": entry})
    assert main(["init-compute", str(root)]) == 0
    output = read_json(root / "compute.json")
    stages = output["training"]["stages"]
    stages[0]["upstream_reference"] = "External model"
    output["inference_compute"] = form["inference_compute"]
    if regime == "pretrained_official_train":
        stages.pop()
        with pytest.raises(ContractError, match="submitter training"):
            validate_compute(output, entry)
        stages.append(form["training"]["stages"][0])
    summary = compute_summary(validate_compute(output, entry))
    assert summary["training_device_hours"] == (None if regime == "pretrained_zero_shot" else 48)


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_package_round_trip_and_required_native_checks(tmp_path, scope):
    root = tmp_path / "test"
    create_demo(root, scope)
    scored = root / "scored"
    result = evaluate_entry(root / "entry", root / "support", scored, demonstration=True)
    zip_path = root / "submission.zip"
    form = _fill(scored)
    form["inference_compute"]["accelerator"]["model"] = "<script>"
    write_json(scored / "compute.json", form)
    write_report(scored, root / "report.html")
    html = (root / "report.html").read_text()
    assert "Compute · full split" in html and "&lt;script&gt;" in html and "<script>" not in html
    package_result(scored, zip_path, allow_demonstration=True)
    verified = verify_package(zip_path, allow_demonstration=True)
    assert verified.compute == form
    assert verified.result == result
    with zipfile.ZipFile(zip_path) as bundle:
        paths = [name for name in bundle.namelist() if name != "package-manifest.json"]
        assert "compute.json" in paths
    form["inference_compute"]["case_count"] = 1
    write_json(scored / "compute.json", form)
    deterministic_zip(scored, root / "wrong.zip", paths)
    with pytest.raises(ContractError, match="complete test split"):
        verify_package(root / "wrong.zip", allow_demonstration=True)
    # Exercise native rejection before any release download or scientific verification.
    result["evaluation_kind"] = "native_predictions"
    write_json(scored / "result.json", result)
    (scored / "compute.json").unlink()
    paths.remove("compute.json")
    deterministic_zip(scored, root / "missing.zip", paths)
    with pytest.raises(ContractError, match="compute.json is required"):
        verify_package(root / "missing.zip", allow_demonstration=True)
    with pytest.raises(ContractError, match="compute.json is required"):
        package_result(scored, root / "incomplete.zip", allow_demonstration=True)
    assert not (root / "incomplete.zip").exists()
