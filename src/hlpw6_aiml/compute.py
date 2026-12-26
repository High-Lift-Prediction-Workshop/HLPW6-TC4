"""Self-reported compute for a complete TC4 result, separate from scientific scoring."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import ContractError
from .jsonio import canonical_json_bytes, read_json, sha256_bytes

SCHEMA = "hlpw6-aiml-compute-v1"
MAX_COMPUTE_BYTES = 128 * 1024
MISSING = "compute.json is required for TC4 submissions. Run hlpw6-aiml init-compute on the scored directory and complete the template."


def _identity(entry: dict) -> dict:
    return {
        "schema": SCHEMA,
        "submission_id": entry["submission_id"],
        "split_id": entry["split_id"],
        "prediction_scope": entry["prediction_scope"],
        "entry_sha256": sha256_bytes(canonical_json_bytes(entry)),
    }


def init_compute(root: Path) -> dict:
    """Create an intentionally incomplete form. Never invent a measurement."""
    result = read_json(root / "result.json")
    entry = result["submission"]
    hardware = {
        "accelerator": {"type": None, "vendor": None, "model": None},
        "devices_per_job": None,
        "max_concurrent_device_count": None,
        "measurement_notes": None,
    }
    stages = []
    if entry["external_pretraining"]:
        stages.append(
            {
                "id": "pretraining",
                "status": "performed_upstream",
                "upstream_reference": None,
            }
        )
    if entry["training_regime"] != "pretrained_zero_shot":
        stages.append(
            {
                "id": "training",
                "status": "performed_by_submitter",
                "compute": {
                    **hardware,
                    "measurement_basis": None,
                    "cost_scope": "final_training",
                    "campaign_wall_time_hours": None,
                    "aggregate_device_hours": None,
                },
            }
        )
    form = {
        **_identity(entry),
        "training": {"stages": stages},
        "inference_compute": {
            **hardware,
            "status": "measured",
            "case_count": len(entry["test_case_ids"]),
            "campaign_wall_time_seconds": None,
            "aggregate_device_time_seconds": None,
            "includes_preprocessing": None,
            "includes_mapping": None,
            "execution": {"precision": None},
            "peak_device_memory_bytes": None,
        },
    }
    path = root / "compute.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(form, stream, indent=2)
        stream.write("\n")
    return {"template": str(path), "next": "Complete compute.json, then run check-compute."}


def _keys(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ContractError(f"{path} must be an object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ContractError(f"{path}: missing={sorted(missing)}, unexpected={sorted(extra)}")


def _choice(value, path, allowed):
    if value not in allowed:
        raise ContractError(f"{path} must be one of {', '.join(allowed)}")


def _text(value, path, limit=1000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ContractError(f"{path} must be non-empty text up to {limit} characters")
    return value.strip()


def _positive(value, path, *, count=False):
    # Bound inputs so aggregate values and per-case rates stay finite and JSON-safe.
    if count:
        if type(value) is not int or not 1 <= value <= 2**53 - 1:
            raise ContractError(f"{path} must be a positive integer")
    elif type(value) not in (int, float) or not 1e-12 <= value <= 1e18:
        raise ContractError(f"{path} must be a positive finite duration")
    return value


_HARDWARE = ("accelerator", "devices_per_job", "max_concurrent_device_count", "measurement_notes")


def _allocation(block, path, wall_key, device_key):
    accelerator = block["accelerator"]
    _keys(accelerator, path + ".accelerator", ("type", "vendor", "model"))
    kind = accelerator["type"]
    _choice(kind, path + ".accelerator.type", ("gpu", "cpu", "tpu", "other", "mixed", "unknown"))
    for key in ("vendor", "model"):
        value = accelerator[key]
        if value is not None:
            _text(value, path + ".accelerator." + key, 160)
            if kind == "unknown" or (kind == "mixed" and key == "model"):
                raise ContractError(f"{path}: use null for {kind} accelerator {key}")
    _text(block["measurement_notes"], path + ".measurement_notes", 2000)
    peak = _positive(
        block["max_concurrent_device_count"], path + ".max_concurrent_device_count", count=True
    )
    per_job = block["devices_per_job"]
    if per_job is not None and _positive(per_job, path + ".devices_per_job", count=True) > peak:
        raise ContractError(f"{path}: devices_per_job exceeds maximum concurrent devices")
    wall = _positive(block[wall_key], path + "." + wall_key)
    total = _positive(block[device_key], path + "." + device_key)
    if total > peak * wall * (1 + 1e-6):
        raise ContractError(f"{path}: {device_key} exceeds wall time × maximum concurrent devices")


def validate_compute(record: dict, entry: dict) -> dict:
    """Check self-reported quantities and their relationship to this exact scored entry."""
    identity = _identity(entry)
    _keys(
        record,
        "compute.json",
        (*identity, "training", "inference_compute"),
        ("total_parameter_count",),
    )
    for field, expected in identity.items():
        if record[field] != expected:
            raise ContractError(f"compute.json {field} differs from the scored entry")
    parameters = record.get("total_parameter_count")
    if parameters is not None and (type(parameters) is not int or not 0 <= parameters < 2**53):
        raise ContractError("total_parameter_count must be a non-negative integer")

    _keys(record["training"], "training", ("stages",))
    stages = record["training"]["stages"]
    if not isinstance(stages, list) or not stages:
        raise ContractError("training.stages must be a non-empty list")
    ids = set()
    performed = 0
    for i, stage in enumerate(stages):
        path = f"training.stages[{i}]"
        _keys(stage, path, ("id", "status"), ("compute", "upstream_reference"))
        name = _text(stage["id"], path + ".id", 100)
        if name in ids:
            raise ContractError("training stage IDs must be unique")
        ids.add(name)
        _choice(stage["status"], path + ".status", ("performed_by_submitter", "performed_upstream"))
        if stage["status"] == "performed_upstream":
            _keys(stage, path, ("id", "status", "upstream_reference"))
            _text(stage["upstream_reference"], path + ".upstream_reference")
            if not entry["external_pretraining"]:
                raise ContractError("from_scratch cannot declare upstream training")
            continue
        performed += 1
        _keys(stage, path, ("id", "status", "compute"))
        cost = stage["compute"]
        path += ".compute"
        _keys(
            cost,
            path,
            (
                *_HARDWARE,
                "measurement_basis",
                "cost_scope",
                "campaign_wall_time_hours",
                "aggregate_device_hours",
            ),
        )
        _choice(cost["measurement_basis"], path + ".measurement_basis", ("measured", "estimated"))
        _choice(
            cost["cost_scope"],
            path + ".cost_scope",
            ("final_training", "hyperparameter_search", "mixed", "other"),
        )
        _allocation(cost, path, "campaign_wall_time_hours", "aggregate_device_hours")
    if not performed and entry["training_regime"] != "pretrained_zero_shot":
        raise ContractError("this training regime requires submitter training compute")

    timing = record["inference_compute"]
    _keys(
        timing,
        "inference_compute",
        (
            *_HARDWARE,
            "status",
            "case_count",
            "campaign_wall_time_seconds",
            "aggregate_device_time_seconds",
            "includes_preprocessing",
            "includes_mapping",
            "execution",
        ),
        ("peak_device_memory_bytes",),
    )
    _choice(timing["status"], "inference_compute.status", ("measured",))
    count = _positive(timing["case_count"], "inference_compute.case_count", count=True)
    if count != len(entry["test_case_ids"]):
        raise ContractError("inference_compute.case_count must cover the complete test split")
    for key in ("includes_preprocessing", "includes_mapping"):
        if type(timing[key]) is not bool:
            raise ContractError(f"inference_compute.{key} must be true or false")
    _keys(timing["execution"], "inference_compute.execution", ("precision",))
    _choice(
        timing["execution"]["precision"],
        "execution.precision",
        ("fp64", "fp32", "tf32", "fp16", "bf16", "mixed", "other", "unknown"),
    )
    memory = timing.get("peak_device_memory_bytes")
    if memory is not None:
        _positive(memory, "peak_device_memory_bytes", count=True)
    _allocation(
        timing, "inference_compute", "campaign_wall_time_seconds", "aggregate_device_time_seconds"
    )
    if len(canonical_json_bytes(record)) > MAX_COMPUTE_BYTES:
        raise ContractError("compute.json is too large")
    return record


def read_compute(root: Path, entry: dict) -> dict:
    path = root / "compute.json"
    if not path.is_file():
        raise ContractError(MISSING)
    if path.stat().st_size > MAX_COMPUTE_BYTES:
        raise ContractError("compute.json exceeds 128 KiB")
    return validate_compute(read_json(path), entry)


def hardware_label(block: dict) -> str:
    device = block["accelerator"]
    identity = " ".join(value or "?" for value in (device["vendor"], device["model"]))
    return f"{device['type'].upper()} · {identity}"


def compute_summary(record: dict) -> dict:
    """Keep training stages distinct. Never infer allocation from peak concurrency."""
    timing = record["inference_compute"]
    count = timing["case_count"]
    wall = timing["campaign_wall_time_seconds"]
    stages = [stage["compute"] for stage in record["training"]["stages"] if "compute" in stage]
    return {
        "inference_hardware": hardware_label(timing),
        "inference_devices_per_job": timing["devices_per_job"],
        "inference_max_devices": timing["max_concurrent_device_count"],
        "inference_precision": timing["execution"]["precision"],
        "inference_wall_seconds": wall,
        "inference_device_seconds": timing["aggregate_device_time_seconds"],
        "includes_preprocessing": timing["includes_preprocessing"],
        "includes_mapping": timing["includes_mapping"],
        "cases_per_second": count / wall,
        "seconds_per_case": wall / count,
        "device_seconds_per_case": timing["aggregate_device_time_seconds"] / count,
        "peak_device_memory_bytes": timing.get("peak_device_memory_bytes"),
        "total_parameter_count": record.get("total_parameter_count"),
        "training_device_hours": sum(s["aggregate_device_hours"] for s in stages)
        if stages
        else None,
        "training_basis": " + ".join(sorted({s["measurement_basis"] for s in stages}))
        or "upstream only",
        "training_hardware": " + ".join(dict.fromkeys(map(hardware_label, stages))),
        "training_scope": " + ".join(sorted({s["cost_scope"] for s in stages})),
    }
