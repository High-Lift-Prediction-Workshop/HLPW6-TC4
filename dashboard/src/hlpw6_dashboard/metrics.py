from __future__ import annotations

from hlpw6_aiml.contracts import (
    EVALUATOR_VERSION,
    contract_root,
    official_splits,
    require_native_release,
    scoring,
)
from hlpw6_aiml.jsonio import read_json
from hlpw6_aiml.regional_report import DEFINITION_ID, VOLUME_NAMES

from .presentation import metric_label

METRICS = []
for item in scoring()["metrics"]:
    key = item["id"]
    group = (
        "Scores"
        if key.endswith("score")
        else "Fields"
        if key.startswith(("surface_", "volume_"))
        else "Profiles"
        if "profile" in key or "cut" in key
        else "Forces"
    )
    METRICS.append(
        {
            "id": key,
            "label": metric_label(key),
            "weighting": item["weighting"],
            "aggregation": item["aggregation"],
            "unit": item["unit"],
            "direction": item["direction"],
            "group": group,
            "decimals": 1 if group == "Scores" else 5 if group == "Forces" else 3,
        }
    )


def _native_import_enabled() -> bool:
    try:
        require_native_release()
    except (OSError, ValueError, RuntimeError):
        return False
    return True


def _regional_reports(regions: dict) -> dict:
    # The v3 profile release packages coordinate regions as aggregate v2.
    return {
        "hlpw6-aiml-regional-aggregate-v1": {
            "label": "Legacy regions (v1, including demos)",
            "description": (
                "The first volume region is a signed-distance band around the airframe, "
                "not the coordinate envelope used for pilot predictions."
            ),
            "surface": regions["surface"]["region_order"],
            "volume": regions["volume"]["region_order"],
        },
        "hlpw6-aiml-regional-aggregate-v2": {
            "label": "Coordinate regions (v2)",
            "description": (
                "These regions use native coordinates, surface bounds and the reference chord. "
                "The tight airframe envelope is the surface bounding box padded by 0.02 chord "
                "on each side, not a wall-distance band. The wake envelope starts at the aft "
                "surface limit and excludes the tight envelope."
            ),
            "definition_id": DEFINITION_ID,
            "surface": regions["surface"]["region_order"],
            "volume": list(VOLUME_NAMES),
        }
    }


def public_configuration() -> dict:
    regions = read_json(contract_root() / "regional-diagnostics.json")
    return {
        "workshop": "HLPW6 AI/ML",
        "dataset": "HiLiftAeroML",
        "evaluator_version": EVALUATOR_VERSION,
        "native_import_enabled": _native_import_enabled(),
        "metrics": METRICS,
        "components": scoring()["overall_score_composite"]["components"],
        "splits": [
            {"id": key, "label": value["split_label"], "case_count": value["case_count"]}
            for key, value in official_splits().items()
        ],
        "regions": regions,
        "regional_reports": _regional_reports(regions),
        "cp_rows": list("ABCDEFGHIJ"),
        "velocity_stations": ["B.2", "B.3", "C.1", "C.2", "C.3"],
    }
