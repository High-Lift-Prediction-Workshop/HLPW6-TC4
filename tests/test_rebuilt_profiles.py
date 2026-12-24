from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hlpw6_aiml import rebuilt_profiles
from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.jsonio import read_json, sha256_file, write_json
from hlpw6_aiml.profiles import encode_profiles, score_profile_payload, validate_profile_payload
from hlpw6_aiml.reference.compact_profiles import compact_case_metadata


def descriptor(root: Path, file: Path) -> dict:
    return {
        "file": file.relative_to(root).as_posix(),
        "byte_size": file.stat().st_size,
        "sha256": sha256_file(file),
    }


def test_rebuilt_profile_binding_and_rescoring(tmp_path, monkeypatch):
    demo = tmp_path / "demo"
    create_demo(demo, "surface_and_volume")
    case_id = read_json(demo / "entry/entry.json")["test_case_ids"][0]
    old_case = demo / "support/cases" / case_id
    old_profile = old_case / read_json(old_case / "case.json")["profiles"]["path"]
    with np.load(old_profile, allow_pickle=False) as data:
        arrays = dict(data)
    root = tmp_path / "support"
    profile = root / "artifacts" / case_id / "compact-profile-support.npz"
    profile.parent.mkdir(parents=True)
    profile.write_bytes(old_profile.read_bytes())
    record = root / "cases" / f"{case_id}.json"
    write_json(
        record,
        {
            "case_id": case_id,
            "support": descriptor(root, profile),
            "source_artifact_sha256": {"cp_stencil_payload": "1" * 64, "reference_csv": "2" * 64},
            **compact_case_metadata(arrays),
        },
    )
    index = root / "index.json"
    write_json(
        index,
        {
            "case_ids": [case_id],
            "case_sets": [{"case_ids": [case_id]}],
            "case_records": {case_id: descriptor(root, record)},
        },
    )
    manifest = root / "manifest.json"
    write_json(
        manifest,
        {
            "release_id": "synthetic-test",
            "source_profile_truth_manifest_sha256": "0" * 64,
            "case_count": 1,
            "case_set_count": 1,
            "index": descriptor(root, index),
        },
    )
    write_json(
        tmp_path / "fluidsbench-profile-binding.json",
        {
            "release_id": "synthetic-test",
            "profile_truth_manifest_sha256": "0" * 64,
            "case_count": 1,
            "case_set_count": 1,
            "manifest_sha256": sha256_file(manifest),
        },
    )
    monkeypatch.setattr(rebuilt_profiles, "contract_root", lambda: tmp_path)
    monkeypatch.setattr(
        rebuilt_profiles, "official_splits", lambda: {"test": {"case_ids": [case_id]}}
    )

    release = rebuilt_profiles.RebuiltProfiles(root)
    support, _ = release.case(case_id)
    verified, _ = release.case(case_id, expected_sources={"cp_stencil_payload": "1" * 64})
    np.testing.assert_array_equal(support["cp_truth"], verified["cp_truth"])
    for key in ("cp_stencil_payload", "reference_csv"):
        with pytest.raises(ContractError, match="compact profile source artifact pins differ"):
            release.case(case_id, expected_sources={key: "f" * 64})
    for scope in ("surface_only", "surface_and_volume"):
        speed = support["velocity_truth_speed_over_uinf"] if scope == "surface_and_volume" else None
        payload, metadata, scores = encode_profiles(support["cp_truth"], speed, support, scope)
        predictions = validate_profile_payload(payload, metadata, scope)
        assert score_profile_payload(predictions, metadata, support, scope) == pytest.approx(scores)
        metadata["surface_cp"]["prediction_order_sha256"] = "1" * 64
        with pytest.raises(ContractError, match="surface profile identity"):
            score_profile_payload(predictions, metadata, support, scope)
    profile.write_bytes(b"modified")
    with pytest.raises(ContractError, match="modified rebuilt profile artifact"):
        release.case(case_id)
