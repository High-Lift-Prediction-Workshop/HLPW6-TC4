"""Check release integrity and the public participant defaults without downloading CFD."""

import subprocess
import sys
from pathlib import Path

import pytest

from hlpw6_aiml import cli
from hlpw6_aiml.contracts import (
    SCOPES,
    ContractError,
    contract_root,
    official_splits,
    require_native_release,
)
from hlpw6_aiml.coordinate_regions import DEFINITION_ID
from hlpw6_aiml.entry import init_entry
from hlpw6_aiml.jsonio import canonical_json_bytes, sha256_bytes
from hlpw6_aiml.packaging import verified_entry_support
from hlpw6_aiml.support_pin import PROFILE_SHA256, SUPPORT_SHA256


def test_fetch_support_defaults_to_hlpw6(tmp_path, monkeypatch):
    init_entry(
        tmp_path, split_id="single_aoa_22", scope="surface_only", submission_id="pilot",
        method_name="Pilot test", contact_email="team@example.org",
    )
    sources = []

    def capture(entry, destination, *, source, dry_run, **kwargs):
        assert dry_run
        sources.append(source)
        return {}

    monkeypatch.setattr(cli, "fetch_support", capture)
    args = ["fetch-support", str(tmp_path), str(tmp_path / "support"), "--dry-run"]
    assert cli.main(args) == 0
    assert cli.main([*args, "--source", "local-copy"]) == 0
    assert sources == [
        "https://github.com/High-Lift-Prediction-Workshop/HLPW6-TC4/releases/download/"
        "hiliftaeroml-compact-profiles-v3",
        "local-copy",
    ]


def test_native_gate_rejects_missing_and_candidate_records(tmp_path):
    # Exercise an isolated copy of the actual reader, without changing the installed contract.
    source = Path(cli.__file__).parent
    package = tmp_path / "hlpw6_aiml"
    package.mkdir()
    for name in ("__init__.py", "contracts.py", "jsonio.py"):
        (package / name).write_bytes((source / name).read_bytes())
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from hlpw6_aiml.contracts import ContractError, require_native_release
try:
    require_native_release()
except ContractError as exc:
    assert sys.argv[2] in str(exc)
else:
    raise AssertionError('unexpected native evaluation')
"""
    args = [sys.executable, "-I", "-B", "-c", code, str(tmp_path)]
    subprocess.run([*args, "not activated"], check=True)
    contract = package / "contract"
    contract.mkdir()
    (contract / "native-support-release.json").write_bytes(canonical_json_bytes({
        "schema": "hlpw6-native-support-release-v1", "status": "candidate",
        "profile_support_manifest_sha256": PROFILE_SHA256,
    }))
    subprocess.run([*args, "not passed"], check=True)


def test_pilot_views_match_published_distribution():
    if not (contract_root() / "native-support-release.json").is_file():
        with pytest.raises(ContractError, match="not activated"):
            require_native_release()
        return
    release = require_native_release()
    assert release["regional_definition_id"] == DEFINITION_ID
    assert release["profile_support_manifest_sha256"] == PROFILE_SHA256
    assert sha256_bytes(canonical_json_bytes({**release, "status": "candidate"})) == SUPPORT_SHA256
    splits = official_splits()
    assert len(splits) == 14
    assert set(release["support_index_sha256_map"]) == {
        f"{split}--{scope}" for split in splits for scope in SCOPES
    }
    for split, spec in splits.items():
        for scope in SCOPES:
            entry = {"split_id": split, "test_case_ids": spec["case_ids"], "prediction_scope": scope}
            pins = verified_entry_support(release, entry, f"{split}--{scope}")
            assert pins["provider"] == "direct_vtu"
