"""The participant binding authenticates inputs; it cannot authorize scoring."""

import pytest

from hlpw6_aiml.contracts import ContractError, contract_root, official_splits
from hlpw6_aiml.jsonio import read_json, write_json
from hlpw6_aiml.support_pin import DISTRIBUTION_SHA256, PROFILE_SHA256, open_profiles


def test_profile_binding_matches_all_official_splits():
    binding = read_json(contract_root() / "fluidsbench-profile-binding.json")
    sets = {tuple(s["case_ids"]) for s in official_splits().values()}
    assert binding["release_id"] == "hlpw6-compact-profiles-v3"
    assert binding["manifest_sha256"] == PROFILE_SHA256
    assert binding["distribution_sha256"] == DISTRIBUTION_SHA256
    assert binding["case_set_count"] == len(sets) == 8
    assert binding["case_count"] == len({case for cases in sets for case in cases}) == 1355


@pytest.mark.parametrize("release", ["hiliftaeroml-compact-profile-support-v2-rebuilt-candidate", "hlpw6-compact-profiles-v3"])
def test_release_label_cannot_replace_pinned_manifest(tmp_path, release):
    write_json(tmp_path / "manifest.json", {"release_id": release})
    with pytest.raises(ContractError, match="incorrect participant profile manifest"):
        open_profiles(tmp_path)
