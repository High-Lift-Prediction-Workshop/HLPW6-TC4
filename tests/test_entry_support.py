"""Exercise entry bindings and checkpoint integrity without activating native scoring."""

import pytest

from hlpw6_aiml.contracts import ContractError, case_set_sha256, official_splits
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.entry import init_entry
from hlpw6_aiml.evaluation import _entry_inputs, evaluate_entry
from hlpw6_aiml.jsonio import read_json, sha256_file, write_json
from hlpw6_aiml.packaging import package_result, verified_entry_support, verify_package


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
@pytest.mark.parametrize("label", sorted(official_splits()))
def test_every_split_binds_its_own_regime(tmp_path, label, scope):
    entry = init_entry(
        tmp_path, split_id=label, scope=scope, submission_id="example",
        method_name="example", contact_email="example@example.invalid",
    )
    pins = {
        "split_id": label,
        "prediction_scope": scope,
        "case_set_sha256": official_splits()[label]["case_set_sha256"],
        "index_sha256": "a" * 64,
        "truth_bundle_manifest_sha256": "b" * 64,
        "recipe_sha256": "c" * 64,
        "disclosure_sha256_by_case": {cid: "d" * 64 for cid in entry["test_case_ids"]},
    }
    identity = f"{label}-{scope}"
    release = {"support_index_sha256_map": {identity: pins}}
    assert verified_entry_support(release, entry, identity) == pins
    with pytest.raises(ContractError):
        verified_entry_support(release, {**entry, "split_id": "other"}, identity)
    with pytest.raises(ContractError):
        verified_entry_support(release, {**entry, "test_case_ids": entry["test_case_ids"][::-1]}, identity)


def test_release_checks_index_bundle_and_regions_before_scoring(tmp_path):
    cid = "geo_LHC006_AoA_4"
    entry = {"test_case_ids": [cid], "split_id": "example", "prediction_scope": "surface_only"}
    recipe = {
        "schema": "hlpw6-explicit-reference-recipe-v1", "label": "test", "p_inf": 2.0,
        "q_inf": 2.0, "u_inf": 2.0, "rho_inf": 1.0,
        "disclosure": {"scientific_approval_claimed": False, "overridden_by": "test"},
    }
    recipe_sha = write_json(tmp_path / "recipe.json", recipe)["sha256"]
    case = {"schema": "hlpw6-native-case-support-v1", "case_id": cid, "surface": {}}
    case_pin = write_json(tmp_path / "cases" / cid / "case.json", case)
    index = {"schema": "hlpw6-native-support-index-v1", "provider": "direct_vtu", "cases": {cid: case_pin}}
    index_sha = write_json(tmp_path / "index.json", index)["sha256"]
    bundle = {"support_identity": "test", "index_sha256": index_sha, "recipe_sha256": recipe_sha}
    truth_sha = write_json(tmp_path / "truth-bundle.json", bundle)["sha256"]
    pins = {**bundle, "provider": "direct_vtu", "truth_bundle_manifest_sha256": truth_sha, "split_id": "example",
            "case_set_sha256": case_set_sha256([cid]), "prediction_scope": "surface_only",
            "disclosure_sha256_by_case": {cid: "d" * 64}}
    release = {"support_index_sha256_map": {"test": pins}}
    with pytest.raises(ContractError, match="regional support"):
        _entry_inputs(entry, tmp_path, release, "test", None)
    write_json(tmp_path / "truth-bundle.json", {})
    with pytest.raises(ContractError, match="truth bundle"):
        _entry_inputs(entry, tmp_path, release, "test", None)
    write_json(tmp_path / "index.json", {**index, "provider": "prepared"})
    with pytest.raises(ContractError, match="release-pinned index"):
        _entry_inputs(entry, tmp_path, release, "test", None)


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_checkpoint_rejects_changed_evidence_and_deterministic_resume(tmp_path, scope):
    demo = tmp_path / "demo"
    create_demo(demo, scope, error=0.01)
    output = demo / "scored"
    args = (demo / "entry", demo / "support", output)
    result = evaluate_entry(*args, demonstration=True)
    assert 0 < result["metric_values"]["overall_score"] < (60 if scope == "surface_only" else 100)
    first, second = demo / "first.zip", demo / "second.zip"
    package_result(output, first, allow_demonstration=True)
    assert evaluate_entry(*args, resume=True, demonstration=True) == result
    package_result(output, second, allow_demonstration=True)
    assert sha256_file(first) == sha256_file(second)
    assert verify_package(second, allow_demonstration=True).result == result
    path = next((output / "working").glob("*/case.json"))
    case = read_json(path)
    case["metric_values"]["c_drag_mae"] += 1
    write_json(path, case)
    with pytest.raises(ContractError, match="checksum differs"):
        evaluate_entry(*args, resume=True, demonstration=True)
    (output / "evaluation.json").unlink()
    with pytest.raises(ContractError, match="without an evaluation binding"):
        evaluate_entry(*args, resume=True, demonstration=True)
