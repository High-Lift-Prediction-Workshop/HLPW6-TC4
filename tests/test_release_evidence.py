"""Synthetic participant evidence checks; no native release or activation needed."""

import io
import zipfile

import pytest

from hlpw6_aiml.contracts import (
    EVALUATOR_VERSION,
    ContractError,
    case_identities,
    case_set_sha256,
    contract_identity,
    scope_domains,
)
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.evaluation import evaluate_entry
from hlpw6_aiml.jsonio import canonical_json_bytes, sha256_bytes
from hlpw6_aiml.packaging import (
    _validate_recipe_disclosure,
    _verified_evaluation,
    _verified_profile_support,
    package_result,
    verified_entry_support,
)

IDS = ["geo_LHC006_AoA_12", "geo_LHC006_AoA_20"]
PROFILE = "f" * 64


def _digest(document):
    return sha256_bytes(canonical_json_bytes(document))


def _blocks(cid):
    return {
        "reference_recipe": {
            "schema": "hlpw6-explicit-reference-recipe-v1",
            "recipe_sha256": "a" * 64,
            "scientific_approval_claimed": False,
        },
        "csv_uRef_override": {
            "reference_csv_sha256": _digest(cid),
            "scientific_approval_claimed": False,
            "relative_differences": {"u_inf": 0.125},
        },
    }


@pytest.fixture
def evidence():
    entry = {"split_id": "custom", "prediction_scope": "surface_only", "test_case_ids": IDS}
    pins = {
        "split_id": "custom",
        "prediction_scope": "surface_only",
        "case_set_sha256": case_set_sha256(IDS),
        "index_sha256": "b" * 64,
        "recipe_sha256": "a" * 64,
        "truth_bundle_manifest_sha256": "c" * 64,
        "disclosure_sha256_by_case": {cid: _digest(_blocks(cid)) for cid in IDS},
    }
    release = {
        "support_index_sha256_map": {"selected": pins},
        "profile_support_manifest_sha256": PROFILE,
    }
    evaluation = {
        "support_identity": "selected",
        "support_index_sha256": "b" * 64,
        "explicit_recipe_sha256": "a" * 64,
        "truth_bundle_manifest_sha256": "c" * 64,
        "declared_scope": "surface_only",
        "entry_sha256": _digest(entry),
        "evaluator_identity": {"version": EVALUATOR_VERSION, "contract_sha256": contract_identity()},
        "profile_support_manifest_sha256": PROFILE,
        "demonstration": False,
        "prediction_manifests": {f"{cid}/surface": _digest(cid) for cid in IDS},
        "environment_identity": {"machine": "synthetic"},
        "precision_policy": "test-f32",
    }
    return release, entry, pins, evaluation


def _verify(evidence, *, omit=None, rebuilt_sha=PROFILE):
    release, entry, _, evaluation = evidence
    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        if omit != "evaluation.json":
            archive.writestr("evaluation.json", canonical_json_bytes(evaluation))
        if omit != "regional-diagnostics.json":
            archive.writestr("regional-diagnostics.json", b"{}")
        return _verified_evaluation(archive, release, entry, rebuilt_sha)


@pytest.mark.parametrize("identity", [None, "", "unknown", []])
def test_support_requires_a_selected_record(evidence, identity):
    release, entry, _, _ = evidence
    with pytest.raises(ContractError):
        verified_entry_support(release, entry, identity)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("split_id", "other"),
        ("prediction_scope", "surface_and_volume"),
        ("case_set_sha256", case_set_sha256(IDS[::-1])),
        ("index_sha256", "0" * 63),
        ("recipe_sha256", "g" * 64),
        ("truth_bundle_manifest_sha256", None),
        ("disclosure_sha256_by_case", {IDS[0]: PROFILE}),
        ("disclosure_sha256_by_case", dict.fromkeys([*IDS, "other"], PROFILE)),
        ("disclosure_sha256_by_case", dict.fromkeys(IDS, "bad")),
    ],
)
def test_bad_release_record(evidence, key, value):
    release, entry, pins, _ = evidence
    pins[key] = value
    with pytest.raises(ContractError):
        verified_entry_support(release, entry, "selected")


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_manifest_coverage_by_scope(evidence, scope):
    _, entry, pins, evaluation = evidence
    entry["prediction_scope"] = pins["prediction_scope"] = evaluation["declared_scope"] = scope
    evaluation["entry_sha256"] = _digest(entry)
    manifests = evaluation["prediction_manifests"] = {
        f"{cid}/{domain}": _digest([cid, domain]) for cid in IDS for domain in scope_domains(scope)
    }
    assert _verify(evidence) == pins
    key, digest = manifests.popitem()
    with pytest.raises(ContractError, match="prediction manifests"):
        _verify(evidence)
    manifests["other/surface"] = digest
    with pytest.raises(ContractError, match="prediction manifests"):
        _verify(evidence)
    manifests.pop("other/surface")
    manifests[key] = "not a digest"
    with pytest.raises(ContractError, match="prediction manifests"):
        _verify(evidence)


@pytest.mark.parametrize("name", ["evaluation.json", "regional-diagnostics.json"])
def test_required_zip_evidence(evidence, name):
    with pytest.raises(ContractError, match=name):
        _verify(evidence, omit=name)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("support_identity", "other"),
        ("support_index_sha256", "d" * 64),
        ("explicit_recipe_sha256", "d" * 64),
        ("truth_bundle_manifest_sha256", "d" * 64),
        ("declared_scope", "surface_and_volume"),
        ("entry_sha256", "d" * 64),
        ("evaluator_identity", {"version": EVALUATOR_VERSION, "contract_sha256": "d" * 64}),
        ("profile_support_manifest_sha256", "d" * 64),
        ("demonstration", 0),
        ("environment_identity", "unknown"),
        ("precision_policy", []),
    ],
)
def test_missing_or_substituted_evaluation_identity(evidence, key, value):
    evaluation = evidence[3]
    evaluation.pop(key)
    with pytest.raises(ContractError):
        _verify(evidence)
    evaluation[key] = value
    with pytest.raises(ContractError):
        _verify(evidence)


def test_substituted_rebuilt_manifest(evidence):
    evidence[3]["profile_support_manifest_sha256"] = "d" * 64
    with pytest.raises(ContractError, match="rebuilt profile manifest"):
        _verify(evidence, rebuilt_sha="d" * 64)


def test_both_disclosures_required_and_pinned_per_case(evidence):
    pins = evidence[2]
    cid = IDS[0]
    blocks = _blocks(cid)
    _validate_recipe_disclosure({"case_id": cid})  # legacy
    _validate_recipe_disclosure({"case_id": cid, **blocks}, pins)
    for bad in ({}, {"reference_recipe": None, "csv_uRef_override": None}, _blocks(IDS[1])):
        with pytest.raises(ContractError, match="disclosure"):
            _validate_recipe_disclosure({"case_id": cid, **bad}, pins)
    for key in blocks:
        with pytest.raises(ContractError, match="disclosure"):
            _validate_recipe_disclosure({"case_id": cid, key: blocks[key]}, pins)
    blocks["csv_uRef_override"]["relative_differences"]["u_inf"] = 0.5
    with pytest.raises(ContractError, match="disclosure"):
        _validate_recipe_disclosure({"case_id": cid, **blocks}, pins)
    blocks["reference_recipe"]["recipe_sha256"] = "d" * 64
    pins["disclosure_sha256_by_case"][cid] = _digest(blocks)
    with pytest.raises(ContractError, match="recipe"):
        _validate_recipe_disclosure({"case_id": cid, **blocks}, pins)


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_rebuilt_case_digest_metadata_and_sources(scope):
    cid = IDS[0]
    metadata = {"surface_cp": {"retained_point_count": 2}, "volume_velocity": {"submitted": False}}
    row = {"sha256": "e" * 64, **metadata}
    case = {
        "case_id": cid,
        **_blocks(cid),
        "profile_sha256": row["sha256"],
        "profile_metadata": metadata,
        "native_surface_sidecars": {
            "compact_support_sha256": "c" * 64,
            "cp_payload_sha256": "a" * 64,
            "dual_area_sha256": case_identities("native")[cid]["surface"]["dual_area"]["payload_sha256"],
        },
    }
    sources = {"reference_csv": _digest(cid), "cp_stencil_payload": "a" * 64}
    if scope == "surface_and_volume":
        sources["velocity_stencil_record"] = "b" * 64
        case["native_volume_sidecars"] = {
            "compact_support_sha256": "c" * 64,
            "velocity_descriptor_sha256": "b" * 64,
        }

    class SyntheticProfiles:
        def case(self, case_id, *, expected_sources):
            assert case_id == cid and expected_sources == sources
            return {}, "c" * 64

    def verify(record):
        return _verified_profile_support(SyntheticProfiles(), record, row, scope, direct=True)

    assert verify(case) == {}
    for key, value in (("profile_sha256", PROFILE), ("profile_metadata", {})):
        with pytest.raises(ContractError, match="digest or metadata"):
            verify({**case, key: value})
    for domain in scope_domains(scope):
        key = f"native_{domain}_sidecars"
        with pytest.raises(ContractError, match="rebuilt profile digest"):
            verify({**case, key: {**case[key], "compact_support_sha256": PROFILE}})


def test_demonstration_omits_local_evaluation_binding(tmp_path):
    demo = tmp_path / "demo"
    create_demo(demo, "surface_only")
    output = demo / "output"
    evaluate_entry(demo / "entry", demo / "support", output, demonstration=True)
    assert (output / "evaluation.json").is_file()
    package = tmp_path / "demo.zip"
    package_result(output, package, allow_demonstration=True)
    with zipfile.ZipFile(package) as archive:
        assert "evaluation.json" not in archive.namelist()
