"""Participant failure paths using only the two-case synthetic demonstration."""

import zipfile

import numpy as np
import pytest

from hlpw6_aiml.archive import deterministic_zip
from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.evaluation import _domain, evaluate_entry
from hlpw6_aiml.jsonio import read_json, sha256_file, write_json
from hlpw6_aiml.packaging import package_result, verify_package


@pytest.fixture
def demo(tmp_path):
    root = tmp_path / "demo"
    create_demo(root, "surface_and_volume", error=0.01)
    return root


def _cases(root):
    return read_json(root / "entry/entry.json")["test_case_ids"]


def _evaluate(root, *, resume=False):
    return evaluate_entry(
        root / "entry", root / "support", root / "output", demonstration=True, resume=resume
    )


def _replace_array(root, descriptor, values):
    # Keep the descriptor honest so the test reaches validation of the actual data.
    path = root / descriptor["path"]
    np.save(path, values, allow_pickle=False)
    descriptor.update(sha256=sha256_file(path), shape=list(values.shape), dtype=str(values.dtype))


def _reject_first_case(root, message):
    with pytest.raises(ContractError, match=message):
        _evaluate(root)
    output = root / "output"
    assert not (output / "result.json").exists()
    assert not (output / "metrics/cases.json").exists()
    assert not list((output / "working").iterdir())


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("one-missing", "volume prediction is incomplete: 11/12 points"),
        ("cross-chunk-duplicate", "duplicate raw point ID"),
        ("excluded-in-range", "unknown, excluded, or duplicate raw point ID"),
    ],
)
def test_volume_point_coverage_across_chunks(demo, fault, message):
    root = demo / "entry/cases" / _cases(demo)[0] / "volume"
    manifest = read_json(root / "manifest.json")
    first, last = manifest["chunks"]
    if fault == "one-missing":
        # All fields still agree on the row count, and both chunks remain nonempty.
        for descriptor in last.values():
            values = np.load(root / descriptor["path"], allow_pickle=False)
            _replace_array(root, descriptor, values[:-1])
    else:
        descriptor = last["raw_point_ids"]
        ids = np.load(root / descriptor["path"], allow_pickle=False)
        if fault == "cross-chunk-duplicate":
            ids[-1] = np.load(root / first["raw_point_ids"]["path"], allow_pickle=False)[0]
        else:
            ids[-1] = 1  # Only even raw IDs belong to the synthetic volume.
        assert len(np.unique(ids)) == len(ids)
        _replace_array(root, descriptor, ids)
    write_json(root / "manifest.json", manifest)
    _reject_first_case(demo, message)


@pytest.mark.parametrize(("domain", "field"), [("surface", "wall_shear"), ("volume", "velocity")])
def test_nan_in_last_vector_component(demo, domain, field):
    root = demo / "entry/cases" / _cases(demo)[0] / domain
    manifest = read_json(root / "manifest.json")
    descriptor = manifest["chunks"][-1][field]
    values = np.load(root / descriptor["path"], allow_pickle=False)
    values[-1, -1] = np.nan
    _replace_array(root, descriptor, values)
    write_json(root / "manifest.json", manifest)
    _reject_first_case(demo, "native prediction contains non-finite values")


@pytest.fixture
def domain_inputs(demo, tmp_path):
    case_id = _cases(demo)[0]
    support_root = demo / "support/cases" / case_id
    return (
        read_json(support_root / "case.json"),
        support_root,
        demo / "entry/cases" / case_id,
        tmp_path,
    )


@pytest.mark.parametrize(
    ("field", "reshape", "message"),
    [
        ("raw_point_ids", lambda a: a[:, None], "raw IDs must be a non-empty int64 vector"),
        ("pressure", lambda a: a[:, None], "prediction chunk field shape differs"),
        ("pressure", lambda a: a[:-1], "prediction chunk field shape differs"),
        ("velocity", lambda a: a[:, :2], "prediction chunk field shape differs"),
        ("velocity", lambda a: a.T, "prediction chunk field shape differs"),
        ("velocity", lambda a: a[:, :, None], "native arrays must be numeric vectors or matrices"),
    ],
    ids=["id-column", "pressure-column", "short-pressure", "two-vector", "transpose", "rank-3"],
)
def test_domain_rejects_invalid_prediction_dimensions(domain_inputs, field, reshape, message):
    support, root, predictions, scratch = domain_inputs
    volume = predictions / "volume"
    manifest = read_json(volume / "manifest.json")
    descriptor = manifest["chunks"][-1][field]
    values = np.load(volume / descriptor["path"], allow_pickle=False)
    _replace_array(volume, descriptor, reshape(values))
    write_json(volume / "manifest.json", manifest)
    with pytest.raises(ContractError, match=message):
        _domain(support, root, volume, "volume", scratch, expected_count=None)


@pytest.mark.parametrize(
    ("domain", "field", "corrupt", "message"),
    [
        ("surface", "raw_point_ids", lambda a: a + 1, "preserve all native IDs"),
        ("volume", "raw_point_ids", lambda a: a[::-1], "strictly increasing"),
        ("volume", "raw_point_ids", lambda a: a.astype(np.int32), "IDs must be an int64 vector"),
        ("volume", "velocity", lambda a: a[:, :2], "truth field has an incorrect shape"),
        ("surface", "pressure", lambda a: a * np.nan, "non-negative weights must be finite"),
        ("surface", "weights", lambda a: a[:-1], "one weight per native point"),
        ("surface", "weights", lambda a: a.astype(np.float64), "published float32 sidecar"),
        ("surface", "weights", lambda a: -a, "fields and non-negative weights must be finite"),
        ("volume", "region_ids", lambda a: a[:, None], "regional native support must be a uint8"),
        ("volume", "region_ids", lambda a: a + 1, "unknown region"),
    ],
)
def test_domain_rejects_corrupt_support(domain_inputs, domain, field, corrupt, message):
    support, root, predictions, scratch = domain_inputs
    descriptor = support[domain][field]
    values = np.load(root / descriptor["path"], allow_pickle=False)
    _replace_array(root, descriptor, corrupt(values))
    with pytest.raises(ContractError, match=message):
        _domain(support, root, predictions / domain, domain, scratch, expected_count=None)


def test_domain_checks_expected_point_count(domain_inputs):
    support, root, predictions, scratch = domain_inputs
    count = support["volume"]["raw_point_ids"]["shape"][0]
    with pytest.raises(ContractError, match="support point count differs from the pinned case"):
        _domain(support, root, predictions / "volume", "volume", scratch, expected_count=count + 1)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("split_id", "test_case_ids must match the exact ordered official split"),
        ("test_case_ids", "test_case_ids contains duplicate cases"),
        ("train_case_ids", "train, validation, and test cases must not overlap"),
        ("validation_case_ids", "train, validation, and test cases must not overlap"),
    ],
)
def test_invalid_split_rejected_before_evaluation(demo, field, message):
    path = demo / "entry/entry.json"
    entry = read_json(path)
    if field == "split_id":
        entry[field] = "full"
    else:
        entry[field].append(entry["test_case_ids"][0])
    write_json(path, entry)
    with pytest.raises(ContractError, match=message):
        _evaluate(demo)
    assert not (demo / "output").exists()


def test_case_support_must_match_index(demo):
    path = demo / "support/cases" / _cases(demo)[0] / "case.json"
    case = read_json(path)
    case["reference"]["q_inf"] *= 2
    write_json(path, case)
    _reject_first_case(demo, "case support differs from its release index")


def _snapshot(directory):
    return {
        path.relative_to(directory): (sha256_file(path), path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("scope", "domain", "field"),
    [("surface_only", "surface", "wall_shear"), ("surface_and_volume", "volume", "velocity")],
)
def test_resume_preserves_healthy_cases_after_support_repair(tmp_path, scope, domain, field):
    demo = tmp_path / "demo"
    create_demo(demo, scope, error=0.01)
    first, second = _cases(demo)
    output = demo / "output"
    working = output / "working"
    support = demo / "support/cases" / second
    case = read_json(support / "case.json")
    path = support / case[domain][field]["path"]
    original = path.read_bytes()
    path.write_bytes(original[:-1])
    with pytest.raises(ContractError, match=rf"array checksum differs: {field}\.npy"):
        _evaluate(demo)
    assert list(working.iterdir()) == [working / first]
    assert not (output / "result.json").exists()
    healthy = _snapshot(working / first)
    assert {p.name for p in healthy} == {"case.json", "checkpoint.json", "profiles.npz"}

    path.write_bytes(original)
    result = _evaluate(demo, resume=True)
    assert _snapshot(working / first) == healthy
    assert (working / second / "checkpoint.json").is_file()
    assert result["status"] == "complete"
    assert result["split"]["test_case_ids"] == [first, second]

    # A fully healthy resume can refresh exported files but must not rewrite checkpoints.
    checkpoints = _snapshot(working)
    hashes = {p: digest for p, (digest, _) in _snapshot(output).items()}
    assert _evaluate(demo, resume=True) == result
    assert _snapshot(working) == checkpoints
    assert {p: digest for p, (digest, _) in _snapshot(output).items()} == hashes


@pytest.mark.parametrize(
    ("member", "message"),
    [
        ("metrics/cases.json", "case evidence must cover the exact ordered test split"),
        ("profiles/index.json", "profile coverage differs from the exact ordered test split"),
    ],
)
def test_reordered_zip_evidence_rejected_even_with_fresh_manifest(demo, member, message):
    _evaluate(demo)
    output = demo / "output"
    original = demo / "valid.zip"
    package_result(output, original, allow_demonstration=True)
    with zipfile.ZipFile(original) as archive:
        paths = [name for name in archive.namelist() if name != "package-manifest.json"]
    evidence = read_json(output / member)
    evidence["cases"].reverse()
    write_json(output / member, evidence)
    tampered = demo / "reordered.zip"
    deterministic_zip(output, tampered, paths)
    with pytest.raises(ContractError, match=message):
        verify_package(tampered, allow_demonstration=True)


def test_zip_rejects_unlisted_member(demo):
    _evaluate(demo)
    package = demo / "extra.zip"
    package_result(demo / "output", package, allow_demonstration=True)
    with zipfile.ZipFile(package, "a") as archive:
        archive.writestr("extra.json", b"{}")
    with pytest.raises(ContractError, match="manifest does not name exactly every package member"):
        verify_package(package, allow_demonstration=True)
