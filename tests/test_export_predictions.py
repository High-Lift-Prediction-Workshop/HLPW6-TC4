"""Small model batches only. No reference data or workshop activation."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.entry import init_entry
from hlpw6_aiml.jsonio import read_json, sha256_file

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_predictions.py"


@pytest.fixture
def example(tmp_path):
    spec = spec_from_file_location("export_predictions", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = init_entry(
        tmp_path,
        split_id="single_aoa_22",
        scope="surface_and_volume",
        submission_id="example",
        method_name="example",
        contact_email="example@example.invalid",
    )
    cid = entry["test_case_ids"][0]
    omitted = np.array([0, 2, 4, 5, 8], dtype="<i8")
    pin = {
        "surface": {"native_point_count": 4, "expected_count": 4},
        "volume": {
            "native_point_count": 9,
            "expected_count": 4,
            "excluded_raw_ids_sha256": hashlib.sha256(omitted.tobytes()).hexdigest(),
        },
    }
    module.case_identities = lambda kind: {cid: pin}
    return module, cid


def batch(ids, vector="wall_shear"):
    return {
        "raw_point_ids": np.array(ids, dtype=np.int64),
        "pressure": np.arange(len(ids), dtype=np.float32),
        vector: np.ones((len(ids), 3), dtype=np.float32),
    }


@pytest.mark.parametrize(
    ("domain", "vector", "ids"),
    [("surface", "wall_shear", [0, 1, 2, 3]), ("volume", "velocity", [1, 3, 6, 7])],
)
def test_npz_batches(tmp_path, example, domain, vector, ids):
    module, cid = example
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    batches = [batch(ids[:2], vector), batch(ids[2:], vector)]
    for path, arrays in zip(paths, batches, strict=True):
        np.savez(path, **arrays)
    manifest = module.export_predictions(tmp_path, cid, domain, module.npz_chunks(paths))
    assert manifest == tmp_path / "cases" / cid / domain / "manifest.json"
    for chunk, expected in zip(read_json(manifest)["chunks"], batches, strict=True):
        assert chunk.keys() == expected.keys()
        for key, value in expected.items():
            path = manifest.parent / chunk[key]["path"]
            assert sha256_file(path) == chunk[key]["sha256"]
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), value, strict=True)
    with pytest.raises(FileExistsError):
        module.export_predictions(tmp_path, cid, domain, batches)


@pytest.mark.parametrize(
    "bad",
    [
        {"pressure": np.ones(2)},
        {"wall_shear": np.ones((2, 3))},
        {"pressure": np.array([0.0, np.inf], dtype=np.float32)},
        {"raw_point_ids": np.array([2, 3], dtype=np.int32)},
        {"raw_point_ids": np.array([1, 3], dtype=np.int64)},
        {"region_ids": np.zeros(2)},
    ],
)
def test_reject_invalid_later_batch_without_finalizing(tmp_path, example, bad):
    module, cid = example
    with pytest.raises(ContractError):
        module.export_predictions(tmp_path, cid, "surface", [batch([0, 1]), batch([2, 3]) | bad])
    assert not (tmp_path / "cases" / cid / "surface").exists()


def test_reject_renumbered_volume_even_when_count_matches(tmp_path, example):
    module, cid = example
    with pytest.raises(ContractError, match="coverage"):
        module.export_predictions(tmp_path, cid, "volume", [batch(range(4), "velocity")])
