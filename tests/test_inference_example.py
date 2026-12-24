"""Exercise the checkout example with small synthetic native ID sets."""

import hashlib
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.entry import init_entry
from hlpw6_aiml.jsonio import read_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    module = import_module("examples.export_inference")
    entry = init_entry(
        tmp_path,
        split_id="single_aoa_22",
        scope="surface_and_volume",
        submission_id="inference",
        method_name="Inference example",
        contact_email="team@example.org",
    )
    case = entry["test_case_ids"][0]
    omitted = np.array([1, 3], dtype="<i8")
    pins = {
        "surface": {"native_point_count": 2, "expected_count": 2},
        "volume": {
            "native_point_count": 5,
            "expected_count": 3,
            "excluded_raw_ids_sha256": hashlib.sha256(omitted.tobytes()).hexdigest(),
        },
    }
    monkeypatch.setattr(module.exporter, "case_identities", lambda kind: {case: pins})
    return module, case


def check_arrays(manifest, **expected):
    doc = read_json(manifest)
    assert doc["basis"] == "hiliftaeroml_nondimensional"
    for key, values in expected.items():
        chunks = [
            np.load(manifest.parent / chunk[key]["path"], allow_pickle=False)
            for chunk in doc["chunks"]
        ]
        dtype = np.int64 if key == "raw_point_ids" else np.float32
        np.testing.assert_array_equal(np.concatenate(chunks), np.array(values, dtype), strict=True)


def test_dimensional_surface_npz_cli(example, tmp_path, monkeypatch, capsys):
    module, case = example
    files = []
    for i, p in enumerate([98.0, 104.0]):
        path = tmp_path / f"surface-{i:06d}.npz"
        np.savez(
            path,
            raw_point_ids=np.array([i], dtype=np.int64),
            pressure=np.array([p]),
            wall_shear=np.array([[i, -2.0, 4.0]]),
        )
        files.append(str(path))
    argv = [
        "examples/export_inference.py",
        "--entry", str(tmp_path),
        "--case-id", case,
        "--domain", "surface",
        "--p-inf", "100",
        "--q-inf", "4",
        *files,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    manifest = tmp_path / "cases" / case / "surface" / "manifest.json"
    assert capsys.readouterr().out.strip() == str(manifest)
    check_arrays(
        manifest,
        raw_point_ids=[0, 1],
        pressure=[-0.5, 1.0],
        wall_shear=[[0, -0.5, 1], [0.25, -0.5, 1]],
    )


def volume_batch(ids):
    return {
        "raw_point_ids": np.array(ids, dtype=np.int64),
        "pressure": np.full(len(ids), 100.0),
        "velocity": np.tile([5.0, -10.0, 20.0], (len(ids), 1)),
    }


@pytest.mark.parametrize("dimensional", [False, True])
def test_volume_iterator_preserves_raw_ids_and_zero_cp(example, tmp_path, dimensional):
    module, case = example
    refs = {"p_inf": 100.0, "q_inf": 4.0, "u_inf": 10.0} if dimensional else {}
    batches = (volume_batch(ids) for ids in ([0, 2], [4]))
    manifest = module.export_inference(tmp_path, case, "volume", batches, **refs)
    check_arrays(
        manifest,
        raw_point_ids=[0, 2, 4],
        pressure=[0.0 if dimensional else 100.0] * 3,
        velocity=[[0.5, -1, 2] if dimensional else [5, -10, 20]] * 3,
    )


@pytest.mark.parametrize(
    ("refs", "missing"),
    [
        ({"q_inf": 4}, "p_inf"),
        ({"p_inf": 100, "q_inf": 0}, "q_inf"),
        ({"p_inf": 100, "q_inf": 4}, "u_inf"),
        ({"p_inf": 100, "q_inf": 4, "u_inf": np.inf}, "u_inf"),
    ],
)
def test_invalid_reference_values(example, tmp_path, refs, missing):
    module, case = example
    with pytest.raises(ContractError, match=missing):
        module.export_inference(tmp_path, case, "volume", [volume_batch([0, 2, 4])], **refs)


@pytest.mark.parametrize(
    "last",
    [
        volume_batch([1, 2]),  # Same count, but renumbered.
        volume_batch([0, 4]),  # Repeats the previous batch's ID.
        volume_batch([2]),  # Incomplete coverage.
        volume_batch([2, 4]) | {"raw_point_ids": np.array([2, 4], dtype=np.int32)},
        volume_batch([2, 4]) | {"pressure": np.array([1.0, np.nan])},
        volume_batch([2, 4]) | {"velocity": np.ones(2)},
        volume_batch([2, 4]) | {"extra": np.ones(2)},
    ],
)
def test_bad_later_batch_leaves_no_domain(example, tmp_path, last):
    module, case = example
    with pytest.raises(ContractError):
        module.export_inference(tmp_path, case, "volume", [volume_batch([0]), last])
    assert not (tmp_path / "cases" / case / "volume").exists()
