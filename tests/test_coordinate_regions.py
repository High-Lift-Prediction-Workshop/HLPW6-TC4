"""Synthetic CRM-HL box boundaries and mask-free native scoring regressions."""

import math

import numpy as np
import pytest
from test_native_source import case_manifest, descriptor, write_vtu

from hlpw6_aiml import evaluation
from hlpw6_aiml.contracts import ContractError, scope_domains
from hlpw6_aiml.coordinate_regions import DEFINITION_ID, BodyFrame, classify
from hlpw6_aiml.demo import create_demo, save_array
from hlpw6_aiml.jsonio import read_json, write_json
from hlpw6_aiml.native_manifest import reference_from_pinned_bytes
from hlpw6_aiml.packaging import result_document
from hlpw6_aiml.regional_report import validate_regional_report


def test_frame_and_surface_precedence_are_chunk_invariant():
    # Synthetic bounds in inches with a nonzero midpoint and a 100-inch chord.
    points = np.array([
        [100, 0, 0], [1100, 400, 200], [400, 95, 0], [525, 150, 30],
        [625, 50, 27.5], [625, 175, 27.5], [625, 175, 97.5], [785, 175, 60],
        [600, 205, 60], [600, 150, 37.5],
    ], dtype=np.float32)

    class Guard:
        def __len__(self):
            return len(points)

        def __getitem__(self, selection):
            assert isinstance(selection, slice) and len(points[selection]) <= size
            return points[selection]

    for size in (1, 3, len(points)):
        frame = BodyFrame.from_surface(Guard(), 100, chunk_size=size)
        assert frame.center_in == (600, 200, 100)
        assert frame.lower_in == (100, 0, 0)
        assert frame.upper_in == (1100, 400, 200)
        codes = np.concatenate([
            classify("surface", points[i : i + size], frame) for i in range(0, len(points), size)
        ])
        assert codes.dtype == np.uint8
        np.testing.assert_array_equal(codes, [3, 3, 0, 0, 1, 2, 3, 3, 2, 1])


def test_volume_faces_precedence_and_centerline_wake_beyond_long_body():
    # Body reaches +5 chords; the old center-referenced wake would be swallowed.
    frame = BodyFrame((100, 0, 0), (1100, 400, 200), 100)
    points = np.array([
        [98, -2, -2], [97, 0, 0], [1100, 200, 100], [1101, 200, 100],
        [1102, 200, 100], [1449, 200, 100], [1450, 200, 100],
        [1099, 200, 202], [1100, 200, 202], [1100, 200, -50], [1100, 200, 250],
        [1200, 475, 100], [1200, -75, 100], [600, 402, 100],
        [100, 200, -300], [600, 200, 500], [600, 700, 100], [600, -300, 100],
    ])
    expected = [0, 3, 0, 0, 1, 1, 3, 2, 1, 1, 3, 3, 3, 2, 2, 3, 3, 3]
    for size in (1, 4, len(points)):
        codes = np.concatenate([
            classify("volume", points[i : i + size], frame) for i in range(0, len(points), size)
        ])
        np.testing.assert_array_equal(codes, expected)
        assert codes.dtype == np.uint8
        assert np.bincount(codes, minlength=4).sum() == len(points)


@pytest.mark.parametrize("chord", [0, -1, np.nan, np.inf])
def test_invalid_frame_and_coordinates(chord):
    with pytest.raises(ContractError, match="chord"):
        BodyFrame.from_surface(np.eye(3), chord, chunk_size=1)
    with pytest.raises(ContractError, match="surface points"):
        BodyFrame.from_surface(np.empty((0, 3)), 100, chunk_size=1)
    frame = BodyFrame.from_surface(np.eye(3), 100, chunk_size=1)
    for invalid in (np.zeros((3, 2)), [[1, 2, np.nan]], [[1, np.inf, 2]]):
        with pytest.raises(ContractError, match="coordinates"):
            classify("volume", invalid, frame)
    with pytest.raises(ContractError, match="domain"):
        classify("other", np.eye(3), frame)


def test_selector_requires_direct_unambiguous_support():
    assert DEFINITION_ID == "hiliftaeroml-coordinate-regions-v2"
    support = {"surface": {"region_ids": {}}}
    assert not evaluation._coordinate_regions(support, "surface", direct=False)
    support["regional_definition_id"] = DEFINITION_ID
    with pytest.raises(ContractError, match="without regional masks"):
        evaluation._coordinate_regions(support, "surface", direct=True)
    support["surface"] = {}
    with pytest.raises(ContractError, match="direct VTU"):
        evaluation._coordinate_regions(support, "surface", direct=False)
    for value in (None, "unknown"):
        support["regional_definition_id"] = value
        with pytest.raises(ContractError, match="definition ID"):
            evaluation._coordinate_regions(support, "surface", direct=True)


def _native_demo(root, case_id, doc, scope):
    # Same fields as the demo, with known surface bounds and excluded volume gaps.
    sources = {}
    for domain in scope_domains(scope):
        source = doc[domain]
        vector = "wall_shear" if domain == "surface" else "velocity"
        pressure, vectors = (
            np.load(root / source[key]["path"]).astype(np.float32) for key in ("pressure", vector)
        )
        if domain == "surface":
            points = np.array([
                [0, 0, 0], [2, 1.5, 0.25], [3, 1, 0.5], [3, 2.5, 0.5], [4, 4, 2], [2, 1.25, 0.3125],
            ], dtype=np.float32)
            source["points"] = save_array(root, "native-points.npy", points)
            weights = np.array([0, 2, 3, 4, 5, 6], dtype=np.float32)
            source["weights"] = save_array(root, "native-weights.npy", weights)
            fields = {
                "PROJ(AVG(P))": 8 + 2 * pressure,
                **{f"AVG(TAU_WALL({i}))": 2 * vectors[:, i] for i in range(3)},
            }
            excluded = None
        else:
            # Predictions are in reverse order, with valid raw IDs 0, 2, ..., 22.
            # Excluded rows must not enter even the coordinate finiteness check.
            points = np.full((24, 3), np.nan, dtype=np.float32)
            points[::2] = [[2, 2, 1], [5, 2, 1], [0, 2, 3], [8, 2, 1]] * 3
            fields = {"avg(P)": np.zeros(24, dtype=np.float32), "avg(u)": np.full_like(points, np.nan)}
            fields["avg(P)"][::2] = 8 + 2 * pressure
            fields["avg(u)"][::2] = 10 * vectors
            excluded = tuple(range(1, 24, 2))
        path = write_vtu(root / f"{domain}.vtu", fields, points=points)
        sources[domain] = descriptor(path, excluded), len(points)
    native = case_manifest(root, case_id, sources)
    doc["reference"] = reference_from_pinned_bytes(
        case_id, native.normalization.read_bytes(), native.reference_csv.read_bytes()
    )
    return native


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_native_coordinates_without_masks_preserve_scores(tmp_path, monkeypatch, scope):
    demo = tmp_path / "demo"
    create_demo(demo, scope, error=0.01)
    entry = read_json(demo / "entry/entry.json")
    support = demo / "support"
    index = read_json(support / "index.json")
    legacy, coordinate = [], []
    for cid in entry["test_case_ids"]:
        root = support / "cases" / cid
        doc = read_json(root / "case.json")
        native = _native_demo(root, cid, doc, scope)

        def score(label, chunk_size):
            monkeypatch.setattr(evaluation, "CHUNK_SIZE", chunk_size)
            index["cases"][cid] = write_json(root / "case.json", doc)
            write_json(support / "index.json", index)
            return evaluation.evaluate_case(
                demo / "entry", support, cid, scope, tmp_path / label / cid,
                native_input=native, demonstration=True,
            )

        old = score("legacy", 5)
        assert "regional_definition_id" not in old
        for domain in scope_domains(scope):
            (root / doc[domain].pop("region_ids")["path"]).unlink()
        doc["regional_definition_id"] = DEFINITION_ID
        new = score("coordinate", 5)
        assert new["regional_definition_id"] == DEFINITION_ID
        assert set(new["regional_statistics"]) == set(new["field_statistics"])
        for key in ("metric_values", "field_statistics", "coverage", "profile_sha256", "forces"):
            assert old[key] == new[key]
        small = score("small", 2)
        for field, rows in new["regional_statistics"].items():
            assert len(rows) == 4
            if field.startswith("surface_"):
                assert [row["entity_count"] for row in rows] == [2, 1, 1, 2]
                assert [row["weight"] for row in rows] == [8, 3, 4, 5]
            else:
                assert [row["entity_count"] for row in rows] == [3] * 4
            primary = new["field_statistics"][field]["primary"]
            for key in primary.keys() - {"component_count"}:
                assert math.fsum(row[key] for row in rows) == pytest.approx(primary[key])
            for row, other in zip(rows, small["regional_statistics"][field], strict=True):
                assert row == pytest.approx(other)
        legacy.append(old)
        coordinate.append(new)
    report = evaluation.aggregate_regions(coordinate, scope)
    assert report["definition_id"] == DEFINITION_ID
    assert report["weight"] == 0.0
    validate_regional_report(report, coordinate, scope)
    old_result = result_document(entry, legacy, evaluation_kind="demonstration")
    new_result = result_document(entry, coordinate, evaluation_kind="demonstration")
    for key in ("metric_values", "component_scores", "scoring"):
        assert old_result[key] == new_result[key]


def test_crm_hl_surface_envelopes_are_independent_of_tail_height():
    # Envelope extremes from the ten wing Cp stations, plus installation
    # and fuselage probes. The wing probes must not enter the engine box.
    probes = np.array([
        [1060, 183, 109.35], [1207, 382, 148.61], [1277, 474, 166.76],
        [1351, 574, 181.75], [1867, 1140, 269.44], [970, 385, 18], [1359, 0, 190],
    ])
    for tail in (728.462, 850):
        frame = BodyFrame((92.5, 0, 17.68), (2625.934, 1159.932, tail), 275.8)
        np.testing.assert_array_equal(classify("surface", probes, frame), [1, 1, 1, 2, 2, 0, 3])
