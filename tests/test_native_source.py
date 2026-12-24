import hashlib
import json
import struct
from dataclasses import replace

import numpy as np
import pytest

from hlpw6_aiml import evaluation, native_source
from hlpw6_aiml.contracts import ContractError, scope_domains
from hlpw6_aiml.demo import create_demo, save_array
from hlpw6_aiml.jsonio import read_json, sha256_bytes, sha256_file, write_json
from hlpw6_aiml.native_manifest import (
    NORMALIZATION_SCHEMA,
    SCHEMA,
    NativeCaseInput,
    reference_from_pinned_bytes,
)
from hlpw6_aiml.native_source import NativePointIDs, NativeVTUFields, NativeVTUSource
from hlpw6_aiml.native_topology import NativeSurfaceTopology, SurfaceTopologyPin
from hlpw6_aiml.predictions import PredictionWriter
from hlpw6_aiml.reference.native_vtu_memmap import NativeVTUPointReader

REF = {"p_inf": 8.0, "q_inf": 2.0, "u_inf": 10.0}


def write_vtu(
    path,
    fields,
    *,
    block_counts=True,
    byte_order="LittleEndian",
    count_error=0,
    points=None,
    cells=None,
    xml_mutation=lambda x: x,
    count_error_name="avg(P)",
):
    count = len(next(iter(fields.values())))
    blocks = bytearray()

    def array(name, values):
        dtype = {"f4": "Float32", "f8": "Float64", "i8": "Int64", "u1": "UInt8", "i1": "Int8"}[
            values.dtype.str[-2:]
        ]
        shape = values.shape[1] if values.ndim == 2 else 1
        elem = (
            f'<DataArray Name="{name}" type="{dtype}" NumberOfComponents="{shape}" '
            f'format="appended" offset="{len(blocks)}"/>'
        )
        raw = values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()
        blocks.extend(
            struct.pack(
                "<Q", len(raw) + 8 * block_counts + (count_error if name == count_error_name else 0)
            )
        )
        blocks.extend(raw)
        return elem

    coords = array("Points", np.zeros((count, 3), dtype=np.float32) if points is None else points)
    data = "".join(array(name, values) for name, values in fields.items())
    cell_xml = (
        ""
        if cells is None
        else "<Cells>" + "".join(array(name, a) for name, a in cells.items()) + "</Cells>"
    )
    n_cells = 0 if cells is None else len(cells["offsets"])
    preamble = (
        f'<VTKFile type="UnstructuredGrid" byte_order="{byte_order}" header_type="UInt64">'
        f'<UnstructuredGrid><Piece NumberOfPoints="{count}" NumberOfCells="{n_cells}">'
        f"<Points>{coords}</Points><PointData>{data}</PointData>{cell_xml}</Piece></UnstructuredGrid>"
        '<AppendedData encoding="raw">\n_'
    )
    path.write_bytes(xml_mutation(preamble).encode() + blocks + b"\n</AppendedData></VTKFile>\n")
    return path


def descriptor(path, excluded=None):
    return NativeVTUSource(path, sha256_file(path), excluded)


def volume_data():
    # A nonzero raw pressure equal to p_inf is valid, even if normalized to zero.
    pressure = np.array([-0.0, 8, 0, 0, 14, 7, 0], dtype=np.float32)
    velocity = np.arange(len(pressure) * 3, dtype=np.float32).reshape(-1, 3)
    velocity[[0, 2, 3, 6]] = np.nan  # Only excluded rows are ignored.
    return {"avg(P)": pressure, "avg(u)": velocity}


@pytest.mark.parametrize("block_counts", [True, False])
def test_volume_reads_bounded_raw_selection_and_vector_normalization(
    tmp_path, monkeypatch, block_counts
):
    data = volume_data()
    path = write_vtu(tmp_path / "volume.vtu", data, block_counts=block_counts)
    limit = 2
    reads = []
    original = native_source.NativeVTUPointReader.point_data_memmap

    class GuardedMap:
        def __init__(self, actual):
            assert isinstance(actual, np.memmap) and actual.mode == "r"
            self.actual = actual
            self.ndim = actual.ndim
            self.shape = actual.shape

        def __getitem__(self, selection):
            n = (
                len(range(*selection.indices(self.shape[0])))
                if isinstance(selection, slice)
                else selection.size
            )
            assert n <= limit
            reads.append(n)
            return self.actual[selection]

        def __array__(self, *args, **kwargs):
            pytest.fail("raw field materialized")

    monkeypatch.setattr(
        native_source.NativeVTUPointReader,
        "point_data_memmap",
        lambda reader, name: GuardedMap(original(reader, name)),
    )
    source = descriptor(path, (0, 2, 3, 6))
    fields = NativeVTUFields(source, "volume", REF, max_read_points=limit)
    ids = np.array([1, 4, 5], dtype=np.int64)
    np.testing.assert_array_equal(fields.ids[:], ids)
    queries = np.array([-4, -1, 0, 1, 2, 3, 4, 5, 6, 7, 99])
    np.testing.assert_array_equal(fields.ids.searchsorted(queries), np.searchsorted(ids, queries))
    pressure = fields.truths["pressure"][:]
    assert pressure.dtype == np.float32
    np.testing.assert_array_equal(pressure, [0, 3, -0.5])
    repeats = np.array([[2, 0, 2], [1, 2, 1]])
    np.testing.assert_array_equal(
        fields.truths["velocity"][repeats], data["avg(u)"][ids[repeats]] / REF["u_inf"]
    )
    assert reads.count(limit) >= 5
    assert sha256_file(path) == source.content_sha256


@pytest.mark.parametrize(
    "excluded", [(0, 2, 6), (0, 1, 2, 3, 6), (0, 2, 2, 3, 6), (0, 2, 3, 7), None]
)
def test_volume_rejects_missing_extra_duplicate_or_out_of_bounds_authority(tmp_path, excluded):
    path = write_vtu(tmp_path / "volume.vtu", volume_data())
    with pytest.raises(ContractError, match="exclusion|excluded IDs"):
        NativeVTUFields(descriptor(path, excluded), "volume", REF, max_read_points=2)


@pytest.mark.parametrize("problem", ["digest", "Float64", "endianness", "span", "nonfinite"])
def test_rejects_invalid_vtu_before_using_values(tmp_path, problem):
    data = volume_data()
    if problem == "Float64":
        data["avg(P)"] = data["avg(P)"].astype(np.float64)
    if problem == "nonfinite":
        data["avg(u)"][4, 2] = np.inf
    path = write_vtu(
        tmp_path / "volume.vtu",
        data,
        byte_order="BigEndian" if problem == "endianness" else "LittleEndian",
        count_error=4 if problem == "span" else 0,
    )
    source = descriptor(path, (0, 2, 3, 6))
    if problem == "digest":
        source = replace(source, content_sha256="0" * 64)
    with pytest.raises(ContractError, match="SHA-256|float32|byte_order|Byte-count|non-finite"):
        native = NativeVTUFields(source, "volume", REF, max_read_points=2)
        native.truths["velocity"][:]


def test_sparse_id_mapping_when_every_cut_is_a_boundary():
    for count in range(1, 10):
        for pattern in range((1 << count) - 1):
            excluded = np.array([i for i in range(count) if pattern & (1 << i)], dtype=np.int64)
            expected = np.setdiff1d(np.arange(count), excluded)
            ids = NativePointIDs(count, excluded)
            queries = np.arange(-2, count + 3)
            np.testing.assert_array_equal(ids[:], expected)
            np.testing.assert_array_equal(
                ids.searchsorted(queries), np.searchsorted(expected, queries)
            )


def case_manifest(folder, case, sources):
    normalization = folder / "normalization.json"
    write_json(
        normalization,
        {
            "schema": NORMALIZATION_SCHEMA,
            "p_inf": 8,
            "rho_inf": 0.04,
            "maximum_qinf_qref_relative_difference": 0.001,
        },
    )
    reference = folder / "reference.csv"
    alpha = case.rsplit("_", 1)[-1]
    reference.write_text(
        f'alphaRef,uRef,qRef,areaRef,chordRef,forcesCoR\n{alpha},10,2,1,1,"(0, 0, 0)"\n'
    )
    manifest = folder / "case-pin.json"
    pins = {}
    exclusions = None
    for domain, (source, count) in sources.items():
        pin = dict(
            domain=domain,
            size_bytes=source.path.stat().st_size,
            content_sha256=source.content_sha256,
            native_point_count=count,
        )
        if domain == "volume":
            raw_ids = np.array(source.excluded_raw_ids, dtype="<i8")
            exclusions = folder / "exclusions.json"
            write_json(
                exclusions,
                dict(
                    case_id=case,
                    raw_point_count=count,
                    zero_fill_point_count=len(raw_ids),
                    zero_fill_raw_point_ids=raw_ids.tolist(),
                    zero_fill_raw_ids_sha256=sha256_bytes(raw_ids.tobytes()),
                ),
            )
            pin["exclusions_sha256"] = sha256_file(exclusions)
        pins[domain] = pin
    write_json(
        manifest,
        dict(
            schema=SCHEMA,
            case_id=case,
            normalization_sha256=sha256_file(normalization),
            reference_csv_sha256=sha256_file(reference),
            domains=pins,
        ),
    )
    return NativeCaseInput(
        manifest,
        sha256_file(manifest),
        normalization,
        reference,
        {domain: source.path for domain, (source, _) in sources.items()},
        exclusions,
    )


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_case_seam_matches_prepared_with_prediction_writer(tmp_path, monkeypatch, scope):
    monkeypatch.setattr(evaluation, "CHUNK_SIZE", 2)
    root = tmp_path / "demo"
    create_demo(root, scope)
    entry = root / "entry"
    support = root / "support"
    case = read_json(entry / "entry.json")["test_case_ids"][1]
    case_root = support / "cases" / case
    doc_path = case_root / "case.json"
    doc = read_json(doc_path)
    # Keep a zero area in the surface support; its raw ID still participates in coverage.
    weights = np.load(case_root / doc["surface"]["weights"]["path"])
    weights[0] = 0
    doc["surface"]["weights"] = save_array(case_root, "direct-test-weights.npy", weights)
    # Choose power-of-two dimensional scales for exact synthetic parity.
    sources = {}
    for domain in scope_domains(scope):
        prepared = doc[domain]
        vector = "wall_shear" if domain == "surface" else "velocity"
        ids, pressure, vectors = (
            np.load(case_root / prepared[key]["path"]).astype(dtype)
            for key, dtype in (
                ("raw_point_ids", np.int64),
                ("pressure", np.float32),
                (vector, np.float32),
            )
        )
        # The real prepared fixture stores native normalized truth as float32.
        prepared["pressure"] = save_array(case_root, f"{domain}/checkpoint-pressure.npy", pressure)
        prepared[vector] = save_array(case_root, f"{domain}/checkpoint-{vector}.npy", vectors)
        if domain == "surface":
            raw = {
                "PROJ(AVG(P))": pressure * REF["q_inf"] + REF["p_inf"],
                **{f"AVG(TAU_WALL({i}))": vectors[:, i] * REF["q_inf"] for i in range(3)},
            }
            excluded = None
        else:
            count = int(ids[-1]) + 2
            raw = {
                "avg(P)": np.zeros(count, dtype=np.float32),
                "avg(u)": np.full((count, 3), np.nan, dtype=np.float32),
            }
            raw["avg(P)"][ids] = pressure * REF["q_inf"] + REF["p_inf"]
            raw["avg(u)"][ids] = vectors * REF["u_inf"]
            excluded = tuple(map(int, np.setdiff1d(np.arange(count), ids)))
        sources[domain] = (
            descriptor(write_vtu(tmp_path / f"{domain}.vtu", raw), excluded),
            len(next(iter(raw.values()))),
        )
        writer = PredictionWriter(entry / "cases" / case / f"{domain}-writer", domain)
        order = np.arange(len(ids))[::-1]
        for part in np.array_split(order, 2):
            writer.write_chunk(
                ids[part],
                pressure=pressure[part] * np.float32(1.01),
                **{vector: vectors[part] * np.float32(1.01)},
            )
        writer.finish()
        # Replace only the disposable demo prediction directory with writer output.
        prediction_root = entry / "cases" / case / domain
        prediction_root.rename(prediction_root.with_name(domain + "-demo-original"))
        writer.root.rename(prediction_root)
    binding = case_manifest(tmp_path, case, sources)
    doc["reference"] = reference_from_pinned_bytes(
        case, binding.normalization.read_bytes(), binding.reference_csv.read_bytes()
    )
    index_path = support / "index.json"
    index = read_json(index_path)
    write_json(doc_path, doc)
    index["cases"][case]["sha256"] = sha256_file(doc_path)
    write_json(index_path, index)
    prepared = evaluation.evaluate_case(
        entry, support, case, scope, tmp_path / "prepared", demonstration=True
    )
    # Remove prepared truth/IDs to prove the direct branch cannot fall back.
    for domain in scope_domains(scope):
        for field in (
            "raw_point_ids",
            "pressure",
            "wall_shear" if domain == "surface" else "velocity",
        ):
            (case_root / doc[domain][field]["path"]).unlink()
    direct = evaluation.evaluate_case(
        entry, support, case, scope, tmp_path / "direct", demonstration=True, native_input=binding
    )
    assert direct == prepared
    assert (tmp_path / "direct/profiles.npz").read_bytes() == (
        tmp_path / "prepared/profiles.npz"
    ).read_bytes()
    if scope == "surface_and_volume":
        invalid = entry / "cases" / case / "volume"
        invalid.rename(invalid.with_name("volume-valid"))
        writer = PredictionWriter(invalid, "volume")
        writer.write_chunk(np.array([1]), pressure=np.ones(1), velocity=np.ones((1, 3)))
        writer.finish()
        with pytest.raises(ContractError, match="unknown, excluded, or duplicate"):
            evaluation.evaluate_case(
                entry,
                support,
                case,
                scope,
                tmp_path / "invalid",
                demonstration=True,
                native_input=binding,
            )
        assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("manifest_digest", "case manifest differs from its pinned SHA-256"),
        ("case", "case identity differs"),
        ("domains", "scope domains"),
        ("local_paths", "local native member paths"),
        ("member_domain", "domain identity differs"),
        ("size", "member size"),
        ("member_bytes", "content differs from its pinned member SHA-256"),
        ("raw_count", "raw point count differs from its pin"),
        ("normalization", "normalization recipe differs from its pinned SHA-256"),
        ("normalization_schema", "unknown normalization recipe"),
        ("reference_csv", "reference CSV differs from its pinned SHA-256"),
        ("reference_aoa", "CSV AoA differs from case"),
        ("prepared_reference", "prepared reference differs"),
        ("missing_exclusions", "volume scope requires a local exclusion record"),
        ("exclusions_bytes", "exclusion record differs from its pinned SHA-256"),
        ("exclusions_case", "exclusion record case or raw count differs"),
        ("exclusions_id_hash", "exclusion raw IDs differ from their SHA-256"),
        ("exclusions_mask", "raw float32 zero-pressure IDs differ"),
    ],
)
def test_case_manifest_rejects_mismatches(tmp_path, mutation, message):
    root = tmp_path / "demo"
    scope = "surface_and_volume"
    create_demo(root, scope)
    support = root / "support"
    entry = root / "entry"
    case = read_json(entry / "entry.json")["test_case_ids"][1]
    case_path = support / "cases" / case / "case.json"
    doc = read_json(case_path)
    fields = {"PROJ(AVG(P))": np.ones(6, dtype=np.float32)}
    fields.update({f"AVG(TAU_WALL({i}))": np.ones(6, dtype=np.float32) for i in range(3)})
    boundary = write_vtu(tmp_path / "boundary.vtu", fields)
    volume = write_vtu(tmp_path / "volume.vtu", volume_data())
    native = case_manifest(
        tmp_path,
        case,
        {"surface": (descriptor(boundary), 6), "volume": (descriptor(volume, (0, 2, 3, 6)), 7)},
    )
    doc["reference"] = reference_from_pinned_bytes(
        case, native.normalization.read_bytes(), native.reference_csv.read_bytes()
    )
    pin = read_json(native.manifest)
    row = read_json(native.volume_exclusions)
    if mutation == "manifest_digest":
        native = replace(native, manifest_sha256="0" * 64)
    elif mutation == "case":
        pin["case_id"] = "geo_LHC001_AoA_10"
    elif mutation == "domains":
        del pin["domains"]["volume"]
    elif mutation == "local_paths":
        native = replace(native, members={"surface": boundary})
    elif mutation == "member_domain":
        pin["domains"]["surface"]["domain"] = "volume"
    elif mutation == "size":
        pin["domains"]["surface"]["size_bytes"] += 1
    elif mutation == "member_bytes":
        # Same byte length, different VTU bytes.
        boundary.write_bytes(boundary.read_bytes().replace(b"VTKFile", b"VTKfile"))
    elif mutation == "raw_count":
        pin["domains"]["surface"]["native_point_count"] += 1
    elif mutation == "normalization":
        native.normalization.write_bytes(native.normalization.read_bytes() + b"\n")
    elif mutation == "normalization_schema":
        config = read_json(native.normalization)
        config["schema"] = "other-recipe"
        write_json(native.normalization, config)
        pin["normalization_sha256"] = sha256_file(native.normalization)
    elif mutation == "reference_csv":
        native.reference_csv.write_bytes(native.reference_csv.read_bytes() + b"\n")
    elif mutation == "reference_aoa":
        native.reference_csv.write_bytes(
            native.reference_csv.read_bytes().replace(b"\n10,", b"\n12,")
        )
        pin["reference_csv_sha256"] = sha256_file(native.reference_csv)
    elif mutation == "prepared_reference":
        doc["reference"]["q_ref"] += 0.1
    elif mutation == "missing_exclusions":
        native = replace(native, volume_exclusions=None)
    elif mutation == "exclusions_bytes":
        native.volume_exclusions.write_bytes(native.volume_exclusions.read_bytes() + b"\n")
    elif mutation in {"exclusions_case", "exclusions_id_hash", "exclusions_mask"}:
        if mutation == "exclusions_case":
            row["case_id"] = "geo_LHC001_AoA_10"
        elif mutation == "exclusions_id_hash":
            row["zero_fill_raw_ids_sha256"] = "0" * 64
        else:
            ids = np.array([0, 1, 3, 6], dtype="<i8")
            row["zero_fill_raw_point_ids"] = ids.tolist()
            row["zero_fill_raw_ids_sha256"] = sha256_bytes(ids.tobytes())
        write_json(native.volume_exclusions, row)
        pin["domains"]["volume"]["exclusions_sha256"] = sha256_file(native.volume_exclusions)
    write_json(native.manifest, pin)
    if mutation != "manifest_digest":
        native = replace(native, manifest_sha256=sha256_file(native.manifest))
    write_json(case_path, doc)
    index = read_json(support / "index.json")
    index["cases"][case]["sha256"] = sha256_file(case_path)
    write_json(support / "index.json", index)
    with pytest.raises(ContractError, match=message):
        evaluation.evaluate_case(
            entry,
            support,
            case,
            scope,
            tmp_path / "rejected",
            demonstration=True,
            native_input=native,
        )
    assert not (tmp_path / "rejected").exists()
    # The existing prepared route consumes none of these native pins.
    assert (
        evaluation.evaluate_case(
            entry, support, case, scope, tmp_path / "prepared", demonstration=True
        )["case_id"]
        == case
    )


def test_exclusion_pin_must_agree_with_tc4_case_contract(tmp_path):
    from hlpw6_aiml.native_manifest import bind_native_case

    case = "geo_LHC003_AoA_10"
    path = write_vtu(tmp_path / "volume.vtu", volume_data())
    source = case_manifest(tmp_path, case, {"volume": (descriptor(path, (0, 2, 3, 6)), 7)})
    derived = reference_from_pinned_bytes(
        case, source.normalization.read_bytes(), source.reference_csv.read_bytes()
    )
    tc4 = {
        "volume": {
            "native_point_count": 7,
            "expected_count": 3,
            "excluded_raw_ids_sha256": "0" * 64,
        }
    }
    with pytest.raises(ContractError, match="exclusions differ from the TC4 case contract"):
        bind_native_case(source, case, ("volume",), derived, tc4_case=tc4)


def topology_arrays():
    points = np.array(
        [[0, 0, 0], [1, 0, 1], [2, 1, 0], [1, 2, 1], [0, 1, 0], [0, 0, 3]], dtype="<f4"
    )
    return points, dict(
        connectivity=np.array([3, 2, 0, 4, 1, 0, 3, 5], dtype="<i8"),
        offsets=np.array([5, 8], dtype="<i8"),
        types=np.array([7, 5], dtype="i1"),
    )


def cp_descriptor(case, points, cells):
    # Independent one-shot reference from the bundled handoff algorithm.
    arrays = dict(
        points=points,
        connectivity=cells["connectivity"],
        offsets=np.array([0, *cells["offsets"]], dtype="<i8"),
        cell_types=cells["types"].view("u1"),
    )
    digest = hashlib.sha256(b"hiliftaeroml-native-boundary-geometry-v1\0")
    for name, value in arrays.items():
        digest.update(name.encode() + b"\0" + value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(value.tobytes())
    return dict(
        case_id=case,
        algorithm_id="native-fan-exact-plane-cp-stencil-v2",
        schema_version=2,
        status="complete",
        source=dict(
            geometry_sha256=digest.hexdigest(),
            coordinate_dtype="<f4",
            connectivity_dtype="<i8",
            offset_dtype="<i8",
            cell_type_dtype="|u1",
            topology=dict(
                n_points=len(points),
                n_cells=len(cells["offsets"]),
                n_connectivity_values=len(cells["connectivity"]),
                n_fan_triangles=len(cells["connectivity"]) - 2 * len(cells["offsets"]),
            ),
        ),
    )


@pytest.mark.parametrize("block_counts", [True, False])
def test_native_topology_hash_and_bounded_ordered_fans(tmp_path, block_counts):
    case = "geo_LHC006_AoA_4"
    points, cells = topology_arrays()
    descriptor = cp_descriptor(case, points, cells)
    vertex = write_vtu(
        tmp_path / "surface.vtu",
        {"scalar": points[:, 0]},
        points=points,
        cells=cells,
        block_counts=block_counts,
    )
    before = sha256_file(vertex)
    pin = SurfaceTopologyPin.from_cp_descriptor(descriptor, case)
    expected = np.array([[3, 2, 0], [3, 0, 4], [3, 4, 1], [0, 3, 5]])
    for limit in (1, 2, 20):
        surface = NativeSurfaceTopology(NativeVTUPointReader(vertex), pin, max_read_rows=limit)
        assert surface.geometry_sha256 == descriptor["source"]["geometry_sha256"]
        assert all(
            array.mode == "r"
            for array in (surface._points, surface._connectivity, surface._ends, surface._types)
        )
        batches = list(surface.triangle_batches(max_cells=20, max_fan_triangles=limit))
        assert all(len(batch) <= limit for batch in batches)
        np.testing.assert_array_equal(np.concatenate(batches), expected)
        np.testing.assert_array_equal(
            np.concatenate([surface.triangle_points(b) for b in batches]), points[expected]
        )
    assert sha256_file(vertex) == before


def test_topology_hash_reads_and_coordinate_gathers_are_bounded(tmp_path):
    case = "geo_LHC006_AoA_4"
    points, cells = topology_arrays()
    path = write_vtu(tmp_path / "surface.vtu", {"scalar": points[:, 0]}, points=points, cells=cells)
    pin = SurfaceTopologyPin.from_cp_descriptor(cp_descriptor(case, points, cells), case)
    surface = NativeSurfaceTopology(NativeVTUPointReader(path), pin, max_read_rows=2)

    class TracedMap:
        def __init__(self, array):
            self.array = array
            self.dtype, self.shape = array.dtype, array.shape
            self.requests = []

        def __getitem__(self, key):
            size = len(range(*key.indices(len(self.array)))) if isinstance(key, slice) else key.size
            assert 0 < size <= 2
            self.requests.append(size)
            return self.array[key]

    maps = [
        TracedMap(getattr(surface, name))
        for name in ("_points", "_connectivity", "_ends", "_types")
    ]
    surface._points, surface._connectivity, surface._ends, surface._types = maps
    assert surface._verify() == pin.geometry_sha256
    assert sum(maps[0].requests) == pin.point_count
    assert sum(maps[1].requests) == pin.connectivity_count
    assert sum(maps[2].requests) == pin.cell_count
    assert sum(maps[3].requests) == 2 * pin.cell_count  # Validate, then hash in original order.
    triangles = np.array([[3, 2, 0], [3, 0, 4]])
    maps[0].requests.clear()
    np.testing.assert_array_equal(surface.triangle_points(triangles), points[triangles])
    assert maps[0].requests == [2, 2, 2]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("count", "point or cell counts"),
        ("wrong_type", "Cells/connectivity layout"),
        ("duplicate", "exactly connectivity"),
        ("overlap", "overlapping native appended spans"),
        ("outside", "span outside AppendedData"),
        ("header", "header byte count differs"),
        ("upper_id", "invalid point ID"),
        ("negative_id", "invalid point ID"),
        ("nonmonotone", "offsets must be bounded"),
        ("arity", "offsets must be bounded"),
        ("terminal", "terminal offset"),
        ("cell_type", "unsupported native surface VTK cell type"),
        ("triangle_arity", "VTK cell type differs from its arity"),
        ("quad_arity", "VTK cell type differs from its arity"),
        ("nonfinite", "non-finite coordinates"),
        ("digest", "geometry differs from pinned Cp SHA-256"),
    ],
)
def test_native_topology_rejects_invalid_layout(tmp_path, problem, message):
    import re

    case = "geo_LHC006_AoA_4"
    points, cells = topology_arrays()
    pin = SurfaceTopologyPin.from_cp_descriptor(cp_descriptor(case, points, cells), case)
    if problem == "upper_id":
        cells["connectivity"][-1] = len(points)
    elif problem == "negative_id":
        cells["connectivity"][0] = -1
    elif problem == "nonmonotone":
        cells["offsets"][1] = 4
    elif problem == "arity":
        cells["offsets"][0] = 2
    elif problem == "terminal":
        cells["offsets"][:] = [4, 7]
    elif problem == "cell_type":
        cells["types"][1] = 10
    elif problem == "triangle_arity":
        cells["types"][0] = 5
    elif problem == "quad_arity":
        cells["types"][0] = 9
    elif problem == "nonfinite":
        points[5, 2] = np.nan
    elif problem == "digest":
        points[1, 0] += 0.5

    def mutate(text):
        if problem == "count":
            return text.replace('NumberOfCells="2"', 'NumberOfCells="3"')
        if problem == "wrong_type":
            return text.replace(
                'Name="connectivity" type="Int64"', 'Name="connectivity" type="Float64"'
            )
        if problem == "duplicate":
            return text.replace('Name="types"', 'Name="offsets"')
        if problem in ("overlap", "outside"):
            return re.sub(
                r'(Name="connectivity"[^>]+offset=")\d+',
                rf"\g<1>{0 if problem == 'overlap' else 999999999}",
                text,
            )
        return text

    path = write_vtu(
        tmp_path / "surface.vtu",
        {"scalar": points[:, 0]},
        points=points,
        cells=cells,
        xml_mutation=mutate,
        count_error_name="offsets",
        count_error=int(problem == "header"),
    )
    with pytest.raises(ContractError, match=message):
        NativeSurfaceTopology(NativeVTUPointReader(path), pin, max_read_rows=1)


@pytest.mark.parametrize("case_pin", [None, "correct", "tampered_descriptor", "wrong_geometry"])
def test_case_loads_use_native_topology_and_keep_prepared_fallback(tmp_path, monkeypatch, case_pin):
    monkeypatch.setattr(evaluation, "CHUNK_SIZE", 2)
    root = tmp_path / "demo"
    scope = "surface_only"
    create_demo(root, scope)
    support, entry = root / "support", root / "entry"
    case = read_json(entry / "entry.json")["test_case_ids"][1]
    case_root = support / "cases" / case
    document = read_json(case_root / "case.json")
    surface = document["surface"]
    points, cells = topology_arrays()
    raw = {}
    for name in ("pressure", "wall_shear"):
        arr = np.load(case_root / surface[name]["path"]).astype(np.float32)
        surface[name] = save_array(case_root, f"parity-{name}.npy", arr)
        if name == "pressure":
            raw["PROJ(AVG(P))"] = arr * 2 + 8
        else:
            raw.update({f"AVG(TAU_WALL({i}))": arr[:, i] * 2 for i in range(3)})
    vtu = write_vtu(tmp_path / "surface.vtu", raw, points=points, cells=cells)
    native = case_manifest(tmp_path, case, {"surface": (descriptor(vtu), len(points))})
    document["reference"] = reference_from_pinned_bytes(
        case, native.normalization.read_bytes(), native.reference_csv.read_bytes()
    )
    for name, arr in dict(
        points=points,
        connectivity=cells["connectivity"],
        offsets=np.array([0, *cells["offsets"]], dtype="<i8"),
    ).items():
        surface[name] = save_array(case_root, f"parity-{name}.npy", arr)
    geometry_digest = None
    if case_pin is not None:
        cp = tmp_path / "cp.json"
        record = cp_descriptor(case, points, cells)
        geometry_digest = record["source"]["geometry_sha256"]
        if case_pin == "wrong_geometry":
            record["source"]["geometry_sha256"] = "a" * 64
        write_json(cp, record)
        pin = read_json(native.manifest)
        pin["domains"]["surface"]["cp_descriptor_sha256"] = sha256_file(cp)
        write_json(native.manifest, pin)
        native = replace(
            native, manifest_sha256=sha256_file(native.manifest), surface_cp_descriptor=cp
        )
        if case_pin == "tampered_descriptor":
            cp.write_bytes(cp.read_bytes() + b"\n")
    write_json(case_root / "case.json", document)
    index = read_json(support / "index.json")
    index["cases"][case]["sha256"] = sha256_file(case_root / "case.json")
    write_json(support / "index.json", index)
    prepared = evaluation.evaluate_case(
        entry, support, case, scope, tmp_path / "prepared", demonstration=True
    )
    if case_pin == "correct":
        for name in ("points", "connectivity", "offsets"):
            (case_root / surface[name]["path"]).unlink()
    kwargs = dict(demonstration=True, native_input=native)
    output = tmp_path / "native"
    if case_pin in ("tampered_descriptor", "wrong_geometry"):
        msg = (
            "Cp descriptor differs from its pinned"
            if case_pin == "tampered_descriptor"
            else "geometry differs from pinned Cp SHA-256"
        )
        with pytest.raises(ContractError, match=msg):
            evaluation.evaluate_case(entry, support, case, scope, output, **kwargs)
        assert not output.exists()
    else:
        result = evaluation.evaluate_case(entry, support, case, scope, output, **kwargs)
        assert "native_surface_geometry_sha256" not in prepared
        assert result.get("native_surface_geometry_sha256") == geometry_digest
        assert result["coverage"] == prepared["coverage"]
        assert result["profile_sha256"] == prepared["profile_sha256"]
        for domain in ("prediction", "truth"):
            assert result["forces"][domain] == pytest.approx(
                prepared["forces"][domain], rel=1e-12, abs=1e-12
            )


@pytest.fixture
def published_surface_case(tmp_path, monkeypatch):
    from shutil import copyfile

    monkeypatch.setattr(evaluation, "CHUNK_SIZE", 2)
    root = tmp_path / "demo"
    create_demo(root, "surface_only")
    entry, support = root / "entry", root / "support"
    case = read_json(entry / "entry.json")["test_case_ids"][1]
    case_root = support / "cases" / case
    doc = read_json(case_root / "case.json")
    doc["surface"].pop("region_ids")
    points, cells = topology_arrays()
    raw = {}
    for name in ("pressure", "wall_shear"):
        arr = np.load(case_root / doc["surface"][name]["path"]).astype(np.float32)
        doc["surface"][name] = save_array(case_root, f"normalized-{name}.npy", arr)
        if name == "pressure":
            raw["PROJ(AVG(P))"] = arr * 2 + 8
        else:
            raw.update({f"AVG(TAU_WALL({i}))": arr[:, i] * 2 for i in range(3)})
    member = write_vtu(tmp_path / "boundary.vtu", raw, points=points, cells=cells)
    native = case_manifest(tmp_path, case, {"surface": (descriptor(member), len(points))})
    doc["reference"] = reference_from_pinned_bytes(
        case, native.normalization.read_bytes(), native.reference_csv.read_bytes()
    )
    dual = np.array([0.0, 0.25, 0.125, 0.25, 0.125, 0.25], dtype="<f4")
    for name, value in dict(
        points=points,
        connectivity=cells["connectivity"],
        offsets=np.r_[0, cells["offsets"]],
        weights=dual,
    ).items():
        doc["surface"][name] = save_array(case_root, f"parity-{name}.npy", value)
    dual_path = tmp_path / "published-dual.npy"
    copyfile(case_root / doc["surface"]["weights"]["path"], dual_path)
    # Each compact branch crosses the middle of one segment. Both native cut
    # vertices combine a pair of raw IDs, including a zero-area point.
    with np.load(case_root / doc["profiles"]["path"], allow_pickle=False) as data:
        profile = dict(data)
    xyz = profile["cp_xyz_in"].reshape(-1, 3, 3)[:, [0, -1]].reshape(-1, 3)
    n = len(xyz) // 2
    arrays = dict(
        cut_xyz_in=xyz,
        branch_vertex_offsets=np.arange(n + 1, dtype="<i8") * 2,
        branch_vertex_ids=np.arange(2 * n, dtype="<i8"),
        branch_segment_offsets=np.arange(n + 1, dtype="<i8"),
        segment_lengths_in=np.ones(n, dtype="<f8"),
        branch_closed=np.zeros(n, dtype=bool),
        cut_support_offsets=np.arange(2 * n + 1, dtype="<i8") * 2,
        cut_support_node_ids=np.tile(np.array([0, 1, 2, 1], dtype="<i8"), n),
        cut_support_weights=np.tile([0.25, 0.75, 0.5, 0.5], n),
    )
    for name in ("row", "graph_component", "component", "plane_piece", "side", "topology_patch"):
        arrays[f"branch_{name}_code"] = profile[f"cp_branch_{name}_code"]
    expected = {
        "raw_point_ids": np.tile(np.array([0, 1, 2, 1], dtype="<i8"), 3 * n),
        "offsets": np.arange(3 * n + 1, dtype="<i8") * 4,
        "weights": np.tile([0.25, 0.75, 0.0, 0.0, 0.125, 0.375, 0.25, 0.25, 0.0, 0.0, 0.5, 0.5], n),
    }
    doc["cp_stencil"] = {k: save_array(case_root, f"cp-{k}.npy", a) for k, a in expected.items()}
    write_json(case_root / "case.json", doc)
    index = read_json(support / "index.json")
    index["cases"][case]["sha256"] = sha256_file(case_root / "case.json")
    write_json(support / "index.json", index)
    desc_path, cp_path = tmp_path / "cp.json", tmp_path / "cp.npz"
    native = replace(
        native,
        surface_dual_area=dual_path,
        surface_cp_descriptor=desc_path,
        surface_cp_payload=cp_path,
    )
    record = cp_descriptor(case, points, cells)
    pin = read_json(native.manifest)
    pin["domains"]["surface"].update(
        dual_area_sha256=sha256_file(dual_path),
        dual_area_zero_weight_point_count=1,
        compact_support_sha256=doc["profiles"]["sha256"],
    )
    return native, pin, record, arrays, case, entry, support, profile, expected


def write_published_cp_fixture(native, pin, record, arrays):
    np.savez_compressed(native.surface_cp_payload, **arrays)
    digest = sha256_file(native.surface_cp_payload)
    record["payload"] = dict(
        sha256=digest,
        byte_size=native.surface_cp_payload.stat().st_size,
        arrays={k: dict(dtype=v.dtype.str, shape=list(v.shape)) for k, v in arrays.items()},
    )
    write_json(native.surface_cp_descriptor, record)
    pin["domains"]["surface"].update(
        cp_payload_sha256=digest, cp_descriptor_sha256=sha256_file(native.surface_cp_descriptor)
    )
    write_json(native.manifest, pin)
    return replace(native, manifest_sha256=sha256_file(native.manifest))


def write_rebuilt_fixture(tmp_path, monkeypatch, case, pin, profile, *, velocity_record_sha=None):
    from hlpw6_aiml import rebuilt_profiles
    from hlpw6_aiml.reference.compact_profiles import (
        compact_case_metadata,
        write_compact_support_npz,
    )

    # Exercise the same pinned release -> index -> record -> compact NPZ chain
    # used in real mode, substituting only the local fixture's trust roots.
    release_root = tmp_path / "release"

    def artifact(path):
        return dict(
            file=path.relative_to(release_root).as_posix(),
            byte_size=path.stat().st_size,
            sha256=sha256_file(path),
        )

    profile_path = release_root / "artifacts" / case / "compact-profile-support.npz"
    profile_path.parent.mkdir(parents=True)
    write_compact_support_npz(profile_path, profile)
    sp = pin["domains"]["surface"]
    source_pins = {
        "cp_stencil_payload": sp["cp_payload_sha256"],
        "reference_csv": pin["reference_csv_sha256"],
    }
    if "volume" in pin["domains"]:
        source_pins["velocity_stencil_record"] = (
            velocity_record_sha or pin["domains"]["volume"]["velocity_descriptor_sha256"]
        )
    assert sha256_file(profile_path) == sp["compact_support_sha256"]
    row = release_root / "cases" / f"{case}.json"
    write_json(
        row,
        dict(
            case_id=case,
            support=artifact(profile_path),
            source_artifact_sha256=source_pins,
            **compact_case_metadata(profile),
        ),
    )
    index = release_root / "index.json"
    write_json(
        index,
        dict(case_ids=[case], case_sets=[{"case_ids": [case]}], case_records={case: artifact(row)}),
    )
    identity = dict(release_id="synthetic-test", case_count=1, case_set_count=1)
    manifest = release_root / "manifest.json"
    write_json(
        manifest,
        dict(**identity, index=artifact(index), source_profile_truth_manifest_sha256="a" * 64),
    )
    write_json(
        tmp_path / "fluidsbench-profile-binding.json",
        dict(
            **identity,
            manifest_sha256=sha256_file(manifest),
            profile_truth_manifest_sha256="a" * 64,
        ),
    )
    monkeypatch.setattr(rebuilt_profiles, "contract_root", lambda: tmp_path)
    monkeypatch.setattr(rebuilt_profiles, "official_splits", lambda: {"test": {"case_ids": [case]}})
    release = rebuilt_profiles.RebuiltProfiles(release_root)
    return release


def test_published_surface_scoring_with_no_prepared_support(
    tmp_path, monkeypatch, published_surface_case
):
    from shutil import rmtree

    from hlpw6_aiml.native_manifest import bind_native_case

    native, pin, record, arrays, case, entry, support, profile, expected = published_surface_case
    native = write_published_cp_fixture(native, pin, record, arrays)
    prepared = evaluation.evaluate_case(
        entry, support, case, "surface_only", tmp_path / "prepared", demonstration=True
    )
    rmtree(support)
    release = write_rebuilt_fixture(tmp_path, monkeypatch, case, pin, profile)
    sp = pin["domains"]["surface"]
    tc4 = {
        "surface": dict(
            native_point_count=6,
            expected_count=6,
            dual_area=dict(
                algorithm_id="native-point-fan-barycentric-dual-area-v1",
                payload_sha256=sp["dual_area_sha256"],
                payload_dtype="float32",
                payload_shape=[6],
                zero_weight_point_count=1,
            ),
        )
    }
    monkeypatch.setattr(evaluation, "case_identities", lambda basis: {case: tc4})
    verified = bind_native_case(native, case, ("surface",), None, tc4_case=tc4)
    for key, actual in zip(
        ("raw_point_ids", "weights", "offsets"), verified.cp_payload.compose(profile), strict=True
    ):
        np.testing.assert_array_equal(actual, expected[key])
    weights = verified.dual_area.load(max_read_rows=2)
    assert weights.mode == "r" and not weights.flags.writeable and weights[0] == 0
    direct = evaluation.evaluate_case(
        entry, None, case, "surface_only", tmp_path / "direct", rebuilt=release, native_input=native
    )
    assert direct["coverage"]["surface"]["predicted_count"] == 6
    for key in ("coverage", "field_statistics", "profile_sha256", "profile_metadata"):
        assert direct[key] == prepared[key]
    assert direct["metric_values"] == pytest.approx(prepared["metric_values"], rel=1e-12, abs=1e-12)
    for kind in ("prediction", "truth"):
        assert direct["forces"][kind] == pytest.approx(
            prepared["forces"][kind], rel=1e-12, abs=1e-12
        )
    assert direct["native_surface_sidecars"]["dual_area_sha256"] == sp["dual_area_sha256"]
    assert direct["native_surface_geometry_sha256"] == record["source"]["geometry_sha256"]
    tc4["surface"]["dual_area"]["payload_sha256"] = "f" * 64
    with pytest.raises(ContractError, match="dual-area pins differ from the TC4 case contract"):
        bind_native_case(native, case, ("surface",), None, tc4_case=tc4)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("dual_hash", "dual-area payload differs from its pinned SHA-256"),
        ("dual_dtype", "Float32 weight"),
        ("dual_shape", "Float32 weight"),
        ("dual_nonfinite", "finite and nonnegative"),
        ("dual_negative", "finite and nonnegative"),
        ("dual_zero_count", "zero-weight point count differs"),
        ("cp_descriptor_hash", "Cp descriptor differs from its pinned SHA-256"),
        ("cp_payload_hash", "Cp payload differs from its pinned SHA-256"),
        ("cp_pin_disagreement", "descriptor payload SHA-256 differs"),
        ("cp_inventory", "array layout differs from its descriptor"),
        ("cp_raw_ids", "invalid native point IDs"),
        ("cp_offsets", "point interpolation offsets are invalid"),
        ("cp_branch_offsets", "branch_vertex_offsets is outside its array bounds"),
        ("cp_weights", "weights must be finite, nonnegative, and sum to one"),
        ("cp_wrong_geometry", "plotting coordinates differ"),
        ("compact_hash", "different compact profile artifact"),
        ("missing_path", "invalid surface member pin fields"),
    ],
)
def test_published_surface_bad_pins_do_not_fall_back(
    tmp_path, published_surface_case, problem, message
):
    native, pin, record, arrays, case, entry, support, _, _ = published_surface_case
    if problem == "cp_raw_ids":
        arrays["cut_support_node_ids"][0] = 6
    elif problem == "cp_offsets":
        arrays["cut_support_offsets"][1] = 0
    elif problem == "cp_branch_offsets":
        arrays["branch_vertex_offsets"][1] = -1
    elif problem == "cp_weights":
        arrays["cut_support_weights"][0] = 0.0
    elif problem == "cp_wrong_geometry":
        arrays["cut_xyz_in"][:, 2] = 1.0
    native = write_published_cp_fixture(native, pin, record, arrays)
    sp = pin["domains"]["surface"]
    if problem.startswith("dual_"):
        path = native.surface_dual_area
        weights = np.load(path, allow_pickle=False)
        if problem == "dual_dtype":
            weights = weights.astype(np.float64)
        elif problem == "dual_shape":
            weights = weights[:-1]
        elif problem == "dual_nonfinite":
            weights[-1] = np.nan
        elif problem == "dual_negative":
            weights[-1] = -1
        else:
            weights[-1] = 0
        np.save(path, weights)
        if problem != "dual_hash":
            sp["dual_area_sha256"] = sha256_file(path)
    elif problem == "cp_descriptor_hash":
        native.surface_cp_descriptor.write_bytes(native.surface_cp_descriptor.read_bytes() + b"\n")
    elif problem == "cp_payload_hash":
        path = native.surface_cp_payload
        damaged = bytearray(path.read_bytes())
        damaged[-1] ^= 1
        path.write_bytes(damaged)
    elif problem == "cp_pin_disagreement":
        sp["cp_payload_sha256"] = "f" * 64
    elif problem == "cp_inventory":
        record["payload"]["arrays"]["cut_xyz_in"]["shape"][0] = 1
        write_json(native.surface_cp_descriptor, record)
        sp["cp_descriptor_sha256"] = sha256_file(native.surface_cp_descriptor)
    elif problem == "compact_hash":
        sp["compact_support_sha256"] = "f" * 64
    elif problem == "missing_path":
        native = replace(native, surface_dual_area=None)
    write_json(native.manifest, pin)
    native = replace(native, manifest_sha256=sha256_file(native.manifest))
    output = tmp_path / "invalid"
    with pytest.raises(ContractError, match=message):
        evaluation.evaluate_case(
            entry, support, case, "surface_only", output, demonstration=True, native_input=native
        )
    assert not output.exists()


@pytest.fixture
def published_volume_case(tmp_path, published_surface_case):
    from hlpw6_aiml.reference.compact_profiles import write_compact_support_npz

    native, pin, cp_record, cp_arrays, case, entry, support, profile, _ = published_surface_case
    root = support / "cases" / case
    doc_path = root / "case.json"
    doc = read_json(doc_path)
    # Five vertical lines, 801 rows each, with two gaps of different kinds.
    valid = np.ones(4005, dtype=bool)
    valid[0] = valid[1240] = False
    step = 1.0 / 1024
    station_offsets = np.arange(6, dtype="<i8") * 801
    station_names = profile["velocity_station_names"]
    points = np.column_stack(
        (np.zeros(4005), np.repeat(np.arange(5), 801), np.tile(np.arange(801) * step, 5))
    )
    valid_rows = np.flatnonzero(valid)
    raw_ends = np.array([[4 * i, 4 * i + 2] for i in range(5)], dtype="<i8")
    raw_ends[0, 0] = 1  # Raw IDs are not compact ranks: ID 0 is excluded.
    n_points = 19
    coords = np.zeros((n_points, 3), dtype="<f4")
    for station, (lo, hi) in enumerate(raw_ends):
        coords[[lo, hi], 1] = station
        coords[hi, 2] = 800 * step
    f = (valid_rows % 801) / 800.0
    raw = raw_ends[valid_rows // 801].ravel()
    weights = np.column_stack((1 - f, f)).ravel()
    profile.update(velocity_requested_xyz_in=points, velocity_valid_mask=valid)
    line_weights = np.zeros(4005)
    for k in range(4004):
        if k // 801 == (k + 1) // 801 and valid[k] and valid[k + 1]:
            line_weights[k : k + 2] += step / 2
    profile["velocity_line_length_weights_in"] = line_weights
    profile["velocity_truth_speed_over_uinf"] = np.where(valid, 0.2 + points[:, 2], np.nan)
    profile_file = root / doc["profiles"]["path"]
    profile_file.unlink()
    write_compact_support_npz(profile_file, profile)
    doc["profiles"]["sha256"] = sha256_file(profile_file)
    pin["domains"]["surface"]["compact_support_sha256"] = sha256_file(profile_file)

    excluded = [0, 3]
    raw_pressure = np.full(n_points, 8.0, dtype="<f4")  # Valid raw P equal to p_inf.
    raw_pressure[5] = 12.0  # Keep the prepared relative-pressure denominator nonzero.
    raw_pressure[excluded] = [-0.0, 0.0]
    raw_velocity = np.zeros((n_points, 3), dtype="<f4")
    raw_velocity[raw_ends[:, 0], 0] = 10
    raw_velocity[raw_ends[:, 1], 0] = -10
    raw_velocity[excluded] = np.nan
    cells = dict(
        connectivity=np.array([1, 2, 4, 6], dtype="<i8"),
        offsets=np.array([4], dtype="<i8"),
        types=np.array([10], dtype="u1"),
    )
    member = write_vtu(
        tmp_path / "volume.vtu",
        {"avg(P)": raw_pressure, "avg(u)": raw_velocity},
        points=coords,
        cells=cells,
    )
    witness = tmp_path / "volume-exclusions.json"
    mask_digest = sha256_bytes(np.array(excluded, dtype="<i8").tobytes())
    write_json(
        witness,
        dict(
            case_id=case,
            raw_point_count=n_points,
            zero_fill_point_count=len(excluded),
            zero_fill_raw_point_ids=excluded,
            zero_fill_raw_ids_sha256=mask_digest,
        ),
    )
    native = replace(
        native,
        members={**native.members, "volume": member},
        volume_exclusions=witness,
        volume_velocity_descriptor=tmp_path / "velocity.json",
        volume_velocity_payload=tmp_path / "velocity.npz",
    )
    member_sha = sha256_file(member)
    # Synthetic geometry token stands in for the publication's VTK-decoded digest.
    geometry_sha = sha256_bytes(coords.tobytes() + cells["connectivity"].tobytes())
    reader = NativeVTUPointReader(member)
    volume_pin = dict(
        domain="volume",
        content_sha256=member_sha,
        size_bytes=member.stat().st_size,
        native_point_count=n_points,
        geometry_sha256=geometry_sha,
        exclusions_sha256=sha256_file(witness),
        compact_support_sha256=sha256_file(profile_file),
    )
    pin["domains"]["volume"] = volume_pin
    record = dict(
        schema_id="hilift_native_volume_velocity_profile_stencil_v1",
        status="complete",
        artifact_kind="geometry_only_native_volume_velocity_profile_interpolation_stencil",
        array_hash_schema_id="dtype-str_shape_c-order_bytes_v1",
        case_id=case,
        npz_file=f"native_velocity_profile_stencil_{case}.npz",
        source_vtu_sha256=member_sha,
        source_vtu_size_bytes=member.stat().st_size,
        source_number_of_points=n_points,
        source_number_of_cells=1,
        source_geometry_sha256=geometry_sha,
        source_vtu_preamble_sha256=sha256_bytes(member.read_bytes()[: reader.appended_data_base]),
        source_coordinate=dict(dtype="<f4", shape=[n_points, 3], sha256="7" * 64),
        topology=dict(sha256="8" * 64),
        line_points=801,
        station_names=station_names.tolist(),
        valid_counts_by_station={
            name: int(np.count_nonzero(valid[station_offsets[i] : station_offsets[i + 1]]))
            for i, name in enumerate(station_names)
        },
        n_requested_rows=len(valid),
        n_valid_rows=len(valid_rows),
        n_csr_entries=len(raw),
        n_unique_support_points=len(np.unique(raw)),
    )
    arrays = dict(
        station_names=station_names,
        station_row_offsets=station_offsets,
        station_surface_xyz_in=points[station_offsets[:-1]],
        station_z_bounds_in=np.tile([0.0, 800 * step], (5, 1)),
        requested_xyz_in=points.copy(),
        valid_mask=valid.copy(),
        containing_cell_ids=np.where(valid, 0, -1).astype("<i8"),
        sub_ids=np.where(valid, 0, -1).astype("<i4"),
        parametric_coordinates=np.where(valid[:, None], np.zeros((4005, 3)), np.nan),
        csr_offsets=np.r_[0, np.cumsum(valid.astype("<i8")) * 2],
        raw_point_ids=raw,
        interpolation_weights=weights,
        support_raw_point_ids=np.unique(raw),
    )
    ids = np.setdiff1d(np.arange(n_points, dtype="<i8"), excluded)
    prepared = dict(
        raw_point_ids=ids, pressure=(raw_pressure[ids] - 8) / 2, velocity=raw_velocity[ids] / 10
    )
    doc["volume"] = {
        key: save_array(root, f"volume/{key}.npy", data) for key, data in prepared.items()
    }
    doc["velocity_stencil"] = {
        key: save_array(root, f"v-stencil/{key}.npy", data)
        for key, data in dict(
            raw_point_ids=raw, weights=weights, offsets=np.arange(len(valid_rows) + 1) * 2
        ).items()
    }
    write_json(doc_path, doc)
    index = read_json(support / "index.json")
    index["cases"][case]["sha256"] = sha256_file(doc_path)
    write_json(support / "index.json", index)
    writer = PredictionWriter(entry / "cases" / case / "volume", "volume")
    writer.write_chunk(
        ids[::-1], pressure=prepared["pressure"][::-1], velocity=prepared["velocity"][::-1]
    )
    writer.finish()
    native = write_published_cp_fixture(native, pin, cp_record, cp_arrays)
    sp = pin["domains"]["surface"]
    tc4 = {
        "surface": dict(
            native_point_count=6,
            expected_count=6,
            dual_area=dict(
                algorithm_id="native-point-fan-barycentric-dual-area-v1",
                payload_sha256=sp["dual_area_sha256"],
                payload_dtype="float32",
                payload_shape=[6],
                zero_weight_point_count=1,
            ),
        ),
        "volume": dict(
            native_point_count=n_points,
            expected_count=len(ids),
            excluded_raw_ids_sha256=mask_digest,
        ),
    }
    return native, pin, record, arrays, case, entry, support, profile, tc4


def save_velocity_fixture(native, pin, record, arrays):
    np.savez_compressed(native.volume_velocity_payload, **arrays)
    record["npz_sha256"] = sha256_file(native.volume_velocity_payload)
    record["array_sha256"] = {
        key: sha256_bytes(
            a.dtype.str.encode()
            + json.dumps(list(a.shape), separators=(",", ":")).encode()
            + a.tobytes()
        )
        for key, a in arrays.items()
    }
    write_json(native.volume_velocity_descriptor, record)
    pin["domains"]["volume"].update(
        velocity_descriptor_sha256=sha256_file(native.volume_velocity_descriptor),
        velocity_payload_sha256=record["npz_sha256"],
    )
    write_json(native.manifest, pin)
    return replace(native, manifest_sha256=sha256_file(native.manifest))


def test_published_combined_direct_scoring(tmp_path, monkeypatch, published_volume_case):
    from shutil import rmtree

    from hlpw6_aiml.profiles import validate_profile_payload
    from hlpw6_aiml.reference.compact_profiles import decode_velocity_storage

    native, pin, record, arrays, case, entry, support, profile, tc4 = published_volume_case
    native = save_velocity_fixture(native, pin, record, arrays)
    scope = "surface_and_volume"
    prepared = evaluation.evaluate_case(
        entry, support, case, scope, tmp_path / "prepared", demonstration=True
    )
    release = write_rebuilt_fixture(tmp_path, monkeypatch, case, pin, profile)
    monkeypatch.setattr(evaluation, "case_identities", lambda basis: {case: tc4})
    rmtree(support)
    direct = evaluation.evaluate_case(
        entry, None, case, scope, tmp_path / "direct", rebuilt=release, native_input=native
    )
    for key in ("coverage", "field_statistics", "profile_sha256", "profile_metadata"):
        assert direct[key] == prepared[key]
    assert direct["metric_values"] == pytest.approx(prepared["metric_values"], rel=1e-12, abs=1e-12)
    for kind in ("prediction", "truth"):
        assert direct["forces"][kind] == pytest.approx(
            prepared["forces"][kind], rel=1e-12, abs=1e-12
        )
    assert direct["coverage"]["volume"]["predicted_count"] == 17
    audit = direct["native_volume_sidecars"]
    assert audit["affine_max_error_in"] < 1e-14
    assert list(audit["valid_counts_by_station"].values()) == [800, 800, 801, 801, 801]
    output = validate_profile_payload(
        (tmp_path / "direct/profiles.npz").read_bytes(), direct["profile_metadata"], scope
    )
    speed = decode_velocity_storage(output["velocity_speed_over_u_inf"])
    for row in 400 + np.arange(5) * 801:
        # Two opposite unit vectors cancel at the midpoint. Magnitude-first would be 1.
        assert speed[np.count_nonzero(arrays["valid_mask"][:row])] == 0.0


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("volume_geometry", "volume geometry pins differ"),
        ("volume_preamble", "native volume preamble differs"),
        ("source_member", "descriptor and native member pin disagree"),
        ("descriptor_hash", "volume velocity descriptor differs from its pinned"),
        ("payload_hash", "volume velocity NPZ differs from its pinned"),
        ("array_hash", "array digests differ"),
        ("compact_hash", "surface and volume compact support pins disagree"),
        ("mask_cross", "references a raw-mask exclusion"),
        ("mask_raw", "raw float32 zero-pressure IDs differ"),
        ("validity", "valid_mask differs from compact support"),
        ("line_weights", "line-length weights differ from compact support"),
        ("release_descriptor", "rebuilt compact profile source artifact pins differ"),
        ("affine", "fails source affine coordinate reproduction"),
        ("weights", "weights that do not sum to one"),
        ("no_payload", "requires the published velocity stencil"),
    ],
)
def test_published_combined_rejects_bad_inputs(
    tmp_path, monkeypatch, published_volume_case, problem, message
):
    from shutil import rmtree

    native, pin, record, arrays, case, entry, support, profile, tc4 = published_volume_case
    if problem == "mask_cross":
        arrays["raw_point_ids"][0] = 0
        arrays["support_raw_point_ids"] = np.unique(arrays["raw_point_ids"])
        record["n_unique_support_points"] = len(arrays["support_raw_point_ids"])
    elif problem == "validity":
        arrays["valid_mask"][1] = False
    elif problem == "weights":
        arrays["interpolation_weights"][1] += 0.03
    elif problem == "affine":
        arrays["interpolation_weights"][:2] = [0.5, 0.5]
    elif problem == "source_member":
        record["source_vtu_sha256"] = "a" * 64
    elif problem == "volume_preamble":
        record["source_vtu_preamble_sha256"] = "a" * 64
    native = save_velocity_fixture(native, pin, record, arrays)
    vp = pin["domains"]["volume"]
    if problem == "mask_raw":
        wrong_ids = [
            0,
            5,
        ]  # Avoid any stencil node so only the full raw-pressure scan can catch it.
        row = read_json(native.volume_exclusions)
        row["zero_fill_raw_point_ids"] = wrong_ids
        row["zero_fill_raw_ids_sha256"] = sha256_bytes(np.array(wrong_ids, dtype="<i8").tobytes())
        tc4["volume"]["excluded_raw_ids_sha256"] = row["zero_fill_raw_ids_sha256"]
        write_json(native.volume_exclusions, row)
        vp["exclusions_sha256"] = sha256_file(native.volume_exclusions)
    elif problem == "array_hash":
        record["array_sha256"]["sub_ids"] = "a" * 64
        write_json(native.volume_velocity_descriptor, record)
        vp["velocity_descriptor_sha256"] = sha256_file(native.volume_velocity_descriptor)
    elif problem == "volume_geometry":
        vp["geometry_sha256"] = "a" * 64
    elif problem == "compact_hash":
        vp["compact_support_sha256"] = "a" * 64
    elif problem == "descriptor_hash":
        with native.volume_velocity_descriptor.open("ab") as f:
            f.write(b"\n")
    elif problem == "payload_hash":
        with native.volume_velocity_payload.open("ab") as f:
            f.write(b"\n")
    elif problem == "no_payload":
        native = replace(native, volume_velocity_payload=None)
    write_json(native.manifest, pin)
    native = replace(native, manifest_sha256=sha256_file(native.manifest))
    if problem == "line_weights":
        from hlpw6_aiml.reference.compact_profiles import write_compact_support_npz

        profile["velocity_line_length_weights_in"][1] *= 2
        replacement = tmp_path / "mismatched-line-weights.npz"
        write_compact_support_npz(replacement, profile)
        compact_sha = sha256_file(replacement)
        for p in pin["domains"].values():
            p["compact_support_sha256"] = compact_sha
        write_json(native.manifest, pin)
        native = replace(native, manifest_sha256=sha256_file(native.manifest))
    release = write_rebuilt_fixture(
        tmp_path,
        monkeypatch,
        case,
        pin,
        profile,
        velocity_record_sha="b" * 64 if problem == "release_descriptor" else None,
    )
    monkeypatch.setattr(evaluation, "case_identities", lambda basis: {case: tc4})
    rmtree(support)
    output = tmp_path / "invalid"
    with pytest.raises(ContractError, match=message):
        evaluation.evaluate_case(
            entry, None, case, "surface_and_volume", output, rebuilt=release, native_input=native
        )
    assert not output.exists()
