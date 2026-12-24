"""Synthetic participant layout and prepared-reference checks, without evaluator activation."""

import pytest

from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.jsonio import sha256_file, write_json
from hlpw6_aiml.native_manifest import (
    NORMALIZATION_SCHEMA,
    ExplicitReferenceRecipe,
    NativeCaseInput,
    participant_native_input,
    prepared_recipe_disclosure,
    reference_from_explicit_recipe,
)

CASE = "geo_LHC006_AoA_0"
SURFACE = f"boundary_{CASE}.vtu"
CSV = f"ref_values_{CASE}.csv"
AREA = f"boundary_dual_area_{CASE}.npy"
CP = f"surface-cp/native_cp_cut_stencil_{CASE}"
VOLUME = f"volume_{CASE}.vtu"
WITNESS = "volume-zero-fill-witness.json"
VELOCITY = f"volume-velocity/native_velocity_profile_stencil_{CASE}"
SURFACE_FILES = (SURFACE, CSV, AREA, CP + ".json", CP + ".npz")
VOLUME_FILES = (VOLUME, WITNESS, VELOCITY + ".json", VELOCITY + ".npz")


def _native_layout(root, *, volume=False):
    folder = root / "cases" / CASE
    folder.mkdir(parents=True)
    (root / "normalization.json").touch()
    for name in SURFACE_FILES + (VOLUME_FILES if volume else ()):
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    # Only the pin and layout are resolved here; bind_native_case owns content validation.
    manifest = folder / "native-case.json"
    write_json(manifest, {"case_id": CASE})
    return folder, {"native_manifest_sha256": sha256_file(manifest)}


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_native_layout_by_scope(tmp_path, scope):
    volume = scope == "surface_and_volume"
    folder, record = _native_layout(tmp_path, volume=volume)
    members = {"surface": folder / SURFACE}
    if volume:
        members["volume"] = folder / VOLUME
    assert participant_native_input(tmp_path, CASE, scope, record) == NativeCaseInput(
        manifest=folder / "native-case.json",
        manifest_sha256=record["native_manifest_sha256"],
        normalization=tmp_path / "normalization.json",
        reference_csv=folder / CSV,
        members=members,
        surface_dual_area=folder / AREA,
        surface_cp_descriptor=folder / (CP + ".json"),
        surface_cp_payload=folder / (CP + ".npz"),
        volume_exclusions=folder / WITNESS if volume else None,
        volume_velocity_descriptor=folder / (VELOCITY + ".json") if volume else None,
        volume_velocity_payload=folder / (VELOCITY + ".npz") if volume else None,
    )


@pytest.mark.parametrize(
    "name", SURFACE_FILES + VOLUME_FILES + ("native-case.json", "normalization.json")
)
def test_required_native_files(tmp_path, name):
    folder, record = _native_layout(tmp_path, volume=True)
    path = (tmp_path if name == "normalization.json" else folder) / name
    path.unlink()
    scope = "surface_and_volume" if name in VOLUME_FILES else "surface_only"
    with pytest.raises(ContractError):
        participant_native_input(tmp_path, CASE, scope, record)


@pytest.mark.parametrize("name", ["native-case.json", "surface-cp", SURFACE, CP + ".npz"])
def test_native_rejects_symlinks_even_within_case(tmp_path, name):
    folder, record = _native_layout(tmp_path)
    path = folder / name
    target = path.rename(folder / "target")
    path.symlink_to(target, target_is_directory=target.is_dir())
    with pytest.raises(ContractError, match="symlink"):
        participant_native_input(tmp_path, CASE, "surface_only", record)


def test_native_rejects_directory_as_volume_payload(tmp_path):
    folder, record = _native_layout(tmp_path, volume=True)
    path = folder / (VELOCITY + ".npz")
    path.unlink()
    path.mkdir()
    with pytest.raises(ContractError, match="regular file"):
        participant_native_input(tmp_path, CASE, "surface_and_volume", record)


@pytest.mark.parametrize("pin", [None, "bad", "0" * 64])
def test_native_requires_matching_index_pin(tmp_path, pin):
    _native_layout(tmp_path)
    record = {} if pin is None else {"native_manifest_sha256": pin}
    with pytest.raises(ContractError, match="SHA-256"):
        participant_native_input(tmp_path, CASE, "surface_only", record)


def test_native_rejects_traversal_and_unknown_scope(tmp_path):
    _, record = _native_layout(tmp_path)
    with pytest.raises(ContractError, match="case ID"):
        participant_native_input(tmp_path, f"../cases/{CASE}", "surface_only", record)
    with pytest.raises(ContractError, match="prediction_scope"):
        participant_native_input(tmp_path, CASE, "volume_only", record)


@pytest.fixture
def prepared(tmp_path):
    normalization = tmp_path / "normalization.json"
    write_json(
        normalization,
        {
            "schema": NORMALIZATION_SCHEMA,
            "p_inf": 8,
            "rho_inf": 1,
            "maximum_qinf_qref_relative_difference": 0.001,
        },
    )
    csv = tmp_path / CSV
    csv.write_bytes(b'alphaRef,uRef,qRef,areaRef,chordRef,forcesCoR\n0,4,8,2,1,"(1, 2, 3)"\n')
    recipe = ExplicitReferenceRecipe(
        label="synthetic",
        u_inf=8.0,
        q_inf=32.0,
        p_inf=8.0,
        rho_inf=1.0,
        disclosure={"overridden_by": "synthetic", "scientific_approval_claimed": False},
        recipe_sha256="a" * 64,
    )
    support = {
        "case_id": CASE,
        "normalization_sha256": sha256_file(normalization),
        "reference_csv_sha256": sha256_file(csv),
        "reference": {
            "u_inf": 8,
            "q_inf": 32,
            "p_inf": 8,
            "q_ref": 8,
            "area_ref": 2,
            "chord_ref": 1,
            "aoa_degrees": 0,
            "moment_reference": [1, 2, 3],
        },
    }
    return support, recipe


def test_prepared_disclosures_match_native_blocks(tmp_path, prepared):
    support, recipe = prepared
    reference, expected = reference_from_explicit_recipe(
        CASE, (tmp_path / "normalization.json").read_bytes(), (tmp_path / CSV).read_bytes(), recipe
    )
    disclosure, override = prepared_recipe_disclosure(CASE, tmp_path, support, recipe)
    assert support["reference"] == reference
    assert disclosure == expected
    assert override == {
        "overridden_by": "synthetic",
        "overridden_keys": ["u_inf", "q_inf"],
        "relative_differences": {"u_inf": 1.0, "q_inf": 3.0},
        "csv_derived_reference": dict(reference, u_inf=4, q_inf=8),
        "reference_csv_sha256": support["reference_csv_sha256"],
        "scientific_approval_claimed": False,
    }


@pytest.mark.parametrize("name", ["normalization.json", CSV])
def test_prepared_rejects_changed_bytes_and_links(tmp_path, prepared, name):
    support, recipe = prepared
    path = tmp_path / name
    target = path.rename(tmp_path / "target")
    path.symlink_to(target)
    with pytest.raises(ContractError, match="symlink"):
        prepared_recipe_disclosure(CASE, tmp_path, support, recipe)
    path.unlink()
    path.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ContractError, match="SHA-256"):
        prepared_recipe_disclosure(CASE, tmp_path, support, recipe)


@pytest.mark.parametrize("key", ["normalization_sha256", "reference_csv_sha256"])
def test_prepared_requires_both_pins(tmp_path, prepared, key):
    support, recipe = prepared
    del support[key]
    with pytest.raises(ContractError, match="SHA-256"):
        prepared_recipe_disclosure(CASE, tmp_path, support, recipe)


@pytest.mark.parametrize(
    "change",
    [{"q_inf": 8}, {"area_ref": 3}, {"moment_reference": [True, 2, 3]}, {"extra": 0}],
)
def test_prepared_checks_entire_merged_reference(tmp_path, prepared, change):
    support, recipe = prepared
    support["reference"].update(change)
    with pytest.raises(ContractError, match="prepared reference differs"):
        prepared_recipe_disclosure(CASE, tmp_path, support, recipe)
