"""Explicit recipe, native re-scoring and support identity checks with synthetic inputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hlpw6_aiml.cli import _load_recipe_args, main
from hlpw6_aiml.contracts import ContractError, contract_root
from hlpw6_aiml.evaluation import _confirm_support_index, evaluate_native_case
from hlpw6_aiml.jsonio import sha256_bytes
from hlpw6_aiml.native_manifest import (
    EXPLICIT_RECIPE_SCHEMA,
    NORMALIZATION_SCHEMA,
    BoundNativeCase,
    ExplicitReferenceRecipe,
    NativeCaseInput,
    load_explicit_recipe,
    reference_from_explicit_recipe,
    reference_from_pinned_bytes,
)
from hlpw6_aiml.packaging import _validate_recipe_disclosure

CASE_ID = "geo_LHC006_AoA_0"
U_REF = 1000.0
RHO_INF = 2e-06
P_INF = 100000.0


def _normalization_bytes(schema: str = NORMALIZATION_SCHEMA) -> bytes:
    return json.dumps(
        {
            "schema": schema,
            "p_inf": P_INF,
            "rho_inf": RHO_INF,
            "maximum_qinf_qref_relative_difference": 0.001,
        }
    ).encode("utf-8")


def _derived_q_inf() -> float:
    """Replicate the library's float32 rounding points (alpha = 0) for fixture construction.

    Mirrors reference_from_pinned_bytes for alpha = 0 so the CSV qRef gate passes by
    construction; every assertion still exercises the library itself.
    """
    velocity = np.array([U_REF * math.cos(0.0), 0, U_REF * math.sin(0.0)], dtype=np.float32)
    magnitude = math.sqrt(sum(float(x) ** 2 for x in velocity))
    density = float(np.float32(RHO_INF))
    return 0.5 * density * magnitude**2


def _reference_csv_bytes(alpha: float = 0.0, q_ref: float | None = None) -> bytes:
    if q_ref is None:
        q_ref = _derived_q_inf()
    row = f'{alpha},{U_REF},{q_ref!r},1000.0,100.0,"(1.0, 2.0, 3.0)"'
    return ("alphaRef,uRef,qRef,areaRef,chordRef,forcesCoR\n" + row + "\n").encode("utf-8")


def _write_recipe(tmp_path: Path, **overrides) -> tuple[Path, str]:
    u_inf = overrides.pop("u_inf", 1234.5)
    rho_inf = overrides.pop("rho_inf", RHO_INF)
    # Same expression order as the load-time consistency check, so exact equality holds.
    q_inf = overrides.pop("q_inf", 0.5 * rho_inf * u_inf**2)
    document = {
        "schema": overrides.pop("schema", EXPLICIT_RECIPE_SCHEMA),
        "label": overrides.pop("label", "test-recipe"),
        "u_inf": u_inf,
        "q_inf": q_inf,
        "p_inf": overrides.pop("p_inf", 99999.0),
        "rho_inf": rho_inf,
        "disclosure": overrides.pop(
            "disclosure",
            {"overridden_by": "test_recipe", "scientific_approval_claimed": False},
        ),
    }
    document.update(overrides)
    payload = json.dumps(document).encode("utf-8")
    path = tmp_path / "recipe.json"
    path.write_bytes(payload)
    return path, sha256_bytes(payload)


def _recipe(u_inf: float, q_inf: float, p_inf: float) -> ExplicitReferenceRecipe:
    return ExplicitReferenceRecipe(
        label="test-recipe",
        u_inf=u_inf,
        q_inf=q_inf,
        p_inf=p_inf,
        rho_inf=RHO_INF,
        disclosure={"overridden_by": "test_recipe", "scientific_approval_claimed": False},
        recipe_sha256="a" * 64,
    )


# --- load_explicit_recipe ---------------------------------------------------


def test_load_explicit_recipe_valid(tmp_path):
    path, sha = _write_recipe(tmp_path)
    recipe = load_explicit_recipe(path, sha)
    assert recipe.label == "test-recipe"
    assert recipe.u_inf == 1234.5
    assert recipe.q_inf == 0.5 * RHO_INF * 1234.5**2
    assert recipe.p_inf == 99999.0
    assert recipe.rho_inf == RHO_INF
    assert recipe.recipe_sha256 == sha
    assert recipe.disclosure["scientific_approval_claimed"] is False


def test_load_explicit_recipe_sha_mismatch(tmp_path):
    path, _ = _write_recipe(tmp_path)
    with pytest.raises(ContractError, match="differs from its pinned SHA-256"):
        load_explicit_recipe(path, "0" * 64)


def test_load_explicit_recipe_schema_lock(tmp_path):
    path, sha = _write_recipe(tmp_path, schema="wrong-schema")
    with pytest.raises(ContractError, match="unknown explicit reference recipe schema"):
        load_explicit_recipe(path, sha)


def test_load_explicit_recipe_negative_scalar(tmp_path):
    path, sha = _write_recipe(tmp_path, u_inf=-5.0)
    with pytest.raises(ContractError, match="invalid pinned explicit reference recipe"):
        load_explicit_recipe(path, sha)


def test_load_explicit_recipe_nonfinite_token(tmp_path):
    path, sha = _write_recipe(tmp_path, u_inf=float("inf"))
    with pytest.raises(ContractError, match="invalid pinned explicit reference recipe"):
        load_explicit_recipe(path, sha)


def test_load_explicit_recipe_consistency_exact(tmp_path):
    path, sha = _write_recipe(tmp_path, q_inf=999.0)
    with pytest.raises(ContractError, match="inconsistent"):
        load_explicit_recipe(path, sha)


def test_load_explicit_recipe_disclosure_required(tmp_path):
    path, sha = _write_recipe(tmp_path, disclosure=None)
    with pytest.raises(ContractError, match="requires a disclosure block"):
        load_explicit_recipe(path, sha)


def test_load_explicit_recipe_scientific_approval_false(tmp_path):
    path, sha = _write_recipe(
        tmp_path, disclosure={"scientific_approval_claimed": True}
    )
    with pytest.raises(ContractError, match="scientific_approval_claimed"):
        load_explicit_recipe(path, sha)


# --- reference_from_explicit_recipe ----------------------------------------


def test_reference_from_explicit_recipe_merges_recipe_scalars():
    csv_derived = reference_from_pinned_bytes(CASE_ID, _normalization_bytes(), _reference_csv_bytes())
    recipe = _recipe(
        u_inf=csv_derived["u_inf"] * 1.000001,
        q_inf=csv_derived["q_inf"] * 1.000001,
        p_inf=csv_derived["p_inf"] + 1.0,
    )
    merged, _ = reference_from_explicit_recipe(
        CASE_ID, _normalization_bytes(), _reference_csv_bytes(), recipe
    )
    assert set(merged) == set(csv_derived)
    assert merged["u_inf"] == recipe.u_inf
    assert merged["q_inf"] == recipe.q_inf
    assert merged["p_inf"] == recipe.p_inf
    assert merged["q_ref"] == csv_derived["q_ref"]
    assert merged["area_ref"] == csv_derived["area_ref"]
    assert merged["chord_ref"] == csv_derived["chord_ref"]
    assert merged["aoa_degrees"] == csv_derived["aoa_degrees"]
    assert merged["moment_reference"] == csv_derived["moment_reference"]


def test_reference_from_explicit_recipe_retains_legacy_derivation():
    """The legacy CSV derivation is retained identically as disclosure (byte identity)."""
    normalization = _normalization_bytes()
    csv_bytes = _reference_csv_bytes()
    csv_derived = reference_from_pinned_bytes(CASE_ID, normalization, csv_bytes)
    recipe = _recipe(u_inf=1.5, q_inf=2.5, p_inf=3.5)
    _, disclosure = reference_from_explicit_recipe(CASE_ID, normalization, csv_bytes, recipe)
    assert disclosure["csv_derived_reference"] == csv_derived
    assert disclosure["csv_derived_reference"] == reference_from_pinned_bytes(
        CASE_ID, normalization, csv_bytes
    )


def test_reference_from_explicit_recipe_override_disclosure():
    csv_derived = reference_from_pinned_bytes(CASE_ID, _normalization_bytes(), _reference_csv_bytes())
    recipe = _recipe(
        u_inf=csv_derived["u_inf"] * 1.000001,
        q_inf=csv_derived["q_inf"] * 1.000001,
        p_inf=csv_derived["p_inf"] + 1.0,
    )
    _, disclosure = reference_from_explicit_recipe(
        CASE_ID, _normalization_bytes(), _reference_csv_bytes(), recipe
    )
    assert disclosure["schema"] == EXPLICIT_RECIPE_SCHEMA
    assert disclosure["recipe_sha256"] == "a" * 64
    assert disclosure["overridden_by"] == "test_recipe"
    assert disclosure["overridden_keys"] == ["u_inf", "q_inf", "p_inf"]
    assert set(disclosure["relative_differences"]) == {"u_inf", "q_inf", "p_inf"}
    assert disclosure["scientific_approval_claimed"] is False


def test_reference_from_explicit_recipe_no_override_when_equal():
    csv_derived = reference_from_pinned_bytes(CASE_ID, _normalization_bytes(), _reference_csv_bytes())
    recipe = _recipe(
        u_inf=csv_derived["u_inf"],
        q_inf=csv_derived["q_inf"],
        p_inf=csv_derived["p_inf"],
    )
    merged, disclosure = reference_from_explicit_recipe(
        CASE_ID, _normalization_bytes(), _reference_csv_bytes(), recipe
    )
    assert merged == csv_derived
    assert disclosure["overridden_keys"] == []
    assert disclosure["relative_differences"] == {}


def test_reference_from_explicit_recipe_schema_lock_retained():
    recipe = _recipe(u_inf=1.5, q_inf=2.5, p_inf=3.5)
    with pytest.raises(ContractError, match="unknown normalization recipe schema"):
        reference_from_explicit_recipe(
            CASE_ID, _normalization_bytes(schema="wrong"), _reference_csv_bytes(), recipe
        )


def test_reference_from_explicit_recipe_aoa_gate_retained():
    recipe = _recipe(u_inf=1.5, q_inf=2.5, p_inf=3.5)
    with pytest.raises(ContractError, match="AoA differs from case"):
        reference_from_explicit_recipe(
            CASE_ID, _normalization_bytes(), _reference_csv_bytes(alpha=5.0), recipe
        )


def test_reference_from_explicit_recipe_qref_gate_retained():
    recipe = _recipe(u_inf=1.5, q_inf=2.5, p_inf=3.5)
    with pytest.raises(ContractError, match="differs from reference qRef"):
        reference_from_explicit_recipe(
            CASE_ID,
            _normalization_bytes(),
            _reference_csv_bytes(q_ref=_derived_q_inf() * 2.0),
            recipe,
        )


# --- Per-entry index-SHA map confirmation (separate from the activation gate) -------


def test_confirm_support_index_map_accepts_pinned_identity():
    release = {"support_index_sha256_map": {"surf": {"index_sha256": "a" * 64}}}
    _confirm_support_index(release, "surf", "a" * 64)


def test_confirm_support_index_map_rejects_index_mismatch():
    release = {"support_index_sha256_map": {"surf": {"index_sha256": "a" * 64}}}
    with pytest.raises(ContractError, match="declared support identity"):
        _confirm_support_index(release, "surf", "b" * 64)


def test_confirm_support_index_map_requires_declared_identity():
    release = {"support_index_sha256_map": {"surf": {"index_sha256": "a" * 64}}}
    with pytest.raises(ContractError, match="must be declared"):
        _confirm_support_index(release, None, "a" * 64)


def test_confirm_support_index_map_rejects_unknown_identity():
    release = {"support_index_sha256_map": {"surf": {"index_sha256": "a" * 64}}}
    with pytest.raises(ContractError, match="not pinned"):
        _confirm_support_index(release, "other", "a" * 64)


def test_confirm_support_index_map_malformed():
    with pytest.raises(ContractError, match="malformed"):
        _confirm_support_index({"support_index_sha256_map": []}, "surf", "a" * 64)


def test_confirm_support_index_legacy_scalar_match():
    _confirm_support_index({"index_sha256": "a" * 64}, None, "a" * 64)


def test_confirm_support_index_legacy_scalar_mismatch():
    with pytest.raises(ContractError, match="not the release pinned by this evaluator"):
        _confirm_support_index({"index_sha256": "a" * 64}, None, "b" * 64)


# --- re-scorer entry fail-closed --------------------------------------------


def test_evaluate_native_case_requires_release_and_profiles(tmp_path):
    """A missing release must fail before profile or prediction processing."""
    native_input = NativeCaseInput(
        manifest=tmp_path / "manifest.json",
        manifest_sha256="0" * 64,
        normalization=tmp_path / "normalization.json",
        reference_csv=tmp_path / "ref.csv",
        members={"surface": tmp_path / "surface.vtu"},
    )
    active = (contract_root() / "native-support-release.json").is_file()
    message = "requires rebuilt profile support" if active else "not activated"
    with pytest.raises(ContractError, match=message):
        evaluate_native_case(
            tmp_path / "predictions",
            "geo_LHC006_AoA_22",
            "surface_only",
            tmp_path / "out",
            native_input=native_input,
            rebuilt=None,
        )


# --- CLI recipe-arg helper and parser wiring ---------------------------------


def test_load_recipe_args_none():
    args = argparse.Namespace(explicit_recipe=None, explicit_recipe_sha256=None)
    assert _load_recipe_args(args) is None


def test_load_recipe_args_pin_required(tmp_path):
    args = argparse.Namespace(explicit_recipe=tmp_path / "r.json", explicit_recipe_sha256=None)
    with pytest.raises(ValueError, match="requires --explicit-recipe-sha256"):
        _load_recipe_args(args)


def test_load_recipe_args_sha_requires_recipe():
    args = argparse.Namespace(explicit_recipe=None, explicit_recipe_sha256="a" * 64)
    with pytest.raises(ValueError, match="requires --explicit-recipe"):
        _load_recipe_args(args)


def test_load_recipe_args_valid(tmp_path):
    path, sha = _write_recipe(tmp_path)
    args = argparse.Namespace(explicit_recipe=path, explicit_recipe_sha256=sha)
    recipe = _load_recipe_args(args)
    assert isinstance(recipe, ExplicitReferenceRecipe)
    assert recipe.recipe_sha256 == sha


def test_cli_evaluate_native_case_subcommand_wired():
    with pytest.raises(SystemExit) as excinfo:
        main(["evaluate-native-case", "--help"])
    assert excinfo.value.code == 0


# --- dataclass defaults preserve legacy constructors -------------------------


def test_native_case_input_recipe_fields_default_none(tmp_path):
    source = NativeCaseInput(
        manifest=tmp_path / "m.json",
        manifest_sha256="0" * 64,
        normalization=tmp_path / "n.json",
        reference_csv=tmp_path / "r.csv",
        members={},
    )
    assert source.explicit_recipe is None
    assert source.explicit_recipe_sha256 is None


def test_bound_native_case_disclosure_fields_default_none():
    bound = BoundNativeCase({}, {}, "0" * 64, None, None, None, None)
    assert bound.csv_derived_reference is None
    assert bound.reference_recipe_disclosure is None


# --- packaging disclosure validation -----------------------------------------


def test_validate_recipe_disclosure_legacy_absent():
    _validate_recipe_disclosure({"case_id": "geo_LHC006_AoA_0"})


def test_validate_recipe_disclosure_valid():
    _validate_recipe_disclosure(
        {
            "reference_recipe": {
                "schema": EXPLICIT_RECIPE_SCHEMA,
                "recipe_sha256": "a" * 64,
                "scientific_approval_claimed": False,
            },
            "csv_uRef_override": {
                "reference_csv_sha256": "b" * 64,
                "scientific_approval_claimed": False,
            },
        }
    )


def test_validate_recipe_disclosure_missing_pair():
    with pytest.raises(ContractError, match="appear together"):
        _validate_recipe_disclosure(
            {
                "reference_recipe": {
                    "schema": EXPLICIT_RECIPE_SCHEMA,
                    "recipe_sha256": "a" * 64,
                    "scientific_approval_claimed": False,
                }
            }
        )


def test_validate_recipe_disclosure_bad_pin():
    with pytest.raises(ContractError, match="recipe SHA-256 pin"):
        _validate_recipe_disclosure(
            {
                "reference_recipe": {
                    "schema": EXPLICIT_RECIPE_SCHEMA,
                    "recipe_sha256": "not-a-pin",
                    "scientific_approval_claimed": False,
                },
                "csv_uRef_override": {
                    "reference_csv_sha256": "b" * 64,
                    "scientific_approval_claimed": False,
                },
            }
        )


def test_validate_recipe_disclosure_scientific_approval():
    with pytest.raises(ContractError, match="scientific_approval_claimed"):
        _validate_recipe_disclosure(
            {
                "reference_recipe": {
                    "schema": EXPLICIT_RECIPE_SCHEMA,
                    "recipe_sha256": "a" * 64,
                    "scientific_approval_claimed": True,
                },
                "csv_uRef_override": {
                    "reference_csv_sha256": "b" * 64,
                    "scientific_approval_claimed": False,
                },
            }
        )
