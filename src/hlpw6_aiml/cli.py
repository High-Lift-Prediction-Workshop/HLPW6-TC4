from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compute import compute_summary, init_compute, read_compute
from .contracts import EVALUATOR_VERSION, SCOPES, official_splits, require_native_release
from .entry import init_entry, load_entry
from .evaluation import _entry_inputs, evaluate_case, evaluate_entry, evaluate_native_case
from .fetch import fetch_data
from .native_manifest import ExplicitReferenceRecipe, NativeCaseInput, load_explicit_recipe
from .packaging import package_result, verify_package
from .support_install import fetch_support
from .support_pin import DEFAULT_SOURCE, open_profiles


def _load_recipe_args(args: argparse.Namespace) -> ExplicitReferenceRecipe | None:
    """Load the explicit recipe from CLI args, fail-closed on pin mistakes."""
    recipe_path = getattr(args, "explicit_recipe", None)
    recipe_sha = getattr(args, "explicit_recipe_sha256", None)
    if recipe_path is None:
        if recipe_sha is not None:
            raise ValueError("--explicit-recipe-sha256 requires --explicit-recipe")
        return None
    if not recipe_sha:
        raise ValueError("--explicit-recipe requires --explicit-recipe-sha256")
    return load_explicit_recipe(recipe_path, recipe_sha)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HLPW6 AI/ML participant workflow")
    parser.add_argument("--version", action="version", version=EVALUATOR_VERSION)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-splits", help="List the 14 pinned training and evaluation regimes")
    initialize = sub.add_parser("init-entry", help="Create a participant entry declaration")
    initialize.add_argument("root", type=Path)
    initialize.add_argument("--split", required=True, choices=sorted(official_splits()))
    initialize.add_argument("--scope", choices=SCOPES, required=True)
    initialize.add_argument("--submission-id", required=True)
    initialize.add_argument("--method-name", required=True)
    initialize.add_argument("--contact-email", required=True)
    validate = sub.add_parser("validate-entry", help="Check an entry declaration")
    validate.add_argument("entry", type=Path)
    fetch = sub.add_parser(
        "fetch-data", help="Download pinned native archives; use --dry-run first"
    )
    fetch.add_argument("entry", type=Path)
    fetch.add_argument("destination", type=Path)
    fetch.add_argument("--case", action="append", dest="cases")
    fetch.add_argument("--dry-run", action="store_true")
    support = sub.add_parser("fetch-support", help="Install the pinned support for an entry")
    support.add_argument("entry", type=Path)
    support.add_argument("destination", type=Path)
    support.add_argument("--data", type=Path, default=Path("data"), help="Native archives or extracted files")
    support.add_argument(
        "--source", default=DEFAULT_SOURCE,
        help="Distribution directory or HTTPS base URL (default: HLPW6 compact profiles v3)",
    )
    support.add_argument("--stencil-root", type=Path, help="Reuse extracted public stencils")
    support.add_argument("--case", action="append", dest="cases")
    support.add_argument("--dry-run", action="store_true")
    support.add_argument("--offline", action="store_true", help="Never fetch a missing file over the network")
    preflight = sub.add_parser("check-support", help="Verify installed inputs without scoring")
    preflight.add_argument("entry", type=Path)
    preflight.add_argument("--support", type=Path, required=True)
    preflight.add_argument("--case", dest="case_id")
    evaluate = sub.add_parser("evaluate-entry", help="Evaluate all declared native predictions")
    evaluate.add_argument("entry", type=Path)
    evaluate.add_argument(
        "--support", type=Path, required=True,
        help="Directory containing organiser-provided scoring support",
    )
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument(
        "--scratch", type=Path, help="Directory for temporary prediction files"
    )
    evaluate.add_argument(
        "--resume", action="store_true",
        help="Reuse completed cases when input identities are unchanged",
    )
    evaluate.add_argument(
        "--demonstration",
        action="store_true",
        help="Use synthetic support; output is never a workshop submission",
    )
    evaluate.add_argument(
        "--explicit-recipe", type=Path, help="SHA-pinned explicit reference recipe JSON"
    )
    evaluate.add_argument("--explicit-recipe-sha256", help="SHA-256 pin of --explicit-recipe")
    evaluate.add_argument(
        "--support-identity",
        help="Declared support identity for per-run index-SHA map confirmation",
    )
    single = sub.add_parser("evaluate-case", help="Check one real case before running a full split")
    single.add_argument("entry", type=Path)
    single.add_argument("case_id")
    single.add_argument("--support", type=Path, required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--scratch", type=Path)
    single.add_argument(
        "--explicit-recipe", type=Path, help="SHA-pinned explicit reference recipe JSON"
    )
    single.add_argument("--explicit-recipe-sha256", help="SHA-256 pin of --explicit-recipe")
    single.add_argument(
        "--support-identity",
        help="Declared support identity for per-run index-SHA map confirmation",
    )
    native = sub.add_parser(
        "evaluate-native-case",
        help="Independently re-score one case from pinned native inputs",
    )
    native.add_argument("case_id")
    native.add_argument("--predictions-root", type=Path, required=True)
    native.add_argument("--scope", choices=SCOPES, required=True)
    native.add_argument("--native-manifest", type=Path, required=True)
    native.add_argument("--manifest-sha256", required=True)
    native.add_argument("--normalization", type=Path, required=True)
    native.add_argument("--reference-csv", type=Path, required=True)
    native.add_argument(
        "--member",
        action="append",
        dest="members",
        required=True,
        metavar="DOMAIN=PATH",
        help="Native member as domain=path (surface=... and/or volume=...)",
    )
    native.add_argument("--volume-exclusions", type=Path)
    native.add_argument("--surface-cp-descriptor", type=Path)
    native.add_argument("--surface-dual-area", type=Path)
    native.add_argument("--surface-cp-payload", type=Path)
    native.add_argument("--volume-velocity-descriptor", type=Path)
    native.add_argument("--volume-velocity-payload", type=Path)
    native.add_argument("--profile-support", type=Path, required=True)
    native.add_argument(
        "--explicit-recipe", type=Path, help="SHA-pinned explicit reference recipe JSON"
    )
    native.add_argument("--explicit-recipe-sha256", help="SHA-256 pin of --explicit-recipe")
    native.add_argument("--output", type=Path, required=True)
    native.add_argument("--scratch", type=Path)
    form = sub.add_parser("init-compute", help="Create the required compute.json in a scored directory")
    form.add_argument("result", type=Path)
    check = sub.add_parser("check-compute", help="Validate compute.json and show full-split rates")
    check.add_argument("result", type=Path)
    package = sub.add_parser("package", help="Build and verify a submission ZIP including compute.json")
    package.add_argument("result", type=Path)
    package.add_argument("--output", type=Path, required=True)
    package.add_argument("--allow-demonstration", action="store_true")
    verify = sub.add_parser("verify-package", help="Verify a packaged result")
    verify.add_argument("package", type=Path)
    verify.add_argument("--allow-demonstration", action="store_true")
    for command in (evaluate, single, package, verify):
        command.add_argument("--profile-support", type=Path, help="Pinned HLPW6 compact-v3 profile directory")
    check = sub.add_parser("check-profile-support", help="Check the pinned HLPW6 compact-v3 profiles")
    check.add_argument("profile_support", type=Path)
    check.add_argument("--case", action="append", dest="cases", help="Check only the selected cases")
    report = sub.add_parser("report", help="Write a standalone local HTML metric report")
    report.add_argument("result", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--case", dest="case_id", help="Select the plotted case (default: first)")
    for command in (report, package, verify):
        command.add_argument("--support", type=Path, help="Installed scoring support directory")
    demo = sub.add_parser(
        "demo",
        help="Create synthetic inputs for an offline workflow check",
    )
    demo.add_argument("root", type=Path)
    demo.add_argument("--scope", choices=SCOPES, default="surface_and_volume")
    args = parser.parse_args(argv)
    try:
        support_path = getattr(args, "profile_support", None)
        support_root = getattr(args, "support", None)
        if support_root is not None and not getattr(args, "demonstration", False):
            if support_path is None and (support_root / "profiles/manifest.json").is_file():
                support_path = support_root / "profiles"
            if args.command in ("evaluate-entry", "evaluate-case") and not args.support_identity:
                entry = load_entry(args.entry)
                args.support_identity = f"{entry['split_id']}--{entry['prediction_scope']}"
        rebuilt = open_profiles(support_path) if support_path else None
        if args.command == "list-splits":
            result = [
                {
                    "split_id": key,
                    "train": len(value["train_case_ids"]),
                    "validation": len(value["validation_case_ids"]),
                    "test": value["case_count"],
                }
                for key, value in official_splits().items()
            ]
        elif args.command == "init-entry":
            result = init_entry(
                args.root,
                split_id=args.split,
                scope=args.scope,
                submission_id=args.submission_id,
                method_name=args.method_name,
                contact_email=args.contact_email,
            )
        elif args.command == "validate-entry":
            entry = load_entry(args.entry)
            result = {
                "valid": True,
                "submission_id": entry["submission_id"],
                "prediction_scope": entry["prediction_scope"],
            }
        elif args.command == "fetch-data":
            entry = load_entry(args.entry)
            cases = args.cases or entry["test_case_ids"]
            if set(cases) - set(entry["test_case_ids"]):
                raise ValueError("--case must belong to the entry's declared test split")
            result = fetch_data(
                cases, entry["prediction_scope"], args.destination, dry_run=args.dry_run
            )
        elif args.command == "fetch-support":
            result = fetch_support(
                load_entry(args.entry), args.destination, data=args.data, source=args.source,
                cases=args.cases, dry_run=args.dry_run, offline=args.offline, stencil_root=args.stencil_root,
            )
        elif args.command == "check-support":
            from .preflight import check_support

            result = check_support(args.support, load_entry(args.entry), args.case_id)
        elif args.command == "evaluate-entry":
            result = evaluate_entry(
                args.entry,
                args.support,
                args.output,
                resume=args.resume,
                demonstration=args.demonstration,
                scratch_root=args.scratch,
                rebuilt=rebuilt,
                explicit_recipe=_load_recipe_args(args),
                support_identity=args.support_identity,
            )
        elif args.command == "evaluate-case":
            entry = load_entry(args.entry)
            if args.case_id not in entry["test_case_ids"]:
                raise ValueError("case_id must belong to the entry's declared test split")
            _, _, recipe, inputs = _entry_inputs(
                entry, args.support, require_native_release(), args.support_identity,
                _load_recipe_args(args), only_case=args.case_id,
            )
            result = evaluate_case(
                args.entry, args.support, args.case_id, entry["prediction_scope"], args.output,
                scratch_root=args.scratch, rebuilt=rebuilt,
                native_input=inputs.get(args.case_id), explicit_recipe=recipe,
                support_identity=args.support_identity,
            )
        elif args.command == "evaluate-native-case":
            recipe = _load_recipe_args(args)
            members = {}
            for item in args.members:
                domain, sep, path = item.partition("=")
                if not sep or domain not in ("surface", "volume") or not path:
                    raise ValueError("--member must be domain=path with domain surface or volume")
                if domain in members:
                    raise ValueError(f"duplicate --member for domain {domain}")
                members[domain] = Path(path)
            if rebuilt is None:
                raise ValueError("evaluate-native-case requires --profile-support")
            native_input = NativeCaseInput(
                manifest=args.native_manifest,
                manifest_sha256=args.manifest_sha256,
                normalization=args.normalization,
                reference_csv=args.reference_csv,
                members=members,
                volume_exclusions=args.volume_exclusions,
                surface_cp_descriptor=args.surface_cp_descriptor,
                surface_dual_area=args.surface_dual_area,
                surface_cp_payload=args.surface_cp_payload,
                volume_velocity_descriptor=args.volume_velocity_descriptor,
                volume_velocity_payload=args.volume_velocity_payload,
                explicit_recipe=args.explicit_recipe,
                explicit_recipe_sha256=args.explicit_recipe_sha256,
            )
            result = evaluate_native_case(
                args.predictions_root,
                args.case_id,
                args.scope,
                args.output,
                native_input=native_input,
                rebuilt=rebuilt,
                scratch_root=args.scratch,
                explicit_recipe=recipe,
            )
        elif args.command == "check-profile-support":
            assert rebuilt is not None
            cases = args.cases or rebuilt.records
            for case_id in cases:
                rebuilt.case(case_id)
            result = {"manifest_sha256": rebuilt.manifest_sha256, "cases_checked": len(cases)}
        elif args.command == "init-compute":
            result = init_compute(args.result)
        elif args.command == "check-compute":
            record = read_compute(args.result, load_entry(args.result))
            result = {"valid": True, "compute": compute_summary(record)}
        elif args.command == "package":
            result = package_result(
                args.result, args.output, allow_demonstration=args.allow_demonstration, rebuilt=rebuilt
            )
        elif args.command == "verify-package":
            verified = verify_package(args.package, allow_demonstration=args.allow_demonstration, rebuilt=rebuilt)
            result = {
                "valid": True,
                "sha256": verified.package_sha256,
                "size_bytes": verified.size_bytes,
                "prediction_scope": verified.result["prediction_scope"],
                "evaluation_kind": verified.result["evaluation_kind"],
                "compute": compute_summary(verified.compute) if verified.compute else None,
            }
        elif args.command == "report":
            from .participant_report import write_report

            if args.case_id and rebuilt is None:
                raise ValueError("--case requires --support with installed profiles")
            result = write_report(args.result, args.output, rebuilt=rebuilt, case_id=args.case_id)
        else:
            from .demo import create_demo

            result = create_demo(args.root, args.scope)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"HLPW6: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
