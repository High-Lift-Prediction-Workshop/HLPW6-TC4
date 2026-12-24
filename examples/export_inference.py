"""Convert ordered NumPy inference batches for one case and domain. See docs/PREDICTION_FORMAT.md."""

import argparse
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

# Running by filename puts examples/, not the checkout root or src/, on sys.path.
if __name__ == "__main__" and not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from hlpw6_aiml.contracts import ContractError  # noqa: E402
from scripts import export_predictions as exporter  # noqa: E402


def _convert(batch, vector, p_inf, q_inf, u_inf):
    if len(batch) != 3 or set(batch) != {"raw_point_ids", "pressure", vector}:
        raise ContractError(f"expected exactly raw_point_ids, pressure and {vector}")
    pressure = np.asarray(batch["pressure"])
    xyz = np.asarray(batch[vector])
    if pressure.dtype.kind != "f" or xyz.dtype.kind != "f":
        raise ContractError("model fields must be floating-point arrays")

    if q_inf is not None:
        # Subtract the freestream before rounding the predicted coefficient to float32.
        pressure = (pressure.astype(np.float64, copy=False) - p_inf) / q_inf
        divisor = q_inf if vector == "wall_shear" else u_inf
        xyz = xyz.astype(np.float64, copy=False) / divisor
    return {
        "raw_point_ids": batch["raw_point_ids"],  # Never cast, reorder or renumber IDs.
        "pressure": pressure.astype(np.float32, copy=False),
        vector: xyz.astype(np.float32, copy=False),
    }


def export_inference(
    entry: Path,
    case_id: str,
    domain: str,
    batches: Iterable[Mapping[str, np.ndarray]],
    *,
    p_inf: float | None = None,
    q_inf: float | None = None,
    u_inf: float | None = None,
) -> Path:
    """Write one complete domain. Omit all references for nondimensional model outputs."""
    if any(value is not None for value in (p_inf, q_inf, u_inf)):
        if p_inf is None or not math.isfinite(p_inf):
            raise ContractError("dimensional pressure requires finite p_inf")
        if q_inf is None or not math.isfinite(q_inf) or q_inf <= 0:
            raise ContractError("dimensional fields require finite positive q_inf")
        if domain == "volume" and (u_inf is None or not math.isfinite(u_inf) or u_inf <= 0):
            raise ContractError("dimensional velocity requires finite positive u_inf")
        if domain == "surface" and u_inf is not None:
            raise ContractError("u_inf is only used for volume")

    vector = "wall_shear" if domain == "surface" else "velocity"
    chunks = (_convert(batch, vector, p_inf, q_inf, u_inf) for batch in batches)
    # The shared exporter checks scope, shapes, finiteness, order and exact native coverage.
    return exporter.export_predictions(entry, case_id, domain, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, type=Path, help="initialized entry directory")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--domain", required=True, choices=("surface", "volume"))
    refs = parser.add_argument_group("dimensional inputs only (omit for normalized fields)")
    refs.add_argument("--p-inf", type=float, help="freestream static pressure")
    refs.add_argument("--q-inf", type=float, help="freestream dynamic pressure")
    refs.add_argument("--u-inf", type=float, help="freestream speed (volume only)")
    parser.add_argument("chunks", type=Path, nargs="+", metavar="BATCH.npz")
    args = parser.parse_args()
    try:
        manifest = export_inference(
            args.entry,
            args.case_id,
            args.domain,
            exporter.npz_chunks(args.chunks),
            p_inf=args.p_inf,
            q_inf=args.q_inf,
            u_inf=args.u_inf,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(manifest)


if __name__ == "__main__":
    main()
